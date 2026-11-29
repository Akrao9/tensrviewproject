//! Lane AN-2, round four: the second review of the read API. Each test was run failing on the round-three
//! tree (`554c310`) before its fix, but where the report says otherwise.

use std::fmt;
use std::net::SocketAddr;
use std::path::Path as FsPath;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult,
};
use serde_json::Value;
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::lane_aa3_support;

const RUN: &str = "an-run";

/// A store whose reads of `watchdog.json` take `delay`: a request that reads a run's status is slow.
#[derive(Debug)]
struct Slow {
    inner: Arc<dyn ObjectStore>,
    delay: Duration,
}

impl fmt::Display for Slow {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Slow({})", self.inner)
    }
}

impl ObjectStore for Slow {
    fn put_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<PutResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.put_opts(location, payload, opts)
    }

    fn put_multipart_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        opts: PutMultipartOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<Box<dyn MultipartUpload>>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.put_multipart_opts(location, opts)
    }

    fn get_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        options: GetOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<GetResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let delay = if location.as_ref().ends_with("watchdog.json") {
            self.delay
        } else {
            Duration::ZERO
        };
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            self.inner.get_opts(location, options).await
        })
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_delimiter<'life0, 'life1, 'async_trait>(
        &'life0 self,
        prefix: Option<&'life1 Path>,
    ) -> BoxFuture<'async_trait, object_store::Result<ListResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.list_with_delimiter(prefix)
    }

    fn copy_opts<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        from: &'life1 Path,
        to: &'life2 Path,
        options: CopyOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<()>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.copy_opts(from, to, options)
    }
}

struct Store {
    dir: tempfile::TempDir,
    store: Arc<dyn ObjectStore>,
}

fn store() -> Store {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    put(
        dir.path(),
        "runs/an-run/watchdog.json",
        r#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0, "last_step": 9}]}"#,
    );
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    Store { dir, store }
}

fn put(dir: &FsPath, relative: &str, text: &str) {
    let path = dir.join(relative);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn quick() -> HttpConfig {
    HttpConfig {
        store_id: Some("0123".into()),
        idle_timeout: Duration::from_secs(1),
        header_read_timeout: Duration::from_secs(1),
        write_timeout: Duration::from_secs(1),
        ..HttpConfig::default()
    }
}

fn listen_on(config: HttpConfig, store: Arc<dyn ObjectStore>) -> SocketAddr {
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(Api::new(config, store, "".into()))).unwrap());
    address
}

fn slow(store: &Store, delay: Duration) -> Arc<dyn ObjectStore> {
    Arc::new(Slow {
        inner: store.store.clone(),
        delay,
    })
}

/// Reads one answer from a connection kept alive: its status and body (by its content length).
async fn answer(stream: &mut TcpStream, deadline: Duration) -> Option<(u16, String)> {
    let mut seen: Vec<u8> = Vec::new();
    let end = tokio::time::Instant::now() + deadline;
    loop {
        if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&seen[..at]).to_string();
            let status: u16 = head.split(' ').nth(1)?.parse().ok()?;
            let length: usize = head
                .lines()
                .find_map(|line| {
                    line.to_ascii_lowercase()
                        .strip_prefix("content-length:")
                        .map(|v| v.trim().parse().unwrap())
                })
                .unwrap_or(0);
            let head_only = head.starts_with("HTTP/1.1") && head.contains("x-head: yes");
            let want = at + 4 + if head_only { 0 } else { length };
            while seen.len() < want {
                let mut buf = [0u8; 65536];
                let read = tokio::time::timeout_at(end, stream.read(&mut buf)).await.ok()?.ok()?;
                if read == 0 {
                    return None;
                }
                seen.extend_from_slice(&buf[..read]);
            }
            let body = String::from_utf8_lossy(&seen[at + 4..want]).to_string();
            return Some((status, body));
        }
        let mut buf = [0u8; 65536];
        let read = tokio::time::timeout_at(end, stream.read(&mut buf)).await.ok()?.ok()?;
        if read == 0 {
            return None;
        }
        seen.extend_from_slice(&buf[..read]);
    }
}

/// Whether the server closes the connection within `within` (a read gives the end, or an error).
async fn closed_within(stream: &mut TcpStream, within: Duration) -> bool {
    let mut buf = [0u8; 4096];
    let end = tokio::time::Instant::now() + within;
    loop {
        match tokio::time::timeout_at(end, stream.read(&mut buf)).await {
            Err(_) => return false,
            Ok(Ok(0)) | Ok(Err(_)) => return true,
            Ok(Ok(_)) => continue,
        }
    }
}

const STATUS: &[u8] = b"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
const SLOW: &[u8] = b"GET /v1/runs/an-run/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";

/// Item 1: a connection kept alive after an ordinary request is closed at the idle timeout, so connections
/// with one request each do not hold the cap.
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_kept_alive_after_a_request_is_closed_at_the_idle_timeout() {
    let store = store();
    let config = HttpConfig {
        max_connections: 3,
        ..quick()
    };
    let address = listen_on(config, store.store.clone());
    let mut held = Vec::new();
    for _ in 0..3 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(STATUS).await.unwrap();
        assert_eq!(
            answer(&mut stream, Duration::from_secs(5)).await.map(|a| a.0),
            Some(200)
        );
        held.push(stream);
    }
    let began = Instant::now();
    for stream in &mut held {
        assert!(
            closed_within(stream, Duration::from_secs(4)).await,
            "kept open {:?} after its answer",
            began.elapsed()
        );
    }
    let mut fresh = TcpStream::connect(address).await.unwrap();
    fresh
        .write_all(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    assert_eq!(answer(&mut fresh, Duration::from_secs(5)).await.map(|a| a.0), Some(200));
}

/// Item 2: a connection whose first bytes are a blank line (which a parser skips) is closed at the header
/// timeout.
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_that_sends_only_blank_lines_is_closed_at_the_header_timeout() {
    let store = store();
    let address = listen_on(
        HttpConfig {
            idle_timeout: Duration::from_secs(30),
            ..quick()
        },
        store.store.clone(),
    );
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(b"\r\n\r\n").await.unwrap();
    assert!(closed_within(&mut stream, Duration::from_secs(4)).await);
}

/// Item 3 and two pipelined slow requests: requests sent in one write are each answered, however long
/// each takes against the timers.
#[tokio::test(flavor = "multi_thread")]
async fn pipelined_requests_are_each_answered_slow_ones_included() {
    let store = store();
    let address = listen_on(quick(), slow(&store, Duration::from_millis(2500)));
    for requests in [[STATUS, SLOW].concat(), [SLOW, SLOW].concat()] {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(&requests).await.unwrap();
        for _ in 0..2 {
            assert_eq!(
                answer(&mut stream, Duration::from_secs(10)).await.map(|a| a.0),
                Some(200)
            );
        }
    }
}

/// A slow legitimate request, longer than every timer, is answered.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_slower_than_every_timer_is_answered() {
    let store = store();
    let address = listen_on(quick(), slow(&store, Duration::from_millis(2500)));
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(SLOW).await.unwrap();
    assert_eq!(
        answer(&mut stream, Duration::from_secs(10)).await.map(|a| a.0),
        Some(200)
    );
}

/// Item 4: heads that end in a bare LF are answered on a connection kept alive past the header timeout,
/// and a slow one too.
#[tokio::test(flavor = "multi_thread")]
async fn heads_ending_in_a_bare_lf_are_answered_on_a_kept_connection() {
    let store = store();
    let address = listen_on(quick(), slow(&store, Duration::from_millis(1500)));
    let mut stream = TcpStream::connect(address).await.unwrap();
    for _ in 0..5 {
        stream
            .write_all(b"GET /v1/status HTTP/1.1\nHost: 127.0.0.1\n\n")
            .await
            .unwrap();
        assert_eq!(
            answer(&mut stream, Duration::from_secs(5)).await.map(|a| a.0),
            Some(200)
        );
        tokio::time::sleep(Duration::from_millis(600)).await;
    }
    stream
        .write_all(b"GET /v1/runs/an-run/status HTTP/1.1\nHost: 127.0.0.1\n\n")
        .await
        .unwrap();
    assert_eq!(
        answer(&mut stream, Duration::from_secs(5)).await.map(|a| a.0),
        Some(200)
    );
}

/// HEAD is answered with no body, and the connection then idles out.
#[tokio::test(flavor = "multi_thread")]
async fn head_is_answered_without_a_body() {
    let store = store();
    let address = listen_on(quick(), store.store.clone());
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"HEAD /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    let mut seen = Vec::new();
    let mut buf = [0u8; 4096];
    let read = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf))
        .await
        .unwrap()
        .unwrap();
    seen.extend_from_slice(&buf[..read]);
    let text = String::from_utf8_lossy(&seen).to_string();
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(text.ends_with("\r\n\r\n"), "a body came with HEAD: {text}");
    assert!(closed_within(&mut stream, Duration::from_secs(4)).await);
}

/// A client that sends its request and closes its side is answered, then the connection ends.
#[tokio::test(flavor = "multi_thread")]
async fn a_half_closed_connection_is_answered() {
    let store = store();
    let address = listen_on(quick(), store.store.clone());
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(STATUS).await.unwrap();
    stream.shutdown().await.unwrap();
    assert_eq!(
        answer(&mut stream, Duration::from_secs(5)).await.map(|a| a.0),
        Some(200)
    );
    assert!(closed_within(&mut stream, Duration::from_secs(4)).await);
}

/// Item 9: a connection past the cap is told `503 busy` (round six: `/healthz` past the cap is
/// answered as health is, in `health_is_answered_over_the_connection_cap`).
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_past_the_cap_is_answered_busy() {
    let store = store();
    let config = HttpConfig {
        max_connections: 2,
        idle_timeout: Duration::from_secs(30),
        ..quick()
    };
    let address = listen_on(config, store.store.clone());
    let _held = [
        TcpStream::connect(address).await.unwrap(),
        TcpStream::connect(address).await.unwrap(),
    ];
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut got = 0;
    for _ in 0..5 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        let _ = stream
            .write_all(b"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await;
        if let Some((status, body)) = answer(&mut stream, Duration::from_secs(3)).await {
            assert_eq!(status, 503, "{body}");
            assert!(body.contains("\"busy\""), "{body}");
            got += 1;
        }
    }
    assert_eq!(got, 5, "a connection past the cap saw a reset, not the 503");
}

/// Rows of a part, one row a step, with a 20,000-byte string each.
fn wide_batch(steps: &[i64]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("blob", DataType::Utf8, true),
    ]));
    let n = steps.len();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from(steps.to_vec())),
            Arc::new(Float64Array::from(
                steps.iter().map(|step| *step as f64).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                steps
                    .iter()
                    .map(|step| format!("{step:08}").repeat(2_500))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

async fn wide_rows(store: &Store) {
    let storage = Storage::new(store.store.clone(), "".into());
    for first in [0i64, 400, 800] {
        let steps: Vec<i64> = (first..first + 400).collect();
        storage
            .write_part(RUN, 0, 1, &[wide_batch(&steps)], first, first + 399)
            .await
            .unwrap();
    }
}

/// Item 7: clients that ask for wide pages and do not take them leave the reads of the store free: a
/// listing and a status are answered meanwhile.
#[tokio::test(flavor = "multi_thread")]
async fn clients_that_do_not_take_wide_pages_leave_small_answers_free() {
    let store = store();
    wide_rows(&store).await;
    let config = HttpConfig {
        max_reads: 1,
        busy_after: Duration::from_millis(300),
        write_timeout: Duration::from_secs(30),
        ..quick()
    };
    let address = listen_on(config, store.store.clone());
    let mut stalled = Vec::new();
    for _ in 0..4 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(
                b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            )
            .await
            .unwrap();
        stalled.push(stream);
    }
    // Round six: each stalled page is built, or refused, before the small answers are asked for (its
    // first bytes are on its socket): under a build beside the test a debug build of a page outlasted
    // the 2 s this waited, and held the one read permit.
    for stream in &mut stalled {
        let mut first = [0u8; 1];
        let _ = tokio::time::timeout(Duration::from_secs(30), stream.peek(&mut first)).await;
    }
    for path in ["/v1/runs", "/v1/runs/an-run", "/v1/runs/an-run/status"] {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let got = answer(&mut stream, Duration::from_secs(5)).await;
        assert_eq!(got.as_ref().map(|a| a.0), Some(200), "{path}: {got:?}");
    }
    drop(stalled);
}

/// Item 7: a slow honest client, taking 1 MiB at a time with pauses a quarter of the write timeout, is
/// given its whole page (round five: the pause was three quarters of it). (Taking 128 KiB at a time it is not, here: the client's kernel reopens its
/// window only once a good part of its buffer has been read, so the server sees no progress for longer
/// than the write timeout. The report gives the threshold measured.)
#[tokio::test(flavor = "multi_thread")]
async fn a_slow_client_that_keeps_taking_gets_its_whole_page() {
    let store = store();
    wide_rows(&store).await;
    let config = HttpConfig {
        write_timeout: Duration::from_secs(6),
        idle_timeout: Duration::from_secs(1),
        ..quick()
    };
    let address = listen_on(config, store.store.clone());
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=120 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut seen = Vec::new();
    loop {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let mut buf = vec![0u8; 1024 * 1024];
        let mut taken = 0;
        let mut ended = false;
        while taken < buf.len() {
            match tokio::time::timeout(Duration::from_millis(50), stream.read(&mut buf[taken..])).await {
                Ok(Ok(0)) => {
                    ended = true;
                    break;
                }
                Ok(Ok(read)) => taken += read,
                Ok(Err(_)) => {
                    ended = true;
                    break;
                }
                Err(_) => break,
            }
        }
        seen.extend_from_slice(&buf[..taken]);
        if ended {
            break;
        }
    }
    let text = String::from_utf8_lossy(&seen).to_string();
    let body = text.split_once("\r\n\r\n").map(|(_, body)| body).unwrap_or("");
    let page: Value = serde_json::from_str(body).unwrap_or_else(|_| panic!("a cut page of {} bytes", body.len()));
    assert_eq!(page["rows"].as_array().unwrap().len(), 120);
}

/// Item 10: a part whose rows are not in step order (one another tool wrote) gives every row once, in
/// order, across pages.
#[tokio::test(flavor = "multi_thread")]
async fn a_part_out_of_order_gives_every_row_once_across_pages() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[5, 6, 7, 8, 9, 0, 1, 2, 3, 4])], 0, 9)
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let mut steps = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..10 {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?columns=grad_norm&page_size=3{}",
            token.as_ref().map_or(String::new(), |t| format!("&page_token={t}"))
        );
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(5)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        let page: Value = serde_json::from_str(&body).unwrap();
        steps.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["step"].as_i64().unwrap()),
        );
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if token.is_none() {
            break;
        }
    }
    assert_eq!(steps, (0..10).collect::<Vec<i64>>());
}

/// Page boundaries with `attempts=all`: every row of every attempt once, in the attempts' order.
#[tokio::test(flavor = "multi_thread")]
async fn pages_of_every_attempt_cross_the_attempts_boundary_once() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2, 3, 4])], 0, 4)
        .await
        .unwrap();
    let mut second = wide_batch(&[2, 3, 4, 5]);
    second = RecordBatch::try_new(second.schema(), {
        let mut columns = second.columns().to_vec();
        columns[2] = Arc::new(Int64Array::from(vec![2; 4]));
        columns
    })
    .unwrap();
    storage.write_part(RUN, 0, 2, &[second], 2, 5).await.unwrap();
    let address = listen_on(quick(), store.store.clone());
    let mut keys = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..10 {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?attempts=all&page_size=4{}",
            token.as_ref().map_or(String::new(), |t| format!("&page_token={t}"))
        );
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(5)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        let page: Value = serde_json::from_str(&body).unwrap();
        keys.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| (row["attempt"].as_i64().unwrap(), row["step"].as_i64().unwrap())),
        );
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if token.is_none() {
            break;
        }
    }
    assert_eq!(
        keys,
        [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (2, 5)]
    );
}

/// Item 12: `behind` is written when the report is behind, and a report that is not is the document as
/// stored.
#[tokio::test(flavor = "multi_thread")]
async fn behind_is_written_only_when_the_report_is_behind() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])], 0, 9)
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let report = |text: &str| put(store.dir.path(), "runs/an-run/rank=0/incidents.json", text);
    let get = |path: &'static str| async move {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        answer(&mut stream, Duration::from_secs(5)).await.unwrap()
    };
    report(r#"{"attempt": 1, "last_step": 9, "incidents": []}"#);
    assert_eq!(
        get("/v1/runs/an-run/ranks/0/report").await.1,
        r#"{"attempt":1,"last_step":9,"incidents":[]}"#
    );
    report(r#"{"attempt": 1, "last_step": 4, "incidents": []}"#);
    assert_eq!(
        get("/v1/runs/an-run/ranks/0/report").await.1,
        r#"{"attempt":1,"last_step":4,"incidents":[],"behind":true}"#
    );
    report(r#"{"attempt": 1, "behind": "kept", "last_step": 9}"#);
    assert_eq!(
        get("/v1/runs/an-run/ranks/0/report").await.1,
        r#"{"attempt":1,"behind":"kept","last_step":9}"#
    );
}

/// Item 11, as round five has it: a series is read whole, with no cap on the points it holds; `of` is
/// every point and the body says nothing of a cut.
#[tokio::test(flavor = "multi_thread")]
async fn a_series_is_read_whole_with_no_cap_on_its_points() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    for first in [0i64, 100, 200] {
        let steps: Vec<i64> = (first..first + 100).collect();
        storage
            .write_part(RUN, 0, 1, &[wide_batch(&steps)], first, first + 99)
            .await
            .unwrap();
    }
    let address = listen_on(quick(), store.store.clone());
    for (points, kept) in [(10_000usize, 300usize), (20, 0)] {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(
                format!("GET /v1/runs/an-run/ranks/0/series?kind=grad_norm&points={points} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                    .as_bytes(),
            )
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(10)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        let series: Value = serde_json::from_str(&body).unwrap();
        assert!(
            series.get("truncated").is_none() && series.get("points_held").is_none(),
            "{body}"
        );
        assert_eq!(series["of"], 300);
        let steps: Vec<i64> = series["points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|point| point[0].as_i64().unwrap())
            .collect();
        if kept > 0 {
            assert_eq!(steps, (0..300).collect::<Vec<i64>>());
        } else {
            assert_eq!((steps.first(), steps.last()), (Some(&0), Some(&299)), "{body}");
            assert!(steps.len() <= 20);
        }
    }
}

/// The held seam: rows a rank's stream holds and has not stored are named in a read, from the ingest's own
/// counters (lane FR-4's `Ingest::held`).
#[tokio::test(flavor = "multi_thread")]
async fn rows_held_by_the_ingest_are_named_in_a_read() {
    use tensorquill_server::ingest::{Ingest, IngestConfig};
    let store = store();
    let config = IngestConfig {
        flush_steps: 1000,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(Storage::new(store.store.clone(), "".into()), config);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let flight = format!("http://{}", listener.local_addr().unwrap());
    let served = ingest.clone();
    tokio::spawn(async move {
        let _ = tensorquill_server::server::serve(listener, served, None, None, std::future::pending()).await;
    });
    let schema = Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("ts", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1; 5])),
            Arc::new(StringArray::from(vec![RUN; 5])),
            Arc::new(Int32Array::from(vec![0; 5])),
            Arc::new(Int64Array::from(vec![1; 5])),
            Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4])),
            Arc::new(Float64Array::from(vec![0.5; 5])),
        ],
    )
    .unwrap();
    let mut put = lane_aa3_support::open(&flight, RUN, 0, schema).await;
    put.send(batch, 100).await;
    let deadline = Instant::now() + Duration::from_secs(10);
    while ingest.held(RUN, 0).is_none() {
        assert!(Instant::now() < deadline, "the ingest never held the rows");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let held: Arc<dyn tensorquill_server::read::HeldRows> = ingest.clone();
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(
        http::start(
            listener,
            Arc::new(Api::new(quick(), store.store.clone(), "".into()).with_held(held)),
        )
        .unwrap(),
    );
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"GET /v1/runs/an-run/ranks/0/series?kind=grad_norm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    let (status, body) = answer(&mut stream, Duration::from_secs(10)).await.unwrap();
    assert_eq!(status, 200, "{body}");
    let series: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        series["held"],
        serde_json::json!({"rows": 5, "first_step": 0, "last_step": 4}),
        "{body}"
    );
    assert_eq!(series["stored_through"], Value::Null);
}

/// Item 8: at SIGTERM the ingest's last flush is not held back by the read API's grace: with a reader that
/// never takes its page, the buffered rows are stored at once, and the process ends at the grace.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn sigterm_flushes_the_ingest_beside_the_reads_grace() {
    use std::io::BufRead;
    let store = store();
    wide_rows(&store).await;
    let state_home = tempfile::tempdir().unwrap();
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state_home.path())
        .args([
            "--listen",
            "127.0.0.1:0",
            "--http-listen",
            "127.0.0.1:0",
            "--catalog",
            "off",
            "--watchdog-seconds",
            "0",
        ])
        .args(["--flush-steps", "1000", "--flush-seconds", "3600", "--store"])
        .arg(store.dir.path())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    let (mut flight, mut reads) = (None, None);
    while flight.is_none() || reads.is_none() {
        let line = lines.next().unwrap().unwrap();
        if let Some(address) = line.strip_prefix("tensorquill-server listening on ") {
            flight = Some(format!("http://{address}"));
        }
        if let Some(address) = line.strip_prefix("tensorquill-server http on ") {
            reads = Some(address.parse::<SocketAddr>().unwrap());
        }
    }
    // The rest of the server's standard output is read to its end: the server stops when a line it writes there
    // finds the pipe closed, and its URL line comes after the address line.
    std::thread::spawn(move || lines.for_each(drop));
    let schema = Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1; 3])),
            Arc::new(StringArray::from(vec!["held-run"; 3])),
            Arc::new(Int32Array::from(vec![0; 3])),
            Arc::new(Int64Array::from(vec![1; 3])),
            Arc::new(Int64Array::from(vec![0, 1, 2])),
        ],
    )
    .unwrap();
    let mut put = lane_aa3_support::open(flight.as_ref().unwrap(), "held-run", 0, schema).await;
    put.send(batch, 100).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut stalled = TcpStream::connect(reads.unwrap()).await.unwrap();
    stalled
        .write_all(b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(500)).await;
    let began = Instant::now();
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let part_dir = store.dir.path().join("runs/held-run/rank=0/attempt=1");
    let stored = loop {
        let found = std::fs::read_dir(&part_dir)
            .map(|dir| {
                dir.flatten()
                    .any(|entry| entry.file_name().to_string_lossy().starts_with("part-"))
            })
            .unwrap_or(false);
        if found {
            break began.elapsed();
        }
        assert!(
            began.elapsed() < Duration::from_secs(10),
            "the buffered rows were never stored"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let _ = child.wait();
    let ended = began.elapsed();
    eprintln!("sigterm: stored after {stored:?}, ended after {ended:?}");
    // The grace is 5 s: the flush is held to a quarter of it, the end to at least four fifths.
    assert!(stored < Duration::from_millis(1250), "the last flush waited {stored:?}");
    assert!(
        ended >= Duration::from_secs(4),
        "the reads' grace was cut short: {ended:?}"
    );
    drop(stalled);
}
