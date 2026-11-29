//! Lane AN-2, round seven: the fifth review of the read API. Each test was run failing on the round-six
//! join (`05d8470`) before its fix, but where the report says otherwise.

use std::net::SocketAddr;
use std::path::Path as FsPath;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Array, Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use object_store::local::LocalFileSystem;
use object_store::ObjectStore;
use serde_json::Value;
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const RUN: &str = "an-run";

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

/// A connection with a small receive buffer, its request sent.
async fn small_window(address: SocketAddr, buffer: u32, request: &[u8]) -> TcpStream {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.set_recv_buffer_size(buffer).unwrap();
    let mut stream = socket.connect(address).await.unwrap();
    stream.write_all(request).await.unwrap();
    stream
}

fn get_request(path: &str) -> Vec<u8> {
    format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").into_bytes()
}

/// GET `path` on a connection of its own: its status and body.
async fn get(address: SocketAddr, path: &str, within: Duration) -> Option<(u16, String)> {
    let mut stream = TcpStream::connect(address).await.ok()?;
    stream.write_all(&get_request(path)).await.ok()?;
    answer(&mut stream, within).await
}

/// Reads a connection at `rate` bytes a second, `chunk` at a time, for `during`; gives the bytes taken and
/// how it ended (`None` while still open).
async fn trickle(
    mut stream: TcpStream,
    rate: usize,
    chunk: usize,
    during: Duration,
) -> (usize, Option<std::io::ErrorKind>) {
    let began = Instant::now();
    let mut taken = 0;
    let mut buf = vec![0u8; chunk];
    while began.elapsed() < during {
        match tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf)).await {
            Ok(Ok(0)) => return (taken, Some(std::io::ErrorKind::UnexpectedEof)),
            Ok(Ok(read)) => {
                taken += read;
                tokio::time::sleep(Duration::from_secs_f64(read as f64 / rate as f64)).await;
            }
            Ok(Err(error)) => return (taken, Some(error.kind())),
            Err(_) => {}
        }
    }
    (taken, None)
}

const WIDE: &str = "/v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000";
const ONE_ROW: &str = "/v1/runs/an-run/ranks/0/rows?columns=grad_norm&page_size=1";

/// One part whose single row holds a string of `bytes` bytes.
async fn a_row_of(store: &Store, bytes: usize) {
    let storage = Storage::new(store.store.clone(), "".into());
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("blob", DataType::Utf8, true),
    ]));
    let blob: String = (0..bytes).map(|at| (b'a' + (at % 23) as u8) as char).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![0])),
            Arc::new(Float64Array::from(vec![1.0])),
            Arc::new(StringArray::from(vec![blob])),
        ],
    )
    .unwrap();
    storage.write_part(RUN, 0, 1, &[batch], 0, 0).await.unwrap();
}

async fn store_parts(store: &Store) {
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2])], 0, 2)
        .await
        .unwrap();
}

/// A rank's incidents.json of about `bytes` bytes: `n` incidents of one kind, each with a long detail.
fn big_report(store: &Store, bytes: usize) {
    let entry = format!(
        r#"{{"kind": "loss_spike", "class": "training", "step": 1, "detail": "{}"}}"#,
        "x".repeat(900)
    );
    let n = bytes / (entry.len() + 1);
    let mut text = String::from(r#"{"attempt": 1, "last_step": 0, "incidents": ["#);
    text.push_str(&vec![entry; n].join(","));
    text.push_str("]}");
    put(store.dir.path(), "runs/an-run/rank=0/incidents.json", &text);
}

/// Item 1: a page served after its request waited longer than the write timeout for its share is not
/// closed for that wait: its clock starts when a write of its answer waits. Three requests wait behind a
/// page read steadily; each, once served, pauses half a second through a small window, then reads its
/// whole page. (Round eight: the wait was longer than `reclaim_after`, now gone; it is now longer than
/// `write_timeout`.)
#[tokio::test(flavor = "multi_thread")]
async fn a_page_served_after_a_long_wait_is_not_cut_for_the_wait() {
    let store = store();
    wide_rows(&store).await;
    let address = listen_on(
        HttpConfig {
            body_budget: 17 * 1024 * 1024,
            busy_after: Duration::from_secs(15),
            write_timeout: Duration::from_secs(3),
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let first = small_window(address, 1 << 20, &get_request(WIDE)).await;
    let steady = tokio::spawn(trickle(first, 6 << 20, 256 * 1024, Duration::from_secs(6)));
    tokio::time::sleep(Duration::from_millis(300)).await;
    let waiters: Vec<_> = (0..3)
        .map(|_| {
            tokio::spawn(async move {
                let mut stream = small_window(address, 2048, &get_request(WIDE)).await;
                let mut seen = Vec::new();
                let mut buf = vec![0u8; 1 << 20];
                let mut paused = false;
                let mut want: Option<usize> = None;
                loop {
                    match tokio::time::timeout(Duration::from_secs(60), stream.read(&mut buf)).await {
                        Ok(Ok(0)) => return Err(format!("end after {} bytes", seen.len())),
                        Ok(Ok(read)) => seen.extend_from_slice(&buf[..read]),
                        Ok(Err(error)) => return Err(format!("{error} after {} bytes", seen.len())),
                        Err(_) => return Err("no byte for 60 s".to_string()),
                    }
                    if want.is_none() {
                        if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&seen[..at]).to_ascii_lowercase();
                            let length: usize = head
                                .lines()
                                .find_map(|line| {
                                    line.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap())
                                })
                                .unwrap_or(0);
                            want = Some(at + 4 + length);
                        }
                    }
                    if want.is_some() && !paused {
                        paused = true;
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                    if want.is_some_and(|want| seen.len() >= want) {
                        return Ok(seen.len());
                    }
                }
            })
        })
        .collect();
    let mut ends = Vec::new();
    for waiter in waiters {
        ends.push(waiter.await.unwrap());
    }
    steady.abort();
    assert!(ends.iter().all(Result::is_ok), "{ends:?}");
}

/// Item 2: one client reading, steadily and slowly, a page whose row is wider than the whole budget
/// keeps no other read out: a page of one row is answered every time meanwhile.
#[tokio::test(flavor = "multi_thread")]
async fn a_slow_reader_of_a_row_wider_than_the_budget_keeps_no_read_out() {
    let store = store();
    a_row_of(&store, 12 * 1024 * 1024).await;
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[1, 2, 3])], 1, 3)
        .await
        .unwrap();
    let address = listen_on(
        HttpConfig {
            body_budget: 8 * 1024 * 1024,
            write_timeout: Duration::from_secs(60),
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let reader = small_window(
        address,
        1 << 20,
        &get_request("/v1/runs/an-run/ranks/0/rows?columns=blob&to_step=1"),
    )
    .await;
    let reading = tokio::spawn(trickle(reader, 1 << 20, 64 * 1024, Duration::from_secs(9)));
    tokio::time::sleep(Duration::from_secs(2)).await;
    let began = Instant::now();
    let mut refused = Vec::new();
    let mut asked = 0;
    while began.elapsed() < Duration::from_secs(6) {
        asked += 1;
        let got = get(address, ONE_ROW, Duration::from_secs(10))
            .await
            .map(|(status, _)| status);
        if got != Some(200) {
            refused.push(got);
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let (taken, ended) = reading.await.unwrap();
    assert!(
        refused.is_empty(),
        "{} of {asked} one-row pages refused: {refused:?}",
        refused.len()
    );
    assert_eq!(ended, None, "the slow reader was cut after {taken} bytes");
}

/// Item 3: a full scan by page token returns every row, a row whose JSON is past 16 MiB among them: the
/// page that holds it alone still carries the token for the rest.
#[tokio::test(flavor = "multi_thread")]
async fn a_scan_returns_every_row_past_a_row_wider_than_a_page() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2, 3, 4])], 0, 4)
        .await
        .unwrap();
    a_row_of_at(&store, 17 * 1024 * 1024, 5).await;
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[6, 7, 8, 9])], 6, 9)
        .await
        .unwrap();
    let address = listen_on(
        HttpConfig {
            idle_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let mut steps = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..20 {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?columns=blob&page_size=1000{}",
            token.as_ref().map_or(String::new(), |t| format!("&page_token={t}"))
        );
        let (status, body) = get(address, &path, Duration::from_secs(60)).await.unwrap();
        assert_eq!(status, 200);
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

/// GET `path` with `Connection: close`, read to its end: its status and its body, a chunked one decoded.
async fn get_to_end(address: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut seen = Vec::new();
    stream.read_to_end(&mut seen).await.unwrap();
    let at = seen.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8_lossy(&seen[..at]).to_ascii_lowercase();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let mut rest = &seen[at + 4..];
    if !head.contains("transfer-encoding: chunked") {
        return (status, String::from_utf8_lossy(rest).to_string());
    }
    let mut body = Vec::new();
    loop {
        let line = rest.windows(2).position(|w| w == b"\r\n").unwrap();
        let size = usize::from_str_radix(std::str::from_utf8(&rest[..line]).unwrap().trim(), 16).unwrap();
        rest = &rest[line + 2..];
        if size == 0 {
            break;
        }
        body.extend_from_slice(&rest[..size]);
        rest = &rest[size + 2..];
    }
    (status, String::from_utf8(body).unwrap())
}

/// Item 4: a report and a status larger than the whole budget are served, as stored (written compact):
/// they are streamed, a piece at a time.
#[tokio::test(flavor = "multi_thread")]
async fn a_report_and_a_status_larger_than_the_budget_are_served_as_stored() {
    let store = store();
    store_parts(&store).await;
    big_report(&store, 12_000_000);
    let status = format!(
        r#"{{"written_at_ms": 5, "summary": "active", "ranks": [{{"rank": 0, "last_step": 9}}], "pad": "{}"}}"#,
        "y".repeat(9_000_000)
    );
    put(store.dir.path(), "runs/an-run/watchdog.json", &status);
    let address = listen_on(
        HttpConfig {
            body_budget: 4 * 1024 * 1024,
            ..quick()
        },
        store.store.clone(),
    );
    let stored = std::fs::read_to_string(store.dir.path().join("runs/an-run/rank=0/incidents.json")).unwrap();
    let (status_code, body) = get_to_end(address, "/v1/runs/an-run/ranks/0/report").await;
    assert_eq!(status_code, 200, "{}", &body[..body.len().min(300)]);
    // Its `last_step` (0) is below the stored parts' (2): `behind` is written last.
    let compact = stored.replace(", ", ",").replace(": ", ":");
    assert_eq!(body, format!("{},\"behind\":true}}", &compact[..compact.len() - 1]));
    let (status_code, body) = get_to_end(address, "/v1/runs/an-run/status").await;
    assert_eq!(status_code, 200, "{}", &body[..body.len().min(300)]);
    assert_eq!(body, status.replace(", ", ",").replace(": ", ":"));
}

/// Item 4: a scalars object of 1,000,000 points whose steps go back is sorted within a budget of
/// 32 MiB (20 bytes a point) and its series answered.
#[tokio::test(flavor = "multi_thread")]
async fn a_large_scalars_object_out_of_step_order_is_sorted_within_the_budget() {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage.write_part(RUN, 0, 1, &[wide_batch(&[0])], 0, 0).await.unwrap();
    let n = 1_000_000usize;
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for at in 0..n {
        scalars.keys().append_value("loss");
        scalars.values().append_value((at % 1009) as f64);
        scalars.append(true).unwrap();
    }
    let scalars = scalars.finish();
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("scalars", scalars.data_type().clone(), true),
        Field::new("seq", DataType::Int64, true),
    ]));
    // Steps in reverse: every step goes back.
    let steps: Vec<i64> = (0..n as i64).rev().collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from(steps)),
            Arc::new(scalars),
            Arc::new(Int64Array::from((0..n as i64).collect::<Vec<i64>>())),
        ],
    )
    .unwrap();
    storage
        .write_scalars(RUN, 0, 1, &[batch], 0, n as i64 - 1)
        .await
        .unwrap();
    let address = listen_on(
        HttpConfig {
            body_budget: 32 * 1024 * 1024,
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let (status, body) = get(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=20",
        Duration::from_secs(120),
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{body}");
    let series: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(series["of"], n);
}

/// A scalars object of `n` points whose steps go back, from `first` (its `seq`s) and `top` (its first step).
fn reversed_scalars(first: i64, top: i64, n: usize) -> RecordBatch {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for at in 0..n {
        scalars.keys().append_value("loss");
        scalars.values().append_value((at % 1009) as f64);
        scalars.append(true).unwrap();
    }
    let scalars = scalars.finish();
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("scalars", scalars.data_type().clone(), true),
        Field::new("seq", DataType::Int64, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from((0..n as i64).map(|at| top - at).collect::<Vec<i64>>())),
            Arc::new(scalars),
            Arc::new(Int64Array::from((first..first + n as i64).collect::<Vec<i64>>())),
        ],
    )
    .unwrap()
}

/// Item 4: what objects out of step order hold to be sorted is counted for the read, not for each object:
/// two objects of 600,000 points each (12 MB held each at 20 bytes a point) are within a 16 MiB budget
/// one at a time and past it together, so the series is refused (`store_unavailable`) rather than held.
#[tokio::test(flavor = "multi_thread")]
async fn objects_out_of_step_order_are_held_against_one_budget_together() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage.write_part(RUN, 0, 1, &[wide_batch(&[0])], 0, 0).await.unwrap();
    let n = 600_000usize;
    storage
        .write_scalars(RUN, 0, 1, &[reversed_scalars(0, n as i64, n)], 0, n as i64 - 1)
        .await
        .unwrap();
    storage
        .write_scalars(
            RUN,
            0,
            1,
            &[reversed_scalars(n as i64, 2 * n as i64, n)],
            n as i64,
            2 * n as i64 - 1,
        )
        .await
        .unwrap();
    let address = listen_on(
        HttpConfig {
            body_budget: 16 * 1024 * 1024,
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let (status, body) = get(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=20",
        Duration::from_secs(120),
    )
    .await
    .unwrap();
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("out of step order"), "{body}");
    assert!(
        body.contains("would hold 1200000 points"),
        "the read's count, both objects': {body}"
    );
}

/// Item 5: `/healthz` past the cap is answered while the refusal places fill again and again with heads
/// that begin as health's and never end (`GET /heal`, a fresh batch every 250 ms): such a head gives way
/// to a new connection, oldest first; a whole `/healthz` head keeps its place. A poll whose head the server
/// has not read yet when the next batch lands is one more unfinished head to it and can be cut, so the test
/// asks for 18 of the 20 polls: on a 4-core CI runner beside six other tests one poll of 20 went unanswered
/// (Nov 29, 2026), and once here at load 210; alone on an idle machine all 20 are answered.
#[tokio::test(flavor = "multi_thread")]
async fn health_past_the_cap_is_answered_beside_unfinished_health_heads() {
    let store = store();
    let address = listen_on(
        HttpConfig {
            max_connections: 4,
            header_read_timeout: Duration::from_secs(60),
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let mut held = Vec::new();
    for _ in 0..4 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(b"GET /v1/sta").await.unwrap();
        held.push(stream);
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let flood = tokio::spawn(async move {
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(6) {
            let mut batch = Vec::new();
            for _ in 0..100 {
                if let Ok(mut stream) = TcpStream::connect(address).await {
                    let _ = stream.write_all(b"GET /heal").await;
                    batch.push(stream);
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
            drop(batch);
        }
    });
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut statuses = Vec::new();
    for _ in 0..20 {
        statuses.push(get(address, "/healthz", Duration::from_secs(3)).await.map(|(s, _)| s));
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    flood.abort();
    let answered = statuses.iter().filter(|s| **s == Some(200)).count();
    assert!(answered >= 18, "{statuses:?}");
    assert!(statuses.iter().all(|s| s.is_none() || *s == Some(200)), "{statuses:?}");
    drop(held);
}

/// One part whose single row, at `step`, holds a string of `bytes` bytes.
async fn a_row_of_at(store: &Store, bytes: usize, step: i64) {
    let storage = Storage::new(store.store.clone(), "".into());
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("blob", DataType::Utf8, true),
    ]));
    let blob: String = (0..bytes).map(|at| (b'a' + (at % 23) as u8) as char).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![step])),
            Arc::new(Float64Array::from(vec![1.0])),
            Arc::new(StringArray::from(vec![blob])),
        ],
    )
    .unwrap();
    storage.write_part(RUN, 0, 1, &[batch], step, step).await.unwrap();
}
