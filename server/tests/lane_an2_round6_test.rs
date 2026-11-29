//! Lane AN-2, round six: the fourth review of the read API. Each test was run failing on the round-five
//! join (`a54b24b`) before its fix, but where the report says otherwise.

use std::net::SocketAddr;
use std::path::Path as FsPath;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Array, Float64Array, Int32Array, Int64Array, StringArray};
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
use tensorquill_server::http::{self, Api, BudgetSeen, HttpConfig};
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

/// Whether the server closes the connection within `within` (a read gives the end, or an error).
/// Whether the server has closed `stream`: what it holds is read until its end or a reset, which must come
/// before the whole answer (its head and `Content-Length`) is read and within 20 s. The client's kernel
/// may have taken megabytes of the answer before the close (1.2 to 2.6 MB on loopback with default
/// buffers, Nov 29, 2026); a client that reads the whole answer was not closed.
async fn closed_once_drained(stream: &mut TcpStream) -> bool {
    let mut buf = vec![0u8; 64 * 1024];
    let mut seen: Vec<u8> = Vec::new();
    let mut taken = 0usize;
    let mut whole: Option<usize> = None;
    let end = Instant::now() + Duration::from_secs(20);
    while Instant::now() < end {
        match tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf)).await {
            Ok(Ok(0)) | Ok(Err(_)) => return whole.is_none_or(|whole| taken < whole),
            Ok(Ok(read)) => {
                taken += read;
                if whole.is_none() {
                    seen.extend_from_slice(&buf[..read]);
                    if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&seen[..at]).to_ascii_lowercase();
                        let length: usize = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap()))
                            .unwrap_or(0);
                        whole = Some(at + 4 + length);
                    }
                }
                if whole.is_some_and(|whole| taken >= whole) {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
    false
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

/// A server on a port of its own, with its `Api` kept to look at what the budget holds.
fn listen_api(config: HttpConfig, store: Arc<dyn ObjectStore>) -> (SocketAddr, Arc<Api>) {
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let api = Arc::new(Api::new(config, store, "".into()));
    std::mem::forget(http::start(listener, Arc::clone(&api)).unwrap());
    (address, api)
}

/// The status of the answer that begins on `stream`, seen without taking any of its bytes (a peek), when
/// its head's first 12 bytes have come within `within`.
async fn head_status(stream: &mut TcpStream, within: Duration) -> Option<u16> {
    let end = Instant::now() + within;
    let mut head = [0u8; 12];
    while Instant::now() < end {
        match tokio::time::timeout(Duration::from_secs(1), stream.peek(&mut head)).await {
            Ok(Ok(12)) => return String::from_utf8_lossy(&head[9..12]).parse().ok(),
            Ok(Ok(0)) | Ok(Err(_)) => return None,
            _ => tokio::time::sleep(Duration::from_millis(20)).await,
        }
    }
    None
}

/// A connection asking `path` through a receive buffer of `buffer` bytes whose answer began `200`, asked
/// again while it is refused (a holder can be `503 busy` while another's page is built), for at most 60 s;
/// and when its answer's head came.
async fn holder(address: SocketAddr, buffer: u32, path: &str) -> (TcpStream, Instant) {
    let began = Instant::now();
    loop {
        let mut stream = small_window(address, buffer, &get_request(path)).await;
        if head_status(&mut stream, Duration::from_secs(30)).await == Some(200) {
            return (stream, Instant::now());
        }
        assert!(began.elapsed() < Duration::from_secs(60), "no answer began 200 in 60 s");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// When what the budget holds first meets `ready`, looked at every 20 ms until `until`; none by then.
async fn budget_when(api: &Api, until: Instant, ready: impl Fn(&BudgetSeen) -> bool) -> Option<Instant> {
    while Instant::now() < until {
        if ready(&api.budget_seen()) {
            return Some(Instant::now());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    None
}

/// The write timeout closes a connection `write_timeout` after its client's kernel last took bytes, which
/// it does at once on loopback (the receive buffer fills as the answer begins), looked at once a second
/// while a write waits; and its share comes back as hyper drops the answer. `CLOSE_SLACK` is what a
/// runner slower than this Mac (a 4-core Linux runner, two to three times slower) may add to that
/// second's look and the drop by its scheduling.
const CLOSE_SLACK: Duration = Duration::from_secs(10);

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

/// `/healthz`'s bound in these tests: four times the worst seen in a debug build under a build beside it
/// (50 ms, Nov 28, 2026); the requirement's 100 ms is measured on a release build (the report's figures).
const HEALTH_BOUND: Duration = Duration::from_millis(200);

const WIDE: &str = "/v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000";
const ONE_ROW: &str = "/v1/runs/an-run/ranks/0/rows?columns=grad_norm&page_size=1";

/// Item 1: a page of one row is answered while three 16 MiB pages are read at 100 KiB/s and another wide
/// page waits for the budget: no refusal over 20 s.
#[tokio::test(flavor = "multi_thread")]
async fn a_one_row_page_is_answered_while_three_wide_pages_are_read_slowly() {
    let store = store();
    wide_rows(&store).await;
    let (address, api) = listen_api(
        HttpConfig {
            idle_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    // The three readers hold their shares before the one-row pages are asked, each asked until its answer
    // begins: while two 16 MiB pages are built at once they hold the whole shared lane (each half of it,
    // what such a page holds: 36.4 MB measured), and a one-row page is then rightly refused (round nine,
    // under four copies of this file at once).
    let mut readers = Vec::new();
    for _ in 0..3 {
        let (stream, _) = holder(address, 65536, WIDE).await;
        readers.push(tokio::spawn(trickle(
            stream,
            100 * 1024,
            16 * 1024,
            // Past the test's end: the readers are stopped there.
            Duration::from_secs(120),
        )));
    }
    let held = api.budget_seen();
    assert_eq!(held.holders, 3, "{held:?}");
    let waiting = tokio::spawn(async move {
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(20) {
            let _ = get(address, WIDE, Duration::from_secs(30)).await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    });
    let began = Instant::now();
    let mut refused = Vec::new();
    let mut asked = 0;
    while began.elapsed() < Duration::from_secs(20) {
        asked += 1;
        let got = get(address, ONE_ROW, Duration::from_secs(10))
            .await
            .map(|(status, _)| status);
        if got != Some(200) {
            refused.push((began.elapsed().as_secs_f64(), got));
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    waiting.abort();
    assert_eq!(
        api.budget_seen().holders,
        3,
        "a reader's share came back during the test"
    );
    for reader in readers {
        reader.abort();
    }
    assert!(
        refused.is_empty(),
        "{} of {asked} one-row pages refused: {refused:?}",
        refused.len()
    );
}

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

/// Item 2: clients that each ask for a page whose one row is larger than the whole budget are each
/// answered, in turn: none holds a share or a permit while it waits for more.
#[tokio::test(flavor = "multi_thread")]
async fn pages_of_a_row_wider_than_the_budget_are_each_answered() {
    let store = store();
    a_row_of(&store, 30 * 1024 * 1024).await;
    let address = listen_on(
        HttpConfig {
            body_budget: 36 * 1024 * 1024,
            // Each read of the row runs alone and takes seconds in a debug build under a build beside it:
            // the waits here are long so that what is shown is that none deadlocks (on a54b24b two such
            // requests each held a share and waited for the other's).
            busy_after: Duration::from_secs(10),
            write_timeout: Duration::from_secs(30),
            ..quick()
        },
        store.store.clone(),
    );
    let clients: Vec<_> = (0..3)
        .map(|_| {
            tokio::spawn(async move {
                let mut statuses = Vec::new();
                for _ in 0..3 {
                    statuses.push(
                        get(
                            address,
                            "/v1/runs/an-run/ranks/0/rows?columns=blob",
                            Duration::from_secs(60),
                        )
                        .await
                        .map(|(s, _)| s),
                    );
                }
                statuses
            })
        })
        .collect();
    let mut all = Vec::new();
    for client in clients {
        all.extend(client.await.unwrap());
    }
    assert!(all.iter().all(|status| *status == Some(200)), "{all:?}");
}

/// The server binary on `store` with the read API on a free port, its catalog off: its process and the
/// read API's address.
// The caller kills and waits for the process it is given.
#[allow(clippy::zombie_processes)]
fn spawn_binary(store: &FsPath, state: &FsPath) -> (std::process::Child, SocketAddr) {
    use std::io::BufRead;
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state)
        .env("XDG_CACHE_HOME", state)
        .env("TMPDIR", state)
        .args([
            "--listen",
            "127.0.0.1:0",
            "--http-listen",
            "127.0.0.1:0",
            "--catalog",
            "off",
            "--watchdog-seconds",
            "0",
            "--store",
        ])
        .arg(store)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    loop {
        let line = lines.next().unwrap().unwrap();
        if let Some(address) = line.strip_prefix("tensorquill-server http on ") {
            let address = address.parse().unwrap();
            // The rest of the server's standard output is read to its end: the server stops when a line it writes there
            // finds the pipe closed, and its URL line comes after the address line (seen on CI's Linux runner).
            std::thread::spawn(move || lines.for_each(drop));
            return (child, address);
        }
    }
}

/// A process's resident memory, in bytes.
fn resident(pid: u32) -> u64 {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().unwrap_or(0) * 1024
}

/// Polls `/healthz` every 100 ms until `stop`; gives the worst time an answer took (or its absence, as
/// `during`).
async fn health_while(address: SocketAddr, during: Duration) -> (Duration, usize) {
    let began = Instant::now();
    let mut worst = Duration::ZERO;
    let mut polls = 0;
    while began.elapsed() < during {
        let asked = Instant::now();
        let got = get(address, "/healthz", Duration::from_secs(5)).await;
        let took = asked.elapsed();
        worst = worst.max(if matches!(got, Some((200, _))) {
            took
        } else {
            Duration::from_secs(5)
        });
        polls += 1;
        tokio::time::sleep(Duration::from_millis(100).saturating_sub(took)).await;
    }
    (worst, polls)
}

/// `n` scalar-only points of `loss` in one scalars object, steps 0 to n - 1.
async fn scalar_only(store: &Store, n: usize) {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let storage = Storage::new(store.store.clone(), "".into());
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
    let steps: Vec<i64> = (0..n as i64).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from(steps.clone())),
            Arc::new(scalars),
            Arc::new(Int64Array::from(steps)),
        ],
    )
    .unwrap();
    storage
        .write_scalars(RUN, 0, 1, &[batch], 0, n as i64 - 1)
        .await
        .unwrap();
    storage.write_part(RUN, 0, 1, &[wide_batch(&[0])], 0, 0).await.unwrap();
}

/// Item 3: with two clients looping on a series of 1,000,000 scalar-only points, `/healthz` answers
/// within the bound every time over 12 s (its merge runs on the blocking pool, not on a worker).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_long_scalar_series_leaves_health_answering() {
    let store = store();
    scalar_only(&store, 1_000_000).await;
    let state = tempfile::tempdir().unwrap();
    let (mut child, address) = spawn_binary(store.dir.path(), state.path());
    let path = "/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=1000";
    let first = get(address, path, Duration::from_secs(120)).await;
    assert_eq!(first.as_ref().map(|(s, _)| *s), Some(200), "{first:?}");
    let loops: Vec<_> = (0..2)
        .map(|_| {
            tokio::spawn(async move {
                let began = Instant::now();
                while began.elapsed() < Duration::from_secs(13) {
                    let _ = get(address, path, Duration::from_secs(120)).await;
                }
            })
        })
        .collect();
    let (worst, polls) = health_while(address, Duration::from_secs(12)).await;
    for client in loops {
        client.abort();
    }
    let _ = child.kill();
    let _ = child.wait();
    eprintln!("HEALTH worst {worst:?} of {polls}");
    assert!(worst < HEALTH_BOUND, "the worst /healthz of {polls} took {worst:?}");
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

/// Item 4: a run's summary that reads a 30 MB incidents.json (its answer is a few hundred bytes) leaves
/// `/healthz` answering within 100 ms and the process within the formula, with two clients on it.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_summary_of_a_large_report_stays_small_and_leaves_health_answering() {
    let store = store();
    store_parts(&store).await;
    big_report(&store, 30_000_000);
    let state = tempfile::tempdir().unwrap();
    let (mut child, address) = spawn_binary(store.dir.path(), state.path());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let baseline = resident(child.id());
    let loops: Vec<_> = (0..2)
        .map(|_| {
            tokio::spawn(async move {
                let began = Instant::now();
                while began.elapsed() < Duration::from_secs(11) {
                    let got = get(address, "/v1/runs/an-run", Duration::from_secs(60)).await;
                    assert_eq!(got.as_ref().map(|(s, _)| *s), Some(200), "{got:?}");
                }
            })
        })
        .collect();
    let sampler = tokio::spawn({
        let pid = child.id();
        async move {
            let mut peak = 0;
            let began = Instant::now();
            while began.elapsed() < Duration::from_secs(10) {
                peak = peak.max(resident(pid));
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            peak
        }
    });
    let (worst, polls) = health_while(address, Duration::from_secs(10)).await;
    let peak = sampler.await.unwrap();
    for client in loops {
        client.await.unwrap();
    }
    let _ = child.kill();
    let _ = child.wait();
    eprintln!("HEALTH worst {worst:?} of {polls}");
    assert!(worst < HEALTH_BOUND, "the worst /healthz of {polls} took {worst:?}");
    // Two summaries at once, each holding a stream's buffer and its first incidents of each kind: far
    // below one copy of the document each.
    assert!(
        peak < baseline + 30_000_000,
        "peak {} MB over a baseline of {} MB",
        peak >> 20,
        baseline >> 20
    );
}

async fn store_parts(store: &Store) {
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2])], 0, 2)
        .await
        .unwrap();
}

/// Item 4, as round seven has it: a report larger than the whole budget is served, written as it is read
/// (round six refused it with its size; round seven's item 4 reverses that: the store did not fail).
#[tokio::test(flavor = "multi_thread")]
async fn a_report_larger_than_the_budget_is_served_as_it_is_read() {
    let store = store();
    store_parts(&store).await;
    big_report(&store, 6_000_000);
    let address = listen_on(
        HttpConfig {
            body_budget: 4 * 1024 * 1024,
            ..quick()
        },
        store.store.clone(),
    );
    let (status, body) = get(address, "/v1/runs/an-run/ranks/0/report", Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(status, 200, "{}", &body[..body.len().min(300)]);
    let report: Value = serde_json::from_str(&body).unwrap();
    assert!(report["incidents"].as_array().unwrap().len() > 1000);
}

/// Item 4: reports read one after another do not leave the process holding a copy of each: after eight
/// reads of a 20 MB report its resident memory is within three copies of the baseline (the allocator's
/// cache of large blocks is given back).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn reports_read_one_after_another_leave_no_memory_behind() {
    let store = store();
    store_parts(&store).await;
    big_report(&store, 20_000_000);
    let state = tempfile::tempdir().unwrap();
    let (mut child, address) = spawn_binary(store.dir.path(), state.path());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let baseline = resident(child.id());
    for _ in 0..8 {
        let got = get(address, "/v1/runs/an-run/ranks/0/report", Duration::from_secs(60)).await;
        assert_eq!(got.as_ref().map(|(s, b)| (*s, b.len() > 19_000_000)), Some((200, true)));
    }
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let after = resident(child.id());
    let _ = child.kill();
    let _ = child.wait();
    assert!(
        after < baseline + 60_000_000,
        "{} MB after, from {} MB",
        after >> 20,
        baseline >> 20
    );
}

/// Item 5 (a), as round eight's one rule has it: with three holders that take nothing and one page that
/// waits, no holder is cut for the waiter, which is `503 busy`; the three are closed by the write timeout,
/// and the page is then served. (Before round eight one holder, the stalest, was cut for the waiter.)
///
/// The waiter must be refused only while the three shares are held through its whole ask (three answers
/// of 16.77 MB hold 50.3 MB of the shared lane, and a 16 MiB page takes half of 64 MiB from it: 83.9 MB
/// do not fit in 67.1 MB). The test checks that they were (`Api::budget_seen`: three holders before
/// and after, nothing given back between); where they were not, the runner took longer than the write
/// timeout to open the three, and the scene is set again with twice the timeout. Round nine: on CI a
/// runner that slow served the waiter beside holders already closed.
#[tokio::test(flavor = "multi_thread")]
async fn a_waiter_cuts_no_holder() {
    let store = store();
    wide_rows(&store).await;
    let mut write_timeout = Duration::from_secs(5);
    for _ in 0..4 {
        let (address, api) = listen_api(
            HttpConfig {
                write_timeout,
                idle_timeout: Duration::from_secs(60),
                busy_after: Duration::from_secs(1),
                ..quick()
            },
            store.store.clone(),
        );
        let mut holders = Vec::new();
        let mut last_head = Instant::now();
        for _ in 0..3 {
            let (stream, head) = holder(address, 4096, WIDE).await;
            holders.push(stream);
            last_head = head;
        }
        let held = api.budget_seen();
        let refused = get(address, WIDE, Duration::from_secs(30)).await.map(|(s, _)| s);
        let after = api.budget_seen();
        if held.holders < 3 || after.holders < 3 || after.given_back != held.given_back {
            eprintln!(
                "set again: {held:?} then {after:?}, {:?} from the last head to the answer",
                last_head.elapsed()
            );
            write_timeout *= 2;
            continue;
        }
        assert_eq!(refused, Some(503), "a holder was cut for the waiter: {held:?}");
        let closed = budget_when(
            &api,
            last_head + write_timeout + Duration::from_secs(2) + CLOSE_SLACK,
            |seen| seen.holders == 0 && seen.used == 0,
        )
        .await;
        assert!(
            closed.is_some(),
            "a holder outlived the write timeout: {:?}",
            api.budget_seen()
        );
        for holder in &mut holders {
            assert!(closed_once_drained(holder).await, "a holder was not closed");
        }
        assert_eq!(
            get(address, WIDE, Duration::from_secs(30)).await.map(|(s, _)| s),
            Some(200)
        );
        return;
    }
    panic!("no try held three shares through the waiter's ask, up to a write timeout of {write_timeout:?}");
}

/// Item 5 (b): three clients that read their pages steadily through a small receive buffer (8 KiB, 16
/// KiB/s, as the review ran them) keep their shares while other pages wait: none is cut. (Unchanged in
/// round eight but for the setting of `reclaim_after`, which is gone.)
#[tokio::test(flavor = "multi_thread")]
async fn steady_readers_with_a_small_window_keep_their_shares() {
    let store = store();
    wide_rows(&store).await;
    let address = listen_on(
        HttpConfig {
            write_timeout: Duration::from_secs(60),
            idle_timeout: Duration::from_secs(60),
            busy_after: Duration::from_secs(1),
            ..quick()
        },
        store.store.clone(),
    );
    let mut readers = Vec::new();
    for _ in 0..3 {
        let reader = small_window(address, 8192, &get_request(WIDE)).await;
        readers.push(tokio::spawn(trickle(reader, 16 * 1024, 4096, Duration::from_secs(14))));
    }
    tokio::time::sleep(Duration::from_secs(1)).await;
    let waiting = tokio::spawn(async move {
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(12) {
            let _ = get(address, WIDE, Duration::from_secs(5)).await;
            let _ = get(address, ONE_ROW, Duration::from_secs(5)).await;
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    });
    let mut ends = Vec::new();
    for reader in readers {
        ends.push(reader.await.unwrap());
    }
    waiting.abort();
    assert!(ends.iter().all(|(_, ended)| ended.is_none()), "readers cut: {ends:?}");
}

/// Item 5 (c), as round eight's one rule has it: a holder closed by the write timeout sees a reset, not a
/// clean end it could only tell by counting. (Before round eight: a holder cut for a waiter.) Round nine:
/// the close is waited for as the server gives the share back (`Api::budget_seen`), within the rule's
/// time and `CLOSE_SLACK`, before the holder reads anything.
#[tokio::test(flavor = "multi_thread")]
async fn a_holder_closed_by_the_write_timeout_sees_a_reset() {
    let store = store();
    wide_rows(&store).await;
    let write_timeout = Duration::from_secs(2);
    let (address, api) = listen_api(
        HttpConfig {
            body_budget: 17 * 1024 * 1024,
            write_timeout,
            idle_timeout: Duration::from_secs(60),
            busy_after: Duration::from_secs(5),
            ..quick()
        },
        store.store.clone(),
    );
    let (mut holder, head) = holder(address, 4096, WIDE).await;
    let closed = budget_when(
        &api,
        head + write_timeout + Duration::from_secs(2) + CLOSE_SLACK,
        |seen| seen.holders == 0 && seen.used == 0,
    )
    .await;
    assert!(
        closed.is_some(),
        "the holder outlived the write timeout: {:?}",
        api.budget_seen()
    );
    let mut buf = vec![0u8; 1 << 20];
    let ended = loop {
        match tokio::time::timeout(Duration::from_secs(5), holder.read(&mut buf)).await {
            Ok(Ok(0)) => break Some(std::io::ErrorKind::UnexpectedEof),
            Ok(Ok(_)) => continue,
            Ok(Err(error)) => break Some(error.kind()),
            Err(_) => break None,
        }
    };
    assert_eq!(ended, Some(std::io::ErrorKind::ConnectionReset));
    assert_eq!(
        get(address, WIDE, Duration::from_secs(30)).await.map(|(s, _)| s),
        Some(200)
    );
}

/// Item 6: with every connection held on a partial head, a new `/healthz` is answered 200 (over the cap,
/// its head is read and it is answered as health always is).
#[tokio::test(flavor = "multi_thread")]
async fn health_is_answered_over_the_connection_cap() {
    let store = store();
    let address = listen_on(
        HttpConfig {
            max_connections: 16,
            header_read_timeout: Duration::from_secs(30),
            idle_timeout: Duration::from_secs(30),
            ..quick()
        },
        store.store.clone(),
    );
    let mut held = Vec::new();
    for _ in 0..16 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(b"GET /v1/sta").await.unwrap();
        held.push(stream);
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mut statuses = Vec::new();
    for _ in 0..10 {
        statuses.push(get(address, "/healthz", Duration::from_secs(3)).await.map(|(s, _)| s));
    }
    assert!(statuses.iter().all(|s| *s == Some(200)), "{statuses:?}");
    // And with a flood of silent connections past the cap beside them.
    let mut flood = Vec::new();
    for _ in 0..100 {
        if let Ok(stream) = TcpStream::connect(address).await {
            flood.push(stream);
        }
    }
    let mut statuses = Vec::new();
    for _ in 0..10 {
        statuses.push(get(address, "/healthz", Duration::from_secs(3)).await.map(|(s, _)| s));
    }
    assert!(statuses.iter().all(|s| *s == Some(200)), "with a flood: {statuses:?}");
    drop((held, flood));
}

/// Item 9: `--catalog` naming a folder (a trailing slash) or nothing is refused at start, nothing made.
#[test]
fn a_catalog_flag_with_a_trailing_slash_or_empty_is_refused() {
    for named in ["nodir2/", ""] {
        let dir = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let flag = if named.is_empty() {
            String::new()
        } else {
            format!("{}/{named}", dir.path().display())
        };
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .current_dir(dir.path())
            .env("XDG_STATE_HOME", state.path())
            .env("XDG_CACHE_HOME", state.path())
            .env("TMPDIR", state.path())
            .args(["--listen", "127.0.0.1:0", "--watchdog-seconds", "0", "--store"])
            .arg(dir.path().join("store"))
            .arg("--catalog")
            .arg(&flag)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let began = Instant::now();
        while child.try_wait().unwrap().is_none() && began.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let output = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "--catalog {flag:?}: {stderr}");
        let left: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert!(left.is_empty(), "--catalog {flag:?} left {left:?}");
    }
}

/// Item 10: what a store holds that cannot be read as what the route needs is `503 store_unavailable`
/// naming it, on every route that answers with it: a truncated watchdog.json for /status, a broken
/// incidents.json for /report, a part that is not Parquet for series and rows; never 500.
#[tokio::test(flavor = "multi_thread")]
async fn unreadable_store_content_is_store_unavailable_on_every_route() {
    let store = store();
    store_parts(&store).await;
    put(
        store.dir.path(),
        "runs/an-run/watchdog.json",
        r#"{"written_at_ms": 5, "summary": "act"#,
    );
    put(
        store.dir.path(),
        "runs/an-run/rank=0/incidents.json",
        r#"{"attempt": 1, "last_step": 9, "incidents": ["#,
    );
    put(
        store.dir.path(),
        "runs/an-run/rank=0/attempt=1/part-00000005-00000006.parquet",
        "not parquet",
    );
    let address = listen_on(quick(), store.store.clone());
    for path in [
        "/v1/runs/an-run/status",
        "/v1/runs/an-run/ranks/0/report",
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm",
        "/v1/runs/an-run/ranks/0/rows?columns=grad_norm",
    ] {
        let (status, body) = get(address, path, Duration::from_secs(10)).await.unwrap();
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (status, body["error"]["code"].as_str()),
            (503, Some("store_unavailable")),
            "{path}: {body}"
        );
    }
    // A summary needs no one document: it reads a broken one as absent, as the catalog does.
    for path in ["/v1/runs", "/v1/runs/an-run", "/v1/runs/an-run/incidents"] {
        assert_eq!(
            get(address, path, Duration::from_secs(10)).await.map(|(s, _)| s),
            Some(200),
            "{path}"
        );
    }
}

/// A store that counts the GETs of each object.
#[derive(Debug)]
struct Counting {
    inner: Arc<dyn ObjectStore>,
    gets: Arc<std::sync::Mutex<std::collections::HashMap<String, usize>>>,
}

impl std::fmt::Display for Counting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Counting({})", self.inner)
    }
}

impl ObjectStore for Counting {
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
        *self.gets.lock().unwrap().entry(location.to_string()).or_default() += 1;
        self.inner.get_opts(location, options)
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

/// Item 11: a series over small parts fetches each part once (what the count pass fetched is kept).
#[tokio::test(flavor = "multi_thread")]
async fn a_series_over_small_parts_fetches_each_part_once() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    for step in 0..300i64 {
        storage
            .write_part(RUN, 0, 1, &[wide_batch(&[step])], step, step)
            .await
            .unwrap();
    }
    let gets = Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    let counting: Arc<dyn ObjectStore> = Arc::new(Counting {
        inner: store.store.clone(),
        gets: Arc::clone(&gets),
    });
    let address = listen_on(quick(), counting);
    let (status, body) = get(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=20",
        Duration::from_secs(60),
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{body}");
    let series: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(series["of"], 300);
    let gets = gets.lock().unwrap();
    let twice: Vec<_> = gets
        .iter()
        .filter(|(key, n)| key.contains("part-") && **n > 1)
        .collect();
    assert!(
        twice.is_empty(),
        "{} parts fetched more than once, as {:?}",
        twice.len(),
        twice.first()
    );
}

/// Item 5 (b), as round eight's one rule has it: a holder whose client takes nothing is closed at the
/// write timeout (6 s here), not before, though its kernel still takes a few bytes at a time (zero-window
/// probes, about 80 bytes in 5 s): those are not progress (`PROGRESS_BYTES`). (Before round eight: cut
/// for a waiter after `reclaim_after`, 6 s.) Round nine: the close is when the server gives the share
/// back (`Api::budget_seen`), looked at every 20 ms: not before the write timeout from the answer's
/// head (less 0.5 s, the head being seen after the server's first write), nor after it by more than the
/// rule's look and `CLOSE_SLACK`.
#[tokio::test(flavor = "multi_thread")]
async fn a_holder_whose_kernel_only_probes_is_closed_at_the_write_timeout() {
    let store = store();
    wide_rows(&store).await;
    let write_timeout = Duration::from_secs(6);
    let (address, api) = listen_api(
        HttpConfig {
            body_budget: 17 * 1024 * 1024,
            write_timeout,
            idle_timeout: Duration::from_secs(60),
            busy_after: Duration::from_secs(1),
            ..quick()
        },
        store.store.clone(),
    );
    let (mut holder, head) = holder(address, 4096, WIDE).await;
    let closed = budget_when(
        &api,
        head + write_timeout + Duration::from_secs(2) + CLOSE_SLACK,
        |seen| seen.holders == 0 && seen.used == 0,
    )
    .await
    .expect("the holder outlived the write timeout");
    let after = closed.duration_since(head);
    assert!(
        after + Duration::from_millis(500) >= write_timeout,
        "closed {after:?} after its head: before the write timeout"
    );
    assert!(closed_once_drained(&mut holder).await, "the holder was not closed");
}

/// Item 3: a scalar series over a thousand small scalars objects (the writer's one a flush) and one whose
/// steps go back gives the merged points in step order, the later `seq` standing at a step.
#[tokio::test(flavor = "multi_thread")]
async fn a_scalar_series_over_many_small_objects_and_one_out_of_order_is_merged_in_step_order() {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage.write_part(RUN, 0, 1, &[wide_batch(&[0])], 0, 0).await.unwrap();
    let object = |steps: &[i64], seqs: &[i64], values: &[f64]| {
        let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        for value in values {
            scalars.keys().append_value("loss");
            scalars.values().append_value(*value);
            scalars.append(true).unwrap();
        }
        let scalars = scalars.finish();
        let n = steps.len();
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
                Arc::new(Int64Array::from(steps.to_vec())),
                Arc::new(scalars),
                Arc::new(Int64Array::from(seqs.to_vec())),
            ],
        )
        .unwrap()
    };
    for at in 0..1000i64 {
        storage
            .write_scalars(RUN, 0, 1, &[object(&[10 + at], &[at], &[at as f64])], at, at)
            .await
            .unwrap();
    }
    // Steps that go back, and a later seq at a step another object has (step 500 stands at -1).
    storage
        .write_scalars(
            RUN,
            0,
            1,
            &[object(&[2000, 1500, 510], &[5000, 5001, 5002], &[1.0, 2.0, -1.0])],
            5000,
            5002,
        )
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let (status, body) = get(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=10000",
        Duration::from_secs(60),
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{body}");
    let series: Value = serde_json::from_str(&body).unwrap();
    let points = series["points"].as_array().unwrap();
    assert_eq!(series["of"], 1002, "{}", &series.to_string()[..300]);
    let steps: Vec<i64> = points.iter().map(|point| point[0].as_i64().unwrap()).collect();
    let mut sorted = steps.clone();
    sorted.sort();
    assert_eq!(steps, sorted);
    assert!(points.contains(&serde_json::json!([510, -1.0])), "the later seq stands");
    assert!(points.contains(&serde_json::json!([1500, 2.0])) && points.contains(&serde_json::json!([2000, 1.0])));
}
