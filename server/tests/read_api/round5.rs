//! Lane AN-2, round five: the third review of the read API. Each test was run failing on the round-four
//! join (`b7947bb`) before its fix, but where the report says otherwise.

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
use tensorquill_server::http::{self, Api, BudgetSeen, HttpConfig};
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const RUN: &str = "an-run";

const STATUS: &[u8] = b"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";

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

/// A server on a port of its own, with its `Api` kept to look at what the budget holds.
fn listen_api(config: HttpConfig, store: Arc<dyn ObjectStore>) -> (SocketAddr, Arc<Api>) {
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let api = Arc::new(Api::new(config, store, "".into()));
    std::mem::forget(http::start(listener, Arc::clone(&api)).unwrap());
    (address, api)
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

/// What a runner slower than this Mac may add, by its scheduling, to the write timeout's look once a second
/// and to the drop of the answer it closes (round nine; see the round-six file's `CLOSE_SLACK`).
const CLOSE_SLACK: Duration = Duration::from_secs(10);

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

/// The server binary on `store` with the read API on a free port, its catalog off; its process, and the
/// read API's address.
// The caller kills and waits for the process it is given.
#[allow(clippy::zombie_processes)]
fn spawn_binary(store: &FsPath, state: &FsPath) -> (std::process::Child, SocketAddr) {
    use std::io::BufRead;
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state)
        .env("XDG_CACHE_HOME", state)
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

/// The sizes of every file under `dir`.
fn walk(dir: &FsPath) -> Vec<u64> {
    let mut sizes = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let meta = entry.metadata().unwrap();
        if meta.is_dir() {
            sizes.extend(walk(&entry.path()));
        } else {
            sizes.push(meta.len());
        }
    }
    sizes
}

/// A process's resident memory, in bytes (`ps`, as on Linux and macOS).
fn resident(pid: u32) -> u64 {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().unwrap_or(0) * 1024
}

/// Item 1: 120 connections that ask for a 16 MiB page each and never read it keep the server under the
/// bound the module states (`http::memory_bound`), measured on the process.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn wide_pages_nobody_reads_stay_within_the_stated_memory_bound() {
    let store = store();
    wide_rows(&store).await;
    let state = tempfile::tempdir().unwrap();
    let (mut child, address) = spawn_binary(store.dir.path(), state.path());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let baseline = resident(child.id());
    let mut stalled = Vec::new();
    for _ in 0..120 {
        // A refused connect is tried again for up to 10 s: under a build beside the test the listen queue
        // was seen full once in 20 runs (ECONNREFUSED on macOS), for about 2 s on a loaded debug build.
        let mut tries = 0;
        let mut stream = loop {
            match TcpStream::connect(address).await {
                Ok(stream) => break stream,
                Err(error) if tries < 200 => {
                    tries += 1;
                    eprintln!("connect refused, tried again: {error}");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                Err(error) => panic!("the read API takes no connection: {error}"),
            }
        };
        stream
            .write_all(
                b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            )
            .await
            .unwrap();
        stalled.push(stream);
    }
    let mut peak = 0;
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(8) {
        peak = peak.max(resident(child.id()));
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let _ = child.kill();
    let _ = child.wait();

    let largest = walk(store.dir.path()).into_iter().max().unwrap_or(0);
    let bound = http::memory_bound(&HttpConfig::default(), 4 * (largest as usize + 256 * 20_100)) as u64;
    eprintln!(
        "baseline {} MB, peak {} MB, bound {} MB",
        baseline >> 20,
        peak >> 20,
        bound >> 20
    );
    assert!(
        peak <= baseline + bound,
        "peak {} MB over a baseline of {} MB, against a bound of {} MB",
        peak >> 20,
        baseline >> 20,
        bound >> 20
    );
    drop(stalled);
}

/// Item 2: requests sent in one write and then a half-close are each answered before the end.
#[tokio::test(flavor = "multi_thread")]
async fn pipelined_requests_then_a_half_close_are_each_answered() {
    let store = store();
    wide_rows(&store).await;
    let address = listen_on(quick(), store.store.clone());
    let read_all = |mut stream: TcpStream| async move {
        let mut seen = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(60), stream.read_to_end(&mut seen)).await;
        seen
    };
    for n in [2usize, 5, 10, 50, 500] {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(&STATUS.repeat(n)).await.unwrap();
        stream.shutdown().await.unwrap();
        let seen = read_all(stream).await;
        let answers = String::from_utf8_lossy(&seen).matches("HTTP/1.1 200").count();
        assert_eq!(answers, n, "{n} pipelined");
    }
    let page = b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=40 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(&page.repeat(20)).await.unwrap();
    stream.shutdown().await.unwrap();
    let seen = read_all(stream).await;
    assert_eq!(
        String::from_utf8_lossy(&seen).matches("HTTP/1.1 200").count(),
        20,
        "20 pipelined wide pages"
    );
    // One request and a half-close: its whole page.
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    stream.shutdown().await.unwrap();
    let seen = read_all(stream).await;
    let text = String::from_utf8_lossy(&seen).to_string();
    let body = text.split_once("\r\n\r\n").unwrap().1;
    let page: Value = serde_json::from_str(body).unwrap_or_else(|_| panic!("a cut page of {} bytes", body.len()));
    assert!(page["rows"].as_array().unwrap().len() > 100);
}

/// One run's single part of `n` rows, `step` and `grad_norm` and a `scalars` map with `loss`.
fn long_batch(n: i64) -> RecordBatch {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for step in 0..n {
        scalars.keys().append_value("loss");
        scalars.values().append_value(step as f64);
        scalars.append(true).unwrap();
    }
    let scalars = scalars.finish();
    let n = n as usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("scalars", scalars.data_type().clone(), true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from((0..n as i64).collect::<Vec<_>>())),
            Arc::new(Float64Array::from(
                (0..n as i64).map(|step| step as f64).collect::<Vec<_>>(),
            )),
            Arc::new(scalars),
        ],
    )
    .unwrap()
}

/// Item 4: a series of 1,200,000 points is read whole: `of` is every point in range, the last point is
/// kept, and nothing says it was cut; a logged scalar's scalar-only points beyond the training rows are
/// in it, the last point among them.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_series_is_read_whole_and_its_scalar_only_points_are_in_it() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    const N: i64 = 1_200_000;
    storage.write_part(RUN, 0, 1, &[long_batch(N)], 0, N - 1).await.unwrap();
    // A scalar-only object: steps 5 and 1,300,000.
    {
        use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
        let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        for value in [-1.0, -2.0] {
            scalars.keys().append_value("loss");
            scalars.values().append_value(value);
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
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![RUN; 2])),
                Arc::new(Int32Array::from(vec![0; 2])),
                Arc::new(Int64Array::from(vec![1; 2])),
                Arc::new(Int64Array::from(vec![5, 1_300_000])),
                Arc::new(scalars),
                Arc::new(Int64Array::from(vec![0, 1])),
            ],
        )
        .unwrap();
        storage.write_scalars(RUN, 0, 1, &[batch], 0, 1).await.unwrap();
    }
    let address = listen_on(
        HttpConfig {
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let get = |path: String| async move {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(120)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()
    };
    let series = get("/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=20".into()).await;
    assert_eq!(series["of"], N, "{series}");
    assert!(series.get("truncated").is_none(), "{series}");
    let points = series["points"].as_array().unwrap();
    assert!(points.len() <= 20);
    assert_eq!(points.last().unwrap()[0], N - 1);
    assert_eq!(points.first().unwrap()[0], 0);
    let scalar = get("/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=20".into()).await;
    assert_eq!(scalar["of"], N + 1, "{scalar}");
    let points = scalar["points"].as_array().unwrap();
    assert_eq!(points.last().unwrap(), &serde_json::json!([1_300_000, -2.0]));
    // The lowest value of the first bucket is the scalar-only point at step 5, which stands over the
    // training value there.
    assert!(points.contains(&serde_json::json!([5, -1.0])), "{scalar}");
}

/// Item 5, as round eight's one rule has it: a client that takes nothing keeps its share of the bodies'
/// budget until the write timeout closes it; a wide page that waits meanwhile is `503 busy`, and served
/// once the share is back. (Before round eight the holder was cut after `reclaim_after`, 1 s, for the
/// waiting page.)
///
/// Round nine: the holder has default buffers, so its kernel takes 1.2 to 2.6 MB of the answer at once
/// (loopback, this Mac, 40 runs) and the write timeout counts from then: the close came 4.002 to 4.006 s
/// after the answer's head. The waiter is refused only while the share is held through its ask (checked:
/// `Api::budget_seen`, one holder before and after and nothing given back between: the holder holds 7.8
/// MB of the overdraft lane, and a 16 MiB page needs 25.8 MB of it, more than the 17.8 MB lane holds); the
/// close is waited for as the share comes back, within the rule's time and `CLOSE_SLACK`; and the holder
/// is then seen closed by reading until its end, which must come before the whole answer. Where the share
/// was not held through the ask (a runner slower than the timeout), the scene is set again with twice it.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_takes_nothing_keeps_its_budget_until_the_write_timeout() {
    let store = store();
    wide_rows(&store).await;
    let mut write_timeout = Duration::from_secs(4);
    for _ in 0..4 {
        let (address, api) = listen_api(
            HttpConfig {
                body_budget: 17 * 1024 * 1024,
                busy_after: Duration::from_secs(1),
                write_timeout,
                idle_timeout: Duration::from_secs(60),
                ..quick()
            },
            store.store.clone(),
        );
        const WIDE: &[u8] =
            b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        let ask = || async {
            let mut waiting = TcpStream::connect(address).await.unwrap();
            waiting.write_all(WIDE).await.unwrap();
            let mut head = vec![0u8; 12];
            let _ = tokio::time::timeout(Duration::from_secs(20), waiting.read_exact(&mut head)).await;
            String::from_utf8_lossy(&head).to_string()
        };
        let mut idle = TcpStream::connect(address).await.unwrap();
        idle.write_all(WIDE).await.unwrap();
        let mut first = [0u8; 12];
        let _ = tokio::time::timeout(Duration::from_secs(30), async {
            while idle.peek(&mut first).await.unwrap_or(12) < 12 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        let head = Instant::now();
        assert!(
            first.starts_with(b"HTTP/1.1 200"),
            "{:?}",
            String::from_utf8_lossy(&first)
        );
        let held = api.budget_seen();
        let refused = ask().await;
        let after = api.budget_seen();
        if held.holders != 1 || after.holders != 1 || after.given_back != held.given_back {
            // The share came back before or during the ask: this runner took longer than the write timeout to
            // ask; the scene is set again with twice the timeout.
            write_timeout *= 2;
            continue;
        }
        assert!(
            refused.starts_with("HTTP/1.1 503"),
            "while the share was held: {refused:?} {held:?}"
        );
        let closed = budget_when(
            &api,
            head + write_timeout + Duration::from_secs(2) + CLOSE_SLACK,
            |seen| seen.holders == 0 && seen.used == 0 && seen.over == 0,
        )
        .await;
        assert!(
            closed.is_some(),
            "the client that took nothing kept its share: {:?}",
            api.budget_seen()
        );
        assert!(
            closed_once_drained(&mut idle).await,
            "the client that took nothing was never closed"
        );
        let served = ask().await;
        assert!(
            served.starts_with("HTTP/1.1 200"),
            "once the share was back: {served:?}"
        );
        return;
    }
    panic!("no try held the share through the waiter's ask, up to a write timeout of {write_timeout:?}");
}

/// Item 6: `--catalog PATH` whose folder does not exist is refused, and no folder is made.
#[test]
fn a_catalog_path_whose_folder_is_missing_is_refused_and_nothing_is_made() {
    let dir = tempfile::tempdir().unwrap();
    let named = dir.path().join("missing/a/b/cat.sqlite");
    let state = tempfile::tempdir().unwrap();
    let mut output = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state.path())
        .env("XDG_CACHE_HOME", state.path())
        .args(["--listen", "127.0.0.1:0", "--watchdog-seconds", "0", "--store"])
        .arg(dir.path().join("store"))
        .arg("--catalog")
        .arg(&named)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // A server that starts is stopped after ten seconds: it was not refused.
    let began = Instant::now();
    while output.try_wait().unwrap().is_none() && began.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = output.kill();
    let output = output.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("missing"), "{stderr}");
    assert!(!dir.path().join("missing").exists(), "the folder chain was made");
    assert!(!dir.path().join("store").exists(), "the store was written");
}

/// A part of `grad_norm` only: `values[i]` at `steps[i]`, of `attempt`.
fn steps_batch(attempt: i64, steps: &[i64], values: &[f64]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
    ]));
    let n = steps.len();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![attempt; n])),
            Arc::new(Int64Array::from(steps.to_vec())),
            Arc::new(Float64Array::from(values.to_vec())),
        ],
    )
    .unwrap()
}

/// GET `path` on a connection of its own: the body as JSON, which must be a 200.
async fn json_of(address: SocketAddr, path: &str) -> Value {
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let (status, body) = answer(&mut stream, Duration::from_secs(20)).await.unwrap();
    assert_eq!(status, 200, "{path}: {body}");
    serde_json::from_str(&body).unwrap()
}

fn steps_of(series: &Value) -> Vec<i64> {
    series["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|point| point[0].as_i64().unwrap())
        .collect()
}

/// Item 4: a part whose rows are out of step order, or two parts of one attempt that hold a step twice,
/// are read with every point held (the streaming pass notices the order is broken), and `of` counts the
/// points the body was downsampled from.
#[tokio::test(flavor = "multi_thread")]
async fn a_series_out_of_order_or_with_a_step_twice_is_read_held_and_its_of_is_its_points() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    let shuffled = [5i64, 6, 7, 8, 9, 0, 1, 2, 3, 4];
    let values: Vec<f64> = shuffled.iter().map(|step| *step as f64).collect();
    storage
        .write_part(RUN, 0, 1, &[steps_batch(1, &shuffled, &values)], 0, 9)
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let whole = json_of(address, "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=100").await;
    assert_eq!(
        (whole["of"].clone(), steps_of(&whole)),
        (serde_json::json!(10), (0..10).collect::<Vec<_>>()),
        "{whole}"
    );
    let few = json_of(address, "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=5").await;
    assert_eq!(
        (few["of"].clone(), few["buckets"].clone(), steps_of(&few)),
        (serde_json::json!(10), serde_json::json!(1), vec![0, 9]),
        "{few}"
    );
    // A step twice: two parts of one attempt, part-10-14 and part-14-18.
    storage
        .write_part(RUN, 1, 1, &[steps_batch(1, &[10, 11, 12, 13, 14], &[1.0; 5])], 10, 14)
        .await
        .unwrap();
    storage
        .write_part(RUN, 1, 1, &[steps_batch(1, &[14, 15, 16, 17, 18], &[2.0; 5])], 14, 18)
        .await
        .unwrap();
    let twice = json_of(address, "/v1/runs/an-run/ranks/1/series?kind=grad_norm&points=100").await;
    assert_eq!(twice["of"], 10, "{twice}");
    assert_eq!(steps_of(&twice), [10, 11, 12, 13, 14, 14, 15, 16, 17, 18], "{twice}");
}

/// Item 4: with two attempts, a series reads the resolved points (the first attempt cut where the second
/// begins) and with `attempts=all` every attempt's, in the attempts' order; `of` is each one's count,
/// downsampled or not.
#[tokio::test(flavor = "multi_thread")]
async fn a_series_of_two_attempts_streams_the_resolved_points_and_every_attempts() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    let first: Vec<i64> = (0..10).collect();
    let second: Vec<i64> = (5..15).collect();
    storage
        .write_part(
            RUN,
            0,
            1,
            &[steps_batch(
                1,
                &first,
                &first.iter().map(|s| *s as f64).collect::<Vec<_>>(),
            )],
            0,
            9,
        )
        .await
        .unwrap();
    storage
        .write_part(
            RUN,
            0,
            2,
            &[steps_batch(
                2,
                &second,
                &second.iter().map(|s| 100.0 + *s as f64).collect::<Vec<_>>(),
            )],
            5,
            14,
        )
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let resolved = json_of(address, "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=100").await;
    assert_eq!(resolved["of"], 15, "{resolved}");
    assert_eq!(steps_of(&resolved), (0..15).collect::<Vec<_>>());
    assert_eq!(resolved["points"][5], serde_json::json!([5, 105.0]));
    let all = json_of(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=100&attempts=all",
    )
    .await;
    assert_eq!(all["of"], 20, "{all}");
    let points = all["points"].as_array().unwrap();
    assert_eq!(
        (points[0].clone(), points[9].clone(), points[10].clone()),
        (
            serde_json::json!([1, 0, 0.0]),
            serde_json::json!([1, 9, 9.0]),
            serde_json::json!([2, 5, 105.0])
        )
    );
    let few = json_of(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=8&attempts=all",
    )
    .await;
    assert_eq!(
        (few["of"].clone(), few["buckets"].clone()),
        (serde_json::json!(20), serde_json::json!(2)),
        "{few}"
    );
    let kept: Vec<Value> = few["points"].as_array().unwrap().clone();
    assert_eq!(kept.first().unwrap(), &serde_json::json!([1, 0, 0.0]));
    assert_eq!(kept.last().unwrap(), &serde_json::json!([2, 14, 114.0]));
}

/// Item 2: a request with a body (never one of this API's) and then a half-close is answered, and the
/// connection is closed by the header timeout: the body's bytes read as a head begun.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_with_a_body_then_a_half_close_is_answered_and_closed_at_the_header_timeout() {
    let store = store();
    let address = listen_on(quick(), store.store.clone());
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"POST /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 5\r\n\r\nhello")
        .await
        .unwrap();
    stream.shutdown().await.unwrap();
    let began = Instant::now();
    let mut seen = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut seen)).await;
    let text = String::from_utf8_lossy(&seen).to_string();
    assert!(text.starts_with("HTTP/1.1 405"), "{text}");
    assert!(
        began.elapsed() < Duration::from_secs(4),
        "closed after {:?}",
        began.elapsed()
    );
}
