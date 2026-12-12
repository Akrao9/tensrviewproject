//! The read API's HTTP side as the reviews of lane AN-2 found it, rounds two and four to seven: the helpers the
//! tests share, and the tests by what they hold. Each test's doc names its review item, and the comment above a
//! run of tests names the review it came from and the tree it was run failing on.

use std::fmt;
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
use serde_json::{json, Value};
use tensorquill_server::http::{self, Api, BudgetSeen, HttpConfig};
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::lane_aa3_support;

// --- Lane AN-2, round two: the findings of the review of round one, each a test written before its fix.

const RUN: &str = "an-run";

struct Store {
    dir: tempfile::TempDir,
    store: Arc<dyn ObjectStore>,
}

fn bare_store() -> Store {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    Store { dir, store }
}

async fn listen(store: &Store) -> SocketAddr {
    let config = HttpConfig {
        store_id: Some("0123".into()),
        protocol: 5,
        ..HttpConfig::default()
    };
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(Api::new(config, store.store.clone(), "".into()))).unwrap());
    address
}

async fn raw(address: SocketAddr, request: &str) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(20), stream.read_to_end(&mut answer)).await;
    let answer = String::from_utf8_lossy(&answer).to_string();
    let Some((head, body)) = answer.split_once("\r\n\r\n") else {
        return (0, answer);
    };
    let status = head.split(' ').nth(1).and_then(|code| code.parse().ok()).unwrap_or(0);
    (status, body.to_string())
}

async fn get_closed(address: SocketAddr, path: &str) -> (u16, String) {
    raw(
        address,
        &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
    )
    .await
}

fn code(body: &str) -> Value {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|body| body.get("error").map(|e| e["code"].clone()))
        .unwrap_or(Value::Null)
}

/// A rank of 1,200 rows in three parts of 400, each row with a string of 20,000 bytes: about 24 MB of
/// JSON for a scan of every row.
async fn wide_blob_rows(store: &Store) {
    use arrow::array::{Int32Array, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    let storage = tensorquill_server::storage::Storage::new(store.store.clone(), "".into());
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("blob", DataType::Utf8, true),
    ]));
    for first in [0i64, 400, 800] {
        let steps: Vec<i64> = (first..first + 400).collect();
        let blobs: Vec<String> = steps.iter().map(|step| format!("{step:08}").repeat(2_500)).collect();
        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![RUN; 400])),
                Arc::new(Int32Array::from(vec![0; 400])),
                Arc::new(Int64Array::from(vec![1; 400])),
                Arc::new(Int64Array::from(steps)),
                Arc::new(StringArray::from(blobs)),
            ],
        )
        .unwrap();
        storage
            .write_part(RUN, 0, 1, &[batch], first, first + 399)
            .await
            .unwrap();
    }
}

// --- Lane AN-2, round four: the second review of the read API. Each test was run failing on the round-three tree
// (`554c310`) before its fix, but where the report says otherwise.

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

// --- Lane AN-2, round five: the third review of the read API. Each test was run failing on the round-four join
// (`b7947bb`) before its fix, but where the report says otherwise.

/// A process's resident memory, in bytes (`ps`, as on Linux and macOS).
fn resident(pid: u32) -> u64 {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().unwrap_or(0) * 1024
}

// --- Lane AN-2, round six: the fourth review of the read API. Each test was run failing on the round-five join
// (`a54b24b`) before its fix, but where the report says otherwise.

fn get_request(path: &str) -> Vec<u8> {
    format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").into_bytes()
}

/// GET `path` on a connection of its own: its status and body.
async fn get(address: SocketAddr, path: &str, within: Duration) -> Option<(u16, String)> {
    let mut stream = TcpStream::connect(address).await.ok()?;
    stream.write_all(&get_request(path)).await.ok()?;
    answer(&mut stream, within).await
}

/// `/healthz`'s bound in these tests: four times the worst seen in a debug build under a build beside it
/// (50 ms, Nov 28, 2026); the requirement's 100 ms is measured on a release build (the report's figures).
const HEALTH_BOUND: Duration = Duration::from_millis(200);

/// The server binary on `store` with the read API on a free port, its catalog off: its process and the
/// read API's address.
// The caller kills and waits for the process it is given.
#[allow(clippy::zombie_processes)]
fn spawn_binary_with_tmpdir(store: &FsPath, state: &FsPath) -> (std::process::Child, SocketAddr) {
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

mod body_budget;
mod connections;
mod pages;
mod planning;
mod reports_and_health;
mod series;
mod start_and_stop;
