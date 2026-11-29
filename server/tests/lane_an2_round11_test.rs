//! Lane AN-2, round eleven: the folder reader's progress in the read API (the folder route's D9 and F1). A
//! server started with `--records` answers `/v1/status` with `records`: its totals, the ranks behind and the
//! files listed and not read; every other server's `/v1/status` has no such key.

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arrow::record_batch::RecordBatch;
use serde_json::Value;
use tensorquill_server::catalog::place::FsKind;
use tensorquill_server::folder::offset::OffsetStore;
use tensorquill_server::folder::sink::{FolderSink, RankKey, RankRows, SinkError};
use tensorquill_server::folder::to_ingest_fr4::Fr4Sink;
use tensorquill_server::folder::{run, FolderConfig, Progress};
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::storage::Storage;

const RUN: &str = "fr-prog";

fn line_of(rank: i32, step: i64) -> String {
    format!(
        "{{\"schema_version\":1,\"run_id\":\"{RUN}\",\"rank\":{rank},\"attempt\":1,\"step\":{step},\"ts\":1.5,\"grad_norm\":0.25}}\n"
    )
}

/// Real ingest behind a sink whose every batch of rows takes `delay` (a first open long enough to be looked
/// at), and that refuses every batch of the ranks in `refused` while `refusing` is set (the rank waits, as
/// for a busy ingest).
struct Slow {
    inner: Fr4Sink,
    delay: Duration,
    refused: BTreeSet<i32>,
    refusing: Arc<AtomicBool>,
}

struct SlowRows {
    inner: <Fr4Sink as FolderSink>::Rows,
    delay: Duration,
    refuse: bool,
    refusing: Arc<AtomicBool>,
}

impl RankRows for SlowRows {
    async fn put(&mut self, batch: RecordBatch, metadata: Value) -> Result<(), SinkError> {
        if self.refuse && self.refusing.load(Ordering::SeqCst) && batch.num_rows() > 0 {
            return Err(SinkError::Busy("Unavailable: no row is taken now".to_string()));
        }
        if batch.num_rows() > 0 {
            tokio::time::sleep(self.delay).await;
        }
        self.inner.put(batch, metadata).await
    }
    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.acknowledged()
    }
    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.flush().await
    }
    async fn close(self) -> Result<Option<u64>, SinkError> {
        self.inner.close().await
    }
}

impl FolderSink for Slow {
    type Rows = SlowRows;
    async fn rows(&self, key: &RankKey) -> Result<SlowRows, SinkError> {
        Ok(SlowRows {
            inner: self.inner.rows(key).await?,
            delay: self.delay,
            refuse: self.refused.contains(&key.rank),
            refusing: self.refusing.clone(),
        })
    }
    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        self.inner.beat(key, bytes).await
    }
    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.inner.end(key, end, attempt).await
    }
    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.inner.liveness(key, not_checked).await
    }
    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.inner.lines_counted(key, skipped, left_out).await
    }
    fn writers(&self, key: &RankKey, files: &[String]) {
        self.inner.writers(key, files)
    }
}

/// `GET path` on a connection of its own: the status and the body.
fn get(address: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = std::net::TcpStream::connect(address).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut answer = String::new();
    let _ = stream.read_to_string(&mut answer);
    let (head, body) = answer.split_once("\r\n\r\n").unwrap_or((&answer, ""));
    (
        head.split(' ').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0),
        body.to_string(),
    )
}

fn status_of(address: SocketAddr) -> Value {
    let (status, body) = tokio::task::block_in_place(|| get(address, "/v1/status"));
    assert_eq!(status, 200, "{body}");
    serde_json::from_str(&body).unwrap()
}

/// 80 ranks behind a sink that takes 0.5 s a batch, rank 3 refused at first: `/v1/status` answers at once with
/// `records`, every byte present and not all read, more than 50 ranks behind (`behind_more`) and the refused
/// rank among them with its `problem`, while a converted step is served; once the refusal ends, every rank is
/// caught up and the totals are the files' sizes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_first_open_s_progress_is_in_the_status_while_steps_are_served() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    let ranks = 80;
    let mut sizes = 0u64;
    for rank in 0..ranks {
        let path = records.join(format!("{RUN}.rank{rank}.jsonl"));
        let text: String = (0..40).map(|step| line_of(rank, step)).collect();
        std::fs::write(&path, &text).unwrap();
        sizes += text.len() as u64;
    }
    let objects: Arc<dyn object_store::ObjectStore> =
        Arc::new(object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap());
    let ingest = Ingest::new(
        Storage::new(objects.clone(), "".into()),
        IngestConfig {
            flush_interval: Duration::from_millis(100),
            ..IngestConfig::default()
        },
    );
    let flusher = ingest.spawn_flusher();
    let refusing = Arc::new(AtomicBool::new(true));
    let sink = Arc::new(Slow {
        inner: Fr4Sink::new(ingest.clone()),
        delay: Duration::from_millis(500),
        refused: BTreeSet::from([3]),
        refusing: refusing.clone(),
    });
    let mut config = FolderConfig::new(&records);
    config.list_interval = Duration::from_millis(50);
    config.poll_interval = Duration::from_millis(50);
    config.cores = Some(4);
    config.filesystem = Some(FsKind::Local);
    let progress = Progress::default();
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let api = Api::new(
        HttpConfig {
            store_id: Some("0123".into()),
            ..HttpConfig::default()
        },
        objects,
        "".into(),
    )
    .with_records(progress.clone());
    let server = http::start(listener, Arc::new(api)).unwrap();
    let started = Instant::now();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let reader = tokio::spawn(run(
        config,
        sink,
        Arc::new(OffsetStore::local(&store).unwrap()),
        progress,
        async {
            let _ = stopped.await;
        },
    ));
    // While the first open goes on: within 5 s of the start, every file listed and not all of it read.
    let early = loop {
        let status = status_of(address);
        let records = &status["records"];
        if records["ranks"] == ranks && records["bytes_present"] == sizes {
            break status;
        }
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "no whole listing within 5 s: {status}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    let records = &early["records"];
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(records["listings"].as_u64().unwrap() >= 1, "{records}");
    assert!(records["bytes_read"].as_u64().unwrap() < sizes, "{records}");
    let behind = records["behind"].as_array().unwrap();
    assert_eq!(behind.len(), 50, "{records}");
    assert!(records["behind_more"].as_u64().unwrap() > 0, "{records}");
    let ordered: Vec<i64> = behind.iter().map(|rank| rank["rank"].as_i64().unwrap()).collect();
    let mut sorted = ordered.clone();
    sorted.sort();
    assert_eq!(ordered, sorted, "behind is in rank order");
    // A converted step is served while the rest converts.
    let served = loop {
        let (status, body) =
            tokio::task::block_in_place(|| get(address, &format!("/v1/runs/{RUN}/ranks/0/rows?columns=grad_norm")));
        if status == 200 && body.contains("\"step\":0") {
            break status_of(address);
        }
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "no step served: {status} {body}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(
        served["records"]["caught_up"].as_u64().unwrap() < ranks as u64,
        "{}",
        served["records"]
    );
    // The refused rank is behind with its problem once the others are caught up.
    let waiting = loop {
        let status = status_of(address);
        if status["records"]["caught_up"] == ranks - 1 {
            break status;
        }
        assert!(started.elapsed() < Duration::from_secs(60), "not caught up: {status}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    let behind = waiting["records"]["behind"].as_array().unwrap();
    assert_eq!(behind.len(), 1, "{}", waiting["records"]);
    assert_eq!(behind[0]["rank"], 3);
    assert_eq!(behind[0]["run_id"], RUN);
    assert!(
        behind[0]["problem"].as_str().unwrap().contains("ingest refuses rows"),
        "{}",
        behind[0]
    );
    assert_eq!(waiting["records"]["behind_more"], 0);
    refusing.store(false, Ordering::SeqCst);
    let done = loop {
        let status = status_of(address);
        let records = &status["records"];
        if records["caught_up"] == ranks && records["bytes_stored"] == sizes {
            break status;
        }
        assert!(started.elapsed() < Duration::from_secs(120), "not stored: {status}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    let records = &done["records"];
    assert_eq!(records["bytes_present"], sizes);
    assert_eq!(records["bytes_read"], sizes);
    assert_eq!(records["behind"].as_array().unwrap().len(), 0, "{records}");
    assert_eq!(records["listed"], 0);
    stop.send(()).unwrap();
    drop(reader.await.unwrap().unwrap());
    ingest.stop([flusher]).await.unwrap();
    drop(server);
}

/// A folder for the binary under cargo's own folder for integration tests (a default store is never made under
/// a temporary folder).
fn homes() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("an2-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap()
}

struct Server {
    child: std::process::Child,
    said: Arc<Mutex<String>>,
}

impl Server {
    fn start(args: &[&str], homes: &Path) -> Server {
        use std::io::BufRead;
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .args(args)
            .env("XDG_STATE_HOME", homes.join("state"))
            .env("XDG_CACHE_HOME", homes.join("cache"))
            .env("TMPDIR", homes.join("tmp"))
            .env_remove("TENSORQUILL_TOKEN")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let said = Arc::new(Mutex::new(String::new()));
        // The readers of the binary's output are kept alive for the whole test.
        for out in [
            Box::new(child.stdout.take().unwrap()) as Box<dyn Read + Send>,
            Box::new(child.stderr.take().unwrap()),
        ] {
            let said = said.clone();
            std::thread::spawn(move || {
                for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                    said.lock().unwrap().push_str(&(line + "\n"));
                }
            });
        }
        Server { child, said }
    }

    fn address(&self) -> SocketAddr {
        let began = Instant::now();
        loop {
            let text = self.said.lock().unwrap().clone();
            if let Some(address) = text
                .lines()
                .find_map(|line| line.strip_prefix("tensorquill-server http on "))
            {
                return address.trim().parse().unwrap();
            }
            assert!(began.elapsed() < Duration::from_secs(60), "no address: {text}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn stop(mut self) -> Option<i32> {
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) };
        self.child.wait().unwrap().code()
    }
}

/// Through the binary: a server started with `--records` shows the folder's progress in `/v1/status`, its totals
/// once caught up the files' sizes; a viewer of the same store, which has no folder reader, has no `records`.
#[test]
fn only_a_records_server_s_status_has_records() {
    let dir = homes();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let mut sizes = 0u64;
    for rank in 0..3 {
        let text: String = (0..20).map(|step| line_of(rank, step)).collect();
        std::fs::write(records.join(format!("{RUN}.rank{rank}.jsonl")), &text).unwrap();
        sizes += text.len() as u64;
    }
    // A rank past the server's limit of ranks a run: listed, never read.
    std::fs::write(records.join(format!("{RUN}.rank100000.jsonl")), line_of(0, 0)).unwrap();
    let ingest = Server::start(
        &[
            "--records",
            records.to_str().unwrap(),
            "--store",
            store.to_str().unwrap(),
            "--http-listen",
            "127.0.0.1:0",
            "--flush-seconds",
            "0.2",
        ],
        dir.path(),
    );
    let address = ingest.address();
    let began = Instant::now();
    let records_seen = loop {
        let (status, body) = get(address, "/v1/status");
        assert_eq!(status, 200, "{body}");
        let value: Value = serde_json::from_str(&body).unwrap();
        if value["records"]["caught_up"] == 3 && value["records"]["bytes_stored"] == sizes {
            break value["records"].clone();
        }
        assert!(began.elapsed() < Duration::from_secs(60), "{value}");
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(records_seen["ranks"], 3);
    assert_eq!(records_seen["bytes_present"], sizes);
    assert_eq!(records_seen["bytes_read"], sizes);
    assert_eq!(records_seen["listed"], 1, "{records_seen}");
    assert_eq!(
        records_seen["listed_first"][0]["file"],
        format!("{RUN}.rank100000.jsonl")
    );
    assert!(
        records_seen["listed_first"][0]["reason"]
            .as_str()
            .unwrap()
            .contains("100000"),
        "{records_seen}"
    );
    let viewer = Server::start(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let (status, body) = get(viewer.address(), "/v1/status");
    assert_eq!(status, 200, "{body}");
    let value: Value = serde_json::from_str(&body).unwrap();
    assert!(value.get("records").is_none(), "{value}");
    assert!(value.get("catalog").is_some(), "{value}");
    assert_eq!(viewer.stop(), Some(0));
    assert_eq!(ingest.stop(), Some(0));
}
