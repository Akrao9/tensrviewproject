//! Lane AP-2 of wave AP: a run that finished cleanly must not be left with a `watchdog.json` that
//! says its rank has no steps.
//!
//! - AO-02: a batch taken in part. `Ingest::accept` takes a batch's rows piece by piece; when a later
//!   piece cannot be taken (the quota, a write that failed, a read of the store) the error returned
//!   before the watchdog was told of the pieces already taken. The sender sends the batch again,
//!   every row taken is then not newer, and the rank's `last_step` never moves: `last_step` null,
//!   `attempt_without_steps` true and the run `unknown`, though its rows are stored.
//!
//! Until Nov 30, 2026 the tests here also read the server's own report of the rank (its detectors judged each
//! part as it was stored), and held AO-03: a report or a rebuild of the detectors pending at the stop was tried
//! once before the last status, and a run waiting for one was not let go of. The detectors went, and with them
//! AO-03 (a report now comes from the judge through the intake, which answers `503` and holds nothing when its
//! write fails, I7); what stays here is the rank's progress as the status shows it, and the part stored.
//!
//! Every wait here is for a condition, with a deadline; no test synchronises by sleeping.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::lane_aa3_support::{proved, v3_metadata};
use crate::support::schema;
use arrow::record_batch::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::{Action, FlightClient, FlightData, FlightDescriptor, PutResult};
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt, TryStreamExt};
use object_store::local::LocalFileSystem;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload,
};
use serde_json::{json, Value};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::server::serve;
use tensorquill_server::storage::Storage;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::Channel;

/// The longest any condition here is waited for.
const BOUND: Duration = Duration::from_secs(20);
/// Bytes of padding on a "16 kB" row.
const PAD: usize = 16_000;

// --- protocol 5's rows -----------------------------------------------------------------------------

fn padding(pad: usize) -> Value {
    if pad == 0 {
        Value::Null
    } else {
        json!("x".repeat(pad))
    }
}

/// A training row: row version 2, the record's version 1, `pad` bytes of padding.
fn step_row(run: &str, rank: i32, attempt: i64, step: i64, pad: usize) -> Value {
    json!({"schema_version": 2, "run_id": run, "rank": rank, "attempt": attempt, "step": step,
           "ts": step as f64, "grad_norm": 1.0, "record_version": 1, "extra_json": padding(pad)})
}

/// A whole scalar-only row (section 4.4 of `WAVE_AL_CONTRACT.md`): its `seq`, the record's version 2.
fn scalar_row(run: &str, rank: i32, attempt: i64, seq: i64, pad: usize) -> Value {
    json!({"schema_version": 2, "run_id": run, "rank": rank, "attempt": attempt, "step": seq,
           "ts": 1000.0 + seq as f64, "scalars": {"eval_loss": 1.0}, "seq": seq, "record_version": 2,
           "extra_json": padding(pad)})
}

fn steps(run: &str, rank: i32, attempt: i64, steps: std::ops::Range<i64>, pad: usize) -> Vec<Value> {
    steps.map(|step| step_row(run, rank, attempt, step, pad)).collect()
}

fn batch(rows: &[Value]) -> RecordBatch {
    let text: String = rows.iter().map(|row| format!("{row}\n")).collect();
    let mut reader = arrow::json::ReaderBuilder::new(schema())
        .with_batch_size(rows.len().max(1))
        .build(Cursor::new(text))
        .unwrap();
    let batch = reader.next().unwrap().unwrap();
    assert!(reader.next().is_none());
    batch
}

// --- a local store that can be told to fail --------------------------------------------------------

/// A local store that can be told to fail the writes of `scalars-*` objects. (Until Nov 30, 2026 it could fail
/// the reads of parts and the writes of `incidents.json` too, for the server's own detectors' rebuilds and
/// reports.)
#[derive(Debug)]
struct FaultStore {
    inner: Arc<dyn ObjectStore>,
    fail_scalar_puts: AtomicBool,
}

impl std::fmt::Display for FaultStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FaultStore({})", self.inner)
    }
}

impl FaultStore {
    fn new(root: &Path) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(LocalFileSystem::new_with_prefix(root).unwrap()),
            fail_scalar_puts: AtomicBool::new(false),
        })
    }
}

fn failure() -> object_store::Error {
    object_store::Error::Generic {
        store: "FaultStore",
        source: "the test fails this request".into(),
    }
}

impl ObjectStore for FaultStore {
    fn put_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 StorePath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<object_store::PutResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let name = location.filename().unwrap_or_default();
        if name.starts_with("scalars-") && self.fail_scalar_puts.load(Ordering::SeqCst) {
            return futures::future::err(failure()).boxed();
        }
        self.inner.put_opts(location, payload, opts)
    }

    fn put_multipart_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 StorePath,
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
        location: &'life1 StorePath,
        options: GetOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<GetResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.get_opts(location, options)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<StorePath>>,
    ) -> BoxStream<'static, object_store::Result<StorePath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&StorePath>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_delimiter<'life0, 'life1, 'async_trait>(
        &'life0 self,
        prefix: Option<&'life1 StorePath>,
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
        from: &'life1 StorePath,
        to: &'life2 StorePath,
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

// --- a server in this process ----------------------------------------------------------------------

struct Server {
    address: String,
    ingest: Arc<Ingest>,
    _flusher: Option<tokio::task::JoinHandle<()>>,
    _stop: oneshot::Sender<()>,
}

/// A server over `store`. Its timed flush runs when `flusher`; the status is written only when a
/// test asks (`status`), never by a task of its own.
async fn start(store: Arc<dyn ObjectStore>, config: IngestConfig, flusher: bool) -> Server {
    let ingest = Ingest::new(Storage::new(store, "".into()), config);
    let flusher = flusher.then(|| ingest.spawn_flusher());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = ingest.clone();
    tokio::spawn(async move {
        serve(listener, served, None, None, async {
            let _ = stopped.await;
        })
        .await
        .unwrap();
    });
    Server {
        address,
        ingest,
        _flusher: flusher,
        _stop: stop,
    }
}

/// The reproduced AO-02 server: a quota of 1 MiB, a buffer written at 1,000 steps, at an hour, or at
/// the end of its stream.
fn quota_config() -> IngestConfig {
    IngestConfig {
        quota_bytes: 1024 * 1024,
        flush_steps: 1000,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    }
}

/// A server whose buffers are written at each batch, and whose timed flush waits an hour.
fn retry_config() -> IngestConfig {
    IngestConfig {
        flush_steps: 1,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    }
}

struct Put {
    run: String,
    rank: i32,
    /// Where the next batch starts in the source: the end of the one before it (0 first).
    at: i64,
    messages: mpsc::UnboundedSender<Result<FlightData, FlightError>>,
    acks: BoxStream<'static, Result<PutResult, FlightError>>,
}

async fn open(address: &str, run: &str, rank: i32) -> Put {
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);
    let (messages, outgoing) = mpsc::unbounded_channel();
    let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run.into(), format!("rank={rank}")]);
    let opening: Vec<FlightData> = FlightDataEncoderBuilder::new()
        .with_flight_descriptor(Some(descriptor))
        .with_schema(proved(&RecordBatch::new_empty(schema()), 0, 0).schema())
        .build(futures::stream::empty())
        .try_collect()
        .await
        .unwrap();
    for message in opening {
        messages.send(Ok(message)).unwrap();
    }
    let acks = match client.do_put(UnboundedReceiverStream::new(outgoing)).await {
        Ok(acks) => acks,
        Err(error) => futures::stream::once(async move { Err(error) }).boxed(),
    };
    Put {
        run: run.to_string(),
        rank,
        at: 0,
        messages,
        acks,
    }
}

impl Put {
    /// Sends `rows` as the bytes `[at, end_byte_offset)` of the source (metadata version 3, each row with its place
    /// and hash), and moves `at` to its end.
    async fn send(&mut self, rows: &[Value], end_byte_offset: i64) {
        let metadata = v3_metadata(&self.run, self.rank, self.at, end_byte_offset, rows.len()).to_string();
        let batch = proved(&batch(rows), self.at, end_byte_offset);
        self.at = end_byte_offset;
        let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_max_flight_data_size(usize::MAX)
            .build(futures::stream::iter([Ok(batch)]))
            .try_collect()
            .await
            .unwrap();
        for mut message in encoded.into_iter().skip(1) {
            message.app_metadata = metadata.clone().into();
            let _ = self.messages.send(Ok(message));
        }
    }

    /// The next acknowledged offset, or the status that ended the stream.
    async fn reply(&mut self) -> Result<i64, tonic::Status> {
        match tokio::time::timeout(BOUND, self.acks.next()).await.expect("no reply") {
            Some(Ok(result)) => {
                let reply: Value = serde_json::from_slice(&result.app_metadata).unwrap();
                Ok(reply["end_byte_offset"].as_i64().unwrap())
            }
            Some(Err(FlightError::Tonic(status))) => Err(*status),
            Some(Err(other)) => panic!("{other}"),
            None => panic!("the stream ended without a reply"),
        }
    }

    /// Closes the stream as `close()` does and waits for the server to end it; every reply after
    /// the close must be an acknowledgement.
    async fn finish(self) {
        drop(self.messages);
        let mut acks = self.acks;
        tokio::time::timeout(BOUND, async {
            while let Some(reply) = acks.next().await {
                reply.expect("the stream ends cleanly");
            }
        })
        .await
        .expect("the stream never ended");
    }
}

/// A heartbeat of `rank` that names `attempt`, as the SDK's thread sends one.
async fn beat(address: &str, run: &str, rank: i32, attempt: i64) {
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);
    let body = json!({"run_id": run, "rank": rank, "phase": "train", "interval_seconds": 1.0, "work": 0,
                      "attempt": attempt})
    .to_string();
    let mut replies = client.do_action(Action::new("heartbeat", body)).await.unwrap();
    while let Some(reply) = replies.next().await {
        reply.unwrap();
    }
}

/// Waits until `ready` holds, for at most `BOUND`.
async fn until(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + BOUND;
    while !ready() {
        assert!(tokio::time::Instant::now() < deadline, "never: {what}");
        tokio::task::yield_now().await;
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

// --- what the store holds --------------------------------------------------------------------------

fn rank_dir(root: &Path, run: &str, rank: i32) -> PathBuf {
    root.join("runs").join(run).join(format!("rank={rank}"))
}

fn json_file(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))).unwrap()
}

/// The rank's stored parts as `(attempt, last step)`, from their names (`attempt=<a>/part-<first>-<last>.parquet`),
/// in order: what the store holds, which the judge reads.
fn stored_parts(root: &Path, run: &str, rank: i32) -> Vec<(i64, i64)> {
    let mut found = Vec::new();
    for folder in std::fs::read_dir(rank_dir(root, run, rank))
        .into_iter()
        .flatten()
        .flatten()
    {
        let name = folder.file_name().to_string_lossy().into_owned();
        let Some(attempt) = name
            .strip_prefix("attempt=")
            .and_then(|attempt| attempt.parse::<i64>().ok())
        else {
            continue;
        };
        for part in std::fs::read_dir(folder.path()).into_iter().flatten().flatten() {
            let name = part.file_name().to_string_lossy().into_owned();
            if let Some(last) = name
                .strip_prefix("part-")
                .and_then(|rest| rest.strip_suffix(".parquet"))
                .and_then(|rest| rest.split('-').nth(1))
                .and_then(|last| last.parse::<i64>().ok())
            {
                found.push((attempt, last));
            }
        }
    }
    found.sort_unstable();
    found
}

/// The run's `watchdog.json` as written last.
fn written(root: &Path, run: &str) -> Value {
    json_file(&root.join("runs").join(run).join("watchdog.json"))
}

/// The run's status, written now and read back.
async fn status(server: &Server, root: &Path, run: &str) -> Value {
    server.ingest.write_watchdog().await;
    written(root, run)
}

fn entry(status: &Value, rank: i32) -> Value {
    status["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["rank"] == rank)
        .cloned()
        .unwrap_or_else(|| panic!("no rank {rank} in {status}"))
}

fn codes(status: &Value) -> Vec<String> {
    status["run_state"]["reasons"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|reason| reason["code"].as_str().map(str::to_string))
        .collect()
}

/// The run state reads rank 0 as a rank with steps: its only reasons are that no judge has reported (the server
/// has no detectors of its own since Nov 30, 2026) and, on a records folder, liveness; nothing says the rank's
/// attempt has no steps. (Until then this asked that every rank be judged by the server's own report.)
fn only_unjudged(status: &Value) -> bool {
    let unknown = status["run_state"]["reasons"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|reason| reason["code"] == "ranks_unknown");
    unknown.is_some_and(|reason| {
        reason["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("no judge has reported")
    }) && codes(status)
        .iter()
        .all(|code| matches!(code.as_str(), "ranks_unknown" | "no_steps"))
}

/// What the status says of rank 0's progress: its attempt, `last_step` and `attempt_without_steps`.
fn progress(status: &Value) -> (Value, Value, bool) {
    let rank = entry(status, 0);
    (
        rank["attempt"].clone(),
        rank["last_step"].clone(),
        rank["attempt_without_steps"] == true,
    )
}

// --- AO-02 -----------------------------------------------------------------------------------------

/// The reproduced setup: both ranks stored attempt 100's steps 0 to 9, heartbeats announced attempt
/// 200 on both, and rank 1 holds the quota with 58 rows of 16 kB of attempt 200 not yet stored. The
/// stream of rank 1 is returned open.
async fn quota_held_by_rank_1(server: &Server, run: &str) -> Put {
    for rank in [0, 1] {
        let mut put = open(&server.address, run, rank).await;
        put.send(&steps(run, rank, 100, 0..10, 0), 10).await;
        put.finish().await;
    }
    for rank in [0, 1] {
        beat(&server.address, run, rank, 200).await;
    }
    let mut holder = open(&server.address, run, 1).await;
    holder.send(&steps(run, 1, 200, 0..58, PAD), 68).await;
    let ingest = server.ingest.clone();
    until("rank 1 holds the quota", || ingest.buffered_bytes() >= 58 * PAD).await;
    holder
}

/// AO-02, the scalar path, as reproduced: rank 0's batch of steps 5 to 9 and ten scalar-only rows of
/// 16 kB meets the quota at its scalar rows, after its step rows were taken (and stored by the flush that
/// tried to make room). Once the batch sent again is accepted, rank 0's `last_step`
/// is 9 and its attempt has steps, as if the batch had been taken at once. A
/// later batch moves `last_step` on. On `8c77d06` the status said `last_step` null,
/// `attempt_without_steps` true and `ranks_unknown: [0]`. The five step rows the cut batch kept are not
/// counted as rows not newer when it is sent again: it was never acknowledged (until Dec 3, 2026 they were).
#[tokio::test]
async fn ao02_a_batch_cut_at_its_scalar_rows_leaves_the_rank_at_its_last_step() {
    let run = "ap2_scalar_cut";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(FaultStore::new(root), quota_config(), true).await;
    let holder = quota_held_by_rank_1(&server, run).await;
    let mut cut: Vec<Value> = steps(run, 0, 200, 5..10, 0);
    cut.extend((0..10).map(|seq| scalar_row(run, 0, 200, seq, PAD)));
    let mut put = open(&server.address, run, 0).await;
    put.send(&cut, 25).await;
    let refused = put.reply().await.expect_err("the scalar rows do not fit");
    assert_eq!(refused.code(), tonic::Code::ResourceExhausted, "{refused:?}");
    // The step rows were taken: stored by the flush that tried to make room.
    assert_eq!(stored_parts(root, run, 0).last(), Some(&(200, 9)));
    // The watchdog was told of them when they were taken, not only when the whole batch is.
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(200), json!(9), false), "{now}");
    holder.finish().await;
    // The sender sends the batch again, on a new stream; it is accepted.
    let mut put = open(&server.address, run, 0).await;
    put.send(&cut, 25).await;
    assert_eq!(put.reply().await.expect("the batch sent again is accepted"), 25);
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(200), json!(9), false), "{now}");
    assert!(only_unjudged(&now), "{}", now["run_state"]);
    // The five step rows sent again were kept by the cut batch, which was not acknowledged: not counted.
    assert!(entry(&now, 0).get("rows_not_newer").is_none(), "{now}");
    // A later batch, after the cut one.
    put.send(&steps(run, 0, 200, 10..13, 0), 28).await;
    put.finish().await;
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(200), json!(12), false), "{now}");
    assert_eq!(now["summary"], "finished", "{now}");
    assert!(only_unjudged(&now), "{}", now["run_state"]);
    assert_eq!(stored_parts(root, run, 0).last(), Some(&(200, 12)));
    server.ingest.shutdown().await.unwrap();
}

/// AO-02, the two-attempt path (older than protocol 5): rank 0's batch holds the owner attempt 200's
/// steps 5 to 9 and then a backlog of attempt 100, steps 10 to 19 of 16 kB, which meets the quota
/// after the owner's rows were taken. Once the batch sent again is accepted, `last_step` is 9 and
/// the backlog's ten rows are counted as superseded, as if the batch had been taken at once, and the owner's
/// five rows the cut batch kept are not counted as rows not newer.
#[tokio::test]
async fn ao02_a_batch_cut_at_its_second_attempt_leaves_the_rank_at_its_last_step() {
    let run = "ap2_attempt_cut";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(FaultStore::new(root), quota_config(), true).await;
    let holder = quota_held_by_rank_1(&server, run).await;
    let mut cut: Vec<Value> = steps(run, 0, 200, 5..10, 0);
    cut.extend(steps(run, 0, 100, 10..20, PAD));
    let mut put = open(&server.address, run, 0).await;
    put.send(&cut, 25).await;
    let refused = put.reply().await.expect_err("the backlog does not fit");
    assert_eq!(refused.code(), tonic::Code::ResourceExhausted, "{refused:?}");
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(200), json!(9), false), "{now}");
    holder.finish().await;
    let mut put = open(&server.address, run, 0).await;
    put.send(&cut, 25).await;
    put.finish().await;
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(200), json!(9), false), "{now}");
    assert_eq!(entry(&now, 0)["superseded_rows"], 10, "{now}");
    assert!(entry(&now, 0).get("rows_not_newer").is_none(), "{now}");
    assert!(only_unjudged(&now), "{}", now["run_state"]);
    server.ingest.shutdown().await.unwrap();
}

/// AO-02 with a row not newer before the cut: rank 0's batch holds the owner attempt 200's steps 5 to 9, step 7 again
/// (not newer: below the step kept before it) and ten scalar-only rows of 16 kB, which meet the quota after the step
/// rows were taken. The cut batch's count was never told, so the batch sent again counts its row not newer, once, and
/// not the five rows the cut batch kept (from the review of Dec 7, 2026 of the rows sent again).
#[tokio::test]
async fn ao02_a_batch_cut_after_a_row_not_newer_counts_that_row_once_when_sent_again() {
    let run = "ap2_cut_not_newer";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(FaultStore::new(root), quota_config(), true).await;
    let holder = quota_held_by_rank_1(&server, run).await;
    let mut cut: Vec<Value> = steps(run, 0, 200, 5..10, 0);
    cut.push(step_row(run, 0, 200, 7, 0));
    cut.extend((0..10).map(|seq| scalar_row(run, 0, 200, seq, PAD)));
    let mut put = open(&server.address, run, 0).await;
    put.send(&cut, 25).await;
    let refused = put.reply().await.expect_err("the scalar rows do not fit");
    assert_eq!(refused.code(), tonic::Code::ResourceExhausted, "{refused:?}");
    let now = status(&server, root, run).await;
    assert!(entry(&now, 0).get("rows_not_newer").is_none(), "{now}");
    holder.finish().await;
    let mut put = open(&server.address, run, 0).await;
    put.send(&cut, 25).await;
    assert_eq!(put.reply().await.expect("the batch sent again is accepted"), 25);
    put.finish().await;
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(200), json!(9), false), "{now}");
    assert_eq!(entry(&now, 0)["rows_not_newer"], 1, "{now}");
    server.ingest.shutdown().await.unwrap();
}

/// AO-02 with scalar-only rows on both sides of the cut: rank 0's batch holds the owner attempt 200's steps 5
/// to 9 and four small scalar-only rows, then ten scalar-only rows of 16 kB of attempt 100, which meet the
/// quota after the rest was taken. When the batch is sent again, the step rows and the scalar-only rows the
/// cut batch kept are counted neither as rows not newer nor as scalar rows not newer: the cut batch was never
/// acknowledged (until Dec 3, 2026 both were counted).
#[tokio::test]
async fn ao02_a_batch_cut_after_its_scalar_rows_counts_neither_kind_kept_again() {
    let run = "ap2_scalars_both_sides";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(FaultStore::new(root), quota_config(), true).await;
    let holder = quota_held_by_rank_1(&server, run).await;
    let mut cut: Vec<Value> = steps(run, 0, 200, 5..10, 0);
    cut.extend((0..4).map(|seq| scalar_row(run, 0, 200, seq, 0)));
    cut.extend((0..10).map(|seq| scalar_row(run, 0, 100, seq, PAD)));
    let mut put = open(&server.address, run, 0).await;
    put.send(&cut, 25).await;
    let refused = put
        .reply()
        .await
        .expect_err("the second attempt's scalar rows do not fit");
    assert_eq!(refused.code(), tonic::Code::ResourceExhausted, "{refused:?}");
    holder.finish().await;
    let mut put = open(&server.address, run, 0).await;
    put.send(&cut, 25).await;
    assert_eq!(put.reply().await.expect("the batch sent again is accepted"), 25);
    put.finish().await;
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(200), json!(9), false), "{now}");
    let rank = entry(&now, 0);
    assert!(rank.get("rows_not_newer").is_none(), "{now}");
    assert!(rank.get("scalars_not_newer").is_none(), "{now}");
    server.ingest.shutdown().await.unwrap();
}

/// AO-02 with a write that failed rather than the quota. A batch of one scalar-only row is refused
/// because its object cannot be written, which seals the rank's scalar rows; the next batch, steps
/// 0 to 2 and another scalar-only row, has its step rows taken, and its scalar rows must first
/// store the sealed ones: that flush stores the step part and fails again at the scalars object. Once the
/// store writes again and the sender's batches sent again are accepted, `last_step` is 2 and the attempt has
/// steps; on `8c77d06` `last_step` stayed null.
#[tokio::test]
async fn ao02_a_batch_cut_by_a_failed_scalars_write_leaves_the_rank_at_its_last_step() {
    let run = "ap2_write_cut";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let store = FaultStore::new(root);
    let server = start(store.clone(), retry_config(), false).await;
    let first = vec![scalar_row(run, 0, 1, 0, 0)];
    let mut cut: Vec<Value> = steps(run, 0, 1, 0..3, 0);
    cut.push(scalar_row(run, 0, 1, 1, 0));
    store.fail_scalar_puts.store(true, Ordering::SeqCst);
    let mut put = open(&server.address, run, 0).await;
    put.send(&first, 1).await;
    let refused = put.reply().await.expect_err("the scalars object is not stored");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    let mut put = open(&server.address, run, 0).await;
    // The bytes after `first`.
    put.at = 1;
    put.send(&cut, 5).await;
    let refused = put
        .reply()
        .await
        .expect_err("the sealed scalars object is still not stored");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(
        stored_parts(root, run, 0).last(),
        Some(&(1, 2)),
        "the step part was stored"
    );
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(1), json!(2), false), "{now}");
    store.fail_scalar_puts.store(false, Ordering::SeqCst);
    // The sender sends again from its offset, 0: both batches.
    let mut put = open(&server.address, run, 0).await;
    put.send(&first, 1).await;
    assert_eq!(put.reply().await.unwrap(), 1);
    put.send(&cut, 5).await;
    assert_eq!(put.reply().await.unwrap(), 5);
    put.finish().await;
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(1), json!(2), false), "{now}");
    assert!(only_unjudged(&now), "{}", now["run_state"]);
    server.ingest.shutdown().await.unwrap();
}

/// Rank 0's batch of three pieces, its owner attempt 200's steps 5 to 9, a backlog of attempt 100's
/// steps 10 to 14, and attempt 200's steps 10 to 19 of 16 kB, on the reproduced setup. `cut`: rank 1
/// holds the quota, so the third piece is refused after the first two were taken, and the batch is
/// sent again once rank 1 has closed. Otherwise rank 1 closes first and the batch is taken at once.
/// Returns the run's status once both ranks have closed, and the one written just after the batch
/// was accepted, while rank 0's stream is open.
async fn three_pieces(cut: bool) -> (Value, Value) {
    let run = if cut { "ap2_three_cut" } else { "ap2_three_whole" };
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(FaultStore::new(root), quota_config(), true).await;
    let holder = quota_held_by_rank_1(&server, run).await;
    let mut rows: Vec<Value> = steps(run, 0, 200, 5..10, 0);
    rows.extend(steps(run, 0, 100, 10..15, 0));
    rows.extend(steps(run, 0, 200, 10..20, PAD));
    if cut {
        let mut put = open(&server.address, run, 0).await;
        put.send(&rows, 30).await;
        let refused = put.reply().await.expect_err("the third piece does not fit");
        assert_eq!(refused.code(), tonic::Code::ResourceExhausted, "{refused:?}");
        // The error path told the watchdog of the owner's step 9 and the backlog's five rows.
        let now = status(&server, root, run).await;
        assert_eq!(progress(&now), (json!(200), json!(9), false), "{now}");
        assert_eq!(entry(&now, 0)["superseded_rows"], 5, "{now}");
    }
    holder.finish().await;
    let mut put = open(&server.address, run, 0).await;
    put.send(&rows, 30).await;
    // Taken: the batch's rows wait in the buffer (1,000 steps), so the watermark tells it.
    let ingest = server.ingest.clone();
    until("rank 0's batch is taken", || ingest.buffered_bytes() >= 10 * PAD).await;
    let open_status = status(&server, root, run).await;
    put.finish().await;
    let closed = status(&server, root, run).await;
    server.ingest.shutdown().await.unwrap();
    (open_status, closed)
}

/// The fields of rank 0's entry and its carry that change with time alone, left out of a comparison.
const CLOCKS: [&str; 7] = [
    "heartbeat_age_seconds",
    "phase_seconds",
    "seconds_since_progress",
    "age_seconds",
    "since_change_seconds",
    "work_still_seconds",
    "written_at_ms",
];

fn without_clocks(value: &Value) -> Value {
    let mut value = value.clone();
    if let Some(object) = value.as_object_mut() {
        for clock in CLOCKS {
            object.remove(clock);
        }
    }
    value
}

/// Rank 0's carry in the status's `restart` list.
fn carry(status: &Value) -> Value {
    status["restart"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|carry| carry["rank"] == 0)
        .cloned()
        .unwrap_or(Value::Null)
}

/// AO-02, what a reader of `watchdog.json` sees after a batch cut and sent again, against the same
/// batch taken at once. The error path tells the watchdog of the owner's step 9 when it is taken,
/// and the batch sent again of step 19; the call the batch sent again makes for the pieces it finds
/// not newer gives no step and changes nothing. So every field a status reader keys on is the same:
/// the run's summary and state, rank 0's state, attempt, `last_step`, `attempt_without_steps`,
/// severity, stream, `superseded_rows` and `rows_not_newer` (the ten rows the cut batch kept are not
/// counted when it is sent again, it was never acknowledged; until Dec 3, 2026 they were). One differs, as
/// it is meant to: rank 0's `gaps_seconds` in `restart` holds one more gap, the progress having come in
/// two calls, at the error and at the batch sent again, whose gaps add up to the one gap at once. That list
/// feeds the median behind the rank's silent threshold, `max(silent floor, median gap x silent factor)`.
#[tokio::test]
async fn ao02_a_batch_cut_and_sent_again_reads_as_taken_at_once_but_for_one_gap() {
    let (cut_open, cut_closed) = three_pieces(true).await;
    let (whole_open, whole_closed) = three_pieces(false).await;
    for (cut, whole) in [(&cut_open, &whole_open), (&cut_closed, &whole_closed)] {
        assert_eq!(progress(cut), (json!(200), json!(19), false), "{cut}");
        for field in [
            "summary",
            "run_state",
            "missing_ranks",
            "incidents",
            "abandoned",
            "server_running",
        ] {
            assert_eq!(cut[field], whole[field], "{field}: {cut} against {whole}");
        }
        let (cut_rank, whole_rank) = (without_clocks(&entry(cut, 0)), without_clocks(&entry(whole, 0)));
        assert!(cut_rank.get("rows_not_newer").is_none(), "{cut}");
        assert_eq!(cut_rank, whole_rank, "rank 0: {cut} against {whole}");
        assert_eq!(entry(cut, 0)["superseded_rows"], 5, "{cut}");
    }
    // The carry, while the run is not finished.
    let (mut cut_carry, mut whole_carry) = (without_clocks(&carry(&cut_open)), without_clocks(&carry(&whole_open)));
    let gaps = |carry: &mut Value| carry.as_object_mut().unwrap().remove("gaps_seconds").unwrap();
    let (cut_gaps, whole_gaps) = (gaps(&mut cut_carry), gaps(&mut whole_carry));
    assert!(cut_carry.get("rows_not_newer").is_none(), "{cut_carry}");
    assert_eq!(
        cut_gaps.as_array().unwrap().len(),
        whole_gaps.as_array().unwrap().len() + 1,
        "{cut_gaps} against {whole_gaps}"
    );
    assert_eq!(cut_carry, whole_carry, "the carry: {cut_open} against {whole_open}");
}

/// The case of `an_offset_is_acknowledged_only_when_the_part_and_then_the_scalars_object_are_stored`
/// (`scalar_rows.rs`), which the hand-over note of this lane first counted among AO-02's:
/// a server that writes each batch (`flush_steps` 1) takes steps 0 to 2 and one scalar-only row
/// whole, tells the watchdog, and only its last flush stores the part and fails at the scalars
/// object. The status already read `last_step` 2 on `8c77d06`; pinned here with the batch sent again.
#[tokio::test]
async fn ao02_a_failed_scalars_write_at_the_batchs_last_flush_left_the_status_right() {
    let run = "ap2_last_flush";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let store = FaultStore::new(root);
    let server = start(store.clone(), retry_config(), false).await;
    let mut sent: Vec<Value> = steps(run, 0, 1, 0..3, 0);
    sent.insert(2, scalar_row(run, 0, 1, 0, 0));
    store.fail_scalar_puts.store(true, Ordering::SeqCst);
    let mut put = open(&server.address, run, 0).await;
    put.send(&sent, 4).await;
    let refused = put
        .reply()
        .await
        .expect_err("nothing is acknowledged while the scalars object is not stored");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(1), json!(2), false), "{now}");
    store.fail_scalar_puts.store(false, Ordering::SeqCst);
    let mut put = open(&server.address, run, 0).await;
    put.send(&sent, 4).await;
    assert_eq!(put.reply().await.unwrap(), 4);
    put.finish().await;
    let now = status(&server, root, run).await;
    assert_eq!(progress(&now), (json!(1), json!(2), false), "{now}");
    assert!(only_unjudged(&now), "{}", now["run_state"]);
    server.ingest.shutdown().await.unwrap();
}
