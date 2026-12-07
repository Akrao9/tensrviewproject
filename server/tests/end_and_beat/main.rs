//! Lane FR-4 of the folder route (WAVE_AS_CONTRACT.md sections 2.2, 5.3, 5.4, 6 and 9; WAVE_AN_CONTRACT.md
//! section 4): the server's side of a rank's end and of its beat file.
//!
//! - **The end message on today's stream (section 9):** every `end_*` case of
//!   `sdk/tests/fixtures/folder_route/cases.json`, sent over a real `DoPut` stream to a server in this
//!   process as the SDK's sender sends it: `end_version: 1` on every batch, the end as `rank_end` on the
//!   metadata of an empty last batch, then a clean close (the request ended) or a close in an error. The
//!   rank's entry in the status reads the case's state and `ended`, and a stream from a sender older than
//!   the end message reads as it did before, with no new key.
//! - **The beat file and the folder's end states (sections 5.3, 5.4 and 6):** every `beat_*`, `folder_*` and
//!   `killed_job_*` end-state case, given to the watchdog through the entries lane FR-2's folder reader calls,
//!   on a clock the test chooses (the cases' seconds), and the same entries through `Ingest` on the real clock
//!   with short windows.
//! - **The lines counted (section 2.2)** in the rank's entry, and **the rows held and not yet written**
//!   (`Ingest::held`, the read API's `read_stops_at_stored`), from a stream and from the folder's entry for rows.
//!
//! On the base (`993c3c8`) the server read no `end_version` or `rank_end`: every stream that closed
//! cleanly read `finished` with no `ended`, a stopped capture's end batch included, and none of the folder's
//! entries existed.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::Int64Array;
use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow::record_batch::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::Action;
use arrow_flight::{FlightClient, FlightData, FlightDescriptor, PutResult};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use lane_aa3_support::proved;
use object_store::local::LocalFileSystem;
use object_store::throttle::{ThrottleConfig, ThrottledStore};
use serde_json::{json, Value};
use tensorquill_server::ingest::{read_beat_file, Held};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::proof::{hex, sha256};
use tensorquill_server::server::serve;
use tensorquill_server::storage::Storage;
use tensorquill_server::watchdog::{FolderBeat, RankEnd, RankReport, StreamClose, Watchdog, WatchdogConfig};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::Channel;

/// The longest any condition here is waited for.
const BOUND: Duration = Duration::from_secs(20);

/// The silence floor of the servers on the real clock: short, so `lost` comes within a test, and long
/// enough that a state read just after an event has two seconds of margin on a loaded machine. A beat
/// file's window is then half of it (`stale_after`), one second.
const FLOOR: Duration = Duration::from_secs(2);

/// The attempt every row and claim here names.
const ATTEMPT: i64 = 1_764_201_600_000;

// --- the cases ------------------------------------------------------------------------------------

fn cases(kind: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/folder_route/cases.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("cases.json is read")).unwrap();
    let found: Vec<Value> = document["cases"]
        .as_array()
        .expect("a list of cases")
        .iter()
        .filter(|case| case["kind"] == kind)
        .cloned()
        .collect();
    assert!(!found.is_empty(), "no case of kind {kind}");
    found
}

// --- protocol 5's rows, as the SDK's sender sends them -------------------------------------------

fn schema() -> Arc<Schema> {
    let scalars = DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Float64, true),
            ])),
            false,
        )),
        false,
    );
    Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, true),
        Field::new("run_id", DataType::Utf8, true),
        Field::new("rank", DataType::Int32, true),
        Field::new("attempt", DataType::Int64, true),
        Field::new("step", DataType::Int64, true),
        Field::new("ts", DataType::Float64, true),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("scalars", scalars, true),
        Field::new("seq", DataType::Int64, true),
        Field::new("record_version", DataType::Int32, true),
        Field::new("extra_json", DataType::Utf8, true),
    ]))
}

/// `batch` with the five proof columns of batch metadata version 3 (the design of Dec 6, 2026, "The test rewrite"):
/// each row is its step's line of the rank's source, the ten bytes `[10 * step, 10 * step + 10)` (these tests give each
/// step ten bytes of offset), so that a row sent again in another cut is sent at the place it was first sent; its
/// hash is the SHA-256 of the row as one JSON line (`lane_aa3_support::proved`).
fn by_step(batch: RecordBatch) -> RecordBatch {
    let steps = batch.column_by_name("step").unwrap();
    let steps = steps.as_any().downcast_ref::<Int64Array>().unwrap();
    let rows: Vec<RecordBatch> = (0..batch.num_rows())
        .map(|row| proved(&batch.slice(row, 1), 10 * steps.value(row), 10 * steps.value(row) + 10))
        .collect();
    arrow::compute::concat_batches(&proved(&batch.slice(0, 0), 0, 0).schema(), &rows).unwrap()
}

/// The keys of the metadata of a version 3 batch of `steps` of `rank` ending at `end`: the bytes from the first
/// step's line to `end`, the rows' lines and what follows them skipped. A batch of no rows claims no bytes (it starts
/// at its end).
fn v3_keys(run: &str, rank: i32, steps: &std::ops::Range<i64>, end: i64) -> Value {
    let (min, max, start, rows_end) = if steps.is_empty() {
        (Value::Null, Value::Null, end, end)
    } else {
        (
            json!(steps.start),
            json!(steps.end - 1),
            10 * steps.start,
            10 * steps.end,
        )
    };
    let skipped = if rows_end < end {
        json!([[rows_end, end]])
    } else {
        json!([])
    };
    json!({"schema_version": 3, "run_id": run, "rank": rank, "min_step": min, "max_step": max,
           "start_byte_offset": start, "end_byte_offset": end, "skipped": skipped,
           "source_id": hex(&sha256(format!("{run}/{rank}").as_bytes()))})
}

/// The rows of `steps` of rank 0, as one batch (no row for an empty range), with their places and hashes
/// (`by_step`).
fn batch(run: &str, steps: std::ops::Range<i64>) -> RecordBatch {
    if steps.is_empty() {
        return by_step(RecordBatch::new_empty(schema()));
    }
    let text: String = steps
        .clone()
        .map(|step| {
            let row = json!({"schema_version": 2, "run_id": run, "rank": 0, "attempt": ATTEMPT, "step": step,
                             "ts": step as f64, "grad_norm": 1.0, "record_version": 1});
            format!("{row}\n")
        })
        .collect();
    let mut reader = arrow::json::ReaderBuilder::new(schema())
        .with_batch_size((steps.end - steps.start) as usize)
        .build(Cursor::new(text))
        .unwrap();
    by_step(reader.next().unwrap().unwrap())
}

/// A batch's metadata as the SDK's sender writes it (protocol 5, metadata version 3): `end_version` when the sender declares
/// it, and `rank_end` on its end batch.
fn metadata(run: &str, steps: &std::ops::Range<i64>, end: i64, declared: bool, rank_end: Option<&Value>) -> String {
    let mut metadata = v3_keys(run, 0, steps, end);
    metadata["sender_attempt"] = json!(ATTEMPT);
    if declared {
        metadata["end_version"] = json!(1);
    }
    if let Some(rank_end) = rank_end {
        metadata["rank_end"] = rank_end.clone();
    }
    metadata.to_string()
}

/// The messages of one batch with `metadata`, the schema message left out unless `first` (it opens the
/// stream with its descriptor). Not `FlightDataEncoder`, which sends nothing for a batch of no rows (an end
/// batch).
fn messages(run: &str, batch: RecordBatch, metadata: &str, first: bool) -> Vec<FlightData> {
    let mut encoded = arrow_flight::utils::batches_to_flight_data(&batch.schema(), [&batch]).unwrap();
    for message in encoded.iter_mut().skip(1) {
        message.app_metadata = metadata.to_string().into();
    }
    if first {
        let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run.into(), "rank=0".into()]);
        encoded[0].flight_descriptor = Some(descriptor);
    } else {
        encoded.remove(0);
    }
    encoded
}

/// The rows of `steps` of `rank` and `attempt`, as one batch, with their places and hashes (`by_step`).
fn batch_of(run: &str, rank: i32, attempt: i64, steps: std::ops::Range<i64>) -> RecordBatch {
    let text: String = steps
        .clone()
        .map(|step| {
            let row = json!({"schema_version": 2, "run_id": run, "rank": rank, "attempt": attempt, "step": step,
                             "ts": step as f64, "grad_norm": 1.0, "record_version": 1});
            format!("{row}\n")
        })
        .collect();
    let mut reader = arrow::json::ReaderBuilder::new(schema())
        .with_batch_size((steps.end - steps.start) as usize)
        .build(Cursor::new(text))
        .unwrap();
    by_step(reader.next().unwrap().unwrap())
}

// --- a server in this process ---------------------------------------------------------------------

struct Server {
    address: String,
    ingest: Arc<Ingest>,
    _stop: oneshot::Sender<()>,
}

fn config() -> IngestConfig {
    IngestConfig {
        flush_steps: 1,
        flush_interval: Duration::from_secs(3600),
        silent_floor: FLOOR,
        watchdog_interval: Duration::ZERO,
        ..IngestConfig::default()
    }
}

async fn start(root: &Path, config: IngestConfig) -> Server {
    let store = Arc::new(LocalFileSystem::new_with_prefix(root).unwrap());
    let ingest = Ingest::new(Storage::new(store, "".into()), config);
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
        _stop: stop,
    }
}

/// Sends `messages`, then ends the request (a clean close, as `done_writing()`), and returns the offsets
/// acknowledged and the status the call ended with, if any.
async fn put(address: &str, messages: Vec<FlightData>) -> (Vec<i64>, Option<tonic::Status>) {
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in messages {
        sender.send(Ok(message)).unwrap();
    }
    drop(sender);
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut flight = FlightClient::new(channel);
    let mut acks: BoxStream<'static, Result<PutResult, FlightError>> =
        match flight.do_put(UnboundedReceiverStream::new(outgoing)).await {
            Ok(acks) => acks,
            Err(error) => futures::stream::once(async move { Err(error) }).boxed(),
        };
    let mut offsets = Vec::new();
    let ended = tokio::time::timeout(BOUND, async {
        while let Some(reply) = acks.next().await {
            match reply {
                Ok(result) => {
                    let reply: Value = serde_json::from_slice(&result.app_metadata).unwrap();
                    offsets.push(reply["end_byte_offset"].as_i64().unwrap());
                }
                Err(FlightError::Tonic(status)) => return Some(*status),
                Err(other) => panic!("{other}"),
            }
        }
        None
    })
    .await
    .expect("the call never ended");
    (offsets, ended)
}

fn entry(server: &Server, run: &str) -> Value {
    server.ingest.watchdog_statuses()[run]["ranks"][0].clone()
}

async fn until(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + BOUND;
    while !ready() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn stored_steps(root: &Path, run: &str) -> Vec<i64> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, found);
            } else if path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("part-"))
            {
                found.push(path);
            }
        }
    }
    let mut parts = Vec::new();
    walk(&root.join("runs").join(run), &mut parts);
    let mut steps = Vec::new();
    for part in parts {
        let file = std::fs::File::open(part).unwrap();
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let column = batch.column_by_name("step").unwrap();
            let column = column.as_any().downcast_ref::<arrow::array::Int64Array>().unwrap();
            steps.extend(column.values().iter().copied());
        }
    }
    steps.sort_unstable();
    steps
}

// --- sections 5.3, 5.4 and 6: the beat file and the folder's end states, on the cases' clock ---------

const FOLDER_RUN: &str = "fr4-folder";

fn folder_key() -> (String, i32) {
    (FOLDER_RUN.to_string(), 0)
}

fn at(t0: Instant, seconds: f64) -> Instant {
    t0 + Duration::from_secs_f64(seconds)
}

/// A beat file's contents as the SDK writes them, read as the server reads them.
fn folder_beat(beat: i64, work: i64, interval: f64) -> FolderBeat {
    let text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": FOLDER_RUN, "rank": 0, "attempt": ATTEMPT,
                      "phase": "train", "work": work, "beat": beat, "interval_seconds": interval});
    read_beat_file(text.to_string().as_bytes(), FOLDER_RUN, 0).expect("a beat file of this run and rank")
}

fn folder_entry(dog: &Watchdog, now: Instant) -> Value {
    dog.statuses(now, true)[FOLDER_RUN]["ranks"][0].clone()
}

// --- the same entries through `Ingest`, on the real clock ------------------------------------------

/// The metadata of a batch the folder reader makes from a records file.
fn folder_metadata(run: &str, steps: &std::ops::Range<i64>, end: i64) -> String {
    v3_keys(run, 0, steps, end).to_string()
}

// --- round 2 of the lane's review ------------------------------------------------------------------------

/// A stream kept open by the test: its sender, to send more or to fail it, and its call.
struct Open {
    sender: mpsc::UnboundedSender<Result<FlightData, FlightError>>,
    acks: BoxStream<'static, Result<PutResult, FlightError>>,
}

async fn open_stream(address: &str, messages: Vec<FlightData>, acks_wanted: usize) -> Open {
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in messages {
        sender.send(Ok(message)).unwrap();
    }
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut flight = FlightClient::new(channel);
    let mut acks = flight.do_put(UnboundedReceiverStream::new(outgoing)).await.unwrap();
    for _ in 0..acks_wanted {
        let reply = tokio::time::timeout(BOUND, acks.next())
            .await
            .expect("no acknowledgement");
        reply.unwrap().unwrap();
    }
    Open { sender, acks }
}

impl Open {
    /// Ends the stream in an error, as a cut connection does: a batch the server refuses.
    async fn fail(mut self, run: &str) {
        let text = metadata("another-run", &(900..901), 9010, true, None);
        for message in messages(run, batch(run, 900..901), &text, false) {
            let _ = self.sender.send(Ok(message));
        }
        while let Some(reply) = tokio::time::timeout(BOUND, self.acks.next())
            .await
            .expect("the call never ended")
        {
            if reply.is_err() {
                break;
            }
        }
    }
}

// --- round 3 of the lane's review ------------------------------------------------------------------------

fn let_go_config() -> IngestConfig {
    IngestConfig {
        evict_after: Duration::ZERO,
        watchdog_interval: Duration::from_secs(10),
        ..config()
    }
}

/// A beat file of `run` and `rank`, as the SDK writes it, read as the server reads it.
fn beat_of(run: &str, rank: i32, attempt: i64, beat: i64) -> FolderBeat {
    let text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": run, "rank": rank, "attempt": attempt,
                      "phase": "train", "work": 3, "beat": beat, "interval_seconds": 15.0});
    read_beat_file(text.to_string().as_bytes(), run, rank).unwrap()
}

fn status_text(root: &Path, run: &str) -> String {
    std::fs::read_to_string(root.join("runs").join(run).join("watchdog.json")).unwrap()
}

fn ranks_named(status: &str) -> Vec<i64> {
    let status: Value = serde_json::from_str(status).unwrap();
    status["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|rank| rank["rank"].as_i64().unwrap())
        .collect()
}

// --- round 4 of the lane's review ------------------------------------------------------------------------

/// A batch's metadata of `rank`, sent by a process of `sender` that declares the end message.
fn meta_of(
    run: &str,
    rank: i32,
    steps: &std::ops::Range<i64>,
    end: i64,
    sender: i64,
    rank_end: Option<&Value>,
) -> String {
    let mut metadata = v3_keys(run, rank, steps, end);
    metadata["sender_attempt"] = json!(sender);
    metadata["end_version"] = json!(1);
    if let Some(rank_end) = rank_end {
        metadata["rank_end"] = rank_end.clone();
    }
    metadata.to_string()
}

/// The messages of one batch of `rank` (see `messages`).
fn msgs_of(run: &str, rank: i32, batch: RecordBatch, metadata: &str, first: bool) -> Vec<FlightData> {
    let mut encoded = arrow_flight::utils::batches_to_flight_data(&batch.schema(), [&batch]).unwrap();
    for message in encoded.iter_mut().skip(1) {
        message.app_metadata = metadata.to_string().into();
    }
    if first {
        encoded[0].flight_descriptor = Some(FlightDescriptor::new_path(vec![
            "runs".into(),
            run.into(),
            format!("rank={rank}"),
        ]));
    } else {
        encoded.remove(0);
    }
    encoded
}

/// A heartbeat of `rank` from a process of `attempt`.
async fn heartbeat(address: &str, run: &str, rank: i32, attempt: i64) {
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut flight = FlightClient::new(channel);
    let body = json!({"run_id": run, "rank": rank, "phase": "train", "interval_seconds": 1.0, "attempt": attempt});
    let replies = flight
        .do_action(Action::new("heartbeat", body.to_string()))
        .await
        .unwrap();
    replies.try_collect::<Vec<_>>().await.unwrap();
}

/// Rows 0 to 4 of `rank` from a process of `attempt`, then its closed end, on one stream.
async fn finish_rank(server: &Server, run: &str, rank: i32, attempt: i64) {
    let end = json!({"state": "closed", "outcome": "closed"});
    let mut all = msgs_of(
        run,
        rank,
        batch_of(run, rank, attempt, 0..5),
        &meta_of(run, rank, &(0..5), 50, attempt, None),
        true,
    );
    all.extend(msgs_of(
        run,
        rank,
        batch(run, 0..0),
        &meta_of(run, rank, &(0..0), 50, attempt, Some(&end)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none(), "{ended:?}");
}

const RESUMED: i64 = ATTEMPT + 3_600_000;

// --- round 5 of the lane's review ------------------------------------------------------------------------

/// A folder's batch metadata of `rank`, for rows or for none.
fn fmeta(run: &str, rank: i32, steps: &std::ops::Range<i64>, end: i64) -> String {
    v3_keys(run, rank, steps, end).to_string()
}

/// Ranks 0..n of a run finished through a folder's entries (rows 0..5, a beat, the end marker), let go of.
async fn settle_folder(ingest: &Arc<Ingest>, run: &str, n: i32) {
    for rank in 0..n {
        let mut rows = ingest.folder_rows(run, rank).unwrap();
        rows.put(
            batch_of(run, rank, ATTEMPT, 0..5),
            fmeta(run, rank, &(0..5), 50).as_bytes(),
        )
        .await
        .unwrap();
        rows.close().await.unwrap();
        ingest
            .folder_beat(run, rank, &beat_of(run, rank, ATTEMPT, 5))
            .await
            .unwrap();
        ingest
            .folder_end(run, rank, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
    }
    ingest.write_watchdog().await;
    ingest.write_watchdog().await;
    assert!(!ingest.watchdog_statuses().contains_key(run), "{run} not let go of");
}

// --- round 7 of the lane's review --------------------------------------------------------------------------

/// A folder's batch with no `step` column: refused for its key column (RS10) whatever its rows.
fn batch_without_steps(run: &str, rank: i32) -> RecordBatch {
    let rows = batch_of(run, rank, ATTEMPT, 5..8);
    let kept: Vec<usize> = (0..rows.num_columns())
        .filter(|at| rows.schema().field(*at).name() != "step")
        .collect();
    rows.project(&kept).unwrap()
}

#[path = "../lane_aa3_support/mod.rs"]
mod lane_aa3_support;

mod beat_file;
mod end_message;
mod folder_entries;
mod runs_let_go;
mod runs_let_go_at_scale;
mod stop_and_standard_error;
