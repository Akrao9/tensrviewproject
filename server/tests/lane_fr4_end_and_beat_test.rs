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

use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow::record_batch::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::{FlightClient, FlightData, FlightDescriptor, PutResult};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use object_store::local::LocalFileSystem;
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

fn rules() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/folder_route/cases.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    document["rules"].clone()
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

/// The rows of `steps` of rank 0, as one batch (no row for an empty range).
fn batch(run: &str, steps: std::ops::Range<i64>) -> RecordBatch {
    if steps.is_empty() {
        return RecordBatch::new_empty(schema());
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
    reader.next().unwrap().unwrap()
}

/// A batch's metadata as the SDK's sender writes it (protocol 5): `end_version` when the sender declares
/// it, and `rank_end` on its end batch.
fn metadata(run: &str, steps: &std::ops::Range<i64>, end: i64, declared: bool, rank_end: Option<&Value>) -> String {
    let (min, max) = if steps.is_empty() {
        (Value::Null, Value::Null)
    } else {
        (json!(steps.start), json!(steps.end - 1))
    };
    let mut metadata = json!({"schema_version": 2, "run_id": run, "rank": 0, "min_step": min, "max_step": max,
                              "end_byte_offset": end, "sender_attempt": ATTEMPT});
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

/// `messages` with metadata given as bytes, which need not be UTF-8.
fn messages_raw(run: &str, batch: RecordBatch, metadata: &[u8], first: bool) -> Vec<FlightData> {
    let mut encoded = messages(run, batch, "{}", first);
    for message in encoded.iter_mut().skip(usize::from(first)) {
        message.app_metadata = metadata.to_vec().into();
    }
    encoded
}

/// The rows of `steps` of `rank` and `attempt`, as one batch.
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
    reader.next().unwrap().unwrap()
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

/// The keys this lane adds to a rank's entry: none of them is written for a stream from a sender older than
/// the end message, so its entry is as before.
const NEW_KEYS: [&str; 5] = [
    "ended",
    "liveness",
    "liveness_reason",
    "lines_skipped",
    "lines_left_out",
];

// --- section 9: the end message on today's stream ---------------------------------------------------

/// One `end_*` case's stream: rows 0 to 2 (none for `rows: 0`), then the end batch when the case has one,
/// then a clean close, or a batch the server refuses (another run's) for a close in an error.
async fn send_case(server: &Server, run: &str, stream: &Value) -> (Vec<i64>, Option<tonic::Status>) {
    let declared = stream["end_version"] == true;
    let rows = stream["rows"].as_i64().unwrap_or(3);
    let mut all = Vec::new();
    let mut first = true;
    let mut end = 0;
    if rows > 0 {
        end = 10 * rows;
        let steps = 0..rows;
        let text = metadata(run, &steps, end, declared, None);
        all.extend(messages(run, batch(run, steps), &text, first));
        first = false;
    }
    if let Some(rank_end) = stream["rank_end"].as_object() {
        let text = metadata(run, &(0..0), end, declared, Some(&Value::Object(rank_end.clone())));
        all.extend(messages(run, batch(run, 0..0), &text, first));
        first = false;
    }
    if stream["close"] == "error" {
        let text = metadata("another-run", &(rows..rows + 1), end + 10, declared, None);
        all.extend(messages(run, batch(run, rows..rows + 1), &text, first));
    }
    put(&server.address, all).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_end_case_reads_as_the_case_says_on_a_stream() {
    for case in cases("end_message") {
        let name = case["name"].as_str().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), config()).await;
        let run = format!("fr4-{}", name.replace('_', "-"));
        let (acks, ended) = send_case(&server, &run, &case["stream"]).await;
        let expect = &case["expect"];
        if case["stream"]["close"] == "error" {
            assert_eq!(
                ended.as_ref().map(|status| status.code()),
                Some(tonic::Code::InvalidArgument),
                "{name}"
            );
        } else {
            assert!(ended.is_none(), "{name}: the call ended with {ended:?}");
            assert!(!acks.is_empty(), "{name}: nothing acknowledged");
        }
        let got = entry(&server, &run);
        assert_eq!(got["state"], expect["state"], "{name}: {got}");
        match expect.get("ended") {
            Some(ended) => assert_eq!(&got["ended"], ended, "{name}: {got}"),
            None => assert!(got.get("ended").is_none(), "{name}: {got}"),
        }
        if let Some(then) = expect.get("then") {
            // As a dropped stream: `lost` once the floor has passed, `ended` kept.
            tokio::time::sleep(FLOOR + Duration::from_millis(100)).await;
            let later = entry(&server, &run);
            assert_eq!(&later["state"], then, "{name}: {later}");
            assert_eq!(later.get("ended"), expect.get("ended"), "{name}: {later}");
            assert_eq!(later["stream"], "dropped", "{name}: {later}");
        }
        if let Some(stopped) = expect["ended"]
            .as_object()
            .filter(|end| end["state"] == "capture_stopped")
        {
            // The stop is the rank's, as a heartbeat's would be: reason and step in `capture_stopped`, and the
            // run reads `capture_stopped`.
            assert_eq!(got["capture_stopped"]["reason"], stopped["reason"], "{name}: {got}");
            assert_eq!(got["capture_stopped"]["step"], stopped["step"], "{name}: {got}");
            assert_eq!(
                server.ingest.watchdog_statuses()[&run]["summary"],
                "capture_stopped",
                "{name}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_from_an_older_sender_reads_as_before_with_no_new_key() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let run = "fr4-older";
    let text = metadata(run, &(0..3), 30, false, None);
    let (acks, ended) = put(&server.address, messages(run, batch(run, 0..3), &text, true)).await;
    assert!(ended.is_none());
    assert_eq!(acks, [30]);
    let got = entry(&server, run);
    assert_eq!(got["state"], "finished");
    assert_eq!(got["stream"], "finished");
    for key in NEW_KEYS {
        assert!(got.get(key).is_none(), "{key} in {got}");
    }
    let status = &server.ingest.watchdog_statuses()[run];
    assert_eq!(status["summary"], "finished");
    // A rank_end on a stream that never declared the version is still that rank's end.
    let run = "fr4-undeclared-end";
    let closed = json!({"state": "closed", "outcome": "closed"});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, false, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, false, Some(&closed)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    assert_eq!(entry(&server, run)["ended"], closed);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_batch_after_rows_is_acknowledged_to_the_rows_end_and_stores_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let run = "fr4-end-after-rows";
    let closed = json!({"state": "closed", "outcome": "closed"});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&closed)),
        false,
    ));
    let (acks, ended) = put(&server.address, all).await;
    assert!(ended.is_none(), "{ended:?}");
    assert_eq!(acks.last(), Some(&30), "{acks:?}");
    assert!(acks.iter().all(|offset| *offset == 30), "{acks:?}");
    assert_eq!(stored_steps(dir.path(), run), [0, 1, 2]);
    assert_eq!(entry(&server, run)["state"], "finished");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_is_cleared_when_a_stream_of_the_rank_opens_again() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let run = "fr4-reopened";
    let stopped = json!({"state": "capture_stopped", "reason": "sink_error", "step": 2});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&stopped)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    assert_eq!(entry(&server, run)["ended"], stopped);
    // The same attempt's sender opens its stream again and closes it cleanly with its own end.
    let closed = json!({"state": "closed", "outcome": "closed"});
    let mut again = messages(run, batch(run, 3..5), &metadata(run, &(3..5), 50, true, None), true);
    again.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 50, true, Some(&closed)),
        false,
    ));
    let (_, ended) = put(&server.address, again).await;
    assert!(ended.is_none());
    let got = entry(&server, run);
    assert_eq!(got["ended"], closed, "{got}");
    // The stop stays with the attempt (a session never resumes capture), so the rank still reads it.
    assert_eq!(got["state"], "capture_stopped", "{got}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_that_cannot_be_read_is_no_end() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let deep = format!("{}{}", "[".repeat(300), "]".repeat(300));
    for (name, rank_end) in [
        ("fr4-end-a-word", "\"closed\"".to_string()),
        ("fr4-end-no-state", json!({"outcome": "closed"}).to_string()),
        ("fr4-end-unknown-state", json!({"state": "vanished"}).to_string()),
        // Nested past serde_json's limit of 128 levels: an unknown key so nested is taken by the base, so it
        // is taken here, and is no end.
        ("fr4-end-deep", deep.clone()),
        (
            "fr4-end-deep-state",
            format!("{{\"state\": {deep}, \"reason\": {deep}}}"),
        ),
    ] {
        let mut all = messages(name, batch(name, 0..3), &metadata(name, &(0..3), 30, true, None), true);
        let text = metadata(name, &(0..0), 30, true, None);
        let text = format!("{}, \"rank_end\": {rank_end}}}", &text[..text.len() - 1]);
        all.extend(messages(name, batch(name, 0..0), &text, false));
        let (acks, ended) = put(&server.address, all).await;
        // Taken as any batch is: the metadata's other keys are read, and the stream is answered.
        assert!(ended.is_none(), "{name}: {ended:?}");
        assert_eq!(acks.last(), Some(&30), "{name}");
        let got = entry(&server, name);
        assert_eq!(got["state"], "reconnecting", "{name}: {got}");
        assert_eq!(
            got["ended"],
            json!({"state": "without_notice", "seen": "clean_close_without_end"}),
            "{name}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_version_of_any_value_but_null_declares_the_end_message() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let deep = format!("{}{}", "[".repeat(300), "]".repeat(300));
    for (name, version, declared) in [
        ("fr4-version-two", "2".to_string(), true),
        ("fr4-version-word", "\"one\"".to_string(), true),
        ("fr4-version-deep", deep, true),
        ("fr4-version-null", "null".to_string(), false),
    ] {
        let text = metadata(name, &(0..3), 30, false, None);
        let text = format!("{}, \"end_version\": {version}}}", &text[..text.len() - 1]);
        let (acks, ended) = put(&server.address, messages(name, batch(name, 0..3), &text, true)).await;
        assert!(ended.is_none(), "{name}: {ended:?}");
        assert_eq!(acks, [30], "{name}");
        let got = entry(&server, name);
        if declared {
            assert_eq!(got["state"], "reconnecting", "{name}: {got}");
            assert_eq!(got["ended"]["state"], "without_notice", "{name}: {got}");
        } else {
            assert_eq!(got["state"], "finished", "{name}: {got}");
            assert!(got.get("ended").is_none(), "{name}: {got}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_keeps_its_bounds_whatever_the_sender_wrote() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let run = "fr4-long-words";
    let long = "x".repeat(5000);
    let rank_end = json!({"state": "capture_stopped", "reason": long, "step": -4, "extra": {"a": [1, 2, 3]}});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&rank_end)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    let got = entry(&server, run);
    assert_eq!(got["state"], "capture_stopped");
    // The reason cut as a heartbeat's is, a step that names no step written null, no other key kept.
    assert_eq!(
        got["ended"],
        json!({"state": "capture_stopped", "reason": "x".repeat(40), "step": null})
    );
    let run = "fr4-long-exception";
    let rank_end = json!({"state": "closed", "outcome": "raised", "exception": "E".repeat(500)});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&rank_end)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    let got = entry(&server, run);
    assert_eq!(got["state"], "finished");
    assert_eq!(
        got["ended"],
        json!({"state": "closed", "outcome": "raised", "exception": "E".repeat(100)})
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_is_written_in_the_status_file_and_kept_over_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let old = start(
        dir.path(),
        IngestConfig {
            watchdog_interval: Duration::from_secs(10),
            ..config()
        },
    )
    .await;
    let run = "fr4-restart";
    let closed = json!({"state": "closed", "outcome": "raised", "exception": "RuntimeError"});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&closed)),
        false,
    ));
    let (_, ended) = put(&old.address, all).await;
    assert!(ended.is_none());
    // A second rank with its stream open, so the run is not finished and a restarted server takes it up.
    let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run.into(), "rank=1".into()]);
    let one = {
        let text = json!({"schema_version": 2, "run_id": run, "rank": 1, "min_step": 0, "max_step": 0,
                          "end_byte_offset": 10, "sender_attempt": ATTEMPT})
        .to_string();
        let row = json!({"schema_version": 2, "run_id": run, "rank": 1, "attempt": ATTEMPT, "step": 0,
                         "ts": 0.0, "grad_norm": 1.0, "record_version": 1});
        let mut reader = arrow::json::ReaderBuilder::new(schema())
            .build(Cursor::new(format!("{row}\n")))
            .unwrap();
        let rows = reader.next().unwrap().unwrap();
        let mut encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_flight_descriptor(Some(descriptor))
            .build(futures::stream::iter([Ok(rows)]))
            .try_collect()
            .await
            .unwrap();
        for message in encoded.iter_mut().skip(1) {
            message.app_metadata = text.clone().into();
        }
        encoded
    };
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in one {
        sender.send(Ok(message)).unwrap();
    }
    let channel = Channel::from_shared(old.address.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut flight = FlightClient::new(channel);
    let mut acks = flight.do_put(UnboundedReceiverStream::new(outgoing)).await.unwrap();
    let _ = tokio::time::timeout(BOUND, acks.next())
        .await
        .expect("no acknowledgement");
    old.ingest.write_watchdog().await;
    let written: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("runs").join(run).join("watchdog.json")).unwrap())
            .unwrap();
    assert_eq!(written["ranks"][0]["ended"], closed, "{written}");
    assert_eq!(written["ranks"][0]["state"], "finished");
    drop(sender);
    drop(old);

    let new = start(dir.path(), config()).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 1);
    let got = entry(&new, run);
    assert_eq!(got["state"], "finished", "{got}");
    assert_eq!(got["ended"], closed, "{got}");
}

// --- sections 5.3, 5.4 and 6: the beat file and the folder's end states, on the cases' clock ---------

use tensorquill_server::ingest::{read_beat_file, Held};
use tensorquill_server::watchdog::{FolderBeat, RankEnd, RankReport, StreamClose, Watchdog, WatchdogConfig};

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

#[test]
fn every_beat_case_is_fresh_or_stale_by_the_server_s_clock() {
    for case in cases("beat") {
        let name = case["name"].as_str().unwrap();
        let dog = Watchdog::new(WatchdogConfig::default());
        let t0 = Instant::now();
        let interval = case["interval_seconds"].as_f64().unwrap();
        let mut seen = Vec::new();
        for look in case["looks"].as_array().unwrap() {
            let now = at(t0, look["at"].as_f64().unwrap());
            // A wall time in the file (`written_at`) is one more key the reader passes over.
            let mut text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": FOLDER_RUN, "rank": 0,
                                  "attempt": ATTEMPT, "phase": "train", "work": 0, "beat": look["beat"],
                                  "interval_seconds": interval});
            if let Some(written) = look.get("written_at") {
                text["written_at"] = written.clone();
            }
            let beat = read_beat_file(text.to_string().as_bytes(), FOLDER_RUN, 0).unwrap();
            dog.folder_beat(&folder_key(), &beat, now);
            let entry = folder_entry(&dog, now);
            seen.push(if entry["stream"] == "open" { "fresh" } else { "stale" });
        }
        let want: Vec<&str> = case["expect"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(seen, want, "{name}");
    }
}

/// One end-state case, as lane FR-2's reader hands what the folder holds to the watchdog: the rank stored a
/// batch at t0; then its beat file (none, fresh with the work counter still for so long, or stale for so
/// long), the filesystem's kind, and the end marker or stop notice that matches the file's size.
fn folder_case(folder: &Value) -> (Value, Value) {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    let interval = 15.0;
    let window = rules()["beat_stale_intervals"].as_f64().unwrap() * interval;
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    if folder["fs"] == "network" {
        dog.folder_liveness(&key, Some("the records folder is on a network filesystem"), t0);
    }
    let now = match folder["beat"].as_str().unwrap_or("none") {
        "none" => {
            dog.folder_liveness(&key, Some("no beat file"), t0);
            t0
        }
        "fresh" => {
            // A beat every interval, its counter moving and its work counter still, up to now.
            let still = folder["work_still_for"].as_f64().unwrap_or(0.0);
            let (mut seconds, mut beat) = (0.0, 1);
            loop {
                dog.folder_beat(&key, &folder_beat(beat, 10, interval), at(t0, seconds));
                if seconds >= still {
                    break;
                }
                seconds = (seconds + interval).min(still);
                beat += 1;
            }
            at(t0, still)
        }
        "stale" => {
            dog.folder_beat(&key, &folder_beat(1, 10, interval), t0);
            at(t0, window + folder["stale_for"].as_f64().unwrap())
        }
        other => panic!("{other}"),
    };
    match folder["marker"].as_str() {
        Some("closed") => {
            dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), now);
        }
        Some("raised") => {
            let raised = RankEnd::closed("raised", Some("RuntimeError"));
            dog.folder_end(&key, Some(raised), Some(ATTEMPT), now);
        }
        Some("written_after_close") => {
            // A marker the reader took, then found the file grown past: withdrawn.
            dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), now);
            dog.folder_end(&key, None, Some(ATTEMPT), now);
        }
        _ => {}
    }
    if folder["stop"] == "present" {
        dog.folder_end(
            &key,
            Some(RankEnd::capture_stopped("sink_error", Some(7))),
            Some(ATTEMPT),
            now,
        );
    }
    let status = dog.statuses(now, true)[FOLDER_RUN].clone();
    (status["ranks"][0].clone(), status)
}

#[test]
fn every_folder_end_state_case_reads_as_the_case_says() {
    for case in cases("end_state") {
        let name = case["name"].as_str().unwrap();
        let (got, status) = folder_case(&case["folder"]);
        let expect = &case["expect"];
        assert_eq!(got["state"], expect["state"], "{name}: {got}");
        match expect.get("ended") {
            Some(ended) => assert_eq!(&got["ended"], ended, "{name}: {got}"),
            None => assert!(got.get("ended").is_none(), "{name}: {got}"),
        }
        match expect.get("liveness") {
            Some(liveness) => {
                assert_eq!(&got["liveness"], liveness, "{name}: {got}");
                assert!(
                    got["liveness_reason"].as_str().is_some_and(|why| !why.is_empty()),
                    "{name}: {got}"
                );
                // The stall kinds cannot be judged: the run is degraded, and says why.
                let state = tensorquill_server::watchdog::run_state(&status, &BTreeMap::new(), true);
                let reason = state["reasons"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|reason| reason["code"] == "liveness_not_checked")
                    .unwrap_or_else(|| panic!("{name}: {state}"))
                    .clone();
                assert_eq!(reason["state"], "degraded", "{name}");
                assert_eq!(reason["kinds"], json!(["rank_silent", "job_stalled"]), "{name}");
                assert_eq!(reason["ranks"], json!([0]), "{name}");
                assert_ne!(state["state"], "healthy", "{name}");
            }
            None => assert!(got.get("liveness").is_none(), "{name}: {got}"),
        }
        // Never `finished` without an end (F7), and a rank whose liveness is not judged is never called
        // silent, reconnecting or lost.
        if got.get("ended").is_none() {
            assert_ne!(got["state"], "finished", "{name}");
        }
        if got.get("liveness").is_some() {
            assert!(
                !["silent", "reconnecting", "lost"].contains(&got["state"].as_str().unwrap()),
                "{name}"
            );
        }
    }
}

#[test]
fn a_killed_job_reads_lost_within_the_floor_plus_the_stale_window_and_never_finished() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
    let window = 45.0;
    let floor = rules()["silent_floor_seconds"].as_f64().unwrap();
    assert_eq!(folder_entry(&dog, at(t0, window - 0.001))["state"], "active");
    assert_eq!(folder_entry(&dog, at(t0, window))["state"], "reconnecting");
    assert_eq!(folder_entry(&dog, at(t0, window + floor))["state"], "reconnecting");
    let lost = folder_entry(&dog, at(t0, window + floor + 0.1));
    assert_eq!(lost["state"], "lost", "{lost}");
    assert_eq!(lost["stream"], "dropped");
    for seconds in [1_000.0, 100_000.0, 1_000_000.0] {
        assert_ne!(folder_entry(&dog, at(t0, seconds))["state"], "finished");
    }
    // A stale beat whose rank was stopped keeps its stall through the drop, as a stream that drops does.
    let dog = Watchdog::new(WatchdogConfig::default());
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    for (beat, seconds) in [(1, 0.0), (2, 300.0), (3, 315.0)] {
        dog.folder_beat(&key, &folder_beat(beat, 10, 15.0), at(t0, seconds));
    }
    assert_eq!(folder_entry(&dog, at(t0, 330.0))["state"], "silent");
    let dropped = folder_entry(&dog, at(t0, 361.0));
    assert_eq!(dropped["state"], "reconnecting", "{dropped}");
    assert_eq!(dropped["stopped_as"], "silent", "{dropped}");
    assert_eq!(dropped["severity"], "warning", "{dropped}");
}

#[test]
fn a_beat_after_the_folder_s_end_leaves_the_rank_ended_and_a_new_attempt_reopens_it() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
    dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), at(t0, 1.0));
    // The session's last beat, written at its close, seen after its end marker.
    dog.folder_beat(&key, &folder_beat(2, 10, 15.0), at(t0, 2.0));
    for seconds in [2.0, 100.0, 10_000.0] {
        let got = folder_entry(&dog, at(t0, seconds));
        assert_eq!(got["state"], "finished", "{got}");
        assert_eq!(got["ended"], json!({"state": "closed", "outcome": "closed"}));
    }
    // The job started again under its run ID: a new attempt owns the rank, and the end is gone.
    let mut next = folder_beat(1, 0, 15.0);
    next.attempt = Some(ATTEMPT + 1);
    dog.folder_beat(&key, &next, at(t0, 20_000.0));
    let got = folder_entry(&dog, at(t0, 20_000.0));
    assert_eq!(got["stream"], "open", "{got}");
    assert_eq!(got["attempt"], ATTEMPT + 1, "{got}");
    assert!(got.get("ended").is_none(), "{got}");
    assert_ne!(got["state"], "finished");
}

/// Round 7, item 1, for a rank still held (the review of round 7): a beat naming no attempt is never taken for a
/// rank that ended, closed by its end marker or ended by a stop notice: its state, its end, its last step and the
/// beat its status carries stay as they were. A beat naming the rank's attempt after its end is taken as before
/// (the session's last beat, written at its close: `a_beat_after_the_folder_s_end_leaves_the_rank_ended...`).
#[test]
fn a_beat_naming_no_attempt_is_not_taken_for_a_held_rank_that_ended() {
    for end in [
        RankEnd::closed("closed", None),
        RankEnd::capture_stopped("sink_error", Some(3)),
    ] {
        let dog = Watchdog::new(WatchdogConfig::default());
        let key = folder_key();
        let t0 = Instant::now();
        dog.batch(&key, ATTEMPT, Some(4), None, t0);
        dog.folder_end(&key, Some(end.clone()), Some(ATTEMPT), at(t0, 1.0));
        let before = dog.statuses(at(t0, 2.0), true)[FOLDER_RUN].clone();
        let text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": FOLDER_RUN, "rank": 0, "phase": "train",
                          "work": 5, "beat": 9, "interval_seconds": 15.0, "capture_stopped": "sink_error"});
        let beat = read_beat_file(text.to_string().as_bytes(), FOLDER_RUN, 0).unwrap();
        assert_eq!(beat.attempt, None);
        assert!(!dog.folder_beat(&key, &beat, at(t0, 2.0)), "{end:?}: taken");
        let after = dog.statuses(at(t0, 2.0), true)[FOLDER_RUN].clone();
        for field in ["state", "ended", "last_step", "attempt"] {
            assert_eq!(after["ranks"][0][field], before["ranks"][0][field], "{end:?}: {field}");
        }
        assert_eq!(
            after["restart"][0]["beat"], before["restart"][0]["beat"],
            "{end:?}: the beat carried"
        );
    }
}

#[test]
fn an_end_found_before_the_rank_s_first_beat_or_rows_is_kept_when_they_come() {
    // A server started over a finished folder: the reader may find the end marker before it reads the
    // beat file or the rows, in any order.
    let key = folder_key();
    let t0 = Instant::now();
    for order in ["beat then rows", "rows then beat"] {
        let dog = Watchdog::new(WatchdogConfig::default());
        let stopped = RankEnd::capture_stopped("sink_error", Some(7));
        assert!(dog.folder_end(&key, Some(stopped.clone()), Some(ATTEMPT), t0));
        if order == "beat then rows" {
            dog.folder_beat(&key, &folder_beat(4, 10, 15.0), at(t0, 1.0));
            dog.batch(&key, ATTEMPT, Some(9), None, at(t0, 1.0));
        } else {
            dog.batch(&key, ATTEMPT, Some(9), None, at(t0, 1.0));
            dog.folder_beat(&key, &folder_beat(4, 10, 15.0), at(t0, 1.0));
        }
        for seconds in [1.0, 1_000.0] {
            let got = folder_entry(&dog, at(t0, seconds));
            assert_eq!(got["state"], "capture_stopped", "{order}: {got}");
            assert_eq!(got["ended"], stopped.to_json(), "{order}: {got}");
            assert_eq!(got["capture_stopped"]["reason"], "sink_error", "{order}: {got}");
        }
    }
    // The end of an attempt placed before the owner is not taken.
    let dog = Watchdog::new(WatchdogConfig::default());
    let mut next = folder_beat(1, 0, 15.0);
    next.attempt = Some(ATTEMPT + 1);
    dog.folder_beat(&key, &folder_beat(1, 0, 15.0), t0);
    dog.folder_beat(&key, &next, at(t0, 1.0));
    assert!(!dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), at(t0, 2.0)));
    let got = folder_entry(&dog, at(t0, 2.0));
    assert!(got.get("ended").is_none(), "{got}");
    assert_ne!(got["state"], "finished");
}

#[test]
fn a_rank_whose_liveness_is_not_judged_is_never_silent_and_its_end_still_reads() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.folder_liveness(&key, Some("no beat file"), t0);
    assert_eq!(folder_entry(&dog, t0)["state"], "active");
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    for seconds in [100.0, 1_000.0, 100_000.0] {
        let got = folder_entry(&dog, at(t0, seconds));
        assert_eq!(got["state"], "active", "{got}");
        assert!(got["severity"].is_null(), "{got}");
        assert_eq!(got["liveness"], "not_checked");
        assert_eq!(got["liveness_reason"], "no beat file");
    }
    let status = dog.statuses(at(t0, 1_000.0), true)[FOLDER_RUN].clone();
    assert_eq!(status["summary"], "active");
    assert!(status["incidents"].as_array().unwrap().is_empty(), "{status}");
    let stopped = RankEnd::capture_stopped("writer_behind", None);
    dog.folder_end(&key, Some(stopped), Some(ATTEMPT), at(t0, 1_000.0));
    let got = folder_entry(&dog, at(t0, 1_001.0));
    assert_eq!(got["state"], "capture_stopped", "{got}");
    assert_eq!(
        got["ended"],
        json!({"state": "capture_stopped", "reason": "writer_behind", "step": null})
    );
    // Judged again once the reader says so (a beat file appeared): by the beat file from then on.
    dog.folder_liveness(&key, None, at(t0, 1_002.0));
    assert!(folder_entry(&dog, at(t0, 1_002.0)).get("liveness").is_none());
}

#[test]
fn the_lines_skipped_and_left_out_are_in_the_rank_s_entry_only_when_not_zero() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    let got = folder_entry(&dog, t0);
    assert!(
        got.get("lines_skipped").is_none() && got.get("lines_left_out").is_none(),
        "{got}"
    );
    dog.folder_lines(&key, 3, 0, t0);
    let got = folder_entry(&dog, t0);
    assert_eq!(got["lines_skipped"], 3);
    assert!(got.get("lines_left_out").is_none(), "{got}");
    // Totals, as the reader keeps them in its offset object: set, never added.
    dog.folder_lines(&key, 5, 2, t0);
    dog.folder_lines(&key, 5, 2, t0);
    let got = folder_entry(&dog, t0);
    assert_eq!(
        (got["lines_skipped"].clone(), got["lines_left_out"].clone()),
        (json!(5), json!(2))
    );
    // Kept over a restart, from the entry.
    let status = dog.statuses(t0, true)[FOLDER_RUN].clone();
    let restarted = Watchdog::new(WatchdogConfig::default());
    assert_eq!(restarted.restore(FOLDER_RUN, &status, t0), Ok(true));
    let got = folder_entry(&restarted, t0);
    assert_eq!(
        (got["lines_skipped"].clone(), got["lines_left_out"].clone()),
        (json!(5), json!(2))
    );
    // A run state over a status with counts is as before: the counts are a count only.
    let reports: BTreeMap<i32, RankReport> = BTreeMap::new();
    let state = tensorquill_server::watchdog::run_state(&status, &reports, true);
    assert!(state["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .all(|reason| reason["code"] != "liveness_not_checked"));
}

#[test]
fn a_beat_file_that_is_not_one_is_not_read() {
    let good = json!({"marker": "tensorquill_beat", "version": 1, "run_id": FOLDER_RUN, "rank": 0, "attempt": ATTEMPT,
                      "phase": "eval", "work": 12, "beat": 3, "interval_seconds": 15.0,
                      "capture_stopped": "sink_error", "capture_stopped_step": 7});
    let beat = read_beat_file(good.to_string().as_bytes(), FOLDER_RUN, 0).unwrap();
    assert_eq!(beat.attempt, Some(ATTEMPT));
    assert_eq!((beat.beat, beat.work, beat.phase.as_str()), (3, Some(12), "eval"));
    assert_eq!(beat.capture_stopped.as_deref(), Some("sink_error"));
    assert_eq!(beat.capture_stopped_step, Some(Some(7)));
    for (why, text) in [
        ("not JSON", "{\"marker\": ".to_string()),
        (
            "another marker",
            good.to_string()
                .replace("tensorquill_beat", "tensorquill_capture_stopped"),
        ),
        (
            "another version",
            good.to_string().replace("\"version\":1", "\"version\":2"),
        ),
        ("another run", good.to_string().replace(FOLDER_RUN, "another-run")),
        ("another rank", good.to_string().replace("\"rank\":0", "\"rank\":1")),
        ("no counter", good.to_string().replace("\"beat\":3,", "")),
    ] {
        assert!(
            read_beat_file(text.as_bytes(), FOLDER_RUN, 0).is_none(),
            "{why}: {text}"
        );
    }
}

// --- the same entries through `Ingest`, on the real clock ------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_folder_s_entries_through_ingest_read_as_a_stream_s_do() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let ingest = &server.ingest;
    let run = FOLDER_RUN;
    // A beat file with an interval of 50 ms: stale after the larger of three intervals and half the floor.
    let beat = folder_beat(1, 0, 0.05);
    assert!(
        ingest.folder_beat(run, 0, &beat).await.unwrap(),
        "the first look is a beat"
    );
    assert!(
        !ingest.folder_beat(run, 0, &beat).await.unwrap(),
        "the same counter is no beat"
    );
    // The attempt is placed in the rank's order as a heartbeat's is.
    assert!(dir
        .path()
        .join("runs")
        .join(run)
        .join("rank=0")
        .join("attempts.json")
        .is_file());
    assert_eq!(entry(&server, run)["stream"], "open");
    until("the beat stale", || entry(&server, run)["state"] == "reconnecting").await;
    until("the rank lost", || entry(&server, run)["state"] == "lost").await;
    assert!(ingest.folder_beat(run, 0, &folder_beat(2, 1, 0.05)).await.unwrap());
    assert_eq!(entry(&server, run)["stream"], "open");
    // The end, and its withdrawal.
    let closed = RankEnd::closed("closed", None);
    assert!(ingest.folder_end(run, 0, Some(closed), Some(ATTEMPT)).await.unwrap());
    assert_eq!(entry(&server, run)["state"], "finished");
    tokio::time::sleep(FLOOR).await;
    assert_eq!(entry(&server, run)["state"], "finished");
    ingest.folder_end(run, 0, None, Some(ATTEMPT)).await.unwrap();
    assert!(entry(&server, run).get("ended").is_none());
    // The counts, and a rank whose liveness cannot be judged.
    ingest.folder_lines(run, 0, 4, 1).await.unwrap();
    ingest.folder_liveness(run, 0, Some("no beat file")).await.unwrap();
    let got = entry(&server, run);
    assert_eq!(
        (got["lines_skipped"].clone(), got["lines_left_out"].clone()),
        (json!(4), json!(1)),
        "{got}"
    );
    assert_eq!(got["liveness"], "not_checked");
    ingest.write_watchdog().await;
    let written: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("runs").join(run).join("watchdog.json")).unwrap())
            .unwrap();
    assert_eq!(written["ranks"][0]["liveness"], "not_checked", "{written}");
    assert!(written["run_state"]["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|reason| reason["code"] == "liveness_not_checked"));
    // A run ID the store cannot hold, or a rank over the limit, is refused as a stream's would be.
    for (run, rank) in [("../up", 0), ("fine", 100_000), ("fine", -1)] {
        assert_eq!(
            ingest.folder_end(run, rank, None, None).await.unwrap_err().code(),
            tonic::Code::InvalidArgument,
            "{run} {rank}"
        );
        assert!(ingest.folder_rows(run, rank).is_err(), "{run} {rank}");
    }
}

/// The metadata of a batch the folder reader makes from a records file: the sender's, with no claim.
fn folder_metadata(run: &str, steps: &std::ops::Range<i64>, end: i64) -> String {
    json!({"schema_version": 2, "run_id": run, "rank": 0, "min_step": steps.start, "max_step": steps.end - 1,
           "end_byte_offset": end})
    .to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_from_a_folder_are_stored_and_acknowledged_with_a_stream_s_checks_and_watermarks() {
    let dir = tempfile::tempdir().unwrap();
    let held_config = IngestConfig {
        flush_steps: 50,
        ..config()
    };
    let server = start(dir.path(), held_config).await;
    let run = "fr4-folder-rows";
    let mut rows = server.ingest.folder_rows(run, 0).unwrap();
    // Lane FR-2 runs it on a spawned task: the future is Send.
    fn send<T: Send>(future: T) -> T {
        future
    }
    send(rows.put(batch(run, 0..50), folder_metadata(run, &(0..50), 500).as_bytes()))
        .await
        .unwrap();
    rows.put(batch(run, 50..100), folder_metadata(run, &(50..100), 1000).as_bytes())
        .await
        .unwrap();
    assert_eq!(
        rows.acknowledged(),
        Some(1000),
        "two parts of 50 steps, each stored and acknowledged"
    );
    // Steps 100 to 120 held: the read API's `read_stops_at_stored`.
    rows.put(batch(run, 100..121), folder_metadata(run, &(100..121), 1210).as_bytes())
        .await
        .unwrap();
    assert_eq!(
        rows.acknowledged(),
        Some(1000),
        "nothing acknowledged before it is stored"
    );
    assert_eq!(stored_steps(dir.path(), run), (0..100).collect::<Vec<_>>());
    assert_eq!(
        server.ingest.held(run, 0),
        Some(Held {
            rows: 21,
            first_step: 100,
            last_step: 120
        })
    );
    // Rows sent again (a reader started again from its saved offset) are not stored twice.
    rows.put(batch(run, 90..121), folder_metadata(run, &(90..121), 1210).as_bytes())
        .await
        .unwrap();
    assert_eq!(server.ingest.held(run, 0).map(|held| held.rows), Some(21));
    assert_eq!(rows.flush().await.unwrap(), Some(1210));
    assert_eq!(server.ingest.held(run, 0), None);
    assert_eq!(stored_steps(dir.path(), run), (0..121).collect::<Vec<_>>());
    assert_eq!(entry(&server, run)["last_step"], 120);
    assert_eq!(entry(&server, run)["rows_not_newer"], 31);
    // A batch of another run is refused as a stream's is, and nothing of it is stored.
    let refused = rows
        .put(
            batch(run, 121..122),
            folder_metadata("another-run", &(121..122), 1220).as_bytes(),
        )
        .await
        .unwrap_err();
    assert_eq!(refused.code(), tonic::Code::InvalidArgument);
    assert_eq!(rows.close().await.unwrap(), Some(1210));
    assert_eq!(stored_steps(dir.path(), run), (0..121).collect::<Vec<_>>());
    assert_eq!(server.ingest.held("never-seen", 0), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_s_rows_held_and_not_yet_written_are_counted_beside_the_buffer() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        IngestConfig {
            flush_steps: 50,
            ..config()
        },
    )
    .await;
    let run = "fr4-held";
    let mut all = messages(run, batch(run, 0..50), &metadata(run, &(0..50), 500, true, None), true);
    all.extend(messages(
        run,
        batch(run, 50..100),
        &metadata(run, &(50..100), 1000, true, None),
        false,
    ));
    all.extend(messages(
        run,
        batch(run, 100..121),
        &metadata(run, &(100..121), 1210, true, None),
        false,
    ));
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in all {
        sender.send(Ok(message)).unwrap();
    }
    let channel = Channel::from_shared(server.address.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut flight = FlightClient::new(channel);
    let mut acks = flight.do_put(UnboundedReceiverStream::new(outgoing)).await.unwrap();
    for want in [500, 1000] {
        let reply = tokio::time::timeout(BOUND, acks.next())
            .await
            .expect("no acknowledgement");
        let reply: Value = serde_json::from_slice(&reply.unwrap().unwrap().app_metadata).unwrap();
        assert_eq!(reply["end_byte_offset"], want);
    }
    until("steps 100 to 120 held", || server.ingest.held(run, 0).is_some()).await;
    assert_eq!(
        server.ingest.held(run, 0),
        Some(Held {
            rows: 21,
            first_step: 100,
            last_step: 120
        })
    );
    drop(sender); // the stream's end stores what it holds
    while let Some(reply) = tokio::time::timeout(BOUND, acks.next())
        .await
        .expect("the call never ended")
    {
        reply.unwrap();
    }
    assert_eq!(server.ingest.held(run, 0), None);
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

/// Item 8 a: an end that arrived on a stream that then ends in an error is no end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_followed_by_a_stream_error_is_no_end() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    for (run, rank_end) in [
        ("fr4-end-then-error", json!({"state": "closed", "outcome": "closed"})),
        (
            "fr4-stop-then-error",
            json!({"state": "capture_stopped", "reason": "sink_error", "step": 2}),
        ),
    ] {
        let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
        all.extend(messages(
            run,
            batch(run, 0..0),
            &metadata(run, &(0..0), 30, true, Some(&rank_end)),
            false,
        ));
        let stream = open_stream(&server.address, all, 2).await;
        stream.fail(run).await;
        until("the stream's end", || entry(&server, run)["stream"] == "dropped").await;
        let got = entry(&server, run);
        assert_eq!(got["state"], "reconnecting", "{run}: {got}");
        assert!(got.get("ended").is_none(), "{run}: {got}");
        assert!(got.get("capture_stopped").is_none(), "{run}: {got}");
        until("the rank lost", || entry(&server, run)["state"] == "lost").await;
    }
}

/// Item 2: no value of either end key refuses a batch the base took: the rows are stored and
/// acknowledged as on the base. An `end_version` that cannot be read declares the end message (the key is
/// there, and only a sender of the end message writes it); a `rank_end` that cannot be read is no end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_value_of_the_end_keys_refuses_a_batch_the_base_took() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let digits = format!("1{}", "0".repeat(399));
    // A lone surrogate escape: a backslash, then "ud800".
    let surrogate = format!("{}{}", "\\", "ud800");
    let values: Vec<(&str, Vec<u8>)> = vec![
        ("lone-surrogate", format!("\"{surrogate}\"").into_bytes()),
        ("lone-surrogate-key", format!("{{\"{surrogate}\": 1}}").into_bytes()),
        ("invalid-utf8", b"\"\xff\xfe\"".to_vec()),
        ("past-the-float-range", b"1e999".to_vec()),
        ("four-hundred-digits", digits.clone().into_bytes()),
    ];
    // end_version: each value on the rows' batch, and the key twice.
    let mut cases: Vec<(String, Vec<u8>)> = values
        .iter()
        .map(|(name, value)| {
            (
                format!("fr4-version-{name}"),
                [b", \"end_version\": ".to_vec(), value.clone()].concat(),
            )
        })
        .collect();
    cases.push((
        "fr4-version-twice".to_string(),
        b", \"end_version\": 1, \"end_version\": 1".to_vec(),
    ));
    for (run, extra) in &cases {
        let base = metadata(run, &(0..3), 30, false, None);
        let text = [base.as_bytes()[..base.len() - 1].to_vec(), extra.clone(), b"}".to_vec()].concat();
        let (acks, ended) = put(&server.address, messages_raw(run, batch(run, 0..3), &text, true)).await;
        assert!(ended.is_none(), "{run}: refused {ended:?}");
        assert_eq!(acks, [30], "{run}");
        assert_eq!(stored_steps(dir.path(), run), [0, 1, 2], "{run}");
        let got = entry(&server, run);
        assert_eq!(got["state"], "reconnecting", "{run}: {got}");
        assert_eq!(got["ended"]["state"], "without_notice", "{run}: {got}");
    }
    // rank_end: each value where an end keeps it (a word, a key, a step), and the key twice.
    let mut ends: Vec<(String, Vec<u8>)> = Vec::new();
    for (name, value) in &values {
        let in_place = if name.contains("key") {
            [
                b"{\"state\": \"closed\", ".to_vec(),
                value[1..value.len() - 1].to_vec(),
                b"}".to_vec(),
            ]
            .concat()
        } else if value.first() == Some(&b'"') {
            [
                b"{\"state\": \"closed\", \"outcome\": ".to_vec(),
                value.clone(),
                b"}".to_vec(),
            ]
            .concat()
        } else {
            [
                b"{\"state\": \"capture_stopped\", \"reason\": \"sink_error\", \"step\": ".to_vec(),
                value.clone(),
                b"}".to_vec(),
            ]
            .concat()
        };
        ends.push((
            format!("fr4-end-{name}"),
            [b", \"rank_end\": ".to_vec(), in_place].concat(),
        ));
    }
    ends.push((
        "fr4-end-twice".to_string(),
        b", \"rank_end\": {\"state\": \"closed\", \"outcome\": \"closed\"}, \"rank_end\": {\"state\": \"closed\", \"outcome\": \"closed\"}"
            .to_vec(),
    ));
    for (run, extra) in &ends {
        let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
        let base = metadata(run, &(0..0), 30, true, None);
        let text = [base.as_bytes()[..base.len() - 1].to_vec(), extra.clone(), b"}".to_vec()].concat();
        all.extend(messages_raw(run, batch(run, 0..0), &text, false));
        let (acks, ended) = put(&server.address, all).await;
        assert!(ended.is_none(), "{run}: refused {ended:?}");
        assert_eq!(acks.last(), Some(&30), "{run}");
        assert_eq!(stored_steps(dir.path(), run), [0, 1, 2], "{run}");
        let got = entry(&server, run);
        assert_eq!(got["state"], "reconnecting", "{run}: {got}");
        assert_eq!(got["ended"]["state"], "without_notice", "{run}: {got}");
    }
}

/// Item 5: an end that arrived on a stream whose input ended without error is the rank's end for its
/// attempt; an older connection of the rank that is still counted and then ends in an error does not
/// unsay it. Both orders, closed and capture stopped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_is_kept_when_an_older_connection_of_the_rank_errors_after_it() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    for (name, rank_end, state) in [
        ("closed", json!({"state": "closed", "outcome": "closed"}), "finished"),
        (
            "stopped",
            json!({"state": "capture_stopped", "reason": "sink_error", "step": 4}),
            "capture_stopped",
        ),
    ] {
        for older_fails_first in [false, true] {
            let run = format!("fr4-two-connections-{name}-{older_fails_first}");
            let run = run.as_str();
            let older = open_stream(
                &server.address,
                messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true),
                1,
            )
            .await;
            if older_fails_first {
                older.fail(run).await;
                let mut newer = messages(run, batch(run, 3..5), &metadata(run, &(3..5), 50, true, None), true);
                newer.extend(messages(
                    run,
                    batch(run, 0..0),
                    &metadata(run, &(0..0), 50, true, Some(&rank_end)),
                    false,
                ));
                let (_, ended) = put(&server.address, newer).await;
                assert!(ended.is_none());
            } else {
                let mut newer = messages(run, batch(run, 3..5), &metadata(run, &(3..5), 50, true, None), true);
                newer.extend(messages(
                    run,
                    batch(run, 0..0),
                    &metadata(run, &(0..0), 50, true, Some(&rank_end)),
                    false,
                ));
                let (_, ended) = put(&server.address, newer).await;
                assert!(ended.is_none());
                older.fail(run).await;
                until("the older connection's end", || entry(&server, run)["stream"] != "open").await;
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            let got = entry(&server, run);
            assert_eq!(got["state"], state, "{run}: {got}");
            assert_eq!(got["ended"], rank_end, "{run}: {got}");
            assert_eq!(got["stream"], "finished", "{run}: {got}");
            tokio::time::sleep(FLOOR + Duration::from_millis(200)).await;
            assert_eq!(entry(&server, run)["state"], state, "{run}, after the floor");
        }
    }
}

/// Item 1, through the watchdog's own calls on the cases' clock: every way a newer attempt comes to own
/// the rank leaves the older attempt's end, and the rank is judged anew (a killed newer attempt reads
/// `lost`, F7).
#[test]
fn every_way_a_newer_attempt_takes_the_rank_leaves_the_older_attempt_s_end() {
    let key = folder_key();
    let newer = ATTEMPT + 1;
    let ended_by_the_folder = |t0: Instant| {
        let dog = Watchdog::new(WatchdogConfig::default());
        dog.batch(&key, ATTEMPT, Some(9), None, t0);
        dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
        let stopped = RankEnd::capture_stopped("sink_error", Some(9));
        assert!(dog.folder_end(&key, Some(stopped), Some(ATTEMPT), at(t0, 1.0)));
        assert_eq!(folder_entry(&dog, at(t0, 1.0))["state"], "capture_stopped");
        dog
    };
    let t0 = Instant::now();
    // Rows of the newer attempt, before its beat is looked at.
    let dog = ended_by_the_folder(t0);
    dog.batch(&key, newer, Some(0), None, at(t0, 100.0));
    let got = folder_entry(&dog, at(t0, 100.0));
    assert_eq!(got["attempt"], newer, "{got}");
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert!(
        !["finished", "capture_stopped"].contains(&got["state"].as_str().unwrap()),
        "{got}"
    );
    // Its beat, then nothing more: it is killed.
    let mut beat = folder_beat(1, 0, 15.0);
    beat.attempt = Some(newer);
    dog.folder_beat(&key, &beat, at(t0, 101.0));
    assert_eq!(folder_entry(&dog, at(t0, 101.0))["stream"], "open");
    assert_eq!(folder_entry(&dog, at(t0, 101.0 + 45.0 + 300.1))["state"], "lost");
    assert_eq!(folder_entry(&dog, at(t0, 5_000.0))["state"], "lost");
    // Rows of the newer attempt and no beat of it ever: reconnecting, then lost, never the old end.
    let dog = ended_by_the_folder(t0);
    dog.batch(&key, newer, Some(0), None, at(t0, 100.0));
    assert_eq!(folder_entry(&dog, at(t0, 100.0 + 45.0 + 300.1))["state"], "lost");
    // Its beat first.
    let dog = ended_by_the_folder(t0);
    dog.folder_beat(&key, &beat, at(t0, 100.0));
    let got = folder_entry(&dog, at(t0, 100.0));
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert_eq!(got["stream"], "open", "{got}");
    // Its own end.
    let dog = ended_by_the_folder(t0);
    let closed = RankEnd::closed("closed", None);
    assert!(dog.folder_end(&key, Some(closed.clone()), Some(newer), at(t0, 100.0)));
    let got = folder_entry(&dog, at(t0, 100.0));
    assert_eq!(
        (got["state"].clone(), got["ended"].clone()),
        (json!("finished"), closed.to_json()),
        "{got}"
    );
    assert!(got.get("capture_stopped").is_none(), "{got}");
    // A stream's end, then a stream of the newer attempt that opens and sends its rows.
    let dog = Watchdog::new(WatchdogConfig::default());
    let streamed = ("fr4-streamed".to_string(), 0);
    dog.stream_opened(&streamed, t0);
    dog.batch(&streamed, ATTEMPT, Some(9), None, t0);
    let stopped = RankEnd::capture_stopped("sink_error", Some(9));
    dog.stream_closed(&streamed, StreamClose::Clean(Some(stopped)), at(t0, 1.0));
    assert_eq!(
        dog.statuses(at(t0, 1.0), true)["fr4-streamed"]["ranks"][0]["state"],
        "capture_stopped"
    );
    dog.stream_opened(&streamed, at(t0, 100.0));
    dog.batch(&streamed, newer, Some(0), None, at(t0, 100.0));
    let got = dog.statuses(at(t0, 100.0), true)["fr4-streamed"]["ranks"][0].clone();
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert_eq!(got["state"], "active", "{got}");
    // A restart, then the store's order naming the newer attempt.
    let dog = ended_by_the_folder(t0);
    dog.batch(&(FOLDER_RUN.to_string(), 1), ATTEMPT, Some(9), None, t0);
    let status = dog.statuses(at(t0, 2.0), true)[FOLDER_RUN].clone();
    let restarted = Watchdog::new(WatchdogConfig::default());
    assert_eq!(restarted.restore(FOLDER_RUN, &status, at(t0, 3.0)), Ok(true));
    assert_eq!(
        folder_entry(&restarted, at(t0, 3.0))["ended"]["state"],
        "capture_stopped"
    );
    let mut order = tensorquill_server::storage::AttemptOrder::default();
    order.place_claim(ATTEMPT, 1);
    order.place_claim(newer, 2);
    order.on_disk = true;
    restarted.load_order(&key, order, at(t0, 4.0));
    let got = folder_entry(&restarted, at(t0, 4.0));
    assert_eq!(got["attempt"], newer, "{got}");
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert!(
        !["finished", "capture_stopped"].contains(&got["state"].as_str().unwrap()),
        "{got}"
    );
}

/// Item 1 through the folder's entries and a stream: the newer attempt's rows taken by `FolderRows` before
/// its beat is looked at, and a newer attempt's stream after a stream's end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_newer_attempt_s_rows_leave_the_older_end_through_ingest_and_over_a_stream() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let ingest = &server.ingest;
    let newer = ATTEMPT + 1;
    let run = "fr4-newer-rows";
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch(run, 0..3), folder_metadata(run, &(0..3), 30).as_bytes())
        .await
        .unwrap();
    let beat = read_beat_file(
        json!({"marker": "tensorquill_beat", "version": 1, "run_id": run, "rank": 0, "attempt": ATTEMPT,
               "phase": "train", "work": 3, "beat": 1, "interval_seconds": 15.0})
        .to_string()
        .as_bytes(),
        run,
        0,
    )
    .unwrap();
    assert!(ingest.folder_beat(run, 0, &beat).await.unwrap());
    assert!(ingest
        .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
        .await
        .unwrap());
    assert_eq!(entry(&server, run)["state"], "finished");
    rows.put(
        batch_of(run, 0, newer, 0..2),
        folder_metadata(run, &(0..2), 50).as_bytes(),
    )
    .await
    .unwrap();
    let got = entry(&server, run);
    assert_eq!(got["attempt"], newer, "{got}");
    assert!(got.get("ended").is_none(), "{got}");
    assert_ne!(got["state"], "finished", "{got}");
    rows.close().await.unwrap();
    // Over streams: the older attempt's stream ends with its stop; the newer attempt's stream opens.
    let run = "fr4-newer-stream";
    let stopped = json!({"state": "capture_stopped", "reason": "sink_error", "step": 2});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&stopped)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    assert_eq!(entry(&server, run)["state"], "capture_stopped");
    let text = json!({"schema_version": 2, "run_id": run, "rank": 0, "min_step": 0, "max_step": 1,
                      "end_byte_offset": 20, "sender_attempt": newer, "end_version": 1})
    .to_string();
    let stream = open_stream(
        &server.address,
        messages(run, batch_of(run, 0, newer, 0..2), &text, true),
        1,
    )
    .await;
    let got = entry(&server, run);
    assert_eq!(got["attempt"], newer, "{got}");
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert_eq!(got["state"], "active", "{got}");
    drop(stream);
}

/// Item 4: an end withdrawn long after it came starts the rank's clocks at the withdrawal: no stall,
/// no severity, and no incident for a job that just started again.
#[test]
fn an_end_withdrawn_after_a_long_finish_starts_the_rank_s_clock_at_the_withdrawal() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
    dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), at(t0, 1.0));
    assert_eq!(folder_entry(&dog, at(t0, 3_599.0))["state"], "finished");
    dog.folder_end(&key, None, None, at(t0, 3_600.0));
    for seconds in [3_600.0, 3_601.0, 3_644.0] {
        let status = dog.statuses(at(t0, seconds), true)[FOLDER_RUN].clone();
        let got = &status["ranks"][0];
        assert!(
            ["active", "starting"].contains(&got["state"].as_str().unwrap()),
            "{seconds}: {got}"
        );
        assert!(got["severity"].is_null(), "{seconds}: {got}");
        assert!(
            status["incidents"].as_array().unwrap().is_empty(),
            "{seconds}: {status}"
        );
        assert_eq!(status["summary"], "active", "{seconds}");
    }
    // No beat since: stale from the withdrawal, reconnecting with no severity, then lost.
    let got = folder_entry(&dog, at(t0, 3_600.0 + 45.0 + 1.0));
    assert_eq!(got["state"], "reconnecting", "{got}");
    assert!(got["severity"].is_null(), "{got}");
    assert_eq!(folder_entry(&dog, at(t0, 3_600.0 + 45.0 + 300.1))["state"], "lost");
}

/// Item 6: a rank whose liveness is not judged is shown with an open stream, also when its beat had gone
/// stale before, and it stays not judged over a restart, never `reconnecting` or `lost`.
#[test]
fn a_rank_whose_liveness_is_not_judged_has_an_open_stream_and_keeps_that_over_a_restart() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
    assert_eq!(folder_entry(&dog, at(t0, 50.0))["stream"], "dropped");
    dog.folder_liveness(
        &key,
        Some("the records folder is on a network filesystem"),
        at(t0, 60.0),
    );
    let got = folder_entry(&dog, at(t0, 61.0));
    assert_eq!(
        (got["state"].clone(), got["stream"].clone()),
        (json!("active"), json!("open")),
        "{got}"
    );
    // Over a restart: restored as not judged, with its reason.
    let status = dog.statuses(at(t0, 62.0), true)[FOLDER_RUN].clone();
    let restarted = Watchdog::new(WatchdogConfig::default());
    assert_eq!(restarted.restore(FOLDER_RUN, &status, at(t0, 63.0)), Ok(true));
    for seconds in [63.0, 63.0 + 1_800.0 + 1.0, 100_000.0] {
        let got = folder_entry(&restarted, at(t0, seconds));
        assert_eq!(got["state"], "active", "{seconds}: {got}");
        assert_eq!(got["stream"], "open", "{seconds}: {got}");
        assert_eq!(got["liveness"], "not_checked", "{seconds}: {got}");
        assert_eq!(got["liveness_reason"], "the records folder is on a network filesystem");
    }
    // Ended, it keeps its reason over a restart too, and reads not judged again once its end is withdrawn.
    restarted.folder_end(
        &key,
        Some(RankEnd::closed("closed", None)),
        Some(ATTEMPT),
        at(t0, 100_001.0),
    );
    restarted.batch(&(FOLDER_RUN.to_string(), 1), ATTEMPT, Some(9), None, at(t0, 100_001.0));
    let status = restarted.statuses(at(t0, 100_002.0), true)[FOLDER_RUN].clone();
    let again = Watchdog::new(WatchdogConfig::default());
    assert_eq!(again.restore(FOLDER_RUN, &status, at(t0, 100_003.0)), Ok(true));
    assert_eq!(folder_entry(&again, at(t0, 100_003.0))["state"], "finished");
    again.folder_end(&key, None, None, at(t0, 100_004.0));
    let got = folder_entry(&again, at(t0, 200_000.0));
    assert_eq!(
        (got["state"].clone(), got["liveness"].clone()),
        (json!("active"), json!("not_checked")),
        "{got}"
    );
}

/// Item 3: a run the server settled and let go of (its status finished or abandoned, and written) is not
/// brought back by a look that shows nothing new about it: nothing is held and nothing is written. A look
/// that shows something new takes it up again. After the server's own eviction, and after a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_look_that_shows_nothing_new_about_a_run_let_go_of_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let let_go = IngestConfig {
        evict_after: Duration::ZERO,
        abandon_after: Duration::from_millis(300),
        watchdog_interval: Duration::from_secs(10),
        ..config()
    };
    let server = start(dir.path(), let_go.clone()).await;
    let status_of =
        |run: &str| std::fs::read_to_string(dir.path().join("runs").join(run).join("watchdog.json")).unwrap();
    let closed = RankEnd::closed("closed", None);
    let (finished, unjudged, killed) = ("fr4-let-go-finished", "fr4-let-go-unjudged", "fr4-let-go-killed");
    {
        let ingest = &server.ingest;
        // A finished run, with a beat file and lines counted; a finished run whose liveness is not judged.
        let mut rows = ingest.folder_rows(finished, 0).unwrap();
        rows.put(batch(finished, 0..3), folder_metadata(finished, &(0..3), 30).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
        assert!(ingest
            .folder_beat(finished, 0, &let_go_beat(finished, 5, 15.0))
            .await
            .unwrap());
        ingest.folder_lines(finished, 0, 2, 1).await.unwrap();
        ingest
            .folder_end(finished, 0, Some(closed.clone()), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.folder_liveness(unjudged, 0, Some("no beat file")).await.unwrap();
        ingest.folder_lines(unjudged, 0, 4, 0).await.unwrap();
        ingest
            .folder_end(unjudged, 0, Some(closed.clone()), Some(ATTEMPT))
            .await
            .unwrap();
        // A killed job: one beat, then nothing; stale, lost, and abandoned.
        assert!(ingest
            .folder_beat(killed, 0, &let_go_beat(killed, 1, 0.05))
            .await
            .unwrap());
        until("the killed job abandoned", || {
            ingest.watchdog_statuses()[killed]["abandoned"] == true
        })
        .await;
        ingest.write_watchdog().await; // written settled, and let go of at once (evict_after 0)
        for run in [finished, unjudged, killed] {
            assert!(!ingest.watchdog_statuses().contains_key(run), "{run} was not let go of");
        }
    }
    let written: Vec<String> = [finished, unjudged, killed].iter().map(|run| status_of(run)).collect();
    // The reader's looks, as it makes them every second, over the same files, then a status pass.
    for restarted in [false, true] {
        // First the server that let them go; then a server started again on the store, which takes up
        // no settled run.
        let again = if restarted {
            let again = start(dir.path(), let_go.clone()).await;
            assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 0);
            Some(again)
        } else {
            None
        };
        let host = again.as_ref().unwrap_or(&server);
        let ingest = &host.ingest;
        for _ in 0..3 {
            ingest
                .folder_beat(finished, 0, &let_go_beat(finished, 5, 15.0))
                .await
                .unwrap();
            ingest
                .folder_end(finished, 0, Some(closed.clone()), Some(ATTEMPT))
                .await
                .unwrap();
            ingest.folder_lines(finished, 0, 2, 1).await.unwrap();
            ingest.folder_liveness(finished, 0, None).await.unwrap();
            ingest.folder_liveness(unjudged, 0, Some("no beat file")).await.unwrap();
            ingest.folder_lines(unjudged, 0, 4, 0).await.unwrap();
            ingest
                .folder_end(unjudged, 0, Some(closed.clone()), Some(ATTEMPT))
                .await
                .unwrap();
            ingest
                .folder_beat(killed, 0, &let_go_beat(killed, 1, 0.05))
                .await
                .unwrap();
            ingest.folder_end(killed, 0, None, None).await.unwrap();
            ingest.folder_lines(killed, 0, 0, 0).await.unwrap();
        }
        ingest.write_watchdog().await;
        for (run, before) in [finished, unjudged, killed].iter().zip(&written) {
            assert!(
                !ingest.watchdog_statuses().contains_key(*run),
                "{run} came back (restarted {restarted})"
            );
            assert_eq!(
                &status_of(run),
                before,
                "{run}: its status was written again (restarted {restarted})"
            );
        }
        if restarted {
            // Something new: the job started again (a new session's beat), or the marker withdrawn.
            let mut next = let_go_beat(finished, 1, 15.0);
            next.attempt = Some(ATTEMPT + 1);
            assert!(ingest.folder_beat(finished, 0, &next).await.unwrap());
            let got = entry(host, finished);
            assert_eq!(got["attempt"], ATTEMPT + 1, "{got}");
            assert!(got.get("ended").is_none(), "{got}");
            ingest.folder_end(unjudged, 0, None, None).await.unwrap();
            assert!(ingest.watchdog_statuses().contains_key(unjudged));
        }
    }
}

/// A beat file of `run` rank 0, attempt `ATTEMPT`, write `beat`.
fn let_go_beat(run: &str, beat: i64, interval: f64) -> FolderBeat {
    let text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": run, "rank": 0, "attempt": ATTEMPT,
                      "phase": "train", "work": 3, "beat": beat, "interval_seconds": interval});
    read_beat_file(text.to_string().as_bytes(), run, 0).unwrap()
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

/// Round 3, item 1, as round 4 settled it: rows sent again through `FolderRows` for a run the server let
/// go of (all not newer, as after a reader that starts again from an offset behind what is stored) are
/// acknowledged as before, and change nothing and write nothing. A stream is told to the watchdog as on the
/// base, whatever the run's history: a stream that opens for a run let go of brings it back, its rank
/// watched afresh as on the base and every other rank it named taken up again. Rows that are new bring a
/// folder's run back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_that_store_nothing_new_about_a_run_let_go_of_change_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    let closed = RankEnd::closed("closed", None);
    let folder = "fr4-replay-folder";
    let mut rows = ingest.folder_rows(folder, 0).unwrap();
    rows.put(batch(folder, 0..3), folder_metadata(folder, &(0..3), 30).as_bytes())
        .await
        .unwrap();
    rows.close().await.unwrap();
    assert!(ingest
        .folder_beat(folder, 0, &beat_of(folder, 0, ATTEMPT, 5))
        .await
        .unwrap());
    ingest
        .folder_end(folder, 0, Some(closed.clone()), Some(ATTEMPT))
        .await
        .unwrap();
    let stream = "fr4-replay-stream";
    let end = json!({"state": "closed", "outcome": "closed"});
    let sent = |steps: std::ops::Range<i64>, end_at: i64| {
        let mut all = messages(
            stream,
            batch(stream, steps.clone()),
            &metadata(stream, &steps, end_at, true, None),
            true,
        );
        all.extend(messages(
            stream,
            batch(stream, 0..0),
            &metadata(stream, &(0..0), end_at, true, Some(&end)),
            false,
        ));
        all
    };
    let (_, ended) = put(&server.address, sent(0..3, 30)).await;
    assert!(ended.is_none());
    ingest.write_watchdog().await;
    for run in [folder, stream] {
        assert!(!ingest.watchdog_statuses().contains_key(run), "{run} was not let go of");
    }
    let written = [status_text(dir.path(), folder), status_text(dir.path(), stream)];
    // The same rows again: acknowledged as before, nothing held, nothing written.
    let mut again = ingest.folder_rows(folder, 0).unwrap();
    again
        .put(batch(folder, 0..3), folder_metadata(folder, &(0..3), 30).as_bytes())
        .await
        .unwrap();
    assert_eq!(again.flush().await.unwrap(), Some(30));
    again.close().await.unwrap();
    let (acks, ended) = put(&server.address, sent(0..3, 30)).await;
    assert!(ended.is_none(), "{ended:?}");
    assert_eq!(acks.last(), Some(&30));
    let got = entry(&server, stream);
    assert_eq!(got["state"], "finished", "{got}");
    assert_eq!(got["ended"], end, "{got}");
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(folder),
        "the folder's run came back on rows with nothing new"
    );
    assert_eq!(
        &status_text(dir.path(), folder),
        &written[0],
        "the folder's status was written again"
    );
    for run in [folder, stream] {
        assert_eq!(stored_steps(dir.path(), run), [0, 1, 2], "{run}");
    }
    // Rows that are new bring each back.
    let mut more = ingest.folder_rows(folder, 0).unwrap();
    more.put(batch(folder, 3..5), folder_metadata(folder, &(3..5), 50).as_bytes())
        .await
        .unwrap();
    let got = entry(&server, folder);
    assert_eq!(got["last_step"], 4, "{got}");
    // The run is taken up with its rank's last state, its end the folder's to withdraw: the reader does,
    // once the marker no longer matches the file.
    ingest.folder_end(folder, 0, None, None).await.unwrap();
    let got = entry(&server, folder);
    assert!(got.get("ended").is_none(), "{got}");
    assert_eq!(got["last_step"], 4, "{got}");
    more.close().await.unwrap();
    let (_, ended) = put(&server.address, sent(3..5, 50)).await;
    assert!(ended.is_none());
    let got = entry(&server, stream);
    assert_eq!(
        (got["last_step"].clone(), got["state"].clone()),
        (json!(4), json!("finished")),
        "{got}"
    );
    assert_eq!(got["ended"], end, "{got}");
}

/// Round 3, item 2: one rank of a run let go of comes back; the status written for the run keeps the
/// ranks it already named, in their last settled state, and so does what a look is compared against when
/// the run is let go of again: the others' looks with nothing new still change nothing. After the server's
/// own eviction and over a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_partly_taken_up_again_keeps_the_ranks_it_named() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), let_go_config()).await;
    let run = "fr4-partly-back";
    let closed = RankEnd::closed("closed", None);
    {
        let ingest = &server.ingest;
        for rank in [0, 1] {
            assert!(ingest
                .folder_beat(run, rank, &beat_of(run, rank, ATTEMPT, 5))
                .await
                .unwrap());
            ingest
                .folder_end(run, rank, Some(closed.clone()), Some(ATTEMPT))
                .await
                .unwrap();
        }
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run));
        assert_eq!(ranks_named(&status_text(dir.path(), run)), [0, 1]);
    }
    for (restarted, attempt) in [(false, ATTEMPT + 1), (true, ATTEMPT + 2)] {
        let again = if restarted {
            let again = start(dir.path(), let_go_config()).await;
            assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 0);
            Some(again)
        } else {
            None
        };
        let ingest = &again.as_ref().unwrap_or(&server).ingest;
        // Rank 0's job starts again; rank 1 stays as it ended.
        assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, attempt, 1)).await.unwrap());
        ingest.write_watchdog().await;
        let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
        assert_eq!(
            ranks_named(&status.to_string()),
            [0, 1],
            "restarted {restarted}: {status}"
        );
        assert_eq!(
            status["ranks"][1]["state"], "finished",
            "restarted {restarted}: {status}"
        );
        assert_eq!(status["ranks"][1]["ended"], closed.to_json(), "restarted {restarted}");
        assert_eq!(status["ranks"][0]["attempt"], attempt, "restarted {restarted}");
        assert_ne!(status["summary"], "finished", "restarted {restarted}");
        // Rank 0's new session ends: the run is finished and let go of again, naming both ranks.
        ingest
            .folder_end(run, 0, Some(closed.clone()), Some(attempt))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run), "restarted {restarted}");
        let written = status_text(dir.path(), run);
        assert_eq!(ranks_named(&written), [0, 1], "restarted {restarted}: {written}");
        // Rank 1's looks show nothing new: nothing comes back and nothing is written.
        assert!(!ingest.folder_beat(run, 1, &beat_of(run, 1, ATTEMPT, 5)).await.unwrap());
        ingest
            .folder_end(run, 1, Some(closed.clone()), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run), "restarted {restarted}");
        assert_eq!(status_text(dir.path(), run), written, "restarted {restarted}");
    }
}

/// Round 3, item 3: a `FolderRows` left open with everything it sent stored and acknowledged does not hold
/// its run: a finished run is let go of with it open, and its next rows are taken as a new stream's are.
/// While it holds rows not yet stored, it does hold the run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_idle_folder_rows_with_everything_acknowledged_does_not_hold_its_run() {
    let dir = tempfile::tempdir().unwrap();
    let held_config = IngestConfig {
        flush_steps: 1000,
        ..let_go_config()
    };
    let server = start(dir.path(), held_config).await;
    let ingest = &server.ingest;
    let run = "fr4-idle-rows";
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch(run, 0..3), folder_metadata(run, &(0..3), 30).as_bytes())
        .await
        .unwrap();
    assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap());
    ingest
        .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
        .await
        .unwrap();
    ingest.write_watchdog().await;
    assert!(
        ingest.watchdog_statuses().contains_key(run),
        "let go of with rows not yet stored"
    );
    assert_eq!(rows.flush().await.unwrap(), Some(30));
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "an idle FolderRows held the run"
    );
    // Still usable: new rows are taken, stored and acknowledged, and bring the run back.
    rows.put(batch(run, 3..5), folder_metadata(run, &(3..5), 50).as_bytes())
        .await
        .unwrap();
    assert_eq!(rows.flush().await.unwrap(), Some(50));
    assert_eq!(stored_steps(dir.path(), run), [0, 1, 2, 3, 4]);
    assert_eq!(entry(&server, run)["last_step"], 4);
    rows.close().await.unwrap();
}

// --- round 4 of the lane's review ------------------------------------------------------------------------

use arrow_flight::Action;

/// A batch's metadata of `rank`, sent by a process of `sender` that declares the end message.
fn meta_of(
    run: &str,
    rank: i32,
    steps: &std::ops::Range<i64>,
    end: i64,
    sender: i64,
    rank_end: Option<&Value>,
) -> String {
    let (min, max) = if steps.is_empty() {
        (Value::Null, Value::Null)
    } else {
        (json!(steps.start), json!(steps.end - 1))
    };
    let mut metadata = json!({"schema_version": 2, "run_id": run, "rank": rank, "min_step": min, "max_step": max,
                              "end_byte_offset": end, "sender_attempt": sender, "end_version": 1});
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

fn rank_of(server: &Server, run: &str, rank: i64) -> Value {
    server.ingest.watchdog_statuses()[run]["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["rank"] == rank)
        .cloned()
        .unwrap_or_else(|| panic!("rank {rank} is not in the status of {run}"))
}

const RESUMED: i64 = ATTEMPT + 3_600_000;

/// Round 4, item 1: a new job of a run let go of opens its stream (its first batch the store question,
/// or a replay of the earlier job's rows), beats, and dies: as on a run never let go of, the rank reads
/// `reconnecting` and then `lost`. While it streams, the run is held and its status says the stream is open.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_resumed_job_of_a_run_let_go_of_that_dies_reads_lost() {
    for replay in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), let_go_config()).await;
        let run = "fr4-resumed-dies";
        finish_rank(&server, run, 0, ATTEMPT).await;
        server.ingest.write_watchdog().await;
        assert!(!server.ingest.watchdog_statuses().contains_key(run));
        let first = if replay {
            msgs_of(
                run,
                0,
                batch_of(run, 0, ATTEMPT, 0..5),
                &meta_of(run, 0, &(0..5), 50, RESUMED, None),
                true,
            )
        } else {
            msgs_of(
                run,
                0,
                batch(run, 0..0),
                &meta_of(run, 0, &(0..0), 0, RESUMED, None),
                true,
            )
        };
        let stream = open_stream(&server.address, first, 1).await;
        assert_eq!(entry(&server, run)["stream"], "open", "replay {replay}");
        server.ingest.write_watchdog().await;
        let written: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
        assert_eq!(written["ranks"][0]["stream"], "open", "replay {replay}: {written}");
        heartbeat(&server.address, run, 0, RESUMED).await;
        stream.fail(run).await;
        until("the stream's end", || entry(&server, run)["stream"] == "dropped").await;
        assert_eq!(entry(&server, run)["state"], "reconnecting", "replay {replay}");
        until("the rank lost", || entry(&server, run)["state"] == "lost").await;
        assert!(server.ingest.open_with_no_stream().is_empty(), "replay {replay}");
    }
}

/// Round 4, item 2: every way a rank of a run let go of comes back (a heartbeat, a stream that opens,
/// a folder's rows) takes the run's other ranks up again first: the status names both ranks while rank 0
/// runs again, and when the run is let go of again its status still names both.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_way_a_rank_of_a_run_let_go_of_comes_back_keeps_the_run_s_other_ranks() {
    let end = json!({"state": "closed", "outcome": "closed"});
    for how in ["heartbeat", "stream", "folder rows"] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        let run = "fr4-comes-back";
        if how == "folder rows" {
            for rank in [0, 1] {
                let mut rows = ingest.folder_rows(run, rank).unwrap();
                let text = json!({"schema_version": 2, "run_id": run, "rank": rank, "min_step": 0, "max_step": 4,
                                  "end_byte_offset": 50})
                .to_string();
                rows.put(batch_of(run, rank, ATTEMPT, 0..5), text.as_bytes())
                    .await
                    .unwrap();
                rows.close().await.unwrap();
                assert!(ingest
                    .folder_beat(run, rank, &beat_of(run, rank, ATTEMPT, 5))
                    .await
                    .unwrap());
                ingest
                    .folder_end(run, rank, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
                    .await
                    .unwrap();
            }
        } else {
            finish_rank(&server, run, 0, ATTEMPT).await;
            finish_rank(&server, run, 1, ATTEMPT).await;
        }
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run), "{how}");
        assert_eq!(ranks_named(&status_text(dir.path(), run)), [0, 1], "{how}");
        match how {
            "heartbeat" => heartbeat(&server.address, run, 0, RESUMED).await,
            "stream" => {}
            _ => {
                let mut rows = ingest.folder_rows(run, 0).unwrap();
                let text = json!({"schema_version": 2, "run_id": run, "rank": 0, "min_step": 0, "max_step": 2,
                                  "end_byte_offset": 80})
                .to_string();
                rows.put(batch_of(run, 0, RESUMED, 0..3), text.as_bytes())
                    .await
                    .unwrap();
                rows.close().await.unwrap();
            }
        }
        if how != "stream" {
            let status = ingest.watchdog_statuses()[run].clone();
            let named: Vec<i64> = status["ranks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["rank"].as_i64().unwrap())
                .collect();
            assert_eq!(named, [0, 1], "{how}: {status}");
            assert_eq!(rank_of(&server, run, 1)["state"], "finished", "{how}");
        }
        if how == "folder rows" {
            ingest
                .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(RESUMED))
                .await
                .unwrap();
        } else {
            let mut all = msgs_of(
                run,
                0,
                batch_of(run, 0, RESUMED, 0..3),
                &meta_of(run, 0, &(0..3), 30, RESUMED, None),
                true,
            );
            all.extend(msgs_of(
                run,
                0,
                batch(run, 0..0),
                &meta_of(run, 0, &(0..0), 30, RESUMED, Some(&end)),
                false,
            ));
            let (_, ended) = put(&server.address, all).await;
            assert!(ended.is_none());
        }
        let status = ingest.watchdog_statuses()[run].clone();
        let named: Vec<i64> = status["ranks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["rank"].as_i64().unwrap())
            .collect();
        assert_eq!(named, [0, 1], "{how}: {status}");
        assert_eq!(rank_of(&server, run, 1)["ended"], end, "{how}");
        assert_eq!(rank_of(&server, run, 0)["attempt"], RESUMED, "{how}");
        ingest.write_watchdog().await;
        assert!(
            !ingest.watchdog_statuses().contains_key(run),
            "{how}: not let go of again"
        );
        assert_eq!(
            ranks_named(&status_text(dir.path(), run)),
            [0, 1],
            "{how}: the file lost a rank"
        );
    }
}

/// Round 4, item 3: a run let go of after it was abandoned (its ranks dropped and lost) comes back. By a
/// newer attempt (a resume), its other ranks get what a rank gets at a restart of the server, a fresh
/// window: `reconnecting` with no severity and no incident. By news of the same attempt, they keep their
/// settled states (`lost`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_let_go_of_after_it_was_abandoned_comes_back_by_a_resume_or_by_the_same_attempt() {
    let abandoning = IngestConfig {
        abandon_after: Duration::from_millis(300),
        ..let_go_config()
    };
    for newer in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), abandoning.clone()).await;
        let ingest = &server.ingest;
        let run = "fr4-abandoned";
        // Two folder ranks, each with one beat and its rows; then nothing: stale, lost, abandoned.
        for rank in [0, 1] {
            let mut rows = ingest.folder_rows(run, rank).unwrap();
            let text = json!({"schema_version": 2, "run_id": run, "rank": rank, "min_step": 0, "max_step": 2,
                              "end_byte_offset": 30})
            .to_string();
            rows.put(batch_of(run, rank, ATTEMPT, 0..3), text.as_bytes())
                .await
                .unwrap();
            rows.close().await.unwrap();
            let mut beat = beat_of(run, rank, ATTEMPT, 1);
            beat.interval_seconds = 0.05;
            assert!(ingest.folder_beat(run, rank, &beat).await.unwrap());
        }
        until("both ranks lost and the run abandoned", || {
            let status = ingest.watchdog_statuses()[run].clone();
            status["abandoned"] == true && status["ranks"].as_array().unwrap().iter().all(|r| r["state"] == "lost")
        })
        .await;
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run), "newer {newer}");
        if newer {
            assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, RESUMED, 1)).await.unwrap());
        } else {
            ingest.folder_lines(run, 0, 1, 0).await.unwrap();
        }
        let status = ingest.watchdog_statuses()[run].clone();
        let other = rank_of(&server, run, 1);
        if newer {
            assert_eq!(other["state"], "reconnecting", "{other}");
            assert!(other["severity"].is_null(), "{other}");
            assert!(
                status["incidents"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|i| i["kind"] != "rank_silent" && i["kind"] != "job_stalled"),
                "a resume raised a stall: {status}"
            );
        } else {
            assert_eq!(other["state"], "lost", "{other}");
        }
    }
}

/// Round 4, item 4: what rows that store nothing new create for a run let go of is let go of again at the
/// next pass: twenty finished folder runs, each sent its rows again, hold nothing after the passes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_that_store_nothing_new_leave_nothing_held_after_the_next_pass() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    let runs: Vec<String> = (0..20).map(|n| format!("fr4-residue-{n}")).collect();
    for run in &runs {
        let mut rows = ingest.folder_rows(run, 0).unwrap();
        rows.put(batch(run, 0..5), folder_metadata(run, &(0..5), 50).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
        assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap());
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
    }
    ingest.write_watchdog().await;
    assert_eq!(ingest.runs_held(), 0, "the runs were not let go of");
    for run in &runs {
        let mut rows = ingest.folder_rows(run, 0).unwrap();
        rows.put(batch(run, 0..5), folder_metadata(run, &(0..5), 50).as_bytes())
            .await
            .unwrap();
        assert_eq!(rows.close().await.unwrap(), Some(50));
    }
    for _ in 0..2 {
        ingest.write_watchdog().await;
    }
    assert!(ingest.watchdog_statuses().is_empty());
    assert_eq!(ingest.runs_held(), 0, "rows with nothing new left something held");
}

/// Round 4, item 5: a restart over a folder of finished runs whose offset object is behind what is stored
/// (the crash window): the rows read again before any look at the folder change nothing, and the run's
/// status file is not written.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restart_s_rows_read_again_before_any_look_change_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let run = "fr4-restart-replay";
    {
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        let mut rows = ingest.folder_rows(run, 0).unwrap();
        rows.put(batch(run, 0..30), folder_metadata(run, &(0..30), 300).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
        assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap());
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run));
    }
    let before = status_text(dir.path(), run);
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    assert_eq!(ingest.restore_watchdog().await.unwrap(), 0);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch(run, 0..30), folder_metadata(run, &(0..30), 300).as_bytes())
        .await
        .unwrap();
    assert_eq!(rows.close().await.unwrap(), Some(300));
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "the run came back on rows read again"
    );
    assert_eq!(
        status_text(dir.path(), run),
        before,
        "the run's status was written again"
    );
}

/// Round 4, item 4: what is remembered of runs let go of is bounded (`let_go_runs`), the least recently
/// asked forgotten first; a run forgotten is read from the store's status at a folder's look, which then
/// still finds nothing new in a look that shows nothing new.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_runs_remembered_are_bounded_and_one_forgotten_is_read_from_the_store_at_a_look() {
    let dir = tempfile::tempdir().unwrap();
    let bounded = IngestConfig {
        let_go_runs: 5,
        ..let_go_config()
    };
    let server = start(dir.path(), bounded).await;
    let ingest = &server.ingest;
    let runs: Vec<String> = (0..10).map(|n| format!("fr4-bounded-{n}")).collect();
    for run in &runs {
        assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap());
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        assert!(ingest.runs_remembered() <= 5);
    }
    assert_eq!(ingest.runs_remembered(), 5);
    assert_eq!(ingest.runs_held(), 0);
    let before = status_text(dir.path(), &runs[0]);
    assert!(!ingest
        .folder_beat(&runs[0], 0, &beat_of(&runs[0], 0, ATTEMPT, 5))
        .await
        .unwrap());
    ingest.write_watchdog().await;
    assert!(!ingest.watchdog_statuses().contains_key(&runs[0]));
    assert_eq!(status_text(dir.path(), &runs[0]), before);
    assert!(ingest.runs_remembered() <= 5);
}

// --- round 5 of the lane's review ------------------------------------------------------------------------

use object_store::throttle::{ThrottleConfig, ThrottledStore};

async fn start_on_store(store: Arc<dyn object_store::ObjectStore>, config: IngestConfig) -> Server {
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

/// `put` on a channel the caller keeps: the race test reuses one, so its thousands of streams do not use up the
/// machine's ephemeral ports (a run of the file twenty times in a row once ran out of them, macOS, Nov 28, 2026).
async fn put_on(channel: &Channel, messages: Vec<FlightData>) {
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in messages {
        sender.send(Ok(message)).unwrap();
    }
    drop(sender);
    let mut flight = FlightClient::new(channel.clone());
    let mut acks = flight.do_put(UnboundedReceiverStream::new(outgoing)).await.unwrap();
    while let Some(reply) = tokio::time::timeout(BOUND, acks.next())
        .await
        .expect("the call never ended")
    {
        reply.unwrap();
    }
}

/// `open_stream` on a channel the caller keeps (see `put_on`).
async fn open_stream_on(channel: &Channel, messages: Vec<FlightData>, acks_wanted: usize) -> Open {
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in messages {
        sender.send(Ok(message)).unwrap();
    }
    let mut flight = FlightClient::new(channel.clone());
    let mut acks = flight.do_put(UnboundedReceiverStream::new(outgoing)).await.unwrap();
    for _ in 0..acks_wanted {
        let reply = tokio::time::timeout(BOUND, acks.next())
            .await
            .expect("no acknowledgement");
        reply.unwrap().unwrap();
    }
    Open { sender, acks }
}

/// The store question of a resumed job's stream of `rank` (no rows, offset 0).
fn question_of(run: &str, rank: i32) -> Vec<FlightData> {
    msgs_of(
        run,
        rank,
        batch(run, 0..0),
        &meta_of(run, rank, &(0..0), 0, RESUMED, None),
        true,
    )
}

/// A folder's batch metadata of `rank` (no claim), for rows or for none.
fn fmeta(run: &str, rank: i32, steps: &std::ops::Range<i64>, end: i64) -> String {
    let (min, max) = if steps.is_empty() {
        (Value::Null, Value::Null)
    } else {
        (json!(steps.start), json!(steps.end - 1))
    };
    json!({"schema_version": 2, "run_id": run, "rank": rank, "min_step": min, "max_step": max, "end_byte_offset": end})
        .to_string()
}

/// Ranks 0..n of a run finished over streams, then let go of.
async fn settle_streams(server: &Server, run: &str, n: i32) {
    for rank in 0..n {
        finish_rank(server, run, rank, ATTEMPT).await;
    }
    server.ingest.write_watchdog().await;
    server.ingest.write_watchdog().await;
    assert!(
        !server.ingest.watchdog_statuses().contains_key(run),
        "{run} not let go of"
    );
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

/// Round 5, item 1: ranks of a run let go of come back at once on their streams, the store slow and
/// uneven, a status pass and a timed flush running beside: the run's status always names every rank it
/// named, and no rank reads an open stream with none open. 2, 3 and 5 ranks, detectors on and off, 40
/// loops each by default, so that the file stays a few minutes in a debug build; FR4_RACE_LOOPS=200 for the
/// review's 200 (22 minutes in a debug build on the lane's machine, Nov 28, 2026: each loop leaves its run
/// held, so every pass grows).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ranks_of_a_run_let_go_of_that_come_back_at_once_bring_every_rank_back() {
    let loops: usize = std::env::var("FR4_RACE_LOOPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let _alone = HEAVY.lock().await;
    let mut wrong = Vec::new();
    for detect in [true, false] {
        let throttled = Arc::new(ThrottledStore::new(
            object_store::memory::InMemory::new(),
            ThrottleConfig::default(),
        ));
        let server = start_on_store(
            throttled.clone(),
            IngestConfig {
                detect,
                ..let_go_config()
            },
        )
        .await;
        let channel = Channel::from_shared(server.address.clone())
            .unwrap()
            .connect()
            .await
            .unwrap();
        for coming in [2, 3, 5] {
            for i in 0..loops {
                let run = format!("fr4-race-{detect}-{coming}-{i}");
                throttled.config_mut(|c| c.wait_get_per_call = Duration::ZERO);
                for rank in 0..5 {
                    let end = json!({"state": "closed", "outcome": "closed"});
                    let mut all = msgs_of(
                        &run,
                        rank,
                        batch_of(&run, rank, ATTEMPT, 0..5),
                        &meta_of(&run, rank, &(0..5), 50, ATTEMPT, None),
                        true,
                    );
                    all.extend(msgs_of(
                        &run,
                        rank,
                        batch(&run, 0..0),
                        &meta_of(&run, rank, &(0..0), 50, ATTEMPT, Some(&end)),
                        false,
                    ));
                    put_on(&channel, all).await;
                }
                server.ingest.write_watchdog().await;
                server.ingest.write_watchdog().await;
                assert!(
                    !server.ingest.watchdog_statuses().contains_key(&run),
                    "{run} not let go of"
                );
                let delay = Duration::from_millis([2, 10, 40][i % 3]);
                throttled.config_mut(|c| c.wait_get_per_call = delay);
                let beside = {
                    let ingest = server.ingest.clone();
                    tokio::spawn(async move {
                        for _ in 0..5 {
                            ingest.write_watchdog().await;
                            ingest.flush_due().await;
                            tokio::time::sleep(Duration::from_millis(3)).await;
                        }
                    })
                };
                let opening = (0..coming).map(|rank| {
                    let channel = channel.clone();
                    let throttled = throttled.clone();
                    let run = run.clone();
                    async move {
                        tokio::time::sleep(delay * rank as u32 / 4).await;
                        if i % 2 == 1 && rank == 1 {
                            throttled.config_mut(|c| c.wait_get_per_call = Duration::ZERO);
                        }
                        open_stream_on(&channel, question_of(&run, rank), 1).await
                    }
                });
                let streams = futures::future::join_all(opening).await;
                beside.await.unwrap();
                throttled.config_mut(|c| c.wait_get_per_call = Duration::ZERO);
                server.ingest.write_watchdog().await;
                let named = ranks_named(&server.ingest.watchdog_statuses()[&run].to_string());
                if named != [0, 1, 2, 3, 4] {
                    wrong.push((detect, coming, i, named));
                }
                drop(streams);
                if !server.ingest.open_with_no_stream().is_empty() {
                    wrong.push((detect, coming, i, vec![-1]));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong: {:?}",
        wrong.len(),
        &wrong[..wrong.len().min(10)]
    );
}

/// Round 5, item 2: a folder's new rows of a run let go of whose flush fails bring the run back and are
/// told to the watchdog all the same: the rows are stored when the store heals, and the status reads them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folder_s_new_rows_whose_flush_fails_are_told_all_the_same() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), let_go_config()).await; // flush_steps 1: the flush is in accept
    let ingest = &server.ingest;
    let run = "fr4-comeback-flush-fails";
    settle_streams(&server, run, 3).await;
    let attempt_dir = dir
        .path()
        .join("runs")
        .join(run)
        .join("rank=0")
        .join(format!("attempt={ATTEMPT}"));
    std::fs::set_permissions(&attempt_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    let first = rows
        .put(batch_of(run, 0, ATTEMPT, 5..8), fmeta(run, 0, &(5..8), 80).as_bytes())
        .await;
    std::fs::set_permissions(&attempt_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(first.is_err(), "the store did not fail");
    drop(rows);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    let _ = rows
        .put(batch_of(run, 0, ATTEMPT, 5..8), fmeta(run, 0, &(5..8), 80).as_bytes())
        .await;
    let _ = rows.flush().await;
    for _ in 0..3 {
        ingest.flush_due().await;
        ingest.write_watchdog().await;
    }
    rows.close().await.ok();
    assert_eq!(
        stored_steps(dir.path(), run).iter().filter(|step| **step >= 5).count(),
        3,
        "rows 5 to 7 stored"
    );
    let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
    assert_eq!(ranks_named(&status.to_string()), [0, 1, 2], "{status}");
    assert_eq!(
        status["ranks"][0]["last_step"], 7,
        "the status does not read the new rows: {status}"
    );
}

/// Round 5, item 3: a folder's rows of a run let go of that fail after some were kept bring the run back
/// with every rank, as every other news does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folder_s_rows_that_fail_after_some_were_kept_bring_every_rank_back() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        IngestConfig {
            flush_steps: 1000,
            ..let_go_config()
        },
    )
    .await;
    let ingest = &server.ingest;
    let run = "fr4-fail-after-keeping";
    settle_streams(&server, run, 3).await;
    let attempt_dir = dir
        .path()
        .join("runs")
        .join(run)
        .join("rank=0")
        .join(format!("attempt={ATTEMPT}"));
    std::fs::set_permissions(&attempt_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    // One batch: attempt A's steps 5..8, then a newer attempt's 0..3, whose piece flushes A's first.
    let newer = ATTEMPT + 1000;
    let a_rows = batch_of(run, 0, ATTEMPT, 5..8);
    let b_rows = batch_of(run, 0, newer, 0..3);
    let both = arrow::compute::concat_batches(&a_rows.schema(), [&a_rows, &b_rows]).unwrap();
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    let first = rows.put(both.clone(), fmeta(run, 0, &(0..8), 800).as_bytes()).await;
    assert!(first.is_err(), "the store did not fail");
    ingest.write_watchdog().await;
    assert_eq!(
        ranks_named(&status_text(dir.path(), run)),
        [0, 1, 2],
        "after the failure"
    );
    std::fs::set_permissions(&attempt_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    drop(rows);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    let _ = rows.put(both, fmeta(run, 0, &(0..8), 800).as_bytes()).await;
    let _ = rows.flush().await;
    ingest.write_watchdog().await;
    assert_eq!(
        ranks_named(&status_text(dir.path(), run)),
        [0, 1, 2],
        "after the batch sent again"
    );
    ingest.folder_beat(run, 1, &beat_of(run, 1, newer, 1)).await.unwrap();
    ingest.write_watchdog().await;
    assert_eq!(
        ranks_named(&status_text(dir.path(), run)),
        [0, 1, 2],
        "after rank 1's beat"
    );
    rows.close().await.ok();
}

/// Round 5, item 4: past the cap the store is the truth: a folder's rows read again for a run the server
/// let go of and no longer remembers are taken as for a remembered one, and its settled status is not
/// rewritten; the run is remembered again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn past_the_cap_a_forgotten_run_s_rows_read_again_change_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        IngestConfig {
            let_go_runs: 2,
            ..let_go_config()
        },
    )
    .await;
    let ingest = &server.ingest;
    let mut texts = Vec::new();
    for r in 0..3 {
        let run = format!("fr4-cap-{r}");
        settle_folder(ingest, &run, 2).await;
        texts.push(status_text(dir.path(), &run));
    }
    assert_eq!(ingest.runs_remembered(), 2);
    let run = "fr4-cap-0";
    for rank in [0, 1] {
        let mut rows = ingest.folder_rows(run, rank).unwrap();
        rows.put(
            batch_of(run, rank, ATTEMPT, 0..5),
            fmeta(run, rank, &(0..5), 50).as_bytes(),
        )
        .await
        .unwrap();
        assert_eq!(rows.close().await.unwrap(), Some(50));
    }
    ingest.write_watchdog().await;
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "the forgotten run came back on rows read again"
    );
    assert_eq!(
        status_text(dir.path(), run),
        texts[0],
        "the forgotten run's status was rewritten"
    );
    assert!(ingest.runs_remembered() <= 2);
    // A look at it shows nothing new either.
    assert!(!ingest
        .folder_beat("fr4-cap-1", 0, &beat_of("fr4-cap-1", 0, ATTEMPT, 5))
        .await
        .unwrap());
    ingest.write_watchdog().await;
    assert_eq!(status_text(dir.path(), "fr4-cap-1"), texts[1]);
}

/// Round 5, item 5 (b): a run settled before its first beat was looked at, then a restart: the first
/// look at its beat file (beat 1 of the attempt that ended) is nothing new; and (a) a run finished over
/// a stream, its folder read after a restart (--records): nothing new either.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_beat_of_an_ended_session_first_seen_after_its_run_settled_is_nothing_new() {
    let dir = tempfile::tempdir().unwrap();
    let before_beat = "fr4-settled-before-beat";
    let streamed = "fr4-streamed-then-folder";
    {
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        let mut rows = ingest.folder_rows(before_beat, 0).unwrap();
        rows.put(
            batch_of(before_beat, 0, ATTEMPT, 0..5),
            fmeta(before_beat, 0, &(0..5), 50).as_bytes(),
        )
        .await
        .unwrap();
        rows.close().await.unwrap();
        ingest
            .folder_end(before_beat, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.folder_liveness(before_beat, 0, None).await.unwrap();
        finish_rank(&server, streamed, 0, ATTEMPT).await;
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        assert!(ingest.watchdog_statuses().is_empty());
    }
    let texts = [status_text(dir.path(), before_beat), status_text(dir.path(), streamed)];
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    assert_eq!(ingest.restore_watchdog().await.unwrap(), 0);
    for run in [before_beat, streamed] {
        assert!(
            !ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 1)).await.unwrap(),
            "{run}"
        );
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.folder_lines(run, 0, 0, 0).await.unwrap();
        ingest.folder_liveness(run, 0, None).await.unwrap();
        let mut rows = ingest.folder_rows(run, 0).unwrap();
        rows.put(batch_of(run, 0, ATTEMPT, 0..5), fmeta(run, 0, &(0..5), 50).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
    }
    ingest.write_watchdog().await;
    for (run, before) in [before_beat, streamed].iter().zip(&texts) {
        assert!(!ingest.watchdog_statuses().contains_key(*run), "{run} came back");
        assert_eq!(&status_text(dir.path(), run), before, "{run}: its status was rewritten");
    }
}

/// Round 5, item 5: for a settled run, any sequence of restarts, folder looks that show what the run's
/// status already says (its beat, its end, its lines, its liveness) and folder rows all not newer leaves
/// the run let go of, every rank named, its run state as it was, and its watchdog.json byte-equal. 500
/// sequences, generated. Not in the sequences, as the page and the base have them: a stream or a heartbeat
/// of the run is news (a stream is told to the watchdog at its opening, whatever the run's history), so
/// the run comes back, every rank it named with it, its streaming rank watched afresh, and the run state
/// reads what the server has judged since.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_sequence_of_replays_with_nothing_new_changes_a_settled_run() {
    let dir = tempfile::tempdir().unwrap();
    let runs = ["fr4-shapes-a", "fr4-shapes-b"];
    let streamed = "fr4-shapes-streamed";
    let mut server = start(dir.path(), let_go_config()).await;
    for run in runs {
        settle_folder(&server.ingest, run, 2).await;
    }
    finish_rank(&server, streamed, 0, ATTEMPT).await;
    finish_rank(&server, streamed, 1, ATTEMPT).await;
    server.ingest.write_watchdog().await;
    server.ingest.write_watchdog().await;
    let all = [runs[0], runs[1], streamed];
    let texts: Vec<String> = all.iter().map(|run| status_text(dir.path(), run)).collect();
    for (run, text) in all.iter().zip(&texts) {
        let parsed: Value = serde_json::from_str(text).unwrap();
        let kept = json!({"world_size": parsed["world_size"], "ranks": parsed["ranks"], "restart": parsed["restart"]});
        eprintln!(
            "{run}: status {} bytes, remembered {} bytes for 2 ranks",
            text.len(),
            kept.to_string().len()
        );
    }
    let states: Vec<Value> = texts
        .iter()
        .map(|text| serde_json::from_str::<Value>(text).unwrap()["run_state"]["state"].clone())
        .collect();
    let mut seed: u64 = 0x5eed_f04a;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    for sequence in 0..500 {
        let length = 1 + next(6);
        for _ in 0..length {
            let run = all[next(3) as usize];
            let rank = next(2) as i32;
            match next(6) {
                0 => {
                    drop(server);
                    server = start(dir.path(), let_go_config()).await;
                    server.ingest.restore_watchdog().await.unwrap();
                }
                1 => {
                    assert!(!server
                        .ingest
                        .folder_beat(run, rank, &beat_of(run, rank, ATTEMPT, 5))
                        .await
                        .unwrap());
                }
                2 => {
                    let closed = RankEnd::closed("closed", None);
                    server
                        .ingest
                        .folder_end(run, rank, Some(closed), Some(ATTEMPT))
                        .await
                        .unwrap();
                }
                3 => server.ingest.folder_lines(run, rank, 0, 0).await.unwrap(),
                4 => server.ingest.folder_liveness(run, rank, None).await.unwrap(),
                _ => {
                    let mut rows = server.ingest.folder_rows(run, rank).unwrap();
                    rows.put(
                        batch_of(run, rank, ATTEMPT, 0..5),
                        fmeta(run, rank, &(0..5), 50).as_bytes(),
                    )
                    .await
                    .unwrap();
                    rows.close().await.unwrap();
                }
            }
        }
        server.ingest.write_watchdog().await;
        for ((run, text), state) in all.iter().zip(&texts).zip(&states) {
            assert!(
                !server.ingest.watchdog_statuses().contains_key(*run),
                "sequence {sequence}: {run} came back"
            );
            let now = status_text(dir.path(), run);
            assert_eq!(&now, text, "sequence {sequence}: {run}'s status was rewritten");
            let parsed: Value = serde_json::from_str(&now).unwrap();
            assert_eq!(&parsed["run_state"]["state"], state, "sequence {sequence}: {run}");
            assert_eq!(ranks_named(&now), [0, 1], "sequence {sequence}: {run}");
        }
    }
    assert_eq!(states[0], "healthy", "{}", texts[0]);
}

/// Round 5, item 6: letting go of many settled runs in one pass is linear: the pass that lets go of 8,000
/// takes under 2.6 times the one that lets go of 4,000. Each run has a rank buffer, its order and its copy of
/// what is held, as a folder's run has. The ratio alone is asserted (round 7 of the lane's review): the absolute
/// bound of 3 s of CPU for 8,000 runs failed once on GitHub's Linux runner, 3.35 s with the ratio at 2.03, and
/// no bound on one machine's CPU time holds on a runner whose CPU is slower; the times are printed.
#[tokio::test]
async fn letting_go_of_many_runs_in_one_pass_is_linear() {
    // Measured as the CPU time of this test's one thread (a current-thread runtime over an in-memory store,
    // so the pass runs on it whole), not the wall clock: the tests and builds beside it then change little.
    // Never beside the race above either; the two sizes in turn, three times each, the least of each kept.
    let _alone = HEAVY.lock().await;
    let cpu = || {
        let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `now` is a valid timespec for the call to fill.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut now) };
        Duration::new(now.tv_sec as u64, now.tv_nsec as u32)
    };
    let mut least = [Duration::MAX; 2];
    for _ in 0..3 {
        for (at, n) in [4000usize, 8000].into_iter().enumerate() {
            let store = Arc::new(object_store::memory::InMemory::new());
            let ingest = Ingest::new(
                Storage::new(store, "".into()),
                IngestConfig {
                    detect: false,
                    ..let_go_config()
                },
            );
            for i in 0..n {
                let run = format!("fr4-many-{n}-{i}");
                let mut rows = ingest.folder_rows(&run, 0).unwrap();
                rows.put(batch(&run, 0..0), fmeta(&run, 0, &(0..0), 10).as_bytes())
                    .await
                    .unwrap();
                rows.close().await.unwrap();
                ingest
                    .folder_end(&run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
                    .await
                    .unwrap();
            }
            assert_eq!(ingest.watchdog_statuses().len(), n);
            let started = cpu();
            ingest.write_watchdog().await;
            least[at] = least[at].min(cpu() - started);
            assert!(ingest.watchdog_statuses().is_empty(), "{n}: not every run let go of");
            assert_eq!(ingest.runs_held(), 0, "{n}");
        }
    }
    let ratio = least[1].as_secs_f64() / least[0].as_secs_f64();
    eprintln!(
        "letting go of 4,000 runs took {:?} of CPU, 8,000 {:?}: ratio {ratio:.2}",
        least[0], least[1]
    );
    assert!(
        ratio < 2.6,
        "4,000 runs {:?}, 8,000 runs {:?}: ratio {ratio:.2}",
        least[0],
        least[1]
    );
}

/// The two heaviest tests of the file take it in turn: timing one beside the other measures the other.
static HEAVY: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// --- round 6 of the lane's review --------------------------------------------------------------------------

/// Ranks 0..5 of `run` and `rank`, then the rank's end, on one stream of `channel`.
async fn finish_on(channel: &Channel, run: &str, rank: i32, attempt: i64) {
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
    put_on(channel, all).await;
}

/// A heartbeat of `run` and `rank` naming `attempt`, on `channel`.
async fn heartbeat_on(channel: &Channel, run: &str, rank: i32, attempt: i64) {
    let mut flight = FlightClient::new(channel.clone());
    let body = json!({"run_id": run, "rank": rank, "phase": "train", "interval_seconds": 1.0, "attempt": attempt});
    let replies = flight
        .do_action(Action::new("heartbeat", body.to_string()))
        .await
        .unwrap();
    replies.try_collect::<Vec<_>>().await.unwrap();
}

/// Round 6, item 1: past the cap on what is remembered, every rank of more settled runs than the cap replayed
/// at once after a restart (rows all not newer, then a beat, an end, lines and liveness that show nothing
/// new, as a records folder's reader does with its offsets gone) rewrites no run's watchdog.json: what a
/// folder's entry recalled from the store is what it decides from, never pushed out by another's recall
/// before it is used. 40 runs of two ranks, a cap of 16, 20 restarts (the review's in-process probe; 5 or 6
/// runs of 800 rewritten on 05d8470).
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn past_the_cap_replays_of_more_runs_than_it_at_once_rewrite_none() {
    let (runs, cap, rounds) = (40, 16, 20);
    let dir = tempfile::tempdir().unwrap();
    let cfg = || IngestConfig {
        let_go_runs: cap,
        detect: false,
        ..let_go_config()
    };
    let names: Vec<String> = (0..runs).map(|r| format!("fr4-thrash-{r:03}")).collect();
    {
        let server = start(dir.path(), cfg()).await;
        for run in &names {
            settle_folder(&server.ingest, run, 2).await;
        }
    }
    let texts: Vec<String> = names.iter().map(|run| status_text(dir.path(), run)).collect();
    let mut rewritten = Vec::new();
    for round in 0..rounds {
        let server = start(dir.path(), cfg()).await;
        server.ingest.restore_watchdog().await.unwrap();
        let mut tasks = Vec::new();
        for (j, run) in names.iter().enumerate() {
            for rank in 0..2 {
                let ingest = server.ingest.clone();
                let run = run.clone();
                tasks.push(tokio::spawn(async move {
                    let wait = ((j * 7 + rank as usize * 3 + round) % 50) as u64 * 100;
                    tokio::time::sleep(Duration::from_micros(wait)).await;
                    let mut rows = ingest.folder_rows(&run, rank).unwrap();
                    rows.put(
                        batch_of(&run, rank, ATTEMPT, 0..5),
                        fmeta(&run, rank, &(0..5), 50).as_bytes(),
                    )
                    .await
                    .unwrap();
                    rows.close().await.unwrap();
                    ingest
                        .folder_beat(&run, rank, &beat_of(&run, rank, ATTEMPT, 5))
                        .await
                        .unwrap();
                    ingest
                        .folder_end(&run, rank, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
                        .await
                        .unwrap();
                    ingest.folder_lines(&run, rank, 0, 0).await.unwrap();
                    ingest.folder_liveness(&run, rank, None).await.unwrap();
                }));
            }
        }
        for task in tasks {
            task.await.unwrap();
        }
        server.ingest.write_watchdog().await;
        server.ingest.write_watchdog().await;
        for (run, text) in names.iter().zip(&texts) {
            let now = status_text(dir.path(), run);
            if &now != text {
                rewritten.push(format!("round {round} {run}: ranks {:?}", ranks_named(&now)));
                std::fs::write(dir.path().join("runs").join(run).join("watchdog.json"), text).unwrap();
            }
        }
    }
    assert!(
        rewritten.is_empty(),
        "{} of {} runs rewritten: {:?}",
        rewritten.len(),
        runs * rounds,
        &rewritten[..rewritten.len().min(5)]
    );
}

/// Round 6, item 2: a run is let go of only as its status was written. News told while a pass writes the
/// statuses (the store slow), between the pass's snapshot and its letting go, keeps the run held, and the
/// next pass writes it: a folder's lines left out (20 of 20 let go of with the news unwritten on 05d8470), and
/// a folder's new rows of a run brought back by a look of the same attempt.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn news_told_while_a_pass_writes_is_written_before_its_run_is_let_go() {
    let throttled = Arc::new(ThrottledStore::new(
        object_store::memory::InMemory::new(),
        ThrottleConfig::default(),
    ));
    let server = start_on_store(
        throttled.clone(),
        IngestConfig {
            detect: false,
            ..let_go_config()
        },
    )
    .await;
    let channel = Channel::from_shared(server.address.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let storage = Storage::new(throttled.clone(), "".into());
    let mut stale = Vec::new();
    for i in 0..20 {
        let run = format!("fr4-lines-between-{i}");
        throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
        settle_folder(&server.ingest, &run, 2).await;
        // Back by a look of the same attempt: held, and settled as it was.
        server.ingest.folder_lines(&run, 1, 1, 0).await.unwrap();
        throttled.config_mut(|c| c.wait_put_per_call = Duration::from_millis(60));
        let ingest = server.ingest.clone();
        let pass = tokio::spawn(async move { ingest.write_watchdog().await });
        tokio::time::sleep(Duration::from_millis(30)).await;
        server.ingest.folder_lines(&run, 0, 0, 3).await.unwrap();
        pass.await.unwrap();
        throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
        server.ingest.write_watchdog().await;
        server.ingest.write_watchdog().await;
        let stored = storage.read_status(&run).await.unwrap().unwrap();
        if stored["ranks"][0]["lines_left_out"] != json!(3) {
            stale.push((run, stored["ranks"][0]["lines_left_out"].clone()));
        }
    }
    let mut seed = 5u64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    for i in 0..100 {
        let run = format!("fr4-rows-between-{i}");
        throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
        for rank in 0..2 {
            finish_on(&channel, &run, rank, ATTEMPT).await;
        }
        server.ingest.write_watchdog().await;
        server
            .ingest
            .folder_liveness(&run, 1, Some("network filesystem"))
            .await
            .unwrap();
        throttled.config_mut(|c| c.wait_put_per_call = Duration::from_millis(5));
        let ingest = server.ingest.clone();
        let pass = tokio::spawn(async move { ingest.write_watchdog().await });
        tokio::time::sleep(Duration::from_micros(next(12_000))).await;
        let mut rows = server.ingest.folder_rows(&run, 0).unwrap();
        rows.put(batch_of(&run, 0, ATTEMPT, 5..8), fmeta(&run, 0, &(5..8), 80).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
        pass.await.unwrap();
        throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
        server.ingest.write_watchdog().await;
        server.ingest.write_watchdog().await;
        let stored = storage.read_status(&run).await.unwrap().unwrap();
        if stored["ranks"][0]["last_step"] != json!(7) {
            stale.push((run, stored["ranks"][0]["last_step"].clone()));
        }
    }
    assert!(
        stale.is_empty(),
        "{} let go of with a status behind: {stale:?}",
        stale.len()
    );
}

/// Round 6, item 3: news that finds its rank held and then waits on the store (placing a new attempt) while a
/// pass lets the run go brings the run back with every rank it named when it is told: a heartbeat, a folder's
/// beat and a folder's end of a new attempt (20 of 20 each left the run naming rank 0 alone on 05d8470; the
/// run a new attempt's end finished again is let go of again, naming every rank).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn news_that_waits_on_the_store_while_its_run_is_let_go_brings_every_rank_back() {
    for kind in ["heartbeat", "look", "end"] {
        let throttled = Arc::new(ThrottledStore::new(
            object_store::memory::InMemory::new(),
            ThrottleConfig::default(),
        ));
        let server = start_on_store(
            throttled.clone(),
            IngestConfig {
                detect: false,
                ..let_go_config()
            },
        )
        .await;
        let channel = Channel::from_shared(server.address.clone())
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut wrong = Vec::new();
        for i in 0..10 {
            let run = format!("fr4-across-{kind}-{i}");
            throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
            for rank in 0..3 {
                finish_on(&channel, &run, rank, ATTEMPT).await;
            }
            throttled.config_mut(|c| c.wait_put_per_call = Duration::from_millis(40));
            let ingest = server.ingest.clone();
            let pass = tokio::spawn(async move { ingest.write_watchdog().await });
            tokio::time::sleep(Duration::from_millis(15)).await;
            let fresh = RESUMED + i;
            match kind {
                "heartbeat" => heartbeat_on(&channel, &run, 0, fresh).await,
                "look" => {
                    server
                        .ingest
                        .folder_beat(&run, 0, &beat_of(&run, 0, fresh, 1))
                        .await
                        .unwrap();
                }
                _ => {
                    server
                        .ingest
                        .folder_end(&run, 0, Some(RankEnd::closed("closed", None)), Some(fresh))
                        .await
                        .unwrap();
                }
            }
            pass.await.unwrap();
            throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
            server.ingest.write_watchdog().await;
            // Held, or (a new attempt's end: the run finished again) let go of again as written.
            let stored = Storage::new(throttled.clone(), "".into())
                .read_status(&run)
                .await
                .unwrap();
            let named = server
                .ingest
                .watchdog_statuses()
                .get(&run)
                .cloned()
                .or(stored)
                .map(|status| ranks_named(&status.to_string()));
            if named.as_deref() != Some(&[0, 1, 2][..]) {
                wrong.push((run, named));
            }
        }
        assert!(wrong.is_empty(), "{kind}: {wrong:?}");
    }
}

// --- round 7 of the lane's review --------------------------------------------------------------------------

/// A beat file as the SDK writes it but naming no attempt (the reader takes it as it is), with the stop it
/// carries when `stop` is given.
fn beat_naming_no_attempt(run: &str, rank: i32, stop: Option<&str>) -> FolderBeat {
    let mut text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": run, "rank": rank, "phase": "train",
                          "work": 5, "beat": 9, "interval_seconds": 15.0});
    if let Some(reason) = stop {
        text["capture_stopped"] = json!(reason);
        text["capture_stopped_step"] = json!(3);
    }
    let beat = read_beat_file(text.to_string().as_bytes(), run, rank).unwrap();
    assert_eq!(beat.attempt, None);
    beat
}

/// Round 7, item 1 (the coordinator's decision): no beat moves a settled rank's state backwards. After a restart,
/// for runs settled before any beat of theirs was looked at, a beat file naming no attempt is nothing new, whether
/// the rank finished over a stream, was closed by its end marker, or was ended by a stop notice (the run then
/// abandoned); so is the stop-noticed rank's own beat of its attempt, carrying its stop; and so is a beat naming
/// an attempt older than the one the rank settled with (placed before it in the store's `attempts.json`, as an
/// attempt that does not own the rank is never taken: contract 1). Each run stays let go of and its watchdog.json
/// byte-equal. Until round 7 the beat naming no attempt brought the run back as a resume: the rank read
/// `starting` with no last step and no end, the run `active`, and a stop-noticed run no longer abandoned; the
/// older attempt's beat did the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_beat_moves_a_settled_rank_back() {
    let dir = tempfile::tempdir().unwrap();
    let config = || IngestConfig {
        abandon_after: Duration::from_millis(300),
        ..let_go_config()
    };
    let (streamed, closed, stopped, older) = ("fr4-r7-streamed", "fr4-r7-closed", "fr4-r7-stopped", "fr4-r7-older");
    {
        let server = start(dir.path(), config()).await;
        let ingest = &server.ingest;
        finish_rank(&server, streamed, 0, ATTEMPT).await;
        finish_rank(&server, older, 0, ATTEMPT).await;
        finish_rank(&server, older, 0, RESUMED).await;
        for (run, end) in [
            (closed, RankEnd::closed("closed", None)),
            (stopped, RankEnd::capture_stopped("sink_error", Some(3))),
        ] {
            let mut rows = ingest.folder_rows(run, 0).unwrap();
            rows.put(batch_of(run, 0, ATTEMPT, 0..5), fmeta(run, 0, &(0..5), 50).as_bytes())
                .await
                .unwrap();
            rows.close().await.unwrap();
            ingest.folder_end(run, 0, Some(end), Some(ATTEMPT)).await.unwrap();
            ingest.folder_liveness(run, 0, None).await.unwrap();
        }
        let started = Instant::now();
        while !ingest.watchdog_statuses().is_empty() {
            assert!(
                started.elapsed() < BOUND,
                "not let go of: {:?}",
                ingest.watchdog_statuses()
            );
            ingest.write_watchdog().await;
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    let runs = [streamed, closed, stopped, older];
    let texts: Vec<String> = runs.iter().map(|run| status_text(dir.path(), run)).collect();
    let settled: Value = serde_json::from_str(&texts[3]).unwrap();
    assert_eq!(settled["ranks"][0]["attempt"], RESUMED, "{settled}");
    for restart in 0..2 {
        let server = start(dir.path(), config()).await;
        let ingest = &server.ingest;
        ingest.restore_watchdog().await.unwrap();
        let mut stop_beat = beat_of(stopped, 0, ATTEMPT, 9);
        stop_beat.capture_stopped = Some("sink_error".into());
        let looks = [
            (streamed, beat_naming_no_attempt(streamed, 0, None)),
            (closed, beat_naming_no_attempt(closed, 0, None)),
            (stopped, beat_naming_no_attempt(stopped, 0, Some("sink_error"))),
            (stopped, stop_beat),
            (older, beat_of(older, 0, ATTEMPT, 7)),
        ];
        for (run, beat) in &looks {
            assert!(
                !ingest.folder_beat(run, 0, beat).await.unwrap(),
                "restart {restart}: {run} took {beat:?}"
            );
        }
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        for (run, before) in runs.iter().zip(&texts) {
            assert!(
                !ingest.watchdog_statuses().contains_key(*run),
                "restart {restart}: {run} came back"
            );
            assert_eq!(
                &status_text(dir.path(), run),
                before,
                "restart {restart}: {run} was rewritten"
            );
        }
    }
}

/// Round 7, item 4, as the second review made it happen (5 of 5 on b06adaf): 3,000 runs held by their heartbeats,
/// and a thread taking a new run's heartbeat every 200 µs while the last write before a stop is made. The write
/// never panics, and every one of the 3,000 statuses says the server stopped.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_last_write_before_a_stop_holds_while_new_runs_beat() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        IngestConfig {
            detect: false,
            ..config()
        },
    )
    .await;
    let runs = 3000;
    for i in 0..runs {
        server
            .ingest
            .heartbeat(&format!("fr4-stopping-{i}"), 0, "train", 1.0, Some(1), None);
    }
    let stop = Arc::new(AtomicBool::new(false));
    let beating = {
        let (ingest, stop) = (server.ingest.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut new = 0;
            while !stop.load(Ordering::SeqCst) {
                ingest.heartbeat(&format!("fr4-new-{new}"), 0, "train", 1.0, Some(1), None);
                new += 1;
                std::thread::sleep(Duration::from_micros(200));
            }
            new
        })
    };
    let ingest = server.ingest.clone();
    let wrote = tokio::spawn(async move { ingest.write_watchdog_stopped().await }).await;
    stop.store(true, Ordering::SeqCst);
    let new = beating.join().unwrap();
    assert!(wrote.is_ok(), "the last write panicked ({new} new runs beat meanwhile)");
    let stopped = (0..runs)
        .filter(|i| {
            let text = status_text(dir.path(), &format!("fr4-stopping-{i}"));
            serde_json::from_str::<Value>(&text).unwrap()["server_running"] == false
        })
        .count();
    assert_eq!(stopped, runs, "{new} new runs beat meanwhile");
}

/// A folder's batch with no `step` column: refused for its key column (RS10) whatever its rows.
fn batch_without_steps(run: &str, rank: i32) -> RecordBatch {
    let rows = batch_of(run, rank, ATTEMPT, 5..8);
    let kept: Vec<usize> = (0..rows.num_columns())
        .filter(|at| rows.schema().field(*at).name() != "step")
        .collect();
    rows.project(&kept).unwrap()
}

/// A folder reader's replay of a rank whose file holds a line refused for its key column: rows 0..5, the refused
/// batch, then (a new `FolderRows`, as after a refusal) rows 5..8. Whether the refused batch was refused.
async fn replay_with_a_refusal(ingest: &Arc<Ingest>, run: &str) -> bool {
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch_of(run, 0, ATTEMPT, 0..5), fmeta(run, 0, &(0..5), 50).as_bytes())
        .await
        .unwrap();
    let refused = rows
        .put(batch_without_steps(run, 0), fmeta(run, 0, &(5..8), 80).as_bytes())
        .await
        .is_err_and(|status| status.code() == tonic::Code::InvalidArgument);
    drop(rows);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch_of(run, 0, ATTEMPT, 5..8), fmeta(run, 0, &(5..8), 110).as_bytes())
        .await
        .unwrap();
    rows.close().await.unwrap();
    refused
}

/// Round 7, item 2: a batch refused for good is counted once (DETECTOR_RULES part 8), also when it is sent again
/// after a restart: the rank's last refusal is carried in its status, so a restarted server knows it. For a settled
/// run let go of, the replay of the reader that started again (the rows, the refused batch, the rows after it,
/// the beat, the end) is nothing new: the run stays let go of and its watchdog.json byte-equal, restart after
/// restart. For a run still held (no end yet), the batch sent again after each of three restarts leaves
/// `refused_batch_keys` at one. Until round 7 the count was kept in the rank's buffer, which a restart or a
/// letting go throws away: it went 1, 2, 3, 4, and the settled run came back at each restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_batch_sent_again_after_restarts_is_counted_once() {
    let dir = tempfile::tempdir().unwrap();
    let (settled, held) = ("fr4-r7-refused-settled", "fr4-r7-refused-held");
    {
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        for run in [settled, held] {
            assert!(replay_with_a_refusal(ingest, run).await, "{run}: not refused");
            ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap();
        }
        ingest
            .folder_end(settled, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(settled));
        assert!(ingest.watchdog_statuses().contains_key(held));
    }
    let before = status_text(dir.path(), settled);
    let first: Value = serde_json::from_str(&before).unwrap();
    assert_eq!(first["ranks"][0]["refused_batch_keys"], json!({"step": 1}), "{first}");
    for restart in 0..3 {
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        ingest.restore_watchdog().await.unwrap();
        for run in [settled, held] {
            assert!(
                replay_with_a_refusal(ingest, run).await,
                "restart {restart}: {run} not refused"
            );
        }
        ingest
            .folder_beat(settled, 0, &beat_of(settled, 0, ATTEMPT, 5))
            .await
            .unwrap();
        ingest
            .folder_end(settled, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        assert!(
            !ingest.watchdog_statuses().contains_key(settled),
            "restart {restart}: came back"
        );
        assert_eq!(status_text(dir.path(), settled), before, "restart {restart}: rewritten");
        let entry = &ingest.watchdog_statuses()[held]["ranks"][0];
        assert_eq!(
            entry["refused_batch_keys"],
            json!({"step": 1}),
            "restart {restart}: {entry}"
        );
        eprintln!(
            "restart {restart}: the held rank's rows_not_newer {} (its replay's rows already stored)",
            entry["rows_not_newer"]
        );
    }
}

/// The server binary over a store of its own with its standard error a pipe whose reading end is closed from
/// the start, so every line written there fails (EPIPE), as a server started with its standard error closed
/// finds it: the child, its Flight address, its store, and the folder all three are under.
fn server_with_standard_error_closed() -> (std::process::Child, String, PathBuf, tempfile::TempDir) {
    use std::io::BufRead;
    let dir = tempfile::Builder::new()
        .prefix("fr4-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let store = dir.path().join("store");
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(["--listen", "127.0.0.1:0", "--store"])
        .arg(&store)
        .args([
            "--watchdog-seconds",
            "0.5",
            "--flush-seconds",
            "0.3",
            "--catalog",
            "off",
        ])
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    let address = loop {
        let line = lines.next().expect("the server ended before it listened").unwrap();
        if let Some(address) = line.strip_prefix("tensorquill-server listening on ") {
            break format!("http://{address}");
        }
    };
    std::thread::spawn(move || for _ in lines {});
    (child, address, store, dir)
}

fn set_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

fn status_in(store: &Path, run: &str) -> Option<Value> {
    let text = std::fs::read_to_string(store.join("runs").join(run).join("watchdog.json")).ok()?;
    serde_json::from_str(&text).ok()
}

/// A stream of \`run\`'s rank 0, rows \`steps\` of [\`ATTEMPT\`], whose end offset is ten times the last step's
/// next.
fn rows_of(run: &str, steps: std::ops::Range<i64>, first: bool) -> Vec<FlightData> {
    let end = 10 * steps.end;
    msgs_of(
        run,
        0,
        batch_of(run, 0, ATTEMPT, steps.clone()),
        &meta_of(run, 0, &steps, end, ATTEMPT, None),
        first,
    )
}

/// SIGTERM, then the exit's code.
fn stop_server(mut child: std::process::Child) -> Option<i32> {
    // SAFETY: a signal sent to the child this test started.
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    child.wait().unwrap().code()
}

/// Round 7, item 6, the first of four with standard error closed (\`server_with_standard_error_closed\`): a
/// stream's rows are acknowledged and stored, its rank finishes, and a refused stream's call ends with its
/// refusal. Until round 7 the line written as a stream ended panicked on the stream's task (\`eprintln!\`), before
/// the refusal it was to send after it: the call ended with no error.
#[test]
fn with_standard_error_closed_a_refused_stream_s_call_ends_with_its_refusal() {
    let (child, address, store, _dir) = server_with_standard_error_closed();
    let run = "fr4-r7-stderr";
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let end = json!({"state": "closed", "outcome": "closed"});
        let mut all = rows_of(run, 0..5, true);
        all.extend(msgs_of(
            run,
            0,
            batch(run, 0..0),
            &meta_of(run, 0, &(0..0), 50, ATTEMPT, Some(&end)),
            false,
        ));
        let (acks, status) = put(&address, all).await;
        assert_eq!((acks.last().copied(), status.map(|s| s.code())), (Some(50), None));
        let refused = msgs_of(
            run,
            2,
            batch_without_steps(run, 2),
            &meta_of(run, 2, &(5..8), 80, ATTEMPT, None),
            true,
        );
        let (_, status) = put(&address, refused).await;
        assert_eq!(
            status.map(|s| s.code()),
            Some(tonic::Code::InvalidArgument),
            "the refusal"
        );
        until("the rank finished", || {
            status_in(&store, run).is_some_and(|status| status["ranks"][0]["state"] == "finished")
        })
        .await;
    });
    assert_eq!(stored_steps(&store, run), [0, 1, 2, 3, 4]);
    assert_eq!(stop_server(child), Some(0));
}

/// Round 7, item 6, the second: a timed flush that fails (the rank's attempt folder read-only for 2 s) is tried
/// again, and once it can be the rows are stored and acknowledged on the stream still open. Until round 7 the
/// line saying the flush failed panicked the timed flusher's task, for good: the rows waited for the stream's end.
#[test]
fn with_standard_error_closed_a_timed_flush_that_failed_is_made_again() {
    let (child, address, store, _dir) = server_with_standard_error_closed();
    let run = "fr4-r7-flush";
    let attempt_dir = store
        .join("runs")
        .join(run)
        .join("rank=0")
        .join(format!("attempt={ATTEMPT}"));
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let mut open = open_stream(&address, rows_of(run, 0..5, true), 1).await;
        set_mode(&attempt_dir, 0o555);
        for message in rows_of(run, 5..10, false) {
            open.sender.send(Ok(message)).unwrap();
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
        set_mode(&attempt_dir, 0o755);
        let reply = tokio::time::timeout(BOUND, open.acks.next())
            .await
            .expect("the rows were never stored");
        let reply: Value = serde_json::from_slice(&reply.unwrap().unwrap().app_metadata).unwrap();
        assert_eq!(reply["end_byte_offset"], 100);
    });
    assert_eq!(stored_steps(&store, run), (0..10).collect::<Vec<_>>());
    assert_eq!(stop_server(child), Some(0));
}

/// Round 7, item 6, the third: a status write that fails (the run's folder read-only for 2 s) is made again
/// once it can be, with what came since. Until round 7 the line saying the write failed panicked the
/// watchdog's task, for good: no watchdog.json was written again.
#[test]
fn with_standard_error_closed_a_status_write_that_failed_is_made_again() {
    let (child, address, store, _dir) = server_with_standard_error_closed();
    let run = "fr4-r7-status";
    let run_dir = store.join("runs").join(run);
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let (acks, _) = put(&address, rows_of(run, 0..5, true)).await;
        assert_eq!(acks.last().copied(), Some(50));
        until("the first status", || {
            status_in(&store, run).is_some_and(|status| status["ranks"][0]["last_step"] == 4)
        })
        .await;
        set_mode(&run_dir, 0o555);
        let (acks, _) = put(&address, rows_of(run, 5..10, true)).await;
        tokio::time::sleep(Duration::from_secs(2)).await;
        set_mode(&run_dir, 0o755);
        assert_eq!(acks.last().copied(), Some(100));
        until("the status written again", || {
            status_in(&store, run).is_some_and(|status| status["ranks"][0]["last_step"] == 9)
        })
        .await;
    });
    assert_eq!(stop_server(child), Some(0));
}

/// Round 7, item 6, the fourth: the stop exits 0 when its last status cannot be written (the run's folder
/// read-only at the stop). Until round 7 the line saying so panicked the main task: exit 101.
#[test]
fn with_standard_error_closed_the_stop_exits_0_when_its_last_status_cannot_be_written() {
    let (child, address, store, _dir) = server_with_standard_error_closed();
    let run = "fr4-r7-stop";
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let (acks, _) = put(&address, rows_of(run, 0..5, true)).await;
        assert_eq!(acks.last().copied(), Some(50));
        until("the first status", || status_in(&store, run).is_some()).await;
    });
    let run_dir = store.join("runs").join(run);
    set_mode(&run_dir, 0o555);
    let code = stop_server(child);
    set_mode(&run_dir, 0o755);
    assert_eq!(code, Some(0));
}
