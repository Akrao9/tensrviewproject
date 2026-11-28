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
/// The silence floor of the servers on the real clock: short, so `lost` comes within a test.
const FLOOR: Duration = Duration::from_millis(400);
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
use tensorquill_server::watchdog::{FolderBeat, RankEnd, RankReport, Watchdog, WatchdogConfig};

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
    ingest.folder_lines(run, 0, 4, 1).unwrap();
    ingest.folder_liveness(run, 0, Some("no beat file")).unwrap();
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
    rows.put(batch(run, 0..50), folder_metadata(run, &(0..50), 500).as_bytes())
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
