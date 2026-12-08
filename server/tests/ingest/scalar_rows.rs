//! Lane AL-2′ of wave AL (`WAVE_AL_CONTRACT.md` section 4.5): the server stores scalar-only rows.
//!
//! - A row whose `seq` is not null is taken out of its batch before the step watermark: it is never
//!   in a `part-*` file and never progress (not `last_step`, not the step watermark; decision D8).
//! - It is deduplicated by `(run_id, rank, attempt, seq)` against the attempt's `seq` watermark; a
//!   row at or below it is dropped and counted as `scalars_not_newer` on the rank's entry.
//! - It is stored as `attempt=<a>/scalars-<first_seq:08>-<last_seq:08>.parquet`, created only if no
//!   such object exists; the watermark across a restart is read from those names (a name that does
//!   not parse is read by its footer).
//! - An offset is acknowledged only when every row before it is stored, of both kinds: the step part,
//!   then the scalars object, then the acknowledgement. A create that meets an existing object is
//!   read for its `seq` range: the same range is stored, another keeps the rows and acknowledges
//!   nothing.
//! - (Until Nov 30, 2026: the server's detectors never read a scalar row, live or in a replay. They were taken
//!   out; the Python judge reads `part-*` objects alone.)
//! - A batch without a `seq` column (step 1's sender, a protocol 4 sender) is handled as before.
//!
//! The rows are the cases' records (`sdk/tests/fixtures/wave_al/cases.json`) laid out as section 4.4
//! says: protocol 5's row version 2, the record's own version in `record_version`, `scalars` in its
//! map column, and a nullable Int64 `seq`, null on a step row. Lane AL-1′ adds `seq` to the Python
//! sender in parallel; nothing here uses it.

use crate::lane_aa3_support;

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::support::{rank_entry, schema, storage};
use arrow::array::{Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::{FlightClient, FlightData, FlightDescriptor, PutResult};
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt, TryStreamExt};
use lane_aa3_support::{proved, start, v3_metadata};
use object_store::local::LocalFileSystem;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use serde_json::{json, Value};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::server::serve;
use tensorquill_server::storage::Storage;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::Channel;

// --- the cases' records as rows -------------------------------------------------------------------

fn cases() -> Vec<Value> {
    let text =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/wave_al/cases.json"))
            .unwrap();
    // One case's layer name is the JSON escape of a lone surrogate (`layers_name_arrow_cannot_encode`),
    // which serde_json refuses; none of the cases read here holds one.
    // An escaped backslash before `ud800` (the same name inside a JSON text) is valid and kept.
    let text = text
        .replace("\\\\ud800", "\u{0}")
        .replace("\\ud800", "?")
        .replace('\u{0}', "\\\\ud800");
    let document: Value = serde_json::from_str(&text).unwrap();
    document["cases"].as_array().unwrap().clone()
}

fn case(name: &str) -> Value {
    cases()
        .into_iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
}

fn records(case: &Value) -> Vec<Value> {
    case["records"].as_array().unwrap().clone()
}

/// A record of the cases as its row (section 4.4).
fn row(record: &Value) -> Value {
    json!({
        "schema_version": 2,
        "run_id": record["run_id"],
        "rank": record["rank"],
        "attempt": record["attempt"],
        "step": record["step"],
        "ts": record["ts"],
        "grad_norm": record.get("grad_norm").cloned().unwrap_or(Value::Null),
        "scalars": record.get("scalars").cloned().unwrap_or(Value::Null),
        "seq": record.get("seq").cloned().unwrap_or(Value::Null),
        "record_version": record["schema_version"],
        "extra_json": null,
    })
}

fn decode(schema: Arc<Schema>, rows: &[Value]) -> RecordBatch {
    let text: String = rows.iter().map(|row| format!("{row}\n")).collect();
    let mut reader = arrow::json::ReaderBuilder::new(schema.clone())
        .with_batch_size(rows.len().max(1))
        .build(Cursor::new(text))
        .unwrap();
    let batch = reader.next().unwrap().unwrap();
    assert!(reader.next().is_none());
    batch
}

/// The records' rows as one batch.
fn batch(records: &[Value]) -> RecordBatch {
    decode(schema(), &records.iter().map(row).collect::<Vec<_>>())
}

/// A step record of `run` at `step` (attempt 1, rank 0).
fn step_record(run: &str, step: i64) -> Value {
    json!({"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": step, "ts": step as f64, "grad_norm": 1.0})
}

/// A scalar-only record of `run` at `step` with `seq` (section 4.2).
fn scalar_record(run: &str, step: i64, seq: i64) -> Value {
    json!({"schema_version": 2, "record": "scalars", "run_id": run, "rank": 0, "attempt": 1, "step": step,
           "seq": seq, "ts": 100.0 + seq as f64, "scalars": {"eval/loss": 1.0 + seq as f64}})
}

// --- one DoPut stream with batch metadata 3 --------------------------------------------------------

struct Put {
    run: String,
    messages: mpsc::UnboundedSender<Result<FlightData, FlightError>>,
    acks: BoxStream<'static, Result<PutResult, FlightError>>,
}

/// Opens a stream whose batches have `schema` and the five proof columns after it (`lane_aa3_support::proved`).
async fn open(address: &str, run: &str, schema: Arc<Schema>) -> Put {
    let schema = proved(&RecordBatch::new_empty(schema), 0, 0).schema();
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);
    let (messages, outgoing) = mpsc::unbounded_channel();
    let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run.into(), "rank=0".into()]);
    let opening: Vec<FlightData> = FlightDataEncoderBuilder::new()
        .with_flight_descriptor(Some(descriptor))
        .with_schema(schema)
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
        messages,
        acks,
    }
}

impl Put {
    /// Sends `batch` as a sender of metadata version 3 sends it, its rows the lines just before `end_byte_offset`, one
    /// byte a line (each row with its place and hash), so that a row sent again is at the place it was first sent.
    async fn send(&mut self, batch: RecordBatch, end_byte_offset: i64) {
        let start = end_byte_offset - batch.num_rows() as i64;
        assert!(start >= 0, "{} rows end at {end_byte_offset}", batch.num_rows());
        let metadata = v3_metadata(&self.run, 0, start, end_byte_offset, batch.num_rows()).to_string();
        let batch = proved(&batch, start, end_byte_offset);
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

    async fn reply(&mut self) -> Result<i64, tonic::Status> {
        match tokio::time::timeout(Duration::from_secs(20), self.acks.next())
            .await
            .expect("no reply")
        {
            Some(Ok(result)) => {
                let reply: Value = serde_json::from_slice(&result.app_metadata).unwrap();
                Ok(reply["end_byte_offset"].as_i64().unwrap())
            }
            Some(Err(FlightError::Tonic(status))) => Err(*status),
            Some(Err(other)) => panic!("{other}"),
            None => panic!("the stream ended without a reply"),
        }
    }

    async fn finish(self) {
        drop(self.messages);
        let mut acks = self.acks;
        while acks.next().await.is_some() {}
    }
}

/// Sends `batch` on a stream of its own (`Put::send`), and returns its acknowledgement or the status that ended
/// the stream.
async fn send_one(address: &str, run: &str, batch: RecordBatch, end: i64) -> Result<i64, tonic::Status> {
    let mut put = open(address, run, batch.schema()).await;
    put.send(batch, end).await;
    let reply = put.reply().await;
    if reply.is_ok() {
        put.finish().await;
    }
    reply
}

// --- what the store holds --------------------------------------------------------------------------

fn attempt_dir(root: &Path, run: &str) -> PathBuf {
    root.join("runs").join(run).join("rank=0").join("attempt=1")
}

/// The names of the attempt's files that start with `prefix` and end with `.parquet`, sorted.
fn files(root: &Path, run: &str, prefix: &str) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(attempt_dir(root, run))
        .map(|entries| {
            entries
                .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.retain(|name| name.starts_with(prefix) && name.ends_with(".parquet"));
    names.sort();
    names
}

fn read_file(path: &Path) -> Vec<RecordBatch> {
    let file = std::fs::File::open(path).unwrap();
    ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

/// Every value of the Int64 column `name` in the files named, in file and row order; a null is -1.
fn column_of(root: &Path, run: &str, names: &[String], column: &str) -> Vec<i64> {
    let mut out = Vec::new();
    for name in names {
        for batch in read_file(&attempt_dir(root, run).join(name)) {
            let values = batch
                .column_by_name(column)
                .unwrap_or_else(|| panic!("{name}: no {column}"));
            let values = values.as_any().downcast_ref::<Int64Array>().unwrap();
            out.extend(values.iter().map(|value| value.unwrap_or(-1)));
        }
    }
    out
}

/// The steps of the attempt's `part-*` files, in name and row order.
fn stored_steps(root: &Path, run: &str) -> Vec<i64> {
    column_of(root, run, &files(root, run, "part-"), "step")
}

/// The `seq` of every row of the attempt's `scalars-*` files, in name and row order.
fn stored_seqs(root: &Path, run: &str) -> Vec<i64> {
    column_of(root, run, &files(root, run, "scalars-"), "seq")
}

/// The `seq` of every row of the attempt's `part-*` files that has one: none, by D8.
fn seqs_in_parts(root: &Path, run: &str) -> Vec<i64> {
    let names = files(root, run, "part-");
    let mut out = Vec::new();
    for name in &names {
        for batch in read_file(&attempt_dir(root, run).join(name)) {
            if let Some(values) = batch.column_by_name("seq") {
                let values = values.as_any().downcast_ref::<Int64Array>().unwrap();
                out.extend(values.iter().flatten());
            }
        }
    }
    out
}

/// Writes `batch` as a Parquet file at `path`, as some other writer might have.
fn write_parquet(path: &Path, batch: &RecordBatch) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    std::fs::write(path, bytes).unwrap();
}

// --- the cases ------------------------------------------------------------------------------------

/// Case `scalar_future_step_keeps_training_rows` (D8): a scalar-only record for step 1000 logged at
/// step 3, then steps 4 to 9 across a server restart. Every training row is stored, the scalar row
/// is in a `scalars-*` object of its own and in no part, and the rank's `last_step` is a training
/// step. Fails on the base: the row of step 1000 is stored in a part and raises the attempt's step
/// watermark, so steps 4 to 9 are dropped as not newer.
#[tokio::test]
async fn scalar_future_step_keeps_training_rows() {
    let case = case("scalar_future_step_keeps_training_rows");
    let records = records(&case);
    let run = records[0]["run_id"].as_str().unwrap().to_string();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    {
        let server = start(root).await;
        assert_eq!(
            send_one(&server.address, &run, batch(&records[..5]), 5).await.unwrap(),
            5
        );
        assert_eq!(
            send_one(&server.address, &run, batch(&records[5..8]), 8).await.unwrap(),
            8
        );
        let entry = rank_entry(&server.ingest, &run);
        assert_eq!(entry["last_step"], 6, "a scalar row is never progress: {entry}");
        assert!(entry.get("rows_not_newer").is_none(), "{entry}");
        server.ingest.shutdown().await.unwrap();
    }
    // The restart: the sender sends from its offset again, steps 4 to 6 once more and 7 to 9.
    let server = start(root).await;
    assert_eq!(
        send_one(&server.address, &run, batch(&records[5..]), 11).await.unwrap(),
        11
    );
    let expect = &case["expect"];
    let steps: Vec<i64> = expect["stored_training_steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| step.as_i64().unwrap())
        .collect();
    assert_eq!(stored_steps(root, &run), steps);
    assert_eq!(stored_seqs(root, &run), [0]);
    assert!(seqs_in_parts(root, &run).is_empty());
    assert_eq!(files(root, &run, "scalars-"), ["scalars-00000000-00000000.parquet"]);
    let entry = rank_entry(&server.ingest, &run);
    assert_eq!(entry["last_step"], 9, "{entry}");
    assert_eq!(entry["rows_not_newer"], 3, "steps 4 to 6 sent again: {entry}");
    assert!(entry.get("scalars_not_newer").is_none(), "{entry}");
    server.ingest.shutdown().await.unwrap();
}

/// Decision D8: a row of a future step with `seq` set, alone in its batch, leaves the step watermark
/// alone. The store's `max_step` is the last training step, the parts the replay lists hold no such
/// row, and the rank's `last_step` does not move. Fails on the base: the row is stored in a part.
#[tokio::test]
async fn a_row_of_a_future_step_with_seq_set_leaves_the_step_watermark_alone() {
    let run = "al2b_d8";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let training: Vec<Value> = (0..4).map(|step| step_record(run, step)).collect();
    {
        let server = start(root).await;
        assert_eq!(send_one(&server.address, run, batch(&training), 4).await.unwrap(), 4);
        let future = [scalar_record(run, 1000, 0)];
        assert_eq!(send_one(&server.address, run, batch(&future), 5).await.unwrap(), 5);
        let entry = rank_entry(&server.ingest, run);
        assert_eq!(entry["last_step"], 3, "{entry}");
        server.ingest.shutdown().await.unwrap();
    }
    let store = storage(root);
    assert_eq!(store.max_step(run, 0, 1).await.unwrap(), Some(3));
    let listed = store.rank_parts(run, 0).await.unwrap();
    assert!(
        listed
            .iter()
            .all(|part| part.location.filename().unwrap().starts_with("part-")),
        "{listed:?}"
    );
    assert_eq!(stored_steps(root, run), [0, 1, 2, 3]);
    assert_eq!(files(root, run, "scalars-"), ["scalars-00000000-00000000.parquet"]);
    // After a restart, steps 4 and 5 are new.
    let server = start(root).await;
    let next: Vec<Value> = (4..6).map(|step| step_record(run, step)).collect();
    assert_eq!(send_one(&server.address, run, batch(&next), 7).await.unwrap(), 7);
    assert_eq!(stored_steps(root, run), [0, 1, 2, 3, 4, 5]);
    server.ingest.shutdown().await.unwrap();
}

/// Case `scalar_replay_from_byte_0`: the sender sends its whole file again from byte 0 (a replaced
/// store's ID, rewritten bytes). The scalar rows at or below the attempt's `seq` watermark are
/// dropped and counted as `scalars_not_newer`; nothing is stored twice. Fails on the base: the scalar
/// rows are step rows there, stored in parts, and counted in `rows_not_newer` when sent again.
#[tokio::test]
async fn scalar_replay_from_byte_0() {
    let case = case("scalar_replay_from_byte_0");
    let records = records(&case);
    let run = records[0]["run_id"].as_str().unwrap().to_string();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(root).await;
    assert_eq!(send_one(&server.address, &run, batch(&records), 5).await.unwrap(), 5);
    assert_eq!(send_one(&server.address, &run, batch(&records), 5).await.unwrap(), 5);
    assert_eq!(stored_steps(root, &run), [0, 1, 2]);
    assert_eq!(stored_seqs(root, &run), [0, 1]);
    let entry = rank_entry(&server.ingest, &run);
    assert_eq!(
        entry["scalars_not_newer"], case["expect"]["scalars_not_newer"],
        "{entry}"
    );
    assert_eq!(
        entry["rows_not_newer"], 3,
        "the three training rows sent again: {entry}"
    );
    assert_eq!(entry["last_step"], 2, "{entry}");
    server.ingest.shutdown().await.unwrap();
    // And again after a restart, where the watermark is read from the objects' names.
    let server = start(root).await;
    assert_eq!(send_one(&server.address, &run, batch(&records), 5).await.unwrap(), 5);
    assert_eq!(stored_steps(root, &run), [0, 1, 2]);
    assert_eq!(stored_seqs(root, &run), [0, 1]);
    // Dropped on arrival, not written again and met as an existing object: this server counts both.
    let entry = rank_entry(&server.ingest, &run);
    assert_eq!(entry["scalars_not_newer"], 2, "{entry}");
    server.ingest.shutdown().await.unwrap();
}

/// Case `scalar_seq_watermark_across_restart`: the server restarts between `seq` 1 and `seq` 2. The
/// watermark is read back from the `scalars-*` objects' names, so `seq` 2 is stored and a resend of
/// 0 and 1 is not. Fails on the base: no `scalars-*` object is written.
#[tokio::test]
async fn scalar_seq_watermark_across_restart() {
    let case = case("scalar_seq_watermark_across_restart");
    let records = records(&case);
    let run = records[0]["run_id"].as_str().unwrap().to_string();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    {
        let server = start(root).await;
        assert_eq!(
            send_one(&server.address, &run, batch(&records[..2]), 2).await.unwrap(),
            2
        );
        server.ingest.shutdown().await.unwrap();
    }
    let server = start(root).await;
    assert_eq!(send_one(&server.address, &run, batch(&records), 3).await.unwrap(), 3);
    assert_eq!(stored_seqs(root, &run), [0, 1, 2]);
    assert_eq!(
        files(root, &run, "scalars-"),
        ["scalars-00000000-00000001.parquet", "scalars-00000002-00000002.parquet"]
    );
    assert!(files(root, &run, "part-").is_empty(), "no training row was sent");
    let entry = rank_entry(&server.ingest, &run);
    assert_eq!(entry["scalars_not_newer"], 2, "{entry}");
    assert!(entry.get("last_step").is_none_or(Value::is_null), "{entry}");
    server.ingest.shutdown().await.unwrap();
}

/// Section 4.5: the watermark comes from the objects' names, and an object whose name does not parse
/// is read by its footer, as `max_step` reads a part. Here `scalars-legacy.parquet` holds `seq` 0 and
/// 1: after a restart only `seq` 2 of a resend of 0 to 2 is new, and the object is left as it was.
#[tokio::test]
async fn a_scalars_object_whose_name_does_not_parse_is_read_by_its_footer() {
    let run = "al2b_unnamed";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let legacy = attempt_dir(root, run).join("scalars-legacy.parquet");
    let held: Vec<Value> = (0..2).map(|seq| scalar_record(run, 5, seq)).collect();
    write_parquet(&legacy, &batch(&held));
    let before = std::fs::read(&legacy).unwrap();
    let server = start(root).await;
    let sent: Vec<Value> = (0..3).map(|seq| scalar_record(run, 5, seq)).collect();
    assert_eq!(send_one(&server.address, run, batch(&sent), 3).await.unwrap(), 3);
    assert_eq!(
        files(root, run, "scalars-"),
        ["scalars-00000002-00000002.parquet", "scalars-legacy.parquet"]
    );
    assert_eq!(
        column_of(root, run, &["scalars-00000002-00000002.parquet".to_string()], "seq"),
        [2]
    );
    assert_eq!(
        std::fs::read(&legacy).unwrap(),
        before,
        "the server never replaces an object"
    );
    assert_eq!(rank_entry(&server.ingest, run)["scalars_not_newer"], 2);
    server.ingest.shutdown().await.unwrap();
}

/// A batch without a `seq` column (a protocol 4 sender, step 1's sender) is handled exactly as before:
/// every row is a step row, stored as received in a part, under the step watermark, and no
/// `scalars-*` object is written. Here a row of a future step sent so raises the watermark and the
/// steps after it are dropped as not newer, which is what such a sender always got. A pin: it passes
/// on the base.
#[tokio::test]
async fn a_batch_without_a_seq_column_is_handled_as_before() {
    let run = "al2b_no_seq";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(root).await;
    let full = schema();
    let without: Vec<Field> = full
        .fields()
        .iter()
        .filter(|field| !matches!(field.name().as_str(), "seq" | "record_version"))
        .map(|field| field.as_ref().clone())
        .collect();
    let without = Arc::new(Schema::new(without));
    let rows = |steps: &[i64], version: i32| -> RecordBatch {
        let rows: Vec<Value> = steps
            .iter()
            .map(|step| {
                let mut row = row(&step_record(run, *step));
                let row_object = row.as_object_mut().unwrap();
                row_object.remove("seq");
                row_object.remove("record_version");
                row_object.insert("schema_version".into(), json!(version));
                row
            })
            .collect();
        decode(without.clone(), &rows)
    };
    let first = rows(&[0, 1, 2, 1000], 1);
    assert_eq!(send_one(&server.address, run, first.clone(), 4).await.unwrap(), 4);
    assert_eq!(send_one(&server.address, run, rows(&[3, 4], 1), 6).await.unwrap(), 6);
    assert_eq!(files(root, run, "part-"), ["part-00000000-00001000.parquet"]);
    let stored = read_file(&attempt_dir(root, run).join("part-00000000-00001000.parquet"));
    assert_eq!(stored, [proved(&first, 0, 4)], "stored as received");
    assert!(files(root, run, "scalars-").is_empty());
    let entry = rank_entry(&server.ingest, run);
    assert_eq!(entry["last_step"], 1000, "{entry}");
    assert_eq!(entry["rows_not_newer"], 2, "{entry}");
    assert!(entry.get("scalars_not_newer").is_none(), "{entry}");
    server.ingest.shutdown().await.unwrap();
}

/// A batch whose `seq` column is all null (step 1's layout with the column) is step rows only, stored
/// as received with the column, and no `scalars-*` object is written. A pin.
#[tokio::test]
async fn a_batch_whose_seq_is_all_null_is_step_rows_stored_as_received() {
    let run = "al2b_null_seq";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(root).await;
    let sent = batch(&(0..3).map(|step| step_record(run, step)).collect::<Vec<_>>());
    assert_eq!(send_one(&server.address, run, sent.clone(), 3).await.unwrap(), 3);
    let stored = read_file(&attempt_dir(root, run).join("part-00000000-00000002.parquet"));
    assert_eq!(stored, [proved(&sent, 0, 3)]);
    assert!(files(root, run, "scalars-").is_empty());
    server.ingest.shutdown().await.unwrap();
}

// --- the acknowledgement, and a create that meets an existing object --------------------------------

/// A local store that can be told to fail the `PUT` of a `scalars-*` object, before or after storing
/// it, and that records the file name of every `PUT` in order.
#[derive(Debug)]
struct FaultStore {
    inner: Arc<dyn ObjectStore>,
    fail_scalars: AtomicBool,
    store_then_fail: AtomicBool,
    puts: Mutex<Vec<String>>,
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
            fail_scalars: AtomicBool::new(false),
            store_then_fail: AtomicBool::new(false),
            puts: Mutex::new(Vec::new()),
        })
    }

    /// The names put, parts and scalars objects only, in order.
    fn data_puts(&self) -> Vec<String> {
        self.puts
            .lock()
            .unwrap()
            .iter()
            .filter(|name| name.ends_with(".parquet"))
            .cloned()
            .collect()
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
        let name = location.filename().unwrap_or_default().to_string();
        self.puts.lock().unwrap().push(name.clone());
        let scalars = name.starts_with("scalars-");
        let failure = || object_store::Error::Generic {
            store: "FaultStore",
            source: "the test fails this put".into(),
        };
        if scalars && self.fail_scalars.load(Ordering::SeqCst) {
            return futures::future::err(failure()).boxed();
        }
        if scalars && self.store_then_fail.swap(false, Ordering::SeqCst) {
            let stored = self.inner.put_opts(location, payload, opts);
            return async move {
                stored.await?;
                Err(failure())
            }
            .boxed();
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

/// A server in this process over a `FaultStore`.
struct FaultServer {
    address: String,
    ingest: Arc<Ingest>,
    _stop: oneshot::Sender<()>,
}

/// A server in this process over `store`, as `lane_aa3_support::start` makes one.
async fn start_over(store: Arc<FaultStore>) -> FaultServer {
    start_with(store, 1, Duration::from_secs(3600)).await
}

/// A server in this process over `store` that writes a rank's buffer once it holds `flush_steps`
/// steps or its oldest row has waited `flush_interval`.
async fn start_with(store: Arc<FaultStore>, flush_steps: usize, flush_interval: Duration) -> FaultServer {
    let config = IngestConfig {
        flush_steps,
        flush_interval,
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(Storage::new(store, "".into()), config);
    ingest.spawn_flusher();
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
    FaultServer {
        address,
        ingest,
        _stop: stop,
    }
}

/// Section 4.5: an offset is acknowledged only when every row before it is stored, of both kinds. A
/// batch of steps 0 to 2 and one scalar row: the step part is written first, then the scalars
/// object, then the offset is acknowledged. While the scalars object cannot be written, the part is
/// stored and nothing is acknowledged; the sender sends the batch again, and once the object is
/// stored the offset is. Fails on the base: the scalar row is a step row there, and the offset is
/// acknowledged with the part.
#[tokio::test]
async fn an_offset_is_acknowledged_only_when_the_part_and_then_the_scalars_object_are_stored() {
    let run = "al2b_ack";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let store = FaultStore::new(root);
    let server = start_over(store.clone()).await;
    let mut sent: Vec<Value> = (0..3).map(|step| step_record(run, step)).collect();
    sent.insert(2, scalar_record(run, 1, 0));
    store.fail_scalars.store(true, Ordering::SeqCst);
    let refused = send_one(&server.address, run, batch(&sent), 4)
        .await
        .expect_err("nothing is acknowledged while the scalars object is not stored");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(files(root, run, "part-"), ["part-00000000-00000002.parquet"]);
    assert!(files(root, run, "scalars-").is_empty());
    store.fail_scalars.store(false, Ordering::SeqCst);
    assert_eq!(send_one(&server.address, run, batch(&sent), 4).await.unwrap(), 4);
    assert_eq!(stored_steps(root, run), [0, 1, 2]);
    assert_eq!(stored_seqs(root, run), [0]);
    let puts = store.data_puts();
    assert_eq!(
        puts,
        [
            "part-00000000-00000002.parquet",
            "scalars-00000000-00000000.parquet",
            "scalars-00000000-00000000.parquet",
        ],
        "the part first, then the scalars object, tried again under its name"
    );
    server.ingest.shutdown().await.unwrap();
}

/// Section 4.5: a create that meets an existing object is read for its `seq` range. A `PUT` that
/// stored the object and then reported failure is tried again under the same name; it meets the
/// object, whose range is the rows' own, so the rows are stored and the offset is acknowledged, and
/// the object is written once. Fails on the base: no `scalars-*` object is written.
#[tokio::test]
async fn a_create_that_meets_an_object_of_the_same_seq_range_counts_the_rows_stored() {
    let run = "al2b_same_range";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let store = FaultStore::new(root);
    let server = start_over(store.clone()).await;
    let sent: Vec<Value> = (0..2).map(|seq| scalar_record(run, 7, seq)).collect();
    store.store_then_fail.store(true, Ordering::SeqCst);
    let refused = send_one(&server.address, run, batch(&sent), 2)
        .await
        .expect_err("the put reported failure");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(files(root, run, "scalars-"), ["scalars-00000000-00000001.parquet"]);
    let before = std::fs::read(attempt_dir(root, run).join("scalars-00000000-00000001.parquet")).unwrap();
    assert_eq!(send_one(&server.address, run, batch(&sent), 2).await.unwrap(), 2);
    assert_eq!(files(root, run, "scalars-"), ["scalars-00000000-00000001.parquet"]);
    assert_eq!(stored_seqs(root, run), [0, 1]);
    assert_eq!(
        std::fs::read(attempt_dir(root, run).join("scalars-00000000-00000001.parquet")).unwrap(),
        before
    );
    server.ingest.shutdown().await.unwrap();
}

/// Section 4.5: a create that meets an object whose `seq` range is not the rows' own leaves the object as it
/// was (the server never replaces or deletes one). Here another writer put `scalars-00000001-00000002.parquet`
/// holding `seq` 7 and 8 after the server read the attempt's watermark. Fails on the base: no `scalars-*`
/// object is written, and the offset is acknowledged with the rows in a part. Until lane S2 (Dec 2026) the rows
/// were then kept buffered and nothing was acknowledged, for ever; since, each row is judged against the object
/// found and recorded in the attempt's ledger (late here: the object holds neither key), the rows are let go and the
/// offset is acknowledged (contract point 8, `proof/differs_and_races.rs`).
#[tokio::test]
async fn a_create_that_meets_an_object_of_another_seq_range_records_the_rows() {
    let run = "al2b_other_range";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(root).await;
    assert_eq!(
        send_one(&server.address, run, batch(&[scalar_record(run, 1, 0)]), 1)
            .await
            .unwrap(),
        1
    );
    let foreign = attempt_dir(root, run).join("scalars-00000001-00000002.parquet");
    write_parquet(&foreign, &batch(&[scalar_record(run, 1, 7), scalar_record(run, 1, 8)]));
    let before = std::fs::read(&foreign).unwrap();
    let sent = batch(&[scalar_record(run, 2, 1), scalar_record(run, 2, 2)]);
    assert_eq!(send_one(&server.address, run, sent, 3).await.unwrap(), 3);
    assert_eq!(std::fs::read(&foreign).unwrap(), before);
    assert_eq!(
        files(root, run, "scalars-"),
        ["scalars-00000000-00000000.parquet", "scalars-00000001-00000002.parquet"]
    );
    // The object found holds seq 7 and 8, not 1 and 2: those rows are not stored, each a finding late (decided Dec 5,
    // 2026: on Differs a key the object does not hold is late, never a conflict and never receipted).
    let ledger = attempt_dir(root, run).join("ledger");
    let mut late = 0;
    for entry in std::fs::read_dir(&ledger).unwrap() {
        let entry: Value = serde_json::from_slice(&std::fs::read(entry.unwrap().path()).unwrap()).unwrap();
        for finding in entry["findings"].as_array().cloned().unwrap_or_default() {
            assert_eq!(finding["kind"], "late", "{finding}");
            late += 1;
        }
    }
    assert_eq!(late, 2);
    server.ingest.shutdown().await.unwrap();
}

/// The counts the rank's entry carries are what the tests above read; `scalars_not_newer` is absent
/// while none was dropped, so a status that dropped none is as it was.
#[tokio::test]
async fn scalars_not_newer_is_absent_until_a_row_is_dropped() {
    let run = "al2b_absent";
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path()).await;
    let sent = batch(&[step_record(run, 0), scalar_record(run, 0, 0)]);
    assert_eq!(send_one(&server.address, run, sent.clone(), 2).await.unwrap(), 2);
    let entry = rank_entry(&server.ingest, run);
    assert!(entry.get("scalars_not_newer").is_none(), "{entry}");
    assert_eq!(send_one(&server.address, run, sent, 2).await.unwrap(), 2);
    let entry = rank_entry(&server.ingest, run);
    assert_eq!(entry["scalars_not_newer"], 1, "{entry}");
    let counted: BTreeMap<String, Value> = ["rows_not_newer", "scalars_not_newer"]
        .iter()
        .map(|key| (key.to_string(), entry[*key].clone()))
        .collect();
    assert_eq!(counted["rows_not_newer"], 1, "{entry}");
    server.ingest.shutdown().await.unwrap();
}

/// Section 4.5 with a `PUT` that stored the scalars object and then reported failure: until the object
/// is stored, the rank takes no new scalar row, so the write is tried again under the same name and
/// no second object over the same `seq` is made. Here the sender sends `seq` 0 and 1 again with a new
/// `seq` 2: the first object is met and taken as stored, and `seq` 2 gets one of its own.
#[tokio::test]
async fn after_a_failed_scalars_write_no_new_scalar_row_is_taken_until_it_is_stored() {
    let run = "al2b_sealed";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let store = FaultStore::new(root);
    let server = start_over(store.clone()).await;
    store.store_then_fail.store(true, Ordering::SeqCst);
    let first: Vec<Value> = (0..2).map(|seq| scalar_record(run, 3, seq)).collect();
    send_one(&server.address, run, batch(&first), 2)
        .await
        .expect_err("the put reported failure");
    let again: Vec<Value> = (0..3).map(|seq| scalar_record(run, 3, seq)).collect();
    assert_eq!(send_one(&server.address, run, batch(&again), 3).await.unwrap(), 3);
    assert_eq!(
        files(root, run, "scalars-"),
        ["scalars-00000000-00000001.parquet", "scalars-00000002-00000002.parquet"]
    );
    assert_eq!(stored_seqs(root, run), [0, 1, 2], "no seq is stored twice");
    server.ingest.shutdown().await.unwrap();
}

/// Section 4.5: an object holds one attempt, under that attempt's folder. A batch whose scalar rows
/// are of two attempts (the end of one session's file and the start of the next) gives each its own
/// object, each with its own `seq` watermark.
#[tokio::test]
async fn the_scalar_rows_of_two_attempts_are_stored_apart() {
    let run = "al2b_attempts";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let server = start(root).await;
    let mut later = scalar_record(run, 0, 0);
    later["attempt"] = json!(2);
    let sent = batch(&[scalar_record(run, 4, 0), scalar_record(run, 4, 1), later]);
    assert_eq!(send_one(&server.address, run, sent, 3).await.unwrap(), 3);
    assert_eq!(stored_seqs(root, run), [0, 1]);
    let second = root.join("runs").join(run).join("rank=0").join("attempt=2");
    // The objects of the attempt; its ledger's folder (`ledger/`, lane S2) is beside them.
    let names: Vec<String> = std::fs::read_dir(&second)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".parquet"))
        .collect();
    assert_eq!(names, ["scalars-00000000-00000000.parquet"]);
    server.ingest.shutdown().await.unwrap();
}

/// Section 4.5: an object has one schema. Scalar rows buffered beside step rows, then a batch of
/// scalar rows only in another layout (a column more): the buffered rows are stored first, as a part
/// is when its schema changes, then the new ones, and the offset is acknowledged.
#[tokio::test]
async fn scalar_rows_of_another_schema_begin_an_object_of_their_own() {
    let run = "al2b_schemas";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let store = FaultStore::new(root);
    let server = start_with(store, 100, Duration::from_secs(3600)).await;
    let mut put = open(&server.address, run, schema()).await;
    put.send(batch(&[step_record(run, 0), scalar_record(run, 0, 0)]), 2)
        .await;
    let mut fields: Vec<Field> = schema().fields().iter().map(|field| field.as_ref().clone()).collect();
    fields.push(Field::new("lr", DataType::Float64, true));
    let wider = Arc::new(Schema::new(fields));
    let mut row = row(&scalar_record(run, 0, 1));
    row["lr"] = json!(0.1);
    let mut wide = open(&server.address, run, wider.clone()).await;
    wide.send(decode(wider, &[row]), 3).await;
    assert_eq!(wide.reply().await.unwrap(), 3);
    assert_eq!(
        files(root, run, "scalars-"),
        ["scalars-00000000-00000000.parquet", "scalars-00000001-00000001.parquet"]
    );
    assert_eq!(stored_steps(root, run), [0]);
    wide.finish().await;
    put.finish().await;
    server.ingest.shutdown().await.unwrap();
}

/// Section 4.5: scalar rows whose object could not be written are tried again by the timed flush, as
/// a part is, with no new batch from the sender.
#[tokio::test]
async fn the_timed_flush_tries_a_failed_scalars_write_again() {
    let run = "al2b_timed";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let store = FaultStore::new(root);
    let server = start_with(store.clone(), 1, Duration::from_millis(100)).await;
    store.fail_scalars.store(true, Ordering::SeqCst);
    send_one(&server.address, run, batch(&[scalar_record(run, 0, 0)]), 1)
        .await
        .expect_err("not stored");
    store.fail_scalars.store(false, Ordering::SeqCst);
    // The object is on disk before the flush gives its bytes back (`flush_scalars` writes it, then
    // subtracts them), so both are waited for in one loop with one deadline: reading the count as
    // soon as the object appeared failed about 1 run in 6 alone. The stream ended unacknowledged,
    // so the 1 unacknowledged row's proof entry (89 bytes) stays charged to the quota until
    // acknowledged or evicted while the Arrow buffer drops to 0.
    let unack_entry = std::mem::size_of::<((std::sync::Arc<str>, [i64; 3]), ([u8; 32], bool, u64))>() + 1;
    for _ in 0..200 {
        if !files(root, run, "scalars-").is_empty() && server.ingest.buffered_bytes() <= unack_entry {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert_eq!(files(root, run, "scalars-"), ["scalars-00000000-00000000.parquet"]);
    assert_eq!(
        server.ingest.buffered_bytes(),
        unack_entry,
        "only the 1 unacknowledged proof entry remains charged once the Arrow buffer is stored"
    );
    server.ingest.shutdown().await.unwrap();
}

// --- a rank's last step when a run the server let go of comes back ---------------------------------------
//
// A stream that opens on a run the server let go of (at a restart, or an hour after it settled) is watched
// afresh, and rows that are all not newer (a replay after a lost acknowledgement) or scalar-only rows store no
// new step. Since Dec 2, 2026 the step the store holds for the owner attempt is the rank's `last_step` from the
// first read of the store's watermark, with no clock moved and no progress counted; until then the status read
// `last_step` null (or the older step its status had), and a run whose every rank had only replayed read
// `no_steps`.

/// The rank's state, `last_step` and `rows_not_newer` as the server holds them now.
fn last_step_of(ingest: &Ingest, run: &str) -> (Value, Value, Value) {
    let entry = rank_entry(ingest, run);
    (
        entry["state"].clone(),
        entry["last_step"].clone(),
        entry["rows_not_newer"].clone(),
    )
}

fn steps(run: &str, steps: std::ops::RangeInclusive<i64>) -> RecordBatch {
    batch(&steps.map(|step| step_record(run, step)).collect::<Vec<_>>())
}

/// Steps 1 to 3 stored and a status written (finished at 3), then steps 4 and 5 stored and acknowledged, and the
/// server stopped before it wrote a status again (killed). The restarted server lets the finished run go; the
/// sender, whose acknowledgement was lost, sends 4 and 5 again.
#[tokio::test]
async fn a_replay_after_a_crash_that_followed_a_status_shows_the_step_stored() {
    let run = "last-step-after-status";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    {
        let server = start(root).await;
        assert_eq!(send_one(&server.address, run, steps(run, 1..=3), 3).await.unwrap(), 3);
        server.ingest.write_watchdog().await;
        assert_eq!(last_step_of(&server.ingest, run).1, 3);
        assert_eq!(send_one(&server.address, run, steps(run, 4..=5), 5).await.unwrap(), 5);
    }
    let server = start(root).await;
    server.ingest.restore_watchdog().await.unwrap();
    assert_eq!(send_one(&server.address, run, steps(run, 4..=5), 5).await.unwrap(), 5);
    assert_eq!(
        last_step_of(&server.ingest, run),
        (json!("finished"), json!(5), json!(2))
    );
    assert_eq!(server.ingest.watchdog_statuses()[run]["summary"], "finished");
}

/// As above with no status ever written before the kill: the restarted server knows nothing of the run.
#[tokio::test]
async fn a_replay_after_a_crash_before_any_status_shows_the_step_stored() {
    let run = "last-step-no-status";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    {
        let server = start(root).await;
        assert_eq!(send_one(&server.address, run, steps(run, 1..=5), 5).await.unwrap(), 5);
    }
    let server = start(root).await;
    server.ingest.restore_watchdog().await.unwrap();
    assert_eq!(send_one(&server.address, run, steps(run, 4..=5), 5).await.unwrap(), 5);
    assert_eq!(
        last_step_of(&server.ingest, run),
        (json!("finished"), json!(5), json!(2))
    );
    let status = &server.ingest.watchdog_statuses()[run];
    assert_eq!(status["summary"], "finished", "{status}");
}

/// Steps 1 to 3, a clean stop, and after the restart only scalar-only rows of the same attempt.
#[tokio::test]
async fn scalar_rows_after_a_clean_restart_show_the_step_stored() {
    let run = "last-step-scalars";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    {
        let server = start(root).await;
        assert_eq!(send_one(&server.address, run, steps(run, 1..=3), 3).await.unwrap(), 3);
        server.ingest.write_watchdog().await;
        server.ingest.shutdown().await.unwrap();
    }
    let server = start(root).await;
    server.ingest.restore_watchdog().await.unwrap();
    let scalars = batch(&[scalar_record(run, 3, 0)]);
    assert_eq!(send_one(&server.address, run, scalars, 4).await.unwrap(), 4);
    let entry = rank_entry(&server.ingest, run);
    assert_eq!(
        (&entry["state"], &entry["last_step"]),
        (&json!("finished"), &json!(3)),
        "{entry}"
    );
}

/// A replay is not progress: a stream still open that has only sent rows the store holds is judged as a rank
/// with no batch, `starting`, as it was before its `last_step` was shown; a new step then makes it `active`.
#[tokio::test]
async fn a_rank_that_only_replayed_reads_as_one_with_no_batch() {
    let run = "last-step-open";
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    {
        let server = start(root).await;
        assert_eq!(send_one(&server.address, run, steps(run, 1..=5), 5).await.unwrap(), 5);
    }
    let server = start(root).await;
    server.ingest.restore_watchdog().await.unwrap();
    let mut put = open(&server.address, run, schema()).await;
    put.send(steps(run, 4..=5), 5).await;
    assert_eq!(put.reply().await.unwrap(), 5);
    assert_eq!(
        last_step_of(&server.ingest, run),
        (json!("starting"), json!(5), json!(2))
    );
    put.send(steps(run, 6..=6), 6).await;
    assert_eq!(put.reply().await.unwrap(), 6);
    assert_eq!(last_step_of(&server.ingest, run).0, json!("active"));
    assert_eq!(last_step_of(&server.ingest, run).1, json!(6));
    put.finish().await;
}
