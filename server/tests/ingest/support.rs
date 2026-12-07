//! Helpers that several of this program's modules share, kept once: protocol 5's row layout for the
//! columns the tests need, a batch and its metadata as a sender of batch metadata version 3 sends them, a rank's
//! entry in a run's status, and a store over a local folder. `tests/decode` and `tests/end_and_beat` take the
//! batch and its metadata from here too.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{FixedSizeBinaryArray, Int32Array, Int64Array};
use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow::record_batch::RecordBatch;
use object_store::local::LocalFileSystem;
use serde_json::{json, Value};
use tensorquill_server::ingest::Ingest;
use tensorquill_server::proof::{hex, sha256, PROOF_COLUMNS};
use tensorquill_server::storage::Storage;

/// Protocol 5's row for the columns these tests need (sections 3 and 4.4): row version 2, the
/// record's own version in `record_version`, `scalars` as a map, and `seq`, null on a step row.
pub(crate) fn schema() -> Arc<Schema> {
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

/// `batch` as a sender of batch metadata version 3 sends it (the design of Dec 6, 2026, "The test rewrite"), with
/// the five proof columns: its rows are the lines of one made-up gzip-style member `[start, end)` of the source,
/// line `i` of the batch's rows, as `proof::support::Source` places a line, and each row's hash is the SHA-256 of the
/// row as one JSON line, as Arrow's JSON writer writes it. `batch` has no proof column of its own.
pub(crate) fn proved(batch: &RecordBatch, start: i64, end: i64) -> RecordBatch {
    let mut writer = arrow::json::LineDelimitedWriter::new(Vec::new());
    writer.write(batch).unwrap();
    writer.finish().unwrap();
    let text = writer.into_inner();
    let hashes: Vec<[u8; 32]> = text
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(sha256)
        .collect();
    let rows = batch.num_rows();
    assert_eq!(hashes.len(), rows);
    let lines = i32::try_from(rows).unwrap();
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields.extend([
        Field::new(PROOF_COLUMNS[0], DataType::FixedSizeBinary(32), true),
        Field::new(PROOF_COLUMNS[1], DataType::Int64, true),
        Field::new(PROOF_COLUMNS[2], DataType::Int64, true),
        Field::new(PROOF_COLUMNS[3], DataType::Int32, true),
        Field::new(PROOF_COLUMNS[4], DataType::Int32, true),
    ]);
    let mut columns = batch.columns().to_vec();
    columns.extend([
        Arc::new(FixedSizeBinaryArray::try_from_sparse_iter_with_size(hashes.iter().map(Some), 32).unwrap()) as _,
        Arc::new(Int64Array::from(vec![start; rows])) as _,
        Arc::new(Int64Array::from(vec![end; rows])) as _,
        Arc::new(Int32Array::from((0..lines).collect::<Vec<_>>())) as _,
        Arc::new(Int32Array::from(vec![lines; rows])) as _,
    ]);
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// The metadata of a version 3 batch of `rows` rows over `[start, end)` of rank `rank` of `run`: its source is the
/// run and rank's own (`source_id`, the SHA-256 of `run/rank`), and a batch of no rows over bytes names them
/// skipped.
pub(crate) fn v3_metadata(run: &str, rank: i32, start: i64, end: i64, rows: usize) -> Value {
    let skipped = if rows == 0 && start < end {
        json!([[start, end]])
    } else {
        json!([])
    };
    json!({"schema_version": 3, "run_id": run, "rank": rank, "min_step": null, "max_step": null,
           "start_byte_offset": start, "end_byte_offset": end,
           "source_id": hex(&sha256(format!("{run}/{rank}").as_bytes())), "skipped": skipped})
}

/// The rank's entry in the run's status as the server holds it now.
pub(crate) fn rank_entry(ingest: &Ingest, run: &str) -> Value {
    let statuses = ingest.watchdog_statuses();
    let status = statuses.get(run).unwrap_or_else(|| panic!("no status of {run}"));
    status["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|rank| rank["rank"] == 0)
        .cloned()
        .unwrap()
}

pub(crate) fn storage(root: &Path) -> Storage {
    Storage::new(Arc::new(LocalFileSystem::new_with_prefix(root).unwrap()), "".into())
}
