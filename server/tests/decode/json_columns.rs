//! Lane AR-3 (Nov 26, 2026), AQ5-D2 on the server's own routes: rows whose `system_json`,
//! `data_json`, `probe_json` and `checkpoint_json` hold an integer too large for a float, sent as
//! the SDK sends them.
//!
//! - The stored part holds each column's text as it was sent, the integer's digits included: the
//!   server stores the batch as received and does not parse the JSON columns.
//! - After a restart the server takes the rank's next rows and stores them as sent too.
//!
//! Until Nov 30, 2026 the server's own detectors also read each row with its valid siblings, live and after a
//! restart, the oversized value unreadable where a number is wanted (`detect/extra_json.rs`). They were taken
//! out; Python's reading of such a row is the judge's, held by `sdk/tests/test_integers_past_int64_in_records.py`
//! (`test_an_oversized_integer_in_a_json_field_is_unreadable_and_its_siblings_are_judged`).

use crate::lane_aa3_support;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::ingest_support::{proved, v3_metadata};
use arrow::array::{Array, ArrayRef, Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use lane_aa3_support::{open, start};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

const RUN: &str = "ar3";
const ATTEMPT: i64 = 1_732_600_000_000;
const COLUMNS: [&str; 4] = ["system_json", "data_json", "probe_json", "checkpoint_json"];

fn big() -> String {
    format!("1{}", "0".repeat(400))
}

fn schema() -> Arc<Schema> {
    let mut fields = vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("ts", DataType::Float64, true),
    ];
    fields.extend(COLUMNS.iter().map(|name| Field::new(*name, DataType::Utf8, true)));
    Arc::new(Schema::new(fields))
}

/// Each column's text at `step`: a stalled loader's batch beside an oversized epoch, a cuda reading
/// with one oversized count beside a valid one, a probe whose logits hold an oversized member, and on
/// the first step a save manifest with an oversized step.
fn texts(step: i64) -> [Option<String>; 4] {
    let big = big();
    [
        Some(format!(r#"{{"cuda": {{"ooms": {big}, "alloc_retries": 3}}}}"#)),
        Some(format!(
            r#"{{"batches": 1, "batch_hash": "v2:aa", "sampler_epoch": {big}}}"#
        )),
        Some(format!(
            r#"{{"attention": {{"blk1": {{"entropy_share": [0.5, 0.5], "max_logit": [3.9, -{big}, 3.96]}}}}}}"#
        )),
        (step == 0).then(|| format!(r#"{{"save": {{"after_step": {big}}}}}"#)),
    ]
}

fn batch(steps: std::ops::Range<i64>) -> RecordBatch {
    let steps: Vec<i64> = steps.collect();
    let n = steps.len();
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![1; n])),
        Arc::new(StringArray::from(vec![RUN; n])),
        Arc::new(Int32Array::from(vec![0; n])),
        Arc::new(Int64Array::from(vec![ATTEMPT; n])),
        Arc::new(Int64Array::from(steps.clone())),
        Arc::new(Float64Array::from(
            steps.iter().map(|step| *step as f64).collect::<Vec<_>>(),
        )),
    ];
    for at in 0..COLUMNS.len() {
        let column: Vec<Option<String>> = steps.iter().map(|step| texts(*step)[at].clone()).collect();
        columns.push(Arc::new(StringArray::from(column)));
    }
    RecordBatch::try_new(schema(), columns).unwrap()
}

fn parts(root: &Path) -> Vec<PathBuf> {
    let dir = root
        .join("runs")
        .join(RUN)
        .join("rank=0")
        .join(format!("attempt={ATTEMPT}"));
    let mut parts: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| entries.map(|entry| entry.unwrap().path()).collect())
        .unwrap_or_default();
    parts.retain(|path| path.extension().is_some_and(|extension| extension == "parquet"));
    parts.sort();
    parts
}

/// Every stored text of `column`, in stored order.
fn stored(root: &Path, column: &str) -> Vec<Option<String>> {
    let mut out = Vec::new();
    for part in parts(root) {
        let file = std::fs::File::open(part).unwrap();
        for batch in ParquetRecordBatchReaderBuilder::try_new(file).unwrap().build().unwrap() {
            let batch = batch.unwrap();
            let texts = batch.column_by_name(column).unwrap();
            let texts = texts.as_any().downcast_ref::<StringArray>().unwrap();
            out.extend((0..texts.len()).map(|row| texts.is_valid(row).then(|| texts.value(row).to_string())));
        }
    }
    out
}

/// Sends `batch` as the bytes `[start, end)` of the source, as a sender of metadata version 3 sends it.
async fn send(put: &mut lane_aa3_support::Put, batch: RecordBatch, start: i64, end: i64) {
    let metadata = v3_metadata(RUN, 0, start, end, batch.num_rows());
    put.send_meta(proved(&batch, start, end), &metadata.to_string()).await;
}

#[tokio::test]
async fn d2_oversized_integers_in_the_json_columns_are_stored_as_sent_also_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    {
        let server = start(root).await;
        let mut put = open(&server.address, RUN, 0, proved(&batch(0..0), 0, 0).schema()).await;
        send(&mut put, batch(0..6), 0, 100).await;
        assert_eq!(put.ack().await, 100);
        send(&mut put, batch(6..8), 100, 200).await;
        assert_eq!(put.ack().await, 200);
        put.finish().await;
        server.ingest.shutdown().await.unwrap();
    }
    // The stored rows hold the text as sent: the integer's 401 digits, not a float or a placeholder.
    for (at, column) in COLUMNS.iter().enumerate() {
        let expected: Vec<Option<String>> = (0..8).map(|step| texts(step)[at].clone()).collect();
        assert_eq!(stored(root, column), expected, "{column}");
    }
    assert!(stored(root, "system_json")[0].as_deref().unwrap().contains(&big()));

    // A restart: the next rows are taken and stored as sent as well.
    let server = start(root).await;
    let mut put = open(&server.address, RUN, 0, proved(&batch(0..0), 0, 0).schema()).await;
    send(&mut put, batch(8..10), 200, 300).await;
    assert_eq!(put.ack().await, 300);
    put.finish().await;
    server.ingest.shutdown().await.unwrap();
    for (at, column) in COLUMNS.iter().enumerate() {
        let expected: Vec<Option<String>> = (0..10).map(|step| texts(step)[at].clone()).collect();
        assert_eq!(stored(root, column), expected, "{column}");
    }
}
