//! A batch refused for its rows (a key column of another type, a negative step) on a stream (from the review of Dec 6,
//! 2026 of the server taking batch metadata version 3 alone): it is counted once by where it begins in its source, the
//! lowest place of its rows whatever their order; each of its rows is recorded in its attempt's ledger as a finding
//! `refused` with its place and hash and the refusal's sentence, which carries no cell's value; a batch whose proof
//! columns cannot be read records nothing; and the same refusal after a restart is recorded once.

use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, StringArray};
use arrow::datatypes::{Field, Schema};
use serde_json::{json, Value};

use super::support::*;
use crate::lane_aa3_support::{self, Put};

/// `batch` with its column `name` replaced by `column` (of the column's own type).
fn replaced(batch: &RecordBatch, name: &str, column: ArrayRef) -> RecordBatch {
    let at = batch.schema().index_of(name).unwrap();
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields[at] = Field::new(name, column.data_type().clone(), true);
    let mut columns = batch.columns().to_vec();
    columns[at] = column;
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// The rows of lines `lines` of `source` with `step` as text: refused naming `step`, every row placed and hashed.
fn text_steps(source: &Source, lines: &[usize]) -> RecordBatch {
    let rows = batch(&source.rows(lines.iter().copied()));
    let steps: Vec<String> = lines.iter().map(|line| format!("step {line}")).collect();
    replaced(&rows, "step", Arc::new(StringArray::from(steps)))
}

/// Sends `batch` with `metadata` on a stream of its own and waits for the status that ends it.
async fn refused(server: &lane_aa3_support::TestServer, batch: RecordBatch, metadata: &str) -> tonic::Status {
    let mut put: Put = lane_aa3_support::open(&server.address, RUN, 0, batch.schema()).await;
    put.send_meta(batch, metadata).await;
    loop {
        if let Err(status) = put.reply().await {
            return status;
        }
    }
}

fn refused_batches(server: &lane_aa3_support::TestServer) -> Value {
    crate::support::rank_entry(&server.ingest, RUN)["refused_batches"].clone()
}

fn five() -> Source {
    Source::plain((0..5).map(|n| step(n, 0.5)).collect())
}

/// The same refused bytes sent again with their rows in another order are counted once: a batch is counted by the
/// lowest place of its rows. Before the fix it was counted by its first row's place, so the batch sent again with
/// line 1 first began past the furthest refused and was counted again.
#[tokio::test]
async fn a_refused_batch_sent_again_with_its_rows_out_of_order_is_counted_once() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let status = refused(&server, text_steps(&source, &[0, 1]), &source.metadata(0, 2, &[])).await;
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert_eq!(refused_batches(&server), json!(1));
    let status = refused(&server, text_steps(&source, &[1, 0]), &source.metadata(0, 2, &[])).await;
    assert!(status.message().contains("`step`"), "{}", status.message());
    assert_eq!(refused_batches(&server), json!(1));
    // A batch that begins past it is counted.
    refused(&server, text_steps(&source, &[3, 2]), &source.metadata(2, 4, &[])).await;
    assert_eq!(refused_batches(&server), json!(2));
}
