//! A version 3 batch's bytes are offsets of its source file, never negative (from the review of Dec 6, 2026 of the
//! server taking batch metadata version 3 alone): the removed `source_base` check was the only lower bound on
//! `start_byte_offset`, and rows placed at bytes -10000 to -9763 were stored with a ledger receipt over them. A
//! negative `start_byte_offset` and an end below the start are refused with `INVALID_ARGUMENT` naming the key, and
//! nothing of the batch is stored or acknowledged. Every end up to `i64::MAX` is an offset a file can have (a file's
//! offset is a signed 64-bit `off_t`), and is taken: no arithmetic of the server's is done on an offset.

use serde_json::{json, Value};
use tensorquill_server::proof::Place;

use super::support::*;
use crate::lane_aa3_support::{self, Put};

/// The replies to a refused batch, then the status that ends its stream.
async fn refused(put: &mut Put) -> (Vec<Value>, tonic::Status) {
    let mut said = Vec::new();
    loop {
        match put.reply().await {
            Ok(reply) => said.push(reply),
            Err(status) => return (said, status),
        }
    }
}

/// The rows of every line of `source`, their places moved `by` bytes.
fn moved(source: &Source, by: i64) -> Vec<Row> {
    source
        .rows(0..source.recs.len())
        .into_iter()
        .map(|mut row| {
            let place = row.place.unwrap();
            row.place = Some(Place {
                start: place.start + by,
                end: place.end + by,
                ..place
            });
            row
        })
        .collect()
}

fn five() -> Source {
    Source::plain((0..5).map(|n| step(n, 0.5)).collect())
}

/// Rows placed at negative bytes, tiling them exactly, are refused naming `start_byte_offset`; nothing is stored, no
/// ledger entry is written and nothing is acknowledged. Before the fix they were stored with the receipt
/// `[-10000, -9763]` (the review's reproduction).
#[tokio::test]
async fn rows_placed_at_negative_bytes_are_refused_naming_start_byte_offset_and_nothing_is_stored() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let (start, end) = (-10_000, -10_000 + source.starts[5]);
    let mut put = open(&server, true).await;
    put.send_meta(
        batch(&moved(&source, -10_000)),
        &v3_metadata(start, end, &source.source_id(), json!([])),
    )
    .await;
    let (said, status) = refused(&mut put).await;
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(status.message().contains("start_byte_offset"), "{}", status.message());
    assert!(status.message().contains("negative"), "{}", status.message());
    assert!(
        said.iter().all(|reply| reply["end_byte_offset"] == json!(0)),
        "{said:?}"
    );
    assert!(objects(dir.path(), ATTEMPT).is_empty());
    assert!(ledger_entries(dir.path(), ATTEMPT).is_empty());
}

/// An empty batch from `i64::MIN` to `i64::MAX`, skipped whole, is refused (before the fix it stored a receipt over
/// the whole range and was acknowledged at `i64::MAX`); so is an empty batch at -5 that claims no bytes.
#[tokio::test]
async fn an_empty_batch_from_a_negative_start_is_refused_and_nothing_is_acknowledged() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    for (start, end) in [(i64::MIN, i64::MAX), (-5, -5)] {
        let mut put = open(&server, true).await;
        let skipped = if start < end { json!([[start, end]]) } else { json!([]) };
        push_empty(&mut put, &v3_metadata(start, end, &source.source_id(), skipped));
        let (said, status) = refused(&mut put).await;
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{start} {status:?}");
        assert!(status.message().contains("start_byte_offset"), "{}", status.message());
        assert!(
            said.iter().all(|reply| reply["end_byte_offset"] == json!(0)),
            "{said:?}"
        );
    }
    assert!(ledger_entries(dir.path(), ATTEMPT).is_empty());
}

/// An end below the start is refused naming `end_byte_offset` (before the fix it was refused by the tiling check,
/// naming `source_start`).
#[tokio::test]
async fn an_end_below_the_start_is_refused_naming_end_byte_offset() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let mut put = open(&server, true).await;
    push_empty(&mut put, &v3_metadata(100, 50, &source.source_id(), json!([])));
    let (said, status) = refused(&mut put).await;
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(status.message().contains("end_byte_offset 50"), "{}", status.message());
    let refusal = said
        .iter()
        .find(|reply| reply.get("refused").is_some())
        .expect("a refusal");
    assert_eq!(refusal["refused"]["column"], json!("end_byte_offset"), "{refusal}");
}

/// Rows that end at `i64::MAX` are stored, acknowledged at `i64::MAX` and their receipt written; after a restart the
/// same batch is replayed whole. No offset overflows.
#[tokio::test]
async fn rows_that_end_at_the_largest_offset_are_stored_acknowledged_and_replayed_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let source = five();
    let by = i64::MAX - source.starts[5];
    let metadata = v3_metadata(by, i64::MAX, &source.source_id(), json!([]));
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        put.send_meta(batch(&moved(&source, by)), &metadata).await;
        let reply = put.reply().await.expect("an acknowledgement");
        assert_eq!(reply["end_byte_offset"], json!(i64::MAX), "{reply}");
        assert_eq!(verdicts(&reply), [5, 0, 0, 0, 0, 0], "{reply}");
    }
    let receipts: Vec<Value> = ledger_entries(dir.path(), ATTEMPT)
        .iter()
        .filter_map(|entry| entry["receipts"].get(source.source_id()).cloned())
        .collect();
    assert_eq!(receipts, vec![json!([[by, i64::MAX]])]);
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    put.send_meta(batch(&moved(&source, by)), &metadata).await;
    let reply = put.reply().await.expect("an acknowledgement");
    assert_eq!(reply["end_byte_offset"], json!(i64::MAX), "{reply}");
    assert_eq!(verdicts(&reply), [0, 5, 0, 0, 0, 0], "{reply}");
    assert!(findings(dir.path(), ATTEMPT).is_empty());
}
