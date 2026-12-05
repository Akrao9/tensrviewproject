//! Lane S2, contract points 5 and 6: a stored part without the hash column is proven by comparing the rows
//! themselves (same columns, same values, a NaN equal to itself), and rows of two layouts that cannot be compared are
//! `unproven`, never a conflict and never replayed; a version 2 sender (no hash or place) keeps working, its receipt
//! recorded as unplaced and its replays judged row by row.

use std::sync::Arc;

use arrow::array::{Float64Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use serde_json::json;

use super::support::*;
use crate::lane_aa3_support;

fn five(loss: f64) -> Source {
    Source::plain((0..5).map(|n| step(n, loss)).collect())
}

#[tokio::test]
async fn a_part_without_hashes_in_the_same_layout_is_compared_row_by_row() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five(0.5);
    // A version 2 sender stores the rows with no hash.
    let mut old = open(&server, false).await;
    old.send_meta(plain_batch(&source.recs), &v2_metadata(0, source.starts[5]))
        .await;
    old.reply().await.unwrap();
    assert!(read_object(dir.path(), ATTEMPT, "part-00000000-00000004.parquet")
        .column_by_name("record_sha256")
        .is_none());
    // A version 3 sender sends them again: the same rows are replayed, a changed one is a conflict.
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 5, 0, 0, 0, 0], "{reply}");
    let mut recs = source.recs.clone();
    recs[3].loss = f64::NAN;
    let changed = Source::plain(recs);
    changed.send(&mut put, 3, 5).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 1, 1, 0, 0, 0], "{reply}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(
        (found[0]["kind"].clone(), found[0]["step"].clone()),
        (json!("conflict"), json!(3))
    );
    assert_eq!(found[0].get("stored_sha256"), None, "the part has no hash: {found:?}");
}

#[tokio::test]
async fn a_nan_stored_without_a_hash_equals_itself() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five(f64::NAN);
    let mut old = open(&server, false).await;
    old.send_meta(plain_batch(&source.recs), &v2_metadata(0, source.starts[5]))
        .await;
    old.reply().await.unwrap();
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 5, 0, 0, 0, 0], "{reply}");
}

/// Protocol 4's layout: `layers_json` in place of protocol 5's typed columns (`record_version` among them).
fn protocol_4(recs: &[Rec]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, true),
        Field::new("run_id", DataType::Utf8, true),
        Field::new("rank", DataType::Int32, true),
        Field::new("attempt", DataType::Int64, true),
        Field::new("step", DataType::Int64, true),
        Field::new("ts", DataType::Float64, true),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("layers_json", DataType::Utf8, true),
    ]));
    let n = recs.len();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1; n])),
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(recs.iter().map(|rec| rec.attempt).collect::<Vec<_>>())),
            Arc::new(Int64Array::from(recs.iter().map(|rec| rec.step).collect::<Vec<_>>())),
            Arc::new(Float64Array::from(
                recs.iter().map(|rec| rec.step as f64).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(recs.iter().map(|rec| rec.loss).collect::<Vec<_>>())),
            Arc::new(StringArray::from(vec!["{}"; n])),
        ],
    )
    .unwrap()
}

/// Rows of protocol 5's layout against a part of protocol 4's cannot be compared: unproven, changed or not, never
/// a conflict or a replay. Each is a finding `unproven` (decided Dec 5, 2026, after the review of lane S2, where they
/// were counted and recorded nowhere), with no stored hash (the part has none), still there after a restart.
#[tokio::test]
async fn a_part_without_hashes_in_the_other_layout_is_unproven_and_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let source = five(0.5);
    let mut recs = source.recs.clone();
    recs[1].loss = 0.7;
    let changed = Source::plain(recs);
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let batch4 = protocol_4(&source.recs);
        let mut old = lane_aa3_support::open(&server.address, RUN, 0, batch4.schema()).await;
        let metadata = json!({"schema_version": 1, "run_id": RUN, "rank": 0, "end_byte_offset": source.starts[5]});
        old.send_meta(batch4, &metadata.to_string()).await;
        old.reply().await.unwrap();
        let mut put = open(&server, true).await;
        source.send(&mut put, 0, 5).await;
        let reply = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), [0, 0, 0, 0, 0, 5], "{reply}");
        changed.send(&mut put, 0, 5).await;
        let reply = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), [0, 0, 0, 0, 0, 5], "{reply}");
    }
    // Five records sent, then one of them with another hash: six findings, each once.
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 6, "{found:?}");
    assert!(found
        .iter()
        .all(|finding| finding["kind"] == json!("unproven") && finding.get("stored_sha256").is_none()));
    assert!(found
        .iter()
        .all(|finding| finding["file"] == json!("part-00000000-00000004.parquet")));
    // After a restart the ledger still names them, and the same replay is judged the same, recorded no second time.
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    changed.send(&mut put, 0, 5).await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [0, 0, 0, 0, 0, 5]);
    assert_eq!(findings(dir.path(), ATTEMPT).len(), 6);
}

/// A version 2 sender against this server, end to end: its batches are stored and acknowledged as before, its
/// receipt is the batch's `[start, end)` under `unplaced`, and its replays are judged by comparing rows.
#[tokio::test]
async fn a_version_2_sender_is_stored_with_an_unplaced_receipt_and_its_replays_compared_row_by_row() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..10).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, false).await;
    for (from, to) in [(0, 5), (5, 10)] {
        put.send_meta(
            plain_batch(&source.recs[from..to]),
            &v2_metadata(source.starts[from], source.starts[to]),
        )
        .await;
        let reply = put.reply().await.unwrap();
        assert_eq!(reply["end_byte_offset"], json!(source.starts[to]), "{reply}");
        assert_eq!(verdicts(&reply), [5, 0, 0, 0, 0, 0], "{reply}");
    }
    let entries = ledger_entries(dir.path(), ATTEMPT);
    let unplaced: Vec<serde_json::Value> = entries
        .iter()
        .flat_map(|entry| entry["unplaced"].as_array().cloned().unwrap_or_default())
        .collect();
    assert_eq!(
        unplaced,
        vec![
            json!([0, source.starts[5]]),
            json!([source.starts[5], source.starts[10]])
        ]
    );
    assert!(
        entries.iter().all(|entry| entry["receipts"] == json!({})),
        "{entries:?}"
    );
    // Sent again from byte 0 in one batch: replayed, row by row; one changed value is a conflict.
    let mut recs = source.recs.clone();
    recs[7].loss = 0.25;
    put.send_meta(plain_batch(&recs), &v2_metadata(0, source.starts[10]))
        .await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 9, 1, 0, 0, 0], "{reply}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!((found[0]["step"].clone(), found[0].get("place")), (json!(7), None));
}
