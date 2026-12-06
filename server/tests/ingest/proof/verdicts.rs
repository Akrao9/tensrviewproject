//! Lane S2: the verdict on a record sent again, on its key (contract point 4), counted in the acknowledgement and
//! recorded in the attempt's ledger, for rows already in parts, rows still in the buffer, after a restart of the
//! server, and for scalar-only rows. Before lane S2 a row at or below the stored watermark was dropped with no
//! comparison and its batch acknowledged: a replay with a changed value, or with a record missing, was success.

use serde_json::{json, Value};

use super::support::*;
use crate::lane_aa3_support;

fn source(n: i64) -> Source {
    Source::plain((0..n).map(|n| step(n, 0.5)).collect())
}

/// `source` with step `changed`'s value changed, its line as long as before (the places stay).
fn changed(source: &Source, changed: usize) -> Source {
    let mut recs = source.recs.clone();
    recs[changed].loss = 0.7;
    let other = Source::plain(recs);
    assert_eq!(other.starts, source.starts);
    other
}

async fn sent(put: &mut Put, source: &Source, from: usize, to: usize) -> Value {
    source.send(put, from, to).await;
    put.reply().await.expect("an acknowledgement")
}

use crate::lane_aa3_support::Put;

#[tokio::test]
async fn the_acknowledgement_carries_the_verdicts_and_the_entry_that_holds_the_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = source(5);
    let mut put = open(&server, true).await;
    let reply = sent(&mut put, &source, 0, 5).await;
    assert_eq!(verdicts(&reply), [5, 0, 0, 0, 0, 0], "{reply}");
    let entries = ledger_entries(dir.path(), ATTEMPT);
    let n = reply["ledger"]
        .as_u64()
        .unwrap_or_else(|| panic!("no ledger in {reply}"));
    assert_eq!(entries.last().unwrap()["n"], json!(n));
    let files: Vec<Value> = entries
        .iter()
        .flat_map(|entry| entry["files"].as_array().cloned().unwrap())
        .collect();
    assert_eq!(files.len(), 1, "{entries:?}");
    assert_eq!(files[0]["key"], json!("part-00000000-00000004.parquet"));
    assert_eq!(files[0]["hashed"], json!(true));
    assert_eq!(
        entries.last().unwrap()["receipts"][source.source_id()],
        json!([[0, source.starts[5]]]),
        "{entries:?}"
    );
}

#[tokio::test]
async fn a_range_sent_again_with_one_changed_value_is_a_conflict_recorded_and_judged_alike_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let source = source(5);
    let other = changed(&source, 2);
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        sent(&mut put, &source, 0, 5).await;
        let reply = sent(&mut put, &other, 0, 5).await;
        assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "{reply}");
        assert_eq!(
            reply["end_byte_offset"],
            json!(source.starts[5]),
            "the stream goes on: {reply}"
        );
        // The stream goes on after a conflict.
        let reply = sent(&mut put, &source, 0, 5).await;
        assert_eq!(verdicts(&reply), [0, 5, 0, 0, 0, 0], "{reply}");
    }
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    let place = source.place(2);
    assert_eq!(
        found[0],
        json!({
            "kind": "conflict", "source_id": source.source_id(), "place": [place.start, place.end, 0],
            "attempt": ATTEMPT, "step": 2, "sent_sha256": tensorquill_server::proof::hex(&other.hash(2)),
            "stored_sha256": tensorquill_server::proof::hex(&source.hash(2)), "file": "part-00000000-00000004.parquet",
        })
    );
    // A restart reads the ledger and the parts again: the same replay is judged the same, and the finding is not
    // recorded twice.
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    let reply = sent(&mut put, &other, 0, 5).await;
    assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "{reply}");
    assert_eq!(findings(dir.path(), ATTEMPT).len(), 1);
    assert_eq!(stored_values(dir.path()), vec![0.5; 5], "nothing stored was replaced");
}

/// The `grad_norm` of every stored step row, in step order.
fn stored_values(root: &std::path::Path) -> Vec<f64> {
    use arrow::array::{Float64Array, Int64Array};
    let mut rows: Vec<(i64, f64)> = Vec::new();
    for name in objects(root, ATTEMPT).iter().filter(|name| name.starts_with("part-")) {
        let part = read_object(root, ATTEMPT, name);
        let steps = part
            .column_by_name("step")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .clone();
        let values = part
            .column_by_name("grad_norm")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .clone();
        rows.extend(steps.values().iter().copied().zip(values.values().iter().copied()));
    }
    rows.sort_by_key(|row| row.0);
    rows.into_iter().map(|row| row.1).collect()
}

#[tokio::test]
async fn the_same_records_in_batches_of_another_size_are_all_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = source(10);
    let mut put = open(&server, true).await;
    sent(&mut put, &source, 0, 5).await;
    sent(&mut put, &source, 5, 10).await;
    let mut total = [0u64; 6];
    for (from, to) in [(0, 3), (3, 6), (6, 10)] {
        let reply = sent(&mut put, &source, from, to).await;
        for (sum, count) in total.iter_mut().zip(verdicts(&reply)) {
            *sum += count;
        }
    }
    assert_eq!(total, [0, 10, 0, 0, 0, 0]);
    assert!(findings(dir.path(), ATTEMPT).is_empty());
}

#[tokio::test]
async fn a_replay_with_a_record_left_out_does_not_call_it_replayed_and_the_record_sent_later_is_late() {
    let dir = tempfile::tempdir().unwrap();
    let source = source(5);
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        // Line 2 is left out of the first send (skipped), so steps 0, 1, 3 and 4 are stored.
        put.send_meta(batch(&source.rows([0, 1, 3, 4])), &source.metadata(0, 5, &[2]))
            .await;
        let reply = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), [4, 0, 0, 0, 0, 0], "{reply}");
        // The same range again, line 2 still left out: four replayed, not five.
        put.send_meta(batch(&source.rows([0, 1, 3, 4])), &source.metadata(0, 5, &[2]))
            .await;
        let reply = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), [0, 4, 0, 0, 0, 0], "{reply}");
        // Line 2 sent later: below the watermark, not stored, outside every receipt.
        let reply = sent(&mut put, &source, 2, 3).await;
        assert_eq!(verdicts(&reply), [0, 0, 0, 0, 1, 0], "{reply}");
    }
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0]["kind"], json!("late"));
    assert_eq!(found[0]["step"], json!(2));
    // After a restart the same record is late again, never a gap: a late row makes no receipt.
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    let reply = sent(&mut put, &source, 2, 3).await;
    assert_eq!(verdicts(&reply), [0, 0, 0, 0, 1, 0], "{reply}");
    assert_eq!(findings(dir.path(), ATTEMPT).len(), 1);
}

#[tokio::test]
async fn rows_still_in_the_buffer_are_compared_in_the_buffer() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = source(5);
    let other = changed(&source, 2);
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    other.send(&mut put, 0, 5).await;
    source.send(&mut put, 0, 3).await;
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [5, 7, 1, 0, 0, 0], "{replies:?}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(
        (found[0]["kind"].clone(), found[0]["step"].clone()),
        (json!("conflict"), json!(2))
    );
    // Judged against the buffer, the conflict is recorded once the buffered rows are stored, naming their part.
    assert_eq!(found[0]["file"], json!("part-00000000-00000004.parquet"), "{found:?}");
}

#[tokio::test]
async fn a_record_whose_part_was_lost_is_a_gap_inside_its_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let source = source(15);
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        for (from, to) in [(0, 5), (5, 10), (10, 15)] {
            sent(&mut put, &source, from, to).await;
        }
    }
    // The middle part is deleted behind the server's back; a restarted server finds its receipt in the ledger.
    std::fs::remove_file(attempt_dir(dir.path(), ATTEMPT).join("part-00000005-00000009.parquet")).unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    let reply = sent(&mut put, &source, 5, 10).await;
    assert_eq!(verdicts(&reply), [0, 0, 0, 5, 0, 0], "{reply}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 5, "{found:?}");
    assert!(found.iter().all(|finding| finding["kind"] == json!("gap")), "{found:?}");
    // The parts that are there are still replayed.
    let reply = sent(&mut put, &source, 0, 5).await;
    assert_eq!(verdicts(&reply), [0, 5, 0, 0, 0, 0], "{reply}");
}

#[tokio::test]
async fn scalar_rows_are_judged_on_their_seq() {
    let dir = tempfile::tempdir().unwrap();
    let source = Source::plain((0..5).map(|n| scalar(n, 100 + n, 0.5)).collect());
    let other = changed(&source, 3);
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        let reply = sent(&mut put, &source, 0, 5).await;
        assert_eq!(verdicts(&reply), [5, 0, 0, 0, 0, 0], "{reply}");
        assert_eq!(
            objects(dir.path(), ATTEMPT),
            vec!["scalars-00000000-00000004.parquet".to_string()]
        );
        let reply = sent(&mut put, &other, 0, 5).await;
        assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "{reply}");
    }
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!((found[0]["seq"].clone(), found[0].get("step")), (json!(3), None));
    assert_eq!(found[0]["file"], json!("scalars-00000000-00000004.parquet"));
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    let reply = sent(&mut put, &other, 0, 5).await;
    assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "{reply}");
}

/// A gzip member taken in part (lines 0 and 2 sent, line 1 skipped) is receipted line by line, not whole: line 1
/// sent later, never stored, is late, not a gap; once every line of a member is received its receipt is the
/// member's range. From the review of lane S2, where the member's whole range was receipted.
#[tokio::test]
async fn a_skipped_line_of_a_gzip_member_sent_later_is_late_not_a_gap() {
    use tensorquill_server::proof::Place;
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = source(3);
    let source_id = source.source_id();
    let member = |line: i32| Place {
        start: 0,
        end: 50,
        line,
        lines: 3,
    };
    let row = |i: usize| Row {
        rec: source.recs[i].clone(),
        hash: Some(source.hash(i)),
        place: Some(member(i as i32)),
    };
    let mut put = open(&server, true).await;
    put.send_meta(
        batch(&[row(0), row(2)]),
        &v3_metadata(0, 50, &source_id, json!([[0, 50, 1]])),
    )
    .await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [2, 0, 0, 0, 0, 0]);
    let entries = ledger_entries(dir.path(), ATTEMPT);
    assert_eq!(
        entries.last().unwrap()["receipt_lines"][&source_id],
        json!([[0, 50, 0], [0, 50, 2]])
    );
    assert_eq!(entries.last().unwrap()["receipts"], json!({}));
    put.send_meta(
        batch(&[row(1)]),
        &v3_metadata(0, 50, &source_id, json!([[0, 50, 0], [0, 50, 2]])),
    )
    .await;
    let reply = put.reply().await.unwrap();
    assert_eq!(
        verdicts(&reply),
        [0, 0, 0, 0, 1, 0],
        "a record never taken is late: {reply}"
    );
    // Lines 0 and 2 sent again: replayed, and the member's receipt stays by line, line 1 never received.
    put.send_meta(
        batch(&[row(0), row(2)]),
        &v3_metadata(0, 50, &source_id, json!([[0, 50, 1]])),
    )
    .await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [0, 2, 0, 0, 0, 0]);
}

/// The limit of a replay on the Flight route, decided on Dec 5, 2026 (`proof::Verdict`) and lifted by lane S3 the same
/// day. The server has no line to hash there, and until lane S3 a row sent again with the stored hash and place was
/// judged on them alone: one with another value read replayed, which proved only that the sender claimed the same
/// line. This test held that limit so that it was seen (from the review of lane S2), asserting five replayed. Since
/// lane S3 the values of every replay are compared with the row stored, the hash and place first: the row with its
/// value changed is a conflict (`replay_values.rs` holds it at each place a replay is judged). The folder route
/// hashes the line itself (`folder_replay.rs`).
#[tokio::test]
async fn a_row_sent_again_with_the_stored_hash_and_another_value_is_a_conflict_on_the_flight_route() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = source(5);
    let mut put = open(&server, true).await;
    sent(&mut put, &source, 0, 5).await;
    let mut rows = source.rows(0..5);
    rows[2].rec.loss = 0.9; // the value changed, the hash and place as stored
    put.send_meta(batch(&rows), &source.metadata(0, 5, &[])).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "{reply}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0]["sent_sha256"], found[0]["stored_sha256"], "{found:?}");
}
