//! Lane S2, contract point 8: what a flush does when the store already holds another object under its part's or
//! scalars object's name (`CreateRefused::Differs`, until lane S2 a sealed buffer tried again for ever, as the review
//! of lane S1 found), and when another writer owns the attempt's ledger (`Appended::LostRace`).

use std::sync::Arc;

use object_store::local::LocalFileSystem;
use serde_json::json;
use tensorquill_server::ledger::{Additions, Ledger, Writer};
use tensorquill_server::storage::Storage;

use super::support::*;
use crate::lane_aa3_support;

/// Writes `rows` as the object `name` of the attempt, behind the server's back.
fn plant(root: &std::path::Path, name: &str, rows: &[Row]) {
    let dir = attempt_dir(root, ATTEMPT);
    std::fs::create_dir_all(&dir).unwrap();
    let file = std::fs::File::create(dir.join(name)).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema(true), None).unwrap();
    writer.write(&batch(rows)).unwrap();
    writer.close().unwrap();
}

/// A part met under its name that holds other rows makes every buffered row a conflict, recorded in the ledger
/// with the stored row's hash and the object's name; the rows are let go and their offset acknowledged with the
/// conflicts counted, and the stored object is left as it was. Nothing is tried again.
#[tokio::test]
async fn a_part_met_under_its_name_with_other_rows_makes_conflicts_and_is_not_tried_again() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let other = Source::plain((0..5).map(|n| step(n, 0.9)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    // The rows are held: the server has read the attempt's watermark (none) and opened its ledger.
    while server.ingest.held(RUN, 0).is_none() {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    plant(dir.path(), "part-00000000-00000004.parquet", &other.rows(0..5));
    let before = std::fs::read(attempt_dir(dir.path(), ATTEMPT).join("part-00000000-00000004.parquet")).unwrap();
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [0, 0, 5, 0, 0, 0], "{replies:?}");
    assert_eq!(replies.last().unwrap()["end_byte_offset"], json!(source.starts[5]));
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 5, "{found:?}");
    let place = source.place(1);
    assert_eq!(
        found[1],
        json!({
            "kind": "conflict", "source_id": source.source_id(), "place": [place.start, place.end, 0],
            "attempt": ATTEMPT, "step": 1, "sent_sha256": tensorquill_server::proof::hex(&source.hash(1)),
            "stored_sha256": tensorquill_server::proof::hex(&other.hash(1)), "file": "part-00000000-00000004.parquet",
        })
    );
    assert_eq!(
        std::fs::read(attempt_dir(dir.path(), ATTEMPT).join("part-00000000-00000004.parquet")).unwrap(),
        before
    );
    // Nothing is held: the shutdown has nothing to write, where the sealed buffer of before failed it.
    assert!(server.ingest.held(RUN, 0).is_none());
    server.ingest.shutdown().await.unwrap();
    assert_eq!(server.ingest.buffered_bytes(), 0);
}

#[tokio::test]
async fn a_scalars_object_met_under_its_name_with_other_rows_makes_conflicts_on_their_seq() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    // A step row first, so that the batch is held (a batch of scalar rows alone is stored at once).
    let source = Source::plain(
        [step(0, 0.5)]
            .into_iter()
            .chain((0..3).map(|n| scalar(n, 10, 0.5)))
            .collect(),
    );
    let other = Source::plain(
        [step(0, 0.5)]
            .into_iter()
            .chain((0..3).map(|n| scalar(n, 10, 0.9)))
            .collect(),
    );
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 4).await;
    while server.ingest.held(RUN, 0).is_none() {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    plant(dir.path(), "scalars-00000000-00000002.parquet", &other.rows(1..4));
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [1, 0, 3, 0, 0, 0], "{replies:?}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 3, "{found:?}");
    assert!(found
        .iter()
        .all(|finding| finding["kind"] == json!("conflict") && finding.get("step").is_none()));
    assert_eq!(found[2]["seq"], json!(2));
    server.ingest.shutdown().await.unwrap();
}

/// Another writer's entry under the ledger's next number: nothing is acknowledged for the rank, the stream ends
/// with UNAVAILABLE naming that writer, and no entry of this server's is written after it, then or at the next batch.
#[tokio::test]
async fn a_ledger_entry_of_another_writer_stops_the_acknowledgements_and_says_whose() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..15).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(reply["ledger"], json!(1), "{reply}");
    // Another server, on the same store, writes entry 2 of the attempt's ledger.
    let storage = Storage::new(
        Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap()),
        "".into(),
    );
    let store_id = storage.store_id().await.unwrap();
    let other = Writer::new("0123456789abcdef0123456789abcdef", store_id);
    let mut ledger = Ledger::open(&storage, RUN, 0, ATTEMPT, other, None).await.unwrap();
    ledger.append(Additions::default()).await.unwrap();
    assert_eq!(ledger_entries(dir.path(), ATTEMPT).len(), 2);
    source.send(&mut put, 5, 10).await;
    let refused = put.reply().await.expect_err("nothing is acknowledged");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert!(
        refused.message().contains("another server writes the ledger"),
        "{}",
        refused.message()
    );
    assert!(
        refused.message().contains("0123456789abcdef0123456789abcdef"),
        "{}",
        refused.message()
    );
    // The next stream meets the same answer at once, and no entry is written.
    let mut put = open(&server, true).await;
    source.send(&mut put, 10, 15).await;
    let refused = put.reply().await.expect_err("nothing is acknowledged");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(ledger_entries(dir.path(), ATTEMPT).len(), 2);
}

/// Rows sent again while their twins wait in the buffer are held with them: when the part's create then meets
/// other rows under its name (`Differs`), they are judged against the object found there, never counted replayed
/// against rows that are not stored, and receipt nothing (from the review of lane S2, where they were counted
/// replayed and receipted). Here the object holds every key with other values: ten conflicts, the five buffered and
/// the five sent again.
#[tokio::test]
async fn a_replay_of_buffered_rows_that_end_in_differs_is_judged_against_the_object_found() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let other = Source::plain((0..5).map(|n| step(n, 0.9)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    while server.ingest.held(RUN, 0).is_none() {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    source.send(&mut put, 0, 5).await;
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    plant(dir.path(), "part-00000000-00000004.parquet", &other.rows(0..5));
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [0, 0, 10, 0, 0, 0], "{replies:?}");
    let receipts: Vec<serde_json::Value> = ledger_entries(dir.path(), ATTEMPT)
        .iter()
        .map(|entry| entry["receipts"].clone())
        .filter(|receipts| receipts != &json!({}))
        .collect();
    assert!(receipts.is_empty(), "{receipts:?}");
}

/// On `Differs` not every buffered row is a conflict: a row the object found holds with the same hash and place is
/// stored there (replayed, receipted), one it holds with another is a conflict, and a key it does not hold is late
/// (not stored, never receipted).
#[tokio::test]
async fn on_differs_each_buffered_row_is_judged_against_the_object_found() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let other = Source::plain((0..5).map(|n| step(n, 0.9)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    while server.ingest.held(RUN, 0).is_none() {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    // The object holds step 0 as sent, step 1 with another value, and no step 2 to 4.
    plant(
        dir.path(),
        "part-00000000-00000004.parquet",
        &[source.row(0), other.row(1)],
    );
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [0, 1, 1, 0, 3, 0], "{replies:?}");
    let found = findings(dir.path(), ATTEMPT);
    let kinds: Vec<(serde_json::Value, serde_json::Value)> = found
        .iter()
        .map(|finding| (finding["kind"].clone(), finding["step"].clone()))
        .collect();
    assert_eq!(
        kinds,
        vec![
            (json!("conflict"), json!(1)),
            (json!("late"), json!(2)),
            (json!("late"), json!(3)),
            (json!("late"), json!(4))
        ]
    );
    let place = source.place(0);
    let entries = ledger_entries(dir.path(), ATTEMPT);
    assert_eq!(
        entries.last().unwrap()["receipts"][source.source_id()],
        json!([[place.start, place.end]])
    );
}

/// An object met under the part's name that cannot be read as a part (not Parquet) is `Differs` (lane S1): its keys
/// cannot be compared, so every buffered row is unproven, recorded naming the object, and acknowledged; nothing is
/// tried again, and the shutdown has nothing left to write.
#[tokio::test]
async fn an_unreadable_object_under_the_part_s_name_makes_unproven_rows_and_no_retry() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    while server.ingest.held(RUN, 0).is_none() {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    std::fs::create_dir_all(attempt_dir(dir.path(), ATTEMPT)).unwrap();
    std::fs::write(
        attempt_dir(dir.path(), ATTEMPT).join("part-00000000-00000004.parquet"),
        b"not parquet",
    )
    .unwrap();
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [0, 0, 0, 0, 0, 5], "{replies:?}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 5, "{found:?}");
    assert!(found
        .iter()
        .all(|finding| finding["kind"] == json!("unproven")
            && finding["file"] == json!("part-00000000-00000004.parquet")));
    server.ingest.shutdown().await.unwrap();
}
