//! Lane S2, contract points 5 and 6: a stored part without the hash column (a part the ledger adopted, written by
//! no sender of today) is proven by comparing the rows themselves (same columns, same values, a NaN equal to itself).
//! (Rows that cannot be compared are `unproven`: `replay_values_honest.rs` and `round3.rs` hold it. Until Dec 6,
//! 2026 this file held it with a part of protocol 4's layout, which the server no longer takes. Until Dec 6, 2026 the
//! part was written by a sender of metadata version 2, which the server no longer takes, and a third test held that
//! sender's `unplaced` receipt; the part is now planted before the rank's first stream.)

use serde_json::json;

use super::review2::plant;
use super::support::*;
use crate::lane_aa3_support;

fn five(loss: f64) -> Source {
    Source::plain((0..5).map(|n| step(n, loss)).collect())
}

#[tokio::test]
async fn a_part_without_hashes_in_the_same_layout_is_compared_row_by_row() {
    let dir = tempfile::tempdir().unwrap();
    let source = five(0.5);
    // A part of the rows with no hash, there before the server takes the rank up.
    plant(dir.path(), "part-00000000-00000004.parquet", &plain_batch(&source.recs));
    let server = lane_aa3_support::start(dir.path()).await;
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
    let source = five(f64::NAN);
    plant(dir.path(), "part-00000000-00000004.parquet", &plain_batch(&source.recs));
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 5, 0, 0, 0, 0], "{reply}");
}
