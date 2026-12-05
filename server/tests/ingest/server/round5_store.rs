//! Lane S2, round 5 (Dec 5, 2026, after the review of round 4), against a store double: a folder's listing that
//! misses an object the attempt's ledger names is never the ground for a gap or a late row, and is not kept. The
//! object is asked for by name (HEAD): found, the listing was wrong and the object is used; not found, the row is a
//! gap or late as before; any other failure is UNAVAILABLE.

use std::sync::atomic::Ordering;

use serde_json::json;

use super::*;

async fn reply(put: &mut Put) -> serde_json::Value {
    match tokio::time::timeout(Duration::from_secs(20), put.acks.next())
        .await
        .expect("a reply")
    {
        Some(Ok(result)) => serde_json::from_slice::<serde_json::Value>(&result.app_metadata).unwrap(),
        other => panic!("{other:?}"),
    }
}

/// Rows stored by one server; another takes the rank up while the folder's listings leave the parts out (as
/// LocalFileSystem's does for objects it cannot stat). A replay of the stored rows is judged against the part the
/// ledger names, found by name: replayed, not late.
#[tokio::test]
async fn a_listing_that_misses_an_object_the_ledger_names_reads_that_object() {
    let store = TestStore::new();
    let config = || IngestConfig {
        flush_steps: 1,
        ..manual()
    };
    {
        let server = start_on(store.clone(), config(), None).await;
        let mut put = open(&server, 0).await;
        put.send(batch(0, 0..5), 5).await;
        assert_eq!(put.ack().await, Ok(5));
    }
    store.knobs.short_listings.store(true, Ordering::SeqCst);
    let server = start_on(store.clone(), config(), None).await;
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    let told = reply(&mut put).await;
    assert_eq!(told["verdicts"]["replayed"], json!(5), "{told}");
    assert_eq!(told["verdicts"]["late"], json!(0), "{told}");
}

/// The same past a checkpoint: 300 parts of one row each, so the ledger's newest checkpoint and the deltas after it
/// no longer name the first part (the ledger's window). Another server takes the rank up while listings leave every
/// part out; a replay of step 0, in the first part, is judged against it, found by name through every checkpoint.
#[tokio::test]
async fn a_listing_that_misses_an_object_only_an_older_checkpoint_names_reads_that_object() {
    let store = TestStore::new();
    let config = || IngestConfig {
        flush_steps: 1,
        ..manual()
    };
    {
        let server = start_on(store.clone(), config(), None).await;
        let mut put = open(&server, 0).await;
        for step in 0..300 {
            put.send(batch(0, step..step + 1), step + 1).await;
            assert_eq!(put.ack().await, Ok(step + 1));
        }
    }
    store.knobs.short_listings.store(true, Ordering::SeqCst);
    let server = start_on(store.clone(), config(), None).await;
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..1), 1).await;
    let told = reply(&mut put).await;
    assert_eq!(told["verdicts"]["replayed"], json!(1), "{told}");
}
