//! Lane S2, contract point 8 with lane S1's rule that the ledger lists a file once (the coordinator's note of Dec 5,
//! 2026): a part whose create landed but whose reply was lost is created again under its name, meets itself
//! (`Outcome::Same`), and is then listed in the ledger exactly once, neither twice nor never. The flush knows it
//! was not listed the first time because the ledger's state and the entries pending do not name it; then the
//! attempt's unlisted objects (`Ledger::orphans`) are listed.

use std::sync::atomic::Ordering;

use futures::TryStreamExt;
use object_store::ObjectStoreExt;

use super::*;

/// Every file every ledger entry of rank 0 lists, by name, with repeats.
async fn listed(store: &Arc<TestStore>) -> Vec<String> {
    let entries: Vec<object_store::ObjectMeta> = store.inner.list(None).try_collect().await.unwrap();
    let mut names: Vec<String> = Vec::new();
    let mut paths: Vec<_> = entries
        .into_iter()
        .map(|meta| meta.location)
        .filter(|location| location.as_ref().contains("/ledger/"))
        .collect();
    paths.sort();
    for path in paths {
        let bytes = store.inner.get(&path).await.unwrap().bytes().await.unwrap();
        let entry: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        for file in entry["files"].as_array().cloned().unwrap_or_default() {
            names.push(file["key"].as_str().unwrap().to_string());
        }
    }
    names
}

#[tokio::test]
async fn a_part_created_again_after_a_lost_reply_is_listed_in_the_ledger_once() {
    let store = TestStore::new();
    let config = IngestConfig {
        flush_steps: 1,
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    // The part's write lands and its reply is lost.
    store.knobs.commit_failed_puts.store(true, Ordering::SeqCst);
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    assert!(
        listed(&store).await.is_empty(),
        "nothing is listed before the part is known to be stored"
    );
    // Sent again: the held rows are written again under their name, which holds them (Same).
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.ack().await, Ok(5));
    assert_eq!(listed(&store).await, vec!["part-00000000-00000004.parquet".to_string()]);
    // And once more, from byte 0: replayed, listed no second time.
    put.at = 0;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.ack().await, Ok(5));
    put.send(batch(0, 5..8), 8).await;
    assert_eq!(put.ack().await, Ok(8));
    assert_eq!(
        listed(&store).await,
        vec![
            "part-00000000-00000004.parquet".to_string(),
            "part-00000005-00000007.parquet".to_string()
        ]
    );
}
