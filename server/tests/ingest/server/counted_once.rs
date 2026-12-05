//! Lane S2, the counts of an acknowledgement (decided Dec 5, 2026): a batch whose part's write fails after the batch
//! was taken is not acknowledged; its rows stay in the buffer and are stored by a later flush, and the batch sent
//! again on a new stream is judged against them. Each record is counted once: never stored for the first stream and
//! replayed for the second.

use std::sync::atomic::Ordering;

use super::*;

#[tokio::test]
async fn rows_whose_flush_failed_and_were_sent_again_are_counted_once() {
    let store = TestStore::new();
    let server = start_on(
        store.clone(),
        IngestConfig {
            flush_steps: 1,
            ..manual()
        },
        None,
    )
    .await;
    // The part's write fails once, and nothing of it is stored.
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    let reply = match tokio::time::timeout(Duration::from_secs(20), put.acks.next())
        .await
        .expect("a reply")
    {
        Some(Ok(result)) => serde_json::from_slice::<serde_json::Value>(&result.app_metadata).unwrap(),
        other => panic!("{other:?}"),
    };
    assert_eq!(reply["end_byte_offset"], 5, "{reply}");
    let counted: u64 = ["stored", "replayed", "conflict", "gap", "late", "unproven", "dropped"]
        .iter()
        .map(|kind| reply["verdicts"][kind].as_u64().unwrap())
        .sum();
    assert_eq!(counted, 5, "five records, each counted once: {reply}");
}
