//! Lane S2, the coordinator's decisions after the second review (Dec 5, 2026), against a store double: a failure to
//! fetch a stored object (the store down) is UNAVAILABLE and tried again, where an object fetched and not readable
//! makes its rows unproven; and the message a stream reads ahead of a batch being taken is charged to the quota, so
//! with the quota full nothing is read ahead, while a keep-alive of another stream of the rank is still answered.

use std::sync::atomic::Ordering;

use serde_json::json;

use super::*;

#[tokio::test]
async fn a_stored_object_that_cannot_be_fetched_is_unavailable_and_tried_again() {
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
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.ack().await, Ok(5));
    // The store down: the replay's stored twin cannot be fetched.
    store.knobs.fail_gets.store(true, Ordering::SeqCst);
    put.at = 0;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    // Back up: the same lines are judged, replayed by their rows.
    store.knobs.fail_gets.store(false, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    let reply = match tokio::time::timeout(Duration::from_secs(20), put.acks.next())
        .await
        .expect("a reply")
    {
        Some(Ok(result)) => serde_json::from_slice::<serde_json::Value>(&result.app_metadata).unwrap(),
        other => panic!("{other:?}"),
    };
    assert_eq!(reply["verdicts"]["replayed"], json!(5), "{reply}");
}

#[tokio::test]
async fn the_message_read_ahead_is_charged_to_the_quota_and_a_keepalive_of_another_stream_is_answered() {
    let store = TestStore::new();
    let server = start_on(
        store.clone(),
        IngestConfig {
            flush_steps: 1,
            quota_bytes: 1,
            ..manual()
        },
        None,
    )
    .await;
    store.knobs.hold_parts.store(true, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    until("the part's write to wait", || {
        store.knobs.held_parts.load(Ordering::SeqCst) >= 1
    })
    .await;
    put.send(batch(0, 5..10), 10).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    // The quota holds the batch being stored: nothing more is read on that stream (the schema message and the batch).
    assert_eq!(server.ingest.messages_received(), 2);
    // Another stream of the rank: its keep-alive is answered at once.
    let mut other = open(&server, 0).await;
    let empty = proved(&RecordBatch::new_empty(schema()), 0, 0);
    for mut message in arrow_flight::utils::batches_to_flight_data(&empty.schema(), [&empty])
        .unwrap()
        .into_iter()
        .skip(1)
    {
        message.app_metadata =
            format!("{{\"schema_version\":3,\"run_id\":\"{RUN}\",\"rank\":0,\"end_byte_offset\":0,\"keepalive\":3}}")
                .into();
        other.messages.send(Ok(message)).unwrap();
    }
    let answer = match tokio::time::timeout(Duration::from_secs(5), other.acks.next())
        .await
        .expect("answered")
    {
        Some(Ok(result)) => serde_json::from_slice::<serde_json::Value>(&result.app_metadata).unwrap(),
        got => panic!("{got:?}"),
    };
    assert_eq!(answer["keepalive"], json!(3), "{answer}");
    store.knobs.hold_parts.store(false, Ordering::SeqCst);
    assert_eq!(put.finish().await, vec![5, 10]);
}
