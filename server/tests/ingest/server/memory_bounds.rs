//! Lane S2, the coordinator's decisions of Dec 5, 2026 on memory: a stream reads at most one message ahead of the
//! batch it is taking, so a slow store still holds the sender back; and a stream holds at most one keep-alive
//! answer its sender has not read, a newer one replacing it, so a flood of keep-alives read by no one does not grow.

use serde_json::json;

use super::*;

fn keepalive(k: i64) -> String {
    format!("{{\"schema_version\":3,\"run_id\":\"{RUN}\",\"rank\":0,\"end_byte_offset\":0,\"keepalive\":{k}}}")
}

fn send_empty(put: &Put, metadata: String) {
    let empty = proved(&RecordBatch::new_empty(schema()), 0, 0);
    for mut message in arrow_flight::utils::batches_to_flight_data(&empty.schema(), [&empty])
        .unwrap()
        .into_iter()
        .skip(1)
    {
        message.app_metadata = metadata.clone().into();
        put.messages.send(Ok(message)).unwrap();
    }
}

#[tokio::test]
async fn a_stream_reads_one_message_ahead_of_a_batch_waiting_on_a_slow_store_and_no_more() {
    use std::sync::atomic::Ordering;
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
    store.knobs.hold_parts.store(true, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    until("the part's write to wait", || {
        store.knobs.held_parts.load(Ordering::SeqCst) >= 1
    })
    .await;
    for (first, end) in [(5, 10), (10, 15), (15, 20)] {
        put.send(batch(0, first..first + 5), end).await;
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    // The schema message, the batch being stored, and one batch read ahead: no more while the store is slow.
    assert_eq!(server.ingest.messages_received(), 3);
    store.knobs.hold_parts.store(false, Ordering::SeqCst);
    assert_eq!(put.finish().await, vec![5, 10, 15, 20]);
}

#[tokio::test]
async fn keepalive_answers_a_sender_does_not_read_are_held_one_at_a_time() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let put = open(&server, 0).await;
    const SENT: i64 = 20_000;
    for k in 0..SENT {
        send_empty(&put, keepalive(k));
    }
    until_within("every keep-alive read", SLOW_BOUND, || {
        server.ingest.messages_received() > SENT as u64
    })
    .await;
    let mut put = put;
    drop(put.messages);
    let mut answers = Vec::new();
    while let Some(result) = put.acks.next().await {
        let reply: serde_json::Value = serde_json::from_slice(&result.unwrap().app_metadata).unwrap();
        answers.push(reply["keepalive"].clone());
    }
    // Some answers were taken while the sender's window had room; the rest replaced one another in the one slot.
    assert!(
        (answers.len() as i64) < SENT / 2,
        "{} answers held for {SENT} keep-alives",
        answers.len()
    );
    assert_eq!(
        answers.last(),
        Some(&json!(SENT - 1)),
        "the latest answer is the one held"
    );
}
