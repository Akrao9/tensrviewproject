//! Lane S2, contract point 9: a keep-alive (an empty batch whose metadata has `"keepalive": k`) is answered at once
//! with `{"keepalive": k, "store_id"}`, before anything of a batch is taken, with no lock and no store: on the stream
//! whose earlier batch is still being stored (a slow store here, its part's write held), and on another stream of
//! the same rank while the rank's buffer is held by that write. It acknowledges no offset and moves nothing.

use serde_json::json;

use super::*;

fn keepalive(k: i64) -> String {
    format!("{{\"schema_version\":3,\"run_id\":\"{RUN}\",\"rank\":0,\"end_byte_offset\":0,\"keepalive\":{k}}}")
}

/// An empty batch with `metadata` (`FlightDataEncoder` sends nothing for a batch of no rows).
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

/// The next message on the stream as JSON, within `wait`.
async fn next_within(put: &mut Put, wait: Duration) -> Option<serde_json::Value> {
    match tokio::time::timeout(wait, put.acks.next()).await {
        Ok(Some(Ok(result))) => Some(serde_json::from_slice(&result.app_metadata).unwrap()),
        Ok(other) => panic!("not an answer: {other:?}"),
        Err(_) => None,
    }
}

#[tokio::test]
async fn a_keepalive_is_answered_while_the_batch_before_it_waits_on_a_slow_store() {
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
    // The same stream: the batch before is still being stored.
    send_empty(&put, keepalive(7));
    let answer = next_within(&mut put, Duration::from_secs(5))
        .await
        .expect("the keep-alive is answered while the part waits");
    assert_eq!(answer["keepalive"], json!(7), "{answer}");
    assert!(answer["store_id"].is_string(), "{answer}");
    assert!(
        answer.get("end_byte_offset").is_none(),
        "a keep-alive acknowledges no offset: {answer}"
    );
    // Another stream of the same rank, while the rank's buffer is held by that write.
    let mut other = open(&server, 0).await;
    send_empty(&other, keepalive(8));
    let answer = next_within(&mut other, Duration::from_secs(5))
        .await
        .expect("the keep-alive of another stream is answered");
    assert_eq!(answer["keepalive"], json!(8), "{answer}");
    // The rows are acknowledged once their part is stored, as before.
    assert!(next_within(&mut put, Duration::from_millis(200)).await.is_none());
    store.knobs.hold_parts.store(false, Ordering::SeqCst);
    let ack = next_within(&mut put, SLOW_BOUND)
        .await
        .expect("the rows' acknowledgement");
    assert_eq!(ack["end_byte_offset"], json!(5), "{ack}");
    assert_eq!(put.finish().await, Vec::<i64>::new());
    assert_eq!(stored_steps_in(&store).await, vec![0, 1, 2, 3, 4]);
}

/// Every step stored in `store`'s parts, in order.
async fn stored_steps_in(store: &Arc<TestStore>) -> Vec<i64> {
    let storage = Storage::new(store.clone(), "".into());
    let mut steps = Vec::new();
    for part in storage.rank_parts(RUN, 0).await.unwrap() {
        for batch in storage.read_part(&part.location).await.unwrap() {
            let column = batch.column_by_name("step").unwrap();
            steps.extend(
                column
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied(),
            );
        }
    }
    steps.sort_unstable();
    steps
}

#[tokio::test]
async fn a_keepalive_moves_no_offset_and_no_watermark() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let mut put = open(&server, 0).await;
    send_empty(&put, keepalive(1));
    let answer = next_within(&mut put, Duration::from_secs(5)).await.expect("answered");
    // The store's ID is in the answer only once this server has read it (here, before any batch, it has not):
    // a keep-alive never reads the store.
    assert_eq!(answer, json!({"keepalive": 1}));
    put.send(batch(0, 0..3), 30).await;
    assert_eq!(put.finish().await, vec![30]);
    assert_eq!(stored_steps(dir.path())[&0], [0, 1, 2]);
}
