//! An independent review of lane S2 (Dec 2026): sequences that break the rule the lane exists for (every submitted
//! record durably stored or proven an identical replay of what is stored; a record missing, in conflict or not
//! proven stays visible across restarts), each written as the test the rule asks for. Each fails on e081123d.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use serde_json::json;
use tensorquill_server::proof::Place;

use super::support::*;
use crate::lane_aa3_support;

/// Protocol 4's layout, as row_comparison.rs has it.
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

/// An unproven record is acknowledged (the sender moves past it) and recorded nowhere: after a restart nothing in
/// the store says that five records were sent with other values than the stored ones and never compared. The rule
/// asks that a record that cannot be proven stays visible across restarts; counts in one acknowledgement do not.
#[tokio::test]
async fn an_unproven_record_stays_visible_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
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
        changed.send(&mut put, 0, 5).await;
        let reply = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), [0, 0, 0, 0, 0, 5], "{reply}");
        assert_eq!(
            reply["end_byte_offset"],
            json!(source.starts[5]),
            "acknowledged: {reply}"
        );
    }
    let _server = lane_aa3_support::start(dir.path()).await;
    let found = findings(dir.path(), ATTEMPT);
    assert!(
        !found.is_empty(),
        "five records acknowledged as unproven (one of them with another value) are recorded nowhere: {:?}",
        ledger_entries(dir.path(), ATTEMPT)
    );
}

/// A row of a version 3 batch whose step is null is dropped (RS10), its bytes acknowledged, counted in no verdict
/// and recorded in no finding: the sender reads stored 4 for five records, and nothing durable names the fifth.
#[tokio::test]
async fn a_row_dropped_from_a_version_3_batch_is_counted_and_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let whole = batch(&source.rows(0..5));
    let mut columns: Vec<ArrayRef> = whole.columns().to_vec();
    columns[4] = Arc::new(Int64Array::from(vec![Some(0), Some(1), None, Some(3), Some(4)]));
    let with_null = RecordBatch::try_new(whole.schema(), columns).unwrap();
    let mut put = open(&server, true).await;
    put.send_meta(with_null, &source.metadata(0, 5, &[])).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(reply["end_byte_offset"], json!(source.starts[5]), "{reply}");
    let counted: u64 = verdicts(&reply).iter().sum();
    let found = findings(dir.path(), ATTEMPT);
    assert!(
        counted == 5 || !found.is_empty(),
        "five records sent, {counted} counted in the verdicts and none recorded: {reply} {found:?}"
    );
}

/// A gzip member's receipt covers the whole member, though a line of it was skipped (never stored): that line sent
/// later as a row, not stored, is judged a gap ("the store lost what a receipt says it took"), where nothing was
/// ever taken; it is late. A receipt is a byte range and cannot hold a member's lines one by one.
#[tokio::test]
async fn a_skipped_line_of_a_gzip_member_sent_later_is_late_not_a_gap() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..3).map(|n| step(n, 0.5)).collect());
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
    // Lines 0 and 2 sent, line 1 skipped.
    put.send_meta(
        batch(&[row(0), row(2)]),
        &v3_metadata(0, 50, &source_id, json!([[0, 50, 1]])),
    )
    .await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [2, 0, 0, 0, 0, 0]);
    // Line 1 (step 1) sent alone now; it was never stored.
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
}

/// A replay of rows still in the buffer is counted "replayed" before they are stored; when the part's create then
/// meets other rows under its name (Differs) the buffer is let go, the original rows become conflicts, but the
/// replay's count stays "replayed" and its places are added to the ledger's receipts: the sender is told that five
/// records are replays of stored ones that are not stored.
#[tokio::test]
async fn a_replay_of_buffered_rows_that_end_in_differs_is_not_counted_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let other = Source::plain((0..5).map(|n| step(n, 0.9)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    while server.ingest.held(RUN, 0).is_none() {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    // The same rows sent again, judged against the buffer.
    source.send(&mut put, 0, 5).await;
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let dir_path = attempt_dir(dir.path(), ATTEMPT);
    std::fs::create_dir_all(&dir_path).unwrap();
    let file = std::fs::File::create(dir_path.join("part-00000000-00000004.parquet")).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema(true), None).unwrap();
    writer.write(&batch(&other.rows(0..5))).unwrap();
    writer.close().unwrap();
    let replies = finish(put).await;
    let sum = summed(&replies);
    let receipts: Vec<serde_json::Value> = ledger_entries(dir.path(), ATTEMPT)
        .iter()
        .map(|entry| entry["receipts"].clone())
        .filter(|receipts| receipts != &json!({}))
        .collect();
    assert_eq!(
        (sum[1], receipts.len()),
        (0, 0),
        "none of the rows is stored, yet {} are counted replayed and receipts are recorded: {replies:?} {receipts:?}",
        sum[1]
    );
}

/// The server cannot check a record's hash against its line on the Flight route: a row sent again with its stored
/// hash and place and another value is "replayed", and the stored row differs from the row sent. A limit of the
/// contract, to be stated where the verdict is documented; shown here so that it is not taken for a proof of the row.
#[tokio::test]
async fn a_row_sent_again_with_the_stored_hash_and_another_value_is_not_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    put.reply().await.unwrap();
    let mut rows = source.rows(0..5);
    rows[2].rec.loss = 0.9; // the value changed, the hash and place as stored
    put.send_meta(batch(&rows), &source.metadata(0, 5, &[])).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "{reply}");
}

/// source_base is the sender's number: i64::MIN makes the tiling check's subtraction overflow, a panic in a build
/// with overflow checks (the test build) and a wrapped number in the release build. Either way the batch should be
/// refused as INVALID_ARGUMENT naming the key.
#[tokio::test]
async fn a_source_base_that_overflows_is_refused_not_a_panic() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut metadata: serde_json::Value = serde_json::from_str(&source.metadata(0, 5, &[])).unwrap();
    metadata["source_base"] = json!(i64::MIN);
    let mut put = open(&server, true).await;
    put.send_meta(batch(&source.rows(0..5)), &metadata.to_string()).await;
    let reply = put.reply().await;
    match reply {
        Err(status) => assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}"),
        Ok(reply) => panic!("acknowledged: {reply}"),
    }
}

/// A version 3 batch of no rows and no skipped units whose range is not empty is taken without the tiling check
/// (batch_proof returns before it) and acknowledged to its end: bytes that are neither a row's place nor skipped are
/// acknowledged, where the contract refuses a batch whose places and skipped units do not tile its range.
#[tokio::test]
async fn an_empty_version_3_batch_over_a_range_it_does_not_tile_is_refused() {
    use arrow_flight::{FlightClient, FlightDescriptor};
    use futures::StreamExt;
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let channel = tonic::transport::Channel::from_shared(server.address.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);
    let empty = RecordBatch::new_empty(schema(true));
    let mut messages = arrow_flight::utils::batches_to_flight_data(&empty.schema(), [&empty]).unwrap();
    messages[0].flight_descriptor = Some(FlightDescriptor::new_path(vec![
        "runs".into(),
        RUN.into(),
        "rank=0".into(),
    ]));
    for message in messages.iter_mut().skip(1) {
        message.app_metadata = source.metadata(0, 5, &[]).into();
    }
    let (sender, outgoing) = tokio::sync::mpsc::unbounded_channel();
    for message in messages {
        sender.send(Ok(message)).unwrap();
    }
    let mut replies = client
        .do_put(tokio_stream::wrappers::UnboundedReceiverStream::new(outgoing))
        .await
        .unwrap();
    let reply = tokio::time::timeout(std::time::Duration::from_secs(20), replies.next())
        .await
        .expect("an answer");
    drop(sender);
    match reply {
        Some(Ok(result)) => {
            let reply: serde_json::Value = serde_json::from_slice(&result.app_metadata).unwrap();
            panic!(
                "bytes 0 to {} acknowledged with no row and nothing skipped: {reply}",
                source.starts[5]
            )
        }
        Some(Err(arrow_flight::error::FlightError::Tonic(status))) => {
            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}")
        }
        other => panic!("{other:?}"),
    }
}
