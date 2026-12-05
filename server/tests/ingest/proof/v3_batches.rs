//! Lane S2: a batch of metadata version 3 (the record's hash and place beside its row, `source_id` and `skipped` in
//! its metadata) is taken, its five columns stored with the row as received; a batch whose places and skipped units
//! do not tile its byte range is refused whole with a reason the sender can read, and nothing of it is stored; and
//! the read API reads a part with the five columns. Before lane S2 the server refused version 3 ("schema_version 3
//! is not supported").

use arrow::array::{Array, FixedSizeBinaryArray, Int32Array, Int64Array};
use serde_json::{json, Value};
use tensorquill_server::proof::Place;
use tensorquill_server::read::{Query, RowsQuery, StoreReader};

use super::support::*;
use crate::lane_aa3_support;

fn five() -> Source {
    Source::plain((0..5).map(|n| step(n, 0.5)).collect())
}

#[tokio::test]
async fn a_version_3_batch_is_stored_with_its_five_columns_as_sent() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    let reply = put.reply().await.expect("an acknowledgement");
    assert_eq!(reply["end_byte_offset"], json!(source.starts[5]), "{reply}");
    let names = objects(dir.path(), ATTEMPT);
    assert_eq!(names, vec!["part-00000000-00000004.parquet".to_string()]);
    let part = read_object(dir.path(), ATTEMPT, &names[0]);
    let hashes = part
        .column_by_name("record_sha256")
        .unwrap()
        .as_any()
        .downcast_ref::<FixedSizeBinaryArray>()
        .unwrap()
        .clone();
    let int64 = |name: &str| {
        part.column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .clone()
    };
    let int32 = |name: &str| {
        part.column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .clone()
    };
    let (starts, ends, lines, counts) = (
        int64("source_start"),
        int64("source_end"),
        int32("source_line"),
        int32("source_lines"),
    );
    for i in 0..5 {
        assert_eq!(hashes.value(i), source.hash(i).as_slice());
        let place = Place {
            start: starts.value(i),
            end: ends.value(i),
            line: lines.value(i),
            lines: counts.value(i),
        };
        assert_eq!(place, source.place(i));
    }
}

#[tokio::test]
async fn a_batch_whose_places_do_not_tile_its_bytes_is_refused_whole_and_nothing_is_stored() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let mut put = open(&server, true).await;
    // Line 2 is neither sent nor skipped: a gap in the batch.
    put.send_meta(batch(&source.rows([0, 1, 3, 4])), &source.metadata(0, 5, &[]))
        .await;
    let mut said = Vec::new();
    let status = loop {
        match put.reply().await {
            Ok(reply) => said.push(reply),
            Err(status) => break status,
        }
    };
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(status.message().contains("do not tile"), "{}", status.message());
    assert!(
        status
            .message()
            .contains(&format!("bytes {} to {}", source.starts[2], source.starts[3])),
        "{}",
        status.message()
    );
    // The sender is told which bytes were refused, as for any batch refused for good (RS10).
    let refused: Vec<&Value> = said.iter().filter(|reply| reply.get("refused").is_some()).collect();
    assert_eq!(refused.len(), 1, "{said:?}");
    assert_eq!(refused[0]["refused"]["end_byte_offset"], json!(source.starts[5]));
    assert!(objects(dir.path(), ATTEMPT).is_empty());
    // The same rows with line 2 skipped tile, and are stored.
    let mut put = open(&server, true).await;
    put.send_meta(batch(&source.rows([0, 1, 3, 4])), &source.metadata(0, 5, &[2]))
        .await;
    let reply = put.reply().await.expect("an acknowledgement");
    assert_eq!(reply["end_byte_offset"], json!(source.starts[5]), "{reply}");
}

#[tokio::test]
async fn a_version_3_batch_without_the_proof_columns_of_their_types_is_refused_naming_the_column() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let mut put = open(&server, false).await;
    put.send_meta(plain_batch(&source.recs), &source.metadata(0, 5, &[]))
        .await;
    let status = loop {
        if let Err(status) = put.reply().await {
            break status;
        }
    };
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(status.message().contains("record_sha256"), "{}", status.message());
    assert!(objects(dir.path(), ATTEMPT).is_empty());
}

#[tokio::test]
async fn a_version_above_3_is_refused_as_before() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let mut put = open(&server, true).await;
    let metadata = source
        .metadata(0, 5, &[])
        .replace("\"schema_version\":3", "\"schema_version\":4");
    put.send_meta(batch(&source.rows(0..5)), &metadata).await;
    let status = put.reply().await.expect_err("refused");
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert_eq!(
        status.message(),
        "schema_version 4 is not supported; this server reads versions 1, 2 and 3"
    );
}

/// The read API (`read.rs`, not lane S2's to change) reads a part that carries the five columns: the rows' own
/// columns as for any part, and the proof columns asked by name.
#[tokio::test]
async fn the_read_api_reads_a_part_with_the_five_columns() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    put.reply().await.expect("an acknowledgement");
    let store = std::sync::Arc::new(object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    let reader = StoreReader::new(store, "".into());
    let query = RowsQuery::parse(&Query::parse(Some("columns=grad_norm"))).unwrap();
    let page: Value = serde_json::from_str(&reader.rows(RUN, 0, &query, None).await.unwrap()).unwrap();
    let rows = page["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 5, "{page}");
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["step"], json!(i), "{row}");
        assert_eq!(row["grad_norm"], json!(0.5), "{row}");
    }
    let query = RowsQuery::parse(&Query::parse(Some(
        "columns=source_start,source_end,source_line,source_lines",
    )))
    .unwrap();
    let page: Value = serde_json::from_str(&reader.rows(RUN, 0, &query, None).await.unwrap()).unwrap();
    for (i, row) in page["rows"].as_array().unwrap().iter().enumerate() {
        let place = source.place(i);
        assert_eq!(
            (
                row["source_start"].clone(),
                row["source_end"].clone(),
                row["source_line"].clone(),
                row["source_lines"].clone()
            ),
            (
                json!(place.start),
                json!(place.end),
                json!(place.line),
                json!(place.lines)
            ),
            "{row}"
        );
    }
}

/// The refusal message a batch refused for good is answered with, then the status that ends the stream: the bytes
/// are named as refused (`refused`, with the column), and none is acknowledged (`end_byte_offset` stays 0 here).
async fn refused_as(put: &mut lane_aa3_support::Put) -> (serde_json::Value, tonic::Status) {
    let said = put.reply().await.expect("the refusal before the status");
    let status = put.reply().await.expect_err("the stream ends refused");
    (said, status)
}

/// A batch's `source_base` (how far its offsets are past the source's bytes) is the sender's number: a negative one,
/// one above the batch's start, or one whose subtraction overflows (the review of lane S2 found i64::MIN panicked in a
/// build with overflow checks) refuses the batch with INVALID_ARGUMENT naming it, and nothing is stored.
#[tokio::test]
async fn a_source_base_negative_above_the_start_or_out_of_range_is_refused_naming_it() {
    for base in [i64::MIN, -1, 1] {
        let dir = tempfile::tempdir().unwrap();
        let server = lane_aa3_support::start(dir.path()).await;
        let source = five();
        let mut metadata: Value = serde_json::from_str(&source.metadata(0, 5, &[])).unwrap();
        metadata["source_base"] = json!(base);
        let mut put = open(&server, true).await;
        put.send_meta(batch(&source.rows(0..5)), &metadata.to_string()).await;
        let (said, status) = refused_as(&mut put).await;
        assert_eq!(said["refused"]["column"], json!("source_base"), "{said}");
        assert_eq!(said["end_byte_offset"], json!(0), "{said}");
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
        assert!(status.message().contains("source_base"), "{}", status.message());
        assert!(objects(dir.path(), ATTEMPT).is_empty());
    }
}

/// A version 3 batch of no rows over a range it does not tile (nothing skipped) is refused like any other: only a
/// batch that claims no bytes (no start, or a start equal to its end) is taken without the check. From the review
/// of lane S2, where it was acknowledged to its end.
#[tokio::test]
async fn an_empty_version_3_batch_over_a_range_it_does_not_tile_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let mut put = open(&server, true).await;
    send_empty(&mut put, &source.metadata(0, 5, &[]));
    let (said, status) = refused_as(&mut put).await;
    assert_eq!(said["refused"]["column"], json!("source_start"), "{said}");
    assert_eq!(said["end_byte_offset"], json!(0), "nothing is acknowledged: {said}");
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    // The same range skipped whole tiles, and is acknowledged.
    let mut put = open(&server, true).await;
    send_empty(&mut put, &source.metadata(0, 5, &[0, 1, 2, 3, 4]));
    let reply = put.reply().await.unwrap();
    assert_eq!(reply["end_byte_offset"], json!(source.starts[5]), "{reply}");
    assert_eq!(verdicts(&reply), [0; 6]);
}

/// An empty batch with `metadata` (`FlightDataEncoder` sends nothing for a batch of no rows).
fn send_empty(put: &mut lane_aa3_support::Put, metadata: &str) {
    let empty = arrow::record_batch::RecordBatch::new_empty(schema(true));
    for mut message in arrow_flight::utils::batches_to_flight_data(&empty.schema(), [&empty])
        .unwrap()
        .into_iter()
        .skip(1)
    {
        message.app_metadata = metadata.to_string().into();
        put.push(message);
    }
}

/// A row of a version 3 batch that cannot be stored (here its step is null) is dropped as before (RS10), and now
/// counted in the acknowledgement's seventh count, `dropped`, and recorded as a finding `dropped` with its place,
/// its hash and the key it lacked; the batch is taken and the stream goes on. From the review of lane S2, where it
/// was counted nowhere.
#[tokio::test]
async fn a_row_dropped_from_a_version_3_batch_is_counted_and_recorded() {
    use arrow::array::ArrayRef;
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let whole = batch(&source.rows(0..5));
    let mut columns: Vec<ArrayRef> = whole.columns().to_vec();
    columns[4] = std::sync::Arc::new(Int64Array::from(vec![Some(0), Some(1), None, Some(3), Some(4)]));
    let with_null = arrow::record_batch::RecordBatch::try_new(whole.schema(), columns).unwrap();
    let mut put = open(&server, true).await;
    put.send_meta(with_null, &source.metadata(0, 5, &[])).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(reply["end_byte_offset"], json!(source.starts[5]), "{reply}");
    assert_eq!((verdicts(&reply), dropped(&reply)), ([4, 0, 0, 0, 0, 0], 1), "{reply}");
    let found = findings(dir.path(), ATTEMPT);
    let place = source.place(2);
    assert_eq!(
        found,
        vec![json!({
            "kind": "dropped", "source_id": source.source_id(), "place": [place.start, place.end, 0],
            "attempt": ATTEMPT, "sent_sha256": tensorquill_server::proof::hex(&source.hash(2)), "reason": "step",
        })]
    );
    // The stream goes on.
    let more = Source::plain((0..7).map(|n| step(n, 0.5)).collect());
    more.send(&mut put, 5, 7).await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [2, 0, 0, 0, 0, 0]);
}

/// A version 1 or 2 batch has no place: its rows dropped are counted under `dropped` too, and recorded in no
/// finding (`watchdog.json` counts them as before).
#[tokio::test]
async fn a_row_dropped_from_a_version_2_batch_is_counted_without_a_finding() {
    use arrow::array::ArrayRef;
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let whole = plain_batch(&source.recs);
    let mut columns: Vec<ArrayRef> = whole.columns().to_vec();
    columns[4] = std::sync::Arc::new(Int64Array::from(vec![Some(0), None, Some(2), Some(3), Some(4)]));
    let with_null = arrow::record_batch::RecordBatch::try_new(whole.schema(), columns).unwrap();
    let mut put = open(&server, false).await;
    put.send_meta(with_null, &v2_metadata(0, source.starts[5])).await;
    let reply = put.reply().await.unwrap();
    assert_eq!((verdicts(&reply), dropped(&reply)), ([4, 0, 0, 0, 0, 0], 1), "{reply}");
    assert!(findings(dir.path(), ATTEMPT).is_empty());
}

/// An empty version 3 batch that names no start: its start is the end of the stream's last batch taken, so the end
/// batch of a stream that sent rows (`end_byte_offset` where its rows end) claims no bytes and is taken; one that
/// names another end is refused; and on a stream that has sent nothing it is refused naming `start_byte_offset`
/// (decided Dec 5, 2026: only a batch whose start equals its end skips the tiling check).
#[tokio::test]
async fn an_empty_version_3_batch_without_a_start_starts_where_the_stream_s_last_batch_ended() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let no_start = |end: i64| {
        json!({"schema_version": 3, "run_id": RUN, "rank": 0, "end_byte_offset": end, "source_id": source.source_id()})
            .to_string()
    };
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 3).await;
    put.reply().await.unwrap();
    send_empty(&mut put, &no_start(source.starts[3]));
    let reply = put.reply().await.unwrap();
    assert_eq!(reply["end_byte_offset"], json!(source.starts[3]), "{reply}");
    send_empty(&mut put, &no_start(source.starts[5]));
    let (said, status) = refused_as(&mut put).await;
    assert_eq!(said["refused"]["column"], json!("source_start"), "{said}");
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    let mut put = open(&server, true).await;
    send_empty(&mut put, &no_start(source.starts[5]));
    let (said, status) = refused_as(&mut put).await;
    assert_eq!(said["refused"]["column"], json!("start_byte_offset"), "{said}");
    assert!(status.message().contains("start_byte_offset"), "{}", status.message());
    // A start equal to the end claims no bytes, on any stream.
    let mut put = open(&server, true).await;
    send_empty(&mut put, &source.metadata(5, 5, &[]));
    assert_eq!(put.reply().await.unwrap()["end_byte_offset"], json!(source.starts[5]));
}
