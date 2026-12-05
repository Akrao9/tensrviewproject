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
