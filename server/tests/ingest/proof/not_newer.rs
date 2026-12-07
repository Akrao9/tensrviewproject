//! What a rank counts as rows not newer when the folder reader puts a gzip member's lines alone (from the review of
//! Dec 6, 2026 of the server taking batch metadata version 3 alone): each line's batch claims the whole member, so the
//! batches share their start and end, and a later line's row that is not newer is no replay of an earlier line's.

use serde_json::json;
use tensorquill_server::proof::{hex, sha256, Place};

use super::support::*;
use crate::lane_aa3_support;

/// Line `line` of a made-up gzip member of `lines` lines over bytes 0 to 100, put alone: its row, and the
/// member's other lines skipped by line, as `members_line_by_line` puts it.
fn alone(rec: Rec, line: i32, lines: i32) -> (arrow::array::RecordBatch, Vec<u8>) {
    let row = Row {
        hash: Some(sha256(&rec.line())),
        place: Some(Place {
            start: 0,
            end: 100,
            line,
            lines,
        }),
        rec,
    };
    let skipped: Vec<_> = (0..lines)
        .filter(|other| *other != line)
        .map(|other| json!([0, 100, other]))
        .collect();
    let metadata = v3_metadata(0, 100, &hex(&sha256(b"member")), json!(skipped));
    (batch(&[row]), metadata.into_bytes())
}

/// A member's line 1, put alone after its line 0 and below its step, is counted as a row not newer. Before the fix
/// it was taken as line 0's batch sent again (its end was not past the end told), and netted against the row line 0
/// kept: no row was counted.
#[tokio::test]
async fn a_later_line_put_alone_that_is_not_newer_is_counted_not_as_a_replay() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    for (rec, line) in [(step(10, 0.5), 0), (step(5, 0.5), 1)] {
        let (batch, metadata) = alone(rec, line, 2);
        rows.put(batch, &metadata).await.unwrap();
    }
    let entry = crate::support::rank_entry(&server.ingest, RUN);
    assert_eq!(entry["rows_not_newer"], json!(1), "{entry}");
    // The member put again whole, after no acknowledgement: its rows are those kept, sent again, and not counted.
    let whole = batch(&[
        Row {
            hash: Some(sha256(&step(10, 0.5).line())),
            place: Some(Place {
                start: 0,
                end: 100,
                line: 0,
                lines: 2,
            }),
            rec: step(10, 0.5),
        },
        Row {
            hash: Some(sha256(&step(5, 0.5).line())),
            place: Some(Place {
                start: 0,
                end: 100,
                line: 1,
                lines: 2,
            }),
            rec: step(5, 0.5),
        },
    ]);
    let metadata = v3_metadata(0, 100, &hex(&sha256(b"member")), json!([]));
    rows.put(whole, metadata.as_bytes()).await.unwrap();
    let entry = crate::support::rank_entry(&server.ingest, RUN);
    assert_eq!(entry["rows_not_newer"], json!(2), "{entry}");
}

/// A batch of no row that claims no bytes (a stream's end batch, at its last end) moves nothing: the batch after it,
/// beginning there, is no batch sent again, and its row not newer is counted.
#[tokio::test]
async fn a_batch_of_no_row_between_two_batches_takes_none_of_the_next_one_s_rows_for_a_replay() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = hex(&sha256(b"plain"));
    let line = |rec: Rec, start: i64, end: i64| {
        let row = Row {
            hash: Some(sha256(&rec.line())),
            place: Some(Place {
                start,
                end,
                line: 0,
                lines: 1,
            }),
            rec,
        };
        (batch(&[row]), v3_metadata(start, end, &source, json!([])))
    };
    let (first, metadata) = line(step(10, 0.5), 0, 50);
    rows.put(first, metadata.as_bytes()).await.unwrap();
    let empty = arrow::array::RecordBatch::new_empty(schema(true));
    rows.put(empty, v3_metadata(50, 50, &source, json!([])).as_bytes())
        .await
        .unwrap();
    let (next, metadata) = line(step(5, 0.5), 50, 100);
    rows.put(next, metadata.as_bytes()).await.unwrap();
    let entry = crate::support::rank_entry(&server.ingest, RUN);
    assert_eq!(entry["rows_not_newer"], json!(1), "{entry}");
}
