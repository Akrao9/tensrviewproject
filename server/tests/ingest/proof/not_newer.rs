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

/// A sender that cut its first read as lines 0..1 and 1..6, was acknowledged nothing, and read again from line 0 cut
/// as 0..4 and 4..6 sends only rows it sent before: none is counted as not newer. Before the fix (from the review of
/// Dec 7, 2026) the replay's second batch began past where the furthest batch told began, was taken as new, and its 2
/// rows were counted. A keep-alive and an empty batch between the two sendings change nothing.
#[tokio::test]
async fn a_replay_cut_otherwise_than_the_first_sending_counts_no_row() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain((0..6).map(|n| step(n, 0.5)).collect());
    for (from, to) in [(0, 1), (1, 6)] {
        rows.put(batch(&source.rows(from..to)), source.metadata(from, to, &[]).as_bytes())
            .await
            .unwrap();
    }
    let end = source.starts[6];
    let empty = arrow::array::RecordBatch::new_empty(schema(true));
    let mut keepalive: serde_json::Value =
        serde_json::from_str(&v3_metadata(end, end, &source.source_id(), json!([]))).unwrap();
    keepalive["keepalive"] = json!(7);
    rows.put(empty.clone(), keepalive.to_string().as_bytes()).await.unwrap();
    rows.put(empty, v3_metadata(end, end, &source.source_id(), json!([])).as_bytes())
        .await
        .unwrap();
    for (from, to) in [(0, 4), (4, 6)] {
        rows.put(batch(&source.rows(from..to)), source.metadata(from, to, &[]).as_bytes())
            .await
            .unwrap();
    }
    let entry = crate::support::rank_entry(&server.ingest, RUN);
    assert_eq!(entry.get("rows_not_newer"), None, "{entry}");
}

/// A batch sent again that reaches past what was told (lines 0..3 told, then 0..4, line 3 a step that arrived late)
/// counts only its row above the highest place told: 1.
#[tokio::test]
async fn a_replay_that_reaches_past_what_was_told_counts_its_late_row_above_it() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![step(0, 0.5), step(1, 0.5), step(2, 0.5), step(1, 0.25)]);
    for (from, to) in [(0, 3), (0, 4)] {
        rows.put(batch(&source.rows(from..to)), source.metadata(from, to, &[]).as_bytes())
            .await
            .unwrap();
    }
    let entry = crate::support::rank_entry(&server.ingest, RUN);
    assert_eq!(entry["rows_not_newer"], json!(1), "{entry}");
}

/// A batch that begins inside what was told and reaches past it (lines 0..3 told, then 2..5, lines 3 and 4 steps that
/// arrived late) nets against the rows kept before no more than its own rows at or below the highest place told (line
/// 2): its two late rows count, 2. Before the fix it began past where the furthest batch told began, was taken as new,
/// and all 3 rows were counted.
#[tokio::test]
async fn a_batch_that_straddles_what_was_told_nets_only_its_rows_at_or_below_it() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![
        step(0, 0.5),
        step(1, 0.5),
        step(2, 0.5),
        step(1, 0.25),
        step(0, 0.25),
    ]);
    for (from, to) in [(0, 3), (2, 5)] {
        rows.put(batch(&source.rows(from..to)), source.metadata(from, to, &[]).as_bytes())
            .await
            .unwrap();
    }
    let entry = crate::support::rank_entry(&server.ingest, RUN);
    assert_eq!(entry["rows_not_newer"], json!(2), "{entry}");
}

/// The rows told and not acknowledged are those of one source: a second file of the rank (another `source_id`) whose
/// rows are not newer is counted, 3, and not netted against the first file's 6 rows kept. Before the fix it began at or
/// before where the first file's furthest batch began and no row was counted. The first file's rows sent again after
/// the second file's are then counted too: what was told of it is not kept once another source is told.
#[tokio::test]
async fn rows_not_newer_of_another_source_are_not_netted_against_the_first_source_s_rows() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let first = Source::plain((0..6).map(|n| step(n, 0.5)).collect());
    let second = Source::plain((0..3).map(|n| step(n, 0.25)).collect());
    assert_ne!(first.source_id(), second.source_id());
    for (from, to) in [(0, 1), (1, 6)] {
        rows.put(batch(&first.rows(from..to)), first.metadata(from, to, &[]).as_bytes())
            .await
            .unwrap();
    }
    rows.put(batch(&second.rows(0..3)), second.metadata(0, 3, &[]).as_bytes())
        .await
        .unwrap();
    let entry = crate::support::rank_entry(&server.ingest, RUN);
    assert_eq!(entry["rows_not_newer"], json!(3), "{entry}");
    rows.put(batch(&first.rows(0..6)), first.metadata(0, 6, &[]).as_bytes())
        .await
        .unwrap();
    let entry = crate::support::rank_entry(&server.ingest, RUN);
    assert_eq!(entry["rows_not_newer"], json!(9), "{entry}");
}
