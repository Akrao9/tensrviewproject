//! What a rank counts as rows not newer, scalar rows not newer and rows dropped when rows come again: a row is sent
//! again, and not counted, only when the proof finds it identical to a row this server received and has not
//! acknowledged (one kept, by its verdict `replayed`; one counted, by its source, place and hash). Among the cases: the
//! folder reader's lines of a gzip member put alone (from the review of Dec 6, 2026 of the server taking batch metadata
//! version 3 alone), each of whose batches claims the whole member, and the cases of the review of Dec 7, 2026 (rv3).

use serde_json::json;
use tensorquill_server::ingest::IngestConfig;
use tensorquill_server::proof::{hex, sha256, Place};
use tensorquill_server::watchdog::RankEnd;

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
/// kept: no row was counted. The member put again whole then counts nothing: line 0 is the row kept, line 1 the row
/// counted (until Dec 7, 2026 line 1 was counted again, 2: only rows kept were taken back).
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
    // The member put again whole, after no acknowledgement: its rows are the one kept and the one counted, sent again,
    // and not counted.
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
    assert_eq!(entry["rows_not_newer"], json!(1), "{entry}");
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
/// counts only its row never received before: 1.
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
/// arrived late) counts its two late rows, 2, and not line 2, the row kept before. Before the fix of Dec 7, 2026 (the
/// first review's) it began past where the furthest batch told began, was taken as new, and all 3 rows were counted.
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

/// A second file of the rank (another `source_id`) whose rows are not newer is counted, 3, and not netted against the
/// first file's 6 rows kept. Before the fix it began at or before where the first file's furthest batch began and no
/// row was counted. The first file's rows sent again after the second file's are the rows it kept, and are not counted:
/// 3 still (until Dec 7, 2026 9: what was told was kept for one source at a time, and the second file's batch let go of
/// the first's).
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
    assert_eq!(entry["rows_not_newer"], json!(3), "{entry}");
}

/// The rank's counts of rows not newer, of scalar rows not newer and of rows dropped (0 when absent).
fn counts(server: &lane_aa3_support::TestServer) -> [u64; 3] {
    let entry = crate::support::rank_entry(&server.ingest, RUN);
    let n = |key: &str| entry.get(key).and_then(|v| v.as_u64()).unwrap_or(0);
    [n("rows_not_newer"), n("scalars_not_newer"), n("dropped_rows")]
}

/// The rows of `source`'s lines `from..to` as a batch, those of the lines in `dropped` of row schema version 99, which
/// the server cannot store (dropped, counted under `dropped_rows`).
fn with_dropped(source: &Source, from: usize, to: usize, dropped: &[usize]) -> arrow::array::RecordBatch {
    let made = batch(&source.rows(from..to));
    let versions: Vec<i32> = (from..to)
        .map(|line| if dropped.contains(&line) { 99 } else { 2 })
        .collect();
    let mut columns = made.columns().to_vec();
    columns[0] = std::sync::Arc::new(arrow::array::Int32Array::from(versions));
    arrow::array::RecordBatch::try_new(made.schema(), columns).unwrap()
}

/// Puts lines `from..to` of `source` on the folder's rows, every one in `dropped` of an unknown row version.
async fn put(
    rows: &mut tensorquill_server::ingest::FolderRows,
    source: &Source,
    from: usize,
    to: usize,
    dropped: &[usize],
) {
    rows.put(
        with_dropped(source, from, to, dropped),
        source.metadata(from, to, &[]).as_bytes(),
    )
    .await
    .unwrap();
}

// From the review of Dec 7, 2026 (rv3): rows taken back by how many of a batch's rows lay at or below the highest
// place told, whatever their kind, so that a batch's rows of one kind sent again hid its new rows of another. A row is
// now sent again only when the proof finds it identical to one this server received and has not acknowledged.

/// Lines 0..4 (scalars 10 and 11, steps 5 and 6) kept and not acknowledged, then lines 2..6: steps 5 and 6 sent again
/// and the scalar rows of `seq` 5 and 6, never sent before and not newer: 2 scalar rows not newer. Before the fix 0:
/// the two step rows sent again took back the two scalar rows kept before.
#[tokio::test]
async fn late_scalar_rows_after_step_rows_sent_again_are_counted() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![
        scalar(10, 4, 0.5),
        scalar(11, 4, 0.5),
        step(5, 0.5),
        step(6, 0.5),
        scalar(5, 4, 0.25),
        scalar(6, 4, 0.25),
    ]);
    put(&mut rows, &source, 0, 4, &[]).await;
    put(&mut rows, &source, 2, 6, &[]).await;
    assert!(objects(dir.path(), ATTEMPT).is_empty(), "nothing stored: all held");
    assert_eq!(counts(&server), [0, 2, 0]);
}

/// The control of the case above, of one kind: lines 0..4 (step 1, scalars 10 to 12) kept, then lines 3..6 (scalar 12
/// sent again, scalars 5 and 6 never sent): 2.
#[tokio::test]
async fn late_scalar_rows_after_a_scalar_row_sent_again_are_counted() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![
        step(1, 0.5),
        scalar(10, 4, 0.5),
        scalar(11, 4, 0.5),
        scalar(12, 4, 0.5),
        scalar(5, 4, 0.25),
        scalar(6, 4, 0.25),
    ]);
    put(&mut rows, &source, 0, 4, &[]).await;
    put(&mut rows, &source, 3, 6, &[]).await;
    assert_eq!(counts(&server), [0, 2, 0]);
}

/// Lines 0..4 (steps 5 and 6, scalars 10 and 11) kept, then lines 2..6: the scalar rows sent again and steps 1 and 2,
/// never sent before and not newer: 2 rows not newer. Before the fix 0.
#[tokio::test]
async fn late_steps_after_scalar_rows_sent_again_are_counted() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![
        step(5, 0.5),
        step(6, 0.5),
        scalar(10, 4, 0.5),
        scalar(11, 4, 0.5),
        step(1, 0.25),
        step(2, 0.25),
    ]);
    put(&mut rows, &source, 0, 4, &[]).await;
    put(&mut rows, &source, 2, 6, &[]).await;
    assert_eq!(counts(&server), [2, 0, 0]);
}

/// Lines 0..4 (two rows dropped for their row version, steps 5 and 6) taken, then lines 2..6: the steps sent again and
/// two more dropped rows never sent before: 4 rows dropped. Before the fix 2: the step rows sent again took back the
/// rows dropped before.
#[tokio::test]
async fn rows_dropped_after_step_rows_sent_again_are_counted() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![
        step(7, 0.5),
        step(8, 0.5),
        step(5, 0.5),
        step(6, 0.5),
        step(9, 0.5),
        step(10, 0.5),
    ]);
    let dropped = [0, 1, 4, 5];
    put(&mut rows, &source, 0, 4, &dropped).await;
    put(&mut rows, &source, 2, 6, &dropped).await;
    assert_eq!(counts(&server), [0, 0, 4]);
}

/// The control of the case above: lines 0..3 (step 5, two dropped rows) taken, then lines 2..5 (the second dropped row
/// sent again, two dropped rows never sent): 4, the dropped row sent again counted once.
#[tokio::test]
async fn a_dropped_row_sent_again_is_counted_once() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![
        step(5, 0.5),
        step(7, 0.5),
        step(8, 0.5),
        step(9, 0.5),
        step(10, 0.5),
    ]);
    let dropped = [1, 2, 3, 4];
    put(&mut rows, &source, 0, 3, &dropped).await;
    put(&mut rows, &source, 2, 5, &dropped).await;
    assert_eq!(counts(&server), [0, 0, 4]);
}

/// A gap filled later: lines 0..2 (steps 10, 11), then 4..6 (12, 13), then 2..4 (steps 1 and 2, never sent, not
/// newer): 2. Before the fix 0: the last batch lay below the highest place told.
#[tokio::test]
async fn late_steps_that_fill_a_gap_below_what_was_told_are_counted() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![
        step(10, 0.5),
        step(11, 0.5),
        step(1, 0.5),
        step(2, 0.5),
        step(12, 0.5),
        step(13, 0.5),
    ]);
    for (from, to) in [(0, 2), (4, 6), (2, 4)] {
        put(&mut rows, &source, from, to, &[]).await;
    }
    assert_eq!(counts(&server), [2, 0, 0]);
}

/// A file rewritten under the same `source_id` (its first line kept): lines 0..6 of the first (steps 0 to 5) kept,
/// then lines 2..4 of the rewritten one, steps 1 and 2 with another loss at places told: 2, the two rows the ledger
/// then holds as conflicts. Before the fix 0.
#[tokio::test]
async fn rows_of_a_rewritten_file_at_places_told_are_counted() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let first = Source::plain((0..6).map(|n| step(n, 0.5)).collect());
    let second = Source::plain(vec![
        step(0, 0.5),
        step(1, 0.5),
        step(1, 0.25),
        step(2, 0.25),
        step(4, 0.5),
        step(5, 0.5),
    ]);
    assert_eq!((first.source_id(), &first.starts), (second.source_id(), &second.starts));
    put(&mut rows, &first, 0, 6, &[]).await;
    put(&mut rows, &second, 2, 4, &[]).await;
    assert_eq!(counts(&server), [2, 0, 0]);
    rows.flush().await.unwrap();
    let conflicts = findings(dir.path(), ATTEMPT)
        .into_iter()
        .filter(|finding| finding["kind"] == "conflict")
        .count();
    assert_eq!(conflicts, 2);
}

/// Two files of the rank (two sources, the same steps with other losses) sent in turn while nothing is acknowledged:
/// the first's rows are kept, the second's 3 are counted, and every sending after repeats one counted or kept already:
/// 3 throughout. Before the fix 0, 3, 6, 9, 12: what was told was kept for one source at a time.
#[tokio::test]
async fn two_sources_sent_in_turn_count_each_row_once() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let a = Source::plain((0..3).map(|n| step(n, 0.5)).collect());
    let b = Source::plain((0..3).map(|n| step(n, 0.25)).collect());
    let mut seen = Vec::new();
    for source in [&a, &b, &a, &b, &a] {
        put(&mut rows, source, 0, 3, &[]).await;
        seen.push(counts(&server)[0]);
    }
    assert_eq!(seen, [0, 3, 3, 3, 3]);
}

/// A row not newer sent twice before an acknowledgement, with a keep-alive and an empty batch between, counts once; sent
/// again after the acknowledgement it counts again, as the rows kept and acknowledged do (`sdk/README.md`, "Rows that
/// were not newer"). Before the fix the second sending counted it again (2 before the acknowledgement).
#[tokio::test]
async fn a_late_row_sent_twice_before_an_acknowledgement_counts_once() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![step(5, 0.5), step(6, 0.5), step(1, 0.25)]);
    put(&mut rows, &source, 0, 3, &[]).await;
    assert_eq!(counts(&server), [1, 0, 0]);
    let end = source.starts[3];
    let mut keepalive: serde_json::Value =
        serde_json::from_str(&v3_metadata(end, end, &source.source_id(), json!([]))).unwrap();
    keepalive["keepalive"] = json!(7);
    let empty = arrow::array::RecordBatch::new_empty(schema(true));
    rows.put(empty.clone(), keepalive.to_string().as_bytes()).await.unwrap();
    rows.put(empty, v3_metadata(end, end, &source.source_id(), json!([])).as_bytes())
        .await
        .unwrap();
    put(&mut rows, &source, 0, 3, &[]).await;
    assert_eq!(counts(&server), [1, 0, 0]);
    assert_eq!(rows.flush().await.unwrap(), Some(end));
    put(&mut rows, &source, 0, 3, &[]).await;
    assert_eq!(counts(&server), [4, 0, 0]);
}

/// A file rewritten under the same `source_id` whose line at the place of a row counted not newer (step 1) is now another
/// row not newer (step 2): no row sent again, it counts, 2.
#[tokio::test]
async fn another_row_at_the_place_of_a_row_counted_is_counted() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let first = Source::plain(vec![step(5, 0.5), step(1, 0.25)]);
    let second = Source::plain(vec![step(5, 0.5), step(2, 0.25)]);
    assert_eq!((first.source_id(), &first.starts), (second.source_id(), &second.starts));
    put(&mut rows, &first, 0, 2, &[]).await;
    put(&mut rows, &second, 1, 2, &[]).await;
    assert_eq!(counts(&server), [2, 0, 0]);
}

/// A row sent again with its first sending's hash and place but other values (the hash is the sender's word) is no
/// identical replay of the row kept: the proof finds a conflict, and it is counted.
#[tokio::test]
async fn a_row_sent_again_with_the_first_sending_s_hash_and_other_values_is_counted() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain((0..3).map(|n| step(n, 0.5)).collect());
    put(&mut rows, &source, 0, 3, &[]).await;
    let mut again = source.rows(1..2);
    again[0].rec = step(1, 0.25);
    assert_eq!(again[0].hash, Some(source.hash(1)));
    rows.put(batch(&again), source.metadata(1, 2, &[]).as_bytes())
        .await
        .unwrap();
    assert_eq!(counts(&server), [1, 0, 0]);
}

/// Two Flight streams of the rank send the same file while nothing is stored, the first lines 0..6 (steps 0 to 4 and a
/// late row), the second lines 0..7 (one step more): the second stream's rows are the first's but its last, and only
/// the late row counts, once. Before the fix 2.
#[tokio::test]
async fn two_streams_of_the_rank_sending_the_same_file_count_its_late_row_once() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut recs: Vec<Rec> = (0..5).map(|n| step(n, 0.5)).collect();
    recs.extend([step(1, 0.25), step(5, 0.5)]);
    let source = Source::plain(recs);
    let mut first = open(&server, true).await;
    source.send(&mut first, 0, 6).await;
    wait_held(&server).await;
    let mut second = open(&server, true).await;
    source.send(&mut second, 0, 7).await;
    // The second stream's batch is told whole once its step 5 is the rank's last step (`Ingest::tell` counts its rows
    // not newer before its progress).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while crate::support::rank_entry(&server.ingest, RUN)["last_step"] != json!(5) {
        assert!(
            std::time::Instant::now() < deadline,
            "the second stream's batch was never taken"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert_eq!(counts(&server), [1, 0, 0]);
    drop((first, second));
}

/// One stream (the folder's rows) sends two files of the rank, the second's steps newer, and is acknowledged: every row
/// it sent is stored, whatever its source, so the first file sent again is counted, 3. With the acknowledgement letting
/// go of the stream's last source alone, the first file's rows stayed unacknowledged and read 0.
#[tokio::test]
async fn a_file_sent_again_after_its_stream_was_acknowledged_is_counted_whatever_source_the_stream_named_last() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let a = Source::plain((0..3).map(|n| step(n, 0.5)).collect());
    let b = Source::plain((3..6).map(|n| step(n, 0.5)).collect());
    assert_ne!(a.source_id(), b.source_id());
    put(&mut rows, &a, 0, 3, &[]).await;
    put(&mut rows, &b, 0, 3, &[]).await;
    assert!(rows.flush().await.unwrap().is_some());
    assert_eq!(counts(&server), [0, 0, 0]);
    put(&mut rows, &a, 0, 3, &[]).await;
    assert_eq!(counts(&server), [3, 0, 0]);
}

/// A row without a hash (`record_sha256` null; its place is required) cannot be told from another: sent twice before an
/// acknowledgement it is counted twice, over and never under.
#[tokio::test]
async fn a_row_without_a_hash_is_counted_each_time_it_comes() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain(vec![step(5, 0.5), step(1, 0.25)]);
    let mut sent = source.rows(0..2);
    sent[1].hash = None;
    for _ in 0..2 {
        rows.put(batch(&sent), source.metadata(0, 2, &[]).as_bytes())
            .await
            .unwrap();
    }
    assert_eq!(counts(&server), [2, 0, 0]);
}

/// The rows received and not acknowledged are bounded a rank (`proving::UNACKNOWLEDGED_MAX`, 4,000): 4,500 rows kept
/// by one stream and never acknowledged pass it, and the stream's rows held then are forgotten. Its first rows sent
/// again are then counted, over and never under; its rows kept after the bound was met are still known, and not.
#[tokio::test]
async fn rows_forgotten_at_the_bound_are_counted_when_sent_again() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain((0..4500).map(|n| step(n, 0.5)).collect());
    for from in (0..4500).step_by(500) {
        put(&mut rows, &source, from, from + 500, &[]).await;
    }
    assert_eq!(counts(&server), [0, 0, 0]);
    put(&mut rows, &source, 4400, 4410, &[]).await;
    assert_eq!(counts(&server), [0, 0, 0]);
    put(&mut rows, &source, 0, 10, &[]).await;
    assert_eq!(counts(&server), [10, 0, 0]);
}

/// A run let go of drops its ranks' buffers, and with them the rows received and not acknowledged: rows a stream kept
/// and never had acknowledged (it ended first), sent again once the run was let go of, are counted, 3.
#[tokio::test]
async fn rows_of_a_run_let_go_of_are_counted_when_sent_again() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        evict_after: std::time::Duration::ZERO,
        ..held_config()
    };
    let server = lane_aa3_support::start_with(dir.path(), config).await;
    let source = Source::plain((0..3).map(|n| step(n, 0.5)).collect());
    let mut first = open(&server, true).await;
    source.send(&mut first, 0, 3).await;
    wait_held(&server).await;
    drop(first);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while crate::support::rank_entry(&server.ingest, RUN)["stream"] == json!("open") {
        assert!(std::time::Instant::now() < deadline, "the stream never ended");
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let ingest = &server.ingest;
    ingest.folder_liveness(RUN, 0, Some("no beat file")).await.unwrap();
    ingest
        .folder_end(RUN, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
        .await
        .unwrap();
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(RUN),
        "the run was not let go of"
    );
    let mut again = open(&server, true).await;
    source.send(&mut again, 0, 3).await;
    again.reply().await.unwrap();
    assert_eq!(crate::support::rank_entry(ingest, RUN)["rows_not_newer"], json!(3));
}

/// A stream that ends before its rows are acknowledged, whose rows are then stored by another flush (the rank's end):
/// no acknowledgement reached its sender, so the rows sent again are not counted. Until Dec 7, 2026 (this round) the
/// flush let go of them though its answer could not be sent, and they read 3.
#[tokio::test]
async fn rows_stored_after_their_stream_ended_unacknowledged_are_not_counted_when_sent_again() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..3).map(|n| step(n, 0.5)).collect());
    let mut first = open(&server, true).await;
    source.send(&mut first, 0, 3).await;
    wait_held(&server).await;
    drop(first);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while crate::support::rank_entry(&server.ingest, RUN)["stream"] == json!("open") {
        assert!(std::time::Instant::now() < deadline, "the stream never ended");
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let ingest = &server.ingest;
    ingest.folder_liveness(RUN, 0, Some("no beat file")).await.unwrap();
    ingest
        .folder_end(RUN, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
        .await
        .unwrap();
    let mut again = open(&server, true).await;
    source.send(&mut again, 0, 3).await;
    again.reply().await.unwrap();
    let entry = crate::support::rank_entry(ingest, RUN);
    assert!(entry.get("rows_not_newer").is_none(), "{entry}");
}

/// With a configured `flush_steps` above 4,000, the unacknowledged row map scales with `flush_steps` so 4,500
/// unacknowledged rows are not prematurely evicted and resent rows do not over-count; and the map's memory is
/// charged to the ingest quota (`buffered_bytes`) and released when acknowledged.
#[tokio::test]
async fn high_flush_steps_scales_unacknowledged_cap_and_charges_quota() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        flush_steps: 5_000,
        flush_interval: std::time::Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    let server = lane_aa3_support::start_with(dir.path(), config).await;
    let mut rows = server.ingest.folder_rows(RUN, 0).unwrap();
    let source = Source::plain((0..4500).map(|n| step(n, 0.5)).collect());
    for from in (0..4500).step_by(500) {
        put(&mut rows, &source, from, from + 500, &[]).await;
    }
    assert!(
        server.ingest.buffered_bytes() >= 4500 * 89,
        "unacknowledged map should be charged to quota: {}",
        server.ingest.buffered_bytes()
    );
    // Resending the earliest rows before acknowledgement does NOT over-count (not evicted at 4,000).
    put(&mut rows, &source, 0, 10, &[]).await;
    assert_eq!(counts(&server), [0, 0, 0]);
    rows.close().await.unwrap();
    assert_eq!(
        server.ingest.buffered_bytes(),
        0,
        "quota must return to 0 after flush and acknowledgement"
    );
}
