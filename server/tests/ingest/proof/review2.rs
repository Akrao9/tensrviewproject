//! The second independent review of lane S2 (Dec 5, 2026, at 1ec05f2e), moved here from its own program
//! (server/tests/review2_s2): attacks on the settlement of replays held against the buffer, the three additions on
//! Differs, the gzip line receipts, the checked arithmetic, the dedupe of the new finding kinds and the ledger's
//! growth. Five failed at 1ec05f2e; d2 and f4 follow the coordinator's decisions made after it (a member named with
//! another line count is refused; a dropped row of a batch with no attempt known refuses the batch, so f4 names its
//! sender's attempt), and f4 now asserts the ledger's bounds where it measured.

use crate::lane_aa3_support;

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::support::*;
use arrow::array::{ArrayRef, Int32Array, Int64Array, RecordBatch};
use serde_json::{json, Value};
use tensorquill_server::ingest::IngestConfig;
use tensorquill_server::proof::{hex, sha256, Place};

async fn wait_held(server: &lane_aa3_support::TestServer) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while server.ingest.held(RUN, 0).is_none() {
        assert!(Instant::now() < deadline, "the rows were never held");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn timed(seconds: u64) -> IngestConfig {
    IngestConfig {
        flush_steps: usize::MAX,
        flush_interval: Duration::from_secs(seconds),
        ..IngestConfig::default()
    }
}

/// Writes rows as the object name of the attempt, behind the server's back.
pub(super) fn plant(root: &std::path::Path, name: &str, batch: &RecordBatch) {
    let dir = attempt_dir(root, ATTEMPT);
    std::fs::create_dir_all(&dir).unwrap();
    let file = std::fs::File::create(dir.join(name)).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
}

fn send_empty(put: &mut lane_aa3_support::Put, metadata: &str) {
    let empty = RecordBatch::new_empty(schema(true));
    for mut message in arrow_flight::utils::batches_to_flight_data(&empty.schema(), [&empty])
        .unwrap()
        .into_iter()
        .skip(1)
    {
        message.app_metadata = metadata.to_string().into();
        put.push(message);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// A. An object that cannot be read: the decided rule is that its rows are unproven, recorded and acknowledged, and
// nothing is retried for ever. The flush path holds it; does the replay path?
// ---------------------------------------------------------------------------------------------------------------

/// The sender's acknowledgement of five rows judged unproven (their part's name holds an object that is not
/// Parquet) is lost, so it sends the same lines again with five new ones. Expected: an acknowledgement (five
/// unproven, five stored), as for the flush. Run: every such batch is UNAVAILABLE ("cannot read the store"), on the
/// same server and after a restart, so the five new rows are never stored and the sender cannot get past them.
#[tokio::test]
async fn a1_lines_sent_again_over_an_unreadable_object_are_judged_not_refused_for_ever() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), timed(1)).await;
    let source = Source::plain((0..10).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    wait_held(&server).await;
    std::fs::create_dir_all(attempt_dir(dir.path(), ATTEMPT)).unwrap();
    std::fs::write(
        attempt_dir(dir.path(), ATTEMPT).join("part-00000000-00000004.parquet"),
        b"not parquet",
    )
    .unwrap();
    let first = put.reply().await.expect("the timed flush acknowledges");
    assert_eq!(verdicts(&first), [0, 0, 0, 0, 0, 5], "{first}");
    // The same server: lines 0..10 again.
    source.send(&mut put, 0, 10).await;
    let again = put.reply().await;
    let mut said = vec![format!("same server: {again:?}")];
    server.ingest.shutdown().await.ok();
    drop(server);
    // After a restart.
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 10).await;
    let restarted = put.reply().await;
    said.push(format!("after a restart: {restarted:?}"));
    eprintln!("{said:#?}");
    let ok = |reply: &Result<Value, tonic::Status>| reply.as_ref().is_ok_and(|reply| reply.get("verdicts").is_some());
    assert!(ok(&again) && ok(&restarted), "{said:#?}");
}

// ---------------------------------------------------------------------------------------------------------------
// B. Settlement: what is recorded and acknowledged when the stream or the server goes before the flush.
// ---------------------------------------------------------------------------------------------------------------

/// A replay that conflicts with buffered rows, and the stream is cut before the flush: no acknowledgement reaches
/// that sender, and the shutdown's flush still records the five conflicts.
#[tokio::test]
async fn b2_a_stream_cut_before_the_flush_leaves_its_held_conflicts_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let other = Source::plain((0..5).map(|n| step(n, 0.9)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    wait_held(&server).await;
    other.send(&mut put, 0, 5).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    drop(put);
    tokio::time::sleep(Duration::from_millis(300)).await;
    server.ingest.shutdown().await.unwrap();
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 5, "{found:?}");
    assert!(
        found.iter().all(|finding| finding["kind"] == json!("conflict")),
        "{found:?}"
    );
}

/// The same, with the part's name holding an object of only step 0 as sent: the buffered rows 1..4 and the held
/// replays of them are late, step 0 replayed; recorded though the stream that sent the replays is gone.
#[tokio::test]
async fn b3_a_stream_cut_before_a_flush_that_meets_differs_leaves_its_findings_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), timed(1)).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    wait_held(&server).await;
    source.send(&mut put, 0, 5).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    drop(put);
    plant(dir.path(), "part-00000000-00000004.parquet", &batch(&source.rows(0..1)));
    tokio::time::sleep(Duration::from_millis(2500)).await;
    let found = findings(dir.path(), ATTEMPT);
    let late: Vec<i64> = found
        .iter()
        .filter(|finding| finding["kind"] == json!("late"))
        .map(|finding| finding["step"].as_i64().unwrap())
        .collect();
    assert_eq!(late, vec![1, 2, 3, 4], "{found:?}");
    server.ingest.shutdown().await.unwrap();
}

/// Two streams of one rank interleaved: A's rows held, B's conflicting replay of them, then A sends more and ends.
/// A's acknowledgement counts its own rows; B's conflicts are recorded once the part is stored, though B's
/// acknowledgement went with A's taking the rank.
#[tokio::test]
async fn b4_two_streams_interleaved_record_the_other_stream_s_held_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..10).map(|n| step(n, 0.5)).collect());
    let other = Source::plain((0..5).map(|n| step(n, 0.9)).collect());
    let mut a = open(&server, true).await;
    source.send(&mut a, 0, 5).await;
    wait_held(&server).await;
    let mut b = open(&server, true).await;
    other.send(&mut b, 0, 5).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    source.send(&mut a, 5, 10).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let replies = finish(a).await;
    eprintln!("A: {replies:?}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 5, "{found:?}");
    let b_replies = finish(b).await;
    eprintln!("B: {b_replies:?}");
    // No reply to B counts a row it did not have judged.
    assert!(summed(&b_replies).iter().sum::<u64>() <= 5, "{b_replies:?}");
}

// ---------------------------------------------------------------------------------------------------------------
// C. The three Differs additions: a hashed replay held against the buffer, judged against an object with no hash.
// ---------------------------------------------------------------------------------------------------------------

/// The part's name holds the same five rows written without the proof columns, behind the server's back. The
/// buffered rows are compared row by row (replayed); the same lines sent again and held with them are not (their
/// row is not kept when they carry a hash): unproven. The same row, two verdicts.
#[tokio::test]
async fn c1_a_hashed_replay_held_against_the_buffer_is_unproven_where_the_buffered_row_is_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    wait_held(&server).await;
    source.send(&mut put, 0, 5).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    plant(dir.path(), "part-00000000-00000004.parquet", &plain_batch(&source.recs));
    let replies = finish(put).await;
    eprintln!("{:?}", summed(&replies));
    assert_eq!(summed(&replies), [0, 10, 0, 0, 0, 0], "{replies:?}");
}

// ---------------------------------------------------------------------------------------------------------------
// D. Gzip members taken in part.
// ---------------------------------------------------------------------------------------------------------------

fn member_row(step_no: i64, line: i32, lines: i32, start: i64, end: i64) -> Row {
    let rec = step(step_no, 0.5);
    let text = rec.line();
    Row {
        hash: Some(sha256(&text[..text.len() - 1])),
        place: Some(Place {
            start,
            end,
            line,
            lines,
        }),
        rec,
    }
}

fn member_meta(start: i64, end: i64, skipped: Value) -> String {
    v3_metadata(start, end, &hex(&sha256(b"a gzip source")), skipped)
}

/// A member's lines arriving out of order, across batches and a restart, one of them twice, are joined into the
/// member's range once each is in, and the line receipts go.
#[tokio::test]
async fn d1_member_lines_out_of_order_across_a_restart_join_once() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    put.send_meta(
        batch(&[member_row(0, 2, 3, 0, 100)]),
        &member_meta(0, 100, json!([[0, 100, 0], [0, 100, 1]])),
    )
    .await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [1, 0, 0, 0, 0, 0]);
    // The same line again: replayed, no second receipt.
    put.send_meta(
        batch(&[member_row(0, 2, 3, 0, 100)]),
        &member_meta(0, 100, json!([[0, 100, 0], [0, 100, 1]])),
    )
    .await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [0, 1, 0, 0, 0, 0]);
    drop(put);
    server.ingest.shutdown().await.unwrap();
    drop(server);
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    put.send_meta(
        batch(&[member_row(1, 0, 3, 0, 100)]),
        &member_meta(0, 100, json!([[0, 100, 1], [0, 100, 2]])),
    )
    .await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [1, 0, 0, 0, 0, 0]);
    put.send_meta(
        batch(&[member_row(2, 1, 3, 0, 100)]),
        &member_meta(0, 100, json!([[0, 100, 0], [0, 100, 2]])),
    )
    .await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [1, 0, 0, 0, 0, 0]);
    let entries = ledger_entries(dir.path(), ATTEMPT);
    eprintln!("{entries:#?}");
    let last = entries.last().unwrap();
    let source = hex(&sha256(b"a gzip source"));
    assert_eq!(last["receipts"][&source], json!([[0, 100]]), "{last}");
    // The lines are folded: a reader of the whole ledger holds no line receipt of the member.
    drop(put);
    server.ingest.shutdown().await.unwrap();
    let ledger = tensorquill_server::ledger::Ledger::open(
        &tensorquill_server::storage::Storage::new(
            Arc::new(object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap()),
            "".into(),
        ),
        RUN,
        0,
        ATTEMPT,
        tensorquill_server::ledger::Writer::new("0123456789abcdef0123456789abcdef", "x"),
    )
    .await
    .unwrap();
    assert!(
        ledger.state().receipt_lines.is_empty(),
        "{:?}",
        ledger.state().receipt_lines
    );
    assert_eq!(ledger.state().receipts[&source], vec![[0, 100]]);
}

/// A liar: one batch says the member [0, 100) has three lines (a row of line 0, lines 1 and 2 skipped), a later one
/// says two. Decided after the review: the later batch is refused whole (INVALID_ARGUMENT naming source_lines), so no
/// join takes the member whole, and line 2 of three, sent later and stored nowhere, is late.
#[tokio::test]
async fn d2_a_member_whose_line_count_differs_between_batches_is_refused_and_its_missing_line_is_late() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    put.send_meta(
        batch(&[member_row(10, 0, 3, 0, 100)]),
        &member_meta(0, 100, json!([[0, 100, 1], [0, 100, 2]])),
    )
    .await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [1, 0, 0, 0, 0, 0]);
    put.send_meta(
        batch(&[member_row(20, 1, 2, 0, 100)]),
        &member_meta(0, 100, json!([[0, 100, 0]])),
    )
    .await;
    let said = put.reply().await.expect("the refusal before the status");
    assert_eq!(said["refused"]["column"], json!("source_lines"), "{said}");
    let status = put.reply().await.expect_err("refused");
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    // Line 2 of three, as step 5: below the watermark, stored nowhere.
    let mut put = open(&server, true).await;
    put.send_meta(
        batch(&[member_row(5, 2, 3, 0, 100)]),
        &member_meta(0, 100, json!([[0, 100, 0], [0, 100, 1]])),
    )
    .await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 0, 0, 0, 1, 0], "late expected: {reply}");
}

// ---------------------------------------------------------------------------------------------------------------
// E. Extreme integers through a real DoPut (a debug build: overflow panics).
// ---------------------------------------------------------------------------------------------------------------

async fn outcome(put: &mut lane_aa3_support::Put) -> String {
    let mut said = Vec::new();
    for _ in 0..2 {
        match tokio::time::timeout(Duration::from_secs(5), put.reply()).await {
            Ok(Ok(reply)) => {
                let refused = reply.get("refused").is_some();
                said.push(format!("reply {reply}"));
                if !refused {
                    break;
                }
            }
            Ok(Err(status)) => {
                said.push(format!("status {:?} {}", status.code(), status.message()));
                break;
            }
            Err(_) => {
                said.push("no reply in 5 s".into());
                break;
            }
        }
    }
    said.join(" / ")
}

fn with_places(
    rows: usize,
    starts: Vec<i64>,
    ends: Vec<i64>,
    lines: Vec<i32>,
    counts: Vec<i32>,
    steps: Vec<i64>,
) -> RecordBatch {
    let source = Source::plain((0..rows as i64).map(|n| step(n, 0.5)).collect());
    let base = batch(&source.rows(0..rows));
    let mut columns: Vec<ArrayRef> = base.columns().to_vec();
    columns[4] = Arc::new(Int64Array::from(steps));
    columns[11] = Arc::new(Int64Array::from(starts));
    columns[12] = Arc::new(Int64Array::from(ends));
    columns[13] = Arc::new(Int32Array::from(lines));
    columns[14] = Arc::new(Int32Array::from(counts));
    RecordBatch::try_new(base.schema(), columns).unwrap()
}

#[tokio::test]
async fn e1_extreme_integers_in_the_metadata_and_the_place_columns_never_panic() {
    let (min, max) = (i64::MIN, i64::MAX);
    let id = hex(&sha256(b"x"));
    let meta = |start: Option<i64>, end: i64, base: Option<i64>, skipped: Value| {
        let mut value = json!({"schema_version": 3, "run_id": RUN, "rank": 0, "end_byte_offset": end,
            "source_id": id, "skipped": skipped});
        if let Some(start) = start {
            value["start_byte_offset"] = json!(start);
        }
        if let Some(base) = base {
            value["source_base"] = json!(base);
        }
        value.to_string()
    };
    let one = |start: i64, end: i64, line: i32, lines: i32, step: i64| {
        with_places(1, vec![start], vec![end], vec![line], vec![lines], vec![step])
    };
    let cases: Vec<(&str, Option<RecordBatch>, String)> = vec![
        (
            "start max end min",
            Some(one(0, 1, 0, 1, 0)),
            meta(Some(max), min, None, json!([])),
        ),
        (
            "start min, place at min",
            Some(one(min, min + 1, 0, 1, 0)),
            meta(Some(min), min + 1, None, json!([])),
        ),
        (
            "place max",
            Some(one(max - 1, max, 0, 1, 0)),
            meta(Some(max - 1), max, None, json!([])),
        ),
        (
            "base max start max end min",
            Some(one(0, 1, 0, 1, 0)),
            meta(Some(max), min, Some(max), json!([])),
        ),
        (
            "base min",
            Some(one(0, 1, 0, 1, 0)),
            meta(Some(0), 1, Some(min), json!([])),
        ),
        (
            "base start, end min",
            Some(one(0, 1, 0, 1, 0)),
            meta(Some(5), min, Some(5), json!([])),
        ),
        (
            "lines i32 max",
            Some(one(0, 1, i32::MAX - 1, i32::MAX, 0)),
            meta(Some(0), 1, None, json!([])),
        ),
        (
            "lines i32 min",
            Some(one(0, 1, i32::MIN, i32::MIN, 0)),
            meta(Some(0), 1, None, json!([])),
        ),
        (
            "step i64 max",
            Some(one(0, 1, 0, 1, max)),
            meta(Some(0), 1, None, json!([])),
        ),
        (
            "skipped whole i64",
            None,
            meta(Some(min), max, None, json!([[min, max]])),
        ),
        (
            "skipped line past i32",
            None,
            meta(Some(0), 10, None, json!([[0, 10, 2147483648i64]])),
        ),
        ("skipped reversed", None, meta(Some(0), 10, None, json!([[10, 0]]))),
        ("empty start=end=min", None, meta(Some(min), min, Some(max), json!([]))),
        ("empty no start end -1", None, meta(None, -1, None, json!([]))),
        ("empty no start end min", None, meta(None, min, None, json!([]))),
        (
            "rows end -1",
            Some(one(0, 1, 0, 1, 0)),
            meta(Some(0), -1, None, json!([])),
        ),
        (
            "keepalive min",
            None,
            json!({"schema_version": 3, "run_id": RUN, "rank": 0, "end_byte_offset": 0, "keepalive": min}).to_string(),
        ),
        (
            "skipped huge list",
            None,
            meta(
                Some(0),
                200_000,
                None,
                Value::Array((0..100_000).map(|i| json!([2 * i, 2 * i + 2])).collect()),
            ),
        ),
    ];
    let mut said = Vec::new();
    let mut bad = Vec::new();
    for (name, rows, metadata) in cases {
        let dir = tempfile::tempdir().unwrap();
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        match rows {
            Some(rows) => put.send_meta(rows, &metadata).await,
            None => send_empty(&mut put, &metadata),
        }
        let got = outcome(&mut put).await;
        if got.contains("Internal") || got.contains("Unknown") || got.contains("panic") || got.contains("no reply") {
            bad.push(format!("{name}: {got}"));
        }
        said.push(format!("{name}: {}", got.chars().take(300).collect::<String>()));
        server.ingest.shutdown().await.ok();
    }
    eprintln!("{said:#?}");
    assert!(bad.is_empty(), "{bad:#?}");
}

// ---------------------------------------------------------------------------------------------------------------
// F. Dedupe of the new kinds on resend, and the ledger's growth.
// ---------------------------------------------------------------------------------------------------------------

fn with_null_step(source: &Source, rows: std::ops::Range<usize>, null: &[usize]) -> RecordBatch {
    let whole = batch(&source.rows(rows.clone()));
    let mut columns: Vec<ArrayRef> = whole.columns().to_vec();
    columns[4] = Arc::new(Int64Array::from(
        rows.clone()
            .map(|i| (!null.contains(&i)).then_some(i as i64))
            .collect::<Vec<_>>(),
    ));
    RecordBatch::try_new(whole.schema(), columns).unwrap()
}

/// A batch with a row dropped for a null step, resent 200 times: one finding, and no entry past the first.
#[tokio::test]
async fn f1_a_dropped_row_resent_200_times_adds_no_entry() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    for _ in 0..200 {
        put.send_meta(with_null_step(&source, 0..5, &[2]), &source.metadata(0, 5, &[]))
            .await;
        let reply = put.reply().await.unwrap();
        assert_eq!(dropped(&reply), 1, "{reply}");
    }
    assert_eq!(findings(dir.path(), ATTEMPT).len(), 1);
    let entries = ledger_entries(dir.path(), ATTEMPT).len();
    eprintln!("entries after 200 resends: {entries}");
    assert!(entries <= 2, "{entries}");
}

/// Rows stored with their record_version, sent again by a sender whose rows have the proof columns and no
/// record_version: unproven, 200 times; one finding a row, no entry past the first. (Until Dec 6, 2026 the rows were
/// stored by a sender of metadata version 2, with no hash, which the server no longer takes; the rows cannot be
/// compared for the column one side lacks, hashed or not.)
#[tokio::test]
async fn f2_unproven_rows_resent_200_times_add_no_entry() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [5, 0, 0, 0, 0, 0]);
    drop(put);
    let full = batch(&source.rows(0..5));
    let keep: Vec<usize> = (0..full.num_columns())
        .filter(|i| full.schema().field(*i).name() != "record_version")
        .collect();
    let without = full.project(&keep).unwrap();
    let mut put = lane_aa3_support::open(&server.address, RUN, 0, without.schema()).await;
    for round in 0..200 {
        put.send_meta(without.clone(), &source.metadata(0, 5, &[])).await;
        let reply = put.reply().await.unwrap();
        if round == 0 {
            eprintln!("{reply}");
        }
        assert_eq!(verdicts(&reply), [0, 0, 0, 0, 0, 5], "{reply}");
    }
    assert_eq!(findings(dir.path(), ATTEMPT).len(), 5);
    let entries = ledger_entries(dir.path(), ATTEMPT).len();
    eprintln!("entries after 200 resends: {entries}");
    assert!(entries <= 3, "{entries}");
}

/// A conflicting batch resent 200 times adds no entry past the first (the first review's check, rerun).
#[tokio::test]
async fn f3_a_conflicting_batch_resent_200_times_adds_no_entry() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let other = Source::plain((0..5).map(|n| step(n, 0.9)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    put.reply().await.unwrap();
    let before = ledger_entries(dir.path(), ATTEMPT).len();
    for _ in 0..200 {
        other.send(&mut put, 0, 5).await;
        assert_eq!(verdicts(&put.reply().await.unwrap()), [0, 0, 5, 0, 0, 0]);
    }
    assert_eq!(ledger_entries(dir.path(), ATTEMPT).len(), before + 1);
}

/// What 20,000 findings cost (rows dropped for a null step, each its own finding, in 40 batches of 500, the sender
/// naming its attempt): decided after the review, the largest ledger entry stays under three batches' findings, an
/// append's time does not grow, the ledger's state after an open holds about one checkpoint's findings, and after a
/// restart the same 40 batches sent again add no entry.
#[tokio::test]
async fn f4_twenty_thousand_findings_keep_the_ledger_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let source = Source::plain((0..20_000).map(|n| step(n, 0.5)).collect());
    let meta = |from: usize, to: usize| {
        let mut metadata: Value = serde_json::from_str(&source.metadata(from, to, &[])).unwrap();
        metadata["sender_attempt"] = json!(ATTEMPT);
        metadata.to_string()
    };
    let mut times = Vec::new();
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        for chunk in 0..40 {
            let (from, to) = (chunk * 500, chunk * 500 + 500);
            let nulls: Vec<usize> = (from..to).collect();
            let started = Instant::now();
            put.send_meta(with_null_step(&source, from..to, &nulls), &meta(from, to))
                .await;
            let reply = put.reply().await.unwrap();
            times.push(started.elapsed().as_secs_f64());
            assert_eq!(dropped(&reply), 500, "{reply}");
        }
    }
    let ledger = attempt_dir(dir.path(), ATTEMPT).join("ledger");
    let mut sizes: Vec<u64> = std::fs::read_dir(&ledger)
        .unwrap()
        .map(|entry| entry.unwrap().metadata().unwrap().len())
        .collect();
    sizes.sort();
    let entries = sizes.len();
    let one_batch = serde_json::to_vec(&ledger_entries(dir.path(), ATTEMPT)[0]["findings"])
        .unwrap()
        .len() as u64;
    eprintln!(
        "entries {entries}, largest {} bytes, one batch's findings {one_batch} bytes",
        sizes.last().unwrap()
    );
    assert!(*sizes.last().unwrap() < 3 * one_batch, "{sizes:?}");
    let first: f64 = times[..5].iter().sum();
    let last: f64 = times[35..].iter().sum();
    eprintln!("5 first batches {first:.3} s, 5 last {last:.3} s");
    assert!(last < 3.0 * first + 0.5, "{times:?}");
    let opened = tensorquill_server::ledger::Ledger::open(
        &tensorquill_server::storage::Storage::new(
            Arc::new(object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap()),
            "".into(),
        ),
        RUN,
        0,
        ATTEMPT,
        tensorquill_server::ledger::Writer::new("0123456789abcdef0123456789abcdef", "x"),
    )
    .await
    .unwrap();
    assert!(
        opened.state().findings.len() <= 1_500,
        "{}",
        opened.state().findings.len()
    );
    assert_eq!(opened.state().totals.findings.dropped, 20_000);
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    for chunk in 0..40 {
        let (from, to) = (chunk * 500, chunk * 500 + 500);
        let nulls: Vec<usize> = (from..to).collect();
        put.send_meta(with_null_step(&source, from..to, &nulls), &meta(from, to))
            .await;
        assert_eq!(dropped(&put.reply().await.unwrap()), 500);
    }
    assert_eq!(
        std::fs::read_dir(&ledger).unwrap().count(),
        entries,
        "a resend of all 20,000 adds no entry"
    );
}

// ---------------------------------------------------------------------------------------------------------------
// G. The real binary: a crash (SIGKILL) before the flush, the memory of held replays and of keep-alives.
// ---------------------------------------------------------------------------------------------------------------

struct Bin {
    child: std::process::Child,
    address: String,
    _state: tempfile::TempDir,
}

impl Bin {
    fn start(store: &std::path::Path, extra: &[&str]) -> Bin {
        use std::io::{BufRead, BufReader};
        let state = tempfile::tempdir().unwrap();
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .env("XDG_STATE_HOME", state.path())
            .env("XDG_CACHE_HOME", state.path().join("cache"))
            .args(["--listen", "127.0.0.1:0", "--watchdog-seconds", "0"])
            .args(extra)
            .arg("--store")
            .arg(store)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.as_mut().unwrap())
            .read_line(&mut line)
            .unwrap();
        let address = line
            .trim()
            .strip_prefix("tensorquill-server listening on ")
            .unwrap_or_else(|| panic!("{line:?}"))
            .to_string();
        Bin {
            child,
            address: format!("http://{address}"),
            _state: state,
        }
    }

    fn rss_kib(&self) -> u64 {
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &self.child.id().to_string()])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).trim().parse().unwrap_or(0)
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Bin {
    fn drop(&mut self) {
        self.kill();
    }
}

const HELD: [&str; 4] = ["--flush-steps", "1000000", "--flush-seconds", "3600"];

/// A replay that conflicts with buffered rows, then SIGKILL before the flush: nothing stored, nothing receipted,
/// no acknowledgement; after the restart the original lines are stored and the conflicting ones are conflicts.
#[tokio::test]
async fn g1_sigkill_before_the_flush_leaves_nothing_receipted_and_the_resend_is_judged() {
    let dir = tempfile::tempdir().unwrap();
    let mut bin = Bin::start(dir.path(), &HELD);
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let other = Source::plain((0..5).map(|n| step(n, 0.9)).collect());
    let mut put = lane_aa3_support::open(&bin.address, RUN, 0, schema(true)).await;
    source.send(&mut put, 0, 5).await;
    other.send(&mut put, 0, 5).await;
    tokio::time::sleep(Duration::from_millis(800)).await;
    bin.kill();
    assert!(
        objects(dir.path(), ATTEMPT).is_empty(),
        "{:?}",
        objects(dir.path(), ATTEMPT)
    );
    let entries = ledger_entries(dir.path(), ATTEMPT);
    assert!(
        entries
            .iter()
            .all(|entry| entry["receipts"] == json!({}) && entry["findings"].as_array().is_none_or(Vec::is_empty)),
        "{entries:?}"
    );
    let reply = put.reply().await;
    assert!(
        reply.as_ref().is_err() || reply.as_ref().unwrap().get("verdicts").is_none(),
        "{reply:?}"
    );
    drop(put);
    let bin = Bin::start(dir.path(), &[]);
    let mut put = lane_aa3_support::open(&bin.address, RUN, 0, schema(true)).await;
    source.send(&mut put, 0, 5).await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [5, 0, 0, 0, 0, 0]);
    other.send(&mut put, 0, 5).await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [0, 0, 5, 0, 0, 0]);
    assert_eq!(findings(dir.path(), ATTEMPT).len(), 5);
}

/// After an unreadable object met under a part's name (its rows unproven, acknowledged), a restart: a batch of new
/// rows only (no replay) of the same attempt. Expected: stored. Run: see the message.
#[tokio::test]
async fn g2_after_a_restart_new_rows_of_an_attempt_with_an_unreadable_object_are_stored() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), timed(1)).await;
    let source = Source::plain((0..10).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    wait_held(&server).await;
    std::fs::create_dir_all(attempt_dir(dir.path(), ATTEMPT)).unwrap();
    std::fs::write(
        attempt_dir(dir.path(), ATTEMPT).join("part-00000000-00000004.parquet"),
        b"not parquet",
    )
    .unwrap();
    assert_eq!(verdicts(&put.reply().await.unwrap()), [0, 0, 0, 0, 0, 5]);
    // New rows on the same server are stored.
    source.send(&mut put, 5, 7).await;
    let same = put.reply().await;
    eprintln!("same server, new rows: {same:?}");
    drop(put);
    server.ingest.shutdown().await.ok();
    drop(server);
    let mut bin = Bin::start(dir.path(), &[]);
    let mut put = lane_aa3_support::open(&bin.address, RUN, 0, schema(true)).await;
    source.send(&mut put, 7, 10).await;
    let restarted = put.reply().await;
    eprintln!("after a restart, new rows only: {restarted:?}");
    bin.kill();
    assert!(
        restarted.as_ref().is_ok_and(|reply| reply.get("verdicts").is_some()),
        "{restarted:?}"
    );
}

/// Records `steps`, each with a key `pad` of `width` bytes, as one file.
fn wide(steps: std::ops::Range<i64>, width: usize) -> Source {
    let pad = "x".repeat(width);
    let recs: Vec<Rec> = steps.map(|n| step(n, 0.5)).collect();
    let lines = recs
        .iter()
        .map(|rec| {
            format!(
                "{{\"run_id\":\"{RUN}\",\"rank\":0,\"attempt\":{ATTEMPT},\"step\":{},\"loss\":0.5,\"pad\":\"{pad}\"}}\n",
                rec.step
            )
            .into_bytes()
        })
        .collect();
    Source::from_lines(recs, lines)
}

/// What waits in memory for a flush is bounded by the quota (decided Dec 5, 2026; at 1ec05f2e held replays were
/// neither counted in the quota nor bounded, +328 MiB): 50 rows of 20 KB buffered (1 MB, quota 16 MiB), then
/// the same batch sent again N times while the rows wait. Prints the binary's RSS before and after. (Until Dec 6,
/// 2026 the batch was of metadata version 2, which the server no longer takes, with an end one byte further each
/// time; a batch's places now tile its range, so each resend is the same lines at the same place. A replay held now
/// carries its hash and place, so it holds far less than the unhashed rows that grew the server by 112 MiB with
/// the charge taken out: on an Apple M1 Pro, Dec 6, 2026, the RSS grew 33 MiB with the charge and 32 MiB without it,
/// so this measure no longer fails when held replays are not charged; round3's
/// `replays_held_against_the_buffer_are_charged_to_the_quota` does.)
#[tokio::test]
async fn g3_replays_held_against_the_buffer_are_bounded_by_the_quota() {
    let dir = tempfile::tempdir().unwrap();
    let rounds: usize = std::env::var("REVIEW_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    // REVIEW_FLUSH_STEPS=1 is the control: the rows are stored at once, so the resends are judged against the part and
    // held by nothing.
    let steps = std::env::var("REVIEW_FLUSH_STEPS").unwrap_or_else(|_| "1000000".into());
    let bin = Bin::start(
        dir.path(),
        &[
            "--flush-steps",
            &steps,
            "--flush-seconds",
            "3600",
            "--quota-mib",
            "16",
            "--no-fsync",
        ],
    );
    let source = wide(0..50, 20_000);
    let rows = converted(&source, 0, 50);
    let metadata = source.metadata(0, 50, &[]);
    let mut put = lane_aa3_support::open(&bin.address, RUN, 0, rows.schema()).await;
    put.send_meta(rows.clone(), &metadata).await;
    tokio::time::sleep(Duration::from_millis(1000)).await;
    let before = bin.rss_kib();
    let started = Instant::now();
    for _ in 0..rounds {
        put.send_meta(rows.clone(), &metadata).await;
    }
    // A keep-alive answered only once every batch before it is taken (read in order).
    let mut last = 0;
    for _ in 0..600 {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let now = bin.rss_kib();
        if now == last {
            break;
        }
        last = now;
    }
    let after = bin.rss_kib();
    eprintln!(
        "held replays: {rounds} resends of 50 x 20 KB rows, quota 16 MiB: RSS {before} KiB -> {after} KiB ({:+} MiB) in {:?}",
        (after as i64 - before as i64) / 1024,
        started.elapsed()
    );
    let replies = put.finish().await;
    eprintln!("acknowledged: {}", replies.last().unwrap_or(&json!(null)));
    eprintln!("RSS after the flush: {} KiB", bin.rss_kib());
    // What waits for the flush is to be bounded by the quota (16 MiB), with room for the process's own growth.
    assert!(
        after < before + 64 * 1024,
        "held replays grew the server by {} MiB past a 16 MiB quota",
        (after - before) / 1024
    );
}

/// 100,000 keep-alives on one stream whose answers are never read: RSS before and after.
#[tokio::test]
async fn g4_a_keepalive_flood_not_read_measure() {
    let dir = tempfile::tempdir().unwrap();
    let bin = Bin::start(dir.path(), &["--no-fsync"]);
    let mut put = lane_aa3_support::open(&bin.address, RUN, 0, schema(true)).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let before = bin.rss_kib();
    let empty = RecordBatch::new_empty(schema(true));
    let template = arrow_flight::utils::batches_to_flight_data(&empty.schema(), [&empty])
        .unwrap()
        .into_iter()
        .nth(1)
        .unwrap();
    for k in 0..100_000i64 {
        let mut message = template.clone();
        message.app_metadata =
            format!("{{\"schema_version\":3,\"run_id\":\"{RUN}\",\"rank\":0,\"end_byte_offset\":0,\"keepalive\":{k}}}")
                .into();
        put.push(message);
    }
    let mut last = 0;
    for _ in 0..120 {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let now = bin.rss_kib();
        if now == last {
            break;
        }
        last = now;
    }
    let after = bin.rss_kib();
    eprintln!("keep-alive flood: 100000 not read: RSS {before} KiB -> {after} KiB");
    drop(put);
}

// ---------------------------------------------------------------------------------------------------------------
// H. The first review's checks, rerun on the changed code.
// ---------------------------------------------------------------------------------------------------------------

#[cfg(unix)]
fn set_mode(path: &std::path::Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

/// The ledger's append fails (its folder read-only): no acknowledgement. Then a crash (SIGKILL) with the folder
/// still read-only; after the restart (the folder writable) the same lines sent again are replayed against the part
/// that was stored, receipted, and the part is in the ledger once.
#[cfg(unix)]
#[tokio::test]
async fn h1_an_append_that_fails_then_a_crash_then_the_resend() {
    let dir = tempfile::tempdir().unwrap();
    let mut bin = Bin::start(dir.path(), &[]);
    let source = Source::plain((0..10).map(|n| step(n, 0.5)).collect());
    let mut put = lane_aa3_support::open(&bin.address, RUN, 0, schema(true)).await;
    source.send(&mut put, 0, 5).await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [5, 0, 0, 0, 0, 0]);
    let ledger = attempt_dir(dir.path(), ATTEMPT).join("ledger");
    set_mode(&ledger, 0o555);
    source.send(&mut put, 5, 10).await;
    // No acknowledgement: the append fails at the flush (here the timed flush, 10 s), and the stream stays open.
    let failed = tokio::time::timeout(Duration::from_secs(15), put.reply()).await;
    eprintln!("append failing: {failed:?}");
    assert!(failed.is_err() || failed.as_ref().unwrap().is_err(), "{failed:?}");
    bin.kill();
    set_mode(&ledger, 0o755);
    eprintln!("objects after the crash: {:?}", objects(dir.path(), ATTEMPT));
    let bin = Bin::start(dir.path(), &[]);
    let mut put = lane_aa3_support::open(&bin.address, RUN, 0, schema(true)).await;
    source.send(&mut put, 5, 10).await;
    let reply = put.reply().await.unwrap();
    eprintln!("resend after restart: {reply}");
    assert_eq!(verdicts(&reply), [0, 5, 0, 0, 0, 0], "{reply}");
    let entries = ledger_entries(dir.path(), ATTEMPT);
    let listed: Vec<String> = entries
        .iter()
        .flat_map(|entry| entry["files"].as_array().cloned().unwrap_or_default())
        .map(|file| file["key"].as_str().unwrap().to_string())
        .collect();
    eprintln!(
        "files listed: {listed:?}; receipts: {}",
        entries.last().unwrap()["receipts"]
    );
    let mut once = listed.clone();
    once.sort();
    once.dedup();
    assert_eq!(once.len(), listed.len(), "{listed:?}");
    let ranges: Vec<Value> = entries
        .iter()
        .flat_map(|entry| {
            entry["receipts"][source.source_id()]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    assert_eq!(
        ranges,
        vec![
            json!([0, source.starts[5]]),
            json!([source.starts[5], source.starts[10]])
        ]
    );
}

/// The timer retries an interrupted ledger append and acknowledges the open stream without any new input.
#[cfg(unix)]
#[tokio::test]
async fn timer_retries_failed_ledger_append_on_idle_stream() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), timed(1)).await;
    let source = Source::plain((0..10).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    assert_eq!(put.ack().await, source.starts[5]);

    let ledger = attempt_dir(dir.path(), ATTEMPT).join("ledger");
    set_mode(&ledger, 0o555);
    source.send(&mut put, 5, 10).await;
    let stored = tokio::time::timeout(Duration::from_secs(5), async {
        while objects(dir.path(), ATTEMPT).len() < 2 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // Wait for the rank lock so the append which follows the visible Parquet write has finished.
        server.ingest.flush_due().await;
    })
    .await;
    let entries_before_recovery = ledger_entries(dir.path(), ATTEMPT);
    let reply_before_recovery = tokio::time::timeout(Duration::from_millis(100), put.reply()).await;
    set_mode(&ledger, 0o755);
    stored.expect("the timer writes the part while the ledger is read-only");
    assert_eq!(entries_before_recovery.len(), 1);
    assert!(reply_before_recovery.is_err(), "{reply_before_recovery:?}");

    let reply = tokio::time::timeout(Duration::from_secs(5), put.reply())
        .await
        .expect("the timer retries after the ledger becomes writable")
        .expect("an acknowledgement");
    assert_eq!(reply["end_byte_offset"], source.starts[10]);
    assert_eq!(verdicts(&reply), [5, 0, 0, 0, 0, 0]);
    assert_eq!(objects(dir.path(), ATTEMPT).len(), 2);
    assert_eq!(ledger_entries(dir.path(), ATTEMPT).len(), 2);
}

/// A part stored with its receipts whose step 2 is taken out behind the server's back: after a restart, line 2 sent
/// again is a gap (the receipt says it was taken), recorded.
#[tokio::test]
async fn h2_a_step_missing_inside_a_receipted_part_is_a_gap() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    put.reply().await.unwrap();
    drop(put);
    server.ingest.shutdown().await.unwrap();
    drop(server);
    let name = objects(dir.path(), ATTEMPT)[0].clone();
    let rows = read_object(dir.path(), ATTEMPT, &name);
    let keep = arrow::array::BooleanArray::from(vec![true, true, false, true, true]);
    plant(
        dir.path(),
        &name,
        &arrow::compute::filter_record_batch(&rows, &keep).unwrap(),
    );
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    put.send_meta(batch(&source.rows(2..3)), &source.metadata(2, 3, &[]))
        .await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 0, 0, 1, 0, 0], "{reply}");
}

/// One batch of three runs of attempts, A (lines 0..4, steps 0..3), B (lines 4..8, steps 0..3), A again (lines
/// 8..12, steps 0..3, the same records as lines 0..4 but at other places): A's rows are flushed when B's begin; the
/// third run is judged against the stored part, a conflict by place. Counted once each.
#[tokio::test]
async fn h3_attempts_interleaved_in_one_batch_are_each_counted_once() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let b = ATTEMPT + 1;
    let recs: Vec<Rec> = (0..4)
        .map(|n| step(n, 0.5))
        .chain((0..4).map(|n| Rec {
            attempt: b,
            ..step(n, 0.5)
        }))
        .chain((0..4).map(|n| step(n, 0.5)))
        .collect();
    let source = Source::plain(recs);
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 12).await;
    let replies = finish(put).await;
    eprintln!("{replies:?}");
    assert_eq!(summed(&replies), [8, 0, 4, 0, 0, 0], "{replies:?}");
    eprintln!("{:?}", findings(dir.path(), ATTEMPT));
}
