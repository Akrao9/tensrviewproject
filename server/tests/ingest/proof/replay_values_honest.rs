//! Lane S3 (Dec 5, 2026), what must not change now that the values of every replay are compared: an honest replay
//! (the same lines sent again, as the sender makes their rows) reads `replayed`, with no conflict and nothing unproven,
//! however it comes: a reconnect that sends a batch again, after a restart, against rows still in the buffer, for
//! scalar rows, in one batch that meets both the buffer and a stored part, and in each row layout against itself.
//! Rows of the other layout under the same hash cannot be compared: unproven, never a conflict. The lines are of
//! protocol 5's whole layout (layers, maps, lists, NaN, -0.0, JSON text), made rows by the folder route's converter as
//! the sender makes them. Run on an Apple M1 Pro, Dec 5, 2026. Tests only.

use std::time::Duration;

use serde_json::Value;
use tensorquill_server::ingest::IngestConfig;

use super::support::*;
use crate::lane_aa3_support::{self, Put, TestServer};

const HEAD: &str = r#""run_id":"run-proof","rank":0,"attempt":1733000000000"#;

/// A step record as a capture writes one: layers, maps, a list, a NaN and a -0.0, and a key of its own.
fn rich_line(step: i64) -> Vec<u8> {
    let x = 1.0 + step as f64 / 1000.0;
    format!(
        r#"{{"schema_version":1,{HEAD},"step":{step},"ts":{ts},"layers":{{"l0":{{"mean":{x},"std":-0.0,"abs_max":NaN,"zero_frac":0.1}},"l1":{{"mean":0.30000000000000004,"std":2.5,"abs_max":Infinity,"zero_frac":0.0}}}},"grad_norm":{g},"grad_norms":{{"l0.weight":{x},"l1.weight":NaN}},"lr":[0.001,5e-324],"scalars":{{"loss":{x},"acc":-0.0}},"custom":{{"z":[1,{{"b":null}}],"a":"x"}}}}"#,
        ts = 1_700_000_000.0 + step as f64,
        g = 0.75 * x,
    )
    .into_bytes()
    .into_iter()
    .chain(*b"\n")
    .collect()
}

/// A scalar-only record of seq `seq`.
fn rich_scalar_line(seq: i64) -> Vec<u8> {
    format!(r#"{{"schema_version":2,"record":"scalars",{HEAD},"step":7,"seq":{seq},"scalars":{{"eval/loss":{v},"eval/nan":NaN}}}}"#, v = 1.0 / (seq as f64 + 3.0))
        .into_bytes()
        .into_iter()
        .chain(*b"\n")
        .collect()
}

fn rich(n: i64) -> Source {
    Source::from_lines((0..n).map(|n| step(n, 0.5)).collect(), (0..n).map(rich_line).collect())
}

fn rich_scalars(n: i64) -> Source {
    Source::from_lines(
        (0..n).map(|n| scalar(n, 7, 0.5)).collect(),
        (0..n).map(rich_scalar_line).collect(),
    )
}

/// A step line first, then scalar lines seq 0 to `n - 1` (a batch with a step row is held).
fn rich_step_and_scalars(n: i64) -> Source {
    let mut recs = vec![step(0, 0.5)];
    let mut lines = vec![rich_line(0)];
    recs.extend((0..n).map(|n| scalar(n, 7, 0.5)));
    lines.extend((0..n).map(rich_scalar_line));
    Source::from_lines(recs, lines)
}

/// A stream for the rows `converted` makes.
async fn stream(server: &TestServer, source: &Source) -> Put {
    lane_aa3_support::open(&server.address, RUN, 0, converted(source, 0, 1).schema()).await
}

/// Lines `from..to` of `source` as the sender sends them, in one batch.
async fn send(put: &mut Put, source: &Source, from: usize, to: usize) {
    put.send_meta(converted(source, from, to), &source.metadata(from, to, &[]))
        .await;
}

async fn acknowledged(put: &mut Put, source: &Source, from: usize, to: usize) -> Value {
    send(put, source, from, to).await;
    put.reply().await.expect("an acknowledgement")
}

fn no_findings(root: &std::path::Path) {
    assert_eq!(findings(root, ATTEMPT), Vec::<Value>::new());
}

#[tokio::test]
async fn a_reconnect_that_sends_a_batch_again_and_a_restart_read_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let source = rich(10);
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut first = stream(&server, &source).await;
        assert_eq!(
            verdicts(&acknowledged(&mut first, &source, 0, 10).await),
            [10, 0, 0, 0, 0, 0]
        );
        drop(first);
        let mut again = stream(&server, &source).await;
        let reply = acknowledged(&mut again, &source, 0, 10).await;
        assert_eq!(verdicts(&reply), [0, 10, 0, 0, 0, 0], "{reply}");
        assert_eq!(dropped(&reply), 0);
    }
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = stream(&server, &source).await;
    let reply = acknowledged(&mut put, &source, 0, 10).await;
    assert_eq!(verdicts(&reply), [0, 10, 0, 0, 0, 0], "after a restart: {reply}");
    no_findings(dir.path());
}

#[tokio::test]
async fn lines_sent_again_while_their_rows_are_buffered_read_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = rich(10);
    let mut put = stream(&server, &source).await;
    send(&mut put, &source, 0, 10).await;
    wait_held(&server).await;
    send(&mut put, &source, 0, 10).await;
    send(&mut put, &source, 3, 7).await;
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [10, 14, 0, 0, 0, 0], "{replies:?}");
    no_findings(dir.path());
}

#[tokio::test]
async fn scalar_rows_sent_again_read_replayed_stored_buffered_and_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let source = rich_scalars(6);
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = stream(&server, &source).await;
        assert_eq!(
            verdicts(&acknowledged(&mut put, &source, 0, 6).await),
            [6, 0, 0, 0, 0, 0]
        );
        let reply = acknowledged(&mut put, &source, 0, 6).await;
        assert_eq!(verdicts(&reply), [0, 6, 0, 0, 0, 0], "{reply}");
    }
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = stream(&server, &source).await;
    let reply = acknowledged(&mut put, &source, 0, 6).await;
    assert_eq!(verdicts(&reply), [0, 6, 0, 0, 0, 0], "after a restart: {reply}");
    no_findings(dir.path());

    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = rich_step_and_scalars(4);
    let mut put = stream(&server, &source).await;
    send(&mut put, &source, 0, 5).await;
    wait_held(&server).await;
    send(&mut put, &source, 0, 5).await;
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [5, 5, 0, 0, 0, 0], "buffered: {replies:?}");
    no_findings(dir.path());
}

/// One batch whose rows are partly in a stored part and partly still in the buffer: each is judged where its twin is,
/// and all read replayed.
#[tokio::test]
async fn a_batch_that_meets_both_a_stored_part_and_the_buffer_reads_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(
        dir.path(),
        IngestConfig {
            flush_steps: 10,
            flush_interval: Duration::from_secs(3600),
            ..IngestConfig::default()
        },
    )
    .await;
    let source = rich(15);
    let mut put = stream(&server, &source).await;
    assert_eq!(
        verdicts(&acknowledged(&mut put, &source, 0, 10).await),
        [10, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        objects(dir.path(), ATTEMPT),
        vec!["part-00000000-00000009.parquet".to_string()]
    );
    send(&mut put, &source, 10, 15).await;
    wait_held(&server).await;
    send(&mut put, &source, 0, 15).await;
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [5, 15, 0, 0, 0, 0], "{replies:?}");
    no_findings(dir.path());
}

/// Each layout against itself: protocol 4's rows (JSON text), hashed, sent again, are replayed against a part and
/// against the buffer, as protocol 5's are above.
#[tokio::test]
async fn protocol_4_s_rows_sent_again_read_replayed() {
    let source = Source::plain(
        (0..5)
            .map(|n| step(n, [0.5, f64::NAN, -0.0, 1e-320, 2.5][n as usize]))
            .collect(),
    );
    let rows = protocol_4_rows(&source.recs, Some(&source.rows(0..5)));
    for held in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let server = if held {
            lane_aa3_support::start_with(dir.path(), held_config()).await
        } else {
            lane_aa3_support::start(dir.path()).await
        };
        let mut put = lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
        put.send_meta(rows.clone(), &source.metadata(0, 5, &[])).await;
        if held {
            wait_held(&server).await;
        } else {
            assert_eq!(verdicts(&put.reply().await.unwrap()), [5, 0, 0, 0, 0, 0]);
        }
        put.send_meta(rows.clone(), &source.metadata(0, 5, &[])).await;
        let replies = finish(put).await;
        let expected = if held { [5, 5, 0, 0, 0, 0] } else { [0, 5, 0, 0, 0, 0] };
        assert_eq!(summed(&replies), expected, "held {held}: {replies:?}");
        no_findings(dir.path());
    }
}

/// The same hashes and places in the other layout: the rows cannot be compared, so each is unproven and recorded so,
/// never a conflict (until lane S3 they read replayed on the hashes alone). An honest resend meets this only when the
/// file was first sent by a sender of the other layout carrying the proof's columns; the SDK of protocol 8 writes
/// protocol 5's layout only, and so does the folder route.
#[tokio::test]
async fn the_same_hashes_in_the_other_layout_are_unproven_never_a_conflict() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [5, 0, 0, 0, 0, 0]);
    let rows = protocol_4_rows(&source.recs, Some(&source.rows(0..5)));
    let mut other = lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
    other.send_meta(rows, &source.metadata(0, 5, &[])).await;
    let reply = other.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 0, 0, 0, 0, 5], "{reply}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 5, "{found:?}");
    assert!(
        found
            .iter()
            .all(|finding| finding["kind"] == "unproven" && finding["sent_sha256"] == finding["stored_sha256"]),
        "{found:?}"
    );
}

/// One file sent by a sender whose rows keep `grad_norm` in `extra_json`, then sent again by one that has a typed
/// column for it (as a later SDK release could), with the same hashes and places: unproven, never a conflict (lane S3,
/// Dec 5, 2026; `value_compare.rs` holds the rule).
#[tokio::test]
async fn the_same_lines_by_a_sender_that_gained_a_typed_column_are_unproven_never_a_conflict() {
    use arrow::array::{RecordBatch, StringArray};
    use arrow::datatypes::Schema;
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let typed = batch(&source.rows(0..5));
    let schema = typed.schema();
    let keep: Vec<usize> = (0..schema.fields().len())
        .filter(|at| schema.field(*at).name() != "grad_norm")
        .collect();
    let fields: Vec<_> = keep.iter().map(|at| schema.field(*at).clone()).collect();
    let mut columns: Vec<_> = keep.iter().map(|at| typed.column(*at).clone()).collect();
    let extra = fields.iter().position(|field| field.name() == "extra_json").unwrap();
    columns[extra] = Arc::new(StringArray::from(vec![Some(r#"{"grad_norm":0.5}"#); 5]));
    let older = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    let mut first = lane_aa3_support::open(&server.address, RUN, 0, older.schema()).await;
    first.send_meta(older, &source.metadata(0, 5, &[])).await;
    assert_eq!(verdicts(&first.reply().await.unwrap()), [5, 0, 0, 0, 0, 0]);
    let mut later = open(&server, true).await;
    later.send_meta(typed, &source.metadata(0, 5, &[])).await;
    let reply = later.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 0, 0, 0, 0, 5], "{reply}");
    assert!(findings(dir.path(), ATTEMPT)
        .iter()
        .all(|finding| finding["kind"] == "unproven"));
}
