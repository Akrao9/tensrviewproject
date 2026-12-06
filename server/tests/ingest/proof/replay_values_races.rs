//! Lane S3, step 6 (Dec 5, 2026): replays at once. Two streams sending the same range again at the same time, against
//! a stored part and against the buffer, each count every row they sent and record a conflict once between them; and a
//! replay racing the timed flush of the rows it matches is judged the same whether it meets them in the buffer or in
//! their part. Run on an Apple M1 Pro, Dec 5, 2026. Tests only.

use std::time::Duration;

use serde_json::Value;
use tensorquill_server::ingest::IngestConfig;

use super::support::*;
use crate::lane_aa3_support::{self, Put, TestServer};

fn source(n: i64) -> Source {
    Source::plain((0..n).map(|n| step(n, 0.5)).collect())
}

/// The rows of `source` with line `at`'s value changed under its hash and place.
fn forged(source: &Source, at: usize) -> Vec<Row> {
    let mut rows = source.rows(0..source.recs.len());
    rows[at].rec.loss = 0.9;
    rows
}

async fn put_rows(put: &mut Put, source: &Source, rows: &[Row]) {
    put.send_meta(batch(rows), &source.metadata(0, rows.len(), &[])).await;
}

/// `rows` sent on a stream of its own, and every reply to its end.
async fn on_a_stream(server: &TestServer, source: &Source, rows: &[Row]) -> Vec<Value> {
    let mut put = open(server, true).await;
    put_rows(&mut put, source, rows).await;
    finish(put).await
}

fn conflicts(root: &std::path::Path) -> Vec<Value> {
    findings(root, ATTEMPT)
        .into_iter()
        .filter(|finding| finding["kind"] == "conflict")
        .collect()
}

#[tokio::test]
async fn two_streams_replaying_one_range_at_once_against_a_part_each_count_every_row() {
    for forge in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let server = lane_aa3_support::start(dir.path()).await;
        let source = source(20);
        let mut put = open(&server, true).await;
        source.send(&mut put, 0, 20).await;
        assert_eq!(verdicts(&put.reply().await.unwrap()), [20, 0, 0, 0, 0, 0]);
        let rows = if forge { forged(&source, 3) } else { source.rows(0..20) };
        let (one, other) = tokio::join!(
            on_a_stream(&server, &source, &rows),
            on_a_stream(&server, &source, &rows)
        );
        let expected = if forge {
            [0, 19, 1, 0, 0, 0]
        } else {
            [0, 20, 0, 0, 0, 0]
        };
        assert_eq!(summed(&one), expected, "forge {forge}: {one:?}");
        assert_eq!(summed(&other), expected, "forge {forge}: {other:?}");
        assert_eq!(
            conflicts(dir.path()).len(),
            usize::from(forge),
            "{:?}",
            findings(dir.path(), ATTEMPT)
        );
    }
}

#[tokio::test]
async fn two_streams_replaying_one_range_at_once_against_the_buffer_each_count_every_row() {
    for forge in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
        let source = source(10);
        let mut first = open(&server, true).await;
        source.send(&mut first, 0, 10).await;
        wait_held(&server).await;
        let rows = if forge { forged(&source, 3) } else { source.rows(0..10) };
        let mut one = open(&server, true).await;
        let mut other = open(&server, true).await;
        tokio::join!(put_rows(&mut one, &source, &rows), put_rows(&mut other, &source, &rows));
        tokio::time::sleep(Duration::from_millis(200)).await;
        let first = finish(first).await;
        let (one, other) = tokio::join!(finish(one), finish(other));
        assert_eq!(summed(&first), [10, 0, 0, 0, 0, 0], "{first:?}");
        let expected = if forge { [0, 9, 1, 0, 0, 0] } else { [0, 10, 0, 0, 0, 0] };
        assert_eq!(summed(&one), expected, "forge {forge}: {one:?}");
        assert_eq!(summed(&other), expected, "forge {forge}: {other:?}");
        assert_eq!(
            conflicts(dir.path()).len(),
            usize::from(forge),
            "{:?}",
            findings(dir.path(), ATTEMPT)
        );
    }
}

/// The rows sent, and at once the same range sent again on another stream, while a timed flush of a few milliseconds
/// stores them: whether the replay meets the rows in the buffer, being stored or in their part, its verdicts are the
/// same, thirty times over with flushes of 1 to 5 ms.
#[tokio::test]
async fn a_replay_racing_the_flush_of_the_rows_it_matches_is_judged_the_same() {
    for round in 0..30u64 {
        let forge = round % 2 == 1;
        let dir = tempfile::tempdir().unwrap();
        let server = lane_aa3_support::start_with(
            dir.path(),
            IngestConfig {
                flush_steps: usize::MAX,
                flush_interval: Duration::from_millis(1 + round % 5),
                ..IngestConfig::default()
            },
        )
        .await;
        let source = source(10);
        let rows = if forge { forged(&source, 4) } else { source.rows(0..10) };
        let mut first = open(&server, true).await;
        let mut again = open(&server, true).await;
        source.send(&mut first, 0, 10).await;
        // Taken: held in the buffer or already in its part (a flush of a few ms can store the rows before a look at
        // the buffer sees them, which waiting for them held alone never saw).
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while server.ingest.held(RUN, 0).is_none() && objects(dir.path(), ATTEMPT).is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "round {round}: the rows were never taken"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        put_rows(&mut again, &source, &rows).await;
        let (first, again) = tokio::join!(finish(first), finish(again));
        assert_eq!(summed(&first), [10, 0, 0, 0, 0, 0], "round {round}: {first:?}");
        let expected = if forge { [0, 9, 1, 0, 0, 0] } else { [0, 10, 0, 0, 0, 0] };
        assert_eq!(summed(&again), expected, "round {round}: {again:?}");
        assert_eq!(conflicts(dir.path()).len(), usize::from(forge), "round {round}");
        assert_eq!(
            objects(dir.path(), ATTEMPT),
            vec!["part-00000000-00000009.parquet".to_string()]
        );
    }
}
