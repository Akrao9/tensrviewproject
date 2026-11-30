//! The run state's rule on the reports a rank has (RS04), with the reports given through the judge's intake
//! (`JudgeIntake::put_report`, called in process as the read API's `PUT` calls it): a report judges its rank only
//! while it covers what the status shows (the attempt the status names, and the newest part stored, past a grace),
//! and rows still buffered do not make a current report stale.
//!
//! Until Nov 30, 2026 this file was `rebuilds.rs` and held the server's own detectors: which ranks' batch hashes
//! were compared (the cross-rank object is the judge's since, held by the shared cases of
//! `sdk/tests/fixtures/one_engine/cases.json`, `tests/read_api/judge_intake.rs`), their rebuilds and the retry of
//! a report whose write failed (the intake answers `503` and holds nothing instead, I7). The two tests below held
//! the same rule against the reports those detectors wrote, held back by the test store.

use super::*;

use tensorquill_server::ingest::DEFAULT_REPORT_GRACE;
use tensorquill_server::judge::JudgeIntake;

/// Writes the status and reads it back from `store`.
async fn written_status(server: &TestServer, store: &TestStore) -> serde_json::Value {
    server.ingest.write_watchdog().await;
    json_in(store, &format!("runs/{RUN}/watchdog.json")).await
}

/// Whether the status's run state counts rank 0 as judged by a current report.
fn judged(status: &serde_json::Value) -> bool {
    let codes = run_state_codes(status);
    !codes.iter().any(|code| code == "ranks_unknown" || code == "no_steps")
}

/// Rank 0's report at `(attempt, last_step)`, given as the judge gives it; the intake must take it.
async fn give_report(server: &TestServer, attempt: i64, last_step: i64) {
    let report = serde_json::json!({
        "schema_version": 1, "source": "tensorquill-server", "engine": "python", "run_id": RUN, "rank": 0,
        "attempt": attempt, "last_step": last_step, "incidents": [], "not_checked": [], "kind_checks": {},
    });
    if let Err(refusal) = server.ingest.put_report(RUN, 0, report.to_string().into_bytes()).await {
        panic!("the report at attempt {attempt} step {last_step} was refused: {refusal:?}");
    }
}

/// A part every 50 steps, with the judge's intake on, and `report_grace` as given.
fn intake_config(report_grace: Duration) -> IngestConfig {
    IngestConfig {
        judge_intake: true,
        report_grace,
        ..every_50()
    }
}

/// RS04. A rank's report judges it only while it covers what the status shows: the attempt the status names and
/// the last part this server stored (here with no grace). A new attempt's part, then a later part of the same
/// attempt, each stored before the judge reports on it: the rank is not judged until it does. Rows waiting in the
/// buffer, not stored yet, do not make a current report stale.
#[tokio::test]
async fn a_report_of_other_rows_than_the_status_shows_does_not_judge_the_rank() {
    let store = TestStore::new();
    let server = start_on(store.clone(), intake_config(Duration::ZERO), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(1, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    give_report(&server, 1, 49).await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);

    // Attempt 2 resumes at step 30; the judge has not reported on it yet.
    put.send(attempt_batch(&rows(2, 30..80)), 200).await;
    assert_eq!(put.ack().await, Ok(200));
    let status = written_status(&server, &store).await;
    assert_eq!(
        (&status["ranks"][0]["attempt"], &status["ranks"][0]["last_step"]),
        (&serde_json::json!(2), &serde_json::json!(79))
    );
    assert!(!judged(&status), "{}", status["run_state"]);
    assert_eq!(status["run_state"]["state"], "unknown");
    give_report(&server, 2, 79).await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);

    // The same attempt goes on; its next part is stored before the judge reports on it.
    put.send(attempt_batch(&rows(2, 80..130)), 300).await;
    assert_eq!(put.ack().await, Ok(300));
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["last_step"], 129);
    assert!(!judged(&status), "{}", status["run_state"]);
    give_report(&server, 2, 129).await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);

    // Rows in the buffer, not yet stored: the report is still current for what is stored.
    put.send(attempt_batch(&rows(2, 130..140)), 400).await;
    until_within("the buffered rows seen", SLOW_BOUND, || {
        server.ingest.watchdog_statuses()[RUN]["ranks"][0]["last_step"] == 139
    })
    .await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);
    assert_eq!(put.finish().await, vec![400]);
}

/// RS04, with the usual grace: a report a moment behind the part just stored still judges its rank, so a run that
/// streams normally does not read unknown after each part; a report of an earlier attempt than the status shows
/// never does.
#[tokio::test]
async fn a_report_a_moment_behind_the_store_judges_its_rank_for_the_grace_and_one_of_another_attempt_never() {
    let store = TestStore::new();
    let server = start_on(store.clone(), intake_config(DEFAULT_REPORT_GRACE), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(1, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    give_report(&server, 1, 49).await;
    assert!(judged(&written_status(&server, &store).await));
    put.send(attempt_batch(&rows(1, 50..100)), 200).await;
    assert_eq!(put.ack().await, Ok(200));
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["last_step"], 99);
    assert!(judged(&status), "{}", status["run_state"]);
    give_report(&server, 1, 99).await;
    put.send(attempt_batch(&rows(2, 0..50)), 300).await;
    assert_eq!(put.ack().await, Ok(300));
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["attempt"], 2);
    assert!(!judged(&status), "{}", status["run_state"]);
    give_report(&server, 2, 49).await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);
    put.finish().await;
}
