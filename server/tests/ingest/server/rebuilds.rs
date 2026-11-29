//! The detectors' reports and rebuilds: which ranks' batches were compared, a cached report of other rows, a
//! rebuild that fails and its wait, rebuilds after a restart, and a report whose write failed.

use super::*;

// ---------------------------------------------------------------------------------------------
// The watchdog across a restart, on local disk.

/// `schema()` with a `data_json` column.
fn data_schema() -> Arc<Schema> {
    let mut fields = schema().fields().to_vec();
    fields.push(Arc::new(Field::new("data_json", DataType::Utf8, true)));
    Arc::new(Schema::new(fields))
}

/// Rows in `data_schema()` that drew one batch per step, its hash `hash(step)`; no `data_json`
/// where that is nothing.
fn data_batch(rank: i32, steps: std::ops::Range<i64>, hash: impl Fn(i64) -> Option<String>) -> RecordBatch {
    let steps: Vec<i64> = steps.collect();
    let n = steps.len();
    let data: Vec<Option<String>> = steps
        .iter()
        .map(|step| hash(*step).map(|hash| format!(r#"{{"batches":1,"batch_hash":"{hash}"}}"#)))
        .collect();
    RecordBatch::try_new(
        data_schema(),
        vec![
            Arc::new(Int32Array::from(vec![1; n])),
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![rank; n])),
            Arc::new(Int64Array::from(steps.clone())),
            Arc::new(Float64Array::from(
                steps.iter().map(|step| *step as f64).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(vec!["{}"; n])),
            Arc::new(StringArray::from(data)),
        ],
    )
    .unwrap()
}

/// The status says which ranks' batch hashes the server compared, found or not, so that
/// "compared, none found" can be told from "not compared": before, it named them only inside a
/// finding, and a restarted server's status read the same as a clean comparison. A restarted
/// server has compared nothing until a rank's store is read again.
#[tokio::test]
async fn the_status_names_the_ranks_whose_batches_were_compared_found_or_not() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        flush_steps: 10,
        ..watch_config(60_000)
    };
    let own = |rank: i32| move |step: i64| Some(format!("r{rank}-{step}"));
    let compared = |server: &TestServer| server.ingest.watchdog_statuses()[RUN]["ranks_compared"].clone();
    let old = start(dir.path(), config.clone(), None).await;
    let mut rank0 = open_with(&old.address, RUN, 0, None, data_schema()).await;
    let mut rank1 = open_with(&old.address, RUN, 1, None, data_schema()).await;
    rank0.send(data_batch(0, 0..10, |_| None), 1).await; // no data: nothing to compare
    assert_eq!(rank0.ack().await, Ok(1));
    assert_eq!(compared(&old), serde_json::json!([]));
    rank0.send(data_batch(0, 10..20, own(0)), 2).await;
    assert_eq!(rank0.ack().await, Ok(2));
    // A lone rank with hashes was compared with no other: one rank observed, zero peers compared
    // (`STEP_AND_EVIDENCE_CONTRACT.md`, section 2; lane AB2). Until then it was listed alone.
    until_within("rank 0's hashes taken", SLOW_BOUND, || {
        old.ingest.watchdog_statuses()[RUN]["ranks"]
            .as_array()
            .is_some_and(|ranks| ranks.iter().any(|r| r["rank"] == 0 && r["last_step"] == 19))
    })
    .await;
    assert_eq!(compared(&old), serde_json::json!([]));
    rank1.send(data_batch(1, 0..10, own(1)), 1).await;
    assert_eq!(rank1.ack().await, Ok(1));
    until_within("both ranks compared", SLOW_BOUND, || {
        compared(&old) == serde_json::json!([0, 1])
    })
    .await;
    let status = &old.ingest.watchdog_statuses()[RUN];
    assert_eq!(status["duplicate_batches"], serde_json::Value::Null, "{status}");
    assert!(status["incidents"].as_array().unwrap().is_empty(), "{status}");
    old.ingest.write_watchdog().await;
    assert_eq!(read_status(dir.path())["ranks_compared"], serde_json::json!([0, 1]));
    // The server is killed: its last file stays. (Its open streams are not the new server's.)
    let _old_streams = (rank0, rank1);
    drop(old);

    let new = start(dir.path(), config, None).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 1);
    assert_eq!(
        compared(&new),
        serde_json::json!([]),
        "nothing read since this server started"
    );
    new.ingest.write_watchdog().await;
    assert_eq!(read_status(dir.path())["ranks_compared"], serde_json::json!([]));
    // A rank that sends again has its store read, and its batches are compared again.
    let mut rank1 = open_with(&new.address, RUN, 1, None, data_schema()).await;
    rank1.send(data_batch(1, 10..20, own(1)), 2).await;
    assert_eq!(rank1.ack().await, Ok(2));
    until_within("rank 1's hashes taken", SLOW_BOUND, || {
        new.ingest.watchdog_statuses()[RUN]["ranks"]
            .as_array()
            .is_some_and(|ranks| ranks.iter().any(|r| r["rank"] == 1 && r["last_step"] == 19))
    })
    .await;
    assert_eq!(compared(&new), serde_json::json!([]), "rank 1 alone has no peer");
    // Rank 0 draws rank 1's batches on 20..25: a duplicate, named with the same ranks compared.
    let mut rank0 = open_with(&new.address, RUN, 0, None, data_schema()).await;
    rank1.send(data_batch(1, 20..30, own(1)), 3).await;
    assert_eq!(rank1.ack().await, Ok(3));
    rank0
        .send(
            data_batch(0, 20..30, |step| if step < 25 { own(1)(step) } else { own(0)(step) }),
            3,
        )
        .await;
    assert_eq!(rank0.ack().await, Ok(3));
    until_within("the duplicate found", SLOW_BOUND, || {
        new.ingest.watchdog_statuses()[RUN]["duplicate_batches"].is_object()
    })
    .await;
    let status = &new.ingest.watchdog_statuses()[RUN];
    assert_eq!(status["ranks_compared"], serde_json::json!([0, 1]));
    assert_eq!(
        status["duplicate_batches"],
        serde_json::json!({"step": 20, "ranks": [0, 1], "duplicated_steps": 5, "ranks_compared": [0, 1]})
    );
    assert_eq!(status["incidents"][0]["kind"], "duplicate_batches");
}

/// A rank that sends again after a restart has its store read, and the batches it drew before the
/// restart are compared again. Shown by a duplicate that only those stored rows can make: rank 1
/// drew its batches for steps 0..10 under the first server, and after the restart rank 2 draws the
/// same ones at steps 0..5. Until lane AB2 the sign was a lone rank 1 listed in `ranks_compared`,
/// which the lone-rank rule (`STEP_AND_EVIDENCE_CONTRACT.md`, section 2) took away.
#[tokio::test]
async fn after_a_restart_a_ranks_stored_batches_are_compared_again() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        flush_steps: 10,
        ..watch_config(60_000)
    };
    let own = |rank: i32| move |step: i64| Some(format!("r{rank}-{step}"));
    let status = |server: &TestServer| server.ingest.watchdog_statuses()[RUN].clone();
    let old = start(dir.path(), config.clone(), None).await;
    let mut rank1 = open_with(&old.address, RUN, 1, None, data_schema()).await;
    rank1.send(data_batch(1, 0..10, own(1)), 1).await;
    assert_eq!(rank1.ack().await, Ok(1));
    old.ingest.write_watchdog().await;
    let _old_stream = rank1;
    drop(old);

    let new = start(dir.path(), config, None).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 1);
    // Rank 1 sends again: only its steps 10..20 reach this server on the stream.
    let mut rank1 = open_with(&new.address, RUN, 1, None, data_schema()).await;
    rank1.send(data_batch(1, 10..20, own(1)), 2).await;
    assert_eq!(rank1.ack().await, Ok(2));
    // Rank 2 draws rank 1's batches of steps 0..5, which this server holds only in the store.
    let mut rank2 = open_with(&new.address, RUN, 2, None, data_schema()).await;
    rank2
        .send(
            data_batch(2, 0..10, |step| if step < 5 { own(1)(step) } else { own(2)(step) }),
            1,
        )
        .await;
    assert_eq!(rank2.ack().await, Ok(1));
    until_within("the duplicate of rank 1's stored batches found", SLOW_BOUND, || {
        status(&new)["duplicate_batches"].is_object()
    })
    .await;
    let status = status(&new);
    assert_eq!(
        status["duplicate_batches"],
        serde_json::json!({"step": 0, "ranks": [1, 2], "duplicated_steps": 5, "ranks_compared": [1, 2]}),
        "{status}"
    );
    assert_eq!(status["ranks_compared"], serde_json::json!([1, 2]));
}

// --- Lane U6 (Nov 19, 2026): a run read as healthy on a report of other rows -------------------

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

/// Writes the status until `ready` holds for it, for at most `SLOW_BOUND`.
async fn status_until(
    server: &TestServer,
    store: &TestStore,
    what: &str,
    ready: impl Fn(&serde_json::Value) -> bool,
) -> serde_json::Value {
    let deadline = tokio::time::Instant::now() + SLOW_BOUND;
    loop {
        let status = written_status(server, store).await;
        if ready(&status) {
            return status;
        }
        assert!(tokio::time::Instant::now() < deadline, "{what}: {status}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// RS04. A rank's cached report judges it only while it covers what the status shows: the
/// attempt the status names (not one seen in the beats alone) and the last part this server
/// stored (here with no grace). Two flushes with the second report's write held back and the
/// attempt changed, then a third with the attempt the same: while the report is held the rank is
/// not judged. Rows waiting in the buffer, not stored yet, do not make a current report stale.
#[tokio::test]
async fn a_cached_report_of_other_rows_than_the_status_shows_does_not_judge_the_rank() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let config = IngestConfig {
        report_grace: Duration::ZERO,
        ..every_50()
    };
    let server = start_on(store.clone(), config, None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(1, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    status_until(&server, &store, "attempt 1 judged", judged).await;

    // Attempt 2 resumes at step 30; its report's write is held back.
    store.knobs.hold_incidents.store(true, Ordering::SeqCst);
    put.send(attempt_batch(&rows(2, 30..80)), 200).await;
    assert_eq!(put.ack().await, Ok(200)); // acknowledged once stored, before it is judged
    until_within("the second report held", SLOW_BOUND, || {
        store.knobs.held_incidents.load(Ordering::SeqCst) == 1
    })
    .await;
    let status = written_status(&server, &store).await;
    assert_eq!(
        (&status["ranks"][0]["attempt"], &status["ranks"][0]["last_step"]),
        (&serde_json::json!(2), &serde_json::json!(79))
    );
    assert!(!judged(&status), "{}", status["run_state"]);
    assert_eq!(status["run_state"]["state"], "unknown");
    store.knobs.hold_incidents.store(false, Ordering::SeqCst);
    status_until(&server, &store, "attempt 2 judged", judged).await;

    // The same attempt goes on; the report of its next part is held back.
    store.knobs.hold_incidents.store(true, Ordering::SeqCst);
    put.send(attempt_batch(&rows(2, 80..130)), 300).await;
    assert_eq!(put.ack().await, Ok(300));
    until_within("the third report held", SLOW_BOUND, || {
        store.knobs.held_incidents.load(Ordering::SeqCst) == 2
    })
    .await;
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["last_step"], 129);
    assert!(!judged(&status), "{}", status["run_state"]);
    store.knobs.hold_incidents.store(false, Ordering::SeqCst);
    status_until(&server, &store, "the third part judged", judged).await;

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

/// RS04, with the usual grace: a report a moment behind the part just stored still judges its
/// rank, so a run that streams normally does not read unknown after each part; a report of an
/// earlier attempt than the status shows never does.
#[tokio::test]
async fn a_report_a_moment_behind_the_store_judges_its_rank_for_the_grace_and_one_of_another_attempt_never() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let server = start_on(store.clone(), every_50(), None).await; // the usual 30 s grace
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(1, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    status_until(&server, &store, "attempt 1 judged", judged).await;
    store.knobs.hold_incidents.store(true, Ordering::SeqCst);
    put.send(attempt_batch(&rows(1, 50..100)), 200).await;
    assert_eq!(put.ack().await, Ok(200));
    until_within("the second report held", SLOW_BOUND, || {
        store.knobs.held_incidents.load(Ordering::SeqCst) == 1
    })
    .await;
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["last_step"], 99);
    assert!(judged(&status), "{}", status["run_state"]);
    store.knobs.hold_incidents.store(false, Ordering::SeqCst);
    // The held report is written (the rank reads judged throughout, so wait for the file).
    let deadline = tokio::time::Instant::now() + SLOW_BOUND;
    while json_in(&store, &format!("runs/{RUN}/rank=0/incidents.json")).await["last_step"] != 99 {
        assert!(tokio::time::Instant::now() < deadline, "the second report written");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    store.knobs.hold_incidents.store(true, Ordering::SeqCst);
    put.send(attempt_batch(&rows(2, 0..50)), 300).await;
    assert_eq!(put.ack().await, Ok(300));
    until_within("the third report held", SLOW_BOUND, || {
        store.knobs.held_incidents.load(Ordering::SeqCst) == 2
    })
    .await;
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["attempt"], 2);
    assert!(!judged(&status), "{}", status["run_state"]);
    store.knobs.hold_incidents.store(false, Ordering::SeqCst);
    status_until(&server, &store, "attempt 2 judged", judged).await;
    put.finish().await;
}

fn data_attempt_schema() -> Arc<Schema> {
    let mut fields = attempt_schema().fields().to_vec();
    fields.push(Arc::new(Field::new("data_json", DataType::Utf8, true)));
    Arc::new(Schema::new(fields))
}

/// Rows of rank 0 in `data_attempt_schema()` that drew one batch per step, hashed by step.
fn data_attempt_batch(attempt: i64, steps: std::ops::Range<i64>) -> RecordBatch {
    let steps: Vec<i64> = steps.collect();
    let n = steps.len();
    RecordBatch::try_new(
        data_attempt_schema(),
        vec![
            Arc::new(Int32Array::from(vec![1; n])),
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![attempt; n])),
            Arc::new(Int64Array::from(steps.clone())),
            Arc::new(Float64Array::from(vec![0.5; n])),
            Arc::new(StringArray::from(vec!["{}"; n])),
            Arc::new(StringArray::from(
                steps
                    .iter()
                    .map(|step| Some(format!(r#"{{"batches":1,"batch_hash":"a{attempt}-{step}"}}"#)))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

/// RS04. A rebuild of a rank's detectors that fails drops the rank's report and its batch hashes:
/// the status no longer says its batches were compared, from hashes of rows before the rebuild.
#[tokio::test]
async fn a_failed_rebuild_drops_the_ranks_batch_hashes_from_the_comparison() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let config = IngestConfig {
        flush_steps: 10,
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    let compared = |server: &TestServer| server.ingest.watchdog_statuses()[RUN]["ranks_compared"].clone();
    let mut put = open_with(&server.address, RUN, 0, None, data_attempt_schema()).await;
    put.send(data_attempt_batch(1, 0..10), 1).await;
    assert_eq!(put.ack().await, Ok(1));
    // A lone rank is compared with none (contract section 2, lane AB2): rank 1 hashes too, so rank
    // 0 is listed while its hashes are held.
    let mut peer = open_with(&server.address, RUN, 1, None, data_schema()).await;
    peer.send(data_batch(1, 0..10, |step| Some(format!("b-{step}"))), 1)
        .await;
    assert_eq!(peer.ack().await, Ok(1));
    until_within("rank 0 compared", SLOW_BOUND, || {
        compared(&server) == serde_json::json!([0, 1])
    })
    .await;
    status_until(&server, &store, "rank 0 judged", judged).await;
    // A new attempt needs a rebuild from the store, which cannot be read.
    let failed = store.knobs.gets.load(Ordering::SeqCst);
    store.knobs.fail_gets.store(true, Ordering::SeqCst);
    put.send(data_attempt_batch(2, 0..10), 2).await;
    assert_eq!(put.ack().await, Ok(2));
    until_within("the rebuild tried and failed", SLOW_BOUND, || {
        store.knobs.gets.load(Ordering::SeqCst) > failed && compared(&server) == serde_json::json!([])
    })
    .await;
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks_compared"], serde_json::json!([]), "{status}");
    assert!(!judged(&status), "{}", status["run_state"]);
    store.knobs.fail_gets.store(false, Ordering::SeqCst);
    put.finish().await;
    peer.finish().await;
}

// --- Lane V6 (Nov 19, 2026): the server's watchdog and ingest ----------------------------------

/// RUST-16. A rebuild of a rank's detectors that fails is not tried again at every part: parts
/// stored while the store cannot be read were each a whole replay of the rank.
#[tokio::test]
async fn a_failed_rebuild_is_not_tried_again_at_every_part() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let config = IngestConfig {
        flush_steps: 10,
        replay_backoff: Duration::from_secs(3600),
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    let mut put = open_with(&server.address, RUN, 0, None, data_attempt_schema()).await;
    put.send(data_attempt_batch(1, 0..10), 1).await;
    assert_eq!(put.ack().await, Ok(1));
    status_until(&server, &store, "rank 0 judged", judged).await;
    let before = store.knobs.gets.load(Ordering::SeqCst);
    store.knobs.fail_gets.store(true, Ordering::SeqCst);
    // A new attempt needs a rebuild from the store, which cannot be read.
    put.send(data_attempt_batch(2, 0..10), 2).await;
    assert_eq!(put.ack().await, Ok(2));
    // The next part waits for that rebuild (the rank's buffer is held while it runs).
    put.send(data_attempt_batch(2, 10..20), 3).await;
    assert_eq!(put.ack().await, Ok(3));
    let tried = store.knobs.gets.load(Ordering::SeqCst);
    assert!(tried > before, "the rebuild read the store");
    for (offset, first) in [(4, 20), (5, 30), (6, 40)] {
        put.send(data_attempt_batch(2, first..first + 10), offset).await;
        assert_eq!(put.ack().await, Ok(offset));
    }
    put.finish().await; // every part judged, or not, by now
    assert_eq!(
        store.knobs.gets.load(Ordering::SeqCst),
        tried,
        "each part replayed the rank again"
    );
    store.knobs.fail_gets.store(false, Ordering::SeqCst);
}

/// RUST-16. Once the wait after a failed rebuild has passed and the store reads again, the next
/// part rebuilds the rank and it is judged again.
#[tokio::test]
async fn a_rank_whose_rebuild_failed_is_judged_again_once_the_store_reads() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let config = IngestConfig {
        flush_steps: 10,
        replay_backoff: Duration::from_millis(100),
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    let mut put = open_with(&server.address, RUN, 0, None, data_attempt_schema()).await;
    put.send(data_attempt_batch(1, 0..10), 1).await;
    assert_eq!(put.ack().await, Ok(1));
    status_until(&server, &store, "rank 0 judged", judged).await;
    store.knobs.fail_gets.store(true, Ordering::SeqCst);
    put.send(data_attempt_batch(2, 0..10), 2).await;
    assert_eq!(put.ack().await, Ok(2));
    status_until(&server, &store, "rank 0 not judged", |status| !judged(status)).await;
    store.knobs.fail_gets.store(false, Ordering::SeqCst);
    let deadline = tokio::time::Instant::now() + SLOW_BOUND;
    let mut first = 10;
    loop {
        put.send(data_attempt_batch(2, first..first + 10), first + 10).await;
        assert_eq!(put.ack().await, Ok(first + 10));
        first += 10;
        if judged(&written_status(&server, &store).await) {
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "never judged again");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    put.finish().await;
}

/// RUST-17. After a restart the first part of each rank rebuilds its detectors from the store,
/// and parts written by the streams themselves (not the timed flush) had no shared bound: forty
/// ranks coming back at once read forty ranks at once. The rebuilds are bounded across streams.
#[tokio::test]
async fn rebuilds_from_the_streams_after_a_restart_are_bounded() {
    use std::sync::atomic::Ordering;
    const RANKS: i32 = 40;
    let store = TestStore::new();
    {
        let server = start_on(store.clone(), manual(), None).await;
        for rank in 0..RANKS {
            let mut put = open(&server, rank).await;
            put.send(batch(rank, 0..10), 10).await;
            assert_eq!(put.finish().await, [10]);
        }
    }
    store.knobs.delay_ms.store(20, Ordering::SeqCst);
    store.knobs.max_gets_in_flight.store(0, Ordering::SeqCst);
    let server = start_on(store.clone(), manual(), None).await;
    let mut puts = Vec::new();
    for rank in 0..RANKS {
        let mut put = open(&server, rank).await;
        put.send(batch(rank, 10..20), 20).await;
        puts.push(put);
    }
    let acks = futures::future::join_all(puts.into_iter().map(Put::finish)).await;
    assert!(acks.iter().all(|acks| acks == &[20]), "{acks:?}");
    let most = store.knobs.max_gets_in_flight.load(Ordering::SeqCst);
    assert!(most <= 16, "{most} parts read at once");
}

// --- Lane X6 (Nov 19, 2026): the server's watchdog and ingest ----------------------------------

/// RUST-16's open part. A rank whose rebuild failed is rebuilt once its wait has passed and the
/// store reads again, though it sends nothing more: the timed pass tries it. Until Nov 19, 2026
/// only a later part of the rank tried again, so a rank that sent nothing more (a job that ended,
/// or one that hung right then) stayed without a report and unjudged for good.
#[tokio::test]
async fn a_rank_whose_rebuild_failed_is_rebuilt_without_a_later_part() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let config = IngestConfig {
        flush_steps: 10,
        replay_backoff: Duration::from_millis(100),
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    let mut put = open_with(&server.address, RUN, 0, None, data_attempt_schema()).await;
    put.send(data_attempt_batch(1, 0..10), 1).await;
    assert_eq!(put.ack().await, Ok(1));
    status_until(&server, &store, "rank 0 judged", judged).await;
    store.knobs.fail_gets.store(true, Ordering::SeqCst);
    // A new attempt needs a rebuild from the store, which cannot be read.
    put.send(data_attempt_batch(2, 0..10), 2).await;
    assert_eq!(put.ack().await, Ok(2));
    status_until(&server, &store, "rank 0 not judged", |status| !judged(status)).await;
    store.knobs.fail_gets.store(false, Ordering::SeqCst);
    // Nothing more is sent. The flusher's pass, about once a second here, tries the rebuild again.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let status = written_status(&server, &store).await;
        if judged(&status) {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "never judged again without a later part: {}",
            status["run_state"]
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let report = json_in(&store, &format!("runs/{RUN}/rank=0/incidents.json")).await;
    assert_eq!(report["attempt"], serde_json::json!(2), "{report}");
    put.finish().await;
}

// --- Lane Y4 (Nov 20, 2026): dropped rows in the status, a report whose write failed -----------

/// L17. When writing a rank's `incidents.json` fails, the report is written again by the timed
/// flush once a short wait has passed, from the detectors the rank holds: no later part has to
/// come. Until Nov 20, 2026 the rank kept its detectors and had no report, and only its next part
/// wrote one; a rank that sent nothing more stayed unjudged for good.
#[tokio::test]
async fn a_report_whose_write_failed_is_written_again_without_a_later_part() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let config = IngestConfig {
        flush_steps: 10,
        replay_backoff: Duration::from_millis(100),
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    store.knobs.fail_incident_puts.store(1, Ordering::SeqCst);
    let mut put = open_with(&server.address, RUN, 0, None, data_attempt_schema()).await;
    put.send(data_attempt_batch(1, 0..10), 1).await;
    assert_eq!(put.ack().await, Ok(1), "the part is stored and acknowledged");
    // The part was judged and its report's write failed.
    let deadline = tokio::time::Instant::now() + SLOW_BOUND;
    while store.knobs.fail_incident_puts.load(Ordering::SeqCst) > 0 {
        assert!(tokio::time::Instant::now() < deadline, "the report was never written");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // Reads of parts and reports; not the one read of the run's status that takes up its replica
    // result (lane Z3).
    let reads = || store.knobs.gets.load(Ordering::SeqCst) - store.knobs.status_gets.load(Ordering::SeqCst);
    let rebuilds_before = reads();
    // Nothing more is sent. The flusher's pass, about once a second here, writes the report again.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let status = written_status(&server, &store).await;
        if judged(&status) {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "never judged without a later part: {}",
            status["run_state"]
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let report = json_in(&store, &format!("runs/{RUN}/rank=0/incidents.json")).await;
    assert_eq!(
        (&report["attempt"], &report["last_step"]),
        (&serde_json::json!(1), &serde_json::json!(9)),
        "{report}"
    );
    // The report came from the detectors held, not from a rebuild that read the rank's parts again.
    assert_eq!(reads(), rebuilds_before);
    put.finish().await;
}
