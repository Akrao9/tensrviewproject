//! The status file (`watchdog.json`): progress, a hang and a finish, the refresh, the last write at a stop,
//! restarts, abandoned and finished runs let go of, and a status that cannot be read.

use super::*;

fn rank_states(server: &TestServer) -> Vec<(i64, String, String)> {
    server.ingest.watchdog_statuses()[RUN]["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["rank"].as_i64().unwrap(),
                r["state"].as_str().unwrap().to_string(),
                r["stream"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

#[tokio::test]
async fn the_watchdog_sees_progress_a_hang_and_a_clean_finish() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), watch_config(400), None).await;
    let mut ranks = Vec::new();
    for rank in 0..2 {
        let mut put = open(&server, rank).await;
        put.send_with_metadata(batch(rank, 0..50), world_metadata(rank, 3, 100))
            .await;
        ranks.push(put);
    }
    until("both ranks active", || {
        let states = rank_states(&server);
        states.len() == 2 && states.iter().all(|(_, state, _)| state == "active")
    })
    .await;
    let status = &server.ingest.watchdog_statuses()[RUN];
    assert_eq!(status["world_size"], 3);
    assert_eq!(status["ranks"][0]["last_step"], 49);
    // Rank 2 has not connected, but ranks start a moment apart: not missing yet.
    assert_eq!(status["missing_ranks"], serde_json::json!([]));
    assert_eq!(status["summary"], "active");

    // Rank 1 keeps its stream open and sends nothing new; rank 0 goes on.
    let mut rank0 = ranks.remove(0);
    let mut rank1 = ranks.remove(0);
    for step in [50, 100, 150] {
        tokio::time::sleep(Duration::from_millis(250)).await;
        rank0
            .send_with_metadata(batch(0, step..step + 50), world_metadata(0, 3, 100 + step))
            .await;
        // A resend of rows already kept is not progress.
        rank1
            .send_with_metadata(batch(1, 0..50), world_metadata(1, 3, 100))
            .await;
    }
    until("rank 1 silent", || {
        rank_states(&server)
            .iter()
            .any(|(rank, state, _)| *rank == 1 && state == "silent")
    })
    .await;
    assert_eq!(rank_states(&server)[0].1, "active");
    assert_eq!(server.ingest.watchdog_statuses()[RUN]["ranks"][1]["last_step"], 49);
    // Past the floor, the rank that never connected is named.
    assert_eq!(
        server.ingest.watchdog_statuses()[RUN]["missing_ranks"],
        serde_json::json!([2])
    );

    // The status file is what readers see. Wait for rank 0's last batch to land first.
    until("rank 0's last batch", || {
        server.ingest.watchdog_statuses()[RUN]["ranks"][0]["last_step"] == 199
    })
    .await;
    server.ingest.write_watchdog().await;
    let written: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("runs").join(RUN).join("watchdog.json")).unwrap())
            .unwrap();
    assert_eq!(written["summary"], "degraded");
    assert_eq!(written["ranks"][1]["state"], "silent");
    // An unchanged status is not written again, even though its clock fields moved.
    let path = dir.path().join("runs").join(RUN).join("watchdog.json");
    let first = std::fs::metadata(&path).unwrap().modified().unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    server.ingest.write_watchdog().await;
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), first);

    // A clean end is finished; a stream that is cut is not.
    let _ = rank0.finish().await;
    until("rank 0 finished", || rank_states(&server)[0].1 == "finished").await;
    // A stream that ends in an error, as a cut connection does, is dropped, not finished. A
    // bad batch is the way to make the server end one here.
    rank1
        .send_with_metadata(batch(1, 50..60), world_metadata(1, 3, 999).replace(RUN, "another-run"))
        .await;
    assert_eq!(rank1.ack().await, Err(Code::InvalidArgument));
    until("rank 1 dropped", || rank_states(&server)[1].2 == "dropped").await;
}

#[tokio::test]
async fn an_unchanged_status_is_written_again_after_the_refresh_time_until_the_run_finishes() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        status_refresh: Duration::from_millis(150),
        ..watch_config(60_000)
    };
    let server = start(dir.path(), config, None).await;
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 0..10), world_metadata(0, 1, 50)).await;
    until("the rank's batch", || {
        rank_states(&server).len() == 1 && server.ingest.watchdog_statuses()[RUN]["ranks"][0]["last_step"] == 9
    })
    .await;
    let path = dir.path().join("runs").join(RUN).join("watchdog.json");
    let read = || -> serde_json::Value { serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap() };
    server.ingest.write_watchdog().await;
    let first = read();
    assert_eq!(
        (first["summary"].as_str(), first["refresh_seconds"].as_f64()),
        (Some("active"), Some(0.15))
    );
    // Nothing moves in the run. Within the refresh time the file is left alone; after it
    // the same verdict is written again with a new time, which is how a reader knows the
    // server is still there.
    server.ingest.write_watchdog().await;
    assert_eq!(read()["written_at_ms"], first["written_at_ms"]);
    tokio::time::sleep(Duration::from_millis(200)).await;
    server.ingest.write_watchdog().await;
    let second = read();
    assert_eq!(second["summary"], "active");
    assert!(second["written_at_ms"].as_i64() > first["written_at_ms"].as_i64());

    // A finished run needs no watching, and its status is not written again.
    let _ = put.finish().await;
    until("the rank finished", || rank_states(&server)[0].1 == "finished").await;
    server.ingest.write_watchdog().await;
    let finished = read();
    assert_eq!(finished["summary"], "finished");
    tokio::time::sleep(Duration::from_millis(200)).await;
    server.ingest.write_watchdog().await;
    assert_eq!(read()["written_at_ms"], finished["written_at_ms"]);
}

#[tokio::test]
async fn the_last_write_before_shutdown_says_the_server_stopped() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), watch_config(60_000), None).await;
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 0..10), world_metadata(0, 1, 50)).await;
    until("the rank is seen", || rank_states(&server).len() == 1).await;
    server.ingest.write_watchdog().await;
    let path = dir.path().join("runs").join(RUN).join("watchdog.json");
    let live: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(
        (live["summary"].as_str(), live["server_running"].as_bool()),
        (Some("active"), Some(true))
    );
    server.ingest.write_watchdog_stopped().await;
    let stopped: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(
        (stopped["summary"].as_str(), stopped["server_running"].as_bool()),
        (Some("server_stopped"), Some(false))
    );
}

#[tokio::test]
async fn a_finished_run_keeps_its_verdict_when_the_server_stops() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), watch_config(60_000), None).await;
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 0..10), world_metadata(0, 1, 50)).await;
    let _ = put.finish().await;
    until("the rank finished", || rank_states(&server)[0].1 == "finished").await;
    server.ingest.write_watchdog_stopped().await;
    let path = dir.path().join("runs").join(RUN).join("watchdog.json");
    let status: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(status["summary"], "finished");
}

// ---------------------------------------------------------------------------------------------
// Object-store behaviour that differs from local disk: a write that reports failure, latency,
// the listings a restart costs. `TestStore` is an in-memory store with knobs.

/// Where in the store's record of writes (`Knobs::writes`) the last entry `what` (`begin` or `end`) of a path
/// that `is` holds stands, if any.
fn last_write(store: &TestStore, what: &str, is: impl Fn(&str) -> bool) -> Option<usize> {
    let writes = store.knobs.writes.lock().unwrap();
    writes.iter().rposition(|entry| {
        entry
            .strip_prefix(what)
            .and_then(|rest| rest.strip_prefix(' '))
            .is_some_and(&is)
    })
}

fn is_part(path: &str) -> bool {
    path.contains("/part-")
}

fn is_status(path: &str) -> bool {
    path.ends_with("watchdog.json")
}

/// A stop that comes while the timed flush is storing a part: the flush is let finish (its write is never
/// dropped, and the part is written once), its rows are acknowledged, and the stopped status is begun only after
/// the part is stored. The part's write is held in the test store until the stop has been asked for; a stop that
/// aborted the flusher (`task.abort()` in place of `task.await` in `Ingest::stop`) drops that write, and this test
/// fails on it. (Until Nov 18, 2026 the flusher was aborted, and the stopped status was written before the
/// buffers. Until Nov 30, 2026 the flush also judged the part with the server's own detectors, and this test held
/// the order through the rank's `incidents.json`; after that it read only the status's `last_step`, which the
/// watchdog knows when the batch is accepted, so it no longer held the order: round 2 of lane 4R's review.)
#[tokio::test]
async fn a_stop_lets_a_flush_in_progress_finish_and_writes_the_stopped_status_last() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let config = IngestConfig {
        flush_interval: Duration::from_millis(50),
        watchdog_interval: Duration::from_millis(50),
        ..manual()
    };
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), config);
    let tasks = [ingest.spawn_flusher(), ingest.spawn_watchdog()];
    let server = serve_ingest(ingest, None).await;
    store.knobs.hold_parts.store(true, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..10), 100).await;
    until_within("the timed flush writing the part", SLOW_BOUND, || {
        store.knobs.held_parts.load(Ordering::SeqCst) == 1
    })
    .await;
    let ingest = server.ingest.clone();
    let stopping = tokio::spawn(async move { ingest.stop(tasks).await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !stopping.is_finished(),
        "the stop did not wait for the flush in progress"
    );
    store.knobs.hold_parts.store(false, Ordering::SeqCst);
    stopping.await.unwrap().unwrap();

    assert_eq!(
        store.knobs.abandoned_puts.load(Ordering::SeqCst),
        0,
        "a write was dropped: {:?}",
        store.knobs.writes.lock().unwrap()
    );
    let begun_parts = store
        .knobs
        .writes
        .lock()
        .unwrap()
        .iter()
        .filter(|entry| entry.starts_with("begin ") && is_part(entry))
        .count();
    assert_eq!(begun_parts, 1, "{:?}", store.knobs.writes.lock().unwrap());
    assert_eq!(put.ack().await, Ok(100), "the flush in progress acknowledged its rows");
    let (part_stored, status_begun) = (
        last_write(&store, "end", is_part),
        last_write(&store, "begin", is_status),
    );
    assert!(
        part_stored.is_some() && status_begun > part_stored,
        "{:?}",
        store.knobs.writes.lock().unwrap()
    );
    let status = json_in(&store, "runs/run-a/watchdog.json").await;
    assert_eq!(
        (status["summary"].as_str(), status["server_running"].as_bool()),
        (Some("server_stopped"), Some(false))
    );
    assert_eq!(status["ranks"][0]["last_step"], 9, "{status}");
    // Nothing is taken after the stop.
    put.send(batch(0, 10..20), 200).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
}

/// A stop with rows only buffered (no flush is due): `Ingest::stop` stores them as a part (`shutdown`) and only
/// then begins the stopped status, so the last `watchdog.json` comes after the last part. A stop that wrote the
/// stopped status before the buffers (`shutdown` after `write_watchdog_stopped`, as before Nov 18, 2026) fails
/// here: the store's record of writes shows the part begun after the last status. Round 2 of lane 4R's review.
#[tokio::test]
async fn a_stop_stores_the_buffered_rows_before_it_begins_the_stopped_status() {
    let store = TestStore::new();
    let config = IngestConfig {
        flush_interval: Duration::from_secs(3600),
        watchdog_interval: Duration::from_millis(50),
        ..manual()
    };
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), config);
    let tasks = [ingest.spawn_flusher(), ingest.spawn_watchdog()];
    let server = serve_ingest(ingest, None).await;
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..10), 100).await;
    until_within("the rows taken", SLOW_BOUND, || {
        server.ingest.watchdog_statuses()[RUN]["ranks"][0]["last_step"] == 9
    })
    .await;
    // A status written while the rows wait, so that the record holds one before the stop as well.
    until_within("a status written while the rows wait", SLOW_BOUND, || {
        last_write(&store, "end", is_status).is_some()
    })
    .await;
    assert_eq!(last_write(&store, "begin", is_part), None, "the rows are only buffered");
    server.ingest.stop(tasks).await.unwrap();
    let (part_begun, part_stored) = (last_write(&store, "begin", is_part), last_write(&store, "end", is_part));
    let status_begun = last_write(&store, "begin", is_status);
    assert!(
        part_begun.is_some() && part_stored > part_begun && status_begun > part_stored,
        "the stopped status must be begun after the last part is stored: {:?}",
        store.knobs.writes.lock().unwrap()
    );
    let status = json_in(&store, "runs/run-a/watchdog.json").await;
    assert_eq!(status["summary"], "server_stopped", "{status}");
    assert_eq!(put.ack().await, Ok(100));
}

// ---------------------------------------------------------------------------------------------
// The watchdog across a restart, on local disk.

/// Two ranks of a run of two: rank 0 steps on, rank 1 sent one batch and went quiet. Returns once
/// rank 1 is silent and the file says so.
async fn a_run_with_a_silent_rank(server: &TestServer) -> (Put, Put) {
    let mut rank0 = open(server, 0).await;
    let mut rank1 = open(server, 1).await;
    for rank in [&mut rank0, &mut rank1] {
        let n = rank.rank;
        rank.send_with_metadata(batch(n, 0..50), world_metadata(n, 2, 100))
            .await;
    }
    for step in [50, 100, 150, 200, 250, 300] {
        tokio::time::sleep(Duration::from_millis(150)).await;
        rank0
            .send_with_metadata(batch(0, step..step + 50), world_metadata(0, 2, 100 + step))
            .await;
    }
    until("rank 1 silent", || {
        rank_states(server)
            .iter()
            .any(|(rank, state, _)| *rank == 1 && state == "silent")
    })
    .await;
    (rank0, rank1)
}

#[tokio::test]
async fn a_killed_servers_silent_rank_gets_a_fresh_window_and_keeps_the_quiet_time_it_shows() {
    let dir = tempfile::tempdir().unwrap();
    let old = start(dir.path(), watch_config(400), None).await;
    let (_rank0, _rank1) = a_run_with_a_silent_rank(&old).await;
    old.ingest.write_watchdog().await;
    let before = read_status(dir.path());
    assert_eq!(before["summary"], "degraded");
    assert_eq!(before["incidents"][0]["kind"], "rank_silent");
    let quiet_before = before["ranks"][1]["seconds_since_progress"].as_f64().unwrap();
    assert!(quiet_before >= 0.4, "{quiet_before}");
    // The old server is killed: its last file stays, and nothing more is written by it. (Its open
    // streams are not the new server's.)
    drop(old);
    tokio::time::sleep(Duration::from_millis(300)).await; // an outage

    let new = start(dir.path(), watch_config(400), None).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 1);
    // The first status after the restart, with no sender reconnected: every rank has a fresh
    // window from the restart (decided Nov 17, 2026), so no stall yet; the quiet time it shows is
    // the one it had (not reset, and not grown by the outage).
    let status = &new.ingest.watchdog_statuses()[RUN];
    assert_eq!(status["summary"], "active");
    assert!(status["incidents"].as_array().unwrap().is_empty(), "{status}");
    assert_eq!(status["ranks"][1]["state"], "reconnecting");
    assert_eq!(status["ranks"][1]["stream"], "dropped");
    assert_eq!(status["ranks"][1]["last_step"], 49);
    assert_eq!(status["ranks"][0]["last_step"], before["ranks"][0]["last_step"]);
    let quiet_after = status["ranks"][1]["seconds_since_progress"].as_f64().unwrap();
    assert!(
        quiet_after >= quiet_before && quiet_after < quiet_before + 0.25,
        "{quiet_before} -> {quiet_after}"
    );
    assert_eq!(status["world_size"], 2);
    // The file now says the new server is watching.
    new.ingest.write_watchdog().await;
    let after = read_status(dir.path());
    assert_eq!(after["server_running"], true);
    assert!(after["written_at_ms"].as_i64() > before["written_at_ms"].as_i64());

    // The silent rank's sender returns with nothing new: silent again once its window from the
    // restart has passed. The other rank's batch makes it active again.
    let _rank1 = open(&new, 1).await;
    until("rank 1 silent again", || rank_states(&new)[1].1 == "silent").await;
    let mut rank0 = open(&new, 0).await;
    rank0
        .send_with_metadata(batch(0, 400..450), world_metadata(0, 2, 500))
        .await;
    until("rank 0's batch", || {
        new.ingest.watchdog_statuses()[RUN]["ranks"][0]["last_step"] == 449
    })
    .await;
    assert_eq!(rank_states(&new)[0].1, "active");
}

#[tokio::test]
async fn a_clean_stop_says_server_stopped_and_the_stall_comes_back_after_the_fresh_window() {
    let dir = tempfile::tempdir().unwrap();
    let old = start(dir.path(), watch_config(400), None).await;
    let (_rank0, _rank1) = a_run_with_a_silent_rank(&old).await;
    old.ingest.write_watchdog_stopped().await;
    let stopped = read_status(dir.path());
    assert_eq!(
        (
            stopped["summary"].as_str(),
            stopped["incidents"].as_array().map(Vec::len)
        ),
        (Some("server_stopped"), Some(0))
    );
    drop(old);

    let new = start(dir.path(), watch_config(400), None).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 1);
    let status = &new.ingest.watchdog_statuses()[RUN];
    assert_eq!(
        (status["summary"].as_str(), status["server_running"].as_bool()),
        (Some("active"), Some(true))
    );
    assert_eq!(status["ranks"][1]["state"], "reconnecting");
    // No sender comes back: after the window both ranks are lost and the run is stalled.
    until("the stall back", || {
        new.ingest.watchdog_statuses()[RUN]["summary"] == "stalled"
    })
    .await;
    let status = &new.ingest.watchdog_statuses()[RUN];
    assert_eq!(
        (&status["incidents"][0]["kind"], &status["incidents"][0]["assessment"]),
        (&serde_json::json!("job_stalled"), &serde_json::json!("lost_connection"))
    );
    new.ingest.write_watchdog().await;
    assert_eq!(read_status(dir.path())["summary"], "stalled");
}

#[tokio::test]
async fn a_finished_run_is_left_alone_by_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let old = start(dir.path(), watch_config(60_000), None).await;
    let mut put = open(&old, 0).await;
    put.send_with_metadata(batch(0, 0..10), world_metadata(0, 1, 50)).await;
    let _ = put.finish().await;
    until("finished", || rank_states(&old)[0].1 == "finished").await;
    old.ingest.write_watchdog_stopped().await;
    let path = dir.path().join("runs").join(RUN).join("watchdog.json");
    let written = std::fs::metadata(&path).unwrap().modified().unwrap();
    drop(old);
    tokio::time::sleep(Duration::from_millis(50)).await;

    let new = start(dir.path(), watch_config(60_000), None).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 0);
    assert!(new.ingest.watchdog_statuses().is_empty());
    new.ingest.write_watchdog().await;
    new.ingest.write_watchdog_stopped().await;
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), written);
    assert_eq!(read_status(dir.path())["summary"], "finished");
}

#[tokio::test]
async fn an_abandoned_run_stops_being_refreshed_and_is_not_taken_up_again() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        status_refresh: Duration::from_millis(100),
        abandon_after: Duration::from_millis(300),
        ..watch_config(60_000)
    };
    let old = start(dir.path(), config.clone(), None).await;
    let mut put = open(&old, 0).await;
    put.send_with_metadata(batch(0, 0..10), world_metadata(0, 1, 50)).await;
    until("the rank is seen", || rank_states(&old).len() == 1).await;
    // The stream is cut and nothing comes back.
    put.send_with_metadata(batch(0, 10..20), world_metadata(0, 1, 9).replace(RUN, "another-run"))
        .await;
    assert_eq!(put.ack().await, Err(Code::InvalidArgument));
    until("dropped", || rank_states(&old)[0].2 == "dropped").await;
    tokio::time::sleep(Duration::from_millis(350)).await;
    old.ingest.write_watchdog().await;
    let abandoned = read_status(dir.path());
    assert_eq!(abandoned["abandoned"], true);
    // From here on the status is not rewritten, although its refresh time has long passed.
    tokio::time::sleep(Duration::from_millis(250)).await;
    old.ingest.write_watchdog().await;
    assert_eq!(read_status(dir.path())["written_at_ms"], abandoned["written_at_ms"]);
    drop(old);

    let new = start(dir.path(), config, None).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 0);
    assert!(new.ingest.watchdog_statuses().is_empty());
}

#[tokio::test]
async fn a_status_that_cannot_be_read_does_not_stop_the_server_or_the_other_runs() {
    let dir = tempfile::tempdir().unwrap();
    {
        let old = start(dir.path(), watch_config(60_000), None).await;
        let mut put = open(&old, 0).await;
        put.send_with_metadata(batch(0, 0..10), world_metadata(0, 1, 50)).await;
        until("the rank is seen", || rank_states(&old).len() == 1).await;
        old.ingest.write_watchdog().await;
    }
    // Another run's file is not JSON, a third is JSON of the wrong shape.
    for (run, content) in [
        ("broken", "{not json"),
        (
            "other",
            "{\"run_id\":\"other\",\"schema_version\":1,\"ranks\":[{}],\"restart\":[{}]}",
        ),
    ] {
        let directory = dir.path().join("runs").join(run);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("watchdog.json"), content).unwrap();
    }
    let new = start(dir.path(), watch_config(60_000), None).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 1);
    assert_eq!(new.ingest.watchdog_statuses().keys().collect::<Vec<_>>(), [RUN]);
}

// --- Lane V6 (Nov 19, 2026): the server's watchdog and ingest ----------------------------------

/// RS14. With the watchdog's interval at zero (the status file off), a stop writes what is buffered and writes
/// no status: it wrote one at shutdown.
#[tokio::test]
async fn with_the_status_file_off_a_stop_writes_no_status() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), watch_config(60_000), None).await;
    let mut flight = client(&server).await;
    flight
        .do_action(Action::new(
            "heartbeat",
            format!("{{\"run_id\":\"{RUN}\",\"rank\":0,\"phase\":\"train\",\"interval_seconds\":15}}"),
        ))
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut put = open(&server, 1).await;
    put.send(batch(1, 0..10), 50).await;
    until("rank 1's rows taken", || {
        server.ingest.watchdog_statuses()[RUN]["ranks"][1]["last_step"] == 9
    })
    .await;
    server.ingest.stop([]).await.unwrap();
    assert_eq!(stored_steps(dir.path())[&1], (0..10).collect::<Vec<_>>());
    assert!(!dir.path().join("runs").join(RUN).join("watchdog.json").exists());
}

fn batch_of(run_id: &str, rank: i32, steps: std::ops::Range<i64>) -> RecordBatch {
    let steps: Vec<i64> = steps.collect();
    let n = steps.len();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int32Array::from(vec![1; n])),
            Arc::new(StringArray::from(vec![run_id; n])),
            Arc::new(Int32Array::from(vec![rank; n])),
            Arc::new(Int64Array::from(steps.clone())),
            Arc::new(Float64Array::from(vec![0.5; n])),
            Arc::new(StringArray::from(vec!["{}"; n])),
        ],
    )
    .unwrap()
}

fn metadata_of(run_id: &str, rank: i32, end: i64) -> String {
    format!(
        "{{\"schema_version\":1,\"run_id\":\"{run_id}\",\"rank\":{rank},\"end_byte_offset\":{end},\"world_size\":1}}"
    )
}

/// One rank of `run_id` sends `steps` and closes its stream; the offsets it was told.
async fn a_short_run(server: &TestServer, run_id: &str, steps: std::ops::Range<i64>) -> Vec<i64> {
    let mut put = open_as(server, run_id, 0, None).await;
    let end = steps.end;
    put.send_with_metadata(batch_of(run_id, 0, steps), metadata_of(run_id, 0, end))
        .await;
    put.finish().await
}

/// RS13. A long-lived server lets a run go once its status reads finished, is written so, and
/// the grace has passed: twenty short runs one after another leave nothing held. A rank of a run
/// let go that comes back is taken as after a restart: its watermark from the store (a resend
/// stores nothing twice).
#[tokio::test]
async fn finished_runs_are_let_go_and_one_that_comes_back_is_taken_as_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let held = IngestConfig {
        evict_after: Duration::from_secs(3600),
        ..watch_config(60_000)
    };
    let server = start(dir.path(), held, None).await;
    assert_eq!(a_short_run(&server, "kept", 0..10).await, [10]);
    server.ingest.write_watchdog().await;
    assert_eq!(server.ingest.runs_held(), 1, "inside the grace a finished run is kept");

    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        evict_after: Duration::ZERO,
        ..watch_config(60_000)
    };
    let server = start(dir.path(), config, None).await;
    for n in 0..20 {
        let run_id = format!("run-{n}");
        assert_eq!(a_short_run(&server, &run_id, 0..10).await, [10]);
        // A pass that finds a buffer still in use leaves the run to the next one.
        let deadline = tokio::time::Instant::now() + SLOW_BOUND;
        loop {
            server.ingest.write_watchdog().await;
            if server.ingest.runs_held() == 0 {
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "{run_id} never let go of");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let status = json_file(&dir.path().join("runs").join(&run_id).join("watchdog.json"));
        assert_eq!(status["summary"], "finished", "{status}");
    }
    // A run that is not finished is kept.
    let mut open_run = open_as(&server, "still-open", 0, None).await;
    open_run
        .send_with_metadata(batch_of("still-open", 0, 0..10), metadata_of("still-open", 0, 10))
        .await;
    until("the open run's rows taken", || {
        server.ingest.watchdog_statuses()["still-open"]["ranks"][0]["last_step"] == 9
    })
    .await;
    server.ingest.write_watchdog().await;
    assert_eq!(server.ingest.runs_held(), 1);

    // run-3 comes back: a resend of its rows and ten new ones.
    assert_eq!(a_short_run(&server, "run-3", 0..20).await, [20]);
    let steps: Vec<i64> = part_files(&dir.path().join("runs").join("run-3"))
        .iter()
        .flat_map(|path| {
            let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap()).unwrap();
            reader
                .build()
                .unwrap()
                .flat_map(|batch| {
                    let batch = batch.unwrap();
                    let steps = batch.column_by_name("step").unwrap();
                    steps.as_any().downcast_ref::<Int64Array>().unwrap().values().to_vec()
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(steps, (0..20).collect::<Vec<_>>());
    server.ingest.write_watchdog().await;
    let status = json_file(&dir.path().join("runs").join("run-3").join("watchdog.json"));
    assert_eq!(status["summary"], "finished", "{status}");
    assert_eq!(server.ingest.runs_held(), 1, "only the open run");
    // A heartbeat for a rank let go of finds nothing: the rank is watched afresh, as after a
    // restart (a rank first seen by a beat is `starting`). The SDK stops its heartbeat before it
    // closes its stream, so only a job started again, or another sender, can send one this late.
    let mut flight = client(&server).await;
    flight
        .do_action(Action::new(
            "heartbeat",
            "{\"run_id\":\"run-5\",\"rank\":0,\"phase\":\"train\",\"interval_seconds\":15}".to_string(),
        ))
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let rank = &server.ingest.watchdog_statuses()["run-5"]["ranks"][0];
    assert_eq!(
        (rank["state"].as_str(), rank["last_step"].as_i64()),
        (Some("starting"), None),
        "{rank}"
    );
    // A restarted server takes up the open run only.
    drop(open_run);
    let restarted = Ingest::new(
        Storage::new(
            Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap()),
            "".into(),
        ),
        watch_config(60_000),
    );
    assert_eq!(restarted.restore_watchdog().await.unwrap(), 1);
}

/// RS13. With the status file off a settled run is let go of all the same, and no status is written.
#[tokio::test]
async fn with_the_status_file_off_a_finished_run_is_let_go_of() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        evict_after: Duration::ZERO,
        ..watch_config(60_000)
    };
    let server = start(dir.path(), config, None).await;
    assert_eq!(a_short_run(&server, "run-0", 0..10).await, [10]);
    assert_eq!(server.ingest.runs_held(), 1);
    let task = server.ingest.spawn_watchdog(); // its first round is at once
    until("the finished run let go of", || server.ingest.runs_held() == 0).await;
    server.ingest.stop([task]).await.unwrap();
    assert!(!dir.path().join("runs").join("run-0").join("watchdog.json").exists());
}

// --- Lane Y4 (Nov 20, 2026): dropped rows in the status, a report whose write failed -----------

/// Lane Z3's rule, kept for the judge's cross-rank object (one-engine contract I8): with the judge's intake on, a
/// run's cross-rank fields (its `replica` result among them) are taken up from its last `watchdog.json` before the
/// server writes over it. When that read fails, no status is written for the run until it succeeds: the result
/// written before is never replaced by one that lacks it. (Until Nov 30, 2026 the server's own replica comparison
/// took it up, with or without the intake.)
#[tokio::test]
async fn a_status_that_cannot_be_read_is_not_written_over_until_its_replica_result_is_taken_up() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let written = serde_json::json!({"v": 1, "tolerance": 1e-6,
        "steps": [{"launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "group": [0, 1], "step": 99, "coverage": "complete",
            "fingerprints": "drift", "drift_parameters": ["w"], "signatures": "agree"}],
        "replica_drift": [{"step": 99, "parameters": ["w"], "source": "replica",
            "launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "group": [0, 1]}]});
    let path = object_store::path::Path::from(format!("runs/{RUN}/watchdog.json"));
    let before = serde_json::json!({"summary": "finished", "replica": written});
    store
        .inner
        .put(&path, serde_json::to_vec(&before).unwrap().into())
        .await
        .unwrap();
    let config = IngestConfig {
        judge_intake: true,
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    let _put = open(&server, 0).await;
    until("the run is watched", || {
        server.ingest.watchdog_statuses().contains_key(RUN)
    })
    .await;
    store.knobs.fail_gets.store(true, Ordering::SeqCst);
    server.ingest.write_watchdog().await;
    assert_eq!(json_in(&store, &format!("runs/{RUN}/watchdog.json")).await, before);
    store.knobs.fail_gets.store(false, Ordering::SeqCst);
    server.ingest.write_watchdog().await;
    let status = json_in(&store, &format!("runs/{RUN}/watchdog.json")).await;
    assert_eq!(status["replica"], written, "{status}");
    assert_eq!(status["run_state"]["state"], "unhealthy", "{status}");
}
