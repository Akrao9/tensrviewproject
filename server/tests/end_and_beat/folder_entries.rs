//! The folder's entries through `Ingest`: rows stored and acknowledged as a stream's are, the lines counted
//! (section 2.2), the rows held and not yet written, and a refused batch counted once.

use super::*;

// --- sections 5.3, 5.4 and 6: the beat file and the folder's end states, on the cases' clock ---------

#[test]
fn the_lines_skipped_and_left_out_are_in_the_rank_s_entry_only_when_not_zero() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    let got = folder_entry(&dog, t0);
    assert!(
        got.get("lines_skipped").is_none() && got.get("lines_left_out").is_none(),
        "{got}"
    );
    dog.folder_lines(&key, 3, 0, t0);
    let got = folder_entry(&dog, t0);
    assert_eq!(got["lines_skipped"], 3);
    assert!(got.get("lines_left_out").is_none(), "{got}");
    // Totals, as the reader keeps them in its offset object: set, never added.
    dog.folder_lines(&key, 5, 2, t0);
    dog.folder_lines(&key, 5, 2, t0);
    let got = folder_entry(&dog, t0);
    assert_eq!(
        (got["lines_skipped"].clone(), got["lines_left_out"].clone()),
        (json!(5), json!(2))
    );
    // Kept over a restart, from the entry.
    let status = dog.statuses(t0, true)[FOLDER_RUN].clone();
    let restarted = Watchdog::new(WatchdogConfig::default());
    assert_eq!(restarted.restore(FOLDER_RUN, &status, t0), Ok(true));
    let got = folder_entry(&restarted, t0);
    assert_eq!(
        (got["lines_skipped"].clone(), got["lines_left_out"].clone()),
        (json!(5), json!(2))
    );
    // A run state over a status with counts is as before: the counts are a count only.
    let reports: BTreeMap<i32, RankReport> = BTreeMap::new();
    let state = tensorquill_server::watchdog::run_state(&status, &reports);
    assert!(state["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .all(|reason| reason["code"] != "liveness_not_checked"));
}

// --- the same entries through `Ingest`, on the real clock ------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_folder_s_entries_through_ingest_read_as_a_stream_s_do() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let ingest = &server.ingest;
    let run = FOLDER_RUN;
    // A beat file with an interval of 50 ms: stale after the larger of three intervals and half the floor.
    let beat = folder_beat(1, 0, 0.05);
    assert!(
        ingest.folder_beat(run, 0, &beat).await.unwrap(),
        "the first look is a beat"
    );
    assert!(
        !ingest.folder_beat(run, 0, &beat).await.unwrap(),
        "the same counter is no beat"
    );
    // The attempt is placed in the rank's order as a heartbeat's is.
    assert!(dir
        .path()
        .join("runs")
        .join(run)
        .join("rank=0")
        .join("attempts.json")
        .is_file());
    assert_eq!(entry(&server, run)["stream"], "open");
    until("the beat stale", || entry(&server, run)["state"] == "reconnecting").await;
    until("the rank lost", || entry(&server, run)["state"] == "lost").await;
    assert!(ingest.folder_beat(run, 0, &folder_beat(2, 1, 0.05)).await.unwrap());
    assert_eq!(entry(&server, run)["stream"], "open");
    // The end, and its withdrawal.
    let closed = RankEnd::closed("closed", None);
    assert!(ingest.folder_end(run, 0, Some(closed), Some(ATTEMPT)).await.unwrap());
    assert_eq!(entry(&server, run)["state"], "finished");
    tokio::time::sleep(FLOOR).await;
    assert_eq!(entry(&server, run)["state"], "finished");
    ingest.folder_end(run, 0, None, Some(ATTEMPT)).await.unwrap();
    assert!(entry(&server, run).get("ended").is_none());
    // The counts, and a rank whose liveness cannot be judged.
    ingest.folder_lines(run, 0, 4, 1).await.unwrap();
    ingest.folder_liveness(run, 0, Some("no beat file")).await.unwrap();
    let got = entry(&server, run);
    assert_eq!(
        (got["lines_skipped"].clone(), got["lines_left_out"].clone()),
        (json!(4), json!(1)),
        "{got}"
    );
    assert_eq!(got["liveness"], "not_checked");
    ingest.write_watchdog().await;
    let written: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("runs").join(run).join("watchdog.json")).unwrap())
            .unwrap();
    assert_eq!(written["ranks"][0]["liveness"], "not_checked", "{written}");
    assert!(written["run_state"]["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|reason| reason["code"] == "liveness_not_checked"));
    // A run ID the store cannot hold, or a rank over the limit, is refused as a stream's would be.
    for (run, rank) in [("../up", 0), ("fine", 100_000), ("fine", -1)] {
        assert_eq!(
            ingest.folder_end(run, rank, None, None).await.unwrap_err().code(),
            tonic::Code::InvalidArgument,
            "{run} {rank}"
        );
        assert!(ingest.folder_rows(run, rank).is_err(), "{run} {rank}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_from_a_folder_are_stored_and_acknowledged_with_a_stream_s_checks_and_watermarks() {
    let dir = tempfile::tempdir().unwrap();
    let held_config = IngestConfig {
        flush_steps: 50,
        ..config()
    };
    let server = start(dir.path(), held_config).await;
    let run = "fr4-folder-rows";
    let mut rows = server.ingest.folder_rows(run, 0).unwrap();
    // Lane FR-2 runs it on a spawned task: the future is Send.
    fn send<T: Send>(future: T) -> T {
        future
    }
    send(rows.put(batch(run, 0..50), folder_metadata(run, &(0..50), 500).as_bytes()))
        .await
        .unwrap();
    rows.put(batch(run, 50..100), folder_metadata(run, &(50..100), 1000).as_bytes())
        .await
        .unwrap();
    assert_eq!(
        rows.acknowledged(),
        Some(1000),
        "two parts of 50 steps, each stored and acknowledged"
    );
    // Steps 100 to 120 held: the read API's `read_stops_at_stored`.
    rows.put(batch(run, 100..121), folder_metadata(run, &(100..121), 1210).as_bytes())
        .await
        .unwrap();
    assert_eq!(
        rows.acknowledged(),
        Some(1000),
        "nothing acknowledged before it is stored"
    );
    assert_eq!(stored_steps(dir.path(), run), (0..100).collect::<Vec<_>>());
    assert_eq!(
        server.ingest.held(run, 0),
        Some(Held {
            rows: 21,
            first_step: 100,
            last_step: 120
        })
    );
    // Rows sent again (a reader started again from its saved offset) are not stored twice.
    rows.put(batch(run, 90..121), folder_metadata(run, &(90..121), 1210).as_bytes())
        .await
        .unwrap();
    assert_eq!(server.ingest.held(run, 0).map(|held| held.rows), Some(21));
    assert_eq!(rows.flush().await.unwrap(), Some(1210));
    assert_eq!(server.ingest.held(run, 0), None);
    assert_eq!(stored_steps(dir.path(), run), (0..121).collect::<Vec<_>>());
    assert_eq!(entry(&server, run)["last_step"], 120);
    // The ten stored rows 90 to 99 sent again; the 21 held rows, kept by the batch of the same end offset before, are
    // not counted again (from Dec 2, 2026; until then the count was 31).
    assert_eq!(entry(&server, run)["rows_not_newer"], 10);
    // A batch of another run is refused as a stream's is, and nothing of it is stored.
    let refused = rows
        .put(
            batch(run, 121..122),
            folder_metadata("another-run", &(121..122), 1220).as_bytes(),
        )
        .await
        .unwrap_err();
    assert_eq!(refused.code(), tonic::Code::InvalidArgument);
    assert_eq!(rows.close().await.unwrap(), Some(1210));
    assert_eq!(stored_steps(dir.path(), run), (0..121).collect::<Vec<_>>());
    assert_eq!(server.ingest.held("never-seen", 0), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_s_rows_held_and_not_yet_written_are_counted_beside_the_buffer() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        IngestConfig {
            flush_steps: 50,
            ..config()
        },
    )
    .await;
    let run = "fr4-held";
    let mut all = messages(run, batch(run, 0..50), &metadata(run, &(0..50), 500, true, None), true);
    all.extend(messages(
        run,
        batch(run, 50..100),
        &metadata(run, &(50..100), 1000, true, None),
        false,
    ));
    all.extend(messages(
        run,
        batch(run, 100..121),
        &metadata(run, &(100..121), 1210, true, None),
        false,
    ));
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in all {
        sender.send(Ok(message)).unwrap();
    }
    let channel = Channel::from_shared(server.address.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut flight = FlightClient::new(channel);
    let mut acks = flight.do_put(UnboundedReceiverStream::new(outgoing)).await.unwrap();
    for want in [500, 1000] {
        let reply = tokio::time::timeout(BOUND, acks.next())
            .await
            .expect("no acknowledgement");
        let reply: Value = serde_json::from_slice(&reply.unwrap().unwrap().app_metadata).unwrap();
        assert_eq!(reply["end_byte_offset"], want);
    }
    until("steps 100 to 120 held", || server.ingest.held(run, 0).is_some()).await;
    assert_eq!(
        server.ingest.held(run, 0),
        Some(Held {
            rows: 21,
            first_step: 100,
            last_step: 120
        })
    );
    drop(sender); // the stream's end stores what it holds
    while let Some(reply) = tokio::time::timeout(BOUND, acks.next())
        .await
        .expect("the call never ended")
    {
        reply.unwrap();
    }
    assert_eq!(server.ingest.held(run, 0), None);
}

// --- round 7 of the lane's review --------------------------------------------------------------------------

/// A folder reader's replay of a rank whose file holds a line refused for its key column: rows 0..5, the refused
/// batch, then (a new `FolderRows`, as after a refusal) rows 5..8. Whether the refused batch was refused.
async fn replay_with_a_refusal(ingest: &Arc<Ingest>, run: &str) -> bool {
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch_of(run, 0, ATTEMPT, 0..5), fmeta(run, 0, &(0..5), 50).as_bytes())
        .await
        .unwrap();
    let refused = rows
        .put(batch_without_steps(run, 0), fmeta(run, 0, &(5..8), 80).as_bytes())
        .await
        .is_err_and(|status| status.code() == tonic::Code::InvalidArgument);
    drop(rows);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch_of(run, 0, ATTEMPT, 5..8), fmeta(run, 0, &(5..8), 110).as_bytes())
        .await
        .unwrap();
    rows.close().await.unwrap();
    refused
}

/// Round 7, item 2: a batch refused for good is counted once (DETECTOR_RULES part 8), also when it is sent again
/// after a restart: the rank's last refusal is carried in its status, so a restarted server knows it. For a settled
/// run let go of, the replay of the reader that started again (the rows, the refused batch, the rows after it,
/// the beat, the end) is nothing new: the run stays let go of and its watchdog.json byte-equal, restart after
/// restart. For a run still held (no end yet), the batch sent again after each of three restarts leaves
/// `refused_batch_keys` at one. Until round 7 the count was kept in the rank's buffer, which a restart or a
/// letting go throws away: it went 1, 2, 3, 4, and the settled run came back at each restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_batch_sent_again_after_restarts_is_counted_once() {
    let dir = tempfile::tempdir().unwrap();
    let (settled, held) = ("fr4-r7-refused-settled", "fr4-r7-refused-held");
    {
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        for run in [settled, held] {
            assert!(replay_with_a_refusal(ingest, run).await, "{run}: not refused");
            ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap();
        }
        ingest
            .folder_end(settled, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(settled));
        assert!(ingest.watchdog_statuses().contains_key(held));
    }
    let before = status_text(dir.path(), settled);
    let first: Value = serde_json::from_str(&before).unwrap();
    assert_eq!(first["ranks"][0]["refused_batch_keys"], json!({"step": 1}), "{first}");
    for restart in 0..3 {
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        ingest.restore_watchdog().await.unwrap();
        for run in [settled, held] {
            assert!(
                replay_with_a_refusal(ingest, run).await,
                "restart {restart}: {run} not refused"
            );
        }
        ingest
            .folder_beat(settled, 0, &beat_of(settled, 0, ATTEMPT, 5))
            .await
            .unwrap();
        ingest
            .folder_end(settled, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        assert!(
            !ingest.watchdog_statuses().contains_key(settled),
            "restart {restart}: came back"
        );
        assert_eq!(status_text(dir.path(), settled), before, "restart {restart}: rewritten");
        let entry = &ingest.watchdog_statuses()[held]["ranks"][0];
        assert_eq!(
            entry["refused_batch_keys"],
            json!({"step": 1}),
            "restart {restart}: {entry}"
        );
        eprintln!(
            "restart {restart}: the held rank's rows_not_newer {} (its replay's rows already stored)",
            entry["rows_not_newer"]
        );
    }
}

/// A batch of `run`'s rank 0 refused for its `step` column, its rows' bytes those of the made-up source `source`: whether
/// it was refused.
async fn refuse_from(ingest: &Arc<Ingest>, run: &str, source: usize) -> bool {
    let mut metadata = v3_keys(run, 0, &(5..8), 80);
    metadata["source_id"] = json!(hex(&sha256(format!("source {source}").as_bytes())));
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch_without_steps(run, 0), metadata.to_string().as_bytes())
        .await
        .is_err_and(|status| status.code() == tonic::Code::InvalidArgument)
}

/// A rank remembers where it refused batches of at most `REFUSALS_KEPT` (16) sources; a refusal of a source past them
/// is counted and not remembered, so the same bytes refused again are counted again: over, never under. For a run let
/// go of, that count is news like any other: the run comes back, its status is written with the new count, and it is
/// let go of again once settled, so a crafted sender that refuses 17 sources makes one come-back a resend while the
/// run is let go of (none while it is held). The rule was chosen in the review of Dec 7, 2026: a count kept without
/// bringing the run back would not reach its status on the store, and one not kept could be under. A refusal of a
/// source remembered, sent again, is nothing new and brings nothing back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refusal_past_the_places_remembered_is_counted_again_and_brings_a_run_let_go_of_back() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    let run = "refusals-past-the-places-remembered";
    let past = tensorquill_server::watchdog::REFUSALS_KEPT;
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch_of(run, 0, ATTEMPT, 0..5), fmeta(run, 0, &(0..5), 50).as_bytes())
        .await
        .unwrap();
    rows.close().await.unwrap();
    for source in 0..=past {
        assert!(refuse_from(ingest, run, source).await, "source {source} not refused");
    }
    let settle = || async {
        ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap();
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run), "{run} not let go of");
    };
    settle().await;
    let counted = |text: &str| serde_json::from_str::<Value>(text).unwrap()["ranks"][0]["refused_batch_keys"].clone();
    let before = status_text(dir.path(), run);
    assert_eq!(counted(&before), json!({"step": past + 1}), "{before}");
    // A source remembered: nothing new.
    assert!(refuse_from(ingest, run, 0).await);
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "came back for a refusal remembered"
    );
    assert_eq!(status_text(dir.path(), run), before);
    // The source past the places remembered: back, counted again, written, let go of again; each time.
    for again in 1..=3 {
        assert!(refuse_from(ingest, run, past).await);
        let entry = &ingest.watchdog_statuses()[run]["ranks"][0];
        assert_eq!(
            entry["refused_batch_keys"],
            json!({"step": past + 1 + again}),
            "{entry}"
        );
        assert_eq!(entry["state"], json!("finished"), "{entry}");
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        assert!(
            !ingest.watchdog_statuses().contains_key(run),
            "{run} not let go of again"
        );
        let written = status_text(dir.path(), run);
        assert_eq!(counted(&written), json!({"step": past + 1 + again}), "{written}");
    }
}
