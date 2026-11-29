//! The beat file and the folder's end states (sections 5.3, 5.4 and 6), on the cases' clock and on the real
//! one.

use super::*;

// --- the cases ------------------------------------------------------------------------------------

fn rules() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/folder_route/cases.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    document["rules"].clone()
}

// --- sections 5.3, 5.4 and 6: the beat file and the folder's end states, on the cases' clock ---------

#[test]
fn every_beat_case_is_fresh_or_stale_by_the_server_s_clock() {
    for case in cases("beat") {
        let name = case["name"].as_str().unwrap();
        let dog = Watchdog::new(WatchdogConfig::default());
        let t0 = Instant::now();
        let interval = case["interval_seconds"].as_f64().unwrap();
        let mut seen = Vec::new();
        for look in case["looks"].as_array().unwrap() {
            let now = at(t0, look["at"].as_f64().unwrap());
            // A wall time in the file (`written_at`) is one more key the reader passes over.
            let mut text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": FOLDER_RUN, "rank": 0,
                                  "attempt": ATTEMPT, "phase": "train", "work": 0, "beat": look["beat"],
                                  "interval_seconds": interval});
            if let Some(written) = look.get("written_at") {
                text["written_at"] = written.clone();
            }
            let beat = read_beat_file(text.to_string().as_bytes(), FOLDER_RUN, 0).unwrap();
            dog.folder_beat(&folder_key(), &beat, now);
            let entry = folder_entry(&dog, now);
            seen.push(if entry["stream"] == "open" { "fresh" } else { "stale" });
        }
        let want: Vec<&str> = case["expect"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(seen, want, "{name}");
    }
}

/// One end-state case, as lane FR-2's reader hands what the folder holds to the watchdog: the rank stored a
/// batch at t0; then its beat file (none, fresh with the work counter still for so long, or stale for so
/// long), the filesystem's kind, and the end marker or stop notice that matches the file's size.
fn folder_case(folder: &Value) -> (Value, Value) {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    let interval = 15.0;
    let window = rules()["beat_stale_intervals"].as_f64().unwrap() * interval;
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    if folder["fs"] == "network" {
        dog.folder_liveness(&key, Some("the records folder is on a network filesystem"), t0);
    }
    let now = match folder["beat"].as_str().unwrap_or("none") {
        "none" => {
            dog.folder_liveness(&key, Some("no beat file"), t0);
            t0
        }
        "fresh" => {
            // A beat every interval, its counter moving and its work counter still, up to now.
            let still = folder["work_still_for"].as_f64().unwrap_or(0.0);
            let (mut seconds, mut beat) = (0.0, 1);
            loop {
                dog.folder_beat(&key, &folder_beat(beat, 10, interval), at(t0, seconds));
                if seconds >= still {
                    break;
                }
                seconds = (seconds + interval).min(still);
                beat += 1;
            }
            at(t0, still)
        }
        "stale" => {
            dog.folder_beat(&key, &folder_beat(1, 10, interval), t0);
            at(t0, window + folder["stale_for"].as_f64().unwrap())
        }
        other => panic!("{other}"),
    };
    match folder["marker"].as_str() {
        Some("closed") => {
            dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), now);
        }
        Some("raised") => {
            let raised = RankEnd::closed("raised", Some("RuntimeError"));
            dog.folder_end(&key, Some(raised), Some(ATTEMPT), now);
        }
        Some("written_after_close") => {
            // A marker the reader took, then found the file grown past: withdrawn.
            dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), now);
            dog.folder_end(&key, None, Some(ATTEMPT), now);
        }
        _ => {}
    }
    if folder["stop"] == "present" {
        dog.folder_end(
            &key,
            Some(RankEnd::capture_stopped("sink_error", Some(7))),
            Some(ATTEMPT),
            now,
        );
    }
    let status = dog.statuses(now, true)[FOLDER_RUN].clone();
    (status["ranks"][0].clone(), status)
}

#[test]
fn every_folder_end_state_case_reads_as_the_case_says() {
    for case in cases("end_state") {
        let name = case["name"].as_str().unwrap();
        let (got, status) = folder_case(&case["folder"]);
        let expect = &case["expect"];
        assert_eq!(got["state"], expect["state"], "{name}: {got}");
        match expect.get("ended") {
            Some(ended) => assert_eq!(&got["ended"], ended, "{name}: {got}"),
            None => assert!(got.get("ended").is_none(), "{name}: {got}"),
        }
        match expect.get("liveness") {
            Some(liveness) => {
                assert_eq!(&got["liveness"], liveness, "{name}: {got}");
                assert!(
                    got["liveness_reason"].as_str().is_some_and(|why| !why.is_empty()),
                    "{name}: {got}"
                );
                // The stall kinds cannot be judged: the run is degraded, and says why.
                let state = tensorquill_server::watchdog::run_state(&status, &BTreeMap::new(), true);
                let reason = state["reasons"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|reason| reason["code"] == "liveness_not_checked")
                    .unwrap_or_else(|| panic!("{name}: {state}"))
                    .clone();
                assert_eq!(reason["state"], "degraded", "{name}");
                assert_eq!(reason["kinds"], json!(["rank_silent", "job_stalled"]), "{name}");
                assert_eq!(reason["ranks"], json!([0]), "{name}");
                assert_ne!(state["state"], "healthy", "{name}");
            }
            None => assert!(got.get("liveness").is_none(), "{name}: {got}"),
        }
        // Never `finished` without an end (F7), and a rank whose liveness is not judged is never called
        // silent, reconnecting or lost.
        if got.get("ended").is_none() {
            assert_ne!(got["state"], "finished", "{name}");
        }
        if got.get("liveness").is_some() {
            assert!(
                !["silent", "reconnecting", "lost"].contains(&got["state"].as_str().unwrap()),
                "{name}"
            );
        }
    }
}

#[test]
fn a_killed_job_reads_lost_within_the_floor_plus_the_stale_window_and_never_finished() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
    let window = 45.0;
    let floor = rules()["silent_floor_seconds"].as_f64().unwrap();
    assert_eq!(folder_entry(&dog, at(t0, window - 0.001))["state"], "active");
    assert_eq!(folder_entry(&dog, at(t0, window))["state"], "reconnecting");
    assert_eq!(folder_entry(&dog, at(t0, window + floor))["state"], "reconnecting");
    let lost = folder_entry(&dog, at(t0, window + floor + 0.1));
    assert_eq!(lost["state"], "lost", "{lost}");
    assert_eq!(lost["stream"], "dropped");
    for seconds in [1_000.0, 100_000.0, 1_000_000.0] {
        assert_ne!(folder_entry(&dog, at(t0, seconds))["state"], "finished");
    }
    // A stale beat whose rank was stopped keeps its stall through the drop, as a stream that drops does.
    let dog = Watchdog::new(WatchdogConfig::default());
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    for (beat, seconds) in [(1, 0.0), (2, 300.0), (3, 315.0)] {
        dog.folder_beat(&key, &folder_beat(beat, 10, 15.0), at(t0, seconds));
    }
    assert_eq!(folder_entry(&dog, at(t0, 330.0))["state"], "silent");
    let dropped = folder_entry(&dog, at(t0, 361.0));
    assert_eq!(dropped["state"], "reconnecting", "{dropped}");
    assert_eq!(dropped["stopped_as"], "silent", "{dropped}");
    assert_eq!(dropped["severity"], "warning", "{dropped}");
}

#[test]
fn a_beat_after_the_folder_s_end_leaves_the_rank_ended_and_a_new_attempt_reopens_it() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
    dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), at(t0, 1.0));
    // The session's last beat, written at its close, seen after its end marker.
    dog.folder_beat(&key, &folder_beat(2, 10, 15.0), at(t0, 2.0));
    for seconds in [2.0, 100.0, 10_000.0] {
        let got = folder_entry(&dog, at(t0, seconds));
        assert_eq!(got["state"], "finished", "{got}");
        assert_eq!(got["ended"], json!({"state": "closed", "outcome": "closed"}));
    }
    // The job started again under its run ID: a new attempt owns the rank, and the end is gone.
    let mut next = folder_beat(1, 0, 15.0);
    next.attempt = Some(ATTEMPT + 1);
    dog.folder_beat(&key, &next, at(t0, 20_000.0));
    let got = folder_entry(&dog, at(t0, 20_000.0));
    assert_eq!(got["stream"], "open", "{got}");
    assert_eq!(got["attempt"], ATTEMPT + 1, "{got}");
    assert!(got.get("ended").is_none(), "{got}");
    assert_ne!(got["state"], "finished");
}

/// Round 7, item 1, for a rank still held (the review of round 7): a beat naming no attempt is never taken for a
/// rank that ended, closed by its end marker or ended by a stop notice: its state, its end, its last step and the
/// beat its status carries stay as they were. A beat naming the rank's attempt after its end is taken as before
/// (the session's last beat, written at its close: `a_beat_after_the_folder_s_end_leaves_the_rank_ended...`).
#[test]
fn a_beat_naming_no_attempt_is_not_taken_for_a_held_rank_that_ended() {
    for end in [
        RankEnd::closed("closed", None),
        RankEnd::capture_stopped("sink_error", Some(3)),
    ] {
        let dog = Watchdog::new(WatchdogConfig::default());
        let key = folder_key();
        let t0 = Instant::now();
        dog.batch(&key, ATTEMPT, Some(4), None, t0);
        dog.folder_end(&key, Some(end.clone()), Some(ATTEMPT), at(t0, 1.0));
        let before = dog.statuses(at(t0, 2.0), true)[FOLDER_RUN].clone();
        let text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": FOLDER_RUN, "rank": 0, "phase": "train",
                          "work": 5, "beat": 9, "interval_seconds": 15.0, "capture_stopped": "sink_error"});
        let beat = read_beat_file(text.to_string().as_bytes(), FOLDER_RUN, 0).unwrap();
        assert_eq!(beat.attempt, None);
        assert!(!dog.folder_beat(&key, &beat, at(t0, 2.0)), "{end:?}: taken");
        let after = dog.statuses(at(t0, 2.0), true)[FOLDER_RUN].clone();
        for field in ["state", "ended", "last_step", "attempt"] {
            assert_eq!(after["ranks"][0][field], before["ranks"][0][field], "{end:?}: {field}");
        }
        assert_eq!(
            after["restart"][0]["beat"], before["restart"][0]["beat"],
            "{end:?}: the beat carried"
        );
    }
}

#[test]
fn an_end_found_before_the_rank_s_first_beat_or_rows_is_kept_when_they_come() {
    // A server started over a finished folder: the reader may find the end marker before it reads the
    // beat file or the rows, in any order.
    let key = folder_key();
    let t0 = Instant::now();
    for order in ["beat then rows", "rows then beat"] {
        let dog = Watchdog::new(WatchdogConfig::default());
        let stopped = RankEnd::capture_stopped("sink_error", Some(7));
        assert!(dog.folder_end(&key, Some(stopped.clone()), Some(ATTEMPT), t0));
        if order == "beat then rows" {
            dog.folder_beat(&key, &folder_beat(4, 10, 15.0), at(t0, 1.0));
            dog.batch(&key, ATTEMPT, Some(9), None, at(t0, 1.0));
        } else {
            dog.batch(&key, ATTEMPT, Some(9), None, at(t0, 1.0));
            dog.folder_beat(&key, &folder_beat(4, 10, 15.0), at(t0, 1.0));
        }
        for seconds in [1.0, 1_000.0] {
            let got = folder_entry(&dog, at(t0, seconds));
            assert_eq!(got["state"], "capture_stopped", "{order}: {got}");
            assert_eq!(got["ended"], stopped.to_json(), "{order}: {got}");
            assert_eq!(got["capture_stopped"]["reason"], "sink_error", "{order}: {got}");
        }
    }
    // The end of an attempt placed before the owner is not taken.
    let dog = Watchdog::new(WatchdogConfig::default());
    let mut next = folder_beat(1, 0, 15.0);
    next.attempt = Some(ATTEMPT + 1);
    dog.folder_beat(&key, &folder_beat(1, 0, 15.0), t0);
    dog.folder_beat(&key, &next, at(t0, 1.0));
    assert!(!dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), at(t0, 2.0)));
    let got = folder_entry(&dog, at(t0, 2.0));
    assert!(got.get("ended").is_none(), "{got}");
    assert_ne!(got["state"], "finished");
}

#[test]
fn a_rank_whose_liveness_is_not_judged_is_never_silent_and_its_end_still_reads() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.folder_liveness(&key, Some("no beat file"), t0);
    assert_eq!(folder_entry(&dog, t0)["state"], "active");
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    for seconds in [100.0, 1_000.0, 100_000.0] {
        let got = folder_entry(&dog, at(t0, seconds));
        assert_eq!(got["state"], "active", "{got}");
        assert!(got["severity"].is_null(), "{got}");
        assert_eq!(got["liveness"], "not_checked");
        assert_eq!(got["liveness_reason"], "no beat file");
    }
    let status = dog.statuses(at(t0, 1_000.0), true)[FOLDER_RUN].clone();
    assert_eq!(status["summary"], "active");
    assert!(status["incidents"].as_array().unwrap().is_empty(), "{status}");
    let stopped = RankEnd::capture_stopped("writer_behind", None);
    dog.folder_end(&key, Some(stopped), Some(ATTEMPT), at(t0, 1_000.0));
    let got = folder_entry(&dog, at(t0, 1_001.0));
    assert_eq!(got["state"], "capture_stopped", "{got}");
    assert_eq!(
        got["ended"],
        json!({"state": "capture_stopped", "reason": "writer_behind", "step": null})
    );
    // Judged again once the reader says so (a beat file appeared): by the beat file from then on.
    dog.folder_liveness(&key, None, at(t0, 1_002.0));
    assert!(folder_entry(&dog, at(t0, 1_002.0)).get("liveness").is_none());
}

#[test]
fn a_beat_file_that_is_not_one_is_not_read() {
    let good = json!({"marker": "tensorquill_beat", "version": 1, "run_id": FOLDER_RUN, "rank": 0, "attempt": ATTEMPT,
                      "phase": "eval", "work": 12, "beat": 3, "interval_seconds": 15.0,
                      "capture_stopped": "sink_error", "capture_stopped_step": 7});
    let beat = read_beat_file(good.to_string().as_bytes(), FOLDER_RUN, 0).unwrap();
    assert_eq!(beat.attempt, Some(ATTEMPT));
    assert_eq!((beat.beat, beat.work, beat.phase.as_str()), (3, Some(12), "eval"));
    assert_eq!(beat.capture_stopped.as_deref(), Some("sink_error"));
    assert_eq!(beat.capture_stopped_step, Some(Some(7)));
    for (why, text) in [
        ("not JSON", "{\"marker\": ".to_string()),
        (
            "another marker",
            good.to_string()
                .replace("tensorquill_beat", "tensorquill_capture_stopped"),
        ),
        (
            "another version",
            good.to_string().replace("\"version\":1", "\"version\":2"),
        ),
        ("another run", good.to_string().replace(FOLDER_RUN, "another-run")),
        ("another rank", good.to_string().replace("\"rank\":0", "\"rank\":1")),
        ("no counter", good.to_string().replace("\"beat\":3,", "")),
    ] {
        assert!(
            read_beat_file(text.as_bytes(), FOLDER_RUN, 0).is_none(),
            "{why}: {text}"
        );
    }
}

// --- round 2 of the lane's review ------------------------------------------------------------------------

/// Item 6: a rank whose liveness is not judged is shown with an open stream, also when its beat had gone
/// stale before, and it stays not judged over a restart, never `reconnecting` or `lost`.
#[test]
fn a_rank_whose_liveness_is_not_judged_has_an_open_stream_and_keeps_that_over_a_restart() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
    assert_eq!(folder_entry(&dog, at(t0, 50.0))["stream"], "dropped");
    dog.folder_liveness(
        &key,
        Some("the records folder is on a network filesystem"),
        at(t0, 60.0),
    );
    let got = folder_entry(&dog, at(t0, 61.0));
    assert_eq!(
        (got["state"].clone(), got["stream"].clone()),
        (json!("active"), json!("open")),
        "{got}"
    );
    // Over a restart: restored as not judged, with its reason.
    let status = dog.statuses(at(t0, 62.0), true)[FOLDER_RUN].clone();
    let restarted = Watchdog::new(WatchdogConfig::default());
    assert_eq!(restarted.restore(FOLDER_RUN, &status, at(t0, 63.0)), Ok(true));
    for seconds in [63.0, 63.0 + 1_800.0 + 1.0, 100_000.0] {
        let got = folder_entry(&restarted, at(t0, seconds));
        assert_eq!(got["state"], "active", "{seconds}: {got}");
        assert_eq!(got["stream"], "open", "{seconds}: {got}");
        assert_eq!(got["liveness"], "not_checked", "{seconds}: {got}");
        assert_eq!(got["liveness_reason"], "the records folder is on a network filesystem");
    }
    // Ended, it keeps its reason over a restart too, and reads not judged again once its end is withdrawn.
    restarted.folder_end(
        &key,
        Some(RankEnd::closed("closed", None)),
        Some(ATTEMPT),
        at(t0, 100_001.0),
    );
    restarted.batch(&(FOLDER_RUN.to_string(), 1), ATTEMPT, Some(9), None, at(t0, 100_001.0));
    let status = restarted.statuses(at(t0, 100_002.0), true)[FOLDER_RUN].clone();
    let again = Watchdog::new(WatchdogConfig::default());
    assert_eq!(again.restore(FOLDER_RUN, &status, at(t0, 100_003.0)), Ok(true));
    assert_eq!(folder_entry(&again, at(t0, 100_003.0))["state"], "finished");
    again.folder_end(&key, None, None, at(t0, 100_004.0));
    let got = folder_entry(&again, at(t0, 200_000.0));
    assert_eq!(
        (got["state"].clone(), got["liveness"].clone()),
        (json!("active"), json!("not_checked")),
        "{got}"
    );
}

// --- round 5 of the lane's review ------------------------------------------------------------------------

/// Round 5, item 5 (b): a run settled before its first beat was looked at, then a restart: the first
/// look at its beat file (beat 1 of the attempt that ended) is nothing new; and (a) a run finished over
/// a stream, its folder read after a restart (--records): nothing new either.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_beat_of_an_ended_session_first_seen_after_its_run_settled_is_nothing_new() {
    let dir = tempfile::tempdir().unwrap();
    let before_beat = "fr4-settled-before-beat";
    let streamed = "fr4-streamed-then-folder";
    {
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        let mut rows = ingest.folder_rows(before_beat, 0).unwrap();
        rows.put(
            batch_of(before_beat, 0, ATTEMPT, 0..5),
            fmeta(before_beat, 0, &(0..5), 50).as_bytes(),
        )
        .await
        .unwrap();
        rows.close().await.unwrap();
        ingest
            .folder_end(before_beat, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.folder_liveness(before_beat, 0, None).await.unwrap();
        finish_rank(&server, streamed, 0, ATTEMPT).await;
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        assert!(ingest.watchdog_statuses().is_empty());
    }
    let texts = [status_text(dir.path(), before_beat), status_text(dir.path(), streamed)];
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    assert_eq!(ingest.restore_watchdog().await.unwrap(), 0);
    for run in [before_beat, streamed] {
        assert!(
            !ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 1)).await.unwrap(),
            "{run}"
        );
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.folder_lines(run, 0, 0, 0).await.unwrap();
        ingest.folder_liveness(run, 0, None).await.unwrap();
        let mut rows = ingest.folder_rows(run, 0).unwrap();
        rows.put(batch_of(run, 0, ATTEMPT, 0..5), fmeta(run, 0, &(0..5), 50).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
    }
    ingest.write_watchdog().await;
    for (run, before) in [before_beat, streamed].iter().zip(&texts) {
        assert!(!ingest.watchdog_statuses().contains_key(*run), "{run} came back");
        assert_eq!(&status_text(dir.path(), run), before, "{run}: its status was rewritten");
    }
}

// --- round 7 of the lane's review --------------------------------------------------------------------------

/// A beat file as the SDK writes it but naming no attempt (the reader takes it as it is), with the stop it
/// carries when `stop` is given.
fn beat_naming_no_attempt(run: &str, rank: i32, stop: Option<&str>) -> FolderBeat {
    let mut text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": run, "rank": rank, "phase": "train",
                          "work": 5, "beat": 9, "interval_seconds": 15.0});
    if let Some(reason) = stop {
        text["capture_stopped"] = json!(reason);
        text["capture_stopped_step"] = json!(3);
    }
    let beat = read_beat_file(text.to_string().as_bytes(), run, rank).unwrap();
    assert_eq!(beat.attempt, None);
    beat
}

/// Round 7, item 1 (the coordinator's decision): no beat moves a settled rank's state backwards. After a restart,
/// for runs settled before any beat of theirs was looked at, a beat file naming no attempt is nothing new, whether
/// the rank finished over a stream, was closed by its end marker, or was ended by a stop notice (the run then
/// abandoned); so is the stop-noticed rank's own beat of its attempt, carrying its stop; and so is a beat naming
/// an attempt older than the one the rank settled with (placed before it in the store's `attempts.json`, as an
/// attempt that does not own the rank is never taken: contract 1). Each run stays let go of and its watchdog.json
/// byte-equal. Until round 7 the beat naming no attempt brought the run back as a resume: the rank read
/// `starting` with no last step and no end, the run `active`, and a stop-noticed run no longer abandoned; the
/// older attempt's beat did the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_beat_moves_a_settled_rank_back() {
    let dir = tempfile::tempdir().unwrap();
    let config = || IngestConfig {
        abandon_after: Duration::from_millis(300),
        ..let_go_config()
    };
    let (streamed, closed, stopped, older) = ("fr4-r7-streamed", "fr4-r7-closed", "fr4-r7-stopped", "fr4-r7-older");
    {
        let server = start(dir.path(), config()).await;
        let ingest = &server.ingest;
        finish_rank(&server, streamed, 0, ATTEMPT).await;
        finish_rank(&server, older, 0, ATTEMPT).await;
        finish_rank(&server, older, 0, RESUMED).await;
        for (run, end) in [
            (closed, RankEnd::closed("closed", None)),
            (stopped, RankEnd::capture_stopped("sink_error", Some(3))),
        ] {
            let mut rows = ingest.folder_rows(run, 0).unwrap();
            rows.put(batch_of(run, 0, ATTEMPT, 0..5), fmeta(run, 0, &(0..5), 50).as_bytes())
                .await
                .unwrap();
            rows.close().await.unwrap();
            ingest.folder_end(run, 0, Some(end), Some(ATTEMPT)).await.unwrap();
            ingest.folder_liveness(run, 0, None).await.unwrap();
        }
        let started = Instant::now();
        while !ingest.watchdog_statuses().is_empty() {
            assert!(
                started.elapsed() < BOUND,
                "not let go of: {:?}",
                ingest.watchdog_statuses()
            );
            ingest.write_watchdog().await;
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    let runs = [streamed, closed, stopped, older];
    let texts: Vec<String> = runs.iter().map(|run| status_text(dir.path(), run)).collect();
    let settled: Value = serde_json::from_str(&texts[3]).unwrap();
    assert_eq!(settled["ranks"][0]["attempt"], RESUMED, "{settled}");
    for restart in 0..2 {
        let server = start(dir.path(), config()).await;
        let ingest = &server.ingest;
        ingest.restore_watchdog().await.unwrap();
        let mut stop_beat = beat_of(stopped, 0, ATTEMPT, 9);
        stop_beat.capture_stopped = Some("sink_error".into());
        let looks = [
            (streamed, beat_naming_no_attempt(streamed, 0, None)),
            (closed, beat_naming_no_attempt(closed, 0, None)),
            (stopped, beat_naming_no_attempt(stopped, 0, Some("sink_error"))),
            (stopped, stop_beat),
            (older, beat_of(older, 0, ATTEMPT, 7)),
        ];
        for (run, beat) in &looks {
            assert!(
                !ingest.folder_beat(run, 0, beat).await.unwrap(),
                "restart {restart}: {run} took {beat:?}"
            );
        }
        ingest.write_watchdog().await;
        ingest.write_watchdog().await;
        for (run, before) in runs.iter().zip(&texts) {
            assert!(
                !ingest.watchdog_statuses().contains_key(*run),
                "restart {restart}: {run} came back"
            );
            assert_eq!(
                &status_text(dir.path(), run),
                before,
                "restart {restart}: {run} was rewritten"
            );
        }
    }
}
