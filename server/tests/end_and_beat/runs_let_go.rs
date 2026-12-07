//! A run the server settled and let go of: what brings it back, and what changes nothing.

use super::*;

// --- round 2 of the lane's review ------------------------------------------------------------------------

/// Item 3: a run the server settled and let go of (its status finished or abandoned, and written) is not
/// brought back by a look that shows nothing new about it: nothing is held and nothing is written. A look
/// that shows something new takes it up again. After the server's own eviction, and after a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_look_that_shows_nothing_new_about_a_run_let_go_of_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let let_go = IngestConfig {
        evict_after: Duration::ZERO,
        abandon_after: Duration::from_millis(300),
        watchdog_interval: Duration::from_secs(10),
        ..config()
    };
    let server = start(dir.path(), let_go.clone()).await;
    let status_of =
        |run: &str| std::fs::read_to_string(dir.path().join("runs").join(run).join("watchdog.json")).unwrap();
    let closed = RankEnd::closed("closed", None);
    let (finished, unjudged, killed) = ("fr4-let-go-finished", "fr4-let-go-unjudged", "fr4-let-go-killed");
    {
        let ingest = &server.ingest;
        // A finished run, with a beat file and lines counted; a finished run whose liveness is not judged.
        let mut rows = ingest.folder_rows(finished, 0).unwrap();
        rows.put(batch(finished, 0..3), folder_metadata(finished, &(0..3), 30).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
        assert!(ingest
            .folder_beat(finished, 0, &let_go_beat(finished, 5, 15.0))
            .await
            .unwrap());
        ingest.folder_lines(finished, 0, 2, 1).await.unwrap();
        ingest
            .folder_end(finished, 0, Some(closed.clone()), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.folder_liveness(unjudged, 0, Some("no beat file")).await.unwrap();
        ingest.folder_lines(unjudged, 0, 4, 0).await.unwrap();
        ingest
            .folder_end(unjudged, 0, Some(closed.clone()), Some(ATTEMPT))
            .await
            .unwrap();
        // A killed job: one beat, then nothing; stale, lost, and abandoned.
        assert!(ingest
            .folder_beat(killed, 0, &let_go_beat(killed, 1, 0.05))
            .await
            .unwrap());
        until("the killed job abandoned", || {
            ingest.watchdog_statuses()[killed]["abandoned"] == true
        })
        .await;
        ingest.write_watchdog().await; // written settled, and let go of at once (evict_after 0)
        for run in [finished, unjudged, killed] {
            assert!(!ingest.watchdog_statuses().contains_key(run), "{run} was not let go of");
        }
    }
    let written: Vec<String> = [finished, unjudged, killed].iter().map(|run| status_of(run)).collect();
    // The reader's looks, as it makes them every second, over the same files, then a status pass.
    for restarted in [false, true] {
        // First the server that let them go; then a server started again on the store, which takes up
        // no settled run.
        let again = if restarted {
            let again = start(dir.path(), let_go.clone()).await;
            assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 0);
            Some(again)
        } else {
            None
        };
        let host = again.as_ref().unwrap_or(&server);
        let ingest = &host.ingest;
        for _ in 0..3 {
            ingest
                .folder_beat(finished, 0, &let_go_beat(finished, 5, 15.0))
                .await
                .unwrap();
            ingest
                .folder_end(finished, 0, Some(closed.clone()), Some(ATTEMPT))
                .await
                .unwrap();
            ingest.folder_lines(finished, 0, 2, 1).await.unwrap();
            ingest.folder_liveness(finished, 0, None).await.unwrap();
            ingest.folder_liveness(unjudged, 0, Some("no beat file")).await.unwrap();
            ingest.folder_lines(unjudged, 0, 4, 0).await.unwrap();
            ingest
                .folder_end(unjudged, 0, Some(closed.clone()), Some(ATTEMPT))
                .await
                .unwrap();
            ingest
                .folder_beat(killed, 0, &let_go_beat(killed, 1, 0.05))
                .await
                .unwrap();
            ingest.folder_end(killed, 0, None, None).await.unwrap();
            ingest.folder_lines(killed, 0, 0, 0).await.unwrap();
        }
        ingest.write_watchdog().await;
        for (run, before) in [finished, unjudged, killed].iter().zip(&written) {
            assert!(
                !ingest.watchdog_statuses().contains_key(*run),
                "{run} came back (restarted {restarted})"
            );
            assert_eq!(
                &status_of(run),
                before,
                "{run}: its status was written again (restarted {restarted})"
            );
        }
        if restarted {
            // Something new: the job started again (a new session's beat), or the marker withdrawn.
            let mut next = let_go_beat(finished, 1, 15.0);
            next.attempt = Some(ATTEMPT + 1);
            assert!(ingest.folder_beat(finished, 0, &next).await.unwrap());
            let got = entry(host, finished);
            assert_eq!(got["attempt"], ATTEMPT + 1, "{got}");
            assert!(got.get("ended").is_none(), "{got}");
            ingest.folder_end(unjudged, 0, None, None).await.unwrap();
            assert!(ingest.watchdog_statuses().contains_key(unjudged));
        }
    }
}

/// A beat file of `run` rank 0, attempt `ATTEMPT`, write `beat`.
fn let_go_beat(run: &str, beat: i64, interval: f64) -> FolderBeat {
    let text = json!({"marker": "tensorquill_beat", "version": 1, "run_id": run, "rank": 0, "attempt": ATTEMPT,
                      "phase": "train", "work": 3, "beat": beat, "interval_seconds": interval});
    read_beat_file(text.to_string().as_bytes(), run, 0).unwrap()
}

// --- round 3 of the lane's review ------------------------------------------------------------------------

/// Round 3, item 1, as round 4 settled it: rows sent again through `FolderRows` for a run the server let
/// go of (all not newer, as after a reader that starts again from an offset behind what is stored) are
/// acknowledged as before, and change nothing and write nothing. A stream is told to the watchdog as on the
/// base, whatever the run's history: a stream that opens for a run let go of brings it back, its rank
/// watched afresh as on the base and every other rank it named taken up again. Rows that are new bring a
/// folder's run back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_that_store_nothing_new_about_a_run_let_go_of_change_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    let closed = RankEnd::closed("closed", None);
    let folder = "fr4-replay-folder";
    let mut rows = ingest.folder_rows(folder, 0).unwrap();
    rows.put(batch(folder, 0..3), folder_metadata(folder, &(0..3), 30).as_bytes())
        .await
        .unwrap();
    rows.close().await.unwrap();
    assert!(ingest
        .folder_beat(folder, 0, &beat_of(folder, 0, ATTEMPT, 5))
        .await
        .unwrap());
    ingest
        .folder_end(folder, 0, Some(closed.clone()), Some(ATTEMPT))
        .await
        .unwrap();
    let stream = "fr4-replay-stream";
    let end = json!({"state": "closed", "outcome": "closed"});
    let sent = |steps: std::ops::Range<i64>, end_at: i64| {
        let mut all = messages(
            stream,
            batch(stream, steps.clone()),
            &metadata(stream, &steps, end_at, true, None),
            true,
        );
        all.extend(messages(
            stream,
            batch(stream, 0..0),
            &metadata(stream, &(0..0), end_at, true, Some(&end)),
            false,
        ));
        all
    };
    let (_, ended) = put(&server.address, sent(0..3, 30)).await;
    assert!(ended.is_none());
    ingest.write_watchdog().await;
    for run in [folder, stream] {
        assert!(!ingest.watchdog_statuses().contains_key(run), "{run} was not let go of");
    }
    let written = [status_text(dir.path(), folder), status_text(dir.path(), stream)];
    // The same rows again: acknowledged as before, nothing held, nothing written.
    let mut again = ingest.folder_rows(folder, 0).unwrap();
    again
        .put(batch(folder, 0..3), folder_metadata(folder, &(0..3), 30).as_bytes())
        .await
        .unwrap();
    assert_eq!(again.flush().await.unwrap(), Some(30));
    again.close().await.unwrap();
    let (acks, ended) = put(&server.address, sent(0..3, 30)).await;
    assert!(ended.is_none(), "{ended:?}");
    assert_eq!(acks.last(), Some(&30));
    let got = entry(&server, stream);
    assert_eq!(got["state"], "finished", "{got}");
    assert_eq!(got["ended"], end, "{got}");
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(folder),
        "the folder's run came back on rows with nothing new"
    );
    assert_eq!(
        &status_text(dir.path(), folder),
        &written[0],
        "the folder's status was written again"
    );
    for run in [folder, stream] {
        assert_eq!(stored_steps(dir.path(), run), [0, 1, 2], "{run}");
    }
    // Rows that are new bring each back.
    let mut more = ingest.folder_rows(folder, 0).unwrap();
    more.put(batch(folder, 3..5), folder_metadata(folder, &(3..5), 50).as_bytes())
        .await
        .unwrap();
    let got = entry(&server, folder);
    assert_eq!(got["last_step"], 4, "{got}");
    // The run is taken up with its rank's last state, its end the folder's to withdraw: the reader does,
    // once the marker no longer matches the file.
    ingest.folder_end(folder, 0, None, None).await.unwrap();
    let got = entry(&server, folder);
    assert!(got.get("ended").is_none(), "{got}");
    assert_eq!(got["last_step"], 4, "{got}");
    more.close().await.unwrap();
    let (_, ended) = put(&server.address, sent(3..5, 50)).await;
    assert!(ended.is_none());
    let got = entry(&server, stream);
    assert_eq!(
        (got["last_step"].clone(), got["state"].clone()),
        (json!(4), json!("finished")),
        "{got}"
    );
    assert_eq!(got["ended"], end, "{got}");
}

/// Round 3, item 2: one rank of a run let go of comes back; the status written for the run keeps the
/// ranks it already named, in their last settled state, and so does what a look is compared against when
/// the run is let go of again: the others' looks with nothing new still change nothing. After the server's
/// own eviction and over a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_partly_taken_up_again_keeps_the_ranks_it_named() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), let_go_config()).await;
    let run = "fr4-partly-back";
    let closed = RankEnd::closed("closed", None);
    {
        let ingest = &server.ingest;
        for rank in [0, 1] {
            assert!(ingest
                .folder_beat(run, rank, &beat_of(run, rank, ATTEMPT, 5))
                .await
                .unwrap());
            ingest
                .folder_end(run, rank, Some(closed.clone()), Some(ATTEMPT))
                .await
                .unwrap();
        }
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run));
        assert_eq!(ranks_named(&status_text(dir.path(), run)), [0, 1]);
    }
    for (restarted, attempt) in [(false, ATTEMPT + 1), (true, ATTEMPT + 2)] {
        let again = if restarted {
            let again = start(dir.path(), let_go_config()).await;
            assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 0);
            Some(again)
        } else {
            None
        };
        let ingest = &again.as_ref().unwrap_or(&server).ingest;
        // Rank 0's job starts again; rank 1 stays as it ended.
        assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, attempt, 1)).await.unwrap());
        ingest.write_watchdog().await;
        let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
        assert_eq!(
            ranks_named(&status.to_string()),
            [0, 1],
            "restarted {restarted}: {status}"
        );
        assert_eq!(
            status["ranks"][1]["state"], "finished",
            "restarted {restarted}: {status}"
        );
        assert_eq!(status["ranks"][1]["ended"], closed.to_json(), "restarted {restarted}");
        assert_eq!(status["ranks"][0]["attempt"], attempt, "restarted {restarted}");
        assert_ne!(status["summary"], "finished", "restarted {restarted}");
        // Rank 0's new session ends: the run is finished and let go of again, naming both ranks.
        ingest
            .folder_end(run, 0, Some(closed.clone()), Some(attempt))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run), "restarted {restarted}");
        let written = status_text(dir.path(), run);
        assert_eq!(ranks_named(&written), [0, 1], "restarted {restarted}: {written}");
        // Rank 1's looks show nothing new: nothing comes back and nothing is written.
        assert!(!ingest.folder_beat(run, 1, &beat_of(run, 1, ATTEMPT, 5)).await.unwrap());
        ingest
            .folder_end(run, 1, Some(closed.clone()), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run), "restarted {restarted}");
        assert_eq!(status_text(dir.path(), run), written, "restarted {restarted}");
    }
}

/// Round 3, item 3: a `FolderRows` left open with everything it sent stored and acknowledged does not hold
/// its run: a finished run is let go of with it open, and its next rows are taken as a new stream's are.
/// While it holds rows not yet stored, it does hold the run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_idle_folder_rows_with_everything_acknowledged_does_not_hold_its_run() {
    let dir = tempfile::tempdir().unwrap();
    let held_config = IngestConfig {
        flush_steps: 1000,
        ..let_go_config()
    };
    let server = start(dir.path(), held_config).await;
    let ingest = &server.ingest;
    let run = "fr4-idle-rows";
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch(run, 0..3), folder_metadata(run, &(0..3), 30).as_bytes())
        .await
        .unwrap();
    assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap());
    ingest
        .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
        .await
        .unwrap();
    ingest.write_watchdog().await;
    assert!(
        ingest.watchdog_statuses().contains_key(run),
        "let go of with rows not yet stored"
    );
    assert_eq!(rows.flush().await.unwrap(), Some(30));
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "an idle FolderRows held the run"
    );
    // Still usable: new rows are taken, stored and acknowledged, and bring the run back.
    rows.put(batch(run, 3..5), folder_metadata(run, &(3..5), 50).as_bytes())
        .await
        .unwrap();
    assert_eq!(rows.flush().await.unwrap(), Some(50));
    assert_eq!(stored_steps(dir.path(), run), [0, 1, 2, 3, 4]);
    assert_eq!(entry(&server, run)["last_step"], 4);
    rows.close().await.unwrap();
}

// --- round 4 of the lane's review ------------------------------------------------------------------------

fn rank_of(server: &Server, run: &str, rank: i64) -> Value {
    server.ingest.watchdog_statuses()[run]["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["rank"] == rank)
        .cloned()
        .unwrap_or_else(|| panic!("rank {rank} is not in the status of {run}"))
}

/// Round 4, item 1: a new job of a run let go of opens its stream (its first batch the store question,
/// or a replay of the earlier job's rows), beats, and dies: as on a run never let go of, the rank reads
/// `reconnecting` and then `lost`. While it streams, the run is held and its status says the stream is open.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_resumed_job_of_a_run_let_go_of_that_dies_reads_lost() {
    for replay in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), let_go_config()).await;
        let run = "fr4-resumed-dies";
        finish_rank(&server, run, 0, ATTEMPT).await;
        server.ingest.write_watchdog().await;
        assert!(!server.ingest.watchdog_statuses().contains_key(run));
        let first = if replay {
            msgs_of(
                run,
                0,
                batch_of(run, 0, ATTEMPT, 0..5),
                &meta_of(run, 0, &(0..5), 50, RESUMED, None),
                true,
            )
        } else {
            msgs_of(
                run,
                0,
                batch(run, 0..0),
                &meta_of(run, 0, &(0..0), 0, RESUMED, None),
                true,
            )
        };
        let stream = open_stream(&server.address, first, 1).await;
        assert_eq!(entry(&server, run)["stream"], "open", "replay {replay}");
        server.ingest.write_watchdog().await;
        let written: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
        assert_eq!(written["ranks"][0]["stream"], "open", "replay {replay}: {written}");
        heartbeat(&server.address, run, 0, RESUMED).await;
        stream.fail(run).await;
        until("the stream's end", || entry(&server, run)["stream"] == "dropped").await;
        assert_eq!(entry(&server, run)["state"], "reconnecting", "replay {replay}");
        until("the rank lost", || entry(&server, run)["state"] == "lost").await;
        assert!(server.ingest.open_with_no_stream().is_empty(), "replay {replay}");
    }
}

/// Round 4, item 2: every way a rank of a run let go of comes back (a heartbeat, a stream that opens,
/// a folder's rows) takes the run's other ranks up again first: the status names both ranks while rank 0
/// runs again, and when the run is let go of again its status still names both.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_way_a_rank_of_a_run_let_go_of_comes_back_keeps_the_run_s_other_ranks() {
    let end = json!({"state": "closed", "outcome": "closed"});
    for how in ["heartbeat", "stream", "folder rows"] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        let run = "fr4-comes-back";
        if how == "folder rows" {
            for rank in [0, 1] {
                let mut rows = ingest.folder_rows(run, rank).unwrap();
                let text = v3_keys(run, rank, &(0..5), 50).to_string();
                rows.put(batch_of(run, rank, ATTEMPT, 0..5), text.as_bytes())
                    .await
                    .unwrap();
                rows.close().await.unwrap();
                assert!(ingest
                    .folder_beat(run, rank, &beat_of(run, rank, ATTEMPT, 5))
                    .await
                    .unwrap());
                ingest
                    .folder_end(run, rank, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
                    .await
                    .unwrap();
            }
        } else {
            finish_rank(&server, run, 0, ATTEMPT).await;
            finish_rank(&server, run, 1, ATTEMPT).await;
        }
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run), "{how}");
        assert_eq!(ranks_named(&status_text(dir.path(), run)), [0, 1], "{how}");
        match how {
            "heartbeat" => heartbeat(&server.address, run, 0, RESUMED).await,
            "stream" => {}
            _ => {
                let mut rows = ingest.folder_rows(run, 0).unwrap();
                let text = v3_keys(run, 0, &(0..3), 80).to_string();
                rows.put(batch_of(run, 0, RESUMED, 0..3), text.as_bytes())
                    .await
                    .unwrap();
                rows.close().await.unwrap();
            }
        }
        if how != "stream" {
            let status = ingest.watchdog_statuses()[run].clone();
            let named: Vec<i64> = status["ranks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["rank"].as_i64().unwrap())
                .collect();
            assert_eq!(named, [0, 1], "{how}: {status}");
            assert_eq!(rank_of(&server, run, 1)["state"], "finished", "{how}");
        }
        if how == "folder rows" {
            ingest
                .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(RESUMED))
                .await
                .unwrap();
        } else {
            let mut all = msgs_of(
                run,
                0,
                batch_of(run, 0, RESUMED, 0..3),
                &meta_of(run, 0, &(0..3), 30, RESUMED, None),
                true,
            );
            all.extend(msgs_of(
                run,
                0,
                batch(run, 0..0),
                &meta_of(run, 0, &(0..0), 30, RESUMED, Some(&end)),
                false,
            ));
            let (_, ended) = put(&server.address, all).await;
            assert!(ended.is_none());
        }
        let status = ingest.watchdog_statuses()[run].clone();
        let named: Vec<i64> = status["ranks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["rank"].as_i64().unwrap())
            .collect();
        assert_eq!(named, [0, 1], "{how}: {status}");
        assert_eq!(rank_of(&server, run, 1)["ended"], end, "{how}");
        assert_eq!(rank_of(&server, run, 0)["attempt"], RESUMED, "{how}");
        ingest.write_watchdog().await;
        assert!(
            !ingest.watchdog_statuses().contains_key(run),
            "{how}: not let go of again"
        );
        assert_eq!(
            ranks_named(&status_text(dir.path(), run)),
            [0, 1],
            "{how}: the file lost a rank"
        );
    }
}

/// Round 4, item 3: a run let go of after it was abandoned (its ranks dropped and lost) comes back. By a
/// newer attempt (a resume), its other ranks get what a rank gets at a restart of the server, a fresh
/// window: `reconnecting` with no severity and no incident. By news of the same attempt, they keep their
/// settled states (`lost`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_let_go_of_after_it_was_abandoned_comes_back_by_a_resume_or_by_the_same_attempt() {
    let abandoning = IngestConfig {
        abandon_after: Duration::from_millis(300),
        ..let_go_config()
    };
    for newer in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), abandoning.clone()).await;
        let ingest = &server.ingest;
        let run = "fr4-abandoned";
        // Two folder ranks, each with one beat and its rows; then nothing: stale, lost, abandoned.
        for rank in [0, 1] {
            let mut rows = ingest.folder_rows(run, rank).unwrap();
            let text = v3_keys(run, rank, &(0..3), 30).to_string();
            rows.put(batch_of(run, rank, ATTEMPT, 0..3), text.as_bytes())
                .await
                .unwrap();
            rows.close().await.unwrap();
            let mut beat = beat_of(run, rank, ATTEMPT, 1);
            beat.interval_seconds = 0.05;
            assert!(ingest.folder_beat(run, rank, &beat).await.unwrap());
        }
        until("both ranks lost and the run abandoned", || {
            let status = ingest.watchdog_statuses()[run].clone();
            status["abandoned"] == true && status["ranks"].as_array().unwrap().iter().all(|r| r["state"] == "lost")
        })
        .await;
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run), "newer {newer}");
        if newer {
            assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, RESUMED, 1)).await.unwrap());
        } else {
            ingest.folder_lines(run, 0, 1, 0).await.unwrap();
        }
        let status = ingest.watchdog_statuses()[run].clone();
        let other = rank_of(&server, run, 1);
        if newer {
            assert_eq!(other["state"], "reconnecting", "{other}");
            assert!(other["severity"].is_null(), "{other}");
            assert!(
                status["incidents"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|i| i["kind"] != "rank_silent" && i["kind"] != "job_stalled"),
                "a resume raised a stall: {status}"
            );
        } else {
            assert_eq!(other["state"], "lost", "{other}");
        }
    }
}

/// Round 4, item 4: what rows that store nothing new create for a run let go of is let go of again at the
/// next pass: twenty finished folder runs, each sent its rows again, hold nothing after the passes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_that_store_nothing_new_leave_nothing_held_after_the_next_pass() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    let runs: Vec<String> = (0..20).map(|n| format!("fr4-residue-{n}")).collect();
    for run in &runs {
        let mut rows = ingest.folder_rows(run, 0).unwrap();
        rows.put(batch(run, 0..5), folder_metadata(run, &(0..5), 50).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
        assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap());
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
    }
    ingest.write_watchdog().await;
    assert_eq!(ingest.runs_held(), 0, "the runs were not let go of");
    for run in &runs {
        let mut rows = ingest.folder_rows(run, 0).unwrap();
        rows.put(batch(run, 0..5), folder_metadata(run, &(0..5), 50).as_bytes())
            .await
            .unwrap();
        assert_eq!(rows.close().await.unwrap(), Some(50));
    }
    for _ in 0..2 {
        ingest.write_watchdog().await;
    }
    assert!(ingest.watchdog_statuses().is_empty());
    assert_eq!(ingest.runs_held(), 0, "rows with nothing new left something held");
}

/// Round 4, item 5: a restart over a folder of finished runs whose offset object is behind what is stored
/// (the crash window): the rows read again before any look at the folder change nothing, and the run's
/// status file is not written.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restart_s_rows_read_again_before_any_look_change_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let run = "fr4-restart-replay";
    {
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        let mut rows = ingest.folder_rows(run, 0).unwrap();
        rows.put(batch(run, 0..30), folder_metadata(run, &(0..30), 300).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
        assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap());
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run));
    }
    let before = status_text(dir.path(), run);
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    assert_eq!(ingest.restore_watchdog().await.unwrap(), 0);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch(run, 0..30), folder_metadata(run, &(0..30), 300).as_bytes())
        .await
        .unwrap();
    assert_eq!(rows.close().await.unwrap(), Some(300));
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "the run came back on rows read again"
    );
    assert_eq!(
        status_text(dir.path(), run),
        before,
        "the run's status was written again"
    );
}

// --- round 5 of the lane's review ------------------------------------------------------------------------

/// Round 5, item 5: for a settled run, any sequence of restarts, folder looks that show what the run's
/// status already says (its beat, its end, its lines, its liveness) and folder rows all not newer leaves
/// the run let go of, every rank named, its run state as it was, and its watchdog.json byte-equal. 500
/// sequences, generated. Not in the sequences, as the page and the base have them: a stream or a heartbeat
/// of the run is news (a stream is told to the watchdog at its opening, whatever the run's history), so
/// the run comes back, every rank it named with it, its streaming rank watched afresh, and the run state
/// reads what the server has judged since.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_sequence_of_replays_with_nothing_new_changes_a_settled_run() {
    use tensorquill_server::judge::JudgeIntake;
    let dir = tempfile::tempdir().unwrap();
    let runs = ["fr4-shapes-a", "fr4-shapes-b"];
    let streamed = "fr4-shapes-streamed";
    // With the judge's intake on, so that each rank is judged by a report (since Nov 30, 2026 the server has no
    // detectors of its own; until then they judged each rank as its rows were stored).
    let config = || IngestConfig {
        judge_intake: true,
        ..let_go_config()
    };
    let mut server = start(dir.path(), config()).await;
    for run in runs {
        settle_folder(&server.ingest, run, 2).await;
    }
    finish_rank(&server, streamed, 0, ATTEMPT).await;
    finish_rank(&server, streamed, 1, ATTEMPT).await;
    // Each rank's report, as a judge gives it, at the rank's attempt and last step as its status says them.
    server.ingest.write_watchdog().await;
    for run in [runs[0], runs[1], streamed] {
        let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
        for entry in status["ranks"].as_array().unwrap() {
            let report = json!({
                "schema_version": 1, "source": "tensorquill-server", "engine": "python", "run_id": run,
                "rank": entry["rank"], "attempt": entry["attempt"], "last_step": entry["last_step"],
                "incidents": [], "not_checked": [], "kind_checks": {},
            });
            let rank = entry["rank"].as_i64().unwrap() as i32;
            if let Err(refusal) = server
                .ingest
                .put_report(run, rank, report.to_string().into_bytes())
                .await
            {
                panic!("{run} rank {rank}: {refusal:?}");
            }
        }
    }
    server.ingest.write_watchdog().await;
    server.ingest.write_watchdog().await;
    let all = [runs[0], runs[1], streamed];
    let texts: Vec<String> = all.iter().map(|run| status_text(dir.path(), run)).collect();
    for (run, text) in all.iter().zip(&texts) {
        let parsed: Value = serde_json::from_str(text).unwrap();
        let kept = json!({"world_size": parsed["world_size"], "ranks": parsed["ranks"], "restart": parsed["restart"]});
        eprintln!(
            "{run}: status {} bytes, remembered {} bytes for 2 ranks",
            text.len(),
            kept.to_string().len()
        );
    }
    let states: Vec<Value> = texts
        .iter()
        .map(|text| serde_json::from_str::<Value>(text).unwrap()["run_state"]["state"].clone())
        .collect();
    let mut seed: u64 = 0x5eed_f04a;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    for sequence in 0..500 {
        let length = 1 + next(6);
        for _ in 0..length {
            let run = all[next(3) as usize];
            let rank = next(2) as i32;
            match next(6) {
                0 => {
                    drop(server);
                    server = start(dir.path(), config()).await;
                    server.ingest.restore_watchdog().await.unwrap();
                }
                1 => {
                    assert!(!server
                        .ingest
                        .folder_beat(run, rank, &beat_of(run, rank, ATTEMPT, 5))
                        .await
                        .unwrap());
                }
                2 => {
                    let closed = RankEnd::closed("closed", None);
                    server
                        .ingest
                        .folder_end(run, rank, Some(closed), Some(ATTEMPT))
                        .await
                        .unwrap();
                }
                3 => server.ingest.folder_lines(run, rank, 0, 0).await.unwrap(),
                4 => server.ingest.folder_liveness(run, rank, None).await.unwrap(),
                _ => {
                    let mut rows = server.ingest.folder_rows(run, rank).unwrap();
                    rows.put(
                        batch_of(run, rank, ATTEMPT, 0..5),
                        fmeta(run, rank, &(0..5), 50).as_bytes(),
                    )
                    .await
                    .unwrap();
                    rows.close().await.unwrap();
                }
            }
        }
        server.ingest.write_watchdog().await;
        for ((run, text), state) in all.iter().zip(&texts).zip(&states) {
            assert!(
                !server.ingest.watchdog_statuses().contains_key(*run),
                "sequence {sequence}: {run} came back"
            );
            let now = status_text(dir.path(), run);
            assert_eq!(&now, text, "sequence {sequence}: {run}'s status was rewritten");
            let parsed: Value = serde_json::from_str(&now).unwrap();
            assert_eq!(&parsed["run_state"]["state"], state, "sequence {sequence}: {run}");
            assert_eq!(ranks_named(&now), [0, 1], "sequence {sequence}: {run}");
        }
    }
    assert_eq!(states[0], "healthy", "{}", texts[0]);
}

// --- scalar-only rows of a run let go of --------------------------------------------------------------

/// A scalar-only row of `run`'s rank 0, attempt `ATTEMPT`, logged at `step` with `seq`: the line that ends at `at`, the
/// bytes `[at - 10, at)` of the source, with its hash (`by_step` places a step row by its step).
fn scalar_batch(run: &str, step: i64, seq: i64, at: i64) -> RecordBatch {
    let row = json!({"schema_version": 2, "run_id": run, "rank": 0, "attempt": ATTEMPT, "step": step,
                     "ts": 1000.0 + seq as f64, "scalars": {"eval_loss": 2.0}, "seq": seq, "record_version": 2});
    let mut reader = arrow::json::ReaderBuilder::new(schema())
        .with_batch_size(1)
        .build(Cursor::new(format!("{row}\n")))
        .unwrap();
    proved(&reader.next().unwrap().unwrap(), at - 10, at)
}

/// The metadata `metadata` (`v3_keys` of the step a scalar-only row is logged at) for that row alone as the line
/// that ends at its end (`scalar_batch`).
fn scalar_metadata(metadata: &str) -> String {
    let mut metadata: Value = serde_json::from_str(metadata).unwrap();
    let end = metadata["end_byte_offset"].as_i64().unwrap();
    metadata["start_byte_offset"] = json!(end - 10);
    metadata["skipped"] = json!([]);
    metadata.to_string()
}

/// A scalar-only row never moves or erases a rank's step watermark: new scalar-only rows of the attempt a
/// settled run was let go of with bring the run back as news of that same attempt, so the rank keeps its
/// settled state and its `last_step`, on the folder's rows and on a stream, after the server's own letting
/// go and over a restart. (Until Dec 3, 2026 a folder's scalar-only rows brought the run back as a resume of
/// attempt 0, and the rank, watched afresh, read `last_step` null for good, in memory and in the status
/// written.)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scalar_only_rows_of_a_run_let_go_of_keep_its_last_step() {
    let dir = tempfile::tempdir().unwrap();
    let (folder, stream) = ("let-go-scalars-folder", "let-go-scalars-stream");
    let end = json!({"state": "closed", "outcome": "closed"});
    let streamed = |batch: RecordBatch, steps: std::ops::Range<i64>, end_at: i64| {
        let text = metadata(stream, &steps, end_at, true, None);
        // A scalar-only row is the line that ends at the batch's end (`scalar_batch`).
        let scalar = batch.column_by_name("seq").is_some_and(|seq| seq.null_count() == 0);
        let text = if scalar { scalar_metadata(&text) } else { text };
        let mut all = messages(stream, batch, &text, true);
        all.extend(messages(
            stream,
            by_step(RecordBatch::new_empty(schema())),
            &metadata(stream, &(0..0), end_at, true, Some(&end)),
            false,
        ));
        all
    };
    let mut seq = 0;
    for restarted in [false, true] {
        let server = start(dir.path(), let_go_config()).await;
        let ingest = &server.ingest;
        if restarted {
            assert_eq!(ingest.restore_watchdog().await.unwrap(), 0);
        } else {
            let mut rows = ingest.folder_rows(folder, 0).unwrap();
            rows.put(batch(folder, 0..5), folder_metadata(folder, &(0..5), 50).as_bytes())
                .await
                .unwrap();
            rows.close().await.unwrap();
            assert!(ingest
                .folder_beat(folder, 0, &beat_of(folder, 0, ATTEMPT, 5))
                .await
                .unwrap());
            ingest
                .folder_end(folder, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
                .await
                .unwrap();
            let (_, ended) = put(&server.address, streamed(batch(stream, 0..5), 0..5, 50)).await;
            assert!(ended.is_none(), "{ended:?}");
        }
        ingest.write_watchdog().await;
        for run in [folder, stream] {
            assert!(!ingest.watchdog_statuses().contains_key(run), "{run} was not let go of");
            let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
            assert_eq!(status["ranks"][0]["last_step"], 4, "{run}: {status}");
        }
        seq += 1;
        let at = 50 + seq * 10;
        let mut rows = ingest.folder_rows(folder, 0).unwrap();
        rows.put(
            scalar_batch(folder, 4, seq, at),
            scalar_metadata(&folder_metadata(folder, &(4..5), at)).as_bytes(),
        )
        .await
        .unwrap();
        assert_eq!(rows.close().await.unwrap(), Some(at));
        let (acks, ended) = put(&server.address, streamed(scalar_batch(stream, 4, seq, at), 4..5, at)).await;
        assert!(ended.is_none(), "{ended:?}");
        assert_eq!(acks.last(), Some(&at));
        for run in [folder, stream] {
            let got = entry(&server, run);
            assert_eq!(
                (&got["attempt"], &got["last_step"], &got["state"]),
                (&json!(ATTEMPT), &json!(4), &json!("finished")),
                "{run} (restarted {restarted}): {got}"
            );
        }
        ingest.write_watchdog().await;
        for run in [folder, stream] {
            let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
            assert_eq!(
                status["ranks"][0]["last_step"], 4,
                "{run} (restarted {restarted}): {status}"
            );
        }
    }
}

/// A scalar-only row of an attempt the store's order places before the one a settled run was let go of with
/// (a late row of the earlier attempt) is not a resume: the run comes back with its rank in its settled state,
/// its attempt and its `last_step` unchanged. (Until Dec 3, 2026 it was taken as a resume, and the rank,
/// watched afresh, read `last_step` null and `starting`.)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_scalar_only_row_of_an_earlier_attempt_of_a_run_let_go_of_keeps_its_last_step() {
    let dir = tempfile::tempdir().unwrap();
    let run = "let-go-earlier-scalars";
    let earlier = ATTEMPT - 1_000;
    let server = start(dir.path(), let_go_config()).await;
    let ingest = &server.ingest;
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(
        batch_of(run, 0, earlier, 0..3),
        folder_metadata(run, &(0..3), 30).as_bytes(),
    )
    .await
    .unwrap();
    rows.put(batch(run, 0..5), folder_metadata(run, &(0..5), 80).as_bytes())
        .await
        .unwrap();
    rows.close().await.unwrap();
    assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap());
    ingest
        .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
        .await
        .unwrap();
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "the run was not let go of"
    );
    let row = json!({"schema_version": 2, "run_id": run, "rank": 0, "attempt": earlier, "step": 2,
                     "ts": 1000.0, "scalars": {"eval_loss": 2.0}, "seq": 0, "record_version": 2});
    let late = arrow::json::ReaderBuilder::new(schema())
        .with_batch_size(1)
        .build(Cursor::new(format!("{row}\n")))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    // The line that ends at 90.
    let late = proved(&late, 80, 90);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(late, scalar_metadata(&folder_metadata(run, &(2..3), 90)).as_bytes())
        .await
        .unwrap();
    assert_eq!(rows.close().await.unwrap(), Some(90));
    let got = entry(&server, run);
    assert_eq!(
        (&got["attempt"], &got["last_step"], &got["state"]),
        (&json!(ATTEMPT), &json!(4), &json!("finished")),
        "{got}"
    );
}
