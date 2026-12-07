//! Runs let go of at scale: the cap on what is remembered, many ranks or runs at once, flushes that fail, and
//! passes that write while news comes.

use super::*;

// --- round 4 of the lane's review ------------------------------------------------------------------------

/// Round 4, item 4: what is remembered of runs let go of is bounded (`let_go_runs`), the least recently
/// asked forgotten first; a run forgotten is read from the store's status at a folder's look, which then
/// still finds nothing new in a look that shows nothing new.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_runs_remembered_are_bounded_and_one_forgotten_is_read_from_the_store_at_a_look() {
    let dir = tempfile::tempdir().unwrap();
    let bounded = IngestConfig {
        let_go_runs: 5,
        ..let_go_config()
    };
    let server = start(dir.path(), bounded).await;
    let ingest = &server.ingest;
    let runs: Vec<String> = (0..10).map(|n| format!("fr4-bounded-{n}")).collect();
    for run in &runs {
        assert!(ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap());
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        ingest.write_watchdog().await;
        assert!(ingest.runs_remembered() <= 5);
    }
    assert_eq!(ingest.runs_remembered(), 5);
    assert_eq!(ingest.runs_held(), 0);
    let before = status_text(dir.path(), &runs[0]);
    assert!(!ingest
        .folder_beat(&runs[0], 0, &beat_of(&runs[0], 0, ATTEMPT, 5))
        .await
        .unwrap());
    ingest.write_watchdog().await;
    assert!(!ingest.watchdog_statuses().contains_key(&runs[0]));
    assert_eq!(status_text(dir.path(), &runs[0]), before);
    assert!(ingest.runs_remembered() <= 5);
}

// --- round 5 of the lane's review ------------------------------------------------------------------------

async fn start_on_store(store: Arc<dyn object_store::ObjectStore>, config: IngestConfig) -> Server {
    let ingest = Ingest::new(Storage::new(store, "".into()), config);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = ingest.clone();
    tokio::spawn(async move {
        serve(listener, served, None, None, async {
            let _ = stopped.await;
        })
        .await
        .unwrap();
    });
    Server {
        address,
        ingest,
        _stop: stop,
    }
}

/// `put` on a channel the caller keeps: the race test reuses one, so its thousands of streams do not use up the
/// machine's ephemeral ports (a run of the file twenty times in a row once ran out of them, macOS, Nov 28, 2026).
async fn put_on(channel: &Channel, messages: Vec<FlightData>) {
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in messages {
        sender.send(Ok(message)).unwrap();
    }
    drop(sender);
    let mut flight = FlightClient::new(channel.clone());
    let mut acks = flight.do_put(UnboundedReceiverStream::new(outgoing)).await.unwrap();
    while let Some(reply) = tokio::time::timeout(BOUND, acks.next())
        .await
        .expect("the call never ended")
    {
        reply.unwrap();
    }
}

/// `open_stream` on a channel the caller keeps (see `put_on`).
async fn open_stream_on(channel: &Channel, messages: Vec<FlightData>, acks_wanted: usize) -> Open {
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in messages {
        sender.send(Ok(message)).unwrap();
    }
    let mut flight = FlightClient::new(channel.clone());
    let mut acks = flight.do_put(UnboundedReceiverStream::new(outgoing)).await.unwrap();
    for _ in 0..acks_wanted {
        let reply = tokio::time::timeout(BOUND, acks.next())
            .await
            .expect("no acknowledgement");
        reply.unwrap().unwrap();
    }
    Open { sender, acks }
}

/// The store question of a resumed job's stream of `rank` (no rows, offset 0).
fn question_of(run: &str, rank: i32) -> Vec<FlightData> {
    msgs_of(
        run,
        rank,
        batch(run, 0..0),
        &meta_of(run, rank, &(0..0), 0, RESUMED, None),
        true,
    )
}

/// Ranks 0..n of a run finished over streams, then let go of.
async fn settle_streams(server: &Server, run: &str, n: i32) {
    for rank in 0..n {
        finish_rank(server, run, rank, ATTEMPT).await;
    }
    server.ingest.write_watchdog().await;
    server.ingest.write_watchdog().await;
    assert!(
        !server.ingest.watchdog_statuses().contains_key(run),
        "{run} not let go of"
    );
}

/// Round 5, item 1: ranks of a run let go of come back at once on their streams, the store slow and
/// uneven, a status pass and a timed flush running beside: the run's status always names every rank it
/// named, and no rank reads an open stream with none open. 2, 3 and 5 ranks (with the server's detectors on and off until Nov 30, 2026, when they were taken out), 40
/// loops each by default, so that the file stays a few minutes in a debug build; FR4_RACE_LOOPS=200 for the
/// review's 200 (22 minutes in a debug build on the lane's machine, Nov 28, 2026: each loop leaves its run
/// held, so every pass grows).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ranks_of_a_run_let_go_of_that_come_back_at_once_bring_every_rank_back() {
    let loops: usize = std::env::var("FR4_RACE_LOOPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let _alone = HEAVY.lock().await;
    let mut wrong = Vec::new();
    {
        let throttled = Arc::new(ThrottledStore::new(
            object_store::memory::InMemory::new(),
            ThrottleConfig::default(),
        ));
        let server = start_on_store(throttled.clone(), let_go_config()).await;
        let channel = Channel::from_shared(server.address.clone())
            .unwrap()
            .connect()
            .await
            .unwrap();
        for coming in [2, 3, 5] {
            for i in 0..loops {
                let run = format!("fr4-race-{coming}-{i}");
                throttled.config_mut(|c| c.wait_get_per_call = Duration::ZERO);
                for rank in 0..5 {
                    let end = json!({"state": "closed", "outcome": "closed"});
                    let mut all = msgs_of(
                        &run,
                        rank,
                        batch_of(&run, rank, ATTEMPT, 0..5),
                        &meta_of(&run, rank, &(0..5), 50, ATTEMPT, None),
                        true,
                    );
                    all.extend(msgs_of(
                        &run,
                        rank,
                        batch(&run, 0..0),
                        &meta_of(&run, rank, &(0..0), 50, ATTEMPT, Some(&end)),
                        false,
                    ));
                    put_on(&channel, all).await;
                }
                server.ingest.write_watchdog().await;
                server.ingest.write_watchdog().await;
                assert!(
                    !server.ingest.watchdog_statuses().contains_key(&run),
                    "{run} not let go of"
                );
                let delay = Duration::from_millis([2, 10, 40][i % 3]);
                throttled.config_mut(|c| c.wait_get_per_call = delay);
                let beside = {
                    let ingest = server.ingest.clone();
                    tokio::spawn(async move {
                        for _ in 0..5 {
                            ingest.write_watchdog().await;
                            ingest.flush_due().await;
                            tokio::time::sleep(Duration::from_millis(3)).await;
                        }
                    })
                };
                let opening = (0..coming).map(|rank| {
                    let channel = channel.clone();
                    let throttled = throttled.clone();
                    let run = run.clone();
                    async move {
                        tokio::time::sleep(delay * rank as u32 / 4).await;
                        if i % 2 == 1 && rank == 1 {
                            throttled.config_mut(|c| c.wait_get_per_call = Duration::ZERO);
                        }
                        open_stream_on(&channel, question_of(&run, rank), 1).await
                    }
                });
                let streams = futures::future::join_all(opening).await;
                beside.await.unwrap();
                throttled.config_mut(|c| c.wait_get_per_call = Duration::ZERO);
                server.ingest.write_watchdog().await;
                let named = ranks_named(&server.ingest.watchdog_statuses()[&run].to_string());
                if named != [0, 1, 2, 3, 4] {
                    wrong.push((coming, i, named));
                }
                drop(streams);
                if !server.ingest.open_with_no_stream().is_empty() {
                    wrong.push((coming, i, vec![-1]));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong: {:?}",
        wrong.len(),
        &wrong[..wrong.len().min(10)]
    );
}

/// Round 5, item 2: a folder's new rows of a run let go of whose flush fails bring the run back and are
/// told to the watchdog all the same: the rows are stored when the store heals, and the status reads them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folder_s_new_rows_whose_flush_fails_are_told_all_the_same() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), let_go_config()).await; // flush_steps 1: the flush is in accept
    let ingest = &server.ingest;
    let run = "fr4-comeback-flush-fails";
    settle_streams(&server, run, 3).await;
    let attempt_dir = dir
        .path()
        .join("runs")
        .join(run)
        .join("rank=0")
        .join(format!("attempt={ATTEMPT}"));
    std::fs::set_permissions(&attempt_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    let first = rows
        .put(batch_of(run, 0, ATTEMPT, 5..8), fmeta(run, 0, &(5..8), 80).as_bytes())
        .await;
    std::fs::set_permissions(&attempt_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(first.is_err(), "the store did not fail");
    drop(rows);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    let _ = rows
        .put(batch_of(run, 0, ATTEMPT, 5..8), fmeta(run, 0, &(5..8), 80).as_bytes())
        .await;
    let _ = rows.flush().await;
    for _ in 0..3 {
        ingest.flush_due().await;
        ingest.write_watchdog().await;
    }
    rows.close().await.ok();
    assert_eq!(
        stored_steps(dir.path(), run).iter().filter(|step| **step >= 5).count(),
        3,
        "rows 5 to 7 stored"
    );
    let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
    assert_eq!(ranks_named(&status.to_string()), [0, 1, 2], "{status}");
    assert_eq!(
        status["ranks"][0]["last_step"], 7,
        "the status does not read the new rows: {status}"
    );
}

/// Round 5, item 3: a folder's rows of a run let go of that fail after some were kept bring the run back
/// with every rank, as every other news does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folder_s_rows_that_fail_after_some_were_kept_bring_every_rank_back() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        IngestConfig {
            flush_steps: 1000,
            ..let_go_config()
        },
    )
    .await;
    let ingest = &server.ingest;
    let run = "fr4-fail-after-keeping";
    settle_streams(&server, run, 3).await;
    let attempt_dir = dir
        .path()
        .join("runs")
        .join(run)
        .join("rank=0")
        .join(format!("attempt={ATTEMPT}"));
    std::fs::set_permissions(&attempt_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    // One batch: attempt A's steps 5..8, then a newer attempt's 0..3, whose piece flushes A's first.
    let newer = ATTEMPT + 1000;
    let a_rows = batch_of(run, 0, ATTEMPT, 5..8);
    let b_rows = batch_of(run, 0, newer, 0..3);
    let both = arrow::compute::concat_batches(&a_rows.schema(), [&a_rows, &b_rows]).unwrap();
    // The six rows are the first six lines of the bytes the batch claims, ten bytes each, in the batch's order (not
    // `by_step`'s, which would place the two attempts' steps over each other), and the rest is skipped.
    let plain: Vec<usize> = (0..both.num_columns() - 5).collect();
    let both = lane_aa3_support::proved(&both.project(&plain).unwrap(), 0, 60);
    let mut meta: Value = serde_json::from_str(&fmeta(run, 0, &(0..8), 800)).unwrap();
    meta["skipped"] = json!([[60, 800]]);
    let meta = meta.to_string();
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    let first = rows.put(both.clone(), meta.as_bytes()).await;
    assert!(first.is_err(), "the store did not fail");
    ingest.write_watchdog().await;
    assert_eq!(
        ranks_named(&status_text(dir.path(), run)),
        [0, 1, 2],
        "after the failure"
    );
    std::fs::set_permissions(&attempt_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    drop(rows);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    let _ = rows.put(both, meta.as_bytes()).await;
    let _ = rows.flush().await;
    ingest.write_watchdog().await;
    assert_eq!(
        ranks_named(&status_text(dir.path(), run)),
        [0, 1, 2],
        "after the batch sent again"
    );
    ingest.folder_beat(run, 1, &beat_of(run, 1, newer, 1)).await.unwrap();
    ingest.write_watchdog().await;
    assert_eq!(
        ranks_named(&status_text(dir.path(), run)),
        [0, 1, 2],
        "after rank 1's beat"
    );
    rows.close().await.ok();
}

/// Round 5, item 4: past the cap the store is the truth: a folder's rows read again for a run the server
/// let go of and no longer remembers are taken as for a remembered one, and its settled status is not
/// rewritten; the run is remembered again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn past_the_cap_a_forgotten_run_s_rows_read_again_change_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        IngestConfig {
            let_go_runs: 2,
            ..let_go_config()
        },
    )
    .await;
    let ingest = &server.ingest;
    let mut texts = Vec::new();
    for r in 0..3 {
        let run = format!("fr4-cap-{r}");
        settle_folder(ingest, &run, 2).await;
        texts.push(status_text(dir.path(), &run));
    }
    assert_eq!(ingest.runs_remembered(), 2);
    let run = "fr4-cap-0";
    for rank in [0, 1] {
        let mut rows = ingest.folder_rows(run, rank).unwrap();
        rows.put(
            batch_of(run, rank, ATTEMPT, 0..5),
            fmeta(run, rank, &(0..5), 50).as_bytes(),
        )
        .await
        .unwrap();
        assert_eq!(rows.close().await.unwrap(), Some(50));
    }
    ingest.write_watchdog().await;
    ingest.write_watchdog().await;
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "the forgotten run came back on rows read again"
    );
    assert_eq!(
        status_text(dir.path(), run),
        texts[0],
        "the forgotten run's status was rewritten"
    );
    assert!(ingest.runs_remembered() <= 2);
    // A look at it shows nothing new either.
    assert!(!ingest
        .folder_beat("fr4-cap-1", 0, &beat_of("fr4-cap-1", 0, ATTEMPT, 5))
        .await
        .unwrap());
    ingest.write_watchdog().await;
    assert_eq!(status_text(dir.path(), "fr4-cap-1"), texts[1]);
}

/// Round 5, item 6: letting go of many settled runs in one pass is linear: the pass that lets go of 8,000
/// takes under 2.6 times the one that lets go of 4,000. Each run has a rank buffer, its order and its copy of
/// what is held, as a folder's run has. The ratio alone is asserted (round 7 of the lane's review): the absolute
/// bound of 3 s of CPU for 8,000 runs failed once on GitHub's Linux runner, 3.35 s with the ratio at 2.03, and
/// no bound on one machine's CPU time holds on a runner whose CPU is slower; the times are printed.
#[tokio::test]
async fn letting_go_of_many_runs_in_one_pass_is_linear() {
    // Measured as the CPU time of this test's one thread (a current-thread runtime over an in-memory store,
    // so the pass runs on it whole), not the wall clock: the tests and builds beside it then change little.
    // Never beside the race above either; the two sizes in turn, three times each, the least of each kept.
    let _alone = HEAVY.lock().await;
    let cpu = || {
        let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `now` is a valid timespec for the call to fill.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut now) };
        Duration::new(now.tv_sec as u64, now.tv_nsec as u32)
    };
    let mut least = [Duration::MAX; 2];
    for _ in 0..3 {
        for (at, n) in [4000usize, 8000].into_iter().enumerate() {
            let store = Arc::new(object_store::memory::InMemory::new());
            let ingest = Ingest::new(Storage::new(store, "".into()), IngestConfig { ..let_go_config() });
            for i in 0..n {
                let run = format!("fr4-many-{n}-{i}");
                let mut rows = ingest.folder_rows(&run, 0).unwrap();
                rows.put(batch(&run, 0..0), fmeta(&run, 0, &(0..0), 10).as_bytes())
                    .await
                    .unwrap();
                rows.close().await.unwrap();
                ingest
                    .folder_end(&run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
                    .await
                    .unwrap();
            }
            assert_eq!(ingest.watchdog_statuses().len(), n);
            let started = cpu();
            ingest.write_watchdog().await;
            least[at] = least[at].min(cpu() - started);
            assert!(ingest.watchdog_statuses().is_empty(), "{n}: not every run let go of");
            assert_eq!(ingest.runs_held(), 0, "{n}");
        }
    }
    let ratio = least[1].as_secs_f64() / least[0].as_secs_f64();
    eprintln!(
        "letting go of 4,000 runs took {:?} of CPU, 8,000 {:?}: ratio {ratio:.2}",
        least[0], least[1]
    );
    assert!(
        ratio < 2.6,
        "4,000 runs {:?}, 8,000 runs {:?}: ratio {ratio:.2}",
        least[0],
        least[1]
    );
}

/// The two heaviest tests of the file take it in turn: timing one beside the other measures the other.
static HEAVY: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// --- round 6 of the lane's review --------------------------------------------------------------------------

/// Ranks 0..5 of `run` and `rank`, then the rank's end, on one stream of `channel`.
async fn finish_on(channel: &Channel, run: &str, rank: i32, attempt: i64) {
    let end = json!({"state": "closed", "outcome": "closed"});
    let mut all = msgs_of(
        run,
        rank,
        batch_of(run, rank, attempt, 0..5),
        &meta_of(run, rank, &(0..5), 50, attempt, None),
        true,
    );
    all.extend(msgs_of(
        run,
        rank,
        batch(run, 0..0),
        &meta_of(run, rank, &(0..0), 50, attempt, Some(&end)),
        false,
    ));
    put_on(channel, all).await;
}

/// A heartbeat of `run` and `rank` naming `attempt`, on `channel`.
async fn heartbeat_on(channel: &Channel, run: &str, rank: i32, attempt: i64) {
    let mut flight = FlightClient::new(channel.clone());
    let body = json!({"run_id": run, "rank": rank, "phase": "train", "interval_seconds": 1.0, "attempt": attempt});
    let replies = flight
        .do_action(Action::new("heartbeat", body.to_string()))
        .await
        .unwrap();
    replies.try_collect::<Vec<_>>().await.unwrap();
}

/// Round 6, item 1: past the cap on what is remembered, every rank of more settled runs than the cap replayed
/// at once after a restart (rows all not newer, then a beat, an end, lines and liveness that show nothing
/// new, as a records folder's reader does with its offsets gone) rewrites no run's watchdog.json: what a
/// folder's entry recalled from the store is what it decides from, never pushed out by another's recall
/// before it is used. 40 runs of two ranks, a cap of 16, 20 restarts (the review's in-process probe; 5 or 6
/// runs of 800 rewritten on 05d8470).
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn past_the_cap_replays_of_more_runs_than_it_at_once_rewrite_none() {
    let (runs, cap, rounds) = (40, 16, 20);
    let dir = tempfile::tempdir().unwrap();
    let cfg = || IngestConfig {
        let_go_runs: cap,
        ..let_go_config()
    };
    let names: Vec<String> = (0..runs).map(|r| format!("fr4-thrash-{r:03}")).collect();
    {
        let server = start(dir.path(), cfg()).await;
        for run in &names {
            settle_folder(&server.ingest, run, 2).await;
        }
    }
    let texts: Vec<String> = names.iter().map(|run| status_text(dir.path(), run)).collect();
    let mut rewritten = Vec::new();
    for round in 0..rounds {
        let server = start(dir.path(), cfg()).await;
        server.ingest.restore_watchdog().await.unwrap();
        let mut tasks = Vec::new();
        for (j, run) in names.iter().enumerate() {
            for rank in 0..2 {
                let ingest = server.ingest.clone();
                let run = run.clone();
                tasks.push(tokio::spawn(async move {
                    let wait = ((j * 7 + rank as usize * 3 + round) % 50) as u64 * 100;
                    tokio::time::sleep(Duration::from_micros(wait)).await;
                    let mut rows = ingest.folder_rows(&run, rank).unwrap();
                    rows.put(
                        batch_of(&run, rank, ATTEMPT, 0..5),
                        fmeta(&run, rank, &(0..5), 50).as_bytes(),
                    )
                    .await
                    .unwrap();
                    rows.close().await.unwrap();
                    ingest
                        .folder_beat(&run, rank, &beat_of(&run, rank, ATTEMPT, 5))
                        .await
                        .unwrap();
                    ingest
                        .folder_end(&run, rank, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
                        .await
                        .unwrap();
                    ingest.folder_lines(&run, rank, 0, 0).await.unwrap();
                    ingest.folder_liveness(&run, rank, None).await.unwrap();
                }));
            }
        }
        for task in tasks {
            task.await.unwrap();
        }
        server.ingest.write_watchdog().await;
        server.ingest.write_watchdog().await;
        for (run, text) in names.iter().zip(&texts) {
            let now = status_text(dir.path(), run);
            if &now != text {
                rewritten.push(format!("round {round} {run}: ranks {:?}", ranks_named(&now)));
                std::fs::write(dir.path().join("runs").join(run).join("watchdog.json"), text).unwrap();
            }
        }
    }
    assert!(
        rewritten.is_empty(),
        "{} of {} runs rewritten: {:?}",
        rewritten.len(),
        runs * rounds,
        &rewritten[..rewritten.len().min(5)]
    );
}

/// Round 6, item 2: a run is let go of only as its status was written. News told while a pass writes the
/// statuses (the store slow), between the pass's snapshot and its letting go, keeps the run held, and the
/// next pass writes it: a folder's lines left out (20 of 20 let go of with the news unwritten on 05d8470), and
/// a folder's new rows of a run brought back by a look of the same attempt.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn news_told_while_a_pass_writes_is_written_before_its_run_is_let_go() {
    let throttled = Arc::new(ThrottledStore::new(
        object_store::memory::InMemory::new(),
        ThrottleConfig::default(),
    ));
    let server = start_on_store(throttled.clone(), IngestConfig { ..let_go_config() }).await;
    let channel = Channel::from_shared(server.address.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let storage = Storage::new(throttled.clone(), "".into());
    let mut stale = Vec::new();
    for i in 0..20 {
        let run = format!("fr4-lines-between-{i}");
        throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
        settle_folder(&server.ingest, &run, 2).await;
        // Back by a look of the same attempt: held, and settled as it was.
        server.ingest.folder_lines(&run, 1, 1, 0).await.unwrap();
        throttled.config_mut(|c| c.wait_put_per_call = Duration::from_millis(60));
        let ingest = server.ingest.clone();
        let pass = tokio::spawn(async move { ingest.write_watchdog().await });
        tokio::time::sleep(Duration::from_millis(30)).await;
        server.ingest.folder_lines(&run, 0, 0, 3).await.unwrap();
        pass.await.unwrap();
        throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
        server.ingest.write_watchdog().await;
        server.ingest.write_watchdog().await;
        let stored = storage.read_status(&run).await.unwrap().unwrap();
        if stored["ranks"][0]["lines_left_out"] != json!(3) {
            stale.push((run, stored["ranks"][0]["lines_left_out"].clone()));
        }
    }
    let mut seed = 5u64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    for i in 0..100 {
        let run = format!("fr4-rows-between-{i}");
        throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
        for rank in 0..2 {
            finish_on(&channel, &run, rank, ATTEMPT).await;
        }
        server.ingest.write_watchdog().await;
        server
            .ingest
            .folder_liveness(&run, 1, Some("network filesystem"))
            .await
            .unwrap();
        throttled.config_mut(|c| c.wait_put_per_call = Duration::from_millis(5));
        let ingest = server.ingest.clone();
        let pass = tokio::spawn(async move { ingest.write_watchdog().await });
        tokio::time::sleep(Duration::from_micros(next(12_000))).await;
        let mut rows = server.ingest.folder_rows(&run, 0).unwrap();
        rows.put(batch_of(&run, 0, ATTEMPT, 5..8), fmeta(&run, 0, &(5..8), 80).as_bytes())
            .await
            .unwrap();
        rows.close().await.unwrap();
        pass.await.unwrap();
        throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
        server.ingest.write_watchdog().await;
        server.ingest.write_watchdog().await;
        let stored = storage.read_status(&run).await.unwrap().unwrap();
        if stored["ranks"][0]["last_step"] != json!(7) {
            stale.push((run, stored["ranks"][0]["last_step"].clone()));
        }
    }
    assert!(
        stale.is_empty(),
        "{} let go of with a status behind: {stale:?}",
        stale.len()
    );
}

/// Round 6, item 3: news that finds its rank held and then waits on the store (placing a new attempt) while a
/// pass lets the run go brings the run back with every rank it named when it is told: a heartbeat, a folder's
/// beat and a folder's end of a new attempt (20 of 20 each left the run naming rank 0 alone on 05d8470; the
/// run a new attempt's end finished again is let go of again, naming every rank).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn news_that_waits_on_the_store_while_its_run_is_let_go_brings_every_rank_back() {
    for kind in ["heartbeat", "look", "end"] {
        let throttled = Arc::new(ThrottledStore::new(
            object_store::memory::InMemory::new(),
            ThrottleConfig::default(),
        ));
        let server = start_on_store(throttled.clone(), IngestConfig { ..let_go_config() }).await;
        let channel = Channel::from_shared(server.address.clone())
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut wrong = Vec::new();
        for i in 0..10 {
            let run = format!("fr4-across-{kind}-{i}");
            throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
            for rank in 0..3 {
                finish_on(&channel, &run, rank, ATTEMPT).await;
            }
            throttled.config_mut(|c| c.wait_put_per_call = Duration::from_millis(40));
            let ingest = server.ingest.clone();
            let pass = tokio::spawn(async move { ingest.write_watchdog().await });
            tokio::time::sleep(Duration::from_millis(15)).await;
            let fresh = RESUMED + i;
            match kind {
                "heartbeat" => heartbeat_on(&channel, &run, 0, fresh).await,
                "look" => {
                    server
                        .ingest
                        .folder_beat(&run, 0, &beat_of(&run, 0, fresh, 1))
                        .await
                        .unwrap();
                }
                _ => {
                    server
                        .ingest
                        .folder_end(&run, 0, Some(RankEnd::closed("closed", None)), Some(fresh))
                        .await
                        .unwrap();
                }
            }
            pass.await.unwrap();
            throttled.config_mut(|c| c.wait_put_per_call = Duration::ZERO);
            server.ingest.write_watchdog().await;
            // Held, or (a new attempt's end: the run finished again) let go of again as written.
            let stored = Storage::new(throttled.clone(), "".into())
                .read_status(&run)
                .await
                .unwrap();
            let named = server
                .ingest
                .watchdog_statuses()
                .get(&run)
                .cloned()
                .or(stored)
                .map(|status| ranks_named(&status.to_string()));
            if named.as_deref() != Some(&[0, 1, 2][..]) {
                wrong.push((run, named));
            }
        }
        assert!(wrong.is_empty(), "{kind}: {wrong:?}");
    }
}
