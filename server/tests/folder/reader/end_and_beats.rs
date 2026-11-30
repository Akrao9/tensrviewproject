//! The end, the stop notice and the beat file (sections 5 and 6), read and handed on with the rank's liveness.

use super::*;

// --- Sections 5 and 6: the end, the stop notice and the beat file, read -------------------------------------

fn stop_notice(path: &Path, bytes: u64) {
    let document = json!({"marker": "tensorquill_capture_stopped", "version": 1, "run_id": "fr-end", "rank": 0,
        "attempt": 1, "reason": "sink_error", "step": 7, "records_bytes": bytes});
    let name = records_name(path.file_name().unwrap().to_str().unwrap()).unwrap();
    write_beside(&path.with_file_name(beside(&name, STOP_SUFFIX)), &document.to_string());
}

/// Each end-state case: what the folder holds, as the reader reads it. The rank's state word is the
/// watchdog's (lane FR-4); the reader's part is the end it hands on, and whether liveness is judged at all.
#[test]
fn each_end_state_case_is_read_as_the_case_has_it() {
    let cases = of_kind("end_state");
    assert_eq!(cases.len(), 15);
    for case in cases {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-end.rank0.jsonl");
        write_records(&path, "fr-end", 0..8);
        let folder = &case["folder"];
        let bytes = size(&path);
        match folder["marker"].as_str() {
            Some("written_after_close") => {
                end_marker(&path, "closed", bytes);
                append(&path, &records_line("fr-end", 1, 8));
            }
            Some(outcome) => end_marker(&path, outcome, bytes),
            None => {}
        }
        match folder["stop"].as_str() {
            Some("present") => stop_notice(&path, size(&path)),
            Some("stale") => {
                stop_notice(&path, size(&path));
                append(&path, &records_line("fr-end", 1, 9));
            }
            _ => {}
        }
        if folder.get("beat").is_some_and(|beat| beat != "none") {
            beat_file(&path, 1, 1, json!({}));
        }
        let name = records_name("fr-end.rank0.jsonl").unwrap();
        let end = read_end(dir.path(), &name, size(&path)).map(|found| found.end);
        assert_eq!(end.as_ref(), case["expect"].get("ended"), "{}", case["name"]);
        let kind = fs_kind(folder["fs"].as_str().unwrap_or("local"));
        let not_checked = folder_not_checked(kind).is_some() || read_beat(dir.path(), &name) == BeatRead::None;
        if case["expect"]["liveness"] == "not_checked" {
            assert!(not_checked && end.is_none(), "{}", case["name"]);
        }
        if ["silent", "reconnecting", "lost"].contains(&case["expect"]["state"].as_str().unwrap()) {
            assert!(!not_checked && end.is_none(), "{}: judged by its beats", case["name"]);
        }
    }
}

/// Each beat case: the looks at which the reader hands a beat on, judged by the window the watchdog gives a
/// heartbeat (the larger of three intervals and 30 s, the cases' rules), give the case's freshness.
#[test]
fn each_beat_case_hands_on_the_beats_the_case_reads() {
    let rules = cases()["rules"].clone();
    let cases = of_kind("beat");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-end.rank0.jsonl");
        write_records(&path, "fr-end", 0..1);
        let name = records_name("fr-end.rank0.jsonl").unwrap();
        let interval = case["interval_seconds"].as_f64().unwrap();
        let window = (rules["beat_stale_intervals"].as_f64().unwrap() * interval)
            .max(rules["beat_stale_min_seconds"].as_f64().unwrap());
        let mut looks = BeatLooks::default();
        let mut seen_at = None;
        let mut got = Vec::new();
        for look in case["looks"].as_array().unwrap() {
            // A wall time in the file is written and never read.
            let extra = look.get("written_at").map_or(json!({}), |at| json!({"written_at": at}));
            beat_file(&path, 1, look["beat"].as_i64().unwrap(), extra);
            let at = look["at"].as_f64().unwrap();
            if looks.look(read_beat(dir.path(), &name).found()) {
                seen_at = Some(at);
            }
            got.push(if at - seen_at.unwrap() < window {
                "fresh"
            } else {
                "stale"
            });
        }
        let want: Vec<&str> = case["expect"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(got, want, "{}", case["name"]);
    }
    // A new session's counter starts at 1 again: a change, though the number was seen before.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    write_records(&path, "fr-end", 0..1);
    let name = records_name("fr-end.rank0.jsonl").unwrap();
    let mut looks = BeatLooks::default();
    beat_file(&path, 1, 1, json!({}));
    assert!(looks.look(read_beat(dir.path(), &name).found()));
    beat_file(&path, 2, 1, json!({}));
    assert!(looks.look(read_beat(dir.path(), &name).found()));
    assert!(!looks.look(read_beat(dir.path(), &name).found()));
    // What it is handed on as: the heartbeat's own fields.
    beat_file(
        &path,
        2,
        4,
        json!({"capture_stopped": "sink_error", "capture_stopped_step": 7}),
    );
    let body = read_beat(dir.path(), &name).found().unwrap().heartbeat("fr-end", 0);
    assert_eq!(
        body,
        json!({"run_id": "fr-end", "rank": 0, "phase": "train", "interval_seconds": 15.0, "work": 3,
        "attempt": 2, "capture_stopped": "sink_error", "capture_stopped_step": 7})
    );
}

// --- Files that change under the reader ---------------------------------------------------------------------

/// A sink that hands everything to the real ingest and keeps what each beat's call returned.
struct Recording {
    inner: Fr4Sink,
    beats: Mutex<Vec<Result<bool, String>>>,
}

impl FolderSink for Recording {
    type Rows = tensorquill_server::folder::to_ingest_fr4::Fr4Rows;

    async fn rows(&self, key: &RankKey) -> Result<Self::Rows, SinkError> {
        self.inner.rows(key).await
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        let result = self.inner.beat(key, bytes).await;
        self.beats.lock().unwrap().push(result.clone());
        result
    }

    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.inner.end(key, end, attempt).await
    }

    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.inner.liveness(key, not_checked).await
    }

    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.inner.lines_counted(key, skipped, left_out).await
    }

    fn writers(&self, key: &RankKey, files: &[String]) {
        self.inner.writers(key, files)
    }
}

/// A resumed job's file (attempt 1's rows, then attempt 2's) with a beat file naming attempt 2 from the start:
/// the beat goes through ingest's heartbeat action once the rows are read, and the attempts keep the file's order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_beat_through_ingest_keeps_the_file_s_attempt_order() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-beat.rank0.jsonl");
    let text: String = (0..3)
        .map(|step| records_line("fr-beat", 1, step))
        .chain((0..3).map(|step| records_line("fr-beat", 2, step)))
        .collect();
    std::fs::write(&path, text).unwrap();
    beat_file(&path, 2, 1, json!({}));
    let ingest = ingest_on(&store, 500);
    let sink = Arc::new(Recording {
        inner: Fr4Sink::new(ingest.clone()),
        beats: Mutex::new(Vec::new()),
    });
    let mut f = follower(
        &records,
        "fr-beat",
        sink.clone(),
        Arc::new(OffsetStore::local(&store).unwrap()),
        2,
        None,
    );
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    f.pass().await.unwrap();
    // The first look is a heartbeat through ingest; a look at the same beat is none.
    let beats = sink.beats.lock().unwrap().clone();
    assert_eq!(beats[0], Ok(true));
    assert!(beats.len() == 1, "a look at the same beat is not handed on: {beats:?}");
    end_marker(&path, "closed", size(&path));
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    let objects = object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap();
    let storage = Storage::new(Arc::new(objects), "".into());
    let order = storage.read_attempts("fr-beat", 0).await.unwrap().unwrap();
    assert_eq!(order.attempts(), vec![1, 2]);
    assert_eq!(stored(&store, "fr-beat").len(), 6);
}

// --- The end, the beats and the liveness handed on ----------------------------------------------------------

#[tokio::test]
async fn the_end_is_said_once_and_the_rows_close_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    write_records(&path, "fr-end", 0..3);
    let sink = Arc::new(StandIn::default());
    let mut f = follower(
        dir.path(),
        "fr-end",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        None,
    );
    let key = f.key.clone();
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert!(
        !sink.events().iter().any(|e| matches!(e, Event::Close(_))),
        "no close before the folder says the end"
    );
    assert!(
        !sink.events().iter().any(|e| matches!(e, Event::End(..))),
        "no end said while there is none to say"
    );
    stop_notice(&path, size(&path));
    end_marker(&path, "closed", size(&path));
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    let stopped = json!({"state": "capture_stopped", "reason": "sink_error", "step": 7});
    let events = sink.events();
    let said = events
        .iter()
        .position(|e| *e == Event::End(key.clone(), Some(stopped.clone()), Some(1)))
        .unwrap();
    let closed = events.iter().position(|e| *e == Event::Close(key.clone())).unwrap();
    assert!(said < closed, "the end is said before the rows close");
    assert!(sink.batches().iter().all(|m| m["end_version"] == 1));
    assert!(!f.has_stream());
    // A later look with nothing new says nothing: the end once, the rows closed once.
    let before = sink.events().len();
    assert_eq!(f.pass().await.unwrap(), Step::Ended);
    assert_eq!(sink.events().len(), before);
    assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::End(..))).count(), 1);
    assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::Close(_))).count(), 1);
    // A new session appends: no end, followed again on new rows.
    append(&path, &records_line("fr-end", 2, 0));
    catch_up(&mut f).await;
    assert!(f.has_stream());
    assert!(sink.events().contains(&Event::End(key.clone(), None, None)));
    assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::Open(_))).count(), 2);
    assert_eq!(*sink.steps().last().unwrap(), 0);
    // An end marker of an exception, then removed by a new session that has written nothing yet: none again.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    write_records(&path, "fr-end", 0..1);
    end_marker(&path, "raised", size(&path));
    let sink = Arc::new(StandIn::default());
    let mut f = follower(
        dir.path(),
        "fr-end",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        None,
    );
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    let raised = json!({"state": "closed", "outcome": "raised", "exception": "RuntimeError"});
    assert!(sink.events().contains(&Event::End(key.clone(), Some(raised), Some(1))));
    std::fs::remove_file(dir.path().join("fr-end.rank0.end.json")).unwrap();
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(
        sink.events().iter().rev().find(|e| matches!(e, Event::End(..))),
        Some(&Event::End(key, None, None))
    );
}

#[tokio::test]
async fn beats_are_looked_at_once_the_backlog_is_read_and_liveness_said_when_it_changes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    write_records(&path, "fr-end", 0..4);
    beat_file(&path, 1, 1, json!({}));
    let sink = Arc::new(StandIn::default());
    let mut f = follower(dir.path(), "fr-end", sink.clone(), Arc::new(Memory::default()), 1, None);
    let key = f.key.clone();
    assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
    assert!(
        sink.beats().is_empty(),
        "no look at the beat before the backlog is read"
    );
    f.look_now().await;
    assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
    assert!(
        sink.beats().is_empty(),
        "no look at the beat before the backlog is read"
    );
    assert!(
        sink.events().contains(&Event::Liveness(key.clone(), None)),
        "liveness is said from the first look"
    );
    catch_up(&mut f).await;
    let events = sink.events();
    let last_batch = events.iter().rposition(|e| matches!(e, Event::Batch { .. })).unwrap();
    let first_beat = events.iter().position(|e| matches!(e, Event::Beat(..))).unwrap();
    assert!(first_beat > last_batch);
    assert_eq!(sink.beats()[0]["beat"], 1);
    assert!(events.contains(&Event::Liveness(key.clone(), None)));
    // A look at every pass (the sink tells a beat from a look that saw none).
    let looks = sink.beats().len();
    beat_file(&path, 1, 2, json!({}));
    catch_up(&mut f).await;
    assert_eq!(sink.beats().len(), looks + 1);
    assert_eq!(sink.beats().last().unwrap()["beat"], 2);
    // The beat file goes: liveness not checked, said once.
    std::fs::remove_file(dir.path().join("fr-end.rank0.beat.json")).unwrap();
    catch_up(&mut f).await;
    catch_up(&mut f).await;
    let said: Vec<_> = sink
        .events()
        .into_iter()
        .filter(|e| matches!(e, Event::Liveness(..)))
        .collect();
    assert_eq!(said.len(), 2, "{said:?}");
    assert!(matches!(&said[1], Event::Liveness(_, Some(why)) if why.contains("no beat file")));
    assert_eq!(sink.beats().len(), looks + 1, "no beat file, no look handed on");
    // On a network filesystem no beat is handed on.
    let sink = Arc::new(StandIn::default());
    beat_file(&path, 1, 3, json!({}));
    let network = folder_not_checked(FsKind::Network);
    let mut g = follower(
        dir.path(),
        "fr-end",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        network,
    );
    catch_up(&mut g).await;
    assert!(sink.beats().is_empty());
    assert!(sink
        .events()
        .iter()
        .any(|e| matches!(e, Event::Liveness(_, Some(why)) if why.contains("network"))));
}

// --- Round 2: what the review found, through the reader as a whole -------------------------------------------

/// Review finding 3: a FIFO where the beat file goes never holds the rank's rows, and the reader stops within
/// 2 s whatever is hung.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_hung_beat_file_holds_neither_the_rows_nor_the_stop() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    std::fs::write(
        records.join("fr-fifo.rank0.jsonl"),
        (0..5).map(|s| line_of("fr-fifo", 0, 1, s)).collect::<String>(),
    )
    .unwrap();
    let fifo = std::ffi::CString::new(records.join("fr-fifo.rank0.beat.json").to_str().unwrap()).unwrap();
    // SAFETY: a NUL-terminated path that outlives the call.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    let stored_in_time = std::panic::AssertUnwindSafe(wait_for("the rows stored", Duration::from_secs(10), || {
        stored(&store, "fr-fifo").len() == 5
    }))
    .catch_unwind()
    .await
    .is_ok();
    let took = reader.stop(Duration::from_secs(5)).await;
    ingest.stop([flusher]).await.unwrap();
    // A writer opened and closed lets a read blocked on the FIFO end, so the runtime can shut down.
    let path = records.join("fr-fifo.rank0.beat.json");
    // A detached thread: if no read is blocked on the FIFO, its own open waits, and the process's exit ends it.
    std::thread::spawn(move || drop(std::fs::OpenOptions::new().write(true).open(&path)));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(stored_in_time, "the rows waited for the beat file");
    assert!(
        took.is_some_and(|took| took < Duration::from_secs(2)),
        "stop took {took:?}"
    );
}

/// Review finding 6: a beat file this server cannot read (another version) is no beat file for liveness: the
/// rank reads not checked, so the stall kinds say why, until one is read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_beat_file_that_gives_no_beat_is_not_checked() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-badbeat.rank0.jsonl");
    std::fs::write(
        &path,
        (0..5).map(|s| line_of("fr-badbeat", 0, 1, s)).collect::<String>(),
    )
    .unwrap();
    beat_file(&path, 1, 1, json!({"version": 2}));
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    wait_for("caught up", Duration::from_secs(20), || reader.caught_up(1)).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let liveness = |ingest: &Arc<Ingest>| ingest.watchdog_statuses()["fr-badbeat"]["ranks"][0]["liveness"].clone();
    let refused = liveness(&ingest);
    beat_file(&path, 1, 2, json!({}));
    tokio::time::sleep(Duration::from_millis(400)).await;
    let read = liveness(&ingest);
    reader.stop(Duration::from_secs(5)).await;
    ingest.stop([flusher]).await.unwrap();
    assert_eq!(refused, json!("not_checked"));
    assert_eq!(read, Value::Null, "judged once a beat is read");
}

/// A sink over FR-4's that counts the calls the reader makes.
struct Counting {
    inner: Fr4Sink,
    calls: Mutex<BTreeMap<&'static str, usize>>,
}

impl Counting {
    fn count(&self, what: &'static str) {
        *self.calls.lock().unwrap().entry(what).or_default() += 1;
    }
}

impl FolderSink for Counting {
    type Rows = tensorquill_server::folder::to_ingest_fr4::Fr4Rows;

    async fn rows(&self, key: &RankKey) -> Result<Self::Rows, SinkError> {
        self.count("rows");
        self.inner.rows(key).await
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        self.count("beat");
        self.inner.beat(key, bytes).await
    }

    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.count("end");
        self.inner.end(key, end, attempt).await
    }

    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.count("liveness");
        self.inner.liveness(key, not_checked).await
    }

    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.count("lines");
        self.inner.lines_counted(key, skipped, left_out).await
    }

    fn writers(&self, key: &RankKey, files: &[String]) {
        self.inner.writers(key, files)
    }
}

/// Review finding 7: a rank whose files do not change is quiet: no beat, end, lines or liveness call while
/// nothing changed since the last.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_rank_whose_files_do_not_change_is_quiet() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-quiet.rank0.jsonl");
    std::fs::write(&path, (0..5).map(|s| line_of("fr-quiet", 0, 1, s)).collect::<String>()).unwrap();
    beat_file(&path, 1, 1, json!({}));
    end_marker(&path, "closed", size(&path));
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let sink = Arc::new(Counting {
        inner: Fr4Sink::new(ingest.clone()),
        calls: Mutex::new(BTreeMap::new()),
    });
    let progress = Progress::default();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(run(
        quick_config(&records),
        sink.clone(),
        Arc::new(OffsetStore::local(&store).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    wait_for("ended", Duration::from_secs(20), || {
        progress.snapshot().ranks.first().is_some_and(|r| r.ended.is_some())
    })
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let before = sink.calls.lock().unwrap().clone();
    tokio::time::sleep(Duration::from_secs(1)).await;
    let after = sink.calls.lock().unwrap().clone();
    stop.send(()).unwrap();
    drop(task.await.unwrap().unwrap());
    ingest.stop([flusher]).await.unwrap();
    assert_eq!(before, after, "calls made while nothing changed");
}

/// An end marker that appears after the rank's rows were all read, while the follower is parked and within its poll
/// interval of its last look beside the file (here a poll of 4 s, and the marker 0.3 s after catching up), is
/// read at once: the listing's change wakes the follower, and a wake by a change makes it look beside the file
/// whatever its poll says. Before, such a wake found no look due, the follower parked again with its old look, and
/// with nothing else changing the rank never read as ended (a records file is unchanged once its session closed).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_end_marker_that_appears_while_the_follower_is_parked_is_read_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-end.rank0.jsonl");
    std::fs::write(&path, (0..5).map(|s| line_of("fr-end", 0, 1, s)).collect::<String>()).unwrap();
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let mut config = quick_config(&records);
    config.poll_interval = Duration::from_secs(4);
    let reader = start_reader(config, &ingest, &store);
    wait_for("caught up", Duration::from_secs(30), || reader.caught_up(1)).await;
    tokio::time::sleep(Duration::from_millis(300)).await; // the look made on catching up has returned
    end_marker(&path, "closed", size(&path));
    wait_for("ended", Duration::from_secs(3), || {
        reader
            .progress
            .snapshot()
            .ranks
            .first()
            .is_some_and(|r| r.ended.is_some())
    })
    .await;
    assert!(reader.stop(Duration::from_secs(10)).await.is_some());
    ingest.stop([flusher]).await.unwrap();
}

/// End markers that appear for many ranks at once, while every follower is parked: one listing wakes them all, more
/// than the reader's I/O permits allow to look at once (one permit here), and a follower whose look could not start
/// comes back for it on the clock instead of parking again, so every rank reads as ended.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn end_markers_that_appear_for_many_parked_ranks_at_once_are_all_read() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let ranks = 40;
    let paths: Vec<PathBuf> = (0..ranks)
        .map(|rank| {
            let path = records.join(format!("fr-end.rank{rank}.jsonl"));
            std::fs::write(&path, (0..3).map(|s| line_of("fr-end", rank, 1, s)).collect::<String>()).unwrap();
            path
        })
        .collect();
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let mut config = quick_config(&records);
    config.poll_interval = Duration::from_millis(500);
    config.io_threads = 1;
    let reader = start_reader(config, &ingest, &store);
    wait_for("caught up", Duration::from_secs(60), || {
        reader.caught_up(ranks as usize)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    for (rank, path) in paths.iter().enumerate() {
        let document = json!({"marker": "tensorquill_run_end", "version": 1, "run_id": "fr-end", "rank": rank,
            "attempt": 1, "closed_at": 1.0, "records_bytes": size(path), "outcome": "closed"});
        let name = records_name(path.file_name().unwrap().to_str().unwrap()).unwrap();
        write_beside(&path.with_file_name(beside(&name, END_SUFFIX)), &document.to_string());
    }
    wait_for("every rank ended", Duration::from_secs(20), || {
        let snapshot = reader.progress.snapshot();
        snapshot.ranks.len() == ranks as usize && snapshot.ranks.iter().all(|r| r.ended.is_some())
    })
    .await;
    assert!(reader.stop(Duration::from_secs(10)).await.is_some());
    ingest.stop([flusher]).await.unwrap();
}
