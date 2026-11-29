//! Ranks that wait on ingest, before any row of theirs is taken and after: their beat and end handed on, and
//! their first line read once.

use super::*;

// --- Round 6: a rank that waits before any row of it is taken -----------------------------------------------------

/// A sink over real ingest that refuses every put of rows (untyped: ingest not taking rows now) while `refuse` is
/// set; beats, ends and liveness go through.
struct RefuseRows {
    inner: Fr4Sink,
    refuse: Arc<AtomicBool>,
}

struct RefuseRowsRows {
    inner: <Fr4Sink as FolderSink>::Rows,
    refuse: Arc<AtomicBool>,
}

impl RankRows for RefuseRowsRows {
    async fn put(&mut self, batch: RecordBatch, metadata: Value) -> Result<(), SinkError> {
        if self.refuse.load(Ordering::SeqCst) && batch.num_rows() > 0 {
            return Err(SinkError::Failed("Unavailable: no row is taken now".to_string()));
        }
        self.inner.put(batch, metadata).await
    }
    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.acknowledged()
    }
    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.flush().await
    }
    async fn close(self) -> Result<Option<u64>, SinkError> {
        self.inner.close().await
    }
}

impl FolderSink for RefuseRows {
    type Rows = RefuseRowsRows;
    async fn rows(&self, key: &RankKey) -> Result<RefuseRowsRows, SinkError> {
        Ok(RefuseRowsRows {
            inner: self.inner.rows(key).await?,
            refuse: self.refuse.clone(),
        })
    }
    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        self.inner.beat(key, bytes).await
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

/// A folder of one rank (`attempts`: the attempt of each line, in file order), its beat file of `beat_attempt`
/// and its end marker, read through real ingest that takes no row for 4 s: the run's status (watchdog.json) then,
/// and once rows are taken and the folder read whole, with the steps stored.
async fn waiting_from_the_first_put(attempts: &[i64], beat_attempt: i64) -> (Value, Value, Vec<(i64, i64)>) {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-end.rank0.jsonl");
    let text: String = attempts
        .iter()
        .enumerate()
        .map(|(step, attempt)| line_of("fr-end", 0, *attempt, step as i64))
        .collect();
    std::fs::write(&path, text).unwrap();
    beat_file(&path, beat_attempt, 1, json!({}));
    end_marker(&path, "closed", size(&path));
    // The end marker names the session that wrote it last, as the beat does.
    let end_path = records.join("fr-end.rank0.end.json");
    let mut end: Value = serde_json::from_slice(&std::fs::read(&end_path).unwrap()).unwrap();
    end["attempt"] = json!(beat_attempt);
    write_beside(&end_path, &end.to_string());
    let ingest = ingest_live(&store);
    let _flusher = ingest.spawn_flusher();
    let refuse = Arc::new(AtomicBool::new(true));
    let sink = Arc::new(RefuseRows {
        inner: Fr4Sink::new(ingest.clone()),
        refuse: refuse.clone(),
    });
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-end".into(),
            rank: 0,
        },
        records_name("fr-end.rank0.jsonl").unwrap(),
        records.clone(),
        sink,
        Arc::new(Memory::default()),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    let until = std::time::Instant::now() + Duration::from_secs(4);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    ingest.write_watchdog().await;
    let status = |store: &Path| -> Value {
        serde_json::from_slice(&std::fs::read(store.join("runs/fr-end/watchdog.json")).unwrap()).unwrap()
    };
    let waiting = status(&store);
    refuse.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(40), size(&path)).await;
    ingest.write_watchdog().await;
    (waiting, status(&store), stored(&store, "fr-end"))
}

/// The review of round 5: a rank whose rows ingest refuses from the first put hands on its beat and its end while
/// it waits, when the file's first line names the attempt they name (so placing it first cannot put it ahead of an
/// older attempt's rows). The status then reads the rank as ended with its beat, and once rows are taken it holds
/// them all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r6_a_rank_waiting_before_any_row_hands_on_its_beat_and_end() {
    let (waiting, done, steps) = waiting_from_the_first_put(&[1; 50], 1).await;
    let rank = &waiting["ranks"][0];
    eprintln!("while waiting: {rank}");
    eprintln!("once read: {}", done["ranks"][0]);
    assert_eq!(rank["attempt"], json!(1), "{waiting}");
    assert!(
        !rank["ended"].is_null(),
        "the end is handed on while the rank waits: {waiting}"
    );
    assert!(
        !rank["heartbeat_age_seconds"].is_null(),
        "the beat is handed on while the rank waits: {waiting}"
    );
    assert_eq!(steps, (0..50).map(|step| (1, step)).collect::<Vec<_>>());
    assert_eq!(done["ranks"][0]["last_step"], json!(49), "{done}");
    assert!(!done["ranks"][0]["ended"].is_null(), "{done}");
}

/// The same with two attempts in the file and the beat of the second: nothing names an attempt for the rank while
/// no row is taken (the second placed first would be ahead of the first's rows), so the status still reads it
/// starting; once read, both attempts are stored in their order and the second is the rank's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r6_a_waiting_rank_with_two_attempts_names_none_before_its_rows() {
    let attempts: Vec<i64> = (0..50).map(|step| if step < 25 { 1 } else { 2 }).collect();
    let (waiting, done, steps) = waiting_from_the_first_put(&attempts, 2).await;
    eprintln!("while waiting: {}", waiting["ranks"][0]);
    eprintln!("once read: {}", done["ranks"][0]);
    assert!(waiting["ranks"][0]["ended"].is_null(), "{waiting}");
    assert!(waiting["ranks"][0]["heartbeat_age_seconds"].is_null(), "{waiting}");
    assert_eq!(
        steps,
        (0..50)
            .map(|step| (if step < 25 { 1 } else { 2 }, step))
            .collect::<Vec<_>>()
    );
    assert_eq!(done["ranks"][0]["attempt"], json!(2), "{done}");
}

// --- Round 9: the review of round 6's follow.rs ----------------------------------------------------------------------

/// Review of round 6, finding 1: a rank with rows already taken that then waits on ingest reads active with its last
/// step (its beat handed on) while its newer rows wait, never finished early; once they are taken, finished with the
/// last of them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r9_a_rank_waiting_after_rows_were_taken_is_not_finished_early() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-end.rank0.jsonl");
    let text: String = (0..5).map(|step| line_of("fr-end", 0, 1, step)).collect();
    std::fs::write(&path, text).unwrap();
    beat_file(&path, 1, 1, json!({}));
    let ingest = ingest_live(&store);
    let _flusher = ingest.spawn_flusher();
    let refuse = Arc::new(AtomicBool::new(false));
    let sink = Arc::new(RefuseRows {
        inner: Fr4Sink::new(ingest.clone()),
        refuse: refuse.clone(),
    });
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-end".into(),
            rank: 0,
        },
        records_name("fr-end.rank0.jsonl").unwrap(),
        records.clone(),
        sink,
        Arc::new(Memory::default()),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    assert_eq!(stored(&store, "fr-end").len(), 5);
    let more: String = (5..10).map(|step| line_of("fr-end", 0, 1, step)).collect();
    append(&path, &more);
    end_marker(&path, "closed", size(&path));
    refuse.store(true, Ordering::SeqCst);
    let until = std::time::Instant::now() + Duration::from_secs(4);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let status = |store: &Path| -> Value {
        serde_json::from_slice(&std::fs::read(store.join("runs/fr-end/watchdog.json")).unwrap()).unwrap()
    };
    ingest.write_watchdog().await;
    let waiting = status(&store);
    let rank = &waiting["ranks"][0];
    eprintln!("while waiting with rows taken: {rank}");
    assert_ne!(rank["state"], json!("finished"), "{waiting}");
    assert!(rank["ended"].is_null(), "{waiting}");
    assert_eq!(rank["last_step"], json!(4), "{waiting}");
    assert!(!rank["heartbeat_age_seconds"].is_null(), "{waiting}");
    refuse.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(40), size(&path)).await;
    ingest.write_watchdog().await;
    let done = status(&store);
    eprintln!("once read: {}", done["ranks"][0]);
    assert_eq!(done["ranks"][0]["last_step"], json!(9), "{done}");
    assert!(!done["ranks"][0]["ended"].is_null(), "{done}");
}

/// Review of round 6, finding 2: the first line is read once for a waiting rank, whatever its length (a first line
/// over the look's 1 MiB was read at every waiting pass).
#[tokio::test]
async fn r9_a_waiting_rank_reads_its_first_line_once() {
    for big in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-big.rank0.jsonl");
        let pad = if big {
            "x".repeat(2 * 1024 * 1024)
        } else {
            String::new()
        };
        let first = format!(
            "{{\"schema_version\":1,\"run_id\":\"fr-big\",\"rank\":0,\"attempt\":1,\"step\":0,\"ts\":1.5,\"pad\":\"{pad}\"}}\n"
        );
        std::fs::write(&path, first + &line_of("fr-big", 0, 1, 1)).unwrap();
        beat_file(&path, 1, 1, json!({}));
        let sink = Arc::new(StandIn::default());
        sink.refuse_all.store(true, Ordering::SeqCst);
        let mut f = Follower::new(
            RankKey {
                run_id: "fr-big".into(),
                rank: 0,
            },
            records_name("fr-big.rank0.jsonl").unwrap(),
            dir.path().to_path_buf(),
            sink.clone(),
            Arc::new(Memory::default()),
            shared(),
            read_config(500),
            Progress::default(),
            None,
        );
        let until = std::time::Instant::now() + Duration::from_secs(3);
        let mut passes = 0;
        while std::time::Instant::now() < until {
            let _ = f.pass().await;
            passes += 1;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(passes > 20);
        assert_eq!(
            f.first_line_reads(),
            1,
            "a first line of {} bytes, {passes} passes",
            if big { "2 MiB" } else { "a few" }
        );
        // The small one names the beat's attempt: the beat is handed on while the rank waits.
        assert_eq!(sink.beats().is_empty(), big, "big first line: {big}");
    }
}

// --- Round 12: the review of rounds 9 to 11 ---------------------------------------------------------------------------

/// Round 12, measured by hand (`--ignored --nocapture`, alone): 50 ranks whose rows ingest refuses, each file's first
/// line 2 MiB with a beat file of its attempt, followed for 30 s with the server's 1 s poll: the process's CPU time.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn r12_fifty_waiting_ranks_measured() {
    fn cpu() -> f64 {
        // SAFETY: a valid, writable rusage for getrusage(2) to fill.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 / 1e6;
        t(usage.ru_utime) + t(usage.ru_stime)
    }
    let dir = tempfile::tempdir().unwrap();
    let mut tasks = Vec::new();
    let (stop, stopped) = tokio::sync::watch::channel(false);
    for rank in 0..50 {
        let folder = dir.path().join(format!("r{rank}"));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("fr-end.rank0.jsonl");
        session_file(&path, 1, 0..5, 2 * 1024 * 1024, false, false);
        let sink = Arc::new(StandIn::default());
        sink.refuse_all.store(true, Ordering::SeqCst);
        let mut config = read_config(500);
        config.poll = Duration::from_secs(1);
        let f = Follower::new(
            RankKey {
                run_id: "fr-end".into(),
                rank: 0,
            },
            records_name("fr-end.rank0.jsonl").unwrap(),
            folder,
            sink,
            Arc::new(Memory::default()),
            shared(),
            config,
            Progress::default(),
            None,
        );
        tasks.push(tokio::spawn(f.with_stop(stopped.clone()).run()));
    }
    tokio::time::sleep(Duration::from_secs(3)).await;
    let before = cpu();
    tokio::time::sleep(Duration::from_secs(30)).await;
    let used = cpu() - before;
    stop.send(true).unwrap();
    for task in tasks {
        let _ = task.await;
    }
    println!("50 waiting ranks, first lines of 2 MiB: {used:.2} s of CPU in 30 s");
}
