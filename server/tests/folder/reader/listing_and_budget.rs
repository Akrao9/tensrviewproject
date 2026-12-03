//! The listing and the reader as a whole: what is listed and not read, the folder never written into, the
//! read-ahead budget, the cores and intervals (section 8), and the measurements run by hand.

use super::*;

// --- Section 8 and F6: the cores and the intervals -----------------------------------------------------------

#[test]
fn first_open_cores_are_at_most_half() {
    let case = named("first_open_cores_are_at_most_half");
    for row in case["rows"].as_array().unwrap() {
        let (cores, ranks) = (
            row["cores"].as_u64().unwrap() as usize,
            row["ranks"].as_u64().unwrap() as usize,
        );
        assert_eq!(workers(cores, ranks) as u64, row["workers"].as_u64().unwrap(), "{row}");
    }
}

#[test]
fn live_lag_figure() {
    let case = named("live_lag_figure");
    let config = FolderConfig::new("/x");
    assert_eq!(
        config.poll_interval.as_secs_f64(),
        case["poll_seconds"].as_f64().unwrap()
    );
    assert_eq!(
        config.list_interval.as_secs_f64(),
        case["poll_seconds"].as_f64().unwrap()
    );
    assert_eq!(
        IngestConfig::default().flush_interval.as_secs_f64(),
        case["flush_seconds"].as_f64().unwrap()
    );
    assert!(config.batch_bytes <= 256 * 1024 * 1024);
}

// --- The listing and the reader as a whole -------------------------------------------------------------------

#[test]
fn the_listing_reads_ranks_and_lists_what_it_does_not_read() {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        "r.rank0.jsonl",
        "r.rank1.jsonl",
        "r.rank1.4242.jsonl",
        "r.rank100000.jsonl",
        "r.rank99999.jsonl",
        "r r.rank0.jsonl",
        "r.rank0.end.json",
        "r.rank0.beat.json",
        "r.run.json",
        "notes.txt",
    ] {
        std::fs::write(dir.path().join(name), b"").unwrap();
    }
    std::fs::create_dir_all(dir.path().join("below")).unwrap();
    std::fs::write(dir.path().join("below/r.rank5.jsonl"), b"").unwrap();
    std::fs::create_dir_all(dir.path().join("d.rank7.jsonl")).unwrap();
    let listing = list(dir.path()).unwrap();
    let ranks: Vec<(String, i32)> = listing.ranks.keys().map(|k| (k.run_id.clone(), k.rank)).collect();
    assert_eq!(ranks, vec![("r".into(), 0), ("r".into(), 1), ("r".into(), 99999)]);
    assert_eq!(
        listing.writers.values().collect::<Vec<_>>(),
        vec![&vec!["r.rank1.4242.jsonl".to_string()]]
    );
    let listed: BTreeSet<&str> = listing.listed.iter().map(|l| l.file.as_str()).collect();
    assert_eq!(
        listed,
        BTreeSet::from([
            "d.rank7.jsonl",
            "r r.rank0.jsonl",
            "r.rank1.4242.jsonl",
            "r.rank100000.jsonl"
        ])
    );
}

/// The folder's own modification time (a file made and removed in it changes it) and each entry's name, size and
/// time.
fn listing_of(folder: &Path) -> (std::time::SystemTime, Vec<(String, u64, std::time::SystemTime)>) {
    (
        std::fs::metadata(folder).unwrap().modified().unwrap(),
        entries_of(folder),
    )
}

fn entries_of(folder: &Path) -> Vec<(String, u64, std::time::SystemTime)> {
    let mut found: Vec<_> = std::fs::read_dir(folder)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            let m = e.metadata().unwrap();
            (
                e.file_name().to_string_lossy().into_owned(),
                m.len(),
                m.modified().unwrap(),
            )
        })
        .collect();
    found.sort();
    found
}

/// The reader over the real ingest: every rank stored, a second writer never, and the folder of records the
/// same, name by name, size and time, before and after (section 1.1).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_folder_of_records_is_never_written_into() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    for rank in 0..3 {
        let text: String = (0..20)
            .map(|step| records_line("fr-untouched", 1, step).replace("\"rank\":0", &format!("\"rank\":{rank}")))
            .collect();
        std::fs::write(records.join(format!("fr-untouched.rank{rank}.jsonl")), text).unwrap();
    }
    write_records(&records.join("fr-untouched.rank1.4242.jsonl"), "fr-untouched", 100..110);
    let first = records.join("fr-untouched.rank0.jsonl");
    end_marker(&first, "closed", size(&first));
    beat_file(&records.join("fr-untouched.rank1.jsonl"), 1, 1, json!({}));
    std::fs::write(
        records.join("fr-untouched.run.json"),
        json!({"run_id": "fr-untouched", "project": "p"}).to_string(),
    )
    .unwrap();
    let before = listing_of(&records);
    let ingest = ingest_on(&store, 10);
    let flusher = ingest.spawn_flusher();
    let progress = Progress::default();
    let mut config = FolderConfig::new(&records);
    config.list_interval = Duration::from_millis(50);
    config.poll_interval = Duration::from_millis(50);
    config.cores = Some(4);
    config.filesystem = Some(FsKind::Local);
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let reader = tokio::spawn(run(
        config,
        Arc::new(Fr4Sink::new(ingest.clone())),
        Arc::new(OffsetStore::local(&store).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    let all_stored = |progress: &Progress| {
        let snapshot = progress.snapshot();
        snapshot.ranks.len() == 3
            && snapshot
                .ranks
                .iter()
                .all(|r| r.bytes_stored == r.bytes_present && r.caught_up)
    };
    while !(stored(&store, "fr-untouched").len() == 60 && all_stored(&progress)) && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    stop.send(()).unwrap();
    let left = reader.await.unwrap().unwrap();
    ingest.stop([flusher]).await.unwrap();
    drop(left);
    let rows = stored(&store, "fr-untouched");
    assert_eq!(
        rows.len(),
        60,
        "every step of the three ranks, none of the second writer's"
    );
    assert!(rows.iter().all(|(_, step)| *step < 20));
    assert_eq!(listing_of(&records), before);
    let snapshot = progress.snapshot();
    assert!(snapshot.listings >= 1);
    assert_eq!(snapshot.ranks.len(), 3);
    assert!(snapshot
        .ranks
        .iter()
        .all(|r| r.bytes_stored == r.bytes_present && r.caught_up));
    assert!(snapshot.ranks[0].ended.is_some());
    assert_eq!(snapshot.listed.len(), 1);
    assert!(
        store.join("runs/fr-untouched/run.json").is_file(),
        "rank 0's stream carried the manifest"
    );
    for rank in 0..3 {
        assert!(store
            .join(format!("folder/fr-untouched.rank{rank}.jsonl.json"))
            .is_file());
    }
}

/// What the reader shows as listed and not read is what the latest full listing found: a second writer's file
/// removed from the folder is no longer shown. Until Dec 3, 2026 every file once listed stayed listed until the
/// server stopped.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_file_listed_and_then_removed_is_no_longer_listed() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    write_records(&records.join("fr-relisted.rank0.jsonl"), "fr-relisted", 0..5);
    let second = records.join("fr-relisted.rank0.4242.jsonl");
    write_records(&second, "fr-relisted", 100..105);
    let ingest = ingest_on(&store, 10);
    let flusher = ingest.spawn_flusher();
    let progress = Progress::default();
    let mut config = FolderConfig::new(&records);
    config.list_interval = Duration::from_millis(50);
    config.poll_interval = Duration::from_millis(50);
    config.cores = Some(2);
    config.filesystem = Some(FsKind::Local);
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let reader = tokio::spawn(run(
        config,
        Arc::new(Fr4Sink::new(ingest.clone())),
        Arc::new(OffsetStore::local(&store).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    let listed = |progress: &Progress| -> Vec<String> {
        progress
            .snapshot()
            .listed
            .into_iter()
            .map(|listed| listed.file)
            .collect()
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while listed(&progress).is_empty() && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(listed(&progress), ["fr-relisted.rank0.4242.jsonl"]);
    assert_eq!(progress.summary(10).listed, 1);
    std::fs::remove_file(&second).unwrap();
    let removed_at = progress.snapshot().listings;
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while !(listed(&progress).is_empty() && progress.snapshot().listings > removed_at + 1)
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(listed(&progress), Vec::<String>::new());
    let summary = progress.summary(10);
    assert_eq!((summary.listed, summary.listed_first.len()), (0, 0));
    stop.send(()).unwrap();
    let left = reader.await.unwrap().unwrap();
    ingest.stop([flusher]).await.unwrap();
    drop(left);
}

// --- Section 8: the first open, measured (run by hand, in release) ------------------------------------------

/// The first open of a folder at the library level (F1, section 8), measured by hand: the reader over the real
/// ingest with its defaults (the 10 s timed flush, the detectors on). The lines are a recorded capture's
/// (`FR2_CAPTURE`, a records file), each given the folder's run ID, its rank and a step of its own, repeated until
/// each rank's file holds `FR2_MB` megabytes; `FR2_RANKS` ranks. Prints the time to the first listing (what the
/// read API can show first), to the first offset stored, to every line read and to every rank stored, and the MB of
/// lines a second read, over all and a worker. Fails past `FR2_DEADLINE` seconds (600). Run with
/// `cargo test --release --test folder first_open_measured -- --ignored --nocapture`.
#[test]
#[ignore]
fn first_open_measured() {
    let number = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let (ranks, megabytes, deadline) = (
        number("FR2_RANKS", 8),
        number("FR2_MB", 64),
        number("FR2_DEADLINE", 600),
    );
    let capture = std::env::var("FR2_CAPTURE").expect("FR2_CAPTURE names a recorded capture's records file");
    let source: Vec<serde_json::Map<String, Value>> = std::fs::read_to_string(&capture)
        .unwrap()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter_map(|value| match value {
            Value::Object(object) if object.get("step").is_some() && object.get("record").is_none() => Some(object),
            _ => None,
        })
        .collect();
    assert!(!source.is_empty(), "no step record in {capture}");
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    std::fs::create_dir_all(&store).unwrap();
    let mut total = 0u64;
    let mut steps_each = 0usize;
    for rank in 0..ranks {
        let path = records.join(format!("fr-open.rank{rank}.jsonl"));
        let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let (mut written, mut step) = (0usize, 0i64);
        while written < megabytes * 1024 * 1024 {
            let mut record = source[step as usize % source.len()].clone();
            record.insert("run_id".into(), json!("fr-open"));
            record.insert("rank".into(), json!(rank));
            record.insert("step".into(), json!(step));
            let line = serde_json::to_string(&record).unwrap() + "\n";
            file.write_all(line.as_bytes()).unwrap();
            written += line.len();
            step += 1;
        }
        total += written as u64;
        steps_each = step as usize;
    }
    let line_bytes = total as f64 / (steps_each * ranks) as f64;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let cores = tensorquill_server::folder::cores_available();
    let workers_used = workers(cores, ranks);
    let (listed, first, read, all) = runtime.block_on(async {
        let objects = object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap();
        let ingest = Ingest::new(Storage::new(Arc::new(objects), "".into()), IngestConfig::default());
        let flusher = ingest.spawn_flusher();
        let config = FolderConfig {
            filesystem: Some(FsKind::Local),
            ..FolderConfig::new(&records)
        };
        let progress = Progress::default();
        let started = std::time::Instant::now();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let reader = tokio::spawn(run(
            config,
            Arc::new(Fr4Sink::new(ingest.clone())),
            Arc::new(OffsetStore::local(&store).unwrap()),
            progress.clone(),
            async {
                let _ = stopped.await;
            },
        ));
        let (mut listed, mut first, mut read) = (None, None, None);
        loop {
            let snapshot = progress.snapshot();
            if listed.is_none() && snapshot.listings > 0 {
                listed = Some(started.elapsed());
            }
            if first.is_none() && snapshot.ranks.iter().any(|r| r.bytes_stored > 0) {
                first = Some(started.elapsed());
            }
            let full = snapshot.ranks.len() == ranks && snapshot.ranks.iter().all(|r| r.bytes_present > 0);
            if read.is_none() && full && snapshot.ranks.iter().all(|r| r.bytes_read == r.bytes_present) {
                read = Some(started.elapsed());
            }
            if full && snapshot.ranks.iter().all(|r| r.bytes_stored == r.bytes_present) {
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(deadline as u64),
                "not stored within {deadline} s"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let all = started.elapsed();
        stop.send(()).unwrap();
        drop(reader.await.unwrap().unwrap());
        ingest.stop([flusher]).await.unwrap();
        (listed.unwrap(), first.unwrap(), read.unwrap(), all)
    });
    let mb = total as f64 / 1e6;
    println!(
        "first open: {ranks} ranks of {megabytes} MiB of {capture}'s lines ({steps_each} lines a rank of {line_bytes:.0} \
         bytes on average, {mb:.0} MB in all), {cores} cores, {workers_used} workers, detectors on, 10 s timed flush: \
         listed in {listed:?}, first offset stored in {first:?}, every line read in {:.2} s ({:.0} MB/s, {:.0} MB/s a \
         worker), every rank stored in {:.2} s",
        read.as_secs_f64(),
        mb / read.as_secs_f64(),
        mb / read.as_secs_f64() / workers_used as f64,
        all.as_secs_f64()
    );
}

// --- Round 2: what the review found, through the reader as a whole -------------------------------------------

/// Review finding 5: the read-ahead is one budget over every rank. With ingest storing nothing, what is read and
/// not acknowledged over 8 ranks stays within it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_the_read_ahead_is_one_budget_over_every_rank() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let pad = "x".repeat(1000);
    for rank in 0..8 {
        let text: String = (0..4000)
            .map(|s| line_of("fr-budget", rank, 1, s).replace("\"ts\"", &format!("\"note\":\"{pad}\",\"ts\"")))
            .collect();
        std::fs::write(records.join(format!("fr-budget.rank{rank}.jsonl")), text).unwrap();
    }
    std::fs::create_dir_all(&store).unwrap();
    let objects = object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap();
    let ingest = Ingest::new(
        Storage::new(Arc::new(objects), "".into()),
        IngestConfig {
            flush_steps: usize::MAX,
            flush_interval: Duration::from_secs(3600),
            ..IngestConfig::default()
        },
    );
    let mut config = quick_config(&records);
    config.batch_bytes = 256 * 1024;
    config.max_unacked_bytes = 1024 * 1024;
    let reader = start_reader(config, &ingest, &store);
    tokio::time::sleep(Duration::from_secs(2)).await;
    let snapshot = reader.progress.snapshot();
    reader.stop(Duration::from_secs(5)).await;
    let held: u64 = snapshot.ranks.iter().map(|r| r.bytes_read - r.bytes_stored).sum();
    assert!(
        snapshot.ranks.iter().filter(|r| r.bytes_read > 0).count() >= 2,
        "{snapshot:?}"
    );
    assert!(
        held <= 1024 * 1024 + 256 * 1024,
        "{held} bytes read and not stored over every rank"
    );
}

/// Review finding 7: a panic inside the sink's put does not end the rank's follower: it is said, and the rank is
/// followed again after a pause.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_panic_in_a_put_does_not_end_the_rank() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("fr-panic.rank0.jsonl"),
        (0..5).map(|s| line_of("fr-panic", 0, 1, s)).collect::<String>(),
    )
    .unwrap();
    let sink = Arc::new(StandIn::default());
    sink.panic_once.store(true, Ordering::SeqCst);
    let progress = Progress::default();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let mut config = quick_config(dir.path());
    config.poll_interval = Duration::from_millis(20);
    let task = tokio::spawn(run(
        config,
        sink.clone(),
        Arc::new(Memory::default()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    let followed = std::panic::AssertUnwindSafe(wait_for("followed again", Duration::from_secs(10), || {
        sink.steps().len() >= 5
    }))
    .catch_unwind()
    .await
    .is_ok();
    stop.send(()).unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(5), task).await;
    assert!(followed, "steps sent: {:?}", sink.steps());
}

/// The never-written check sees a file made and removed in the records folder, by the folder's own time.
#[test]
fn the_folder_listing_sees_a_file_made_and_removed() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("r.rank0.jsonl"), b"").unwrap();
    let before = listing_of(dir.path());
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(dir.path().join("scratch"), b"x").unwrap();
    std::fs::remove_file(dir.path().join("scratch")).unwrap();
    assert_ne!(listing_of(dir.path()), before);
}

// --- Round 3: what the review of the binary found -------------------------------------------------------------

/// Review finding 5, measured by hand (release): a folder of `FR2_RANKS` ranks (2,000) whose files do not change,
/// finished (end marker) or killed (a stale beat and no end, `FR2_KILLED=1`), read for a minute, then the process's
/// CPU time and threads over `FR2_SECONDS` (30) more. Prints the figures.
#[test]
#[ignore]
fn idle_folder_measured() {
    let number = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let (ranks, seconds) = (number("FR2_RANKS", 2000), number("FR2_SECONDS", 30) as u64);
    let killed = std::env::var("FR2_KILLED").is_ok_and(|v| v == "1");
    let dir = homes();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    for rank in 0..ranks {
        let path = records.join(format!("fr-idle.rank{rank}.jsonl"));
        let text: String = (0..20).map(|step| line_of("fr-idle", rank as i32, 1, step)).collect();
        std::fs::write(&path, text).unwrap();
        beat_file(&path, 1, 5, json!({}));
        if !killed {
            end_marker(&path, "closed", size(&path));
        }
    }
    let cpu = || {
        // SAFETY: getrusage writes into the struct it is given.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
        seconds(usage.ru_utime) + seconds(usage.ru_stime)
    };
    let threads = || {
        let out = std::process::Command::new("ps")
            .args(["-M", "-p", &std::process::id().to_string()])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).lines().count().saturating_sub(1)
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        // The server's defaults: the timed flush every 10 s (ingest's flusher looks at every rank's buffer then).
        std::fs::create_dir_all(&store).unwrap();
        let objects = object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap();
        let ingest = Ingest::new(Storage::new(Arc::new(objects), "".into()), IngestConfig::default());
        let flusher = ingest.spawn_flusher();
        let mut config = FolderConfig::new(&records);
        config.filesystem = Some(FsKind::Local);
        let reader = start_reader(config, &ingest, &store);
        tokio::time::sleep(Duration::from_secs(60)).await;
        let (cpu_before, started) = (cpu(), std::time::Instant::now());
        tokio::time::sleep(Duration::from_secs(seconds)).await;
        let (used, wall, now_threads) = (cpu() - cpu_before, started.elapsed().as_secs_f64(), threads());
        let caught = reader.progress.snapshot().ranks.iter().filter(|r| r.caught_up).count();
        reader.stop(Duration::from_secs(10)).await;
        ingest.stop([flusher]).await.unwrap();
        println!(
            "idle folder: {ranks} {} ranks ({caught} caught up) after a minute: {used:.2} s of CPU over {wall:.1} s \
             ({:.1}% of a core), {now_threads} threads",
            if killed { "killed" } else { "finished" },
            100.0 * used / wall
        );
    });
}
