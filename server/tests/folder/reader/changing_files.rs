//! Files that change under the reader: torn lines, files truncated, replaced, vanished or rewritten, saved
//! offsets, restarts, and lines of another rank.

use super::*;

// --- Files that change under the reader ---------------------------------------------------------------------

#[tokio::test]
async fn a_torn_last_line_waits_for_its_newline() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-torn.rank0.jsonl");
    let line = records_line("fr-torn", 1, 0);
    std::fs::write(&path, &line[..20]).unwrap();
    let sink = Arc::new(StandIn::default());
    let mut f = follower(
        dir.path(),
        "fr-torn",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        None,
    );
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(f.read_to(), 0);
    append(&path, &line[20..]);
    catch_up(&mut f).await;
    assert_eq!(sink.steps(), vec![0]);
    assert_eq!(f.read_to(), size(&path));
}

#[tokio::test]
async fn killed_job_torn_tail_then_a_new_session() {
    // Through the real ingest, in this process.
    let case = named("killed_job_torn_tail_then_a_new_session");
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-torn.rank0.jsonl");
    std::fs::write(&path, case["file"].as_str().unwrap()).unwrap();
    let ingest = ingest_on(&store, 500);
    let sink = Arc::new(Fr4Sink::new(ingest.clone()));
    let mut f = follower(
        &records,
        "fr-torn",
        sink,
        Arc::new(OffsetStore::local(&store).unwrap()),
        500,
        None,
    );
    catch_up(&mut f).await;
    // The next session's sink gives the fragment its newline before it writes.
    append(&path, &format!("\n{}\n", case["appended"]));
    catch_up(&mut f).await;
    // The session closes: the stream ends cleanly after its end, and what it holds is stored.
    end_marker(&path, "closed", size(&path));
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    let steps: Vec<i64> = stored(&store, "fr-torn").into_iter().map(|(_, step)| step).collect();
    let want: Vec<i64> = case["expect"]["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_i64().unwrap())
        .collect();
    assert_eq!(steps, want);
    let saved = OffsetStore::local(&store)
        .unwrap()
        .read("fr-torn.rank0.jsonl")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(saved.lines_skipped, case["expect"]["skipped"].as_u64().unwrap());
    assert_eq!(saved.offset, size(&path));
}

#[tokio::test]
async fn a_truncated_or_replaced_file_is_read_again_from_its_start_on_the_same_stream() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-cut.rank0.jsonl");
    write_records(&path, "fr-cut", 0..5);
    let sink = Arc::new(StandIn::default());
    let offsets = Arc::new(Memory::default());
    let mut f = follower(dir.path(), "fr-cut", sink.clone(), offsets.clone(), 2, None);
    catch_up(&mut f).await;
    // Truncated, then written again by a new session.
    write_records(&path, "fr-cut", 0..2);
    catch_up(&mut f).await;
    assert_eq!(sink.steps(), vec![0, 1, 2, 3, 4, 0, 1]);
    // Replaced under its name by a file of other bytes, longer than what was read.
    let replaced = dir.path().join("new.tmp");
    let text: String = (10..20).map(|step| records_line("fr-cut", 2, step)).collect();
    std::fs::write(&replaced, text).unwrap();
    std::fs::rename(&replaced, &path).unwrap();
    catch_up(&mut f).await;
    assert_eq!(&sink.steps()[7..], &(10..20).collect::<Vec<_>>()[..]);
    // New rows for each read from the start (the truncated file's, the replaced file's). A batch's positions are the
    // file's own offsets (since Dec 6, 2026; until then they only grew, across the reads): on each rows they grow,
    // and each read from the start begins again at the start of its file.
    let opens = sink.events().iter().filter(|e| matches!(e, Event::Open(_))).count();
    assert_eq!(opens, 3);
    let mut reads: Vec<Vec<(u64, u64)>> = Vec::new();
    for event in sink.events() {
        match event {
            Event::Open(_) => reads.push(Vec::new()),
            Event::Batch { metadata, .. } => reads.last_mut().unwrap().push((
                metadata["start_byte_offset"].as_u64().unwrap(),
                metadata["end_byte_offset"].as_u64().unwrap(),
            )),
            _ => {}
        }
    }
    assert_eq!(reads.len(), 3, "{reads:?}");
    for read in &reads {
        assert_eq!(read[0].0, 0, "{reads:?}");
        assert!(
            read.windows(2).all(|w| w[0].1 == w[1].0 && w[0].1 < w[1].1),
            "{reads:?}"
        );
    }
    // The offset saved is of the file as it is now.
    let saved = offsets.read("fr-cut.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.offset, size(&path));
    assert_eq!(
        saved.identity(),
        read_fingerprint(&path, saved.offset).unwrap().unwrap().identity()
    );
    // A copy of the same bytes under the name goes on where it was.
    let copy = dir.path().join("copy.tmp");
    std::fs::copy(&path, &copy).unwrap();
    std::fs::rename(&copy, &path).unwrap();
    let before = sink.steps().len();
    catch_up(&mut f).await;
    assert_eq!(sink.steps().len(), before);
}

#[tokio::test]
async fn a_file_that_vanishes_keeps_its_stream_and_is_taken_up_when_it_comes_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-gone.rank0.jsonl");
    write_records(&path, "fr-gone", 0..3);
    let sink = Arc::new(StandIn::default());
    sink.hold.store(true, Ordering::SeqCst);
    let mut f = follower(
        dir.path(),
        "fr-gone",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        None,
    );
    catch_up(&mut f).await;
    let opens = |sink: &StandIn| sink.events().iter().filter(|e| matches!(e, Event::Open(_))).count();
    // Gone: its rows stay open (nothing they hold is dropped), nothing is closed, and nothing is said as an end.
    let away = dir.path().join("away.tmp");
    std::fs::rename(&path, &away).unwrap();
    assert_eq!(f.pass().await.unwrap(), Step::Vanished);
    assert_eq!(f.pass().await.unwrap(), Step::Vanished);
    assert!(f.has_stream(), "a vanished file keeps its rows");
    assert!(!sink
        .events()
        .iter()
        .any(|e| matches!(e, Event::Close(_) | Event::End(..))));
    // Back with the same bytes and more: taken up where it was, on the same rows.
    std::fs::rename(&away, &path).unwrap();
    append(&path, &records_line("fr-gone", 1, 3));
    catch_up(&mut f).await;
    assert_eq!(sink.steps(), vec![0, 1, 2, 3]);
    assert_eq!(opens(&sink), 1);
    // Gone, then back with other bytes: read again from its start, on new rows.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(f.pass().await.unwrap(), Step::Vanished);
    write_records(&path, "fr-gone", 10..15);
    catch_up(&mut f).await;
    assert_eq!(&sink.steps()[4..], &[10, 11, 12, 13, 14]);
    assert_eq!(opens(&sink), 2);
}

#[tokio::test]
async fn a_saved_offset_resumes_only_on_the_same_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-resume.rank0.jsonl");
    write_records(&path, "fr-resume", 0..4);
    let offsets = Arc::new(Memory::default());
    let sink = Arc::new(StandIn::default());
    let mut f = follower(dir.path(), "fr-resume", sink.clone(), offsets.clone(), 500, None);
    catch_up(&mut f).await;
    append(&path, &records_line("fr-resume", 1, 4));
    // A restart resumes at the saved offset.
    let again = Arc::new(StandIn::default());
    let mut g = follower(dir.path(), "fr-resume", again.clone(), offsets.clone(), 500, None);
    catch_up(&mut g).await;
    assert_eq!(again.steps(), vec![4]);
    // A file rewritten in place (same size, other bytes) is read again from its start.
    let text = std::fs::read_to_string(&path)
        .unwrap()
        .replace("\"ts\":1.5", "\"ts\":2.5");
    std::fs::write(&path, text).unwrap();
    let third = Arc::new(StandIn::default());
    let mut h = follower(dir.path(), "fr-resume", third.clone(), offsets, 500, None);
    catch_up(&mut h).await;
    assert_eq!(third.steps(), vec![0, 1, 2, 3, 4]);
}

#[tokio::test]
async fn the_offset_waits_for_the_acknowledgement() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-wait.rank0.jsonl");
    write_records(&path, "fr-wait", 0..6);
    let sink = Arc::new(StandIn::default());
    sink.hold.store(true, Ordering::SeqCst);
    let offsets = Arc::new(Memory::default());
    let mut f = follower(dir.path(), "fr-wait", sink.clone(), offsets.clone(), 2, None);
    catch_up(&mut f).await;
    assert_eq!(sink.steps().len(), 6);
    assert_eq!(
        offsets.writes.load(Ordering::SeqCst),
        0,
        "no offset before its rows are stored"
    );
    // The budget of bytes read and not acknowledged spent: the reader waits.
    let mut tight = Follower::new(
        f.key.clone(),
        records_name("fr-wait.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        Arc::new(Memory::default()),
        Shared::new(1, 1, 4),
        read_config(1),
        Progress::default(),
        None,
    );
    assert!(matches!(tight.pass().await.unwrap(), Step::Read(_)));
    assert!(tokio::time::timeout(Duration::from_millis(300), tight.pass())
        .await
        .is_err());
}

#[tokio::test]
async fn a_stream_that_fails_is_sent_again_from_the_offset_stored() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-fail.rank0.jsonl");
    write_records(&path, "fr-fail", 0..6);
    let sink = Arc::new(StandIn::default());
    let offsets = Arc::new(Memory::default());
    let mut f = follower(dir.path(), "fr-fail", sink.clone(), offsets.clone(), 2, None);
    assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
    // The next batches are taken and never stored, then the stream is refused.
    sink.hold.store(true, Ordering::SeqCst);
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(f.stored_offset(), Some(size(&path) / 3));
    sink.fail.store(true, Ordering::SeqCst);
    // Round 5: rows that fail are ingest not taking rows now: the rank waits (1 s at most), then sends again.
    assert_eq!(f.pass().await, Ok(Step::IngestWaits));
    assert!(!f.has_stream());
    sink.hold.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(10), size(&path)).await;
    // Sent again from the offset stored, on a new stream: nothing skipped, the stored rows not sent again.
    assert_eq!(sink.steps(), vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5]);
    assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::Open(_))).count(), 2);
    let saved = offsets.read("fr-fail.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.offset, size(&path));
}

#[tokio::test]
async fn the_counts_kept_across_a_restart_are_said_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-count.rank0.jsonl");
    std::fs::write(&path, format!("not json\n{}[1]\n", records_line("fr-count", 1, 0))).unwrap();
    let offsets = Arc::new(Memory::default());
    let first = Arc::new(StandIn::default());
    let mut f = follower(dir.path(), "fr-count", first.clone(), offsets.clone(), 500, None);
    catch_up(&mut f).await;
    let key = f.key.clone();
    assert!(first.events().contains(&Event::Counted(key.clone(), 2, 0)));
    let again = Arc::new(StandIn::default());
    let mut g = follower(dir.path(), "fr-count", again.clone(), offsets, 500, None);
    g.pass().await.unwrap();
    assert_eq!(again.events().first(), Some(&Event::Counted(key, 2, 0)));
}

// --- Section 10: a server stopped and started again during a run (F4) ----------------------------------------

#[test]
fn each_restart_case_stores_each_step_once_and_loses_none() {
    let cases = of_kind("restart");
    assert_eq!(cases.len(), 5);
    // Every case is run, and every one that fails is named.
    let mut failed = Vec::new();
    for case in cases {
        let ran = std::panic::catch_unwind(|| {
            let (rows, lost) = restart(&case, false);
            let unique: BTreeSet<_> = rows.iter().collect();
            assert_eq!(unique.len(), rows.len(), "a step stored twice");
            assert!(lost.is_empty(), "lost {lost:?}");
            assert_eq!(rows.len(), restart_lines(&case).len());
        });
        if ran.is_err() {
            failed.push(case["name"].as_str().unwrap().to_string());
        }
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}

#[test]
fn an_offset_written_before_its_part_would_lose_steps() {
    let case = named("restart_after_a_part_before_its_offset");
    let (_, lost) = restart(&case, true);
    assert_eq!(lost, (10..15).map(|step| (1, step)).collect::<Vec<_>>());
}

// --- Round 2: what the review found, through the reader as a whole -------------------------------------------

/// Review finding 1 (F4): the file moved away, rewritten in place with a new session's steps (the same inode,
/// larger), and moved back between two looks. Every step of the new attempt is stored once, also after a
/// restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_file_swapped_under_its_name_loses_no_step() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-swap.rank0.jsonl");
    std::fs::write(&path, (0..10).map(|s| line_of("fr-swap", 0, 1, s)).collect::<String>()).unwrap();
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    wait_for("the first session stored", Duration::from_secs(20), || {
        reader.caught_up(1)
    })
    .await;
    let moved = records.join("away.tmp");
    std::fs::rename(&path, &moved).unwrap();
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&moved)
            .unwrap();
        let text: String = (100..130).map(|s| line_of("fr-swap", 0, 2, s)).collect();
        file.write_all(text.as_bytes()).unwrap();
    }
    std::fs::rename(&moved, &path).unwrap();
    wait_for("the second session read", Duration::from_secs(20), || {
        reader.caught_up(1) && reader.progress.snapshot().ranks[0].bytes_present == size(&path)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    reader.stop(Duration::from_secs(5)).await.unwrap();
    ingest.stop([flusher]).await.unwrap();
    // A restart reads what the offset object says, and stores nothing twice.
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    wait_for("the restart caught up", Duration::from_secs(20), || reader.caught_up(1)).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    reader.stop(Duration::from_secs(5)).await.unwrap();
    ingest.stop([flusher]).await.unwrap();
    let rows = stored(&store, "fr-swap");
    let second: Vec<i64> = rows.iter().filter(|(a, _)| *a == 2).map(|(_, s)| *s).collect();
    assert_eq!(second, (100..130).collect::<Vec<_>>(), "every step of attempt 2, once");
    let first: Vec<i64> = rows.iter().filter(|(a, _)| *a == 1).map(|(_, s)| *s).collect();
    assert_eq!(first, (0..10).collect::<Vec<_>>());
}

/// Review finding 2: one line naming another rank, among good lines. It is left out and counted, and every
/// good line is stored.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_line_of_another_rank_is_left_out_and_counted() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-other.rank0.jsonl");
    let mut text: String = (0..10).map(|s| line_of("fr-other", 0, 1, s)).collect();
    text.push_str(&line_of("fr-other", 3, 1, 10));
    text.extend((11..1200).map(|s| line_of("fr-other", 0, 1, s)));
    std::fs::write(&path, text).unwrap();
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    let wait = wait_for("every good line stored", Duration::from_secs(20), || {
        stored(&store, "fr-other").len() == 1199 && reader.caught_up(1)
    });
    let waited = std::panic::AssertUnwindSafe(wait).catch_unwind().await;
    let snapshot = reader.progress.snapshot();
    reader.stop(Duration::from_secs(5)).await;
    ingest.stop([flusher]).await.unwrap();
    assert!(waited.is_ok(), "stored {} of 1199", stored(&store, "fr-other").len());
    assert_eq!(snapshot.ranks[0].lines_left_out, 1);
    let saved = OffsetStore::local(&store)
        .unwrap()
        .read("fr-other.rank0.jsonl")
        .await
        .unwrap()
        .unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 1));
}

/// Review finding 9: a rank written with leading zeros is read under its own file name, as Python's int() reads
/// it (rank 7); a symbolic link that loops is listed with a reason.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_rank_with_leading_zeros_is_read_and_a_loop_is_listed() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    std::fs::write(
        records.join("fr-zero.rank007.jsonl"),
        (0..5).map(|s| line_of("fr-zero", 7, 1, s)).collect::<String>(),
    )
    .unwrap();
    std::os::unix::fs::symlink(records.join("fr-loop.rank0.jsonl"), records.join("fr-loop.rank0.jsonl")).unwrap();
    let listing = list(&records).unwrap();
    assert!(
        listing.listed.iter().any(|l| l.file == "fr-loop.rank0.jsonl"),
        "{:?}",
        listing.listed
    );
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    let read = std::panic::AssertUnwindSafe(wait_for("rank 7 stored", Duration::from_secs(10), || {
        stored(&store, "fr-zero").len() == 5
    }))
    .catch_unwind()
    .await
    .is_ok();
    reader.stop(Duration::from_secs(5)).await;
    ingest.stop([flusher]).await.unwrap();
    assert!(read);
}

/// Review finding 4: a last line with no newline is searched once, and a look with nothing new reads nothing; a
/// line longer than the cap is left out and counted once its newline comes, and never held.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r2_a_torn_tail_is_searched_once_and_a_line_past_the_cap_is_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-tail.rank0.jsonl");
    write_records(&path, "fr-tail", 0..3);
    {
        let mut file = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
        let block = vec![b'x'; 1024 * 1024];
        for _ in 0..128 {
            file.write_all(&block).unwrap();
        }
    }
    let sink = Arc::new(StandIn::default());
    let offsets = Arc::new(Memory::default());
    let progress = Progress::default();
    let mut config = read_config(500);
    config.max_line_bytes = 8 * 1024 * 1024;
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-tail".into(),
            rank: 0,
        },
        records_name("fr-tail.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        config,
        progress.clone(),
        None,
    );
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(sink.steps(), vec![0, 1, 2]);
    assert!(progress.snapshot().ranks[0]
        .problem
        .as_deref()
        .is_some_and(|p| p.contains("being written")));
    // Nothing new: nothing read. One byte more: only it is searched.
    let started = std::time::Instant::now();
    assert_eq!(f.pass().await.unwrap(), Step::CaughtUp);
    let unchanged = started.elapsed();
    append(&path, "x");
    let started = std::time::Instant::now();
    assert_eq!(f.pass().await.unwrap(), Step::CaughtUp);
    let one_more = started.elapsed();
    assert!(
        unchanged < Duration::from_millis(50) && one_more < Duration::from_millis(50),
        "{unchanged:?} {one_more:?}"
    );
    // Its newline comes: the line is left out and counted, and the next is read.
    append(&path, &format!("\n{}", records_line("fr-tail", 1, 3)));
    catch_up(&mut f).await;
    assert_eq!(sink.steps(), vec![0, 1, 2, 3]);
    let saved = offsets.read("fr-tail.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 1));
}

// --- Round 4: what the review of round 3's binary found ---------------------------------------------------------

/// Review finding 7: on a filesystem that keeps whole seconds (the stamp seam), a records file rewritten in place
/// with the same size within the same second is seen, by its stamp being too young to trust, and read again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r4_a_file_rewritten_within_its_stamp_second_is_seen() {
    fn whole_seconds(found: &std::fs::Metadata) -> tensorquill_server::folder::FileStamp {
        let second = |time: Option<std::time::SystemTime>| {
            time.and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|since| std::time::UNIX_EPOCH + Duration::from_secs(since.as_secs()))
        };
        let full = tensorquill_server::folder::file_stamp(found);
        tensorquill_server::folder::FileStamp {
            modified: second(full.modified),
            changed: second(full.changed),
            ..full
        }
    }
    for attempt in 0..5 {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-racy.rank0.jsonl");
        // Just after a second begins, so that the rewrite below is within the same second.
        let since = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        tokio::time::sleep(Duration::from_nanos(
            1_000_000_000 - since.subsec_nanos() as u64 + 20_000_000,
        ))
        .await;
        let started = std::time::Instant::now();
        write_records(&path, "fr-racy", 100..200);
        let sink = Arc::new(StandIn::default());
        let offsets = Arc::new(Memory::default());
        let progress = Progress::default();
        let mut config = FolderConfig::new(dir.path());
        config.list_interval = Duration::from_millis(100);
        config.poll_interval = Duration::from_millis(100);
        config.stamp = whole_seconds;
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(run(config, sink.clone(), offsets.clone(), progress.clone(), async {
            let _ = stopped.await;
        }));
        while !sink.steps().contains(&199) && started.elapsed() < Duration::from_secs(5) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
        if started.elapsed() >= Duration::from_millis(800) {
            // Not within the second: tried again.
            let _ = stop.send(());
            let _ = task.await;
            assert!(attempt < 4, "never caught up within a second");
            continue;
        }
        // The same size, other bytes, written in place.
        let old = std::fs::read(&path).unwrap();
        let mut lines = Vec::new();
        for step in 200..300 {
            lines.extend_from_slice(line_of("fr-racy", 0, 1, step).as_bytes());
        }
        assert_eq!(lines.len(), old.len());
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.write_all(&lines).unwrap();
        drop(file);
        let seen = std::time::Instant::now();
        while !sink.steps().contains(&299) {
            assert!(
                seen.elapsed() < Duration::from_secs(10),
                "the rewrite was not seen: {:?}",
                progress.snapshot()
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let _ = stop.send(());
        let _ = task.await;
        return;
    }
}

// --- Round 12: the review of rounds 9 to 11 ---------------------------------------------------------------------------

/// Passes of a follower whose rows ingest refuses (untyped) for `within`; the attempts of the ends it handed on.
async fn waiting_passes<S: FolderSink, O: Offsets>(f: &mut Follower<S, O>, within: Duration) {
    let until = std::time::Instant::now() + within;
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn ends_handed(sink: &StandIn) -> Vec<Option<i64>> {
    sink.events()
        .into_iter()
        .filter_map(|event| match event {
            Event::End(_, Some(_), attempt) => Some(attempt),
            _ => None,
        })
        .collect()
}

fn waiting_follower(dir: &Path) -> (Arc<StandIn>, Follower<StandIn, Memory>) {
    let sink = Arc::new(StandIn::default());
    sink.refuse_all.store(true, Ordering::SeqCst);
    let f = Follower::new(
        RankKey {
            run_id: "fr-end".into(),
            rank: 0,
        },
        records_name("fr-end.rank0.jsonl").unwrap(),
        dir.to_path_buf(),
        sink.clone(),
        Arc::new(Memory::default()),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    (sink, f)
}

/// Review of rounds 9 to 11, findings 1 and 2: a rank waiting with no row taken whose records file is replaced (its
/// first line over 1 MiB, then a short one) hands on the replacing file's end while it waits, as the page has it.
#[tokio::test]
async fn r12_a_replaced_file_has_its_first_line_read_again_while_waiting() {
    for pad in [2 * 1024 * 1024, 0] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-end.rank0.jsonl");
        session_file(&path, 1, 0..5, pad, false, false);
        let (sink, mut f) = waiting_follower(dir.path());
        waiting_passes(&mut f, Duration::from_millis(1_500)).await;
        assert!(ends_handed(&sink).is_empty());
        session_file(&path, 2, 0..3, 0, true, false);
        waiting_passes(&mut f, Duration::from_millis(1_500)).await;
        assert_eq!(ends_handed(&sink), vec![Some(2)], "first line of {pad} bytes replaced");
        assert!(watermarked(&sink).is_empty(), "no row taken while ingest refuses them");
    }
}

/// The same with a file replaced by one whose first line names the same attempt: nothing changes, its end is handed
/// on once.
#[tokio::test]
async fn r12_a_file_replaced_by_the_same_attempt_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    session_file(&path, 1, 0..5, 0, true, false);
    let (sink, mut f) = waiting_follower(dir.path());
    waiting_passes(&mut f, Duration::from_millis(1_500)).await;
    assert_eq!(ends_handed(&sink), vec![Some(1)]);
    session_file(&path, 1, 0..5, 0, true, false);
    waiting_passes(&mut f, Duration::from_millis(1_500)).await;
    assert_eq!(ends_handed(&sink), vec![Some(1)]);
    assert_eq!(f.first_line_reads(), 2, "read again for the file that replaced it");
}

/// A file truncated to nothing and written again in place (the same inode) by another attempt, and a file replaced
/// twice between two passes: the last file's first line is the one read.
#[tokio::test]
async fn r12_a_file_rewritten_in_place_or_replaced_twice_is_read_as_it_is_now() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    session_file(&path, 1, 0..5, 0, false, false);
    let (sink, mut f) = waiting_follower(dir.path());
    waiting_passes(&mut f, Duration::from_millis(1_000)).await;
    std::fs::write(&path, "").unwrap();
    waiting_passes(&mut f, Duration::from_millis(300)).await;
    session_file(&path, 2, 0..5, 0, true, true);
    waiting_passes(&mut f, Duration::from_millis(1_500)).await;
    assert_eq!(
        ends_handed(&sink),
        vec![Some(2)],
        "truncated and written again in place"
    );
    session_file(&path, 3, 0..4, 0, false, false);
    session_file(&path, 4, 0..2, 0, true, false);
    waiting_passes(&mut f, Duration::from_millis(1_500)).await;
    assert_eq!(
        ends_handed(&sink),
        vec![Some(2), Some(4)],
        "replaced twice between two passes"
    );
}
