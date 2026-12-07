//! Lines whose rows ingest refuses: found by halving, left out and counted only on a typed refusal, and the
//! waits on the clock while nothing is taken.

use super::*;

// --- Round 3: what the review of the binary found -------------------------------------------------------------

/// Passes, an error taken as a pass that sent nothing, until the follower is caught up `settled` times in a row or
/// `within` passes have run.
async fn drive<S: FolderSink, O: Offsets>(f: &mut Follower<S, O>, within: usize) -> Vec<String> {
    let mut errors = Vec::new();
    let mut quiet = 0;
    for _ in 0..within {
        match f.pass().await {
            Ok(Step::Read(_)) => quiet = 0,
            Ok(_) => {
                quiet += 1;
                if quiet == 3 {
                    break;
                }
            }
            Err(error) => {
                quiet = 0;
                errors.push(error);
            }
        }
    }
    errors
}

/// Review finding 3: one refused line in a backlog is found by halving, costs no part of its own, is left out and
/// counted once a line after it is taken, and every other line is sent and stored.
#[tokio::test]
async fn r3_one_refused_line_is_found_by_halving_and_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    write_records(&path, "fr-refuse", 0..500);
    let sink = Arc::new(StandIn::default());
    sink.refuse_steps.lock().unwrap().insert(250);
    let offsets = Arc::new(Memory::default());
    let mut f = follower(dir.path(), "fr-refuse", sink.clone(), offsets.clone(), 500, None);
    drive(&mut f, 200).await;
    let mut sent = sink.steps();
    sent.sort();
    sent.dedup();
    assert_eq!(sent, (0..500).filter(|s| *s != 250).collect::<Vec<_>>());
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 1));
    let (puts, flushes) = (sink.puts.load(Ordering::SeqCst), sink.flushes.load(Ordering::SeqCst));
    assert!(
        puts <= 40 && flushes <= 4,
        "{puts} puts and {flushes} flushes for one refused line"
    );
}

/// Review finding 3: a sink that refuses every batch with a row (a refusal not about a line) leaves no line out:
/// the rank waits on its first line, says so, and tries it again later, its offset where it was (round 4's rule).
#[tokio::test]
async fn r3_a_refusal_of_everything_leaves_nothing_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    write_records(&path, "fr-refuse", 0..500);
    let sink = Arc::new(StandIn::default());
    sink.refuse_all.store(true, Ordering::SeqCst);
    let offsets = Arc::new(Memory::default());
    let progress = Progress::default();
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-refuse".into(),
            rank: 0,
        },
        records_name("fr-refuse.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        read_config(500),
        progress.clone(),
        None,
    );
    drive(&mut f, 200).await;
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap();
    assert!(
        saved.as_ref().is_none_or(|s| s.lines_left_out == 0 && s.offset == 0),
        "{saved:?}"
    );
    let problem = progress.snapshot().ranks[0].problem.clone().unwrap_or_default();
    assert!(problem.contains("nothing is left out"), "{problem}");
    // Taken again once ingest takes it: every line stored, none left out.
    sink.refuse_all.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 0));
}

// --- Round 4: what the review of round 3's binary found ---------------------------------------------------------

// The refused-line rules of review findings 4 and 5, with the reviewer's mutations as a sink stand-in.
/// A follower over a stand-in that refuses the given steps, on `lines` lines; returns it with its sink and offsets.
fn refusing(
    lines: i64,
    refused: impl IntoIterator<Item = i64>,
    end: bool,
) -> (
    tempfile::TempDir,
    Arc<StandIn>,
    Arc<Memory>,
    Progress,
    Follower<StandIn, Memory>,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    write_records(&path, "fr-refuse", 0..lines);
    if end {
        end_marker(&path, "closed", size(&path));
    }
    let sink = Arc::new(StandIn::default());
    sink.refuse_steps.lock().unwrap().extend(refused);
    let offsets = Arc::new(Memory::default());
    let progress = Progress::default();
    let f = Follower::new(
        RankKey {
            run_id: "fr-refuse".into(),
            rank: 0,
        },
        records_name("fr-refuse.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        read_config(500),
        progress.clone(),
        None,
    );
    (dir, sink, offsets, progress, f)
}

#[tokio::test]
async fn r4_adjacent_refused_lines_mid_file_are_left_out_and_the_rest_stored() {
    for (first, run) in [(1234i64, 4i64), (2000, 5), (3000, 50)] {
        let refused: Vec<i64> = (first..first + run).collect();
        let (_dir, sink, offsets, _, mut f) = refusing(5000, refused.clone(), false);
        drive_until(
            &mut f,
            Duration::from_secs(30),
            size(&_dir.path().join("fr-refuse.rank0.jsonl")),
        )
        .await;
        let want: Vec<i64> = (0..5000).filter(|s| !refused.contains(s)).collect();
        assert_eq!(watermarked(&sink), want, "{run} refused from {first}");
        let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
        assert_eq!(saved.lines_left_out, run as u64, "{run} refused from {first}");
        // Each bad line: the batch from it halved (at most 9 puts for 500 lines), the line put alone, and a batch of
        // no row that stores it at once.
        let puts = sink.puts.load(Ordering::SeqCst);
        eprintln!("{run} adjacent refused lines from {first}: {puts} puts");
        assert!(puts <= 20 + 12 * run as usize, "{puts} puts for {run} refused lines");
    }
}

#[tokio::test]
async fn r4_a_refused_last_line_is_left_out_and_counted_at_the_end() {
    for refused in [vec![99i64], vec![96, 97, 98, 99]] {
        let (_dir, sink, offsets, progress, mut f) = refusing(100, refused.clone(), true);
        drive_until(
            &mut f,
            Duration::from_secs(20),
            size(&_dir.path().join("fr-refuse.rank0.jsonl")),
        )
        .await;
        assert_eq!(
            watermarked(&sink),
            (0..100).filter(|s| !refused.contains(s)).collect::<Vec<_>>()
        );
        let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
        assert_eq!(saved.lines_left_out, refused.len() as u64, "{refused:?}");
        assert_eq!(
            saved.offset,
            std::fs::metadata(_dir.path().join("fr-refuse.rank0.jsonl"))
                .unwrap()
                .len()
        );
        assert!(
            progress.snapshot().ranks[0].ended.is_some(),
            "the rank reads its end: {refused:?}"
        );
    }
}

#[tokio::test]
async fn r4_a_refusal_of_everything_for_a_while_leaves_nothing_out() {
    let (_dir, sink, offsets, _, mut f) = refusing(500, [], false);
    sink.refuse_all.store(true, Ordering::SeqCst);
    let file = _dir.path().join("fr-refuse.rank0.jsonl");
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    sink.refuse_all.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(60), size(&file)).await;
    assert_eq!(watermarked(&sink), (0..500).collect::<Vec<_>>());
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, 0);
}

/// Every put refused for good, not typed (round 5): nothing is left out, ever, the rank never reads its end, and it
/// waits and says so; one put of one line a try, 1 s doubling to 30 s on the clock, each between half and all of it:
/// at most 6 puts in the 40 s the review asked for (`FR2_REFUSE_SECONDS`).
#[tokio::test]
async fn r4_a_refusal_of_everything_for_good_waits_and_leaves_nothing_out() {
    let seconds: u64 = std::env::var("FR2_REFUSE_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let (_dir, sink, offsets, progress, mut f) = refusing(500, [], true);
    sink.refuse_all.store(true, Ordering::SeqCst);
    let waits = |progress: &Progress| {
        progress
            .snapshot()
            .ranks
            .first()
            .and_then(|rank| rank.problem.clone())
            .is_some_and(|problem| {
                problem.contains("waits: ingest refuses rows") && problem.contains("nothing is left out")
            })
    };
    let until = std::time::Instant::now() + Duration::from_secs(seconds);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let puts = sink.puts.load(Ordering::SeqCst);
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap();
    assert!(
        saved.as_ref().is_none_or(|s| s.lines_left_out == 0 && s.offset == 0),
        "{saved:?}"
    );
    let rank = progress.snapshot().ranks[0].clone();
    assert!(
        rank.ended.is_none(),
        "a rank whose rows are all refused never reads its end"
    );
    assert_eq!(rank.lines_left_out, 0);
    assert!(waits(&progress), "{:?}", rank.problem);
    assert!(puts <= 7, "{puts} puts in {seconds} s");
    assert!(watermarked(&sink).is_empty());
}

/// A kill between any two probes: a follower dropped after a varying number of passes and made again on the same
/// offsets, 100 times; the refused lines alone are missing, none twice, the counts right.
#[tokio::test]
async fn r4_kills_between_probes_keep_exactly_the_refused_lines_missing() {
    let refused: Vec<i64> = vec![17, 40, 41, 42, 43, 44, 300, 499];
    let (dir, sink, offsets, _, _) = refusing(500, refused.clone(), true);
    for kill in 0..100 {
        let mut f = Follower::new(
            RankKey {
                run_id: "fr-refuse".into(),
                rank: 0,
            },
            records_name("fr-refuse.rank0.jsonl").unwrap(),
            dir.path().to_path_buf(),
            sink.clone(),
            offsets.clone(),
            shared(),
            read_config(100),
            Progress::default(),
            None,
        );
        for _ in 0..(kill % 7) + 1 {
            let _ = f.pass().await;
        }
        drop(f);
    }
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-refuse".into(),
            rank: 0,
        },
        records_name("fr-refuse.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        read_config(100),
        Progress::default(),
        None,
    );
    drive_until(
        &mut f,
        Duration::from_secs(60),
        size(&dir.path().join("fr-refuse.rank0.jsonl")),
    )
    .await;
    assert_eq!(
        watermarked(&sink),
        (0..500).filter(|s| !refused.contains(s)).collect::<Vec<_>>()
    );
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, refused.len() as u64);
}

/// Lines with an attempt below zero, through real ingest: the converter leaves them out and counts them before
/// anything is sent (no put of them is refused), the lines after them stored, the count right.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r4_lines_the_converter_leaves_out_through_real_ingest() {
    let line = line_of("fr-real", 0, 1, 7)
        .replace("\"attempt\":1", "\"attempt\":-1")
        .replace("\"attempt\": 1", "\"attempt\": -1");
    let chunk = tensorquill_server::convert::convert_chunk(line.as_bytes(), "fr-real", 10, 1 << 20).unwrap();
    assert_eq!(
        (chunk.converted.batch.num_rows(), chunk.converted.lines_left_out),
        (0, 1)
    );
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-real.rank0.jsonl");
    let mut text = String::new();
    for step in 0..300 {
        let line = line_of("fr-real", 0, 1, step);
        if (100..104).contains(&step) {
            text.push_str(
                &line
                    .replace("\"attempt\":1", "\"attempt\":-1")
                    .replace("\"attempt\": 1", "\"attempt\": -1"),
            );
        } else {
            text.push_str(&line);
        }
    }
    assert!(text.contains("-1"), "{}", &text[..300]);
    std::fs::write(&path, &text).unwrap();
    end_marker(&path, "closed", size(&path));
    let ingest = ingest_live(&store);
    let _flusher = ingest.spawn_flusher();
    let sink = Arc::new(Fr4Sink::new(ingest.clone()));
    let offsets = Arc::new(Memory::default());
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-real".into(),
            rank: 0,
        },
        records_name("fr-real.rank0.jsonl").unwrap(),
        records.clone(),
        sink,
        offsets.clone(),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    drive_until(&mut f, Duration::from_secs(60), size(&path)).await;
    let saved = offsets.read("fr-real.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, 4);
    assert_eq!(saved.offset, size(&path));
    let steps: Vec<i64> = stored(&store, "fr-real").into_iter().map(|(_, step)| step).collect();
    assert_eq!(steps, (0..300).filter(|s| !(100..104).contains(s)).collect::<Vec<_>>());
}

/// Round 4, the witnesses: two adjacent lines refused at the very start of a file (no row held to put again) are
/// left out once the try reaches the line after them, and the rank reads its end.
#[tokio::test]
async fn r4_two_refused_lines_at_the_start_of_a_file_are_left_out() {
    let (dir, sink, offsets, progress, mut f) = refusing(50, [0, 1], true);
    drive_until(
        &mut f,
        Duration::from_secs(30),
        size(&dir.path().join("fr-refuse.rank0.jsonl")),
    )
    .await;
    assert_eq!(watermarked(&sink), (2..50).collect::<Vec<_>>());
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, 2);
    assert!(progress.snapshot().ranks[0].ended.is_some());
}

/// Round 4, the witnesses after a restart: a refused last line is stored left out; after a restart two more refused
/// lines and a good one are written, and the restarted reader, holding no row of its own, puts one of the lines
/// before them again (passing over the one that was left out), leaves both out and stores the good one.
#[tokio::test]
async fn r4_refused_lines_after_a_restart_behind_a_line_left_out() {
    let (dir, sink, offsets, _, mut f) = refusing(100, [99, 100, 101], false);
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 1));
    drop(f);
    for step in 100..103 {
        append(&path, &line_of("fr-refuse", 0, 1, step));
    }
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-refuse".into(),
            rank: 0,
        },
        records_name("fr-refuse.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    assert_eq!(watermarked(&sink), (0..99).chain([102]).collect::<Vec<_>>());
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 3));
}

/// Round 5: rows of another rank taken prove nothing about this one: a rank whose one line is refused untyped
/// waits and leaves nothing out while another rank's rows are taken beside it.
#[tokio::test]
async fn r5_rows_of_another_rank_taken_leave_nothing_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-ranks.rank0.jsonl");
    write_records(&path, "fr-ranks", 0..1);
    end_marker(&path, "closed", size(&path));
    let other = dir.path().join("fr-ranks.rank1.jsonl");
    std::fs::write(&other, "").unwrap();
    for step in 0..3 {
        append(&other, &line_of("fr-ranks", 1, 1, step));
    }
    let both = shared();
    let refusing = Arc::new(StandIn::default());
    refusing.refuse_all.store(true, Ordering::SeqCst);
    let taking = Arc::new(StandIn::default());
    let offsets = Arc::new(Memory::default());
    let progress = Progress::default();
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-ranks".into(),
            rank: 0,
        },
        records_name("fr-ranks.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        refusing.clone(),
        offsets.clone(),
        both.clone(),
        read_config(500),
        progress.clone(),
        None,
    );
    let mut g = Follower::new(
        RankKey {
            run_id: "fr-ranks".into(),
            rank: 1,
        },
        records_name("fr-ranks.rank1.jsonl").unwrap(),
        dir.path().to_path_buf(),
        taking.clone(),
        offsets.clone(),
        both,
        read_config(500),
        Progress::default(),
        None,
    );
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        let _ = g.pass().await;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(watermarked(&taking), vec![0, 1, 2]);
    let saved = offsets.read("fr-ranks.rank0.jsonl").await.unwrap();
    assert!(saved.is_none_or(|s| s.lines_left_out == 0 && s.offset == 0));
    let rank = progress.snapshot().ranks[0].clone();
    assert!(rank.ended.is_none() && rank.problem.unwrap_or_default().contains("waits: ingest refuses rows"));
}

// --- Round 5: a line is left out only on a typed refusal ---------------------------------------------------------

/// Real ingest's refusals through FolderSink, with batches built by hand (no line the converter makes reaches a
/// refusal of content today), each of metadata version 3 with its row's place and hash: a key column of another type
/// and a negative step are typed (ingest marks them `tensorquill-refused: rows`), a batch metadata version ingest does
/// not read is not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r5_real_ingest_types_a_refusal_of_rows_and_only_that() {
    use arrow::array::{FixedSizeBinaryArray, Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use tensorquill_server::proof::PROOF_COLUMNS;
    let dir = tempfile::tempdir().unwrap();
    let ingest = ingest_live(&dir.path().join("store"));
    let sink = Fr4Sink::new(ingest.clone());
    let key = RankKey {
        run_id: "fr-typed".into(),
        rank: 0,
    };
    // One row, the line `[end - 10, end)` of the source.
    let batch = |step: Arc<dyn Array>, end: i64| {
        let schema = Arc::new(Schema::new(vec![
            Field::new("schema_version", DataType::Int32, false),
            Field::new("run_id", DataType::Utf8, false),
            Field::new("rank", DataType::Int32, false),
            Field::new("step", step.data_type().clone(), true),
            Field::new(PROOF_COLUMNS[0], DataType::FixedSizeBinary(32), true),
            Field::new(PROOF_COLUMNS[1], DataType::Int64, true),
            Field::new(PROOF_COLUMNS[2], DataType::Int64, true),
            Field::new(PROOF_COLUMNS[3], DataType::Int32, true),
            Field::new(PROOF_COLUMNS[4], DataType::Int32, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(StringArray::from(vec!["fr-typed"])),
                Arc::new(Int32Array::from(vec![0])),
                step,
                Arc::new(FixedSizeBinaryArray::try_from_iter([[end as u8; 32]].into_iter()).unwrap()),
                Arc::new(Int64Array::from(vec![end - 10])),
                Arc::new(Int64Array::from(vec![end])),
                Arc::new(Int32Array::from(vec![0])),
                Arc::new(Int32Array::from(vec![1])),
            ],
        )
        .unwrap()
    };
    let metadata = |version: i64, end: i64| {
        json!({"schema_version": version, "run_id": "fr-typed", "rank": 0, "min_step": 0, "max_step": 0,
               "end_byte_offset": end, "start_byte_offset": end - 10, "skipped": [], "source_id": "a".repeat(64)})
    };
    let mut rows = sink.rows(&key).await.unwrap();
    let wrong_type = rows
        .put(batch(Arc::new(StringArray::from(vec!["7"])), 10), metadata(3, 10))
        .await;
    assert!(
        matches!(&wrong_type, Err(SinkError::Refused(why)) if why.contains("step")),
        "{wrong_type:?}"
    );
    let mut rows = sink.rows(&key).await.unwrap();
    let negative = rows
        .put(batch(Arc::new(Int64Array::from(vec![-3])), 20), metadata(3, 20))
        .await;
    assert!(matches!(&negative, Err(SinkError::Refused(_))), "{negative:?}");
    let mut rows = sink.rows(&key).await.unwrap();
    let version = rows
        .put(batch(Arc::new(Int64Array::from(vec![3])), 30), metadata(99, 30))
        .await;
    assert!(
        matches!(&version, Err(error) if !matches!(error, SinkError::Refused(_))),
        "{version:?}"
    );
    let mut rows = sink.rows(&key).await.unwrap();
    assert!(rows
        .put(batch(Arc::new(Int64Array::from(vec![3])), 40), metadata(3, 40))
        .await
        .is_ok());
}

/// A sink over real ingest that turns the steps it is given negative before they reach it: the converter and
/// ingest made to disagree, so that real ingest's typed refusal reaches the reader through its own lines.
struct Mangle {
    inner: Fr4Sink,
    bad: Arc<BTreeSet<i64>>,
}

struct MangleRows {
    inner: <Fr4Sink as FolderSink>::Rows,
    bad: Arc<BTreeSet<i64>>,
}

impl RankRows for MangleRows {
    async fn put(&mut self, batch: RecordBatch, metadata: Value) -> Result<(), SinkError> {
        let batch = match batch.schema().index_of("step") {
            Ok(at) if steps_of(&batch).iter().any(|step| self.bad.contains(step)) => {
                let steps = batch.column(at).as_any().downcast_ref::<Int64Array>().unwrap();
                let turned: Int64Array = steps
                    .iter()
                    .map(|step| step.map(|step| if self.bad.contains(&step) { -1 - step } else { step }))
                    .collect();
                let mut columns = batch.columns().to_vec();
                columns[at] = Arc::new(turned);
                RecordBatch::try_new(batch.schema(), columns).unwrap()
            }
            _ => batch,
        };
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

impl FolderSink for Mangle {
    type Rows = MangleRows;
    async fn rows(&self, key: &RankKey) -> Result<MangleRows, SinkError> {
        Ok(MangleRows {
            inner: self.inner.rows(key).await?,
            bad: self.bad.clone(),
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

/// One folder of 300 lines read into a store of its own through real ingest, the given steps turned negative on
/// their way (a typed refusal); its offset and its run's status (watchdog.json) once written.
async fn through_real_ingest(bad: &[i64]) -> (Saved, Value, Vec<i64>) {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-wd.rank0.jsonl");
    write_records(&path, "fr-wd", 0..300);
    end_marker(&path, "closed", size(&path));
    let ingest = ingest_live(&store);
    let _flusher = ingest.spawn_flusher();
    let sink = Arc::new(Mangle {
        inner: Fr4Sink::new(ingest.clone()),
        bad: Arc::new(bad.iter().copied().collect()),
    });
    let offsets = Arc::new(Memory::default());
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-wd".into(),
            rank: 0,
        },
        records_name("fr-wd.rank0.jsonl").unwrap(),
        records.clone(),
        sink,
        offsets.clone(),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    drive_until(&mut f, Duration::from_secs(60), size(&path)).await;
    ingest.write_watchdog().await;
    let status: Value =
        serde_json::from_slice(&std::fs::read(store.join("runs/fr-wd/watchdog.json")).unwrap()).unwrap();
    let steps = stored(&store, "fr-wd").into_iter().map(|(_, step)| step).collect();
    (offsets.read("fr-wd.rank0.jsonl").await.unwrap().unwrap(), status, steps)
}

/// The paths where two JSON values differ.
fn differ(a: &Value, b: &Value, at: String, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys()).collect::<BTreeSet<_>>() {
                differ(
                    x.get(key).unwrap_or(&Value::Null),
                    y.get(key).unwrap_or(&Value::Null),
                    format!("{at}/{key}"),
                    out,
                );
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                differ(x, y, format!("{at}/{i}"), out);
            }
        }
        _ if a != b => out.push(at),
        _ => {}
    }
}

/// Round 5 through real ingest: four lines whose rows ingest refuses (typed) are found, left out and counted, the
/// rest stored; the run's status against the same folder read whole differs in nothing but the lines left out and
/// what the steps change, and its rows not newer stay 0.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r5_typed_refusals_through_real_ingest_leave_the_status_clean() {
    let bad = [100, 101, 102, 103];
    let (saved, status, steps) = through_real_ingest(&bad).await;
    let (whole, clean, all) = through_real_ingest(&[]).await;
    assert_eq!((saved.lines_left_out, whole.lines_left_out), (4, 0));
    assert_eq!(steps, (0..300).filter(|s| !bad.contains(s)).collect::<Vec<_>>());
    assert_eq!(all, (0..300).collect::<Vec<_>>());
    let mut paths = Vec::new();
    differ(&status, &clean, String::new(), &mut paths);
    eprintln!("status paths that differ: {paths:?}");
    // Every rows_not_newer of the status is there and 0 (round 4's held row put again made it 1 a line).
    fn not_newer(value: &Value, found: &mut Vec<Value>) {
        match value {
            Value::Object(map) => {
                for (key, value) in map {
                    if key == "rows_not_newer" {
                        found.push(value.clone());
                    }
                    not_newer(value, found);
                }
            }
            Value::Array(items) => items.iter().for_each(|item| not_newer(item, found)),
            _ => {}
        }
    }
    let mut found = Vec::new();
    not_newer(&status, &mut found);
    // The status writes it only when it is not 0: none written, or every one 0.
    assert!(found.iter().all(|value| value == &json!(0)), "{found:?} in {status}");
    for path in &paths {
        assert!(
            [
                "lines_left_out",
                "_at",
                "time",
                "seconds",
                "updated",
                "written",
                "store_id",
                "steps",
                "step"
            ]
            .iter()
            .any(|allowed| path.contains(allowed)),
            "{path} differs: {paths:?}"
        );
    }
}

/// Round 5: once ingest does not take rows, the tries come on the clock, 1 s doubling to 30 s, each drawn between
/// half and all of it, one put a try (here five tries in 32 s).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r5_the_waits_are_on_the_clock_doubling_with_jitter() {
    let (_dir, sink, _, progress, f) = refusing(500, [], false);
    sink.refuse_all.store(true, Ordering::SeqCst);
    let (stop, stopped) = tokio::sync::watch::channel(false);
    let task = tokio::spawn(f.with_stop(stopped).run());
    tokio::time::sleep(Duration::from_secs(32)).await;
    stop.send(true).unwrap();
    let _ = task.await;
    let times = sink.modes.put_times.lock().unwrap().clone();
    let gaps: Vec<f64> = times.windows(2).map(|pair| (pair[1] - pair[0]).as_secs_f64()).collect();
    eprintln!("gaps between tries: {gaps:?}");
    assert!(gaps.len() >= 4 && gaps.len() <= 5, "{gaps:?}");
    let mut off = 0;
    for (i, gap) in gaps.iter().enumerate() {
        let wait = (1u64 << i).min(30) as f64;
        assert!(
            *gap >= wait * 0.5 - 0.05 && *gap <= wait + 0.3,
            "try {i}: {gap} s for a wait of {wait} s: {gaps:?}"
        );
        if (gap - wait).abs() > 0.05 {
            off += 1;
        }
    }
    assert!(off > 0, "no wait drawn below its whole: {gaps:?}");
    let problem = progress.snapshot().ranks[0].problem.clone().unwrap_or_default();
    assert!(
        problem.contains("waits: ingest refuses rows (since ") && problem.contains(" tries)"),
        "{problem}"
    );
}

/// Round 5, the review's third finding: a sink that refuses new rows but takes the ones it holds leaves nothing out:
/// the rank waits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r5_a_sink_that_takes_only_rows_it_holds_leaves_nothing_out() {
    let (dir, sink, offsets, progress, mut f) = refusing(1000, [], false);
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    sink.modes.refuse_new.store(true, Ordering::SeqCst);
    for step in 1000..2000 {
        append(&path, &line_of("fr-refuse", 0, 1, step));
    }
    let until = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, 0);
    assert_eq!(progress.snapshot().ranks[0].lines_left_out, 0);
    assert_eq!(watermarked(&sink), (0..1000).collect::<Vec<_>>());
    assert!(progress.snapshot().ranks[0]
        .problem
        .clone()
        .unwrap_or_default()
        .contains("waits: ingest refuses rows"));
    sink.modes.refuse_new.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(40), size(&path)).await;
    assert_eq!(watermarked(&sink), (0..2000).collect::<Vec<_>>());
}

/// The steps a stand-in took of one rank, by the step watermark as ingest keeps it.
fn watermarked_rank(sink: &StandIn, rank: i32) -> usize {
    let mut high = -1;
    let mut stored = 0;
    for event in sink.events() {
        if let Event::Batch { key, steps, .. } = event {
            if key.rank == rank {
                for step in steps {
                    if step > high {
                        stored += 1;
                        high = step;
                    }
                }
            }
        }
    }
    stored
}

/// The review's flapping sink: every row refused (untyped) for 0.5 s in each 2 s, at phase 0 or a random phase,
/// while `ranks` ranks of a folder get 5,000 lines each over 10 s; the refusals stop with the writing. For each of
/// `runs` runs side by side: no line left out, and every rank caught up within 35 s of the sink's last refusal
/// window. The worst catch-up, in seconds.
async fn flapping(runs: usize, ranks: i32, random_phase: bool) -> f64 {
    use std::hash::{BuildHasher, Hasher};
    let mut tasks = Vec::new();
    for run_index in 0..runs {
        tasks.push(tokio::spawn(async move {
            let dir = tempfile::tempdir().unwrap();
            let run_id = format!("fr-flap{run_index}");
            for rank in 0..ranks {
                std::fs::write(dir.path().join(format!("{run_id}.rank{rank}.jsonl")), "").unwrap();
            }
            let phase = if random_phase {
                let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
                hasher.write_usize(run_index);
                Duration::from_millis(hasher.finish() % 2000)
            } else {
                Duration::ZERO
            };
            let sink = Arc::new(StandIn::default());
            let start = std::time::Instant::now();
            let until = start + Duration::from_secs(10);
            *sink.modes.flap.lock().unwrap() = Some((start, phase, until));
            let offsets = Arc::new(Memory::default());
            let progress = Progress::default();
            let mut config = FolderConfig::new(dir.path());
            config.cores = Some(2);
            config.filesystem = Some(FsKind::Local);
            let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
            let reader = tokio::spawn(run(config, sink.clone(), offsets.clone(), progress.clone(), async {
                let _ = stopped.await;
            }));
            let folder = dir.path().to_path_buf();
            let (writer_run, writer_ranks) = (run_id.clone(), ranks);
            let writer = tokio::task::spawn_blocking(move || {
                for tick in 0..500 {
                    for rank in 0..writer_ranks {
                        let mut text = String::new();
                        for step in tick * 10..tick * 10 + 10 {
                            text.push_str(&line_of(&writer_run, rank, 1, step));
                        }
                        append(&folder.join(format!("{writer_run}.rank{rank}.jsonl")), &text);
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            });
            writer.await.unwrap();
            let last_window = until;
            let deadline = last_window + Duration::from_secs(35);
            let caught_up = loop {
                if (0..ranks).all(|rank| watermarked_rank(&sink, rank) == 5000) {
                    break std::time::Instant::now();
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "run {run_index}: not caught up 35 s after the last refusal window: {:?}",
                    progress
                        .snapshot()
                        .ranks
                        .iter()
                        .map(|rank| (rank.rank, rank.bytes_stored, rank.problem.clone()))
                        .collect::<Vec<_>>()
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
            };
            let _ = stop.send(());
            let _ = reader.await;
            for rank in progress.snapshot().ranks {
                assert_eq!(rank.lines_left_out, 0, "run {run_index}, rank {}", rank.rank);
            }
            for rank in 0..ranks {
                if let Some(saved) = offsets.read(&format!("{run_id}.rank{rank}.jsonl")).await.unwrap() {
                    assert_eq!(saved.lines_left_out, 0, "run {run_index}, rank {rank}");
                }
            }
            caught_up.saturating_duration_since(last_window).as_secs_f64()
        }));
    }
    let mut worst: f64 = 0.0;
    for task in tasks {
        worst = worst.max(task.await.unwrap());
    }
    worst
}

/// Round 5, the review's first and second findings, five runs of each sink (the hundred are run by hand:
/// `r5_flapping_sinks_a_hundred_runs`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r5_a_flapping_sink_leaves_nothing_out_and_every_rank_catches_up() {
    let (a, b, c, d) = tokio::join!(
        flapping(5, 1, false),
        flapping(5, 1, true),
        flapping(5, 8, false),
        flapping(5, 8, true)
    );
    eprintln!("worst catch-up after the last refusal window: {a:.1} {b:.1} {c:.1} {d:.1} s");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn r5_flapping_sinks_a_hundred_runs() {
    for (ranks, random) in [(1, false), (1, true), (8, false), (8, true)] {
        let worst = flapping(100, ranks, random).await;
        eprintln!("{ranks} rank(s), random phase {random}: 100 runs, worst catch-up {worst:.1} s");
    }
}

/// Round 5: a wait whose time is over with nothing to put (the file gone) parks the follower a poll at a time: the
/// thread that runs it uses next to no time (one that looped would use all of it).
#[test]
fn r5_a_wait_with_nothing_to_put_after_it_does_not_spin() {
    fn thread_cpu() -> Duration {
        let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: a valid, writable timespec for the call to fill.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut now) };
        Duration::new(now.tv_sec as u64, now.tv_nsec as u32)
    }
    let used = std::thread::spawn(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("fr-spin.rank0.jsonl");
            write_records(&path, "fr-spin", 0..100);
            let sink = Arc::new(StandIn::default());
            sink.refuse_all.store(true, Ordering::SeqCst);
            let mut config = read_config(500);
            config.poll = Duration::from_millis(100);
            let f = Follower::new(
                RankKey {
                    run_id: "fr-spin".into(),
                    rank: 0,
                },
                records_name("fr-spin.rank0.jsonl").unwrap(),
                dir.path().to_path_buf(),
                sink.clone(),
                Arc::new(Memory::default()),
                shared(),
                config,
                Progress::default(),
                None,
            );
            let (stop, stopped) = tokio::sync::watch::channel(false);
            let task = tokio::spawn(f.with_stop(stopped).run());
            tokio::time::sleep(Duration::from_millis(200)).await;
            std::fs::remove_file(&path).unwrap();
            sink.refuse_all.store(false, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(1300)).await;
            let before = thread_cpu();
            tokio::time::sleep(Duration::from_secs(3)).await;
            let used = thread_cpu() - before;
            stop.send(true).unwrap();
            let _ = task.await;
            used
        })
    })
    .join()
    .unwrap();
    assert!(used < Duration::from_millis(300), "{used:?} of a thread's time in 3 s");
}
