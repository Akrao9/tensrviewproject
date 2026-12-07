//! Lane FR-2, the folder reader (WAVE_AS_CONTRACT.md sections 1, 3, 4, 6, 7, 8 and 10's F4), held to the shared
//! cases of sdk/tests/fixtures/folder_route/cases.json where they are this lane's, and to the page's rules
//! where the cases leave a behaviour to the reader: files that change under it, the end and the beat read and
//! handed on, a second writer listed, the folder never written into.
//!
//! The reader is tested against a stand-in of its sink and, where today's ingest suffices, against the real one
//! in this process (folder::to_ingest_fr4::Fr4Sink). A server killed during a run is a Tokio runtime shut down
//! with its tasks never polled again, so nothing buffered is stored at the kill.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow::array::{Array, Int64Array};
use arrow::record_batch::RecordBatch;
use futures::FutureExt;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{json, Value};
use tensorquill_server::catalog::place::FsKind;
use tensorquill_server::folder::beside::{read_beat, read_end, BeatLooks, BeatRead};
use tensorquill_server::folder::follow::{Follower, ReadConfig, Shared, Step};
use tensorquill_server::folder::names::{beside, records_name, BEAT_SUFFIX, END_SUFFIX, STOP_SUFFIX};
use tensorquill_server::folder::offset::{read_fingerprint, OffsetStore, Offsets, Saved, OFFSET_VERSION};
use tensorquill_server::folder::sink::{FolderSink, RankKey, RankRows, SinkError};
use tensorquill_server::folder::store::{
    default_store_with, kept_name, key_holds_host, store_folder_name, store_key, CacheFolders,
};
use tensorquill_server::folder::to_ingest_fr4::Fr4Sink;
use tensorquill_server::folder::{folder_not_checked, list, run, workers, FolderConfig, Progress};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::storage::Storage;
use tensorquill_server::store_lock::{self, decide, no_locks, Chosen, LockGot, Mode};

fn cases() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/folder_route/cases.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn of_kind(kind: &str) -> Vec<Value> {
    cases()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["kind"] == kind)
        .cloned()
        .collect()
}

fn named(name: &str) -> Value {
    cases()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap()
        .clone()
}

fn fs_kind(word: &str) -> FsKind {
    match word {
        "local" => FsKind::Local,
        "network" => FsKind::Network,
        _ => FsKind::Unknown,
    }
}

// --- Sections 5 and 6: the end, the stop notice and the beat file, read -------------------------------------

fn records_line(run_id: &str, attempt: i64, step: i64) -> String {
    format!("{{\"schema_version\":1,\"run_id\":\"{run_id}\",\"rank\":0,\"attempt\":{attempt},\"step\":{step},\"ts\":1.5,\"grad_norm\":0.25}}\n")
}

fn write_records(path: &Path, run_id: &str, steps: impl IntoIterator<Item = i64>) {
    let text: String = steps.into_iter().map(|step| records_line(run_id, 1, step)).collect();
    std::fs::write(path, text).unwrap();
}

fn append(path: &Path, text: &str) {
    std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(text.as_bytes())
        .unwrap();
}

fn size(path: &Path) -> u64 {
    std::fs::metadata(path).unwrap().len()
}

fn end_marker(path: &Path, outcome: &str, bytes: u64) {
    let mut document = json!({"marker": "tensorquill_run_end", "version": 1, "run_id": "fr-end", "rank": 0,
        "attempt": 1, "closed_at": 1.0, "records_bytes": bytes, "outcome": outcome});
    if outcome == "raised" {
        document["exception"] = json!("RuntimeError");
    }
    let name = records_name(path.file_name().unwrap().to_str().unwrap()).unwrap();
    write_beside(&path.with_file_name(beside(&name, END_SUFFIX)), &document.to_string());
}

/// Writes a file beside a records file as the SDK writes it: a scratch file, then a rename.
fn write_beside(path: &Path, text: &str) {
    let scratch = path.with_file_name(format!(".{}.tmp", path.file_name().unwrap().to_string_lossy()));
    std::fs::write(&scratch, text).unwrap();
    std::fs::rename(&scratch, path).unwrap();
}

/// A beat file of the run and rank the records file's name gives (FR-4's reading refuses another).
fn beat_file(path: &Path, attempt: i64, beat: i64, extra: Value) {
    let name = records_name(path.file_name().unwrap().to_str().unwrap()).unwrap();
    let mut document = json!({"marker": "tensorquill_beat", "version": 1, "run_id": name.run_id,
        "rank": name.rank as u64, "attempt": attempt, "phase": "train", "work": 3, "beat": beat,
        "interval_seconds": 15.0});
    for (key, value) in extra.as_object().unwrap() {
        document[key] = value.clone();
    }
    write_beside(&path.with_file_name(beside(&name, BEAT_SUFFIX)), &document.to_string());
}

// --- A stand-in sink ----------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Event {
    Open(RankKey),
    Batch {
        key: RankKey,
        steps: Vec<i64>,
        metadata: Value,
    },
    Close(RankKey),
    Beat(RankKey, Value),
    End(RankKey, Option<Value>, Option<i64>),
    Liveness(RankKey, Option<String>),
    Counted(RankKey, u64, u64),
    Writers(RankKey, Vec<String>),
}

/// Stores every batch at once: each is acknowledged as soon as it is sent, unless `hold` is set.
/// The stand-in's ways of not taking rows that are not about a line (round 5): every row refused for 0.5 s in
/// each 2 s from `start` (shifted by `phase`) until `until`; rows newer than the rank's newest taken refused while
/// the ones it holds are taken; and when each put came.
#[derive(Default)]
struct Modes {
    flap: Mutex<Option<(std::time::Instant, Duration, std::time::Instant)>>,
    refuse_new: AtomicBool,
    high: Mutex<BTreeMap<i32, i64>>,
    put_times: Mutex<Vec<std::time::Instant>>,
}

#[derive(Default)]
struct StandIn {
    modes: Arc<Modes>,
    events: Arc<Mutex<Vec<Event>>>,
    hold: Arc<std::sync::atomic::AtomicBool>,
    /// The open rows fail at their next acknowledgement, as ingest ends a stream it refuses.
    fail: Arc<std::sync::atomic::AtomicBool>,
    /// The next put panics.
    panic_once: Arc<std::sync::atomic::AtomicBool>,
    /// A batch holding this step is refused, as ingest refuses a row it cannot take.
    refuse_steps: Arc<Mutex<BTreeSet<i64>>>,
    /// Every batch with a row is refused: a refusal that is not about a line.
    refuse_all: Arc<std::sync::atomic::AtomicBool>,
    /// The puts and the flushes asked for.
    puts: Arc<AtomicUsize>,
    flushes: Arc<AtomicUsize>,
}

struct StandInRows {
    modes: Arc<Modes>,
    key: RankKey,
    events: Arc<Mutex<Vec<Event>>>,
    hold: Arc<std::sync::atomic::AtomicBool>,
    fail: Arc<std::sync::atomic::AtomicBool>,
    panic_once: Arc<std::sync::atomic::AtomicBool>,
    refuse_steps: Arc<Mutex<BTreeSet<i64>>>,
    refuse_all: Arc<std::sync::atomic::AtomicBool>,
    puts: Arc<AtomicUsize>,
    flushes: Arc<AtomicUsize>,
    acknowledged: Option<u64>,
}

fn steps_of(batch: &RecordBatch) -> Vec<i64> {
    let steps = batch
        .column_by_name("step")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    (0..steps.len()).map(|row| steps.value(row)).collect()
}

impl RankRows for StandInRows {
    async fn put(&mut self, batch: RecordBatch, metadata: Value) -> Result<(), SinkError> {
        if self.panic_once.swap(false, Ordering::SeqCst) {
            panic!("a put that panics, from a lane FR-2 test");
        }
        self.puts.fetch_add(1, Ordering::SeqCst);
        self.modes.put_times.lock().unwrap().push(std::time::Instant::now());
        let steps = steps_of(&batch);
        // Not taking rows now (not about a line): untyped.
        if self.refuse_all.load(Ordering::SeqCst) && !steps.is_empty() {
            return Err(SinkError::Failed(
                "InvalidArgument: this sink takes no row now".to_string(),
            ));
        }
        if let Some((start, phase, until)) = *self.modes.flap.lock().unwrap() {
            let now = std::time::Instant::now();
            if now < until && ((now - start + phase).as_millis() % 2000) < 500 && !steps.is_empty() {
                return Err(SinkError::Busy(
                    "Unavailable: this sink refuses rows for a while".to_string(),
                ));
            }
        }
        let high = self
            .modes
            .high
            .lock()
            .unwrap()
            .get(&self.key.rank)
            .copied()
            .unwrap_or(-1);
        if self.modes.refuse_new.load(Ordering::SeqCst) && steps.iter().any(|step| *step > high) {
            return Err(SinkError::Failed("InvalidArgument: no new row is taken".to_string()));
        }
        // A typed refusal: these rows, refused again unchanged.
        let refused = self
            .refuse_steps
            .lock()
            .unwrap()
            .iter()
            .any(|step| steps.contains(step));
        if refused {
            return Err(SinkError::Refused(
                "InvalidArgument: a row this sink does not take".to_string(),
            ));
        }
        if let Some(top) = steps.iter().max() {
            let mut high = self.modes.high.lock().unwrap();
            let entry = high.entry(self.key.rank).or_insert(-1);
            *entry = (*entry).max(*top);
        }
        let position = metadata["end_byte_offset"].as_u64().unwrap();
        self.events.lock().unwrap().push(Event::Batch {
            key: self.key.clone(),
            steps: steps_of(&batch),
            metadata,
        });
        if !self.hold.load(Ordering::SeqCst) {
            self.acknowledged = Some(position);
        }
        Ok(())
    }

    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        if self.fail.swap(false, Ordering::SeqCst) {
            return Err(SinkError::Busy("ResourceExhausted: the buffers are full".to_string()));
        }
        Ok(self.acknowledged)
    }

    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        self.flushes.fetch_add(1, Ordering::SeqCst);
        self.acknowledged()
    }

    async fn close(self) -> Result<Option<u64>, SinkError> {
        self.events.lock().unwrap().push(Event::Close(self.key.clone()));
        Ok(self.acknowledged)
    }
}

impl FolderSink for StandIn {
    type Rows = StandInRows;

    async fn rows(&self, key: &RankKey) -> Result<StandInRows, SinkError> {
        self.events.lock().unwrap().push(Event::Open(key.clone()));
        Ok(StandInRows {
            modes: self.modes.clone(),
            key: key.clone(),
            events: self.events.clone(),
            hold: self.hold.clone(),
            fail: self.fail.clone(),
            panic_once: self.panic_once.clone(),
            refuse_steps: self.refuse_steps.clone(),
            refuse_all: self.refuse_all.clone(),
            puts: self.puts.clone(),
            flushes: self.flushes.clone(),
            acknowledged: None,
        })
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        let body: Value = serde_json::from_slice(bytes).unwrap_or(Value::Null);
        self.events.lock().unwrap().push(Event::Beat(key.clone(), body));
        Ok(true)
    }

    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.events
            .lock()
            .unwrap()
            .push(Event::End(key.clone(), end.cloned(), attempt));
        Ok(end.is_some())
    }

    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.events
            .lock()
            .unwrap()
            .push(Event::Liveness(key.clone(), not_checked.map(String::from)));
    }

    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.events
            .lock()
            .unwrap()
            .push(Event::Counted(key.clone(), skipped, left_out));
    }

    fn writers(&self, key: &RankKey, files: &[String]) {
        self.events
            .lock()
            .unwrap()
            .push(Event::Writers(key.clone(), files.to_vec()));
    }
}

impl StandIn {
    fn events(&self) -> Vec<Event> {
        self.events.lock().unwrap().clone()
    }

    fn steps(&self) -> Vec<i64> {
        self.events()
            .into_iter()
            .flat_map(|event| match event {
                Event::Batch { steps, .. } => steps,
                _ => vec![],
            })
            .collect()
    }

    fn batches(&self) -> Vec<Value> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Event::Batch { metadata, .. } => Some(metadata),
                _ => None,
            })
            .collect()
    }

    fn beats(&self) -> Vec<Value> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Event::Beat(_, body) => Some(body),
                _ => None,
            })
            .collect()
    }
}

/// Offsets kept in memory, counting the writes asked for, and keeping only the first `allow` of them (a server
/// killed before it wrote the rest).
#[derive(Default)]
struct Memory {
    saved: Mutex<BTreeMap<String, Saved>>,
    writes: AtomicUsize,
    allow: Option<usize>,
}

impl Offsets for Memory {
    async fn read(&self, records_file: &str) -> Result<Option<Saved>, String> {
        Ok(self.saved.lock().unwrap().get(records_file).cloned())
    }

    async fn write(&self, saved: &Saved) -> Result<(), String> {
        let done = self.writes.fetch_add(1, Ordering::SeqCst);
        if self.allow.is_none_or(|allow| done < allow) {
            self.saved
                .lock()
                .unwrap()
                .insert(saved.records_file.clone(), saved.clone());
        }
        Ok(())
    }
}

/// Offsets written through an `OffsetStore` as a server writes them until it is killed: the writes after the first
/// `alive` are dropped (the process died right after the last one it made). Every write is checked against F4 when
/// it is made, wherever the code makes it: the lines before its offset are never more than the rows stored then.
struct Checked {
    inner: OffsetStore,
    store: PathBuf,
    run_id: String,
    text: String,
    writes: AtomicUsize,
    alive: usize,
    past: AtomicUsize,
}

impl Offsets for Checked {
    async fn read(&self, records_file: &str) -> Result<Option<Saved>, String> {
        self.inner.read(records_file).await
    }

    async fn write(&self, saved: &Saved) -> Result<(), String> {
        let lines = self.text.as_bytes()[..saved.offset as usize]
            .iter()
            .filter(|b| **b == b'\n')
            .count();
        if lines > stored(&self.store, &self.run_id).len() {
            self.past.fetch_add(1, Ordering::SeqCst);
        }
        if self.writes.fetch_add(1, Ordering::SeqCst) < self.alive {
            self.inner.write(saved).await?;
        }
        Ok(())
    }
}

fn read_config(batch_lines: usize) -> ReadConfig {
    ReadConfig {
        batch_lines,
        batch_bytes: 1024 * 1024,
        max_line_bytes: 64 * 1024 * 1024,
        poll: Duration::ZERO,
        verify_interval: Duration::from_secs(30),
        stamp: tensorquill_server::folder::file_stamp,
    }
}

/// One follower's share: one conversion, a budget nothing in these tests reaches, 4 I/O threads.
fn shared() -> Shared {
    Shared::new(1, u32::MAX as usize, 4)
}

fn follower<S: FolderSink, O: Offsets>(
    folder: &Path,
    run_id: &str,
    sink: Arc<S>,
    offsets: Arc<O>,
    batch_lines: usize,
    not_checked: Option<String>,
) -> Follower<S, O> {
    let file = format!("{run_id}.rank0.jsonl");
    Follower::new(
        RankKey {
            run_id: run_id.into(),
            rank: 0,
        },
        records_name(&file).unwrap(),
        folder.to_path_buf(),
        sink,
        offsets,
        shared(),
        read_config(batch_lines),
        Progress::default(),
        not_checked,
    )
}

/// Passes until the file is read to its end, then reads the files beside it now and passes again until the
/// file is read to its end (or ended): the look beside the records file runs apart from the rows, and is waited
/// for here so a test sees what the folder holds now.
async fn catch_up<S: FolderSink, O: Offsets>(f: &mut Follower<S, O>) -> Step {
    let mut looked = false;
    for _ in 0..10_000 {
        match f.pass().await.unwrap() {
            Step::Read(_) => continue,
            other if looked => return other,
            _ => {
                f.look_now().await;
                looked = true;
            }
        }
    }
    panic!("never caught up");
}

// --- Section 10: a server stopped and started again during a run (F4) ----------------------------------------

fn ingest_on(store: &Path, flush_steps: usize) -> Arc<Ingest> {
    std::fs::create_dir_all(store).unwrap();
    let objects = object_store::local::LocalFileSystem::new_with_prefix(store).unwrap();
    Ingest::new(
        Storage::new(Arc::new(objects), "".into()),
        IngestConfig {
            flush_steps,
            flush_interval: Duration::from_secs(3600),
            ..IngestConfig::default()
        },
    )
}

/// Every stored (attempt, step) of the run, step parts and scalars objects.
fn stored(store: &Path, run_id: &str) -> Vec<(i64, i64)> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, found);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                found.push(path);
            }
        }
    }
    let mut parts = Vec::new();
    walk(&store.join("runs").join(run_id), &mut parts);
    let mut rows = Vec::new();
    for part in parts {
        let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&part).unwrap())
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let column = |name: &str| {
                batch
                    .column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .clone()
            };
            let (attempts, steps) = (column("attempt"), column("step"));
            rows.extend((0..batch.num_rows()).map(|row| (attempts.value(row), steps.value(row))));
        }
    }
    rows.sort();
    rows
}

fn restart_lines(case: &Value) -> Vec<(i64, i64)> {
    match case.get("attempts") {
        Some(attempts) => attempts
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|a| {
                let a: Vec<i64> = a.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
                (a[1]..a[2]).map(move |step| (a[0], step))
            })
            .collect(),
        None => (0..case["lines"].as_i64().unwrap()).map(|step| (1, step)).collect(),
    }
}

fn text_of(run_id: &str, lines: &[(i64, i64)]) -> String {
    lines
        .iter()
        .map(|(attempt, step)| records_line(run_id, *attempt, *step))
        .collect()
}

/// The first server reads `after_lines` lines one batch each, stores `parts` parts of `flush` lines, writes the
/// offset of `offset_parts` of them, and is killed; lines may be written while it is down; a second server reads
/// from the saved offset to the end. With `offset_first`, the first server's offset is written as if it moved
/// when the lines were sent (the wrong order). Returns what is stored and what was lost.
/// Stored rows as (attempt, step).
type Rows = Vec<(i64, i64)>;

fn restart(case: &Value, offset_first: bool) -> (Rows, Rows) {
    let run_id = "fr-restart";
    let lines = restart_lines(case);
    let flush = case["flush"].as_u64().unwrap() as usize;
    let kill = &case["kill"];
    let (after, parts, offset_parts) = (
        kill["after_lines"].as_u64().unwrap() as usize,
        kill["parts"].as_u64().unwrap() as usize,
        kill["offset_parts"].as_u64().unwrap() as usize,
    );
    let down = case
        .get("written_while_down")
        .map_or(0, |n| n.as_u64().unwrap() as usize);
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join(format!("{run_id}.rank0.jsonl"));
    std::fs::write(&path, text_of(run_id, &lines[..lines.len() - down])).unwrap();

    let first = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let held = first.block_on(async {
        let ingest = ingest_on(&store, flush);
        let offsets = Arc::new(Checked {
            inner: OffsetStore::local(&store).unwrap(),
            store: store.clone(),
            run_id: run_id.to_string(),
            text: text_of(run_id, &lines),
            writes: AtomicUsize::new(0),
            alive: offset_parts,
            past: AtomicUsize::new(0),
        });
        let mut f = follower(
            &records,
            run_id,
            Arc::new(Fr4Sink::new(ingest.clone())),
            offsets.clone(),
            1,
            None,
        );
        for _ in 0..after {
            assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
        }
        // Every part stored is acknowledged, however slow the machine: the stored rows stop changing and the
        // offset acknowledged is theirs.
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let mut seen = (usize::MAX, None);
        loop {
            f.settle(Duration::from_millis(100)).await;
            assert_eq!(
                offsets.past.load(Ordering::SeqCst),
                0,
                "an offset was written past what was stored"
            );
            let rows = stored(&store, run_id).len();
            let acknowledged = f.stored_offset().unwrap_or(0);
            let now = (rows, Some(acknowledged));
            let enough = rows
                >= if case.get("attempts").is_none() {
                    parts * flush
                } else {
                    1
                };
            if enough && now == seen && acknowledged == text_of(run_id, &lines[..rows]).len() as u64 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the parts were not stored and acknowledged within 30 s: {rows} rows, offset {acknowledged}"
            );
            seen = now;
        }
        assert_eq!(
            offsets.past.load(Ordering::SeqCst),
            0,
            "an offset was written past what was stored"
        );
        if offset_first {
            let offset = f.read_to();
            let print = read_fingerprint(&path, offset).unwrap().unwrap().identity();
            offsets
                .inner
                .write(&Saved {
                    version: OFFSET_VERSION,
                    records_file: f.file_name().to_string(),
                    offset,
                    head: print.head,
                    tail: print.tail,
                    lines_skipped: 0,
                    lines_left_out: 0,
                })
                .await
                .unwrap();
        }
        (f, ingest)
    });
    // The kill: no task of the first server runs again, so nothing it held unstored is stored.
    first.shutdown_background();
    // Never dropped: dropping its stream would end the stream's input, which a killed process never does.
    std::mem::forget(held);
    let stored_at_kill = stored(&store, run_id);
    let one_attempt = case.get("attempts").is_none();
    if one_attempt {
        assert_eq!(stored_at_kill.len(), parts * flush);
    }
    // What is stored is the file's first lines, in order.
    assert_eq!(stored_at_kill, {
        let mut first = lines[..stored_at_kill.len()].to_vec();
        first.sort();
        first
    });
    if !offset_first {
        // F4: the saved offset is never past what is stored.
        let saved = futures::executor::block_on(
            OffsetStore::local(&store)
                .unwrap()
                .read(&format!("{run_id}.rank0.jsonl")),
        )
        .unwrap();
        let saved_lines = saved.map_or(0, |s| {
            text_of(run_id, &lines).as_bytes()[..s.offset as usize]
                .iter()
                .filter(|b| **b == b'\n')
                .count()
        });
        assert!(saved_lines <= offset_parts * flush);
        assert!(saved_lines <= stored_at_kill.len());
    }
    append(&path, &text_of(run_id, &lines[lines.len() - down..]));

    let second = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    second.block_on(async {
        let ingest = ingest_on(&store, flush);
        let mut f = follower(
            &records,
            run_id,
            Arc::new(Fr4Sink::new(ingest.clone())),
            Arc::new(OffsetStore::local(&store).unwrap()),
            500,
            None,
        );
        catch_up(&mut f).await;
        // The job closes: the stream's end stores what the server holds.
        end_marker(&path, "closed", size(&path));
        assert_eq!(catch_up(&mut f).await, Step::Ended);
    });
    let rows = stored(&store, run_id);
    let set: BTreeSet<(i64, i64)> = rows.iter().copied().collect();
    let lost = lines.iter().copied().filter(|line| !set.contains(line)).collect();
    (rows, lost)
}

// --- Round 2: what the review found, through the reader as a whole -------------------------------------------

/// An ingest that stores a part every 100 ms (the timed flush), so the reader's offsets move promptly.
fn ingest_live(store: &Path) -> Arc<Ingest> {
    std::fs::create_dir_all(store).unwrap();
    let objects = object_store::local::LocalFileSystem::new_with_prefix(store).unwrap();
    Ingest::new(
        Storage::new(Arc::new(objects), "".into()),
        IngestConfig {
            flush_interval: Duration::from_millis(100),
            ..IngestConfig::default()
        },
    )
}

/// The reader over a sink, running until stopped.
struct Reader {
    progress: Progress,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<Result<tensorquill_server::folder::Stopped<Fr4Sink>, String>>,
}

fn quick_config(records: &Path) -> FolderConfig {
    let mut config = FolderConfig::new(records);
    config.list_interval = Duration::from_millis(50);
    config.poll_interval = Duration::from_millis(50);
    config.cores = Some(4);
    config.filesystem = Some(FsKind::Local);
    config
}

fn start_reader(config: FolderConfig, ingest: &Arc<Ingest>, store: &Path) -> Reader {
    let progress = Progress::default();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(run(
        config,
        Arc::new(Fr4Sink::new(ingest.clone())),
        Arc::new(OffsetStore::local(store).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    Reader {
        progress,
        stop: Some(stop),
        task,
    }
}

impl Reader {
    /// Stops the reader; how long it took to return (none past `within`).
    async fn stop(mut self, within: Duration) -> Option<Duration> {
        let started = std::time::Instant::now();
        let _ = self.stop.take().unwrap().send(());
        match tokio::time::timeout(within, &mut self.task).await {
            Ok(done) => {
                drop(done.unwrap().unwrap());
                Some(started.elapsed())
            }
            Err(_) => {
                self.task.abort();
                None
            }
        }
    }

    fn caught_up(&self, ranks: usize) -> bool {
        let snapshot = self.progress.snapshot();
        snapshot.ranks.len() == ranks
            && snapshot
                .ranks
                .iter()
                .all(|r| r.present && r.caught_up && r.bytes_stored == r.bytes_present)
    }
}

async fn wait_for(what: &str, within: Duration, mut condition: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + within;
    while !condition() {
        assert!(std::time::Instant::now() < deadline, "not within {within:?}: {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn line_of(run_id: &str, rank: i32, attempt: i64, step: i64) -> String {
    format!(
        "{{\"schema_version\":1,\"run_id\":\"{run_id}\",\"rank\":{rank},\"attempt\":{attempt},\"step\":{step},\"ts\":1.5,\"grad_norm\":0.25}}\n"
    )
}

// --- The --records seam, through the binary ------------------------------------------------------------------

/// The server binary in a child, with a state and a cache folder of its own (so no default store or catalog lands
/// in the user's folders), its standard error kept.
struct ServerProcess {
    child: std::process::Child,
    said: Arc<Mutex<Vec<String>>>,
}

/// A server a test did not stop (it failed first) is killed with it, never left running.
impl Drop for ServerProcess {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn server_process(args: &[&str], homes: &Path) -> ServerProcess {
    server_process_with(args, homes, &[])
}

/// A folder for a test that starts the binary, under cargo's own folder for integration tests
/// (`CARGO_TARGET_TMPDIR`), never under the system's temporary folder: a default store is never made under a
/// temporary folder (section 3.2), and the system's is `/tmp` on a Linux runner and `/private/var/folders` or
/// `/private/tmp` on a Mac.
fn homes() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("fr2-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap()
}

/// A folder for a test whose server makes a default store: [`homes`], unless cargo's folder is under a temporary
/// folder the server never makes a default store under (`/tmp` or `/var/tmp`, as in a checkout under `/private/tmp`
/// on a Mac); then a folder in this process's own temporary folder (`TMPDIR`, `/var/folders/...` on a Mac), which
/// the server does not count as one, since a child of these tests is given a `TMPDIR` of its own. None when that is
/// under one too (a checkout under `/tmp` on Linux): the test says so on standard error and passes over its body.
/// CI's checkouts are under neither, so there these tests run as before.
fn default_store_homes() -> Option<tempfile::TempDir> {
    let under_tmp = |path: &Path| {
        let real = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        ["/tmp", "/var/tmp"]
            .iter()
            .filter_map(|tmp| Path::new(tmp).canonicalize().ok())
            .any(|tmp| real.starts_with(tmp))
    };
    if !under_tmp(Path::new(env!("CARGO_TARGET_TMPDIR"))) {
        return Some(homes());
    }
    let own = std::env::temp_dir();
    if !under_tmp(&own) {
        return Some(tempfile::Builder::new().prefix("fr2-").tempdir_in(own).unwrap());
    }
    eprintln!(
        "not run: cargo's folder {} and the temporary folder {} are both under /tmp or /var/tmp, where the server \
         makes no default store",
        env!("CARGO_TARGET_TMPDIR"),
        own.display()
    );
    None
}

/// [`server_process`] with more of the environment set (or a variable removed, given as `""`).
fn server_process_with(args: &[&str], homes: &Path, env: &[(&str, &str)]) -> ServerProcess {
    use std::io::BufRead;
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"));
    command
        .args(args)
        .env("XDG_STATE_HOME", homes.join("state"))
        .env("XDG_CACHE_HOME", homes.join("cache"))
        // A temporary folder of the child's own, not one the test's folders are under.
        .env("TMPDIR", homes.join("tmp"))
        .env_remove("TENSORQUILL_TOKEN")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    for (name, value) in env {
        match *value {
            "" => command.env_remove(name),
            value => command.env(name, value),
        };
    }
    let mut child = command.spawn().unwrap();
    let said = Arc::new(Mutex::new(Vec::new()));
    for out in [
        Box::new(child.stdout.take().unwrap()) as Box<dyn std::io::Read + Send>,
        Box::new(child.stderr.take().unwrap()),
    ] {
        let lines = said.clone();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                lines.lock().unwrap().push(line);
            }
        });
    }
    ServerProcess { child, said }
}

impl ServerProcess {
    /// The exit's code once the child exits on its own, within `within`; none if it is still running then (it
    /// is then killed).
    fn exits_within(&mut self, within: Duration) -> Option<i32> {
        let deadline = std::time::Instant::now() + within;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                std::thread::sleep(Duration::from_millis(100));
                return Some(status.code().unwrap_or(-1));
            }
            if std::time::Instant::now() > deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                return None;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn signal_exit(mut self) -> (Option<i32>, Option<i32>, String) {
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) };
        let status = self.child.wait().unwrap();
        use std::os::unix::process::ExitStatusExt;
        std::thread::sleep(Duration::from_millis(100));
        (status.code(), status.signal(), self.said())
    }

    fn said(&self) -> String {
        self.said.lock().unwrap().join("\n")
    }

    fn wait_said(&self, what: &str) -> String {
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !self.said().contains(what) {
            assert!(
                std::time::Instant::now() < deadline,
                "never said {what:?}: {}",
                self.said()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        self.said()
    }

    /// SIGTERM, and the exit's code.
    fn stop(mut self) -> (Option<i32>, String) {
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) };
        let status = self.child.wait().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        (status.code(), self.said())
    }
}

// --- Round 3: what the review of the binary found -------------------------------------------------------------

fn tree_of(folder: &Path) -> Vec<String> {
    fn walk(folder: &Path, found: &mut Vec<String>) {
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            found.push(path.to_string_lossy().into_owned());
            if path.is_dir() {
                walk(&path, found);
            }
        }
    }
    let mut found = Vec::new();
    walk(folder, &mut found);
    found.sort();
    found
}

// --- Round 4: what the review of round 3's binary found ---------------------------------------------------------

/// A port free now (bound and let go): the test then names it on two servers' command lines.
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// A sender over Flight to a port, as the SDK's sender works: one row a step, the stream's acknowledgements read,
/// and after a stream ends a new one, sending again from the step after the last acknowledged (the watermark
/// drops what the store holds).
struct FlightSender {
    acked: Arc<AtomicI64>,
    sent: Arc<AtomicI64>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn flight_sender(port: u16, run_id: &'static str) -> FlightSender {
    use arrow::array::{FixedSizeBinaryArray, Float64Array, Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow_flight::encode::FlightDataEncoderBuilder;
    use arrow_flight::{FlightClient, FlightData, FlightDescriptor};
    use futures::{StreamExt, TryStreamExt};
    use tensorquill_server::proof::{hex, sha256, PROOF_COLUMNS};
    let (acked, sent, stop) = (
        Arc::new(AtomicI64::new(-1)),
        Arc::new(AtomicI64::new(-1)),
        Arc::new(AtomicBool::new(false)),
    );
    let (a, s, st) = (acked.clone(), sent.clone(), stop.clone());
    let thread = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            // Each step is one line of the source, `[step, step + 1)`, sent with its place and hash (metadata version 3).
            let schema = Arc::new(Schema::new(vec![
                Field::new("schema_version", DataType::Int32, false),
                Field::new("run_id", DataType::Utf8, false),
                Field::new("rank", DataType::Int32, false),
                Field::new("step", DataType::Int64, false),
                Field::new("ts", DataType::Float64, true),
                Field::new(PROOF_COLUMNS[0], DataType::FixedSizeBinary(32), true),
                Field::new(PROOF_COLUMNS[1], DataType::Int64, true),
                Field::new(PROOF_COLUMNS[2], DataType::Int64, true),
                Field::new(PROOF_COLUMNS[3], DataType::Int32, true),
                Field::new(PROOF_COLUMNS[4], DataType::Int32, true),
            ]));
            let source_id = hex(&sha256(run_id.as_bytes()));
            loop {
                if st.load(Ordering::SeqCst) && a.load(Ordering::SeqCst) >= s.load(Ordering::SeqCst) {
                    return;
                }
                let Ok(channel) = tonic::transport::Channel::from_shared(format!("http://127.0.0.1:{port}"))
                    .unwrap()
                    .connect()
                    .await
                else {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                };
                let mut client = FlightClient::new(channel);
                let (messages, outgoing) = tokio::sync::mpsc::unbounded_channel();
                let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run_id.into(), "rank=0".into()]);
                let opening: Vec<FlightData> = FlightDataEncoderBuilder::new()
                    .with_flight_descriptor(Some(descriptor))
                    .with_schema(schema.clone())
                    .build(futures::stream::empty())
                    .try_collect()
                    .await
                    .unwrap();
                for message in opening {
                    let _ = messages.send(Ok(message));
                }
                let Ok(mut acks) = client.do_put(tokio_stream::wrappers::UnboundedReceiverStream::new(outgoing)).await else {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                };
                // Sent again from the step after the last acknowledged.
                let mut next = a.load(Ordering::SeqCst) + 1;
                let mut tick = tokio::time::interval(Duration::from_millis(20));
                loop {
                    tokio::select! {
                        ack = acks.next() => match ack {
                            Some(Ok(result)) => {
                                let value: Value = serde_json::from_slice(&result.app_metadata).unwrap();
                                let offset = value["end_byte_offset"].as_i64().unwrap();
                                a.fetch_max(offset - 1, Ordering::SeqCst);
                            }
                            _ => break,
                        },
                        _ = tick.tick() => {
                            // Once stopped, only the steps sent and not acknowledged are sent again (a stream
                            // that ended before their acknowledgement came), as the sender sends from its offset.
                            if st.load(Ordering::SeqCst) {
                                if a.load(Ordering::SeqCst) >= s.load(Ordering::SeqCst) {
                                    return;
                                }
                                if next > s.load(Ordering::SeqCst) {
                                    continue;
                                }
                            }
                            let batch = RecordBatch::try_new(schema.clone(), vec![
                                Arc::new(Int32Array::from(vec![1])),
                                Arc::new(StringArray::from(vec![run_id])),
                                Arc::new(Int32Array::from(vec![0])),
                                Arc::new(Int64Array::from(vec![next])),
                                Arc::new(Float64Array::from(vec![next as f64])),
                                Arc::new(FixedSizeBinaryArray::try_from_iter([sha256(&next.to_le_bytes())].into_iter()).unwrap()),
                                Arc::new(Int64Array::from(vec![next])),
                                Arc::new(Int64Array::from(vec![next + 1])),
                                Arc::new(Int32Array::from(vec![0])),
                                Arc::new(Int32Array::from(vec![1])),
                            ]).unwrap();
                            let metadata = format!("{{\"schema_version\":3,\"run_id\":\"{run_id}\",\"rank\":0,\"min_step\":{next},\"max_step\":{next},\"start_byte_offset\":{next},\"end_byte_offset\":{},\"skipped\":[],\"source_id\":\"{source_id}\"}}", next + 1);
                            let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
                                .with_max_flight_data_size(usize::MAX)
                                .build(futures::stream::iter([Ok(batch)]))
                                .try_collect()
                                .await
                                .unwrap();
                            let mut gone = false;
                            for mut message in encoded.into_iter().skip(1) {
                                message.app_metadata = metadata.clone().into();
                                gone |= messages.send(Ok(message)).is_err();
                            }
                            if gone {
                                break;
                            }
                            s.fetch_max(next, Ordering::SeqCst);
                            next += 1;
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        });
    });
    FlightSender {
        acked,
        sent,
        stop,
        thread: Some(thread),
    }
}

impl FlightSender {
    /// Stops sending and waits until every step sent is acknowledged; the last step sent.
    fn finish(mut self, within: Duration) -> i64 {
        self.stop.store(true, Ordering::SeqCst);
        let deadline = std::time::Instant::now() + within;
        while self.acked.load(Ordering::SeqCst) < self.sent.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the sender's last steps were not acknowledged"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        self.thread.take().unwrap().join().unwrap();
        self.sent.load(Ordering::SeqCst)
    }
}

/// Every stored step of a run, of every part (the sender's rows have no attempt column).
fn stored_steps(store: &Path, run_id: &str) -> Vec<i64> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, found);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                found.push(path);
            }
        }
    }
    let mut parts = Vec::new();
    walk(&store.join("runs").join(run_id), &mut parts);
    let mut steps = Vec::new();
    for part in parts {
        let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&part).unwrap())
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let column = batch
                .column_by_name("step")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .clone();
            steps.extend((0..batch.num_rows()).map(|row| column.value(row)));
        }
    }
    steps.sort();
    steps
}

/// The steps the stand-in stored, by the step watermark as ingest keeps it (a step not above the highest stored
/// is dropped).
fn watermarked(sink: &StandIn) -> Vec<i64> {
    let mut stored = Vec::new();
    let mut high = -1;
    for step in sink.steps() {
        if step > high {
            stored.push(step);
            high = step;
        }
    }
    stored
}

/// Passes until the rank has read its end, or its offset is stored at `size` (a file with no end marker), three
/// passes in a row, or `within` has passed.
async fn drive_until<S: FolderSink, O: Offsets>(f: &mut Follower<S, O>, within: Duration, size: u64) {
    let deadline = std::time::Instant::now() + within;
    let mut quiet = 0;
    while std::time::Instant::now() < deadline && quiet < 3 {
        match f.pass().await {
            Ok(Step::Read(_)) => quiet = 0,
            Ok(Step::Ended) => quiet += 1,
            Ok(Step::CaughtUp) if f.stored_offset() == Some(size) => quiet += 1,
            _ => {
                quiet = 0;
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

// --- Round 7: the owner's decisions of Nov 29 on the start ---------------------------------------------------------

fn http_get(address: &str, path: &str) -> String {
    use std::io::{Read, Write};
    // A connect can find this machine's ephemeral ports spent for a moment (EADDRNOTAVAIL, seen once beside the
    // other tests of the file): tried again.
    let mut stream = (0..20)
        .find_map(|_| match std::net::TcpStream::connect(address) {
            Ok(stream) => Some(stream),
            Err(error) if error.kind() == std::io::ErrorKind::AddrNotAvailable => {
                std::thread::sleep(Duration::from_millis(250));
                None
            }
            Err(error) => panic!("{address}: {error}"),
        })
        .unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut answer = String::new();
    let _ = stream.read_to_string(&mut answer);
    answer
}

/// Whether Flight answers at `address`: a DoGet, which the server refuses as UNIMPLEMENTED (it takes DoPut only).
fn flight_answers(address: &str) -> bool {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let Ok(channel) = tonic::transport::Channel::from_shared(format!("http://{address}"))
            .unwrap()
            .connect()
            .await
        else {
            return false;
        };
        let mut client = arrow_flight::FlightClient::new(channel);
        match client.do_get(arrow_flight::Ticket::new("x")).await {
            Err(arrow_flight::error::FlightError::Tonic(status)) => status.code() == tonic::Code::Unimplemented,
            _ => false,
        }
    })
}

/// The address a line of a server's names after `prefix`.
fn address_after(said: &str, prefix: &str) -> String {
    said.lines()
        .find_map(|line| line.strip_prefix(prefix))
        .unwrap()
        .trim()
        .to_string()
}

// --- Round 8: the review of round 7 -----------------------------------------------------------------------------------

/// The tests that start a server on the default Flight port, 127.0.0.1:50051, or hold it, one at a time: within
/// this file and across copies of it run at once (a lock on a file of the target's temporary folder, held while the
/// returned file is open).
fn default_port() -> std::fs::File {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(Path::new(env!("CARGO_TARGET_TMPDIR")).join("fr2-default-port.lock"))
        .unwrap();
    file.lock().unwrap();
    file
}

/// Whether a connection to `address` is accepted now.
fn accepts(address: &str) -> bool {
    std::net::TcpStream::connect_timeout(&address.parse().unwrap(), Duration::from_millis(200)).is_ok()
}

// --- Round 12: the review of rounds 9 to 11 ---------------------------------------------------------------------------

/// A records file for rank 0 of fr-end, of `attempt`'s lines `steps` (the first padded to `pad` bytes), with its beat
/// file and, when `end`, its end marker, all of `attempt`; written by a rename over the path unless `in_place`.
fn session_file(path: &Path, attempt: i64, steps: std::ops::Range<i64>, pad: usize, end: bool, in_place: bool) {
    let mut text = String::new();
    for step in steps {
        if text.is_empty() && pad > 0 {
            text.push_str(&format!(
                "{{\"schema_version\":1,\"run_id\":\"fr-end\",\"rank\":0,\"attempt\":{attempt},\"step\":{step},\"ts\":1.5,\"pad\":\"{}\"}}\n",
                "x".repeat(pad)
            ));
        } else {
            text.push_str(&line_of("fr-end", 0, attempt, step));
        }
    }
    if in_place {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(path)
            .unwrap();
        file.write_all(text.as_bytes()).unwrap();
    } else {
        let scratch = path.with_extension("scratch");
        std::fs::write(&scratch, text).unwrap();
        std::fs::rename(&scratch, path).unwrap();
    }
    beat_file(path, attempt, 1, json!({}));
    let end_path = path.with_file_name("fr-end.rank0.end.json");
    if end {
        end_marker(path, "closed", size(path));
        let mut marker: Value = serde_json::from_slice(&std::fs::read(&end_path).unwrap()).unwrap();
        marker["attempt"] = json!(attempt);
        write_beside(&end_path, &marker.to_string());
    } else {
        let _ = std::fs::remove_file(&end_path);
    }
}

mod changing_files;
mod end_and_beats;
mod listing_and_budget;
mod names_and_default_store;
mod refused_lines;
mod start;
mod store_locks;
mod viewers;
mod waiting_ranks;
