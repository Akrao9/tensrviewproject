//! Following one rank's records file (sections 1.1, 1.4, 5, 6 and 10's F4): read from the saved offset, convert,
//! hand the rows on, and move the offset only once they are stored.
//!
//! **The rule F4 rests on.** A batch is sent with its position after it (`end_byte_offset`); ingest acknowledges
//! a position only once every row up to it is stored. The offset object is written from an acknowledgement and
//! from nothing else, with the file offset, identity and counts the reader had when it read the bytes that
//! position ends. After a stop the reader starts again at the saved offset; rows sent again are dropped by the
//! step and `seq` watermarks, which a restarted ingest reads back from the store.
//!
//! **No byte past the offset is taken before the bytes before it are known to be the ones read.** Each pass
//! opens the records file once, `fstat`s that handle, and reads the chunk through it, so a file replaced between
//! the look and the read is never read from the old offset. The file's identity at the offset (the SHA-256 of
//! its first `min(offset, 64 KiB)` bytes and of the 4 KiB before the offset, as the sender binds its own offset
//! file) is compared through the same handle at every pass where anything about the file changed (its size,
//! modification time, device or inode, or it vanished and came back) and every `verify_interval` (30 s)
//! otherwise; a file whose bytes there differ is read again from byte 0, on new rows. The cost: at most 68 KiB
//! read and two SHA-256s a rank at each such pass, so a file that grows at every poll of 1 s costs 68 KiB a
//! second (from the page cache, as a rule). A new session's attempt written over the old bytes changes the first
//! record, and so the head's hash: no record is parsed for its attempt.
//!
//! **Positions.** A rank's positions are the file's offsets plus a base that only grows, so a rank's rows are
//! never acknowledged backwards when its file is read again; an acknowledgement of a position from before then
//! moves no offset.
//!
//! **Lines.** A last line with no newline is never read; how far the bytes after the offset hold no newline is
//! kept, so a later look searches only bytes that came since, and a look with nothing new reads nothing. A line
//! longer than `max_line_bytes` (64 MiB, the network listener's message limit in `server.rs`, past which a
//! sender's batch of that one line could not be taken either) is never held in memory: its bytes are passed over
//! once its newline comes, it is left out and counted, and Progress says so while it is being written. A line
//! naming another rank than the file's is left out and counted before anything is sent (ingest refuses such a
//! row). A batch ingest refuses (a refusal that would be repeated) is halved to find the line: its first half of
//! lines is sent, then the half that holds the refused line, so a line is found in about log2 of the batch's lines
//! puts, with no flush of its own (a half taken is stored with the rest at its part). After a refusal only the rows
//! are made again: ingest keeps what they took, and its next acknowledgement covers it. Rows that cannot be opened
//! at all (`FolderSink::rows` refused: the run or the rank, never a line) are no refusal of a batch: nothing is
//! halved, and the rank is tried again after a pause.
//!
//! **Refused lines.** What tells a bad line from an ingest that refuses every row is an acceptance next to the
//! refusal in time, never a count. A line refused alone (put alone, refused) is judged in the same pass, back to
//! back: ingest is asked at once whether it takes rows now, by a row it holds put again (the last line it took of
//! this rank, or after a restart one of the two lines before this one: dropped by its watermark as stored once its
//! columns are checked, so it moves nothing), else by the lines after this one, put one at a time with this one and
//! those refused passed over. Taken, ingest takes rows: the lines passed over are bad lines, left out and counted
//! (stored at the next batch's acknowledgement, or at once when no line follows), and the lines after are sent one at
//! a time until one is taken, so a run of k bad lines costs about 2k puts after the log2 of the first. Not taken,
//! ingest refuses rows now: nothing is passed over, the rank waits on that one line, says so in Progress (the line's
//! byte), and puts it alone again after 1 s, doubling to 30 s, then asks again; a row of another rank taken
//! (`Shared::accepted`) between two of its refusals counts as ingest taking rows, and each try reaches as many lines
//! after it as the wait has seconds (at most 30). So a refusal of everything, however long, leaves nothing out and
//! costs 2 puts a try on a rank that holds a row (3 for one restarted with no row taken yet) and 1 + the reach on
//! one that holds none; a finished rank whose last line is refused leaves it out and reads its end once ingest is
//! seen to take a row, and otherwise waits and says so. One line can be left out wrongly when a refusal of
//! everything ends between its refusal and the next put. Each line left out costs one row in ingest's count of rows
//! not newer (the row put again). Ingest's refusals carry one status code for a row it cannot take and for a stream
//! it refuses (`InvalidArgument`), so the reader cannot tell them apart by the refusal itself.
//!
//! **What waits, and on what.** Reading bytes holds one of the reader's I/O threads ([`Shared::io`]), never a
//! conversion permit; converting holds a conversion permit ([`Shared::conversion`]), never an I/O thread; each
//! batch sent holds its bytes of the read-ahead budget over every rank ([`Shared::budget`]) until it is
//! acknowledged. Every wait on a thread or a permit is raced against the stop, so a stop returns whatever is hung:
//! a read abandoned at the stop keeps its thread until it ends, and its result is dropped, never sent. The end
//! marker, the stop notice and the beat file are read apart from the rows, on a look of their own that is never
//! awaited, so a FIFO or a hung file there never holds the rank's rows.
//!
//! **What is handed on, and when.** Rows at every pass that reads lines. The end, the beat, the liveness and the
//! line counts only when they differ from what was last handed on, so a rank whose files do not change makes no
//! call at all. The beat waits for the backlog to have been read once (a beat names its session's attempt, which
//! placed before the file's older attempts' rows would be placed ahead of them). A beat file the server cannot
//! read (`ingest::read_beat_file`: its marker, version, run, rank, or more than 64 KiB) is no beat file for
//! liveness, said with that reason, until one is read. The rows are closed once the folder says the rank ended and
//! everything is acknowledged, and opened again when the file grows past that end or is replaced.
//!
//! **Failures.** A panic inside a put is caught and said; a refusal, a busy ingest or a panic shows in Progress
//! while it lasts, and the rank is followed again after a pause that doubles up to 30 s.
//!
//! **Parked.** A follower made by [`crate::folder::run`] is woken by the folder's listing when its records file or a
//! file beside it changes, and otherwise does nothing at all: no file is opened, no call made and no timer set until
//! then, but for what it waits for itself (a batch not acknowledged, a look beside the file, a refusal being halved,
//! a failure to retry). The comparison of the bytes before the offset is so made only for a rank whose files change.

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Array, BooleanArray, Int32Array, Int64Array};
use arrow::record_batch::RecordBatch;
use futures::FutureExt;
use serde_json::{json, Value};
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};

use super::beside::{look, FolderEnd, Look, Small};
use super::names::{RecordsName, MANIFEST_SUFFIX};
use super::offset::{self, read_full, Fingerprint, Identity, Offsets, Resume, Saved, OFFSET_VERSION};
use super::sink::{FolderSink, RankKey, RankRows, SinkError};
use super::{is_racy, Progress, StampFn};
use crate::convert::{convert_chunk, Chunk, BATCH_SCHEMA_VERSION};

/// The end message's version on every batch of the folder's rows (section 9, Q15 a).
pub const END_VERSION: i64 = 1;
/// The largest manifest sent on a stream, as the sender's `manifest.MANIFEST_SEND_BYTES`.
pub const MANIFEST_SEND_BYTES: usize = 60_000;
/// The longest wait between two tries after a failure.
pub const MAX_BACKOFF: Duration = Duration::from_secs(30);
/// The most distinct lines a rank says on standard error; past them, nothing more of that rank is said there
/// (Progress still shows its state).
const MAX_SAID: usize = 32;
/// The first wait before a line refused alone, with ingest not seen to take rows, is tried again (doubled at each
/// try up to [`MAX_BACKOFF`]).
pub const FIRST_WAIT_ON_REFUSED: Duration = Duration::from_secs(1);
/// How far before a refused line the line before it is looked for, to be put again (see the module).
const PREVIOUS_LINE_LOOK: u64 = 1024 * 1024;
/// What a pass that was stopped returns.
pub const STOPPED: &str = "the reader is stopping";

/// How a rank's file is read.
#[derive(Clone, Debug)]
pub struct ReadConfig {
    /// The most lines a batch holds.
    pub batch_lines: usize,
    /// The most bytes of lines a batch holds, but for one line read whole past it. At most 256 MiB
    /// (`convert::convert_lines`).
    pub batch_bytes: usize,
    /// A line longer than this is passed over, left out and counted, and never held in memory.
    pub max_line_bytes: u64,
    /// The time between two looks once the file is read to its end.
    pub poll: Duration,
    /// How often a file that seems unchanged has its bytes before the offset compared all the same.
    pub verify_interval: Duration,
    /// What a file's `stat` gives the reader to compare (`folder::file_stamp`; a test gives whole seconds).
    pub stamp: StampFn,
}

/// What every follower of a folder shares.
#[derive(Clone, Debug)]
pub struct Shared {
    /// Conversions side by side: half the cores (section 8).
    pub conversion: Arc<Semaphore>,
    /// Bytes read and not yet acknowledged, over every rank (fair: first come, first served).
    pub budget: Arc<Semaphore>,
    pub budget_bytes: usize,
    /// Blocking file operations in flight, over every rank: the most threads the reader can hold of tokio's
    /// blocking pool, however many reads hang.
    pub io: Arc<Semaphore>,
    /// Puts holding a row that ingest took, over every rank: proof that ingest takes rows (see the module).
    pub accepted: Arc<AtomicU64>,
}

impl Shared {
    pub fn new(workers: usize, budget_bytes: usize, io_threads: usize) -> Self {
        let budget_bytes = budget_bytes.clamp(1, u32::MAX as usize);
        Self {
            conversion: Arc::new(Semaphore::new(workers.max(1))),
            budget: Arc::new(Semaphore::new(budget_bytes)),
            budget_bytes,
            io: Arc::new(Semaphore::new(io_threads.max(1))),
            accepted: Arc::new(AtomicU64::new(0)),
        }
    }
}

/// What one pass did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Bytes read and sent; more may be there.
    Read(u64),
    /// Every complete line is sent; nothing more to read now.
    CaughtUp,
    /// The budget of bytes read and not acknowledged is spent: waiting for acknowledgements.
    Waiting,
    /// The folder says the rank ended; its rows are closed.
    Ended,
    /// The file is not there, or not a regular file.
    Vanished,
}

struct Pending {
    position: u64,
    epoch: u64,
    offset: u64,
    identity: Identity,
    skipped: u64,
    left_out: u64,
    _budget: Option<OwnedSemaphorePermit>,
}

/// A line refused alone that cannot yet be told from a refusal of every row: tried again at `due`.
#[derive(Clone, Copy, Debug)]
struct Waiting {
    start: u64,
    end: u64,
    due: Instant,
    wait: Duration,
    /// `Shared::accepted` at its last refusal: a row of another rank taken since then, and it refused again, is
    /// ingest taking rows.
    mark: u64,
}

/// What the records file's handle says at a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileSig {
    len: u64,
    modified: Option<std::time::SystemTime>,
    changed: Option<std::time::SystemTime>,
    id: Option<(u64, u64)>,
}

/// What one read of the records file found.
enum Read {
    /// Bytes from the offset holding at least one complete line.
    Lines(Vec<u8>),
    /// No newline from the offset to the end: searched to this offset.
    NoNewline(u64),
    /// A line longer than `max_line_bytes`, passed over: its end (after the newline), and the fingerprint fed with
    /// its bytes.
    Oversize(u64, Fingerprint),
}

/// One rank's records file, followed.
pub struct Follower<S: FolderSink, O: Offsets> {
    pub key: RankKey,
    name: RecordsName,
    folder: PathBuf,
    path: PathBuf,
    sink: Arc<S>,
    offsets: Arc<O>,
    shared: Shared,
    config: ReadConfig,
    progress: Progress,
    /// Why liveness cannot be judged on this folder, when it cannot (its filesystem's type).
    folder_not_checked: Option<String>,
    stop: watch::Receiver<bool>,
    _stop_sender: Option<watch::Sender<bool>>,
    started: bool,
    rows: Option<S::Rows>,
    rows_fresh: bool,
    epoch: u64,
    base: u64,
    read_to: u64,
    sent_position: u64,
    fingerprint: Fingerprint,
    skipped: u64,
    left_out: u64,
    pending: VecDeque<Pending>,
    /// The offset object last written or read, with the epoch it is of.
    stored: Option<(u64, Saved)>,
    sig: Option<FileSig>,
    verified_at: Instant,
    /// Bytes from `read_to` to here are known to hold no newline.
    no_newline_until: u64,
    /// A stretch of bytes known to hold a line ingest refuses, halved when the offset reaches it.
    suspect: Option<(u64, u64)>,
    /// The last line of the last put holding a row that ingest took, `[start, end)`: a row it holds, put again to
    /// learn whether it takes rows now.
    last_taken: Option<(u64, u64)>,
    /// After a line left out as refused, the next lines are sent one at a time until one is taken.
    probe_one: bool,
    /// A line refused alone, waited on (see the module's "Refused lines").
    waiting: Option<Waiting>,
    /// A line was passed over since the last batch was put: its offset is stored at the next catch-up.
    passed_unstored: bool,
    ended: Option<u64>,
    caught_up_once: bool,
    looking: Option<tokio::task::JoinHandle<Look>>,
    looked_at: Option<Instant>,
    last_look: Option<Look>,
    said_end: Option<Option<(Value, Option<i64>)>>,
    said_beat: Option<Vec<u8>>,
    said_liveness: Option<Option<String>>,
    said_lines: Option<(u64, u64)>,
    vanished: bool,
    said: HashSet<String>,
    changes: Option<watch::Receiver<u64>>,
}

/// Resolves once `stop` is set; never when it cannot be (its sender gone without setting it).
async fn stopped(stop: &mut watch::Receiver<bool>) {
    loop {
        if *stop.borrow() {
            return;
        }
        if stop.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

/// A blocking file operation on one of `io`'s threads, raced against `stop`: at the stop it returns at once, and
/// the operation, if it is running, keeps its thread until it ends and its result is dropped.
async fn blocking<T: Send + 'static>(
    mut stop: watch::Receiver<bool>,
    io: Arc<Semaphore>,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    let permit = tokio::select! {
        permit = io.acquire_owned() => permit.map_err(|error| error.to_string())?,
        _ = stopped(&mut stop) => return Err(STOPPED.to_string()),
    };
    let handle = tokio::task::spawn_blocking(move || {
        let out = work();
        drop(permit);
        out
    });
    tokio::select! {
        done = handle => done.map_err(|error| error.to_string()),
        _ = stopped(&mut stop) => Err(STOPPED.to_string()),
    }
}

#[cfg(unix)]
fn file_id(metadata: &std::fs::Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Some((metadata.dev(), metadata.ino()))
}

#[cfg(not(unix))]
fn file_id(_metadata: &std::fs::Metadata) -> Option<(u64, u64)> {
    None
}

/// Opens the records file for this pass: `O_NONBLOCK`, and a regular file by its handle's `fstat`, or why not.
fn open_records(path: &std::path::Path, stamp: StampFn) -> Result<(std::fs::File, FileSig), String> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    if let Ok(found) = std::fs::symlink_metadata(path) {
        if !found.is_file() && !found.file_type().is_symlink() {
            return Err("it is not a regular file".to_string());
        }
    }
    let file = options.open(path).map_err(|error| error.to_string())?;
    let found = file.metadata().map_err(|error| error.to_string())?;
    if !found.is_file() {
        return Err("it is not a regular file".to_string());
    }
    let stamped = stamp(&found);
    let sig = FileSig {
        len: stamped.len,
        modified: stamped.modified,
        changed: stamped.changed,
        id: file_id(&found),
    };
    Ok((file, sig))
}

/// The first newline at or after `from` and before `to`, read through `file` a block at a time and nothing kept.
fn find_newline(file: &mut std::fs::File, from: u64, to: u64) -> std::io::Result<Option<u64>> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(from))?;
    let mut block = vec![0u8; 1024 * 1024];
    let mut at = from;
    while at < to {
        let want = ((to - at) as usize).min(block.len());
        let got = read_full(file, &mut block[..want])?;
        if got == 0 {
            break;
        }
        if let Some(found) = block[..got].iter().position(|byte| *byte == b'\n') {
            return Ok(Some(at + found as u64));
        }
        at += got as u64;
    }
    Ok(None)
}

/// Reads the bytes `[from, to)` through `file`.
fn read_range(file: &mut std::fs::File, from: u64, to: u64) -> std::io::Result<Vec<u8>> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(from))?;
    let mut data = vec![0u8; (to - from) as usize];
    let got = read_full(file, &mut data)?;
    data.truncate(got);
    Ok(data)
}

/// For a line refused alone, `[start, end)`: its bytes; lines ingest holds, to put again (the last one taken, or
/// else the two lines before it, nearest first, found in the [`PREVIOUS_LINE_LOOK`] bytes before it); and up to
/// `reach` lines after it, each complete before `size` and no longer than `max_line`.
type WitnessLines = (Vec<u8>, Vec<Vec<u8>>, Vec<Vec<u8>>);

fn witness_lines(
    file: &mut std::fs::File,
    start: u64,
    end: u64,
    size: u64,
    taken: Option<(u64, u64)>,
    max_line: u64,
    reach: usize,
) -> std::io::Result<WitnessLines> {
    let line = read_range(file, start, end)?;
    let mut held = Vec::new();
    match taken {
        Some((from, to)) => held.push(read_range(file, from, to)?),
        None if start > 0 => {
            let from = start.saturating_sub(PREVIOUS_LINE_LOOK);
            let data = read_range(file, from, start)?;
            let mut stop = data.len();
            while held.len() < 2 && stop > 0 {
                let body = &data[..stop - 1];
                match body.iter().rposition(|byte| *byte == b'\n') {
                    Some(at) => {
                        held.push(data[at + 1..stop].to_vec());
                        stop = at + 1;
                    }
                    None if from == 0 => {
                        held.push(data[..stop].to_vec());
                        stop = 0;
                    }
                    None => stop = 0,
                }
            }
        }
        None => {}
    }
    let mut next = Vec::new();
    let mut at = end;
    while next.len() < reach {
        match find_newline(file, at, size.min(at + max_line + 1))? {
            Some(newline) => {
                next.push(read_range(file, at, newline + 1)?);
                at = newline + 1;
            }
            None => break,
        }
    }
    Ok((line, held, next))
}

/// Feeds `[from, to)` of `file` to `fingerprint`, a block at a time, nothing kept.
fn feed_range(file: &mut std::fs::File, from: u64, to: u64, fingerprint: &mut Fingerprint) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(from))?;
    let mut block = vec![0u8; 1024 * 1024];
    let mut at = from;
    while at < to {
        let want = ((to - at) as usize).min(block.len());
        let got = read_full(file, &mut block[..want])?;
        if got == 0 {
            break;
        }
        fingerprint.feed(&block[..got]);
        at += got as u64;
    }
    Ok(())
}

/// One read through the pass's handle (see the module's "Lines").
#[allow(clippy::too_many_arguments)]
fn read_from(
    file: &mut std::fs::File,
    offset: u64,
    size: u64,
    no_newline_until: u64,
    batch_bytes: u64,
    max_line: u64,
    mut fingerprint: Fingerprint,
) -> std::io::Result<Read> {
    let window_end = size.min(offset + batch_bytes);
    let mut search = no_newline_until.max(offset);
    if search < window_end {
        if find_newline(file, search, window_end)?.is_some() {
            return Ok(Read::Lines(read_range(file, offset, window_end)?));
        }
        search = window_end;
    }
    // No newline in the window: a line longer than a batch, or a last line not ended yet.
    match find_newline(file, search, size)? {
        None => Ok(Read::NoNewline(size.max(search))),
        Some(at) if at + 1 - offset <= max_line => Ok(Read::Lines(read_range(file, offset, at + 1)?)),
        Some(at) => {
            feed_range(file, offset, at + 1, &mut fingerprint)?;
            Ok(Read::Oversize(at + 1, fingerprint))
        }
    }
}

/// The run manifest `<run_id>.run.json` of the folder, as the sender sends it on rank 0's streams
/// (`manifest.manifest_to_send`): whole when small enough, else without its `config`, else none.
pub fn manifest_to_send(folder: &std::path::Path, run_id: &str) -> Option<Value> {
    let path = folder.join(format!("{run_id}{MANIFEST_SUFFIX}"));
    let found = std::fs::metadata(&path).ok()?;
    if !found.is_file() || found.len() > 16 * 1024 * 1024 {
        return None;
    }
    let super::beside::Small::Bytes(bytes) = read_manifest(&path) else {
        return None;
    };
    let Value::Object(whole) = serde_json::from_slice(&bytes).ok()? else {
        return None;
    };
    let size =
        |document: &serde_json::Map<String, Value>| serde_json::to_vec(document).map_or(usize::MAX, |text| text.len());
    if size(&whole) <= MANIFEST_SEND_BYTES {
        return Some(Value::Object(whole));
    }
    let mut without = whole;
    without.insert("config".into(), json!({}));
    without.insert("config_left_out".into(), json!(true));
    (size(&without) <= MANIFEST_SEND_BYTES).then_some(Value::Object(without))
}

fn read_manifest(path: &std::path::Path) -> Small {
    match std::fs::read(path) {
        Ok(bytes) => Small::Bytes(bytes),
        Err(error) => Small::Unreadable(error.to_string()),
    }
}

/// The rows of `batch` whose `rank` is `rank`, and how many others there were.
fn rows_of_rank(batch: RecordBatch, rank: i32) -> (RecordBatch, u64) {
    let Some(ranks) = batch
        .column_by_name("rank")
        .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
    else {
        return (batch, 0);
    };
    let keep: BooleanArray = (0..ranks.len())
        .map(|row| Some(ranks.is_null(row) || ranks.value(row) == rank))
        .collect();
    let others = keep.iter().filter(|kept| *kept == Some(false)).count() as u64;
    if others == 0 {
        return (batch, 0);
    }
    match arrow::compute::filter_record_batch(&batch, &keep) {
        Ok(kept) => (kept, others),
        Err(_) => (batch, 0),
    }
}

/// The training steps of a batch (rows whose `seq` is null), for its metadata's `min_step` and `max_step`.
fn training_steps(batch: &RecordBatch) -> Vec<i64> {
    let Some(steps) = batch
        .column_by_name("step")
        .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
    else {
        return Vec::new();
    };
    let seq = batch.column_by_name("seq");
    (0..steps.len())
        .filter(|row| seq.is_none_or(|seq| seq.is_null(*row)) && !steps.is_null(*row))
        .map(|row| steps.value(row))
        .collect()
}

impl<S: FolderSink, O: Offsets> Follower<S, O> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        key: RankKey,
        name: RecordsName,
        folder: PathBuf,
        sink: Arc<S>,
        offsets: Arc<O>,
        shared: Shared,
        config: ReadConfig,
        progress: Progress,
        folder_not_checked: Option<String>,
    ) -> Self {
        let (sender, stop) = watch::channel(false);
        Self {
            key,
            path: folder.join(&name.file),
            name,
            folder,
            sink,
            offsets,
            shared,
            config,
            progress,
            folder_not_checked,
            stop,
            _stop_sender: Some(sender),
            started: false,
            rows: None,
            rows_fresh: false,
            epoch: 0,
            base: 0,
            read_to: 0,
            sent_position: 0,
            fingerprint: Fingerprint::default(),
            skipped: 0,
            left_out: 0,
            pending: VecDeque::new(),
            stored: None,
            sig: None,
            verified_at: Instant::now(),
            no_newline_until: 0,
            suspect: None,
            last_taken: None,
            probe_one: false,
            waiting: None,
            passed_unstored: false,
            ended: None,
            caught_up_once: false,
            looking: None,
            looked_at: None,
            last_look: None,
            said_end: None,
            said_beat: None,
            said_liveness: None,
            said_lines: None,
            vanished: false,
            said: HashSet::new(),
            changes: None,
        }
    }

    /// The follower stops at `stop` (in place of a stop of its own that never comes).
    pub fn with_stop(mut self, stop: watch::Receiver<bool>) -> Self {
        self.stop = stop;
        self._stop_sender = None;
        self
    }

    /// The records file's name.
    pub fn file_name(&self) -> &str {
        &self.name.file
    }

    /// The bytes of the file read so far.
    pub fn read_to(&self) -> u64 {
        self.read_to
    }

    /// The offset last stored, of the file as it is read now.
    pub fn stored_offset(&self) -> Option<u64> {
        self.stored
            .as_ref()
            .filter(|(epoch, _)| *epoch == self.epoch)
            .map(|(_, saved)| saved.offset)
    }

    /// Whether rows are open.
    pub fn has_stream(&self) -> bool {
        self.rows.is_some()
    }

    /// The open rows, given up (at shutdown, kept until ingest has stopped).
    pub fn into_stream(self) -> Option<S::Rows> {
        self.rows
    }

    fn say(&mut self, kind: &str, line: String) {
        if self.said.len() < MAX_SAID && self.said.insert(kind.to_string()) {
            eprintln!("tensorquill-server: {}: {line}", self.name.file);
        }
    }

    fn position(&self, offset: u64) -> u64 {
        self.base + offset
    }

    fn note(&self, problem: Option<String>) {
        self.progress
            .rank(&self.key, &self.name.file, |rank| rank.problem = problem);
    }

    /// A blocking file operation on one of the reader's I/O threads, raced against the stop.
    fn blocking<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> impl std::future::Future<Output = Result<T, String>> + Send + 'static {
        blocking(self.stop.clone(), self.shared.io.clone(), work)
    }

    /// Reads the saved offset (or keeps the one last stored) and where to read from.
    async fn start(&mut self) -> Result<(), String> {
        let saved = match &self.stored {
            Some((_, saved)) => Some(saved.clone()),
            None => match self.offsets.read(&self.name.file).await {
                Ok(saved) => saved,
                Err(error) => {
                    self.say(
                        "offset-read",
                        format!("its saved offset cannot be read ({error}); read from its start"),
                    );
                    None
                }
            },
        };
        let (path, stamp) = (self.path.clone(), self.config.stamp);
        let resume = self
            .blocking(move || match open_records(&path, stamp) {
                Ok((mut file, _)) => offset::resume_on(&mut file, saved.as_ref()),
                Err(_) => Resume::start(),
            })
            .await?;
        if let Some(why) = &resume.not_taken {
            self.say("resume", format!("read again from its start: {why}"));
        }
        self.read_to = resume.offset;
        self.no_newline_until = resume.offset;
        self.fingerprint = resume.fingerprint;
        self.skipped = resume.lines_skipped;
        self.left_out = resume.lines_left_out;
        let identity = self.fingerprint.identity();
        self.stored = (resume.offset > 0 || self.stored.is_some()).then(|| {
            (
                self.epoch,
                Saved {
                    version: OFFSET_VERSION,
                    records_file: self.name.file.clone(),
                    offset: resume.offset,
                    head: identity.head,
                    tail: identity.tail,
                    lines_skipped: self.skipped,
                    lines_left_out: self.left_out,
                },
            )
        });
        self.forget_refused();
        self.started = true;
        self.progress.rank(&self.key, &self.name.file, |rank| {
            rank.bytes_read = resume.offset;
            rank.bytes_stored = resume.offset;
            rank.lines_skipped = resume.lines_skipped;
            rank.lines_left_out = resume.lines_left_out;
        });
        // The counts kept across a restart (Q13 a) are said at once, not only at the next line counted.
        if resume.lines_skipped > 0 || resume.lines_left_out > 0 {
            self.say_lines(resume.lines_skipped, resume.lines_left_out).await;
        }
        Ok(())
    }

    async fn say_lines(&mut self, skipped: u64, left_out: u64) {
        if self.said_lines != Some((skipped, left_out)) {
            self.sink.lines_counted(&self.key, skipped, left_out).await;
            self.said_lines = Some((skipped, left_out));
        }
    }

    /// Reads the file again from byte 0, on new rows (see the module).
    async fn read_again(&mut self, why: &str) {
        self.say(&format!("again-{why}"), format!("read again from its start: {why}"));
        if let Some(rows) = self.rows.take() {
            let _ = rows.close().await;
        }
        self.pending.clear();
        self.epoch += 1;
        self.base = self.sent_position + 1;
        self.read_to = 0;
        self.no_newline_until = 0;
        self.suspect = None;
        self.forget_refused();
        self.fingerprint = Fingerprint::default();
        self.skipped = 0;
        self.left_out = 0;
        self.ended = None;
        self.progress.rank(&self.key, &self.name.file, |rank| {
            rank.bytes_read = 0;
            rank.bytes_stored = 0;
            rank.ended = None;
        });
    }

    /// What the reader knew of refusals, forgotten when it reads again from the offset stored.
    fn forget_refused(&mut self) {
        self.last_taken = None;
        self.probe_one = false;
        self.waiting = None;
        self.passed_unstored = false;
    }

    /// After rows that failed: what was sent and not stored is sent again from the offset last stored, on new
    /// rows.
    fn rows_failed(&mut self, why: &str) {
        self.say(
            &format!("rows-{why}"),
            format!("its rows failed ({why}); sent again from the offset stored"),
        );
        self.rows = None;
        self.pending.clear();
        self.epoch += 1;
        self.base = self.sent_position + 1;
        if let Some((epoch, _)) = &mut self.stored {
            *epoch = self.epoch;
        }
        self.started = false;
    }

    async fn ensure_rows(&mut self) -> Result<(), SinkError> {
        if self.rows.is_none() {
            self.rows = Some(self.sink.rows(&self.key).await?);
            self.rows_fresh = true;
        }
        Ok(())
    }

    fn metadata(&self, start: u64, end: u64, steps: &[i64]) -> Value {
        json!({
            "schema_version": BATCH_SCHEMA_VERSION,
            "run_id": self.key.run_id,
            "rank": self.key.rank,
            "min_step": steps.iter().min(),
            "max_step": steps.iter().max(),
            "end_byte_offset": self.position(end),
            "start_byte_offset": self.position(start),
            "end_version": END_VERSION,
        })
    }

    /// Its bytes of the read-ahead budget, waiting while it is spent (and storing what this rank holds first).
    async fn budget(&mut self, bytes: usize) -> Result<OwnedSemaphorePermit, String> {
        let want = bytes.clamp(1, self.shared.budget_bytes) as u32;
        if let Ok(permit) = self.shared.budget.clone().try_acquire_many_owned(want) {
            return Ok(permit);
        }
        if let Some(rows) = self.rows.as_mut() {
            match rows.flush().await {
                Ok(Some(position)) => self.take_ack(position).await,
                Ok(None) => {}
                Err(error) => {
                    self.rows_failed(&error.to_string());
                    return Err(error.to_string());
                }
            }
        }
        let mut stop = self.stop.clone();
        tokio::select! {
            permit = self.shared.budget.clone().acquire_many_owned(want) => permit.map_err(|error| error.to_string()),
            _ = stopped(&mut stop) => Err(STOPPED.to_string()),
        }
    }

    /// Puts one batch, a panic in the sink caught; on an error the rows are given up.
    async fn put(&mut self, batch: RecordBatch, mut metadata: Value) -> Result<(), SinkError> {
        if let Err(error) = self.ensure_rows().await {
            // Rows that cannot be opened are refused for the run or the rank, never for a line: nothing is halved.
            return Err(match error {
                SinkError::Refused(why) => SinkError::Busy(format!("its rows cannot be opened ({why})")),
                other => other,
            });
        }
        let with_rows = batch.num_rows() > 0;
        if std::mem::take(&mut self.rows_fresh) && self.key.rank == 0 {
            let (folder, run_id) = (self.folder.clone(), self.key.run_id.clone());
            if let Ok(Some(manifest)) = self.blocking(move || manifest_to_send(&folder, &run_id)).await {
                metadata["run_manifest"] = manifest;
            }
        }
        let rows = self.rows.as_mut().expect("opened above");
        let put = std::panic::AssertUnwindSafe(rows.put(batch, metadata))
            .catch_unwind()
            .await;
        let result = match put {
            Ok(result) => result,
            Err(panic) => {
                let what = panic
                    .downcast_ref::<&str>()
                    .map(|text| text.to_string())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                Err(SinkError::Failed(format!("the put panicked: {what}")))
            }
        };
        match &result {
            // A refusal is of this batch alone: ingest keeps what these rows took before it, and acknowledges it on
            // the next rows' first part (an acknowledgement covers every row held for the rank), so only the rows
            // are made again; nothing is read again.
            Err(SinkError::Refused(_)) => self.rows = None,
            Err(error) => self.rows_failed(&error.to_string()),
            Ok(()) if with_rows => {
                self.shared.accepted.fetch_add(1, Ordering::SeqCst);
            }
            Ok(()) => {}
        }
        result
    }

    fn push_pending(&mut self, position: u64, budget: Option<OwnedSemaphorePermit>) {
        self.sent_position = self.sent_position.max(position);
        self.passed_unstored = false;
        self.pending.push_back(Pending {
            position,
            epoch: self.epoch,
            offset: self.read_to,
            identity: self.fingerprint.identity(),
            skipped: self.skipped,
            left_out: self.left_out,
            _budget: budget,
        });
    }

    /// An acknowledgement: the offset of the last batch it covers is stored, when it is of the file as it is read
    /// now.
    pub async fn take_ack(&mut self, position: u64) {
        let mut last = None;
        while self.pending.front().is_some_and(|pending| pending.position <= position) {
            last = self.pending.pop_front();
        }
        let Some(done) = last.filter(|done| done.epoch == self.epoch) else {
            return;
        };
        let saved = Saved {
            version: OFFSET_VERSION,
            records_file: self.name.file.clone(),
            offset: done.offset,
            head: done.identity.head,
            tail: done.identity.tail,
            lines_skipped: done.skipped,
            lines_left_out: done.left_out,
        };
        if self
            .stored
            .as_ref()
            .is_some_and(|(epoch, old)| *epoch == self.epoch && *old == saved)
        {
            return;
        }
        if let Err(error) = self.offsets.write(&saved).await {
            // The offset stays where it was stored last: more is read again after a restart, nothing lost.
            self.say(
                "offset-write",
                format!("its offset cannot be saved ({error}); a restart reads more again"),
            );
        }
        self.say_lines(saved.lines_skipped, saved.lines_left_out).await;
        self.progress.rank(&self.key, &self.name.file, |rank| {
            rank.bytes_stored = saved.offset;
            rank.lines_skipped = saved.lines_skipped;
            rank.lines_left_out = saved.lines_left_out;
        });
        self.stored = Some((self.epoch, saved));
    }

    /// Takes the acknowledgement already there, without waiting.
    pub async fn take_acks(&mut self) {
        let Some(rows) = self.rows.as_mut() else { return };
        match rows.acknowledged() {
            Ok(Some(position)) => self.take_ack(position).await,
            Ok(None) => {}
            Err(error) => self.rows_failed(&error.to_string()),
        }
    }

    /// Waits for acknowledgements until everything sent is acknowledged or `within` has passed.
    pub async fn settle(&mut self, within: Duration) {
        let deadline = Instant::now() + within;
        loop {
            self.take_acks().await;
            if self.pending.is_empty() || self.rows.is_none() || Instant::now() >= deadline {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// The look beside the records file: the finished one taken, a new one started when due. Never waits on it.
    fn harvest_look(&mut self) {
        if self.looking.as_ref().is_some_and(|job| job.is_finished()) {
            if let Some(Ok(found)) = self.looking.take().and_then(|job| job.now_or_never()) {
                self.last_look = Some(found);
            }
        }
        let due = self.looked_at.is_none_or(|at| at.elapsed() >= self.config.poll);
        if self.looking.is_none() && due {
            if let Ok(permit) = self.shared.io.clone().try_acquire_owned() {
                let (folder, name) = (self.folder.clone(), self.name.clone());
                self.looking = Some(tokio::task::spawn_blocking(move || {
                    let found = look(&folder, &name);
                    drop(permit);
                    found
                }));
                self.looked_at = Some(Instant::now());
            }
        }
    }

    /// Waits for the look beside the records file in flight, then makes one more (for tests, and for a caller that
    /// wants the files beside the records file read now).
    pub async fn look_now(&mut self) {
        if let Some(job) = self.looking.take() {
            if let Ok(found) = job.await {
                self.last_look = Some(found);
            }
        }
        let (folder, name) = (self.folder.clone(), self.name.clone());
        if let Ok(found) = self.blocking(move || look(&folder, &name)).await {
            self.last_look = Some(found);
            self.looked_at = Some(Instant::now());
        }
    }

    /// The liveness and the beat the last look gives, handed on when they changed.
    async fn hand_on_beat(&mut self) {
        let Some(found) = self.last_look.clone() else { return };
        let accepted = match &found.beat {
            Small::Bytes(bytes) => crate::ingest::read_beat_file(bytes, &self.key.run_id, self.key.rank).is_some(),
            _ => false,
        };
        let not_checked = match (&self.folder_not_checked, &found.beat) {
            (Some(why), _) => Some(why.clone()),
            (None, Small::Absent) => Some("no beat file beside the records file".to_string()),
            (None, Small::NotRegular(what)) => Some(format!("the beat file is {what}, not a regular file")),
            (None, _) if !accepted => {
                Some("the beat file is not one this server reads (its marker, version, run, rank or size)".to_string())
            }
            (None, _) => None,
        };
        if self.said_liveness.as_ref() != Some(&not_checked) {
            self.sink.liveness(&self.key, not_checked.as_deref()).await;
            self.progress
                .rank(&self.key, &self.name.file, |rank| rank.liveness = not_checked.clone());
            self.said_liveness = Some(not_checked.clone());
        }
        let (true, None, Small::Bytes(bytes)) = (self.caught_up_once, &not_checked, &found.beat) else {
            return;
        };
        if self.said_beat.as_ref() == Some(bytes) {
            return;
        }
        match self.sink.beat(&self.key, bytes).await {
            Ok(_) => self.said_beat = Some(bytes.clone()),
            Err(error) => self.say("beat", format!("a beat could not be handed on ({error})")),
        }
    }

    /// The end the folder says (or none), handed on when it changed.
    async fn say_end(&mut self, end: Option<&FolderEnd>) {
        let now = end.map(|end| (end.end.clone(), end.attempt));
        if self.said_end.as_ref() == Some(&now) {
            return;
        }
        // Nothing said yet and nothing to say: the sink starts from no end.
        if self.said_end.is_none() && now.is_none() {
            self.said_end = Some(None);
            return;
        }
        let (value, attempt) = (end.map(|end| &end.end), end.and_then(|end| end.attempt));
        match self.sink.end(&self.key, value, attempt).await {
            Ok(_) => self.said_end = Some(now),
            Err(error) => self.say("end", format!("its end could not be handed on ({error})")),
        }
    }

    /// One look at the file: at most one batch read and sent, or the end read, or the beat looked at.
    pub async fn pass(&mut self) -> Result<Step, String> {
        if *self.stop.borrow() {
            return Err(STOPPED.to_string());
        }
        if !self.started {
            self.start().await?;
        }
        self.take_acks().await;
        if !self.started {
            return Err("its rows failed".to_string());
        }
        self.harvest_look();
        // The records file, opened once for this pass: every read below is through this handle.
        let (path, stamp) = (self.path.clone(), self.config.stamp);
        let opened = self.blocking(move || open_records(&path, stamp)).await?;
        let (file, sig) = match opened {
            Ok(opened) => opened,
            Err(why) => {
                if !self.vanished {
                    self.vanished = true;
                    self.say(
                        &format!("vanished-{}", self.epoch),
                        format!("cannot be read ({why}); looked for again"),
                    );
                }
                self.progress
                    .rank(&self.key, &self.name.file, |rank| rank.present = false);
                return Ok(Step::Vanished);
            }
        };
        let came_back = std::mem::take(&mut self.vanished);
        self.progress.rank(&self.key, &self.name.file, |rank| {
            rank.present = true;
            rank.bytes_present = sig.len;
        });
        let changed = self.sig != Some(sig) || came_back;
        let verify_due = self.verified_at.elapsed() >= self.config.verify_interval;
        // A stamp too young to be trusted (git's racy rule): the file may have changed within its time's step.
        let now = std::time::SystemTime::now();
        let racy = is_racy(sig.modified, now) || is_racy(sig.changed, now);
        let mut file = Some(file);
        if self.read_to > 0 && (changed || verify_due || racy) {
            let (mut handle, offset) = (file.take().expect("opened"), self.read_to);
            let (now, handle) = self
                .blocking(move || (offset::fingerprint_of(&mut handle, offset), handle))
                .await?;
            file = Some(handle);
            self.verified_at = Instant::now();
            let same = matches!(&now, Ok(Some(found)) if found.identity() == self.fingerprint.identity());
            if !same {
                let why = if sig.len < self.read_to {
                    "it is shorter than what was read"
                } else {
                    "its bytes before the offset are not the ones read"
                };
                self.read_again(why).await;
            }
        }
        self.sig = Some(sig);
        let file = file.expect("kept");
        if let Some(at) = self.ended {
            let still = self
                .last_look
                .as_ref()
                .is_some_and(|found| found.size == Some(at) && found.end.is_some());
            if sig.len == at && still {
                self.hand_on_beat().await;
                return Ok(Step::Ended);
            }
            let gone = self
                .last_look
                .as_ref()
                .is_some_and(|found| found.size == Some(at) && found.end.is_none());
            if sig.len != at || gone {
                // Grown past its end, or its end is gone: a new session writes it, and it is followed again.
                self.ended = None;
                self.progress.rank(&self.key, &self.name.file, |rank| rank.ended = None);
                self.say_end(None).await;
            } else {
                return Ok(Step::Ended);
            }
        }
        if !self.caught_up_once {
            // Whether liveness is judged is said while the backlog is read too.
            self.hand_on_beat().await;
        }
        if let Some(waiting) = self.waiting {
            if Instant::now() < waiting.due {
                self.note_waiting(&waiting);
                self.hand_on_beat().await;
                return Ok(Step::CaughtUp);
            }
            return self
                .judge_refused(file, sig.len, waiting.start, waiting.end, true)
                .await;
        }
        if sig.len > self.read_to.max(self.no_newline_until) {
            return self.read_and_send(file, sig).await;
        }
        let first = !std::mem::replace(&mut self.caught_up_once, true);
        self.progress
            .rank(&self.key, &self.name.file, |rank| rank.caught_up = true);
        if first {
            self.looked_at = None;
            self.harvest_look();
        }
        // Every complete line is sent: the end, when the folder says one at this size.
        let end = self
            .last_look
            .as_ref()
            .filter(|found| found.size == Some(sig.len))
            .and_then(|found| found.end.clone());
        drop(file);
        if self.passed_unstored {
            // A line left out as refused, with no line after it yet: its offset and count are stored now.
            self.store_here().await?;
        }
        match end {
            Some(end) => return self.end(end, sig.len).await,
            None if self.last_look.as_ref().is_some_and(|found| found.size == Some(sig.len)) => {
                self.say_end(None).await
            }
            None => {}
        }
        self.hand_on_beat().await;
        Ok(Step::CaughtUp)
    }

    /// Converts `data`, at most `lines` lines, on a conversion permit (never an I/O thread), raced against the stop.
    async fn convert(&mut self, data: Vec<u8>, lines: usize) -> Result<(Chunk, Vec<u8>), String> {
        let mut stop = self.stop.clone();
        let permit = tokio::select! {
            permit = self.shared.conversion.clone().acquire_owned() => permit.map_err(|error| error.to_string())?,
            _ = stopped(&mut stop) => return Err(STOPPED.to_string()),
        };
        let (run_id, max_bytes) = (self.key.run_id.clone(), self.config.batch_bytes.max(data.len()));
        let converted = tokio::spawn(async move {
            let done = tokio::task::spawn_blocking(move || {
                let chunk = convert_chunk(&data, &run_id, lines, max_bytes);
                (chunk, data)
            })
            .await;
            drop(permit);
            done
        });
        let (chunk, mut data) = tokio::select! {
            done = converted => done.map_err(|error| error.to_string())?.map_err(|error| error.to_string())?,
            _ = stopped(&mut stop) => return Err(STOPPED.to_string()),
        };
        let chunk = chunk.map_err(|error| error.to_string())?;
        data.truncate(chunk.consumed);
        Ok((chunk, data))
    }

    /// Sends converted lines that start at the offset: rows of another rank left out and counted, its bytes of the
    /// budget taken, the put made; once taken, the offset moves past them (to be stored at their acknowledgement).
    async fn send_lines(&mut self, chunk: Chunk, data: Vec<u8>) -> Result<Result<u64, SinkError>, String> {
        let start = self.read_to;
        let end = start + chunk.consumed as u64;
        let (batch, others) = rows_of_rank(chunk.converted.batch, self.key.rank);
        if others > 0 {
            self.say(
                "other-rank",
                format!("a line naming another rank than {} is left out", self.key.rank),
            );
        }
        let steps = if others > 0 {
            training_steps(&batch)
        } else {
            chunk.converted.training_steps
        };
        let had_rows = batch.num_rows() > 0;
        let budget = self.budget(data.len()).await?;
        let metadata = self.metadata(start, end, &steps);
        if let Err(error) = self.put(batch, metadata).await {
            return Ok(Err(error));
        }
        self.fingerprint.feed(&data);
        self.read_to = end;
        self.no_newline_until = end;
        self.skipped += chunk.converted.lines_skipped;
        self.left_out += chunk.converted.lines_left_out + others;
        if had_rows {
            self.probe_one = false;
            self.waiting = None;
            let body = &data[..data.len().saturating_sub(1)];
            let last = body.iter().rposition(|byte| *byte == b'\n').map_or(0, |at| at + 1);
            self.last_taken = Some((start + last as u64, end));
        }
        self.push_pending(self.position(end), Some(budget));
        self.progress.rank(&self.key, &self.name.file, |rank| {
            rank.bytes_read = end;
            rank.problem = None;
        });
        Ok(Ok(end))
    }

    /// A refusal: the bytes refused are halved to find the line (see the module).
    fn refused(&mut self, start: u64, end: u64, why: &str) -> Result<Step, String> {
        self.suspect = Some((start, end));
        self.note(Some(format!(
            "ingest refused the lines at bytes {start} to {end} ({why}); halving them to find the line"
        )));
        Ok(Step::Read(0))
    }

    /// The line `[start, end)` is refused alone (see the module's "Refused lines"): put alone again first when
    /// `again` (the refusal found by halving, or one waited on); then, refused, whether ingest takes rows now is asked
    /// at once, back to back: a row of another rank taken since its last refusal, else a row ingest holds put again
    /// (`Self::last_taken`, or else one of the two lines before this one), else the lines after it, put one at a time
    /// with this one and those refused passed over, at most one a second of the wait so far (one at the first try).
    /// Taken, this line and those passed over are left out and counted; not known, it is waited on.
    async fn judge_refused(
        &mut self,
        file: std::fs::File,
        size: u64,
        start: u64,
        end: u64,
        again: bool,
    ) -> Result<Step, String> {
        let waited = self.waiting.filter(|waiting| waiting.start == start);
        let reach = waited.map_or(1, |waiting| waiting.wait.as_secs().clamp(1, 30) as usize);
        let (taken, max_line) = (self.last_taken, self.config.max_line_bytes);
        let mut file = file;
        let (line, held, next) = self
            .blocking(move || witness_lines(&mut file, start, end, size, taken, max_line, reach))
            .await?
            .map_err(|error| format!("{}: {error}", self.name.file))?;
        if again {
            let (chunk, data) = self.convert(line.clone(), 1).await?;
            match self.send_lines(chunk, data).await? {
                Ok(_) => {
                    self.waiting = None;
                    self.note(Some(format!(
                        "ingest takes the line at byte {start} that it refused before: nothing is left out"
                    )));
                    return Ok(Step::Read(end - start));
                }
                Err(SinkError::Refused(_)) => {}
                Err(error) => {
                    self.note(Some(format!("ingest {error}; tried again after a pause")));
                    return Err(error.to_string());
                }
            }
        }
        let accepted = self.shared.accepted.load(Ordering::SeqCst);
        let mut takes_rows = waited.is_some_and(|waiting| accepted > waiting.mark);
        for held_line in held {
            if takes_rows {
                break;
            }
            takes_rows = self.put_again(held_line).await?;
        }
        if takes_rows {
            self.pass_over_refused(start, end, &line);
            return Ok(Step::Read(end - start));
        }
        // The lines after it, this one passed over: the first taken shows that ingest takes rows.
        let kept = (
            self.read_to,
            self.no_newline_until,
            self.fingerprint.clone(),
            self.left_out,
            self.probe_one,
        );
        let mut passed = vec![(start, end, line)];
        for next_line in next {
            let (chunk, data) = self.convert(next_line.clone(), 1).await?;
            let (rows, _) = rows_of_rank(chunk.converted.batch.clone(), self.key.rank);
            if rows.num_rows() == 0 {
                break;
            }
            for (_, passed_end, passed_line) in passed.iter().skip(passed.len() - 1) {
                self.read_to = *passed_end;
                self.no_newline_until = *passed_end;
                self.fingerprint.feed(passed_line);
                self.left_out += 1;
            }
            let at = self.read_to;
            match self.send_lines(chunk, data).await? {
                Ok(_) => {
                    for (passed_start, _, _) in &passed {
                        self.say_left_out(*passed_start);
                    }
                    self.probe_one = false;
                    return Ok(Step::Read(self.read_to - start));
                }
                Err(SinkError::Refused(_)) => {
                    passed.push((at, at + next_line.len() as u64, next_line));
                }
                Err(error) => {
                    self.note(Some(format!("ingest {error}; tried again after a pause")));
                    return Err(error.to_string());
                }
            }
        }
        (
            self.read_to,
            self.no_newline_until,
            self.fingerprint,
            self.left_out,
            self.probe_one,
        ) = kept;
        let wait = match waited {
            Some(waiting) => (waiting.wait * 2).min(MAX_BACKOFF),
            None => FIRST_WAIT_ON_REFUSED,
        };
        let waiting = Waiting {
            start,
            end,
            due: Instant::now() + wait,
            wait,
            mark: self.shared.accepted.load(Ordering::SeqCst),
        };
        self.waiting = Some(waiting);
        self.note_waiting(&waiting);
        Ok(Step::CaughtUp)
    }

    fn note_waiting(&self, waiting: &Waiting) {
        let again = waiting
            .due
            .saturating_duration_since(Instant::now())
            .as_secs_f64()
            .ceil() as u64;
        self.note(Some(format!(
            "waits on 1 refused line at byte {}: ingest refused it alone, and whether ingest takes any row now is not \
             known (no row it holds was taken again, and the line after it, if any, was refused too); nothing is left \
             out, and the line is tried again in {again} s",
            waiting.start
        )));
    }

    /// A line ingest refused while it takes rows: passed over, left out and counted (stored at the next batch's
    /// acknowledgement, or at once when no line follows); the next lines are sent one at a time until one is taken.
    fn pass_over_refused(&mut self, start: u64, end: u64, line: &[u8]) {
        self.fingerprint.feed(line);
        self.left_out += 1;
        self.read_to = end;
        self.no_newline_until = end;
        self.probe_one = true;
        self.waiting = None;
        self.passed_unstored = true;
        self.say_left_out(start);
    }

    fn say_left_out(&mut self, start: u64) {
        self.say(
            "refused-line",
            format!(
                "a line ingest refuses, at byte {start}, is left out (ingest takes rows: it took one at once after)"
            ),
        );
        self.note(Some(format!(
            "the line at byte {start} is refused by ingest, which takes other rows: it is left out"
        )));
    }

    /// A row ingest holds already, put again (dropped as stored once its columns are checked): taken, ingest takes
    /// rows now. Sent with the offset read to as its end, so that nothing acknowledged moves back.
    async fn put_again(&mut self, line: Vec<u8>) -> Result<bool, String> {
        let (chunk, _) = self.convert(line, 1).await?;
        let (batch, _) = rows_of_rank(chunk.converted.batch, self.key.rank);
        if batch.num_rows() == 0 {
            return Ok(false);
        }
        let steps = training_steps(&batch);
        let metadata = self.metadata(self.read_to, self.read_to, &steps);
        match self.put(batch, metadata).await {
            Ok(()) => Ok(true),
            Err(SinkError::Refused(_)) => Ok(false),
            Err(error) => Err(error.to_string()),
        }
    }

    /// The offset stored where it is, with no line after it to send: a batch of no row, stored at once.
    async fn store_here(&mut self) -> Result<(), String> {
        let at = self.read_to;
        let metadata = self.metadata(at, at, &[]);
        let empty = RecordBatch::new_empty(crate::convert::schema());
        self.put(empty, metadata).await.map_err(|error| error.to_string())?;
        self.push_pending(self.position(at), None);
        self.flush_now().await
    }

    /// Reads from the offset through the pass's handle, converts what it read, and sends it.
    async fn read_and_send(&mut self, file: std::fs::File, sig: FileSig) -> Result<Step, String> {
        let mut file = file;
        if let Some((start, end)) = self.suspect.filter(|(start, _)| *start == self.read_to) {
            return self.halve(file, sig.len, start, end).await;
        }
        // Never past a stretch known to hold a refused line: it is halved when the offset reaches it.
        let limit = match self.suspect {
            Some((start, _)) if self.read_to < start => start,
            _ => sig.len,
        };
        let (offset, nl, fingerprint) = (self.read_to, self.no_newline_until, self.fingerprint.clone());
        let (batch_bytes, max_line) = (self.config.batch_bytes as u64, self.config.max_line_bytes);
        let (read, file) = self
            .blocking(move || {
                let read = read_from(&mut file, offset, limit, nl, batch_bytes, max_line, fingerprint);
                (read, file)
            })
            .await?;
        let read = read.map_err(|error| format!("{}: {error}", self.name.file))?;
        let data = match read {
            Read::NoNewline(searched) => {
                self.no_newline_until = searched;
                if searched - self.read_to > max_line {
                    self.note(Some(format!(
                        "a line of more than {max_line} bytes is being written at byte {}; it will be left out",
                        self.read_to
                    )));
                }
                return Ok(Step::CaughtUp);
            }
            Read::Oversize(end, fingerprint) => {
                self.say(
                    "oversize",
                    format!("a line of more than {max_line} bytes at byte {offset} is left out"),
                );
                self.left_out += 1;
                return self
                    .pass_over(end, fingerprint, "a line longer than the reader takes")
                    .await;
            }
            Read::Lines(data) => data,
        };
        let lines = if self.probe_one { 1 } else { self.config.batch_lines };
        let (chunk, data) = self.convert(data, lines).await?;
        if chunk.consumed == 0 {
            self.no_newline_until = self.read_to + data.len() as u64;
            return Ok(Step::CaughtUp);
        }
        let start = self.read_to;
        let consumed = chunk.consumed as u64;
        let one_line = data.iter().filter(|byte| **byte == b'\n').count() == 1;
        match self.send_lines(chunk, data).await? {
            Ok(_) => Ok(Step::Read(consumed)),
            // One line refused alone: judged in this pass, while the refusal is fresh.
            Err(SinkError::Refused(_)) if one_line => {
                self.judge_refused(file, sig.len, start, start + consumed, false).await
            }
            Err(SinkError::Refused(why)) => self.refused(start, start + consumed, &why),
            Err(error) => {
                self.note(Some(format!("ingest {error}; tried again after a pause")));
                Err(error.to_string())
            }
        }
    }

    /// The stretch `[start, end)` holds a line ingest refuses: its first half of lines is sent; taken, the line is in
    /// the second half; refused, in the first. A stretch of one line is that line, judged alone
    /// ([`Self::judge_refused`]). No probe is flushed: a half taken is stored with the rest.
    async fn halve(&mut self, file: std::fs::File, size: u64, start: u64, end: u64) -> Result<Step, String> {
        let mut file = file;
        let (data, file) = self.blocking(move || (read_range(&mut file, start, end), file)).await?;
        let data = data.map_err(|error| format!("{}: {error}", self.name.file))?;
        let ends: Vec<usize> = data
            .iter()
            .enumerate()
            .filter(|(_, byte)| **byte == b'\n')
            .map(|(at, _)| at + 1)
            .collect();
        if ends.len() <= 1 {
            self.suspect = None;
            return self.judge_refused(file, size, start, end, true).await;
        }
        let mid = ends[ends.len() / 2 - 1];
        let half = data[..mid].to_vec();
        let lines = ends.len() / 2;
        let (chunk, half) = self.convert(half, lines).await?;
        let consumed = chunk.consumed as u64;
        match self.send_lines(chunk, half).await? {
            Ok(_) => {
                self.suspect = Some((start + consumed, end));
                Ok(Step::Read(consumed))
            }
            Err(SinkError::Refused(why)) => self.refused(start, start + consumed, &why),
            Err(error) => {
                self.note(Some(format!("ingest {error}; tried again after a pause")));
                Err(error.to_string())
            }
        }
    }

    async fn flush_now(&mut self) -> Result<(), String> {
        let Some(rows) = self.rows.as_mut() else { return Ok(()) };
        match rows.flush().await {
            Ok(Some(position)) => {
                self.take_ack(position).await;
                Ok(())
            }
            Ok(None) => Ok(()),
            Err(error) => {
                self.rows_failed(&error.to_string());
                Err(error.to_string())
            }
        }
    }

    /// Moves the offset past bytes that send no row (a line left out): a batch of no row at their end, stored at
    /// once.
    async fn pass_over(&mut self, end: u64, fingerprint: Fingerprint, why: &str) -> Result<Step, String> {
        let start = self.read_to;
        self.flush_now().await?;
        let empty = RecordBatch::new_empty(crate::convert::schema());
        let metadata = self.metadata(start, end, &[]);
        if let Err(error) = self.put(empty, metadata).await {
            return Err(error.to_string());
        }
        self.fingerprint = fingerprint;
        self.read_to = end;
        self.no_newline_until = end;
        self.push_pending(self.position(end), None);
        self.flush_now().await?;
        self.note(Some(format!("a line was left out at byte {start} ({why})")));
        self.progress
            .rank(&self.key, &self.name.file, |rank| rank.bytes_read = end);
        Ok(Step::Read(end - start))
    }

    /// The folder says the rank ended: the end handed on, then the rows closed, which stores what they hold.
    async fn end(&mut self, end: FolderEnd, size: u64) -> Result<Step, String> {
        self.say_end(Some(&end)).await;
        if let Some(rows) = self.rows.take() {
            match rows.close().await {
                Ok(Some(position)) => {
                    // Close stores what is held: every batch sent is acknowledged once it returns.
                    self.take_ack(position).await;
                }
                Ok(None) => {}
                Err(error) => {
                    self.rows_failed(&error.to_string());
                    return Err(error.to_string());
                }
            }
        }
        self.pending.clear();
        self.ended = Some(size);
        self.progress
            .rank(&self.key, &self.name.file, |rank| rank.ended = Some(end.end.clone()));
        self.hand_on_beat().await;
        Ok(Step::Ended)
    }

    /// The follower is woken by `changes` (a new value each time the folder's listing shows its records file or a
    /// file beside it changed) and otherwise parks: with nothing of its own to wait for (no batch unacknowledged, no
    /// look beside the file in flight, no refusal being halved, no failure to retry) it makes no call, opens no file
    /// and sets no timer until the listing shows a change or the stop comes.
    pub fn with_changes(mut self, changes: watch::Receiver<u64>) -> Self {
        self.changes = Some(changes);
        self
    }

    /// Whether the follower has something of its own to come back for at the next poll.
    fn busy(&self) -> bool {
        !self.pending.is_empty() || self.looking.is_some() || self.suspect.is_some() || self.waiting.is_some()
    }

    /// Follows the file until `stop` is set, and gives back the rows still open (see [`Self::into_stream`]).
    pub async fn run(mut self) -> Option<S::Rows> {
        let mut backoff = self.config.poll;
        let mut stop = self.stop.clone();
        loop {
            if *stop.borrow() {
                break;
            }
            let (wait, failed) = match self.pass().await {
                Ok(Step::Read(_)) => {
                    backoff = self.config.poll;
                    continue;
                }
                Ok(_) => {
                    backoff = self.config.poll;
                    (self.config.poll, false)
                }
                Err(error) if error == STOPPED => break,
                Err(error) => {
                    let short: String = error.chars().take(80).collect();
                    self.say(&format!("error-{short}"), error);
                    backoff = (backoff * 2).clamp(Duration::from_millis(100), MAX_BACKOFF);
                    (backoff, true)
                }
            };
            // Without a listing's changes (a follower made alone), every poll is a look, as before.
            let timed = failed || self.busy() || self.changes.is_none();
            let mut job = self.looking.take();
            let mut changes = self.changes.take();
            let mut gone = false;
            let woke = tokio::select! {
                _ = stopped(&mut stop) => None,
                _ = tokio::time::sleep(wait), if timed => Some(None),
                done = async {
                    match job.as_mut() {
                        Some(job) => job.await,
                        None => std::future::pending().await,
                    }
                } => Some(Some(done)),
                _ = async {
                    match changes.as_mut() {
                        Some(changes) => {
                            if changes.changed().await.is_err() {
                                gone = true;
                            }
                        }
                        None => std::future::pending().await,
                    }
                } => Some(None),
            };
            if !gone {
                self.changes = changes;
            }
            match woke {
                None => break,
                Some(Some(done)) => {
                    if let Ok(found) = done {
                        self.last_look = Some(found);
                    }
                }
                Some(None) => self.looking = job,
            }
        }
        self.rows
    }
}
