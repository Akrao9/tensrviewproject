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
//! **Positions.** A batch's positions (`start_byte_offset`, `end_byte_offset`) are the file's own offsets, as the SDK's
//! sender's are. An acknowledgement moves the offset only on the rows it was told on: rows given up and a file read
//! again drop the rows (`rows_failed`, `read_again`) and with them every pending batch, and the next rows have an
//! acknowledgement counter of their own (`FolderRows` starts at none), so an acknowledgement of a position before
//! then moves no offset. Until Dec 6, 2026 the positions were the offsets plus a base raised above every position
//! claimed at each of those and before each put of a gzip member's line alone: positions grew by about the file's
//! offset at each, and ingest counted bytes sent again as new ones.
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
//! **Refused lines.** A line is left out only on a refusal that ingest itself marks as one of the batch's own rows
//! (`SinkError::Refused`, from ingest's `tensorquill-refused: rows` marker: the same rows sent again unchanged meet the
//! same refusal). Such a refusal of several lines is halved to the line(s) at fault: its first half is sent, then the
//! half that holds the line, each probe's refusal itself typed to count, and a stretch of one line is put alone; the
//! line is then left out and counted, and its offset stored at once (a batch of no row and a flush), in the same pass.
//! A bad line in a batch of B lines costs about log2(B) + 2 puts and one flush (measured: 50 adjacent bad lines in
//! 5,000, B = 500, 510 puts in all, 10 a line); k of them at most k times that. Every
//! other refusal, of any code and for any reason (a busy or failed ingest, a refusal not marked, rows that cannot be
//! opened, an untyped refusal in the middle of a halving, which abandons it), is ingest not taking rows now: nothing
//! is left out, ever, however long; the rank waits, says "waits: ingest refuses rows (since T, n tries)" in
//! Progress, and tries again with one put of one line after a wait on the clock that starts at 1 s and doubles to
//! 30 s, each wait drawn at random between half of it and all of it, apart for each rank. The first row taken ends
//! the wait, and the rank reads on at full speed, so once ingest takes rows again it is caught up within one wait
//! (at most 30 s) and the reading after it. No real line reaches the typed refusal today: the converter leaves out
//! what ingest would refuse for content before it is sent, so the typed path guards against a converter and an
//! ingest that disagree.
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
//! placed before the file's older attempts' rows would be placed ahead of them), but for a rank that waits on ingest
//! before that: its beat and its end are handed on when the file's first line names their attempt (then the file's
//! only one: a session appends after the ones before it), so a rank whose rows ingest has not taken yet reads as
//! ended with its beat rather than starting. A beat file the server cannot
//! read (`ingest::read_beat_file`: its marker, version, run, rank, or more than 64 KiB) is no beat file for
//! liveness, said with that reason, until one is read. The rows are closed once the folder says the rank ended and
//! everything is acknowledged, and opened again when the file grows past that end or is replaced.
//!
//! **Failures.** A panic inside a put is caught and said. Every failure of the sink (an unmarked refusal, a busy
//! ingest, rows that fail, a panic) is the wait of "Refused lines": said in Progress while it lasts, one line tried
//! after 1 s doubling to 30 s, nothing left out. A failure of the reader's own (a file or an offset that cannot be
//! read) is said once and tried again after a pause that doubles from 100 ms up to 30 s.
//!
//! **Parked.** A follower made by [`crate::folder::run`] is woken by the folder's listing when its records file or a
//! file beside it changes, and otherwise does nothing at all: no file is opened, no call made and no timer set until
//! then, but for what it waits for itself (a batch not acknowledged, a look beside the file, a refusal being halved,
//! a wait on ingest, a failure to retry). While it waits on ingest it passes once a poll, so the end, the beat and
//! the liveness are still handed on, and puts nothing before the wait is over. The comparison of the bytes before the offset is so made only for a rank whose files change.
//!
//! **The gzip form** (`<run_id>.rank<N>.jsonl.gz`, lane GZ, `super::gz`). The offset counts the file's own
//! (compressed) bytes and is always a member's start: a pass reads whole members from it (until `batch_lines` lines
//! or `batch_bytes` bytes of text, at least one member; one while ingest is waited on), hands their lines to the
//! converter unchanged, and moves the offset to the end of the last member once the put is taken. The fingerprint is
//! fed the members' own bytes. A member not complete yet is no new line, as a last line with no newline is; a cut
//! member passed over is one line skipped and counted (`gz::CUT_LINE`). A line of a member longer than
//! `max_line_bytes` is left out and counted. A typed refusal of a batch of members' lines is not halved: its lines are
//! put one at a time, each in a batch that claims its member with the member's other lines skipped by index, each
//! refused alone left out and counted, and the offset moves to the members' end once every member is claimed, stored at
//! once. The first line's attempt is read from the first complete member.

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Array, BooleanArray, Int32Array, Int64Array};
use arrow::record_batch::RecordBatch;
use futures::FutureExt;
use serde_json::{json, Value};
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};

use super::beside::{look, FolderEnd, Look, Small};
use super::gz;
use super::names::{RecordsName, MANIFEST_SUFFIX};
use super::offset::{self, read_full, Fingerprint, Identity, Offsets, Resume, Saved, OFFSET_VERSION};
use super::sink::{FolderSink, RankKey, RankRows, SinkError};
use super::{is_racy, Progress, StampFn};
use crate::convert::{convert_chunk, Chunk};
use crate::proof::{hex, sha256, PROOF_SCHEMA_VERSION};

/// The end message's version on every batch of the folder's rows (section 9, Q15 a).
pub const END_VERSION: i64 = 1;
/// The largest manifest sent on a stream, as the sender's `manifest.MANIFEST_SEND_BYTES`.
pub const MANIFEST_SEND_BYTES: usize = 60_000;
/// The longest wait between two tries after a failure.
pub const MAX_BACKOFF: Duration = Duration::from_secs(30);
/// The most distinct lines a rank says on standard error; past them, nothing more of that rank is said there
/// (Progress still shows its state).
const MAX_SAID: usize = 32;
/// The first wait once ingest does not take rows (doubled at each try up to [`MAX_BACKOFF`], each drawn between
/// half of it and all of it).
pub const FIRST_WAIT: Duration = Duration::from_secs(1);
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
}

impl Shared {
    pub fn new(workers: usize, budget_bytes: usize, io_threads: usize) -> Self {
        let budget_bytes = budget_bytes.clamp(1, u32::MAX as usize);
        Self {
            conversion: Arc::new(Semaphore::new(workers.max(1))),
            budget: Arc::new(Semaphore::new(budget_bytes)),
            budget_bytes,
            io: Arc::new(Semaphore::new(io_threads.max(1))),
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
    /// The folder says the rank ended; its rows are closed.
    Ended,
    /// The file is not there, or not a regular file.
    Vanished,
    /// Ingest does not take rows now: the rank waits (see the module's "Refused lines").
    IngestWaits,
}

struct Pending {
    position: u64,
    offset: u64,
    identity: Identity,
    skipped: u64,
    left_out: u64,
    _budget: Option<OwnedSemaphorePermit>,
}

/// Ingest not taking rows now: since when, how many tries, the wait before the next and when it is due.
#[derive(Clone, Copy, Debug)]
struct SinkWait {
    since: std::time::SystemTime,
    tries: u32,
    wait: Duration,
    due: Instant,
}

/// `wait` times a random factor between 0.5 and 1, drawn anew each time, so that ranks waiting on one ingest do not
/// try again together.
fn jittered(wait: Duration) -> Duration {
    let mut bytes = [0u8; 8];
    let unit = match getrandom::fill(&mut bytes) {
        Ok(()) => (u64::from_le_bytes(bytes) >> 11) as f64 / (1u64 << 53) as f64,
        Err(_) => 0.5,
    };
    wait.mul_f64(0.5 + 0.5 * unit)
}

/// A time as UTC, `2026-11-28T16:20:05Z`; a time before 1970 reads as 1970's first second.
fn utc(time: std::time::SystemTime) -> String {
    let seconds = time
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs()) as i64;
    arrow::temporal_conversions::timestamp_s_to_datetime(seconds)
        .map_or_else(String::new, |time| time.format("%Y-%m-%dT%H:%M:%SZ").to_string())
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
    read_to: u64,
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
    /// Ingest not taking rows now: the rank waits (see the module's "Refused lines").
    wait: Option<SinkWait>,
    /// What the records file's first line names, and the file it was read from (see `Self::names_first_attempt`).
    first_line: Option<FirstLine>,
    /// The records file is in the gzip form (`super::gz`).
    gzip: bool,
    /// The records file's `source_id` (lane S2, the record proof) and the epoch it was read in.
    source: Option<(u64, String)>,
    /// How many times the first line was read for that (for a test).
    first_line_reads: u64,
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

/// The bytes from `from` through the end of its `lines`-th line, or of its last line before `to` when fewer
/// end there: read a block at a time from 64 KiB, doubling, so that a batch of short lines reads about what it
/// sends. (Until round 5 the whole window of `batch_bytes`, 16 MiB, was read and split at every pass: for lines of
/// 138 bytes, 240 times what a batch of 500 lines sends.)
fn read_lines_from(file: &mut std::fs::File, from: u64, to: u64, lines: usize) -> std::io::Result<Vec<u8>> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(from))?;
    let mut data = Vec::new();
    let (mut block, mut seen, mut last_end) = (64 * 1024usize, 0usize, 0usize);
    while (data.len() as u64) < to - from {
        let want = ((to - from) as usize - data.len()).min(block);
        let start = data.len();
        data.resize(start + want, 0);
        let got = read_full(file, &mut data[start..])?;
        data.truncate(start + got);
        if got == 0 {
            break;
        }
        for (at, byte) in data[start..].iter().enumerate() {
            if *byte == b'\n' {
                seen += 1;
                last_end = start + at + 1;
                if seen == lines.max(1) {
                    data.truncate(last_end);
                    return Ok(data);
                }
            }
        }
        block = block.saturating_mul(2);
    }
    data.truncate(last_end);
    Ok(data)
}

/// One read through the pass's handle (see the module's "Lines").
#[allow(clippy::too_many_arguments)]
fn read_from(
    file: &mut std::fs::File,
    offset: u64,
    size: u64,
    no_newline_until: u64,
    batch_bytes: u64,
    batch_lines: usize,
    max_line: u64,
    mut fingerprint: Fingerprint,
) -> std::io::Result<Read> {
    let window_end = size.min(offset + batch_bytes);
    let mut search = no_newline_until.max(offset);
    if search < window_end {
        if find_newline(file, search, window_end)?.is_some() {
            return Ok(Read::Lines(read_lines_from(file, offset, window_end, batch_lines)?));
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

/// What a records file's first line names (its attempt, `None` for a line that names none, is no record, or has no
/// newline within the look's 1 MiB), and what tells the file it was read from: its device and inode, its length then, and its
/// first bytes. `complete` is false while the file is shorter than 1 MiB and has no newline yet (read again).
#[derive(Clone, Debug)]
struct FirstLine {
    id: Option<(u64, u64)>,
    len: u64,
    head: Vec<u8>,
    attempt: Option<i64>,
    complete: bool,
}

/// The bytes of a file's start compared to tell it from a file that replaced it.
const FIRST_LINE_HEAD: u64 = 4096;

/// The file's first line as `cached` has it when it is still the file it was read from (same device and inode, no
/// shorter, the same first bytes), else read again through a handle opened as a pass opens it; whether it was read.
/// None when the file cannot be opened.
fn first_line_attempt(path: &std::path::Path, stamp: StampFn, cached: Option<FirstLine>) -> Option<(FirstLine, bool)> {
    const LOOK: u64 = 1024 * 1024;
    let gzip = path.file_name().and_then(|name| name.to_str()).is_some_and(gz::is_gzip);
    let (mut file, sig) = open_records(path, stamp).ok()?;
    let head = read_range(&mut file, 0, sig.len.min(FIRST_LINE_HEAD)).ok()?;
    if let Some(cached) = cached {
        if cached.id == sig.id && sig.len >= cached.len && head.starts_with(&cached.head) {
            return Some((cached, false));
        }
    }
    let found = |attempt, complete| FirstLine {
        id: sig.id,
        len: sig.len,
        head: head.clone(),
        attempt,
        complete,
    };
    if gzip {
        // The first line of the first complete member (or the cut line before it, which names no attempt).
        let read = gz::read_members(&mut file, 0, sig.len, None, Some(1), false, gz::MEMBER_MOST_BYTES).ok()?;
        if read.members == 0 {
            return Some((found(None, false), true));
        }
        let end = read.data.iter().position(|byte| *byte == b'\n');
        let Some(end) = end.filter(|end| (*end as u64) < LOOK) else {
            return Some((found(None, true), true));
        };
        let value: Value = serde_json::from_slice(&read.data[..end]).ok().unwrap_or(Value::Null);
        return Some((found(value.get("attempt").and_then(Value::as_i64), true), true));
    }
    let end = match find_newline(&mut file, 0, sig.len.min(LOOK)).ok()? {
        Some(end) => end,
        // A first line with no newline within the look: no attempt read from it.
        None if sig.len > LOOK => return Some((found(None, true), true)),
        None => return Some((found(None, false), true)),
    };
    let line = read_range(&mut file, 0, end).ok()?;
    let value: Value = serde_json::from_slice(&line).ok().unwrap_or(Value::Null);
    Some((found(value.get("attempt").and_then(Value::as_i64), true), true))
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

/// One line of a records file as the record proof places it (lane S2, `proof.rs`): a plain file's line is its byte
/// range, newline included, line 0 of 1; a gzip member's line has the member's range, its index in the member's
/// text and the member's count of lines. Its hash is SHA-256 of its bytes without the newline.
#[derive(Clone, Copy, Debug)]
struct LinePlace {
    start: u64,
    end: u64,
    line: i32,
    lines: i32,
    hash: [u8; 32],
}

/// The places of the lines of `data` (whole lines) of a plain file, read from the file's offset `from`.
fn plain_places(data: &[u8], from: u64) -> Vec<LinePlace> {
    let mut at = from;
    data.split_inclusive(|byte| *byte == b'\n')
        .map(|line| {
            let start = at;
            at += line.len() as u64;
            LinePlace {
                start,
                end: at,
                line: 0,
                lines: 1,
                hash: sha256(line.strip_suffix(b"\n").unwrap_or(line)),
            }
        })
        .collect()
}

/// The places of the lines of a read of gzip members: each line of `read.data` with its unit's range.
fn member_places(read: &gz::MembersRead) -> Vec<LinePlace> {
    let mut lines = read.data.split_inclusive(|byte| *byte == b'\n');
    let mut places = Vec::with_capacity(read.units.iter().map(|unit| unit.lines).sum());
    for unit in &read.units {
        for index in 0..unit.lines {
            let line = lines.next().unwrap_or_default();
            places.push(LinePlace {
                start: unit.start,
                end: unit.end,
                line: index as i32,
                lines: unit.lines as i32,
                hash: sha256(line.strip_suffix(b"\n").unwrap_or(line)),
            });
        }
    }
    places
}

/// The rows of `batch` of rank `rank` with the five proof columns added, each row's from the line it was made from
/// (`row_lines`, by its place among the lines given, which are `given` of `places`); the rows of another rank left out
/// (counted; ingest refuses such a row); and the units of `places` no row was kept from, as a version 3 batch's
/// `skipped` says them: a unit with no row whole (`[start, end]`), a line of a unit that has rows by its index
/// (`[start, end, line]`).
fn with_proof(
    batch: RecordBatch,
    row_lines: &[usize],
    places: &[LinePlace],
    given: &[usize],
    empty: &[(u64, u64)],
    rank: i32,
) -> (RecordBatch, u64, Value) {
    use arrow::array::{ArrayRef, FixedSizeBinaryArray};
    use arrow::datatypes::{DataType, Field, Schema};
    let ranks = batch
        .column_by_name("rank")
        .and_then(|column| column.as_any().downcast_ref::<Int32Array>());
    let keep: Vec<bool> = (0..batch.num_rows())
        .map(|row| ranks.is_none_or(|ranks| ranks.is_null(row) || ranks.value(row) == rank))
        .collect();
    let others = keep.iter().filter(|kept| !**kept).count() as u64;
    let batch = if others == 0 {
        batch
    } else {
        arrow::compute::filter_record_batch(&batch, &BooleanArray::from(keep.clone())).unwrap_or(batch)
    };
    let rows: Vec<&LinePlace> = row_lines
        .iter()
        .zip(&keep)
        .filter(|(_, kept)| **kept)
        .map(|(line, _)| &places[given[*line]])
        .collect();
    let mut used = vec![false; places.len()];
    for (line, kept) in row_lines.iter().zip(&keep) {
        if *kept {
            used[given[*line]] = true;
        }
    }
    let mut skipped = Vec::new();
    let mut at = 0;
    while at < places.len() {
        let unit = (places[at].start, places[at].end);
        let next = at
            + places[at..]
                .iter()
                .take_while(|place| (place.start, place.end) == unit)
                .count();
        if used[at..next].iter().any(|used| *used) {
            for (index, place) in places[at..next].iter().enumerate() {
                if !used[at + index] {
                    skipped.push(json!([place.start, place.end, place.line]));
                }
            }
        } else {
            skipped.push(json!([unit.0, unit.1]));
        }
        at = next;
    }
    // Units of no line (a gzip member of no text): skipped whole.
    skipped.extend(empty.iter().map(|(start, end)| json!([start, end])));
    let hashes = FixedSizeBinaryArray::try_from_iter(rows.iter().map(|place| place.hash)).ok();
    let columns: Vec<ArrayRef> = vec![
        std::sync::Arc::new(hashes.unwrap_or_else(|| FixedSizeBinaryArray::new_null(32, 0))),
        std::sync::Arc::new(Int64Array::from(
            rows.iter().map(|place| place.start as i64).collect::<Vec<_>>(),
        )),
        std::sync::Arc::new(Int64Array::from(
            rows.iter().map(|place| place.end as i64).collect::<Vec<_>>(),
        )),
        std::sync::Arc::new(Int32Array::from(
            rows.iter().map(|place| place.line).collect::<Vec<_>>(),
        )),
        std::sync::Arc::new(Int32Array::from(
            rows.iter().map(|place| place.lines).collect::<Vec<_>>(),
        )),
    ];
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields.extend([
        Field::new(crate::proof::PROOF_COLUMNS[0], DataType::FixedSizeBinary(32), true),
        Field::new(crate::proof::PROOF_COLUMNS[1], DataType::Int64, true),
        Field::new(crate::proof::PROOF_COLUMNS[2], DataType::Int64, true),
        Field::new(crate::proof::PROOF_COLUMNS[3], DataType::Int32, true),
        Field::new(crate::proof::PROOF_COLUMNS[4], DataType::Int32, true),
    ]);
    let mut all = batch.columns().to_vec();
    all.extend(columns);
    let proved = RecordBatch::try_new(std::sync::Arc::new(Schema::new(fields)), all)
        .expect("one row of the proof columns per row kept");
    (proved, others, Value::Array(skipped))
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
        let gzip = name.is_gzip();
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
            read_to: 0,
            fingerprint: Fingerprint::default(),
            skipped: 0,
            left_out: 0,
            pending: VecDeque::new(),
            stored: None,
            sig: None,
            verified_at: Instant::now(),
            no_newline_until: 0,
            suspect: None,
            wait: None,
            first_line: None,
            gzip,
            source: None,
            first_line_reads: 0,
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

    /// How many times the records file's first line was read to learn its attempt.
    pub fn first_line_reads(&self) -> u64 {
        self.first_line_reads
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

    fn say(&mut self, kind: &str, line: String) {
        if self.said.len() < MAX_SAID && self.said.insert(kind.to_string()) {
            crate::say_err!("tensorquill-server: {}: {line}", self.name.file);
        }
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
        self.read_to = 0;
        self.no_newline_until = 0;
        self.suspect = None;
        self.fingerprint = Fingerprint::default();
        self.skipped = 0;
        self.left_out = 0;
        self.first_line = None;
        self.ended = None;
        self.progress.rank(&self.key, &self.name.file, |rank| {
            rank.bytes_read = 0;
            rank.bytes_stored = 0;
            rank.ended = None;
        });
    }

    /// After rows that failed: what was sent and not stored is sent again from the offset last stored, on new
    /// rows. A stop (`STOPPED`) gives the rows up the same way and says so; it waits for nothing.
    fn rows_failed(&mut self, why: &str) {
        self.rows = None;
        self.pending.clear();
        self.epoch += 1;
        if let Some((epoch, _)) = &mut self.stored {
            *epoch = self.epoch;
        }
        self.started = false;
        if why == STOPPED {
            self.note(Some(format!(
                "{STOPPED}: what it sent and was not stored is sent again from the offset stored"
            )));
            return;
        }
        self.say(
            &format!("rows-{why}"),
            format!("its rows failed ({why}); sent again from the offset stored"),
        );
        self.sink_refuses(why);
    }

    async fn ensure_rows(&mut self) -> Result<(), SinkError> {
        if self.rows.is_none() {
            self.rows = Some(self.sink.rows(&self.key).await?);
            self.rows_fresh = true;
        }
        Ok(())
    }

    /// A batch's metadata, version 3 (the record proof, lane S2): its positions (the file's offsets), `skipped`, and
    /// `source_id`, which a batch with rows names (one with none may leave it out).
    fn metadata(&self, start: u64, end: u64, steps: &[i64], source_id: Option<&str>, skipped: Value) -> Value {
        let mut metadata = json!({
            "schema_version": PROOF_SCHEMA_VERSION,
            "run_id": self.key.run_id,
            "rank": self.key.rank,
            "min_step": steps.iter().min(),
            "max_step": steps.iter().max(),
            "end_byte_offset": end,
            "start_byte_offset": start,
            "end_version": END_VERSION,
            "skipped": skipped,
        });
        if let Some(source_id) = source_id {
            metadata["source_id"] = json!(source_id);
        }
        metadata
    }

    /// The records file's `source_id` (lane S2, `proof.rs`): the hex SHA-256 of its first unit, its first line with
    /// its newline (plain) or its first member's bytes (gzip), read once per epoch.
    async fn source_id(&mut self) -> Result<String, String> {
        if let Some((epoch, source)) = &self.source {
            if *epoch == self.epoch {
                return Ok(source.clone());
            }
        }
        let (path, gzip) = (self.path.clone(), self.gzip);
        let source = self
            .blocking(move || -> std::io::Result<Option<String>> {
                let mut file = std::fs::File::open(&path)?;
                let size = file.metadata()?.len();
                let end = if gzip {
                    let read = gz::read_members(&mut file, 0, size, None, Some(1), false, gz::MEMBER_MOST_BYTES)?;
                    read.units.first().map(|unit| unit.end)
                } else {
                    find_newline(&mut file, 0, size)?.map(|at| at + 1)
                };
                let Some(end) = end else { return Ok(None) };
                Ok(Some(hex(&sha256(&read_range(&mut file, 0, end)?))))
            })
            .await?
            .map_err(|error| format!("{}: {error}", self.name.file))?
            .ok_or_else(|| format!("{}: its first unit is not complete yet", self.name.file))?;
        self.source = Some((self.epoch, source.clone()));
        Ok(source)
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
            // Rows that cannot be opened are refused for the run or the rank, never for a line: the rank waits.
            let why = format!("its rows cannot be opened ({error})");
            self.rows_failed(&why);
            return Err(SinkError::Busy(why));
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
            // A typed refusal is of this batch's rows alone: ingest keeps what these rows took before it, and
            // acknowledges it on the next rows' first part (an acknowledgement covers every row held for the rank),
            // so only the rows are made again; nothing is read again.
            Err(SinkError::Refused(_)) => self.rows = None,
            // Any other: ingest does not take rows now. What was sent and not stored is sent again from the offset
            // stored, once the wait is over.
            Err(error) => self.rows_failed(&error.to_string()),
            // A row taken: ingest takes rows again.
            Ok(()) if with_rows => self.wait = None,
            Ok(()) => {}
        }
        result
    }

    fn push_pending(&mut self, position: u64, budget: Option<OwnedSemaphorePermit>) {
        self.pending.push_back(Pending {
            position,
            offset: self.read_to,
            identity: self.fingerprint.identity(),
            skipped: self.skipped,
            left_out: self.left_out,
            _budget: budget,
        });
    }

    /// An acknowledgement: the offset of the last batch it covers is stored. Every pending batch is of the file as
    /// it is read now and of these rows: rows given up and a file read again clear them and drop the rows, whose
    /// acknowledgements are then read no more (`rows_failed`, `read_again`).
    pub async fn take_ack(&mut self, position: u64) {
        let mut last = None;
        while self.pending.front().is_some_and(|pending| pending.position <= position) {
            last = self.pending.pop_front();
        }
        let Some(done) = last else {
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
        let (None, Small::Bytes(bytes)) = (&not_checked, &found.beat) else {
            return;
        };
        if self.said_beat.as_ref() == Some(bytes) {
            return;
        }
        // A beat names its session's attempt, which ingest places in the rank's order first, so it waits for the
        // backlog to be read once; but a rank that waits on ingest before that hands it on when the file's first line
        // names that attempt too, so that it is ahead of no older attempt's rows.
        if !self.caught_up_once {
            if self.wait.is_none() {
                return;
            }
            let attempt =
                crate::ingest::read_beat_file(bytes, &self.key.run_id, self.key.rank).and_then(|beat| beat.attempt);
            if !self.names_first_attempt(attempt).await {
                return;
            }
        }
        match self.sink.beat(&self.key, bytes).await {
            Ok(_) => self.said_beat = Some(bytes.clone()),
            Err(error) => self.say("beat", format!("a beat could not be handed on ({error})")),
        }
    }

    /// Whether `attempt` is the one the records file's first line names: then it is the file's only attempt (a
    /// session appends after the ones before it), and ingest may place it before any row of the file is taken. What
    /// the first line names is read once for the file it was read from, known by its device and inode, a length no
    /// shorter, and the same first 4 KiB, all looked at again at each call (one `fstat` and one read of at most 4 KiB);
    /// a file replaced, truncated or rewritten with other bytes in its first 4 KiB, even before any row of it is taken,
    /// has its first line read again. A file rewritten in place that keeps its first 4 KiB and is no shorter is not
    /// told from the file it was (a first line that differs only past 4 KiB is then not read again). A file shorter
    /// than the look's 1 MiB with no newline yet is read again until it has one; a first line of 1 MiB or more (no
    /// newline in the file's first 1 MiB) names no attempt the reader reads.
    async fn names_first_attempt(&mut self, attempt: Option<i64>) -> bool {
        let Some(attempt) = attempt else { return false };
        let (path, stamp, cached) = (self.path.clone(), self.config.stamp, self.first_line.clone());
        let Ok(Some((found, read))) = self.blocking(move || first_line_attempt(&path, stamp, cached)).await else {
            self.first_line = None;
            return false;
        };
        if read {
            self.first_line_reads += 1;
        }
        let named = found.attempt == Some(attempt);
        self.first_line = found.complete.then_some(found);
        named
    }

    /// While the rank waits on ingest before any of its rows is taken (the page's paragraph of Nov 29): the end the
    /// folder says, handed on when the file's first line names its attempt (as a beat is), so a rank whose rows ingest
    /// does not take yet reads as ended. Once a row of the file is taken (the offset read to is past byte 0), the end
    /// waits as it always did until every line up to its `records_bytes` is taken: a rank with rows stored and more
    /// waiting reads active with its last step, its beat handed on (`Self::hand_on_beat`), never finished early.
    async fn end_while_waiting(&mut self) {
        if self.read_to > 0 {
            return;
        }
        let Some(end) = self.last_look.as_ref().and_then(|found| found.end.clone()) else {
            return;
        };
        if self.names_first_attempt(end.attempt).await {
            self.say_end(Some(&end)).await;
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

    /// A pass that puts nothing while ingest is waited on: the look beside the file taken, and its liveness, beat and
    /// end handed on (`Self::hand_on_beat`, `Self::end_while_waiting`).
    async fn while_waiting(&mut self) {
        self.harvest_look();
        self.hand_on_beat().await;
        self.end_while_waiting().await;
        self.note_wait();
    }

    /// One look at the file: at most one batch read and sent, or the end read, or the beat looked at.
    pub async fn pass(&mut self) -> Result<Step, String> {
        if *self.stop.borrow() {
            return Err(STOPPED.to_string());
        }
        // Ingest does not take rows now: nothing is tried before the wait is over (the end, the beat and the
        // liveness are still handed on from the looks beside the file).
        if self.wait.is_some_and(|wait| Instant::now() < wait.due) {
            self.while_waiting().await;
            return Ok(Step::IngestWaits);
        }
        if !self.started {
            self.start().await?;
        }
        self.take_acks().await;
        if !self.started {
            self.while_waiting().await;
            return Ok(Step::IngestWaits);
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
        // The record proof (lane S2): each row with its line's place and hash, every other line skipped.
        let source_id = self.source_id().await?;
        let places = plain_places(&data, start);
        let given: Vec<usize> = (0..places.len()).collect();
        let (batch, others, skipped) = with_proof(
            chunk.converted.batch,
            &chunk.converted.row_lines,
            &places,
            &given,
            &[],
            self.key.rank,
        );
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
        let budget = self.budget(data.len()).await?;
        let metadata = self.metadata(start, end, &steps, Some(&source_id), skipped);
        if let Err(error) = self.put(batch, metadata).await {
            return Ok(Err(error));
        }
        self.fingerprint.feed(&data);
        self.read_to = end;
        self.no_newline_until = end;
        self.skipped += chunk.converted.lines_skipped;
        self.left_out += chunk.converted.lines_left_out + others;
        self.push_pending(end, Some(budget));
        self.progress.rank(&self.key, &self.name.file, |rank| {
            rank.bytes_read = end;
            rank.problem = None;
        });
        Ok(Ok(end))
    }

    /// A typed refusal of several lines: halved to find the line(s) at fault (see the module).
    fn refused(&mut self, start: u64, end: u64, why: &str) -> Result<Step, String> {
        self.suspect = Some((start, end));
        self.note(Some(format!(
            "ingest refused the lines at bytes {start} to {end} for their rows ({why}); halving them to find the \
             line"
        )));
        Ok(Step::Read(0))
    }

    /// Ingest did not take rows (every refusal but a typed one, a busy or failed ingest, rows that cannot be
    /// opened): the rank waits, nothing is left out, and the next try is one put of one line, after a wait that
    /// starts at 1 s and doubles to 30 s, each drawn at random between half of it and all of it.
    fn sink_refuses(&mut self, why: &str) {
        self.suspect = None;
        let (since, tries, wait) = match &self.wait {
            Some(wait) => (wait.since, wait.tries + 1, (wait.wait * 2).min(MAX_BACKOFF)),
            None => (std::time::SystemTime::now(), 1, FIRST_WAIT),
        };
        self.wait = Some(SinkWait {
            since,
            tries,
            wait,
            due: Instant::now() + jittered(wait),
        });
        self.say(
            "ingest-refuses",
            format!("ingest does not take its rows now ({why}); it waits and tries again, and nothing is left out"),
        );
        self.note_wait();
    }

    fn note_wait(&self) {
        let Some(wait) = &self.wait else { return };
        self.note(Some(format!(
            "waits: ingest refuses rows (since {}, {} tries); nothing is left out, and one line is tried again in \
             {:.1} s",
            utc(wait.since),
            wait.tries,
            wait.due.saturating_duration_since(Instant::now()).as_secs_f64()
        )));
    }

    /// One line that ingest refused alone, by a typed refusal (its rows are at fault and would be refused again
    /// unchanged): passed over, left out and counted, and its offset stored at once.
    async fn leave_out(&mut self, start: u64, end: u64, line: &[u8], why: &str) -> Result<Step, String> {
        self.fingerprint.feed(line);
        self.left_out += 1;
        self.read_to = end;
        self.no_newline_until = end;
        self.suspect = None;
        self.say(
            "refused-line",
            format!("a line at byte {start} whose rows ingest refuses ({why}) is left out"),
        );
        self.note(Some(format!(
            "the line at byte {start} is left out: ingest refuses its rows ({why})"
        )));
        // A batch of no row that claims the line, skipped whole, as the gzip form claims a member whose line was
        // refused (until Dec 6, 2026 it claimed no byte, and the line was in no batch). Ingest's ledger holds the line's
        // finding `refused` from its put alone.
        let metadata = self.metadata(start, end, &[], None, json!([[start, end]]));
        let empty = RecordBatch::new_empty(crate::convert::schema());
        match self.put(empty, metadata).await {
            Ok(()) => {}
            Err(SinkError::Refused(_)) => return Ok(Step::Read(end - start)),
            Err(_) => return Ok(Step::IngestWaits),
        }
        self.push_pending(end, None);
        if self.flush_now().await.is_err() && self.wait.is_some() {
            return Ok(Step::IngestWaits);
        }
        Ok(Step::Read(end - start))
    }

    /// What a send's error makes of the pass: a typed refusal of one line leaves it out, of several lines halves
    /// them; anything else waits.
    async fn after_refusal(&mut self, error: SinkError, start: u64, data: &[u8]) -> Result<Step, String> {
        let end = start + data.len() as u64;
        match error {
            SinkError::Refused(why) if data.iter().filter(|byte| **byte == b'\n').count() == 1 => {
                self.leave_out(start, end, data, &why).await
            }
            SinkError::Refused(why) => self.refused(start, end, &why),
            _ => Ok(Step::IngestWaits),
        }
    }

    /// Reads from the offset through the pass's handle, converts what it read, and sends it.
    async fn read_and_send(&mut self, file: std::fs::File, sig: FileSig) -> Result<Step, String> {
        if self.gzip {
            return self.read_and_send_members(file, sig).await;
        }
        let mut file = file;
        if let Some((start, end)) = self.suspect.filter(|(start, _)| *start == self.read_to) {
            return self.halve(file, start, end).await;
        }
        // Never past a stretch known to hold a refused line: it is halved when the offset reaches it.
        let limit = match self.suspect {
            Some((start, _)) if self.read_to < start => start,
            _ => sig.len,
        };
        let (offset, nl, fingerprint) = (self.read_to, self.no_newline_until, self.fingerprint.clone());
        let (batch_bytes, max_line) = (self.config.batch_bytes as u64, self.config.max_line_bytes);
        // While ingest is waited on, a try is one line.
        let lines = if self.wait.is_some() {
            1
        } else {
            self.config.batch_lines
        };
        let read = self
            .blocking(move || read_from(&mut file, offset, limit, nl, batch_bytes, lines, max_line, fingerprint))
            .await?
            .map_err(|error| format!("{}: {error}", self.name.file))?;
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
                    .pass_over(
                        end,
                        fingerprint,
                        json!([[offset, end]]),
                        "a line longer than the reader takes",
                    )
                    .await;
            }
            Read::Lines(data) => data,
        };
        let (chunk, data) = self.convert(data, lines).await?;
        if chunk.consumed == 0 {
            self.no_newline_until = self.read_to + data.len() as u64;
            return Ok(Step::CaughtUp);
        }
        let start = self.read_to;
        let consumed = chunk.consumed as u64;
        let sent = data.clone();
        match self.send_lines(chunk, data).await? {
            Ok(_) => Ok(Step::Read(consumed)),
            Err(error) => self.after_refusal(error, start, &sent).await,
        }
    }

    /// The gzip form's pass (see the module): whole members from the offset read through the pass's handle, their
    /// lines converted and sent, and the offset moved to the members' end once the put is taken.
    async fn read_and_send_members(&mut self, file: std::fs::File, sig: FileSig) -> Result<Step, String> {
        let mut file = file;
        let (offset, size) = (self.read_to, sig.len);
        let lines = if self.wait.is_some() {
            1
        } else {
            self.config.batch_lines
        };
        let (batch_bytes, max_line) = (self.config.batch_bytes, self.config.max_line_bytes);
        let mut fingerprint = self.fingerprint.clone();
        let (read, fingerprint) = self
            .blocking(move || -> std::io::Result<(gz::MembersRead, Fingerprint)> {
                let read = gz::read_members(
                    &mut file,
                    offset,
                    size,
                    Some(batch_bytes),
                    Some(lines),
                    false,
                    gz::MEMBER_MOST_BYTES,
                )?;
                if read.end > offset {
                    feed_range(&mut file, offset, read.end, &mut fingerprint)?;
                }
                Ok((read, fingerprint))
            })
            .await?
            .map_err(|error| format!("{}: {error}", self.name.file))?;
        if read.end <= offset {
            // A member not complete yet: no new line, until the file changes.
            self.no_newline_until = size;
            return Ok(Step::CaughtUp);
        }
        let end = read.end;
        // The record proof (lane S2): every line's place and hash, the lines past `max_line` left out of what is
        // converted (as `gz::without_long_lines` leaves them out) and skipped.
        let places = member_places(&read);
        let mut data = Vec::with_capacity(read.data.len());
        let mut given = Vec::with_capacity(places.len());
        let mut long = 0u64;
        for (index, line) in read.data.split_inclusive(|byte| *byte == b'\n').enumerate() {
            if line.len() as u64 > max_line {
                long += 1;
            } else {
                data.extend_from_slice(line);
                given.push(index);
            }
        }
        if long > 0 {
            self.say(
                "oversize",
                format!("a line of more than {max_line} bytes in the members at byte {offset} is left out"),
            );
        }
        if data.is_empty() {
            self.left_out += long;
            let skipped: Vec<Value> = read.units.iter().map(|unit| json!([unit.start, unit.end])).collect();
            return self
                .pass_over(
                    end,
                    fingerprint,
                    Value::Array(skipped),
                    "gzip members that hold no line",
                )
                .await;
        }
        let count = data.iter().filter(|byte| **byte == b'\n').count();
        let (chunk, data) = self.convert(data, count.max(1)).await?;
        let start = self.read_to;
        let source_id = self.source_id().await?;
        let empty: Vec<(u64, u64)> = read
            .units
            .iter()
            .filter(|unit| unit.lines == 0)
            .map(|unit| (unit.start, unit.end))
            .collect();
        let (batch, others, skipped) = with_proof(
            chunk.converted.batch,
            &chunk.converted.row_lines,
            &places,
            &given,
            &empty,
            self.key.rank,
        );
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
        let budget = self.budget(data.len()).await?;
        let metadata = self.metadata(start, end, &steps, Some(&source_id), skipped);
        match self.put(batch, metadata).await {
            Ok(()) => {}
            Err(SinkError::Refused(why)) => {
                return self
                    .members_line_by_line(
                        start,
                        end,
                        data,
                        &places,
                        &given,
                        &empty,
                        &source_id,
                        fingerprint,
                        long,
                        &why,
                    )
                    .await;
            }
            Err(_) => return Ok(Step::IngestWaits),
        }
        self.fingerprint = fingerprint;
        self.read_to = end;
        self.no_newline_until = end;
        self.skipped += chunk.converted.lines_skipped;
        self.left_out += chunk.converted.lines_left_out + others + long;
        self.push_pending(end, Some(budget));
        self.progress.rank(&self.key, &self.name.file, |rank| {
            rank.bytes_read = end;
            rank.problem = None;
        });
        Ok(Step::Read(end - start))
    }

    /// A typed refusal of the lines of members `[start, end)`: each line is put alone, in a batch of metadata version 3
    /// that claims its member, the member's other lines skipped by index (`[start, end, line]`). A line refused alone is
    /// left out and counted. A member whose last put was refused, or none of whose lines is put (all left out, or past
    /// the cap), and a member of no text, is claimed on a batch of no row that skips it whole. No line is claimed twice
    /// as a row, and every member is claimed. Then the offset moves to the members' end, stored at once.
    ///
    /// Every line of a member claims the member's bytes, so several batches end where it ends: no pending batch is pushed
    /// before the members' end, so no acknowledgement of a line moves the offset, and ingest counts a refusal by where
    /// its batch begins (the line's place, `refused_batches`), so each line refused counts once and the same line put
    /// again does not. Any other refusal, and a conversion that fails or a stop, gives the rows up (`rows_failed`):
    /// the members are read again from the offset stored, on new rows, whose acknowledgements are the only ones read
    /// from then on, so no acknowledgement of these puts can store the offset of the members read again. A member
    /// claimed whole by a batch of no row after some of its lines were stored keeps their receipts: a unit skipped whole
    /// says only that the batch sends no row of it (`proof::check_tiling`).
    #[allow(clippy::too_many_arguments)]
    async fn members_line_by_line(
        &mut self,
        start: u64,
        end: u64,
        data: Vec<u8>,
        places: &[LinePlace],
        given: &[usize],
        empty: &[(u64, u64)],
        source_id: &str,
        fingerprint: Fingerprint,
        long: u64,
        why: &str,
    ) -> Result<Step, String> {
        self.note(Some(format!(
            "ingest refused the lines of the gzip members at bytes {start} to {end} for their rows ({why}); they \
             are put one at a time"
        )));
        let (mut skipped, mut left_out) = (0u64, long);
        // Each place's line, none for a line past the cap; and the units in the file's order, each with its places.
        let mut text: Vec<Option<&[u8]>> = vec![None; places.len()];
        for (line, index) in data.split_inclusive(|byte| *byte == b'\n').zip(given) {
            text[*index] = Some(line);
        }
        let mut units: Vec<(u64, u64, std::ops::Range<usize>)> =
            empty.iter().map(|(from, to)| (*from, *to, 0..0)).collect();
        let mut at = 0;
        while at < places.len() {
            let unit = (places[at].start, places[at].end);
            let next = at
                + places[at..]
                    .iter()
                    .take_while(|place| (place.start, place.end) == unit)
                    .count();
            units.push((unit.0, unit.1, at..next));
            at = next;
        }
        units.sort_unstable_by_key(|(from, _, _)| *from);
        for (from, to, range) in units {
            let member = &places[range.clone()];
            let mut claimed = false;
            for (index, line) in text[range].iter().enumerate() {
                let Some(line) = line else { continue };
                let (chunk, _) = match self.convert(line.to_vec(), 1).await {
                    Ok(converted) => converted,
                    Err(error) => {
                        self.rows_failed(&error);
                        return Err(error);
                    }
                };
                let (batch, others, member_skipped) = with_proof(
                    chunk.converted.batch,
                    &chunk.converted.row_lines,
                    member,
                    &[index],
                    &[],
                    self.key.rank,
                );
                skipped += chunk.converted.lines_skipped;
                left_out += chunk.converted.lines_left_out + others;
                if batch.num_rows() == 0 {
                    continue;
                }
                let steps = training_steps(&batch);
                let metadata = self.metadata(from, to, &steps, Some(source_id), member_skipped);
                match self.put(batch, metadata).await {
                    Ok(()) => claimed = true,
                    Err(SinkError::Refused(why)) => {
                        left_out += 1;
                        claimed = false;
                        self.say(
                            "refused-line",
                            format!(
                                "a line of the gzip members at byte {start} whose rows ingest refuses ({why}) is left out"
                            ),
                        );
                    }
                    // The rows are given up (`put` went through `rows_failed`).
                    Err(_) => return Ok(Step::IngestWaits),
                }
            }
            // A member whose last put was refused, or that had none, is claimed whole on a batch of no row, so that
            // these rows (new after a refusal) hold a claim of its end: the members' last end is what the offset
            // moves to, once an acknowledgement on these rows covers it.
            if !claimed {
                let metadata = self.metadata(from, to, &[], None, json!([[from, to]]));
                match self
                    .put(RecordBatch::new_empty(crate::convert::schema()), metadata)
                    .await
                {
                    Ok(()) => {}
                    Err(SinkError::Refused(why)) => {
                        self.rows_failed(&why);
                        return Ok(Step::IngestWaits);
                    }
                    Err(_) => return Ok(Step::IngestWaits),
                }
            }
        }
        // The last put claimed the members' end on these rows, at the highest position yet: only an acknowledgement
        // after it is stored takes this entry, and the flush now is that.
        self.fingerprint = fingerprint;
        self.read_to = end;
        self.no_newline_until = end;
        self.skipped += skipped;
        self.left_out += left_out;
        self.push_pending(end, None);
        if self.flush_now().await.is_err() && self.wait.is_some() {
            return Ok(Step::IngestWaits);
        }
        self.progress
            .rank(&self.key, &self.name.file, |rank| rank.bytes_read = end);
        Ok(Step::Read(end - start))
    }

    /// The stretch `[start, end)` holds a line whose rows ingest refuses (a typed refusal): its first half of
    /// lines is sent; taken, the line is in the second half; refused by a typed refusal, in the first. A stretch of
    /// one line is put alone: refused by a typed refusal, it is left out. A refusal that is not typed abandons the
    /// halving, and the rank waits. No probe is flushed: a half taken is stored with the rest.
    async fn halve(&mut self, mut file: std::fs::File, start: u64, end: u64) -> Result<Step, String> {
        let data = self
            .blocking(move || read_range(&mut file, start, end))
            .await?
            .map_err(|error| format!("{}: {error}", self.name.file))?;
        let ends: Vec<usize> = data
            .iter()
            .enumerate()
            .filter(|(_, byte)| **byte == b'\n')
            .map(|(at, _)| at + 1)
            .collect();
        let (half, lines) = if ends.len() <= 1 {
            self.suspect = None;
            (data, 1)
        } else {
            (data[..ends[ends.len() / 2 - 1]].to_vec(), ends.len() / 2)
        };
        let (chunk, half) = self.convert(half, lines).await?;
        let consumed = chunk.consumed as u64;
        let sent = half.clone();
        match self.send_lines(chunk, half).await? {
            Ok(_) => {
                if self.suspect.is_some() {
                    self.suspect = Some((start + consumed, end));
                }
                Ok(Step::Read(consumed))
            }
            Err(error) => self.after_refusal(error, start, &sent).await,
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

    /// Moves the offset past bytes that send no row (a line left out): a batch of no row over them, each of their
    /// units skipped whole (`skipped`, as the SDK's sender names a unit with no row), stored at once.
    async fn pass_over(
        &mut self,
        end: u64,
        fingerprint: Fingerprint,
        skipped: Value,
        why: &str,
    ) -> Result<Step, String> {
        let start = self.read_to;
        self.flush_now().await?;
        let empty = RecordBatch::new_empty(crate::convert::schema());
        let metadata = self.metadata(start, end, &[], None, skipped);
        if let Err(error) = self.put(empty, metadata).await {
            return Err(error.to_string());
        }
        self.fingerprint = fingerprint;
        self.read_to = end;
        self.no_newline_until = end;
        self.push_pending(end, None);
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
        // A look owed and not started (no I/O permit free: many ranks woken by one change of the folder) is come back
        // for on the clock: parked, nothing else would bring it, and an end marker would go unread.
        let look_owed = self.looked_at.is_none() && self.looking.is_none();
        !self.pending.is_empty() || self.looking.is_some() || self.suspect.is_some() || self.wait.is_some() || look_owed
    }

    /// Follows the file until `stop` is set, and gives back the rows still open (at shutdown, kept until ingest has
    /// stopped).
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
            // Ingest does not take rows now: the next try comes when its wait is over, on the clock, whatever the
            // listing says meanwhile.
            // A poll at most, so the beat and the end are handed on meanwhile; once it is over and the pass found
            // nothing to put (a file gone, no line yet), the follower parks as below, never in a loop.
            if let Some(due) = self.wait.map(|wait| wait.due) {
                let now = Instant::now();
                if due > now {
                    let until = due.min(now + self.config.poll.max(Duration::from_millis(10)));
                    tokio::select! {
                        _ = stopped(&mut stop) => break,
                        _ = tokio::time::sleep_until(tokio::time::Instant::from_std(until)) => {}
                    }
                    continue;
                }
            }
            // Without a listing's changes (a follower made alone), every poll is a look, as before.
            let timed = failed || self.busy() || self.changes.is_none();
            let mut job = self.looking.take();
            let mut changes = self.changes.take();
            let mut gone = false;
            let mut by_change = false;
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
                } => {
                    by_change = true;
                    Some(None)
                }
            };
            if !gone {
                self.changes = changes;
            }
            if by_change {
                // The listing saw the records file or a file beside it change: the next pass looks beside the file
                // whatever its poll says. Without it, a change that came within the poll of the last look (an end
                // marker written soon after the last rows were read) found no look due, and the follower parked
                // again on its old look; a closed session's records file never changes again, so it stayed so.
                self.looked_at = None;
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

#[cfg(test)]
mod gzip_first_line_tests {
    use super::*;

    /// A member as the SDK's sink writes one (`sink.gzip_member`).
    fn member(text: &[u8]) -> Vec<u8> {
        let mut compress = flate2::Compress::new(flate2::Compression::new(6), false);
        let mut body = Vec::with_capacity(text.len() + 1024);
        compress
            .compress_vec(text, &mut body, flate2::FlushCompress::Finish)
            .unwrap();
        let mut out = vec![
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 0x08, 0x00, b'T', b'Q', 0x04, 0x00,
        ];
        out.extend_from_slice(&((20 + body.len() + 8) as u32).to_le_bytes());
        out.extend_from_slice(&body);
        let mut crc = flate2::Crc::new();
        crc.update(text);
        out.extend_from_slice(&crc.sum().to_le_bytes());
        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
        out
    }

    fn attempt_of(bytes: &[u8]) -> (Option<i64>, bool) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("first.rank0.jsonl.gz");
        std::fs::write(&path, bytes).unwrap();
        let (found, read) = first_line_attempt(&path, super::super::file_stamp, None).unwrap();
        assert!(read);
        (found.attempt, found.complete)
    }

    #[test]
    fn the_first_line_s_attempt_is_read_from_the_first_complete_member() {
        let first = member(b"{\"run_id\":\"r\",\"rank\":0,\"attempt\":7,\"step\":0}\n{\"attempt\":8}\n");
        let second = member(b"{\"run_id\":\"r\",\"rank\":0,\"attempt\":9,\"step\":1}\n");
        // Complete: its first line's attempt.
        assert_eq!(attempt_of(&[first.clone(), second.clone()].concat()), (Some(7), true));
        // Not complete yet: no attempt, and read again later.
        assert_eq!(attempt_of(&first[..first.len() - 3]), (None, false));
        // A cut first member with a member after it: the first line is the cut line, which names no attempt.
        assert_eq!(attempt_of(&[&first[..10], &second[..]].concat()), (None, true));
    }
}
