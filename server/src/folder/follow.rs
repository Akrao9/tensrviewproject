//! Following one rank's records file (sections 1.1, 1.4, 5, 6 and 10's F4): read from the saved offset, convert,
//! hand the rows on, and move the offset only once they are stored.
//!
//! **The rule F4 rests on.** A batch is sent with its stream position after it (`end_byte_offset`); ingest
//! acknowledges a position only once every row up to it is stored. The offset object is written from an
//! acknowledgement and from nothing else, with the file offset, identity and counts the reader had when it
//! read the bytes that position ends. After a stop the reader starts again at the saved offset, and the rows
//! between that offset and what is stored are sent again and dropped by the step watermark (and the `seq`
//! watermark), which a restarted ingest reads back from the store. So no step is lost (the offset is never
//! past what is stored) and none is stored twice (the watermark).
//!
//! **Stream positions.** A stream's positions are the file's offsets plus a base that only grows: when the file
//! is read again from byte 0 (truncated, or replaced under its name) the base moves past every position sent,
//! so the stream's acknowledgements never go back (ingest keeps the larger of a stream's offsets) and one
//! stream serves the rank until the folder says it ended. An acknowledgement of a position from before the
//! file was read again moves no offset.
//!
//! **Files that change under the reader.** At each look the file's size and its device and inode are read:
//! a file shorter than what was read, or another inode, has its bytes before the offset compared with what was
//! read, and is read again from byte 0 when they differ (a copy of the same bytes goes on; the step watermark
//! drops what is stored). A file rewritten in place to the same or a larger size is not seen while it is
//! followed, as the sender does not see it; a restart sees it by the offset object's identity. A file that
//! vanishes is said once and looked for at each look: its stream stays open, and a file that comes back is
//! compared as above. A last line with no newline is never read: the writer may be in the middle of it, and
//! the next session's sink gives it its newline (`killed_job_torn_tail_then_a_new_session`). Only polling is
//! used (no inotify or kqueue), which also sees a file written on another machine of a network filesystem.
//!
//! **The end.** Once every complete line is sent, the end marker and the stop notice are read against the
//! file's size at every look and handed on (`FolderSink::end`: the end, or none once neither matches); the
//! first look that finds one closes the rank's rows, which stores what they hold, and moves the offset to the
//! last position acknowledged. Every batch carries `end_version: 1` (section 9). A file that grows past the size
//! its end was read at, or whose end is gone (a new session removes it), says none and is followed again.
//!
//! **Beats.** After the rank's backlog has first been read to its end, the beat file's bytes are handed on at
//! every look, once a poll (`FolderSink::beat`; the sink tells a beat from a look that saw none). Not before: a
//! beat names its session's attempt, and that attempt placed before the file's older attempts' rows had been
//! read would be placed ahead of them. Whether liveness is judged is said from the first look, before the backlog
//! is read, and whenever it changes.

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::sync::{watch, Semaphore};

use super::beside::{read_beat_bytes, read_end, FolderEnd};
use super::names::{RecordsName, MANIFEST_SUFFIX};
use super::offset::{self, read_full, Fingerprint, Identity, Offsets, Resume, Saved, OFFSET_VERSION};
use super::sink::{FolderSink, RankKey, RankRows};
use super::Progress;
use crate::convert::{convert_chunk, Chunk, BATCH_SCHEMA_VERSION};

/// The end message's version on every batch of the folder's streams (section 9, Q15 a).
pub const END_VERSION: i64 = 1;
/// The largest manifest sent on a stream, as the sender's `manifest.MANIFEST_SEND_BYTES`.
pub const MANIFEST_SEND_BYTES: usize = 60_000;
/// The longest wait between two tries after a stream or a read failed.
pub const MAX_BACKOFF: Duration = Duration::from_secs(30);

/// How a rank's file is read.
#[derive(Clone, Debug)]
pub struct ReadConfig {
    /// The most lines a batch holds.
    pub batch_lines: usize,
    /// The most bytes of lines a batch holds, but for one line read whole past it. At most 256 MiB
    /// (`convert::convert_lines`).
    pub batch_bytes: usize,
    /// The most bytes read and not yet acknowledged before the reader waits for an acknowledgement.
    pub max_unacked_bytes: u64,
    /// The time between two looks once the file is read to its end.
    pub poll: Duration,
}

/// What one pass did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Bytes read and sent; more may be there.
    Read(u64),
    /// Every complete line is sent; nothing more to read now.
    CaughtUp,
    /// Too much is read and not acknowledged: waiting for an acknowledgement.
    Waiting,
    /// The folder says the rank ended; its stream is closed.
    Ended,
    /// The file is not there.
    Vanished,
}

struct Pending {
    position: u64,
    epoch: u64,
    offset: u64,
    identity: Identity,
    skipped: u64,
    left_out: u64,
}

/// One rank's records file, followed.
pub struct Follower<S: FolderSink, O: Offsets> {
    pub key: RankKey,
    name: RecordsName,
    folder: PathBuf,
    path: PathBuf,
    file_name: String,
    sink: Arc<S>,
    offsets: Arc<O>,
    permits: Arc<Semaphore>,
    config: ReadConfig,
    progress: Progress,
    /// Why liveness cannot be judged on this folder, when it cannot (its filesystem's type).
    folder_not_checked: Option<String>,
    started: bool,
    stream: Option<S::Rows>,
    stream_fresh: bool,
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
    file_id: Option<(u64, u64)>,
    ended: Option<u64>,
    caught_up_once: bool,
    last_look: Option<Instant>,
    /// What was said of the rank's liveness: `Some(None)` judged, `Some(Some(why))` not.
    liveness: Option<Option<String>>,
    vanished: bool,
    said: HashSet<String>,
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

/// Reads the complete lines from `offset` (a window of `batch_bytes`, grown only for one line longer than it)
/// and converts them; the bytes they took are returned with the chunk, for the fingerprint.
pub fn read_chunk(
    path: &Path,
    offset: u64,
    run_id: &str,
    batch_lines: usize,
    batch_bytes: usize,
) -> Result<(Chunk, Vec<u8>), String> {
    use std::io::{Seek, SeekFrom};
    let failed = |error: std::io::Error| format!("{}: {error}", path.display());
    let mut file = std::fs::File::open(path).map_err(failed)?;
    file.seek(SeekFrom::Start(offset)).map_err(failed)?;
    let mut data = vec![0u8; batch_bytes];
    let read = read_full(&mut file, &mut data).map_err(failed)?;
    data.truncate(read);
    if read == batch_bytes && !data.contains(&b'\n') {
        // One line longer than a batch: read through its newline, if it has come (`flight.read_lines`).
        let mut more = vec![0u8; 1024 * 1024];
        loop {
            let got = read_full(&mut file, &mut more).map_err(failed)?;
            if got == 0 {
                break;
            }
            match more[..got].iter().position(|byte| *byte == b'\n') {
                Some(at) => {
                    data.extend_from_slice(&more[..=at]);
                    break;
                }
                None => data.extend_from_slice(&more[..got]),
            }
        }
    }
    let chunk = convert_chunk(&data, run_id, batch_lines, batch_bytes).map_err(|error| error.to_string())?;
    data.truncate(chunk.consumed);
    Ok((chunk, data))
}

/// The run manifest `<run_id>.run.json` of the folder, as the sender sends it on rank 0's streams
/// (`manifest.manifest_to_send`): whole when small enough, else without its `config`, else none.
pub fn manifest_to_send(folder: &Path, run_id: &str) -> Option<Value> {
    let path = folder.join(format!("{run_id}{MANIFEST_SUFFIX}"));
    if std::fs::metadata(&path).ok()?.len() > 16 * 1024 * 1024 {
        return None;
    }
    let Value::Object(whole) = serde_json::from_slice(&std::fs::read(path).ok()?).ok()? else {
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

impl<S: FolderSink, O: Offsets> Follower<S, O> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        key: RankKey,
        name: RecordsName,
        folder: PathBuf,
        sink: Arc<S>,
        offsets: Arc<O>,
        permits: Arc<Semaphore>,
        config: ReadConfig,
        progress: Progress,
        folder_not_checked: Option<String>,
    ) -> Self {
        let file_name = format!("{}.jsonl", name.stem());
        Self {
            key,
            path: folder.join(&file_name),
            name,
            folder,
            file_name,
            sink,
            offsets,
            permits,
            config,
            progress,
            folder_not_checked,
            started: false,
            stream: None,
            stream_fresh: false,
            epoch: 0,
            base: 0,
            read_to: 0,
            sent_position: 0,
            fingerprint: Fingerprint::default(),
            skipped: 0,
            left_out: 0,
            pending: VecDeque::new(),
            stored: None,
            file_id: None,
            ended: None,
            caught_up_once: false,
            last_look: None,
            liveness: None,
            vanished: false,
            said: HashSet::new(),
        }
    }

    /// The records file's name.
    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    /// The bytes of the file read so far, and the offset last stored.
    pub fn read_to(&self) -> u64 {
        self.read_to
    }

    pub fn stored_offset(&self) -> Option<u64> {
        self.stored
            .as_ref()
            .filter(|(epoch, _)| *epoch == self.epoch)
            .map(|(_, saved)| saved.offset)
    }

    /// Whether a stream is open.
    pub fn has_stream(&self) -> bool {
        self.stream.is_some()
    }

    /// The open stream, given up (at shutdown: kept open until ingest has stopped, so its end is never read
    /// as the rank's).
    pub fn into_stream(self) -> Option<S::Rows> {
        self.stream
    }

    fn say(&mut self, kind: &str, line: String) {
        if self.said.insert(kind.to_string()) {
            eprintln!("tensorquill-server: {}: {line}", self.file_name);
        }
    }

    fn position(&self, offset: u64) -> u64 {
        self.base + offset
    }

    /// Reads the saved offset (or keeps the one last stored) and where to read from.
    async fn start(&mut self) {
        let saved = match &self.stored {
            Some((_, saved)) => Some(saved.clone()),
            None => match self.offsets.read(&self.file_name).await {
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
        let path = self.path.clone();
        let resume = tokio::task::spawn_blocking(move || offset::resume(&path, saved.as_ref()))
            .await
            .unwrap_or_else(|_| Resume::start());
        if let Some(why) = &resume.not_taken {
            self.say("resume", format!("read again from its start: {why}"));
        }
        self.read_to = resume.offset;
        self.fingerprint = resume.fingerprint;
        self.skipped = resume.lines_skipped;
        self.left_out = resume.lines_left_out;
        self.stored = (resume.offset > 0 || self.stored.is_some()).then(|| {
            (
                self.epoch,
                Saved {
                    version: OFFSET_VERSION,
                    records_file: self.file_name.clone(),
                    offset: resume.offset,
                    head: self.fingerprint.identity().head,
                    tail: self.fingerprint.identity().tail,
                    lines_skipped: self.skipped,
                    lines_left_out: self.left_out,
                },
            )
        });
        self.started = true;
        self.progress.rank(&self.key, &self.file_name, |rank| {
            rank.bytes_read = resume.offset;
            rank.bytes_stored = resume.offset;
            rank.lines_skipped = resume.lines_skipped;
            rank.lines_left_out = resume.lines_left_out;
        });
        // The counts kept across a restart (Q13 a) are said at once, not only at the next line counted.
        if resume.lines_skipped > 0 || resume.lines_left_out > 0 {
            self.sink
                .lines_counted(&self.key, resume.lines_skipped, resume.lines_left_out)
                .await;
        }
    }

    /// Reads the file again from byte 0 on the same stream (see the module).
    fn read_again(&mut self, why: &str) {
        self.say(
            &format!("again-{}", self.epoch),
            format!("read again from its start: {why}"),
        );
        self.epoch += 1;
        self.base = self.sent_position + 1;
        self.read_to = 0;
        self.fingerprint = Fingerprint::default();
        self.skipped = 0;
        self.left_out = 0;
        self.ended = None;
        self.progress.rank(&self.key, &self.file_name, |rank| {
            rank.bytes_read = 0;
            rank.bytes_stored = 0;
        });
    }

    /// After a stream that failed: what was sent and not stored is sent again from the offset last stored, on a
    /// new stream.
    fn stream_failed(&mut self, why: &str) {
        self.say(
            "stream",
            format!("its stream ended ({why}); sent again from the offset stored"),
        );
        self.stream = None;
        self.pending.clear();
        self.epoch += 1;
        self.base = self.sent_position + 1;
        if let Some((epoch, _)) = &mut self.stored {
            *epoch = self.epoch;
        }
        self.started = false;
    }

    async fn ensure_stream(&mut self) -> Result<(), String> {
        if self.stream.is_none() {
            self.stream = Some(self.sink.rows(&self.key).await?);
            self.stream_fresh = true;
        }
        Ok(())
    }

    async fn send(&mut self, batch: arrow::record_batch::RecordBatch, mut metadata: Value) -> Result<(), String> {
        if let Err(error) = self.ensure_stream().await {
            return Err(format!("its stream cannot be opened: {error}"));
        }
        if std::mem::take(&mut self.stream_fresh) && self.key.rank == 0 {
            let folder = self.folder.clone();
            let run_id = self.key.run_id.clone();
            if let Ok(Some(manifest)) = tokio::task::spawn_blocking(move || manifest_to_send(&folder, &run_id)).await {
                metadata["run_manifest"] = manifest;
            }
        }
        let stream = self.stream.as_mut().expect("opened above");
        if let Err(error) = stream.put(batch, metadata).await {
            self.stream_failed(&error);
            return Err(error);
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

    fn push_pending(&mut self, position: u64) {
        self.sent_position = self.sent_position.max(position);
        self.pending.push_back(Pending {
            position,
            epoch: self.epoch,
            offset: self.read_to,
            identity: self.fingerprint.identity(),
            skipped: self.skipped,
            left_out: self.left_out,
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
            records_file: self.file_name.clone(),
            offset: done.offset,
            head: done.identity.head,
            tail: done.identity.tail,
            lines_skipped: done.skipped,
            lines_left_out: done.left_out,
        };
        let counts_moved = self.stored.as_ref().is_none_or(|(_, old)| {
            (old.lines_skipped, old.lines_left_out) != (saved.lines_skipped, saved.lines_left_out)
        });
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
        if counts_moved {
            self.sink
                .lines_counted(&self.key, saved.lines_skipped, saved.lines_left_out)
                .await;
        }
        self.progress.rank(&self.key, &self.file_name, |rank| {
            rank.bytes_stored = saved.offset;
            rank.lines_skipped = saved.lines_skipped;
            rank.lines_left_out = saved.lines_left_out;
        });
        self.stored = Some((self.epoch, saved));
    }

    /// Takes the acknowledgement already there, without waiting.
    pub async fn take_acks(&mut self) {
        let Some(rows) = self.stream.as_mut() else { return };
        match rows.acknowledged() {
            Ok(Some(position)) => self.take_ack(position).await,
            Ok(None) => {}
            Err(error) => self.stream_failed(&error),
        }
    }

    /// Waits for acknowledgements until everything sent is acknowledged or `within` has passed.
    pub async fn settle(&mut self, within: Duration) {
        let deadline = Instant::now() + within;
        loop {
            self.take_acks().await;
            if self.pending.is_empty() || self.stream.is_none() || Instant::now() >= deadline {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    fn unacknowledged(&self) -> u64 {
        self.read_to.saturating_sub(self.stored_offset().unwrap_or(0))
    }

    /// One look at the file: at most one batch read and sent, or the end read, or the beat looked at.
    pub async fn pass(&mut self) -> Result<Step, String> {
        if !self.started {
            self.start().await;
        }
        self.take_acks().await;
        if !self.started {
            return Err("its stream failed".to_string());
        }
        // Every look at the folder is made off the async threads, which the read API shares: a network
        // filesystem that hangs holds a blocking thread, never the runtime.
        let path = self.path.clone();
        let metadata = tokio::task::spawn_blocking(move || std::fs::metadata(path))
            .await
            .map_err(|error| error.to_string())?;
        let metadata = match metadata {
            Ok(metadata) => metadata,
            Err(error) => {
                if !self.vanished {
                    self.vanished = true;
                    eprintln!(
                        "tensorquill-server: {}: cannot be read ({error}); looked for again",
                        self.file_name
                    );
                }
                self.progress
                    .rank(&self.key, &self.file_name, |rank| rank.present = false);
                return Ok(Step::Vanished);
            }
        };
        if std::mem::take(&mut self.vanished) {
            eprintln!("tensorquill-server: {}: is back", self.file_name);
        }
        let size = metadata.len();
        let id = file_id(&metadata);
        self.progress.rank(&self.key, &self.file_name, |rank| {
            rank.present = true;
            rank.bytes_present = size;
        });
        if size < self.read_to || (self.file_id.is_some() && id != self.file_id) {
            let (path, offset) = (self.path.clone(), self.read_to);
            let now = tokio::task::spawn_blocking(move || offset::read_fingerprint(&path, offset))
                .await
                .map_err(|error| error.to_string())?;
            let same = matches!(&now, Ok(Some(found)) if found.identity() == self.fingerprint.identity());
            if !same {
                let why = if size < self.read_to {
                    "it is shorter than what was read"
                } else {
                    "it was replaced"
                };
                self.read_again(why);
            }
        }
        self.file_id = id;
        if let Some(at) = self.ended {
            let (folder, name) = (self.folder.clone(), self.name.clone());
            let end = tokio::task::spawn_blocking(move || read_end(&folder, &name, size))
                .await
                .map_err(|error| error.to_string())?;
            if let (true, Some(end)) = (size == at, &end) {
                // Said at every look (the sink takes the same end again as nothing new).
                self.say_end(Some(end)).await;
                self.look_at_beat().await;
                return Ok(Step::Ended);
            }
            // Grown past its end, or its end is gone: a new session writes it, and it is followed again.
            self.ended = None;
            self.progress.rank(&self.key, &self.file_name, |rank| rank.ended = None);
            self.say_end(None).await;
        }
        if self.unacknowledged() >= self.config.max_unacked_bytes {
            // Too much held and not stored: asked for now, so the reader goes on once it is.
            if let Some(rows) = self.stream.as_mut() {
                match rows.flush().await {
                    Ok(Some(position)) => self.take_ack(position).await,
                    Ok(None) => {}
                    Err(error) => {
                        self.stream_failed(&error);
                        return Err(error);
                    }
                }
            }
            if self.unacknowledged() >= self.config.max_unacked_bytes {
                return Ok(Step::Waiting);
            }
        }
        if !self.caught_up_once {
            // Whether liveness is judged is said while the backlog is read too.
            self.look_at_beat().await;
        }
        if size > self.read_to {
            let permit = self
                .permits
                .clone()
                .acquire_owned()
                .await
                .map_err(|error| error.to_string())?;
            let (path, offset, run_id) = (self.path.clone(), self.read_to, self.key.run_id.clone());
            let (lines, bytes) = (self.config.batch_lines, self.config.batch_bytes);
            let read = tokio::task::spawn_blocking(move || {
                let read = read_chunk(&path, offset, &run_id, lines, bytes);
                drop(permit);
                read
            })
            .await
            .map_err(|error| error.to_string())??;
            let (chunk, data) = read;
            if chunk.consumed > 0 {
                let start = self.read_to;
                let end = start + chunk.consumed as u64;
                let metadata = self.metadata(start, end, &chunk.converted.training_steps);
                self.send(chunk.converted.batch, metadata).await?;
                self.fingerprint.feed(&data);
                self.read_to = end;
                self.skipped += chunk.converted.lines_skipped;
                self.left_out += chunk.converted.lines_left_out;
                self.push_pending(self.position(end));
                self.progress
                    .rank(&self.key, &self.file_name, |rank| rank.bytes_read = end);
                return Ok(Step::Read(chunk.consumed as u64));
            }
        }
        let first = !std::mem::replace(&mut self.caught_up_once, true);
        self.progress
            .rank(&self.key, &self.file_name, |rank| rank.caught_up = true);
        let (folder, name) = (self.folder.clone(), self.name.clone());
        let end = tokio::task::spawn_blocking(move || read_end(&folder, &name, size))
            .await
            .map_err(|error| error.to_string())?;
        if let Some(end) = end {
            return self.end(end, size).await;
        }
        self.say_end(None).await;
        if first {
            self.last_look = None; // caught up for the first time: the beat is handed on now, whatever the poll
        }
        self.look_at_beat().await;
        Ok(Step::CaughtUp)
    }

    /// The end the folder says (or none), handed on; a failure is said once and the next look says it again.
    async fn say_end(&mut self, end: Option<&FolderEnd>) {
        let (value, attempt) = (end.map(|end| &end.end), end.and_then(|end| end.attempt));
        if let Err(error) = self.sink.end(&self.key, value, attempt).await {
            self.say("end", format!("its end could not be handed on ({error})"));
        }
    }

    /// The folder says the rank ended: the end handed on, then the rows closed, which stores what they hold.
    async fn end(&mut self, end: FolderEnd, size: u64) -> Result<Step, String> {
        self.say_end(Some(&end)).await;
        self.ensure_stream()
            .await
            .map_err(|error| format!("its stream cannot be opened: {error}"))?;
        let rows = self.stream.take().expect("opened above");
        match rows.close().await {
            Ok(Some(position)) => self.take_ack(position).await,
            Ok(None) => {}
            Err(error) => {
                self.stream_failed(&error);
                return Err(error);
            }
        }
        self.pending.clear();
        self.ended = Some(size);
        self.progress
            .rank(&self.key, &self.file_name, |rank| rank.ended = Some(end.end.clone()));
        Ok(Step::Ended)
    }

    /// Whether the rank's liveness is judged, said when it changes; and the beat file's look handed on.
    async fn look_at_beat(&mut self) {
        if self.last_look.is_some_and(|at| at.elapsed() < self.config.poll) {
            return;
        }
        self.last_look = Some(Instant::now());
        let (folder, name) = (self.folder.clone(), self.name.clone());
        let bytes = tokio::task::spawn_blocking(move || read_beat_bytes(&folder, &name))
            .await
            .unwrap_or_default();
        let not_checked = match (&self.folder_not_checked, &bytes) {
            (Some(why), _) => Some(why.clone()),
            (None, None) => Some("no beat file beside the records file".to_string()),
            (None, Some(_)) => None,
        };
        if self.liveness.as_ref() != Some(&not_checked) {
            self.sink.liveness(&self.key, not_checked.as_deref()).await;
            self.progress
                .rank(&self.key, &self.file_name, |rank| rank.liveness = not_checked.clone());
            self.liveness = Some(not_checked.clone());
        }
        // The beat itself waits for the backlog (see the module); whether liveness is judged does not.
        let (true, None, Some(bytes)) = (self.caught_up_once, not_checked, bytes) else {
            return;
        };
        if let Err(error) = self.sink.beat(&self.key, &bytes).await {
            self.say("beat", format!("a beat could not be handed on ({error})"));
        }
    }

    /// Follows the file until `stop` is set, and gives back the rows still open (see [`Self::into_stream`]).
    pub async fn run(mut self, mut stop: watch::Receiver<bool>) -> Option<S::Rows> {
        let mut backoff = self.config.poll;
        loop {
            if *stop.borrow() {
                break;
            }
            let wait = match self.pass().await {
                Ok(Step::Read(_)) => {
                    backoff = self.config.poll;
                    continue;
                }
                Ok(_) => {
                    backoff = self.config.poll;
                    self.config.poll
                }
                Err(error) => {
                    self.say(&format!("error-{error}"), error);
                    backoff = (backoff * 2).min(MAX_BACKOFF);
                    backoff
                }
            };
            tokio::select! {
                _ = stop.changed() => {}
                _ = tokio::time::sleep(wait) => {}
            }
        }
        self.stream
    }
}
