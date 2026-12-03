//! The folder reader (`WAVE_AS_CONTRACT.md` sections 1, 3, 4, 6, 7 and 8; lane FR-2): `tensorquill-server
//! --records <DIR>` reads a folder of the SDK's rank files itself and stores what today's sender would store
//! for them, so a machine that only views needs no Python.
//!
//! - **The folder is read, never written** (section 1.1): nothing in it is opened for writing, created, renamed
//!   or removed. The offsets, the parts and the status files are in the derived store (section 1.2).
//! - **The listing** (section 1.1): the folder itself and not folders below it, read again every
//!   [`FolderConfig::list_interval`] (1 s, F6), so a rank that starts later is taken up. `<run_id>.rank<N>.jsonl`
//!   is a rank's records, followed by a [`follow::Follower`]; so is its gzip form `<run_id>.rank<N>.jsonl.gz`
//!   (`gz`, lane GZ), read a member at a time. Two files that name one rank (both forms, or `r.rank07.jsonl` beside
//!   `r.rank7.jsonl`): at a server's start the one written as the SDK writes it is read, the plain form before the
//!   gzip one; a file that comes later beside the one a follower already follows is not read until the server is
//!   restarted, whichever form it is, and is listed with a reason that says which file is read, and that it is so
//!   until a restart where a restart would read the other file, while the followed file's rows go on being stored;
//!   when the followed file is gone from the folder the reason says so, and nothing of the rank is read until a
//!   restart ([`list_following`]). A second writer's
//!   `<run_id>.rank<N>.<pid>.jsonl`
//!   is listed and never stored (section 7, Q12 a). A rank of 100,000 or more (`watchdog::MAX_RANKS`), or a
//!   run ID ingest does not take as a folder's name, is listed with the reason and nothing of it is read.
//! - **Following** (`follow`): from the offset saved in the store (`offset`), moved only once the rows are stored
//!   (F4). The folder is looked at every [`FolderConfig::list_interval`] (1 s, F6), as cheaply as what can change
//!   allows (`Watcher`): a full listing when the folder's own times change and every 30 s, otherwise one `stat` of
//!   each records file (every 5 s for one quiet for a minute). A follower is woken only by a change of its files.
//!   Measured (release, this M1 Pro, Nov 28, 2026, the server's defaults): 2,000 ranks whose files do not change use
//!   0.9% of a core (finished) and 0.6% (killed) after the first minute, the process 19 threads. A rank quiet for
//!   a minute that writes again has its new lines stored within the quiet look's 5 s, plus a poll (1 s), plus the
//!   flush (`--flush-seconds`, 10 s by default, or `--flush-steps` rows first), unless its beat file's rename (every 15 s) shows it first: 5.91 s
//!   was measured with a flush of 0.2 s.
//! - **Stamps too young to trust** (git's racy rule): a stamp is the size, the modification and change times and the
//!   inode of one `stat`. On a filesystem that keeps whole seconds (or FAT's 2 s), a file rewritten within the same
//!   step shows the same stamp, so a stamp whose modification or change time is not older than [`RACY_WITHIN`]
//!   (2 s, always: a filesystem's step cannot be read from it) is not trusted as unchanged: the folder is listed
//!   again at the next poll, and a rank's follower is woken at every poll for a look at its file's identity at the
//!   offset (68 KiB read, two SHA-256s), until the stamp is old enough. A rank that writes changes its size at
//!   every poll and has that look already, so this costs it nothing more; a rank that stops writing has the look
//!   at each poll for 2 s more. A clock of this machine behind the file server's makes stamps look young for that
//!   much longer; one ahead by more than 2 s loses the rule there (the 30 s comparison still holds).
//! - **The first open** (section 8, Q14 a with the owner's cap): each rank's file from its start, in file order;
//!   ranks side by side, converting on at most [`workers`] threads at once: half the cores the process may use,
//!   at least one, never more than there are ranks. Progress is kept per rank as bytes read, stored and present
//!   ([`Progress`]), for the read API to show while the rest converts. Nothing about the folder's size is read
//!   before the first listing, so the reader is taken up at once whatever the folder holds (F1).
//! - **Liveness** (sections 5.3 and 5.4): on a records folder whose filesystem is read as network, or whose type
//!   cannot be read, no rank's beat is judged (D6, Q10 a): each rank is said `not_checked` with the reason. On a
//!   local one a rank with no beat file is said so too, and a beat file's changes are handed on as heartbeats.
//!
//! [`run`] runs the reader until a stop, which it returns from within [`STOP_WITHIN`] whatever is hung, and gives
//! back the rows still open, for `main.rs` to drop once ingest has stopped.

pub mod beside;
pub mod follow;
pub mod gz;
pub mod names;
pub mod offset;
pub mod sha256;
pub mod sink;
pub mod store;
pub mod to_ingest_fr4;

use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::watch;

use crate::catalog::place::{filesystem_kind, FsKind};
use follow::{Follower, ReadConfig, Shared};
use names::{records_name, RecordsName};
use offset::Offsets;
use sink::{FolderSink, RankKey};

/// How often the folder's listing is read again (F6: every 1 s).
pub const DEFAULT_LIST_INTERVAL: Duration = Duration::from_secs(1);
/// How often a file read to its end is looked at again (F6: every 1 s).
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(1);
/// The most lines a batch holds: ingest's default part size, so a batch of a backlog is stored at once.
pub const DEFAULT_BATCH_LINES: usize = crate::ingest::DEFAULT_FLUSH_STEPS;
/// The most bytes of lines a batch holds, but for one line longer than it (FR-1: at most 256 MiB).
pub const DEFAULT_BATCH_BYTES: usize = 16 * 1024 * 1024;
/// The most bytes read ahead of what is acknowledged, over every rank together: half of ingest's default
/// buffer cap (`ingest::DEFAULT_QUOTA_BYTES`, 128 MiB), so the reader alone does not fill it.
pub const DEFAULT_MAX_UNACKED_BYTES: u64 = 64 * 1024 * 1024;
/// A line longer than this is left out and counted: the network listener's message limit (`server.rs`,
/// `MAX_MESSAGE_BYTES`), past which a sender's batch of that one line could not be taken either.
pub const DEFAULT_MAX_LINE_BYTES: u64 = 64 * 1024 * 1024;
/// How often a file that seems unchanged has its bytes before the offset compared all the same.
pub const DEFAULT_VERIFY_INTERVAL: Duration = Duration::from_secs(30);
/// The most blocking file operations the reader has in flight at once, over every rank: the most threads of
/// tokio's blocking pool (512 by default, shared with the store and the read API) it can hold, however many of
/// its reads hang.
pub const DEFAULT_IO_THREADS: usize = 64;
/// How long a stop waits for the ranks' followers before it leaves those still busy.
pub const STOP_WITHIN: Duration = Duration::from_secs(2);

/// The folder reader's settings, with the page's defaults; `main.rs` sets `records` from `--records`.
#[derive(Clone, Debug)]
pub struct FolderConfig {
    /// The records folder.
    pub records: PathBuf,
    pub list_interval: Duration,
    pub poll_interval: Duration,
    pub batch_lines: usize,
    pub batch_bytes: usize,
    /// Over every rank together.
    pub max_unacked_bytes: u64,
    pub max_line_bytes: u64,
    pub verify_interval: Duration,
    pub io_threads: usize,
    /// The cores the process may use; none to read them (`std::thread::available_parallelism`).
    pub cores: Option<usize>,
    /// The records folder's filesystem as read; none to read it (`catalog::place::filesystem_kind`).
    pub filesystem: Option<FsKind>,
    /// How a `stat` is read for comparing ([`file_stamp`]; a test gives a filesystem's whole seconds).
    pub stamp: StampFn,
}

impl FolderConfig {
    pub fn new(records: impl Into<PathBuf>) -> Self {
        Self {
            records: records.into(),
            list_interval: DEFAULT_LIST_INTERVAL,
            poll_interval: DEFAULT_POLL_INTERVAL,
            batch_lines: DEFAULT_BATCH_LINES,
            batch_bytes: DEFAULT_BATCH_BYTES,
            max_unacked_bytes: DEFAULT_MAX_UNACKED_BYTES,
            max_line_bytes: DEFAULT_MAX_LINE_BYTES,
            verify_interval: DEFAULT_VERIFY_INTERVAL,
            io_threads: DEFAULT_IO_THREADS,
            cores: None,
            filesystem: None,
            stamp: file_stamp,
        }
    }

    fn read_config(&self) -> ReadConfig {
        ReadConfig {
            batch_lines: self.batch_lines.max(1),
            batch_bytes: self.batch_bytes.clamp(1, 256 * 1024 * 1024),
            max_line_bytes: self.max_line_bytes.max(1),
            poll: self.poll_interval,
            verify_interval: self.verify_interval,
            stamp: self.stamp,
        }
    }
}

/// How many ranks are converted side by side (section 8, Q14 a with the owner's cap): half the cores the
/// process may use, rounded down, at least one, and never more than there are ranks
/// (`first_open_cores_are_at_most_half`).
pub fn workers(cores: usize, ranks: usize) -> usize {
    (cores / 2).max(1).min(ranks.max(1))
}

/// The cores this process may use: `std::thread::available_parallelism`, which on Linux reads the process's
/// CPU affinity and its cgroup's CPU quota, and 1 when it cannot say.
pub fn cores_available() -> usize {
    std::thread::available_parallelism().map_or(1, |cores| cores.get())
}

/// One rank's progress, as the read API shows it while the rest converts (D9).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct RankProgress {
    pub run_id: String,
    pub rank: i32,
    pub file: String,
    /// The file is there at the last look.
    pub present: bool,
    pub bytes_present: u64,
    pub bytes_read: u64,
    pub bytes_stored: u64,
    pub lines_skipped: u64,
    pub lines_left_out: u64,
    /// Every complete line has been read at least once.
    pub caught_up: bool,
    /// The end the folder says, sent as the stream's end.
    pub ended: Option<serde_json::Value>,
    /// Why the rank's liveness is not judged, when it is not.
    pub liveness: Option<String>,
    /// What holds the rank up or was passed over, while it lasts: a refusal, a busy ingest, a line left out.
    pub problem: Option<String>,
}

/// A file of the folder listed and not read, with why.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Listed {
    pub file: String,
    pub reason: String,
}

#[derive(Debug, Default)]
struct ProgressInner {
    listings: u64,
    ranks: BTreeMap<RankKey, RankProgress>,
    listed: BTreeMap<String, Listed>,
}

/// What the reader has done, shared with whoever shows it.
#[derive(Clone, Debug, Default)]
pub struct Progress(Arc<Mutex<ProgressInner>>);

/// [`Progress`] at one moment.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct ProgressSnapshot {
    /// How many listings of the folder were read: 0 before the first.
    pub listings: u64,
    pub ranks: Vec<RankProgress>,
    pub listed: Vec<Listed>,
}

impl Progress {
    fn inner(&self) -> std::sync::MutexGuard<'_, ProgressInner> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn snapshot(&self) -> ProgressSnapshot {
        let inner = self.inner();
        ProgressSnapshot {
            listings: inner.listings,
            ranks: inner.ranks.values().cloned().collect(),
            listed: inner.listed.values().cloned().collect(),
        }
    }

    /// What the read API shows of the reader (`/v1/status`'s `records`), taken under the lock without copying
    /// every rank: the totals summed, and only the first `most` ranks behind (not caught up, or with a
    /// problem, in run and rank order) and the first `most` files listed and not read copied out, the rest
    /// counted.
    pub fn summary(&self, most: usize) -> ProgressSummary {
        let inner = self.inner();
        let mut summary = ProgressSummary {
            listings: inner.listings,
            ranks: inner.ranks.len() as u64,
            listed: inner.listed.len() as u64,
            listed_first: inner.listed.values().take(most).cloned().collect(),
            ..ProgressSummary::default()
        };
        for rank in inner.ranks.values() {
            summary.bytes_present += rank.bytes_present;
            summary.bytes_read += rank.bytes_read;
            summary.bytes_stored += rank.bytes_stored;
            summary.lines_skipped += rank.lines_skipped;
            summary.lines_left_out += rank.lines_left_out;
            if rank.caught_up {
                summary.caught_up += 1;
            }
            if !rank.caught_up || rank.problem.is_some() {
                if summary.behind.len() < most {
                    summary.behind.push(rank.clone());
                } else {
                    summary.behind_more += 1;
                }
            }
        }
        summary
    }

    fn rank(&self, key: &RankKey, file: &str, change: impl FnOnce(&mut RankProgress)) {
        let mut inner = self.inner();
        let rank = inner.ranks.entry(key.clone()).or_insert_with(|| RankProgress {
            run_id: key.run_id.clone(),
            rank: key.rank,
            file: file.to_string(),
            ..RankProgress::default()
        });
        change(rank);
    }

    /// The files a full listing found and does not read, in place of those of the listing before: a file removed
    /// since, or read since, is no longer shown.
    fn set_listed(&self, listed: &[Listed]) {
        let listed = listed
            .iter()
            .map(|listed| (listed.file.clone(), listed.clone()))
            .collect();
        self.inner().listed = listed;
    }

    fn listing_done(&self) {
        self.inner().listings += 1;
    }
}

/// [`Progress::summary`]: the reader's totals, and the first ranks behind and files listed and not read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProgressSummary {
    pub listings: u64,
    pub ranks: u64,
    pub caught_up: u64,
    pub bytes_present: u64,
    pub bytes_read: u64,
    pub bytes_stored: u64,
    pub lines_skipped: u64,
    pub lines_left_out: u64,
    pub behind: Vec<RankProgress>,
    pub behind_more: u64,
    pub listed: u64,
    pub listed_first: Vec<Listed>,
}

/// What one listing found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Listing {
    /// The first writer's records file of each rank to read.
    pub ranks: BTreeMap<RankKey, RecordsName>,
    /// A second writer's files of each rank, by name (section 7).
    pub writers: BTreeMap<RankKey, Vec<String>>,
    /// Files listed and not read, with why.
    pub listed: Vec<Listed>,
    /// For each rank read, a summary of its records file and the files beside it (size, modification time and
    /// inode of each, or its absence): a follower is woken only when it changes.
    pub sigs: BTreeMap<RankKey, u64>,
}

/// The summary of a rank's files the listing gives ([`Listing::sigs`]), from one `lstat` of each (a FIFO is not
/// opened).
fn files_sig(folder: &Path, name: &RecordsName) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    let files = [
        name.file.clone(),
        names::beside(name, names::END_SUFFIX),
        names::beside(name, names::STOP_SUFFIX),
        names::beside(name, names::BEAT_SUFFIX),
    ];
    for file in files {
        match std::fs::symlink_metadata(folder.join(file)) {
            Ok(found) => {
                found.len().hash(&mut hash);
                found.modified().ok().hash(&mut hash);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    (found.ino(), found.mtime_nsec(), found.ctime(), found.ctime_nsec()).hash(&mut hash);
                }
            }
            Err(_) => 0u8.hash(&mut hash),
        }
    }
    hash.finish().max(1)
}

/// Lists the records folder (see the module): its own entries, not folders below it. An entry whose name is a
/// records file's but which is not a regular file, or cannot be read (a link that loops, say), is listed with
/// the reason. Two files that name one rank (`r.rank7.jsonl` and `r.rank007.jsonl`, both rank 7 as Python's
/// `int` reads them, or `r.rank7.jsonl` and `r.rank7.jsonl.gz`): the one written as the SDK writes it is read, the
/// plain form before the gzip one, else the first by name, and the other listed.
pub fn list(folder: &Path) -> std::io::Result<Listing> {
    list_following(folder, &BTreeMap::new())
}

/// [`list`], with the file each rank in `followed` is already followed from: that file stays the rank's while it is
/// in the folder, and another file that names the rank is listed as not read, with a reason that names the file read
/// and, where a server starting now would read another file than that one, says it is so until the server is
/// restarted. A rank whose followed file is no longer there is listed with none (its follower is woken to see it
/// gone), and the other file that names it is still not read, with a reason that says the followed file is gone.
pub fn list_following(folder: &Path, followed: &BTreeMap<RankKey, String>) -> std::io::Result<Listing> {
    let mut listing = Listing::default();
    let mut candidates: BTreeMap<RankKey, Vec<RecordsName>> = BTreeMap::new();
    let mut names: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let Ok(entry) = entry else { continue };
        if let Some(name) = entry.file_name().to_str() {
            names.push(name.to_string());
        }
    }
    names.sort();
    let listed = |listing: &mut Listing, file: &str, reason: String| {
        listing.listed.push(Listed {
            file: file.to_string(),
            reason,
        })
    };
    for name in names {
        let Some(records) = records_name(&name) else { continue };
        match std::fs::metadata(folder.join(&name)) {
            Ok(found) if found.is_file() => {}
            Ok(_) => {
                listed(
                    &mut listing,
                    &name,
                    "not a regular file; nothing of it is read".to_string(),
                );
                continue;
            }
            Err(error) => {
                listed(
                    &mut listing,
                    &name,
                    format!("cannot be read ({error}); nothing of it is read"),
                );
                continue;
            }
        }
        let max = crate::watchdog::MAX_RANKS as u128;
        if records.rank >= max {
            let reason = format!(
                "rank {} is over this server's limit of {max} ranks a run; nothing of it is stored",
                records.rank
            );
            listed(&mut listing, &name, reason);
            continue;
        }
        // The rule ingest takes a stream's run ID by (`read::possible_run_id`): a records file of any other run ID is
        // listed with the reason and not read, since ingest refuses its stream. Its length cannot pass the bound
        // here: the ID is part of the file's name.
        if !crate::read::possible_run_id(&records.run_id) {
            let reason =
                "its run ID holds a character other than letters, digits, '-', '_' and '.'; nothing of it is stored";
            listed(&mut listing, &name, reason.to_string());
            continue;
        }
        let key = RankKey {
            run_id: records.run_id.clone(),
            rank: records.rank as i32,
        };
        if records.pid.is_some() {
            listed(
                &mut listing,
                &name,
                format!("a second writer of {key}: listed, not stored"),
            );
            listing.writers.entry(key).or_default().push(name.clone());
            continue;
        }
        candidates.entry(key).or_default().push(records);
    }
    for (key, files) in candidates {
        // The file a follower already follows for the rank stays the one read until the server stops, whichever
        // form or name comes beside it later; otherwise the name as the SDK writes it, the plain form before the
        // gzip one, else the first by name (a restart so reads a rank kept in both forms from the plain file).
        let plain = format!("{}.rank{}{}", key.run_id, key.rank, names::RECORDS_SUFFIX);
        let gz = format!("{plain}.gz");
        let canonical = |file: &str| if file == plain { 2 } else { u8::from(file == gz) };
        let followed = followed.get(&key);
        let chosen = match followed {
            Some(file) => files.iter().position(|name| &name.file == file),
            None => {
                let best = files.iter().map(|name| canonical(&name.file)).max().unwrap_or(0);
                files.iter().position(|name| canonical(&name.file) == best)
            }
        };
        for (at, name) in files.iter().enumerate() {
            if Some(at) == chosen {
                continue;
            }
            // What a server starting now would read: the reason says "until the server is restarted" only where
            // a restart would read another file than the one followed, and never says a file gone is read.
            let best = files.iter().map(|name| canonical(&name.file)).max().unwrap_or(0);
            let at_start = files.iter().find(|name| canonical(&name.file) == best);
            let reason = match (followed, chosen) {
                (Some(file), Some(at)) if at_start.is_some_and(|first| first.file == files[at].file) => {
                    format!("another file names {key}: {file} is read")
                }
                (Some(file), Some(_)) => format!(
                    "another file names {key}: {file} is read, as the file already followed for it, until the server \
                     is restarted"
                ),
                (Some(file), None) => format!(
                    "another file names {key}: {file} was the file followed for it and is no longer in the folder; \
                     nothing of the rank is read until the server is restarted"
                ),
                (None, Some(at)) => format!("another file names {key}: {} is read", files[at].file),
                (None, None) => unreachable!("a rank listed with no file followed has one chosen"),
            };
            listed(&mut listing, &name.file, reason);
        }
        if let Some(at) = chosen {
            listing.ranks.insert(key, files[at].clone());
        }
    }
    listing.listed.sort_by(|a, b| a.file.cmp(&b.file));
    listing.sigs = listing
        .ranks
        .iter()
        .map(|(key, name)| (key.clone(), files_sig(folder, name)))
        .collect();
    Ok(listing)
}

/// A full listing at least this often, whatever the folder's own time says (a file rewritten in place, with no
/// entry of the folder made, removed or renamed).
pub const FULL_LISTING_EVERY: Duration = Duration::from_secs(30);
/// A rank whose records file has not changed for this long is looked at every [`QUIET_POLL`] instead of every poll,
/// until it changes, or the folder's own time does.
pub const QUIET_AFTER: Duration = Duration::from_secs(60);
pub const QUIET_POLL: Duration = Duration::from_secs(5);

/// What one `stat` of a file or folder gives the reader to compare: its size, its modification and change times, and
/// its inode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    pub len: u64,
    pub modified: Option<std::time::SystemTime>,
    pub changed: Option<std::time::SystemTime>,
    pub inode: u64,
}

/// How a `stat` is read into a [`FileStamp`]: [`file_stamp`], or in a test one that keeps whole seconds, as a
/// filesystem with a coarse time step stores them.
pub type StampFn = fn(&std::fs::Metadata) -> FileStamp;

/// The stamp as the platform gives it.
pub fn file_stamp(found: &std::fs::Metadata) -> FileStamp {
    #[cfg(unix)]
    let (changed, inode) = {
        use std::os::unix::fs::MetadataExt;
        let changed = u64::try_from(found.ctime()).ok().and_then(|seconds| {
            std::time::UNIX_EPOCH.checked_add(Duration::new(seconds, found.ctime_nsec().clamp(0, 999_999_999) as u32))
        });
        (changed, found.ino())
    };
    #[cfg(not(unix))]
    let (changed, inode) = (None, 0);
    FileStamp {
        len: found.len(),
        modified: found.modified().ok(),
        changed,
        inode,
    }
}

/// The time step below which a file's times are not trusted to show a change (git's "racy" rule): 2 s, the step
/// of FAT, the coarsest of the filesystems in use (ext3, HFS+ and many NFS servers keep whole seconds). The step a
/// filesystem keeps cannot be read from it, so it is always taken as 2 s.
pub const RACY_WITHIN: Duration = Duration::from_secs(2);

/// Whether a time is too young, against `now` (this machine's clock), for a stamp holding it to be trusted as
/// unchanged: no older than [`RACY_WITHIN`], or ahead of `now`. No time is no answer: never racy.
pub fn is_racy(time: Option<std::time::SystemTime>, now: std::time::SystemTime) -> bool {
    time.is_some_and(|time| now.duration_since(time).map_or(true, |age| age <= RACY_WITHIN))
}

impl FileStamp {
    fn racy(&self, now: std::time::SystemTime) -> bool {
        is_racy(self.modified, now) || is_racy(self.changed, now)
    }
}

/// A records file's stamp, from one `stat`; none when it cannot be read.
type Stamp = Option<FileStamp>;

fn stamp_of(path: &Path, stamp: StampFn) -> Stamp {
    std::fs::metadata(path).ok().map(|found| stamp(&found))
}

struct Watched {
    name: RecordsName,
    records: Stamp,
    sig: u64,
    changed_at: std::time::Instant,
    next: std::time::Instant,
}

/// What one poll of the folder found.
enum Polled {
    Full(Listing),
    /// Ranks whose files changed, with their new signature; ranks whose stamp is too young to be trusted.
    Changed(Vec<(RankKey, u64)>, Vec<RankKey>),
}

/// The folder looked at once a poll, as cheaply as what can change allows. A full listing (every entry, and the
/// size, time and inode of each rank's records file and the three files beside it) is made when the folder's own
/// times changed (an entry made, removed or renamed: the SDK writes its end marker, stop notice and beat file by a
/// rename, and a new session removes the end marker before it writes), and at least every [`FULL_LISTING_EVERY`].
/// Otherwise only records files are looked at, which grow in place: one `stat` each, every poll for a rank that
/// changed in the last [`QUIET_AFTER`], every [`QUIET_POLL`] for one that did not.
struct Watcher {
    folder: PathBuf,
    /// The folder's own stamp at the last full listing: an entry made, removed or renamed in it changes its times.
    stamp: Option<FileStamp>,
    read_stamp: StampFn,
    full_at: Option<std::time::Instant>,
    ranks: BTreeMap<RankKey, Watched>,
    /// The file each rank is followed from ([`list_following`]): the one its stamp and signature are taken of.
    followed: BTreeMap<RankKey, String>,
}

impl Watcher {
    fn new(folder: PathBuf, read_stamp: StampFn) -> Self {
        Self {
            folder,
            stamp: None,
            read_stamp,
            full_at: None,
            ranks: BTreeMap::new(),
            followed: BTreeMap::new(),
        }
    }

    fn poll(&mut self, every: Duration) -> std::io::Result<Polled> {
        let now = std::time::Instant::now();
        let clock = std::time::SystemTime::now();
        let stamp = (self.read_stamp)(&std::fs::metadata(&self.folder)?);
        let due = self
            .full_at
            .is_none_or(|at| now.duration_since(at) >= FULL_LISTING_EVERY);
        // A folder stamp too young to be trusted is listed again at the next poll, until it is old enough.
        let racy = self.stamp.is_some_and(|seen| seen.racy(clock));
        if self.stamp != Some(stamp) || due || racy {
            let listing = list_following(&self.folder, &self.followed)?;
            self.stamp = Some(stamp);
            self.full_at = Some(now);
            let mut ranks = BTreeMap::new();
            for (key, name) in &listing.ranks {
                let sig = listing.sigs.get(key).copied().unwrap_or(0);
                let records = stamp_of(&self.folder.join(&name.file), self.read_stamp);
                let changed_at = match self.ranks.remove(key) {
                    Some(old) if old.sig == sig => old.changed_at,
                    _ => now,
                };
                ranks.insert(
                    key.clone(),
                    Watched {
                        name: name.clone(),
                        records,
                        sig,
                        changed_at,
                        next: now + every,
                    },
                );
            }
            self.ranks = ranks;
            return Ok(Polled::Full(listing));
        }
        let mut changed = Vec::new();
        let mut racy = Vec::new();
        for (key, watched) in &mut self.ranks {
            if watched.next > now {
                continue;
            }
            let records = stamp_of(&self.folder.join(&watched.name.file), self.read_stamp);
            if records != watched.records {
                watched.records = records;
                watched.changed_at = now;
                let sig = files_sig(&self.folder, &watched.name);
                if sig != watched.sig {
                    watched.sig = sig;
                    changed.push((key.clone(), sig));
                    continue;
                }
            }
            // A stamp too young to be trusted as unchanged: the follower is woken for a look at the file's
            // identity at its offset, every poll until the stamp is old enough.
            if records.is_some_and(|stamp| stamp.racy(clock)) {
                watched.changed_at = now;
                racy.push(key.clone());
            }
            let quiet = now.duration_since(watched.changed_at) >= QUIET_AFTER;
            watched.next = now + if quiet { QUIET_POLL } else { every };
        }
        Ok(Polled::Changed(changed, racy))
    }
}

/// Why no rank of a folder on this filesystem has its liveness judged, when none does (D6, Q10 a).
pub fn folder_not_checked(kind: FsKind) -> Option<String> {
    match kind {
        FsKind::Local => None,
        FsKind::Network => Some(
            "the records folder is on a network filesystem, where how late a file's growth is seen is not measured"
                .to_string(),
        ),
        FsKind::Unknown => Some("the records folder's filesystem type cannot be read".to_string()),
    }
}

/// What the reader gives back at its stop: the rows still open, to be dropped once ingest has stopped.
pub struct Stopped<S: FolderSink> {
    pub rows: Vec<S::Rows>,
}

/// Runs the folder reader until `stop` resolves: lists the folder, follows each rank's file, hands rows, ends
/// and beats to `sink`, and keeps offsets in `offsets`. Returns once every rank's task has stopped. An error
/// only when the folder cannot be listed at the first try.
pub async fn run<S: FolderSink, O: Offsets>(
    config: FolderConfig,
    sink: Arc<S>,
    offsets: Arc<O>,
    progress: Progress,
    stop: impl Future<Output = ()>,
) -> Result<Stopped<S>, String> {
    let folder = config.records.clone();
    let every = config.list_interval;
    let mut watcher = Watcher::new(folder.clone(), config.stamp);
    let (back, first) = tokio::task::spawn_blocking(move || {
        let polled = watcher.poll(every);
        (watcher, polled)
    })
    .await
    .map_err(|error| format!("--records {}: {error}", folder.display()))?;
    watcher = back;
    let first = match first {
        Ok(Polled::Full(listing)) => listing,
        Ok(Polled::Changed(..)) => Listing::default(),
        Err(error) => return Err(format!("--records {}: {error}", folder.display())),
    };
    let kind = match config.filesystem {
        Some(kind) => kind,
        None => {
            let at = folder.clone();
            tokio::task::spawn_blocking(move || filesystem_kind(&at).0)
                .await
                .unwrap_or(FsKind::Unknown)
        }
    };
    let not_checked = folder_not_checked(kind);
    let shared = Shared::new(
        workers(config.cores.unwrap_or_else(cores_available), usize::MAX),
        config.max_unacked_bytes.min(u32::MAX as u64) as usize,
        config.io_threads,
    );
    let (stopping, stopped) = watch::channel(false);
    let mut tasks = tokio::task::JoinSet::new();
    let mut followed: BTreeMap<RankKey, watch::Sender<u64>> = BTreeMap::new();
    // The file each rank's follower follows: the listing keeps it the rank's until the server stops.
    let mut followed_files: BTreeMap<RankKey, String> = BTreeMap::new();
    let mut writers: BTreeMap<RankKey, Vec<String>> = BTreeMap::new();
    let mut said_listing = false;
    let mut take = |listing: Listing,
                    tasks: &mut tokio::task::JoinSet<Option<S::Rows>>,
                    followed: &mut BTreeMap<RankKey, watch::Sender<u64>>,
                    followed_files: &mut BTreeMap<RankKey, String>| {
        progress.set_listed(&listing.listed);
        for (key, name) in listing.ranks {
            let sig = listing.sigs.get(&key).copied().unwrap_or(0);
            if let Some(changes) = followed.get(&key) {
                changes.send_if_modified(|seen| std::mem::replace(seen, sig) != sig);
                continue;
            }
            let (changes, changed) = watch::channel(sig);
            followed.insert(key.clone(), changes);
            followed_files.insert(key.clone(), name.file.clone());
            let follower = Follower::new(
                key,
                name,
                folder.clone(),
                sink.clone(),
                offsets.clone(),
                shared.clone(),
                config.read_config(),
                progress.clone(),
                not_checked.clone(),
            )
            .with_stop(stopped.clone())
            .with_changes(changed);
            tasks.spawn(follower.run());
        }
        // A rank whose file is no longer listed (gone): woken once, to see it gone.
        for (key, changes) in followed.iter() {
            if !listing.sigs.contains_key(key) {
                changes.send_if_modified(|seen| std::mem::replace(seen, 0) != 0);
            }
        }
        for (key, files) in &listing.writers {
            if writers.get(key) != Some(files) {
                sink.writers(key, files);
            }
        }
        for key in writers.keys() {
            if !listing.writers.contains_key(key) {
                sink.writers(key, &[]);
            }
        }
        writers = listing.writers;
        progress.listing_done();
    };
    take(first, &mut tasks, &mut followed, &mut followed_files);
    tokio::pin!(stop);
    loop {
        tokio::select! {
            _ = &mut stop => break,
            _ = tokio::time::sleep(config.list_interval) => {}
        }
        let every = config.list_interval;
        watcher.followed.clone_from(&followed_files);
        let looking = tokio::task::spawn_blocking(move || {
            let polled = watcher.poll(every);
            (watcher, polled)
        });
        let polled = tokio::select! {
            _ = &mut stop => break,
            polled = looking => polled,
        };
        let polled = match polled {
            Ok((back, polled)) => {
                watcher = back;
                polled
            }
            Err(error) => {
                watcher = Watcher::new(folder.clone(), config.stamp);
                watcher.followed.clone_from(&followed_files);
                Err(std::io::Error::other(error.to_string()))
            }
        };
        match polled {
            Ok(Polled::Full(listing)) => {
                said_listing = false;
                take(listing, &mut tasks, &mut followed, &mut followed_files);
            }
            Ok(Polled::Changed(changed, racy)) => {
                said_listing = false;
                for (key, sig) in changed {
                    if let Some(changes) = followed.get(&key) {
                        changes.send_if_modified(|seen| std::mem::replace(seen, sig) != sig);
                    }
                }
                for key in racy {
                    if let Some(changes) = followed.get(&key) {
                        changes.send_modify(|_| {});
                    }
                }
            }
            Err(error) if !said_listing => {
                said_listing = true;
                crate::say_err!(
                    "tensorquill-server: --records {}: cannot be listed ({error}); tried again",
                    folder.display()
                );
            }
            Err(_) => {}
        }
    }
    let _ = stopping.send(true);
    // Every follower stops at its next wait; one held in a call that does not return within the bound is left
    // (its task aborted: what it had not sent is not sent, and its offset stays where it was stored).
    let mut rows = Vec::new();
    let deadline = tokio::time::Instant::now() + STOP_WITHIN;
    loop {
        match tokio::time::timeout_at(deadline, tasks.join_next()).await {
            Ok(Some(Ok(Some(open)))) => rows.push(open),
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(_) => {
                crate::say_err!(
                    "tensorquill-server: --records: {} ranks still busy {STOP_WITHIN:?} after the stop are left",
                    tasks.len()
                );
                tasks.abort_all();
                break;
            }
        }
    }
    Ok(Stopped { rows })
}
