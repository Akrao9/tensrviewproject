//! One ingest server a store (section 4, D4; Q6 a with the owner's change of Nov 27).
//!
//! An advisory lock on `ingest.lock` at the store's root, taken without waiting and held for the server's life
//! (the standard library's `File::try_lock`: `flock(LOCK_EX | LOCK_NB)` on Linux and macOS, the rule
//! `sink.JsonlSink` uses for a records file). It goes with the process, so a server killed by SIGKILL leaves no
//! stale lock. What the server does goes by what taking it gave and who chose the store ([`decide`]):
//!
//! | taking the lock gave | the default store (no `--store`) | a store given with `--store` |
//! |---|---|---|
//! | taken | the ingest server | the ingest server |
//! | held by another server | read-only, said on its first line | read-only, said |
//! | no locks on that filesystem | stops at start, naming `--store` on a local disk | runs, saying once that one ingest server a store is not enforced there |
//! | an object store (`s3://`, `gs://`) | (never: the default store is a folder) | runs, saying the same |
//! | taken, on a network filesystem or one whose type cannot be read | the ingest server (its key holds the machine's name, D3: no other machine opens it) | runs, saying one ingest server a store is not enforced across machines there |
//!
//! A network filesystem's `flock` may answer every machine's lock as taken (NFS mounted `nolock` or
//! `local_lock=flock`), so a lock taken there is not trusted across machines: the filesystem's type is read as for
//! the catalog and the stall rule (`catalog::place::filesystem_kind`; [`take_with`] is given the kind's reader, which a
//! debug build's test can replace). A lock taken is held for the server's life wherever it was taken, network or
//! not. Once taken on a filesystem read as local, the lock is held on the file at the path: [`StoreLock::check`] says
//! when that file was removed or replaced, and [`watch`] checks it every [`WATCH_EVERY`], and every
//! [`LOOK_AGAIN_AFTER`] once a look found it gone or replaced, for `main.rs` to stop ingesting with its line.
//!
//! Read-only is for a lock another server holds and for nothing else. A read-only server serves reads and takes
//! no stream, no heartbeat and no folder conversion, and writes no status, no part and no offset; that mode is
//! `main.rs`'s to run.
//!
//! **How "no locks" is told from "held":** `try_lock` returns `WouldBlock` only for a lock another open file
//! holds (EWOULDBLOCK from `flock`). Every other error of the lock call is read as a filesystem with no locks
//! when it is one a filesystem gives for a lock it does not do: ENOLCK (NFS without its lock service), ENOTSUP
//! or EOPNOTSUPP, ENOSYS (a Lustre client mounted `noflock`, by the owner's reading of Nov 27), EINVAL, or the
//! standard library's `Unsupported` (a platform with no locks). Any other error, and a lock file that cannot be
//! opened at all (no write access, a read-only filesystem), is no answer about locks: the start stops with it,
//! since a server that cannot write the store's root cannot ingest into it. None of the error arms was seen on a
//! real filesystem here: this Mac has no NFS or Lustre mount, so they are held by [`no_locks`] on errors made
//! by hand.

use std::fs::{File, OpenOptions, TryLockError};

/// One line on standard error, as `eprintln!` writes it, but never a panic: a standard error that is closed or
/// fails drops the line (lane FR-2, round 8: `eprintln!` panics there, and a server must not stop for it). For the
/// lines of every module of the server: none of them writes to standard error with `eprintln!`.
#[macro_export]
macro_rules! say_err {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}
use std::io;
use std::path::{Path, PathBuf};

use crate::catalog::place::{local_store_root, FsKind};

/// How the kind of the store's filesystem is read ([`take_with`]).
pub type KindFn = fn(&Path) -> FsKind;

/// The kind as the platform reports it (`catalog::place::filesystem_kind`).
pub fn platform_kind(path: &Path) -> FsKind {
    crate::catalog::place::filesystem_kind(path).0
}

/// The lock file at the store's root.
pub const LOCK_FILE: &str = "ingest.lock";

/// Who chose the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chosen {
    /// No `--store`: the records folder's default store (section 3).
    Default,
    /// `--store`.
    Flag,
}

/// What taking the lock gave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LockGot {
    Taken,
    /// Another open file holds it: another server.
    Held,
    /// The filesystem does no locks, with the error it gave.
    NoLocks(String),
    /// A store with no file to lock (`s3://`, `gs://`).
    ObjectStore,
    /// Taken, on a filesystem read as network or of a type that cannot be read: another machine's `flock` may not
    /// see it (NFS mounted `nolock` or `local_lock=flock` answers every machine's lock as taken), so it holds on
    /// this machine only. Says the filesystem's kind.
    TakenNetwork(String),
}

/// What the server does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Ingest,
    ReadOnly,
    Stopped,
}

/// What the server says at start about the lock, by the shared cases' words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Says {
    /// Read-only, because another server holds the lock.
    ReadOnly,
    /// One ingest server a store is not enforced on this store.
    NotEnforced,
    /// The start stops, naming `--store` on a local disk.
    NamesStoreFlag,
}

impl Says {
    /// The shared cases' word for it.
    pub fn as_str(self) -> &'static str {
        match self {
            Says::ReadOnly => "read_only",
            Says::NotEnforced => "not_enforced",
            Says::NamesStoreFlag => "names_store_flag",
        }
    }
}

/// The rule of the module's table.
pub fn decide(chosen: Chosen, got: &LockGot) -> (Mode, Option<Says>) {
    match (got, chosen) {
        (LockGot::Taken, _) => (Mode::Ingest, None),
        // The default store's key holds the machine's name on such a filesystem (D3): no other machine opens it,
        // and the lock holds on this one. A store given with --store may be shared: not enforced, as page section 4
        // has it for a store with no locks.
        (LockGot::TakenNetwork(_), Chosen::Default) => (Mode::Ingest, None),
        (LockGot::TakenNetwork(_), Chosen::Flag) => (Mode::Ingest, Some(Says::NotEnforced)),
        (LockGot::Held, _) => (Mode::ReadOnly, Some(Says::ReadOnly)),
        (LockGot::NoLocks(_), Chosen::Default) => (Mode::Stopped, Some(Says::NamesStoreFlag)),
        (LockGot::NoLocks(_), Chosen::Flag) | (LockGot::ObjectStore, _) => (Mode::Ingest, Some(Says::NotEnforced)),
    }
}

/// Whether an error of the lock call says the filesystem does no locks (see the module).
pub fn no_locks(error: &io::Error) -> bool {
    if error.kind() == io::ErrorKind::Unsupported {
        return true;
    }
    #[cfg(unix)]
    {
        let code = error.raw_os_error();
        [
            libc::ENOLCK,
            libc::ENOTSUP,
            libc::EOPNOTSUPP,
            libc::ENOSYS,
            libc::EINVAL,
        ]
        .iter()
        .any(|known| code == Some(*known))
    }
    #[cfg(not(unix))]
    false
}

/// The lock, held until this is dropped (with the server).
#[derive(Debug)]
pub struct StoreLock {
    file: File,
    pub path: PathBuf,
    /// This start made the lock file (none was there).
    pub created: bool,
}

#[cfg(unix)]
fn identity(found: &std::fs::Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Some((found.dev(), found.ino()))
}

#[cfg(not(unix))]
fn identity(_found: &std::fs::Metadata) -> Option<(u64, u64)> {
    None
}

/// What a look at the lock's path found, against the file this server holds locked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Evidence {
    /// The path is the file held: the lock holds.
    Same,
    /// Nothing at the path: the file was removed.
    Gone,
    /// Another file at the path: replaced.
    Other,
    /// The look failed (an `fstat` of the handle that fails with ESTALE after an NFS failover, a `stat` that fails
    /// with EIO or ETIMEDOUT): says nothing about the lock.
    Error(String),
}

impl StoreLock {
    /// Looks at the lock's path against the held file.
    pub fn look(&self) -> Evidence {
        let held = match self.file.metadata() {
            Ok(held) => held,
            Err(error) => return Evidence::Error(error.to_string()),
        };
        match std::fs::metadata(&self.path) {
            Ok(there) if identity(&there) == identity(&held) => Evidence::Same,
            Ok(_) => Evidence::Other,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Evidence::Gone,
            Err(error) => Evidence::Error(error.to_string()),
        }
    }

    /// Lets the lock go at a start that stops after taking it, leaving nothing it made: a lock file this start
    /// created is removed while it is still held (a server waiting for it then finds it gone and takes the new one).
    pub fn release(self) {
        if self.created && self.look() == Evidence::Same {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Whether the locked file is still the file at the lock's path ([`StoreLock::look`]): an error says nothing,
    /// and is no failure here.
    pub fn check(&self) -> Result<(), String> {
        match self.look() {
            Evidence::Same | Evidence::Error(_) => Ok(()),
            Evidence::Gone | Evidence::Other => Err(lost_line(&self.path)),
        }
    }
}

fn lost_line(path: &Path) -> String {
    format!(
        "tensorquill-server: the store's lock file {} was removed or replaced while this server held it, so another \
         server could take the store; this server stops ingesting",
        path.display()
    )
}

/// How often [`watch`] looks at the lock.
pub const WATCH_EVERY: std::time::Duration = std::time::Duration::from_secs(10);
/// How many looks in a row must show the lock's file gone or replaced before the server stops ingesting: a false
/// stop of a healthy server is worse than a rare second holder.
pub const LOST_AFTER: u32 = 3;
/// The time between looks once one found the lock's file gone or replaced: the stop comes [`LOST_AFTER`] - 1 of
/// these after the first evidence (2 s), so within [`WATCH_EVERY`] + 2 s of the removal.
pub const LOOK_AGAIN_AFTER: std::time::Duration = std::time::Duration::from_secs(1);

/// What the watch makes of the looks so far: the line to stop with once [`LOST_AFTER`] looks in a row show the
/// file gone or replaced; an error is said once (the line returned in `said`) and changes nothing.
#[derive(Debug, Default)]
pub struct Watch {
    positive: u32,
    said_error: bool,
}

impl Watch {
    /// Takes one look's evidence: `Err(line)` once the lock is known lost; `Ok(Some(line))` for an error said the
    /// first time; `Ok(None)` otherwise.
    pub fn take(&mut self, path: &Path, evidence: Evidence) -> Result<Option<String>, String> {
        match evidence {
            Evidence::Same => {
                self.positive = 0;
                Ok(None)
            }
            Evidence::Gone | Evidence::Other => {
                self.positive += 1;
                if self.positive >= LOST_AFTER {
                    return Err(lost_line(path));
                }
                Ok(None)
            }
            Evidence::Error(error) => {
                if std::mem::replace(&mut self.said_error, true) {
                    return Ok(None);
                }
                Ok(Some(format!(
                    "tensorquill-server: the store's lock file {} cannot be looked at ({error}); the server goes on, \
                     and says this once",
                    path.display()
                )))
            }
        }
    }
}

/// Resolves with the line to stop ingesting with once [`LOST_AFTER`] looks in a row show the lock's file gone or
/// replaced: looks `every` apart, and [`LOOK_AGAIN_AFTER`] apart after one that found it so. Each look is on a blocking thread (a store on a hung filesystem holds that thread, never
/// the runtime); an error is said once and the watch goes on. Run only where the lock is enforced
/// ([`Start::watched`]).
pub async fn watch(lock: std::sync::Arc<StoreLock>, every: std::time::Duration) -> String {
    let mut seen = Watch::default();
    loop {
        let wait = if seen.positive > 0 { LOOK_AGAIN_AFTER } else { every };
        tokio::time::sleep(wait).await;
        let held = lock.clone();
        let evidence = tokio::task::spawn_blocking(move || held.look())
            .await
            .unwrap_or_else(|error| Evidence::Error(error.to_string()));
        match seen.take(&lock.path, evidence) {
            Ok(None) => {}
            Ok(Some(line)) => crate::say_err!("{line}"),
            Err(line) => return line,
        }
    }
}

/// How the start went: the mode, the line to say (none when there is nothing to say), and the lock to hold for
/// the server's life when it was taken (on any filesystem: [`Start::watched`] says only whether it is watched).
#[derive(Debug)]
pub struct Start {
    pub mode: Mode,
    pub says: Option<Says>,
    /// The line for standard error, starting `tensorquill-server: `. For [`Mode::Stopped`], the error to stop with.
    pub line: Option<String>,
    pub lock: Option<StoreLock>,
    /// Whether the lock is to be watched while the server runs: taken, on a filesystem read as local.
    pub watched: bool,
    /// On a filesystem without locks, the lock file that no lock holds (see [`UnlockedFile`]).
    pub unlocked_file: Option<UnlockedFile>,
}

/// `ingest.lock` on a filesystem without locks (the owner's decision of Nov 29: kept there only if it is removed on
/// exit). Removed when dropped by a server that took the ingest role on the store ([`UnlockedFile::arm`], at its
/// exit), or by a start that made the file itself and then stopped; never by a start that found it there and gave up
/// (it waited in vain, or its port stayed in use), so the file a live server relies on stays (round 10). A server
/// killed by SIGKILL leaves it, and the next start that takes the role removes it at its own exit.
#[derive(Debug)]
pub struct UnlockedFile {
    pub path: PathBuf,
    /// No lock file was there before this start.
    pub created: bool,
    armed: bool,
}

impl UnlockedFile {
    /// This server took the ingest role: its exit removes the file.
    pub fn arm(&mut self) {
        self.armed = true;
    }
}

impl Drop for UnlockedFile {
    fn drop(&mut self) {
        if self.armed || self.created {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// What a look at the store's lock file says, making nothing (no folder, no file): for a start that must know, before
/// it binds its ports, whether another server may be on the store (lane FR-2, round 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    /// No lock file (or no folder, or an object store): no server has the store.
    Absent,
    /// The lock file is there and nothing holds it.
    Free,
    /// Another open file holds it: another server.
    Held,
    /// The lock file is there and the filesystem cannot say (no locks, or any other answer of the lock call): it may
    /// be held, as on a filesystem without locks every server's file is (the coordinator's decision of round 8).
    Unknown,
}

impl Probe {
    /// Held or may be: the start waits for the lock with no listener.
    pub fn contested(self) -> bool {
        matches!(self, Probe::Held | Probe::Unknown)
    }
}

/// Looks at the store's lock: its file opened read-only and its lock tried (and let go at once).
pub fn probe(location: &str) -> Probe {
    let Some(root) = local_store_root(location) else {
        return Probe::Absent;
    };
    let file = match File::open(root.join(LOCK_FILE)) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Probe::Absent,
        Err(_) => return Probe::Unknown,
    };
    #[cfg(debug_assertions)]
    if std::env::var_os("TENSORQUILL_TEST_STORE_NO_LOCKS").is_some() {
        return Probe::Unknown;
    }
    match file.try_lock() {
        Ok(()) => Probe::Free,
        Err(TryLockError::WouldBlock) => Probe::Held,
        Err(TryLockError::Error(_)) => Probe::Unknown,
    }
}

impl Start {
    /// Lets the lock go, as [`StoreLock::release`], at a start that stops after taking it.
    pub fn release(self) {
        if let Some(lock) = self.lock {
            lock.release();
        }
    }
}

/// How long a server asked to ingest waits at start for a lock another server holds (an overlapping restart: the
/// old process still stopping), and how often it tries.
pub const WAIT_AT_START: std::time::Duration = std::time::Duration::from_secs(10);
pub const WAIT_EVERY: std::time::Duration = std::time::Duration::from_millis(250);

/// [`take_with`], tried again every [`WAIT_EVERY`] while another server holds the lock, until `until`; says once
/// that it waits.
pub async fn take_waiting(
    location: &str,
    chosen: Chosen,
    until: tokio::time::Instant,
    kind: KindFn,
) -> Result<Start, String> {
    let mut said = false;
    loop {
        let start = take_with(location, chosen, kind)?;
        let now = tokio::time::Instant::now();
        if start.mode != Mode::ReadOnly || now >= until {
            return Ok(start);
        }
        if !std::mem::replace(&mut said, true) {
            crate::say_err!(
                "tensorquill-server: another ingest server holds the store's lock ({LOCK_FILE} in {}); waiting up to \
                 {} s for it to stop",
                shown(location),
                until.duration_since(now).as_secs_f64().ceil() as u64
            );
        }
        tokio::time::sleep(WAIT_EVERY).await;
    }
}

/// The line a server stops with that found the lock held and has nothing to serve read-only (no --http-listen).
pub fn nothing_to_serve(location: &str) -> String {
    format!(
        "another ingest server holds the store's lock ({LOCK_FILE} in {}), and a read-only server with no \
         --http-listen would serve nothing: stop the other server first, or give --http-listen to serve reads \
         read-only",
        shown(location)
    )
}

/// Takes the lock of the store `location` names (a folder, a `file://` URL, `s3://` or `gs://`). Called
/// before anything is written to the store (`Ingest::new`, `restore_watchdog`, `store_id`), with or without
/// `--records`. An error is a start that stops (see the module): the lock file cannot be opened, or the lock
/// call failed for a reason that is not a filesystem without locks.
pub fn take(location: &str, chosen: Chosen) -> Result<Start, String> {
    take_with(location, chosen, platform_kind)
}

/// [`take`], the kind of the store's filesystem read by `kind`.
pub fn take_with(location: &str, chosen: Chosen, kind: KindFn) -> Result<Start, String> {
    let existed =
        local_store_root(location).is_some_and(|root| std::fs::symlink_metadata(root.join(LOCK_FILE)).is_ok());
    let got = match local_store_root(location) {
        None => (LockGot::ObjectStore, None),
        Some(root) => {
            std::fs::create_dir_all(&root)
                .map_err(|error| format!("cannot make the store folder {}: {error}", root.display()))?;
            let path = root.join(LOCK_FILE);
            let (mut got, mut lock) = taken(&path)?;
            if lock
                .as_ref()
                .is_some_and(|lock| matches!(lock.look(), Evidence::Gone | Evidence::Other))
            {
                // Replaced between the open and the lock: once more, on the file there now.
                (got, lock) = taken(&path)?;
                if lock
                    .as_ref()
                    .is_some_and(|lock| matches!(lock.look(), Evidence::Gone | Evidence::Other))
                {
                    return Err(lost_line(&path));
                }
            }
            let kind = kind(&root);
            if got == LockGot::Taken && !kind.is_local() {
                got = LockGot::TakenNetwork(kind.as_str().to_string());
            }
            (got, lock)
        }
    };
    let (got, lock) = got;
    let mut started = start(chosen, &got, location, lock);
    if let (LockGot::NoLocks(_), Some(root)) = (&got, local_store_root(location)) {
        started.unlocked_file = Some(UnlockedFile {
            path: root.join(LOCK_FILE),
            created: !existed,
            armed: false,
        });
    }
    Ok(started)
}

fn taken(path: &Path) -> Result<(LockGot, Option<StoreLock>), String> {
    let existed = std::fs::symlink_metadata(path).is_ok();
    let (got, file) = try_lock(path)?;
    Ok((
        got,
        file.map(|file| StoreLock {
            file,
            path: path.to_path_buf(),
            created: !existed,
        }),
    ))
}

fn try_lock(path: &Path) -> Result<(LockGot, Option<File>), String> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|error| format!("cannot open the store's lock file {}: {error}", path.display()))?;
    // A debug build's seam for the tests of a filesystem without locks; a release build reads no variable.
    #[cfg(debug_assertions)]
    if std::env::var_os("TENSORQUILL_TEST_STORE_NO_LOCKS").is_some() {
        return Ok((
            LockGot::NoLocks("forced by TENSORQUILL_TEST_STORE_NO_LOCKS".to_string()),
            None,
        ));
    }
    match file.try_lock() {
        Ok(()) => Ok((LockGot::Taken, Some(file))),
        Err(TryLockError::WouldBlock) => Ok((LockGot::Held, None)),
        Err(TryLockError::Error(error)) if no_locks(&error) => Ok((LockGot::NoLocks(error.to_string()), None)),
        Err(TryLockError::Error(error)) => Err(format!("cannot take the store's lock {}: {error}", path.display())),
    }
}

/// The store's place without anything a URL can carry besides it (a password, a query), as `main.rs` prints
/// a store.
fn shown(location: &str) -> String {
    match url::Url::parse(location) {
        Ok(url) if url.scheme().len() > 1 => {
            format!("{}://{}{}", url.scheme(), url.host_str().unwrap_or(""), url.path())
        }
        _ => location.to_string(),
    }
}

/// [`decide`], with the line said and the lock kept.
pub fn start(chosen: Chosen, got: &LockGot, location: &str, lock: Option<StoreLock>) -> Start {
    let (mode, says) = decide(chosen, got);
    let location = shown(location);
    let line = match (says, got) {
        (None, _) => None,
        (Some(Says::ReadOnly), _) => Some(format!(
            "tensorquill-server: read-only: another ingest server holds the store's lock ({LOCK_FILE} in {location}), \
             so this server serves reads and stores nothing: no stream, no heartbeat, no folder conversion, no status"
        )),
        (Some(Says::NamesStoreFlag), LockGot::NoLocks(error)) => Some(format!(
            "the default store {location} is on a filesystem without file locks ({error}), so one ingest server a \
             store cannot be enforced there; give --store DIR, a folder on a local disk"
        )),
        (Some(Says::NotEnforced), LockGot::TakenNetwork(kind)) => Some(format!(
            "tensorquill-server: the store {location} is on {}, where a lock taken here may not be seen from another \
             machine: one ingest server a store is not enforced across machines there, so run only one on it",
            if kind == "unknown" {
                "a filesystem whose type cannot be read".to_string()
            } else {
                format!("a {kind} filesystem")
            }
        )),
        (Some(Says::NotEnforced), LockGot::NoLocks(error)) => Some(format!(
            "tensorquill-server: the store {location} is on a filesystem without file locks ({error}): one ingest \
             server a store is not enforced there, so run only one on it"
        )),
        (Some(_), _) => Some(format!(
            "tensorquill-server: one ingest server a store is not enforced on an object store ({location}), so run \
             only one on it"
        )),
    };
    let watched = *got == LockGot::Taken && lock.is_some();
    Start {
        mode,
        says,
        line,
        lock,
        watched,
        unlocked_file: None,
    }
}
