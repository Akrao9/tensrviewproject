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
use std::io;
use std::path::{Path, PathBuf};

use crate::catalog::place::local_store_root;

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
    _file: File,
    pub path: PathBuf,
}

/// How the start went: the mode, the line to say (none when there is nothing to say), and the lock to hold for
/// the server's life when it was taken.
#[derive(Debug)]
pub struct Start {
    pub mode: Mode,
    pub says: Option<Says>,
    /// The line for standard error, starting `tensorquill-server: `. For [`Mode::Stopped`], the error to stop with.
    pub line: Option<String>,
    pub lock: Option<StoreLock>,
}

/// Takes the lock of the store `location` names (a folder, a `file://` URL, `s3://` or `gs://`). Called
/// before anything is written to the store (`Ingest::new`, `restore_watchdog`, `store_id`), with or without
/// `--records`. An error is a start that stops (see the module): the lock file cannot be opened, or the lock
/// call failed for a reason that is not a filesystem without locks.
pub fn take(location: &str, chosen: Chosen) -> Result<Start, String> {
    let got = match local_store_root(location) {
        None => (LockGot::ObjectStore, None),
        Some(root) => {
            std::fs::create_dir_all(&root)
                .map_err(|error| format!("cannot make the store folder {}: {error}", root.display()))?;
            let path = root.join(LOCK_FILE);
            let (got, file) = try_lock(&path)?;
            (got, file.map(|file| StoreLock { _file: file, path }))
        }
    };
    let (got, lock) = got;
    Ok(start(chosen, &got, location, lock))
}

fn try_lock(path: &Path) -> Result<(LockGot, Option<File>), String> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|error| format!("cannot open the store's lock file {}: {error}", path.display()))?;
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
            "tensorquill-server: read-only: another ingest server holds the store's lock ({LOCK_FILE} in {location}),              so this server serves reads and stores nothing: no stream, no heartbeat, no folder conversion, no status"
        )),
        (Some(Says::NamesStoreFlag), LockGot::NoLocks(error)) => Some(format!(
            "the default store {location} is on a filesystem without file locks ({error}), so one ingest server a              store cannot be enforced there; give --store DIR, a folder on a local disk"
        )),
        (Some(Says::NotEnforced), LockGot::NoLocks(error)) => Some(format!(
            "tensorquill-server: the store {location} is on a filesystem without file locks ({error}): one ingest              server a store is not enforced there, so run only one on it"
        )),
        (Some(_), _) => Some(format!(
            "tensorquill-server: one ingest server a store is not enforced on an object store ({location}), so run              only one on it"
        )),
    };
    Start { mode, says, line, lock }
}
