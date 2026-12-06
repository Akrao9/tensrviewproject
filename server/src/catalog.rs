//! The catalog (`WAVE_AN_CONTRACT.md` section 1, lane AN-1): a SQLite index of the store on the server's
//! own disk, rebuilt from the store and never the record (Q1's answer).
//!
//! Every row is derived from an object the server has already put in the store, or from a listing of
//! the store, so deleting the file loses nothing but time. The file is never under the store root and
//! never on a network filesystem (D24): [`place`] chooses it by the filesystem's type. A catalog write
//! never holds back an acknowledgement or a status: `storage.rs` offers an event after each put
//! has returned, on a channel of fixed length that never waits ([`events`]); one thread of its own
//! applies them ([`writer`]); builds and resyncs read the store in tasks of the server's runtime
//! ([`build`]); readers take read-only connections through a guard ([`read`]).
//!
//! Two servers on one machine and one store would name the same file, so a server opens it only after
//! it takes an exclusive lock on `<file>.lock` beside it, held by the writer thread until its last write; a server that cannot take
//! the lock runs with the catalog off and says so (section 1.7, Q29's answer).
//!
//! How a server uses it, in order:
//! 1. [`events::channel`], and `Storage::with_events` with its first half, before the first put;
//! 2. the store's ID (`Storage::store_id`), which names the file;
//! 3. [`Catalog::start`] with the second half: the catalog on, off and said, or `--catalog PATH`
//!    refused;
//! 4. [`Catalog::reader`] for the read API;
//! 5. at shutdown, after the last put, [`Catalog::stop`], which writes the clean stop.

mod build;
pub mod events;
pub mod place;
pub mod read;
pub mod schema;
mod writer;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

pub use events::{channel, CatalogEvent, CatalogEvents, CatalogInbox, CatalogState};
pub use place::{CatalogSetting, OffReason, Place, PlaceFrom};
pub use read::{CatalogReader, CatalogStatus, ReadError};
pub use schema::{StartAction, SCHEMA};

use crate::storage::Storage;
use events::{Message, Shared};

/// The catalog's settings, each with its default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogConfig {
    /// `--catalog PATH|off`; by default the file goes where [`place::resolve`] puts it.
    pub setting: CatalogSetting,
    /// The read-only connections at most (section 1.3: two to four).
    pub readers: usize,
    /// The channel's length, in messages. A message that does not fit is counted and its run resynced.
    pub queue: usize,
    /// The most messages applied in one transaction.
    pub batch: usize,
    /// How often the thread looks at the runs listed for a resync, beside each status written.
    pub tick: Duration,
}

impl Default for CatalogConfig {
    fn default() -> Self {
        Self {
            setting: CatalogSetting::Default,
            readers: 4,
            queue: 8_192,
            batch: 64,
            tick: Duration::from_secs(10),
        }
    }
}

/// What [`Catalog::start`] gives when the server may start.
pub enum CatalogStart {
    /// The catalog is open, being built or resynced in the background when the action says so.
    On(Catalog),
    /// No catalog: `line` is said on standard error at start, and reads are answered from the store
    /// (section 2.6).
    Off { reason: OffReason, line: String },
}

/// An open catalog: its writer thread, its readers and the lock beside its file.
pub struct Catalog {
    path: PathBuf,
    action: StartAction,
    from: PlaceFrom,
    moved_aside: Option<PathBuf>,
    shared: Arc<Shared>,
    sender: tokio::sync::mpsc::Sender<Message>,
    writer: Option<std::thread::JoinHandle<()>>,
    ticker: tokio::task::JoinHandle<()>,
    reader: CatalogReader,
}

impl Catalog {
    /// Opens the catalog for the store whose ID is `store_id` (`storage` reads it, and must be made
    /// without events: its reads offer none anyway). `store_root` is the store's folder on a local store
    /// ([`place::local_store_root`]), none for a cloud store. Called inside the server's runtime.
    ///
    /// `Err` is `--catalog PATH` refused (under the store root, or not on a local disk), with the line
    /// that says why: the server does not start. Every other way the catalog cannot be had is
    /// `CatalogStart::Off` with its line, and the server runs without it.
    pub async fn start(
        config: &CatalogConfig,
        inbox: CatalogInbox,
        storage: Storage,
        store_id: &str,
        store_root: Option<&Path>,
    ) -> Result<CatalogStart, String> {
        let place = place::resolve(&config.setting, store_id, SCHEMA, store_root);
        Self::start_at(config, inbox, storage, store_id, place).await
    }

    /// The refusals of `--catalog PATH` that need no store read, made before the server has put anything
    /// in the store (round 3, item 4): a path under the store root or on a network filesystem
    /// ([`place::decide`]), and a path that holds something not a TensorQuill catalog (a folder, another
    /// program's file: [`schema::inspect`]), and a path whose folder is missing (lane AN-2, round 5: a
    /// folder is made only for a default place, so a mistyped path is not made whole). Nothing is made or
    /// changed. Ok for every other setting, and
    /// for a path [`Catalog::start`] then opens.
    pub fn check_flag(config: &CatalogConfig, store_root: Option<&Path>) -> Result<(), String> {
        let CatalogSetting::Path(named) = &config.setting else {
            return Ok(());
        };
        // Judged on the text given, before any `Path` method reads it: an empty name, and a name that
        // ends with a slash (a folder's), are refused (lane AN-2, round 6).
        let given = named.as_os_str().as_encoded_bytes();
        if given.is_empty() {
            return Err("--catalog '': give a file to keep the catalog in, or --catalog off".to_string());
        }
        if given.ends_with(b"/") {
            return Err(refused_flag(named, "it names a folder (it ends with /); name a file"));
        }
        // The store's ID only names a default place; a path given by the flag does not use it.
        match place::resolve(&config.setting, "", SCHEMA, store_root) {
            Place::Refused { line, .. } => Err(line),
            Place::File { path, from } => match not_ours(&path) {
                Some(why) if from == PlaceFrom::Flag => Err(refused_flag(&path, &why)),
                _ if from == PlaceFrom::Flag && !parent_is_a_folder(&path) => Err(refused_flag(
                    &path,
                    "its folder is missing (a folder is made only for the default place)",
                )),
                _ => Ok(()),
            },
            Place::Off { .. } => Ok(()),
        }
    }

    /// [`Catalog::start`] at a place already decided.
    pub async fn start_at(
        config: &CatalogConfig,
        mut inbox: CatalogInbox,
        storage: Storage,
        store_id: &str,
        place: Place,
    ) -> Result<CatalogStart, String> {
        let off = |inbox: &CatalogInbox, reason: OffReason, line: String| {
            inbox.shared.set_state(CatalogState::Off);
            inbox.shared.disabled.store(true, std::sync::atomic::Ordering::Release);
            Ok(CatalogStart::Off { reason, line })
        };
        let (path, from) = match place {
            Place::Refused { line, .. } => {
                inbox.shared.set_state(CatalogState::Off);
                return Err(line);
            }
            Place::Off { reason, line } => return off(&inbox, reason, line),
            Place::File { path, from } => (path, from),
        };
        // Something at the path that is not a catalog of ours is refused, or passed over, before anything
        // is made beside it: no `<path>.lock` is left beside a folder or another program's file.
        if let Some(why) = not_ours(&path) {
            if from == PlaceFrom::Flag {
                inbox.shared.set_state(CatalogState::Off);
                inbox.shared.disabled.store(true, std::sync::atomic::Ordering::Release);
                return Err(refused_flag(&path, &why));
            }
            return off(
                &inbox,
                OffReason::NotOurs,
                format!("tensorquill-server: the catalog is off: {why}; reads are answered from the store"),
            );
        }
        let unusable = |what: &str, error: &dyn std::fmt::Display| {
            format!(
                "tensorquill-server: the catalog is off: {what} {}: {error}; reads are answered from the store",
                path.display()
            )
        };
        if let Some(folder) = path.parent().filter(|folder| !folder.as_os_str().is_empty()) {
            // Made private, as the temporary folder is (`prepare_tmp_folder`), whatever the umask (AUDIT.md B-16).
            let mut builder = std::fs::DirBuilder::new();
            builder.recursive(true);
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            if let Err(error) = builder.create(folder) {
                return off(
                    &inbox,
                    OffReason::Unusable,
                    unusable("cannot make the folder of", &error),
                );
            }
        }
        let mut lock_path = path.as_os_str().to_os_string();
        lock_path.push(".lock");
        let lock_path = PathBuf::from(lock_path);
        let lock_was_there = lock_path.exists();
        let lock = match std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
        {
            Ok(lock) => lock,
            Err(error) => {
                return off(
                    &inbox,
                    OffReason::Unusable,
                    unusable("cannot open the lock beside", &error),
                )
            }
        };
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return off(
                    &inbox,
                    OffReason::Locked,
                    format!(
                        "tensorquill-server: the catalog is off: another server holds {} (one catalog file, one server); reads are answered from the store",
                        lock_path.display()
                    ),
                )
            }
            Err(std::fs::TryLockError::Error(error)) => {
                return off(&inbox, OffReason::Unusable, unusable("cannot lock the file beside", &error))
            }
        }
        let Some(receiver) = inbox.receiver.take() else {
            return off(
                &inbox,
                OffReason::Unusable,
                "tensorquill-server: the catalog is off: its channel was already taken".to_string(),
            );
        };
        let shared = Arc::clone(&inbox.shared);
        let sender = inbox.sender.clone();
        let spawned = writer::spawn(writer::WriterSetup {
            path: path.clone(),
            store_id: store_id.to_string(),
            receiver,
            sender: sender.clone(),
            shared: Arc::clone(&shared),
            storage,
            runtime: tokio::runtime::Handle::current(),
            batch: config.batch.max(1),
            lock,
        });
        let (thread, opened) = match spawned {
            Ok(spawned) => spawned,
            Err(error) => {
                return off(
                    &inbox,
                    OffReason::Unusable,
                    unusable("cannot start the thread for", &error),
                )
            }
        };
        let opened = match opened.await {
            Ok(Ok(opened)) => opened,
            Ok(Err(writer::OpenError::NotOurs(why))) => {
                let _ = thread.join();
                // Something not a catalog took the path between the look above and the open: the lock this
                // start made beside it goes, so nothing new is left there.
                if !lock_was_there {
                    let _ = std::fs::remove_file(&lock_path);
                }
                if from == PlaceFrom::Flag {
                    inbox.shared.set_state(CatalogState::Off);
                    inbox.shared.disabled.store(true, std::sync::atomic::Ordering::Release);
                    return Err(refused_flag(&path, &why));
                }
                return off(
                    &inbox,
                    OffReason::NotOurs,
                    format!("tensorquill-server: the catalog is off: {why}; reads are answered from the store"),
                );
            }
            Ok(Err(writer::OpenError::Passing(why))) => {
                let _ = thread.join();
                return off(
                    &inbox,
                    OffReason::Unusable,
                    format!("tensorquill-server: the catalog is off for this start: {why}; the file is left as it is, and reads are answered from the store"),
                );
            }
            Err(_) => {
                let _ = thread.join();
                return off(
                    &inbox,
                    OffReason::Unusable,
                    unusable("the thread ended while opening", &"no reason given"),
                );
            }
        };
        let reader = match CatalogReader::open(path.clone(), config.readers, Arc::clone(&shared)) {
            Ok(reader) => reader,
            Err(error) => {
                let _ = sender.send(Message::Halt).await;
                let _ = tokio::task::spawn_blocking(move || thread.join()).await;
                return off(&inbox, OffReason::Unusable, unusable("cannot open a reader of", &error));
            }
        };
        let tick = config.tick;
        let ticking = sender.clone();
        let ticker = tokio::spawn(async move {
            loop {
                tokio::time::sleep(tick).await;
                if let Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) = ticking.try_send(Message::Tick) {
                    break;
                }
            }
        });
        Ok(CatalogStart::On(Catalog {
            path,
            action: opened.action,
            from,
            moved_aside: opened.moved_aside,
            shared,
            sender,
            writer: Some(thread),
            ticker,
            reader,
        }))
    }

    /// What was done with the file at start (section 1.5).
    pub fn action(&self) -> StartAction {
        self.action
    }

    /// The line a server says at start: the file, where it came from, and what was done with it.
    pub fn start_line(&self) -> String {
        let from = match self.from {
            PlaceFrom::Flag => "named by --catalog",
            PlaceFrom::State => "in the state folder",
            PlaceFrom::Temporary => "in the per-user temporary folder (the state folder is not on a local disk)",
        };
        let done = match self.action {
            StartAction::Build(why) => format!("building it from the store ({})", why.as_str()),
            StartAction::Resync => {
                "reading every run again from the store (the last server did not stop cleanly)".to_string()
            }
            StartAction::Open => "opened".to_string(),
        };
        let aside = self
            .moved_aside
            .as_ref()
            .map(|aside| format!("; the damaged file was moved to {}", aside.display()))
            .unwrap_or_default();
        format!(
            "tensorquill-server: catalog {} ({from}): {done}{aside}",
            self.path.display()
        )
    }

    /// The read side, for the read API. Cloned freely.
    pub fn reader(&self) -> CatalogReader {
        self.reader.clone()
    }

    /// `catalog` in `/v1/status`.
    pub fn status(&self) -> CatalogStatus {
        CatalogStatus::of(&self.shared)
    }

    /// Applies what is queued, writes `clean_stop = 1` and joins the thread. Called after the server's
    /// last put (after `Ingest::stop`), so the clean stop is not ahead of the store. While a build or
    /// resync is still reading, or a message is counted stale, the clean stop is not written, and the
    /// next start resyncs.
    pub async fn stop(mut self) {
        self.end(Message::Stop).await;
    }

    /// Ends the thread without writing the clean stop, as a crash leaves the file: the next start
    /// resyncs. For tests of what a crash leaves.
    pub async fn halt(mut self) {
        self.end(Message::Halt).await;
    }

    async fn end(&mut self, message: Message) {
        self.ticker.abort();
        let stopping = matches!(message, Message::Stop);
        let _ = self.sender.send(message).await;
        if let Some(thread) = self.writer.take() {
            let _ = tokio::task::spawn_blocking(move || thread.join()).await;
        }
        if stopping {
            // Offers after the last put find no thread; they are not counted.
            self.shared.disabled.store(true, std::sync::atomic::Ordering::Release);
        }
        self.shared.set_state(CatalogState::Off);
    }
}

/// What is at `path` when it is not a catalog of ours (a folder, another program's file), named as the
/// writer's open names it; none when the path is free, empty or one of ours, or cannot be looked at now.
fn not_ours(path: &Path) -> Option<String> {
    match schema::inspect(path) {
        schema::Found::NotOurs(what) => Some(format!(
            "{} is {what}, not a TensorQuill catalog; it is left as it is",
            path.display()
        )),
        _ => None,
    }
}

/// Whether the folder a file would be made in is there (a bare file name's folder is the working one).
fn parent_is_a_folder(path: &Path) -> bool {
    match path.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder.is_dir(),
        _ => true,
    }
}

/// The line that stops a server whose `--catalog PATH` holds something not a catalog of ours.
fn refused_flag(path: &Path, why: &str) -> String {
    format!(
        "--catalog {}: {why}; name a new file or one of TensorQuill's catalogs, or --catalog off",
        path.display()
    )
}

impl Drop for Catalog {
    /// A catalog dropped without [`Catalog::stop`] ends its thread as a crash would (no clean stop
    /// written), without waiting for it: the halt flag is set, which the thread reads after the handful
    /// it holds, and a `Halt` is offered to wake it if it waits on an empty channel (when the channel is
    /// full the offer is lost, but then the thread is not waiting). The thread owns the lock beside the
    /// file, so it holds the lock until its last write.
    fn drop(&mut self) {
        self.ticker.abort();
        if self.writer.is_some() {
            self.shared.halt.store(true, std::sync::atomic::Ordering::Release);
            let _ = self.sender.try_send(Message::Halt);
        }
    }
}
