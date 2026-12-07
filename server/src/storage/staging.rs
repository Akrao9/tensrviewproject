//! The staging files a write stopped part-way leaves in a store on local disk (`object_store`'s local store
//! writes an object into a staging file beside it, then renames it), and their removal when the server starts:
//! [`remove_staging`], which walks only the folders the server writes objects in ([`Written`]).
//!
//! It uses the store's file names and name tests from the parent and its siblings, and the standard library's
//! file system calls; it never goes through `object_store`.

use super::create::is_probe;
use super::{ATTEMPTS_FILE, INCIDENTS_FILE, MANIFEST_FILE, SCALARS_PREFIX, STATUS_FILE, STORE_FILE};

/// The most names of staging files said in the start line ([`StagingSwept::line`]); the count says the rest.
const STAGING_NAMES_SAID: usize = 3;

/// The object a staging file was made for, from its name: what a store on local disk writes an object into before it
/// renames it to the object's own name (`object_store`'s `LocalFileSystem`, 0.14: `<object name>#<n>`, `n` a whole
/// number from 1). A write stopped part-way (the server killed with SIGKILL, the machine powered off) leaves it there,
/// and nothing lists or reads it. No object name the server writes holds a `#` on disk: `object_store` writes one in
/// a name as `%23` (a records file `exp#1.rank0.jsonl` has the offset object `folder/exp%231.rank0.jsonl.json`), so the
/// `#` of a staging file of the server's objects is the only one in its name, and splitting at the last `#` or at the
/// first, as `LocalFileSystem` does to leave a name out of a listing, finds the same object. None for any other name.
pub fn staged_object(name: &str) -> Option<&str> {
    let (object, number) = name.rsplit_once('#')?;
    (!object.is_empty() && !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())).then_some(object)
}

/// The folders of a store the server writes objects in, as [`remove_staging`] walks them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Written {
    /// The store's root: `store.json`.
    Root,
    /// `runs/`: the run folders, no object of its own.
    Runs,
    /// `runs/<run_id>/`: `watchdog.json` and `run.json`.
    Run,
    /// `runs/<run_id>/rank=<rank>/`: `incidents.json` and `attempts.json`.
    Rank,
    /// `runs/<run_id>/rank=<rank>/attempt=<attempt>/`: `part-*.parquet` and `scalars-*.parquet`.
    Attempt,
    /// `runs/<run_id>/rank=<rank>/attempt=<attempt>/ledger/`: the ledger's entries, `<n:020>.json` (`ledger.rs`).
    Ledger,
    /// `folder/`: the folder reader's offsets, `<records file name>.json` (`folder::offset`).
    Offsets,
}

impl Written {
    /// The folder of this kind a subfolder named `name` is, if the server writes in it.
    fn child(self, name: &str) -> Option<Written> {
        match self {
            Written::Root => match name {
                "runs" => Some(Written::Runs),
                crate::folder::offset::OFFSETS_FOLDER => Some(Written::Offsets),
                _ => None,
            },
            Written::Runs => crate::read::possible_run_id(name).then_some(Written::Run),
            Written::Run => name
                .strip_prefix("rank=")
                .filter(|rank| written_number(rank) && rank.parse::<i32>().is_ok())
                .map(|_| Written::Rank),
            Written::Rank => name
                .strip_prefix("attempt=")
                .filter(|attempt| written_number(attempt) && attempt.parse::<i64>().is_ok())
                .map(|_| Written::Attempt),
            Written::Attempt => (name == crate::ledger::LEDGER_FOLDER).then_some(Written::Ledger),
            Written::Ledger | Written::Offsets => None,
        }
    }

    /// Whether the server writes an object named `object` in a folder of this kind.
    pub(super) fn writes(self, object: &str) -> bool {
        match self {
            Written::Root => object == STORE_FILE || is_probe(object),
            Written::Runs => false,
            Written::Run => object == STATUS_FILE || object == MANIFEST_FILE,
            Written::Rank => object == INCIDENTS_FILE || object == ATTEMPTS_FILE,
            Written::Attempt => {
                object.ends_with(".parquet") && (object.starts_with("part-") || object.starts_with(SCALARS_PREFIX))
            }
            Written::Ledger => crate::ledger::entry_number(object).is_some(),
            Written::Offsets => object
                .strip_suffix(".json")
                .is_some_and(|records| crate::folder::names::records_name(records).is_some()),
        }
    }
}

/// Whether `text` is a number as the server writes a rank or an attempt in a folder's name (`rank={rank}`,
/// `attempt={attempt}`, Rust's `Display` of a number ingest takes only when it is not negative): ASCII digits, no sign,
/// and no leading zero but `0` itself. `rank=007`, `rank=+0` and `attempt=-1` are no folder the server writes.
fn written_number(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()) && (text == "0" || !text.starts_with('0'))
}

/// Whether `folder` holds a store of its own (its lock file or its `store.json`, each a regular file): a store nested
/// in this one, whose staging files are its own server's. A folder of such a name (a run named `store.json` is a run
/// ID the server takes) is no marker.
fn holds_a_store(folder: &std::path::Path) -> bool {
    [crate::store_lock::LOCK_FILE, STORE_FILE]
        .iter()
        .any(|marker| std::fs::symlink_metadata(folder.join(marker)).is_ok_and(|found| found.is_file()))
}

/// The staging files [`remove_staging`] removed and those it could not, and the folders it could not list, each with
/// its path under the store root.
#[derive(Debug, Default)]
pub struct StagingSwept {
    pub removed: Vec<std::path::PathBuf>,
    pub failed: Vec<(std::path::PathBuf, String)>,
    pub unlisted: Vec<(std::path::PathBuf, String)>,
}

impl StagingSwept {
    /// The start line: how many were removed and the first few by name, how many could not be, and the folders that
    /// could not be listed; none when there is nothing of these to say.
    pub fn line(&self) -> Option<String> {
        if self.removed.is_empty() && self.failed.is_empty() && self.unlisted.is_empty() {
            return None;
        }
        let mut line = format!(
            "tensorquill-server: removed {} staging {} that a write stopped part-way left in the store (never a \
             stored object; a server killed while it wrote leaves them)",
            self.removed.len(),
            if self.removed.len() == 1 { "file" } else { "files" },
        );
        if !self.removed.is_empty() {
            let mut shown: Vec<String> = self
                .removed
                .iter()
                .take(STAGING_NAMES_SAID)
                .map(|path| path.display().to_string())
                .collect();
            if self.removed.len() > STAGING_NAMES_SAID {
                shown.push(format!("and {} more", self.removed.len() - STAGING_NAMES_SAID));
            }
            line.push_str(&format!(": {}", shown.join(", ")));
        }
        let first = |list: &[(std::path::PathBuf, String)]| {
            let (path, error) = &list[0];
            format!(
                "{}: {error}{}",
                path.display(),
                if list.len() > 1 { ", and others" } else { "" }
            )
        };
        if !self.failed.is_empty() {
            line.push_str(&format!(
                "; {} staging {} could not be removed and stay ({})",
                self.failed.len(),
                if self.failed.len() == 1 { "file" } else { "files" },
                first(&self.failed)
            ));
        }
        if !self.unlisted.is_empty() {
            line.push_str(&format!(
                "; {} {} could not be listed, so staging files in {} were not looked for ({})",
                self.unlisted.len(),
                if self.unlisted.len() == 1 { "folder" } else { "folders" },
                if self.unlisted.len() == 1 { "it" } else { "them" },
                first(&self.unlisted)
            ));
        }
        Some(line)
    }
}

/// Removes the staging files a write stopped part-way left under `root`, a store on local disk, and says which. Only
/// the folders the server writes objects in are read (the root, `runs/` down to each attempt's folder, and the folder
/// reader's `folder/`), each once, and only a regular file whose name is `<object>#<n>` for an object the server
/// writes in that folder is removed ([`Written::writes`]): `store.json`, the probe `create-probe-<hex>.json`,
/// `watchdog.json`, `run.json`, `incidents.json`, `attempts.json`, `part-*.parquet`, `scalars-*.parquet`, a
/// ledger entry `ledger/<n:020>.json` and `<records file>.json`. Anything
/// else is left and never counted: another program's files beside the store, a folder or a link, and every folder
/// below the root that holds a store of its own ([`holds_a_store`]). No link is followed. Until a check of Dec 4,
/// 2026 the walk read every folder under the root and removed any `<anything>#<n>`, so a store given as a folder
/// holding other data lost such files of it.
///
/// Only the ingest server that holds the store's lock on a filesystem read as local calls it, at start and before its
/// first write (`main.rs`), so no other writer of this store is in the middle of one; never a read-only server,
/// never on an object store. A folder that cannot be listed (`unlisted`) and a file that cannot be removed
/// (`failed`) are said and change nothing else.
pub fn remove_staging(root: &std::path::Path) -> StagingSwept {
    let mut swept = StagingSwept::default();
    // A path under the root as said in the line: the root itself as `.`.
    let shown = |path: &std::path::Path| match path.strip_prefix(root) {
        Ok(under) if under.as_os_str().is_empty() => std::path::PathBuf::from("."),
        Ok(under) => under.to_path_buf(),
        Err(_) => path.to_path_buf(),
    };
    let mut folders = vec![(root.to_path_buf(), Written::Root)];
    while let Some((folder, written)) = folders.pop() {
        if written != Written::Root && holds_a_store(&folder) {
            continue;
        }
        let entries = match std::fs::read_dir(&folder) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                swept.unlisted.push((shown(&folder), error.to_string()));
                continue;
            }
        };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let path = entry.path();
            if kind.is_dir() {
                if let Some(child) = written.child(name) {
                    folders.push((path, child));
                }
            } else if kind.is_file() && staged_object(name).is_some_and(|object| written.writes(object)) {
                match std::fs::remove_file(&path) {
                    Ok(()) => swept.removed.push(shown(&path)),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => swept.failed.push((shown(&path), error.to_string())),
                }
            }
        }
    }
    swept.removed.sort();
    swept
}
