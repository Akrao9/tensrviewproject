//! The default derived store (section 3, D3; Q5 a with the owner's addition): where the parts of a records
//! folder go when no `--store` is given.
//!
//! - **The folder:** `<cache>/tensorquill/stores/<name>-<key>`, `<cache>` being `$XDG_CACHE_HOME` when it is
//!   set and absolute (on every platform, macOS too), else `~/Library/Caches` on macOS and `~/.cache` elsewhere. `<name>` is the records folder's own name, so a user can tell the stores apart by eye.
//! - **The key:** the first 16 hex digits of the SHA-256 of the records folder's real path (every link
//!   resolved), followed by a newline and the machine's name when the cache folder is on a network filesystem
//!   or one whose type could not be read (`catalog::place::filesystem_kind`, the read API contract's reading),
//!   so two machines never share a default store there.
//! - **No default store** (no home folder, a cache folder that cannot be made, or one whose real path is under
//!   the temporary directory): an error naming `--store`. It never falls back to the temporary directory.
//! - The folder holds `source.json`, naming the records folder's real path, written once the store's lock is
//!   taken ([`write_source`]), never by a read-only server.
//!
//! Which characters of the name are kept is this lane's choice (Q5's answer left it): ASCII letters, digits,
//! `-`, `_` and `.`, any other character written as `_`, leading dots left out (a folder name starting with
//! a dot is hidden), at most 64 characters, and `records` for a name with nothing left.

use std::path::{Path, PathBuf};

use crate::catalog::place::{filesystem_kind, real_path, FsKind};

use crate::proof::{hex, sha256};

/// The hex digits of the key (`rules.store_key_hex_digits` of the shared cases).
pub const KEY_HEX_DIGITS: usize = 16;
/// The most characters of the records folder's name kept in front of the key.
pub const NAME_MAX_CHARS: usize = 64;
/// The file beside the parts that names the records folder.
pub const SOURCE_FILE: &str = "source.json";

/// The key of a records folder's default store: [`KEY_HEX_DIGITS`] hex digits of the SHA-256 of its real path,
/// with a newline and `host` after it when given (the cache folder on a network filesystem or of a type that
/// could not be read).
pub fn store_key(real: &Path, host: Option<&str>) -> String {
    let mut text = path_bytes(real);
    if let Some(host) = host {
        text.push(b'\n');
        text.extend_from_slice(host.as_bytes());
    }
    let mut key = hex(&sha256(&text));
    key.truncate(KEY_HEX_DIGITS);
    key
}

#[cfg(unix)]
fn path_bytes(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    path.as_os_str().as_bytes().to_vec()
}

#[cfg(not(unix))]
fn path_bytes(path: &Path) -> Vec<u8> {
    path.to_string_lossy().into_owned().into_bytes()
}

/// Whether the key holds the machine's name: the cache folder anywhere but on a filesystem read as local (D3).
pub fn key_holds_host(cache: FsKind) -> bool {
    !cache.is_local()
}

/// The records folder's name as it is kept in front of the key (see the module).
pub fn kept_name(name: &str) -> String {
    let kept: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "-_.".contains(c) {
                c
            } else {
                '_'
            }
        })
        .skip_while(|c| *c == '.')
        .take(NAME_MAX_CHARS)
        .collect();
    if kept.is_empty() {
        "records".to_string()
    } else {
        kept
    }
}

/// `<name>-<key>`, the store's folder under `stores/`.
pub fn store_folder_name(real: &Path, key: &str) -> String {
    let name = real
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    format!("{}-{key}", kept_name(&name))
}

/// What the default store is chosen from: the environment, the platform and the temporary folders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheFolders {
    pub home: Option<PathBuf>,
    pub xdg_cache: Option<PathBuf>,
    /// Whether the platform's cache folder is macOS's `~/Library/Caches`.
    pub macos: bool,
    /// The temporary folders a store may never be under: `$TMPDIR`, `/tmp` and `/var/tmp`.
    pub tmp: Vec<PathBuf>,
}

impl CacheFolders {
    /// As this process's environment names them. A relative `HOME` or `XDG_CACHE_HOME` is ignored, as the XDG
    /// base directory specification has it for the second.
    pub fn from_env() -> Self {
        let absolute = |name: &str| {
            std::env::var_os(name)
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
        };
        let mut tmp = vec![PathBuf::from("/tmp"), PathBuf::from("/var/tmp")];
        tmp.extend(absolute("TMPDIR"));
        Self {
            home: absolute("HOME"),
            xdg_cache: absolute("XDG_CACHE_HOME"),
            macos: cfg!(target_os = "macos"),
            tmp,
        }
    }

    /// `<cache>/tensorquill/stores`, or why there is none.
    pub fn stores_folder(&self) -> Result<PathBuf, String> {
        // An absolute XDG_CACHE_HOME is taken on macOS too: the user (or a test) named a cache folder.
        let cache = match (&self.xdg_cache, self.macos) {
            (Some(cache), _) => Some(cache.clone()),
            (None, true) => self.home.as_ref().map(|home| home.join("Library").join("Caches")),
            (None, false) => self.home.as_ref().map(|home| home.join(".cache")),
        };
        let cache = cache.ok_or("no home folder is named (HOME is not set to an absolute path)")?;
        Ok(cache.join("tensorquill").join("stores"))
    }
}

/// A records folder's default store, chosen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DefaultStore {
    /// The records folder's real path.
    pub records: PathBuf,
    /// The store's folder: what `--store` would name.
    pub folder: PathBuf,
    pub key: String,
    /// The type the cache folder's filesystem was read as.
    pub cache: FsKind,
    /// The machine's name, when the key holds it.
    pub host: Option<String>,
}

impl DefaultStore {
    /// The start line (section 3.2 a), on standard error before the listening lines.
    pub fn start_line(&self) -> String {
        format!(
            "tensorquill-server: records {}, store {}",
            self.records.display(),
            self.folder.display()
        )
    }
}

/// The line a start with no default store stops with: it names `--store`.
pub fn no_default_store(why: &str) -> String {
    format!("no default store for --records ({why}); give --store DIR, a folder on a local disk")
}

/// The records folder's real path, or why it cannot be read.
pub fn records_real_path(records: &Path) -> Result<PathBuf, String> {
    let real = records
        .canonicalize()
        .map_err(|error| format!("--records {}: {error}", records.display()))?;
    if !real.is_dir() {
        return Err(format!("--records {}: not a folder", records.display()));
    }
    Ok(real)
}

/// The default store of `records` as this process finds it: [`default_store_with`] over the environment, the
/// filesystem's type and the machine's name. Nothing is made or written: [`make`] makes the folder.
pub fn default_store(records: &Path) -> Result<DefaultStore, String> {
    default_store_with(
        records,
        &CacheFolders::from_env(),
        |path| filesystem_kind(path).0,
        host_name,
    )
}

/// [`default_store`] with what it reads given: the cache folders, the reading of a folder's filesystem type, and
/// the machine's name. The stores folder is made (with its parents) before its type and real path are read, so
/// both are of the folder itself.
pub fn default_store_with(
    records: &Path,
    folders: &CacheFolders,
    kind_of: impl Fn(&Path) -> FsKind,
    host: impl Fn() -> Result<String, String>,
) -> Result<DefaultStore, String> {
    let real = records_real_path(records)?;
    let stores = folders.stores_folder().map_err(|why| no_default_store(&why))?;
    // Nothing is made here: the folder is made by [`make`], once every check of the start is passed. Its real path
    // is read by its existing part, and its filesystem's type on its nearest existing parent.
    let stores_real = real_path(&stores);
    if stores_real.starts_with(&real) {
        return Err(no_default_store(&format!(
            "the cache folder {} is inside the records folder, which is never written into",
            stores_real.display()
        )));
    }
    for tmp in &folders.tmp {
        let tmp_real = real_path(tmp);
        if stores_real.starts_with(&tmp_real) {
            return Err(no_default_store(&format!(
                "the cache folder {} is under the temporary folder {}",
                stores_real.display(),
                tmp_real.display()
            )));
        }
    }
    let cache = kind_of(&stores_real);
    let host = if key_holds_host(cache) {
        Some(host().map_err(|why| {
            no_default_store(&format!(
                "the cache folder is on a {} filesystem, so the key holds the machine's name, which cannot be read: {why}",
                cache.as_str()
            ))
        })?)
    } else {
        None
    };
    let key = store_key(&real, host.as_deref());
    let folder = stores_real.join(store_folder_name(&real, &key));
    Ok(DefaultStore {
        records: real,
        folder,
        key,
        cache,
        host,
    })
}

/// Makes the default store's folder (with its parents), once the start's checks are passed.
pub fn make(store: &DefaultStore) -> Result<(), String> {
    std::fs::create_dir_all(&store.folder).map_err(|error| {
        no_default_store(&format!(
            "the store folder {} cannot be made: {error}",
            store.folder.display()
        ))
    })
}

/// Refuses a folder the server would write (`what`: a catalog, a store) at or inside the records folder, both paths
/// real (every link resolved; a path not made yet by its nearest existing part).
pub fn not_inside_records(path: &Path, records: &Path, what: &str) -> Result<(), String> {
    let (inside, records_real) = (real_path(path), real_path(records));
    if inside.starts_with(&records_real) {
        return Err(format!(
            "{what} {} is the records folder or inside it ({}); the folder of records is never written into",
            path.display(),
            records_real.display()
        ));
    }
    Ok(())
}

/// Writes `source.json` in the store's folder, naming the records folder (by a scratch file and a rename). For
/// an ingest server only: a read-only one writes nothing.
pub fn write_source(store: &DefaultStore) -> Result<(), String> {
    let document = serde_json::json!({
        "records": store.records.to_string_lossy(),
        "key": store.key,
        "host": store.host,
    });
    let path = store.folder.join(SOURCE_FILE);
    let scratch = store.folder.join(format!(".{SOURCE_FILE}.{}.tmp", std::process::id()));
    let text = serde_json::to_string_pretty(&document).map_err(|error| error.to_string())? + "\n";
    std::fs::write(&scratch, text)
        .and_then(|()| std::fs::rename(&scratch, &path))
        .map_err(|error| {
            let _ = std::fs::remove_file(&scratch);
            format!("cannot write {}: {error}", path.display())
        })?;
    // Best-effort sweep of stale `.source.json.<pid>.tmp` files left by a killed earlier server.
    if let Ok(entries) = std::fs::read_dir(&store.folder) {
        let prefix = format!(".{SOURCE_FILE}.");
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if let Some(pid) = name.strip_prefix(&prefix).and_then(|rest| rest.strip_suffix(".tmp")) {
                if !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()) {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }
    Ok(())
}

/// The check `main.rs` makes when both `--records` and `--store` name folders: the store is not the records folder
/// and not inside it, since the folder of records is never written into (section 1.1). Both paths are compared
/// real (every link resolved, a store not made yet by its nearest existing parent).
pub fn store_inside_records(store: &Path, records: &Path) -> Result<(), String> {
    let (store_real, records_real) = (real_path(store), real_path(records));
    if store_real.starts_with(&records_real) {
        return Err(format!(
            "--store {} is the records folder or inside it ({}); the folder of records is never written into: give \
             a store elsewhere",
            store.display(),
            records_real.display()
        ));
    }
    Ok(())
}

/// The records folder inside the store, or the store itself (section 1.1, both ways): the reader would read what
/// the server writes there. Compared by real paths, as [`store_inside_records`].
pub fn records_inside_store(records: &Path, store: &Path) -> Result<(), String> {
    let (records_real, store_real) = (real_path(records), real_path(store));
    if records_real.starts_with(&store_real) {
        return Err(format!(
            "--records {} is the store or inside it ({}); the server would read what it writes: give a records \
             folder outside the store",
            records.display(),
            store_real.display()
        ));
    }
    Ok(())
}

/// The machine's name, from `gethostname`.
#[cfg(unix)]
pub fn host_name() -> Result<String, String> {
    let mut buffer = [0u8; 256];
    // SAFETY: the buffer is valid and writable for its whole length, which is the length passed.
    let failed = unsafe { libc::gethostname(buffer.as_mut_ptr().cast(), buffer.len()) } != 0;
    if failed {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let end = buffer.iter().position(|byte| *byte == 0).unwrap_or(buffer.len());
    let name = String::from_utf8_lossy(&buffer[..end]).into_owned();
    if name.is_empty() {
        return Err("the machine's name is empty".to_string());
    }
    Ok(name)
}

#[cfg(not(unix))]
pub fn host_name() -> Result<String, String> {
    std::env::var("COMPUTERNAME").map_err(|_| "COMPUTERNAME is not set".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_source_sweeps_stale_tmp_files() {
        let dir = tempfile::tempdir().unwrap();
        let stale = dir.path().join(".source.json.99999.tmp");
        let keep = dir.path().join(".source.json.note.tmp");
        std::fs::write(&stale, "partial").unwrap();
        std::fs::write(&keep, "keep").unwrap();
        let store = DefaultStore {
            records: dir.path().to_path_buf(),
            folder: dir.path().to_path_buf(),
            key: "k".to_string(),
            cache: FsKind::Local,
            host: None,
        };
        write_source(&store).unwrap();
        assert!(!stale.exists(), "numeric pid tmp file should be swept");
        assert!(keep.exists(), "non-pid file should be left alone");
        assert!(dir.path().join(SOURCE_FILE).exists());
    }
}
