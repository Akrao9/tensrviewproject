//! Schema 2 of the catalog (`WAVE_AN_CONTRACT.md` section 1.3, Q34's answer), how its file is opened,
//! and what a server does with the file it finds at start (section 1.5).
//!
//! Every column is derived from an object already in the store; none is the only copy of anything.
//! Schema 2 holds `catalog`, `runs`, `ranks`, `files`, `reports`, `incidents` and `kind_checks`;
//! `files.family` is `part` or `scalars`. Schema 1 (until Dec 6, 2026) also held an `attempts` table and six
//! `files` columns that nothing read; a server of schema 2 opening its file (the same name then) kept those and
//! served, but a server of schema 1 opening a file of schema 2 could not apply a part's event ("no such table:
//! attempts"), measured that day, so the number was raised. The columns `listed_in` and `retired_in` and
//! the tables `manifests` and `snapshots` are 0.2.0's, which raises the number.
//!
//! **A schema change, with no migration crate:** any change to a table or to what a column means
//! raises [`SCHEMA`]. The number is in the file's name (`place::file_name`), so a new binary makes a
//! new file and builds it from the store, and the old file is left to the old binary.

use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::{Connection, OpenFlags, OptionalExtension};

/// The catalog's schema number, held in `PRAGMA user_version` and in the file's name.
pub const SCHEMA: u32 = 2;

/// The tables of schema 2.
pub(crate) const TABLES: &str = "
CREATE TABLE catalog (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT
);
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY NOT NULL,
    project TEXT,
    name TEXT,
    run_id_source TEXT,
    world_size INTEGER,
    state TEXT,
    last_step INTEGER,
    status_written_ms INTEGER,
    manifest_json TEXT
);
CREATE INDEX runs_by_status ON runs (status_written_ms DESC, run_id);
CREATE TABLE ranks (
    run_id TEXT NOT NULL,
    rank INTEGER NOT NULL,
    state TEXT,
    severity TEXT,
    owner_attempt INTEGER,
    last_step INTEGER,
    end_state TEXT,
    host TEXT,
    status_json TEXT,
    PRIMARY KEY (run_id, rank)
);
CREATE TABLE files (
    key TEXT PRIMARY KEY NOT NULL,
    run_id TEXT NOT NULL,
    rank INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    family TEXT NOT NULL,
    last_step INTEGER
);
CREATE INDEX files_by_rank ON files (run_id, rank, attempt);
CREATE TABLE reports (
    run_id TEXT NOT NULL,
    rank INTEGER NOT NULL,
    attempt INTEGER,
    last_step INTEGER,
    steps INTEGER,
    rebuilds INTEGER,
    written_ms INTEGER,
    document_json TEXT,
    PRIMARY KEY (run_id, rank)
);
CREATE TABLE incidents (
    run_id TEXT NOT NULL,
    rank INTEGER NOT NULL,
    kind TEXT NOT NULL,
    class TEXT,
    step INTEGER,
    reportable_step INTEGER,
    entry_json TEXT,
    PRIMARY KEY (run_id, rank, kind)
);
CREATE TABLE kind_checks (
    run_id TEXT NOT NULL,
    rank INTEGER NOT NULL,
    kind TEXT NOT NULL,
    state TEXT,
    records INTEGER,
    records_needed INTEGER,
    enough_history INTEGER,
    PRIMARY KEY (run_id, rank, kind)
);
";

/// The table names of schema 2, in the order [`TABLES`] makes them.
pub const TABLE_NAMES: [&str; 7] = [
    "catalog",
    "runs",
    "ranks",
    "files",
    "reports",
    "incidents",
    "kind_checks",
];

/// SQLite's busy timeout on every connection (section 1.3).
pub(crate) const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

/// The cap on the WAL file's size after a checkpoint, 64 MiB. SQLite's own passive checkpoints are left
/// to run (every 1,000 pages by default); the server schedules no truncating checkpoint of its own.
pub(crate) const JOURNAL_SIZE_LIMIT: i64 = 64 * 1024 * 1024;

/// What a server finds in the catalog's file at start: the inputs of section 1.5's table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StartFacts {
    pub file: bool,
    pub user_version_ok: bool,
    pub quick_check_ok: bool,
    pub store_id_ok: bool,
    pub clean_stop: bool,
}

impl StartFacts {
    /// A file that is ours by its header and that SQLite calls corrupt or not a database: section 1.5's
    /// file that "cannot be opened", which is damaged.
    pub fn damaged() -> Self {
        Self {
            file: true,
            user_version_ok: true,
            quick_check_ok: false,
            store_id_ok: false,
            clean_stop: false,
        }
    }
}

/// The catalog's mark in its SQLite header (`PRAGMA application_id`, bytes 68 to 71, big-endian): "TQC1".
/// Written into a new file first, before WAL journaling is turned on, so it is in the main file itself
/// and not only in a WAL a crash could leave behind.
pub const APPLICATION_ID: i32 = 0x5451_4331;

/// What is at the catalog's path before anything opens it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Found {
    Missing,
    /// A file of no bytes: what a crash just after SQLite made the file leaves; nothing to lose.
    Empty,
    /// A SQLite file whose header carries [`APPLICATION_ID`]: the only kind ever moved aside or rebuilt.
    Ours,
    /// Something else (a folder, a file that is not SQLite, a SQLite file without the mark), named.
    NotOurs(String),
    /// It could not be looked at this time (permissions, too many open files).
    Unreadable(String),
}

/// Looks at `path` without SQLite: its kind, its size and its first 100 bytes, the SQLite header.
pub fn inspect(path: &Path) -> Found {
    use std::io::Read;
    let meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Found::Missing,
        Err(error) => return Found::Unreadable(error.to_string()),
    };
    if meta.is_dir() {
        return Found::NotOurs("a folder".to_string());
    }
    if !meta.is_file() {
        return Found::NotOurs("not a regular file".to_string());
    }
    if meta.len() == 0 {
        return Found::Empty;
    }
    let mut header = [0u8; 100];
    let read = std::fs::File::open(path).and_then(|mut file| file.read_exact(&mut header));
    match read {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
            return Found::NotOurs("a file too short to be a SQLite database".to_string())
        }
        Err(error) => return Found::Unreadable(error.to_string()),
    }
    if &header[..16] != b"SQLite format 3\0" {
        return Found::NotOurs("a file that is not a SQLite database".to_string());
    }
    let id = i32::from_be_bytes([header[68], header[69], header[70], header[71]]);
    if id != APPLICATION_ID {
        return Found::NotOurs(format!("a SQLite database of another program (application ID {id:#x})"));
    }
    Found::Ours
}

/// Whether SQLite's error says the file is damaged (corrupt, or not a database), as against an error
/// that may pass (busy, locked, permissions, out of memory or handles, an I/O error).
pub(crate) fn is_damage(error: &rusqlite::Error) -> bool {
    matches!(
        error,
        rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error {
                code: rusqlite::ErrorCode::DatabaseCorrupt | rusqlite::ErrorCode::NotADatabase,
                ..
            },
            _
        )
    )
}

/// What the server does with the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartAction {
    /// Build every run from the store, for the reason given.
    Build(BuildWhy),
    /// The last server did not stop cleanly: every run is read again from the store, finished ones too
    /// (section 1.5 says every run not finished or abandoned; an event lost in the channel at a crash is
    /// on no list, and a finished run can still be written to, so none is passed over).
    Resync,
    /// Open the file as it is.
    Open,
}

/// Why a build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildWhy {
    Missing,
    Version,
    Damaged,
    StoreReplaced,
}

impl BuildWhy {
    pub fn as_str(self) -> &'static str {
        match self {
            BuildWhy::Missing => "missing",
            BuildWhy::Version => "version",
            BuildWhy::Damaged => "damaged",
            BuildWhy::StoreReplaced => "store_replaced",
        }
    }
}

impl StartAction {
    /// `build`, `resync` or `open`.
    pub fn as_str(self) -> &'static str {
        match self {
            StartAction::Build(_) => "build",
            StartAction::Resync => "resync",
            StartAction::Open => "open",
        }
    }

    /// The reason, as `catalog.last_rebuild` holds it: none for an open.
    pub fn why(self) -> Option<&'static str> {
        match self {
            StartAction::Build(why) => Some(why.as_str()),
            StartAction::Resync => Some("unclean_stop"),
            StartAction::Open => None,
        }
    }
}

/// Section 1.5's table, in its order: no file, then the schema number, then `PRAGMA quick_check`, then
/// the store's ID, then a clean stop.
pub fn start_action(facts: &StartFacts) -> StartAction {
    if !facts.file {
        StartAction::Build(BuildWhy::Missing)
    } else if !facts.user_version_ok {
        StartAction::Build(BuildWhy::Version)
    } else if !facts.quick_check_ok {
        StartAction::Build(BuildWhy::Damaged)
    } else if !facts.store_id_ok {
        StartAction::Build(BuildWhy::StoreReplaced)
    } else if !facts.clean_stop {
        StartAction::Resync
    } else {
        StartAction::Open
    }
}

/// The writer's connection, the first opened (a read-only open of a path not made yet fails).
pub(crate) fn open_writer(path: &Path) -> rusqlite::Result<Connection> {
    let connection = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    connection.busy_timeout(BUSY_TIMEOUT)?;
    Ok(connection)
}

/// A reader's connection: read-only, after the writer's.
pub(crate) fn open_reader(path: &Path) -> rusqlite::Result<Connection> {
    let connection =
        Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)?;
    connection.busy_timeout(BUSY_TIMEOUT)?;
    Ok(connection)
}

/// The writer's settings after the busy timeout, in section 1.3's order: WAL journaling, with the mode
/// SQLite reports back compared against the one asked for; `synchronous = NORMAL` (a power cut can drop
/// the last commits, which the resync at the next start repairs); a cap on the journal's size; temporary
/// tables in memory.
pub(crate) fn settle(connection: &Connection) -> Result<(), String> {
    let mode: String = connection
        .pragma_update_and_check(None, "journal_mode", "WAL", |row| row.get(0))
        .map_err(|error| format!("cannot set WAL journaling: {error}"))?;
    if !mode.eq_ignore_ascii_case("wal") {
        return Err(format!("SQLite kept the journal mode {mode:?} where WAL was asked for"));
    }
    connection
        .pragma_update(None, "synchronous", "NORMAL")
        .and_then(|()| connection.pragma_update(None, "journal_size_limit", JOURNAL_SIZE_LIMIT))
        .and_then(|()| connection.pragma_update(None, "temp_store", "MEMORY"))
        .map_err(|error| format!("cannot set the catalog's pragmas: {error}"))
}

/// The facts of an opened file of ours, beyond whether it existed: its schema number, its
/// `quick_check`, its store ID and its clean stop, each read only when the ones before it hold. SQLite
/// calling the file corrupt or not a database, or `quick_check` reporting a fault, is damage; any other
/// error (busy, locked, an I/O error) is returned, and the caller leaves the file as it is. A key that is
/// missing, or a `catalog` table that is, counts as not holding.
pub(crate) fn read_facts(connection: &Connection, file: bool, store_id: &str) -> rusqlite::Result<StartFacts> {
    let mut facts = StartFacts {
        file,
        user_version_ok: false,
        quick_check_ok: false,
        store_id_ok: false,
        clean_stop: false,
    };
    if !file {
        return Ok(facts);
    }
    let version: i64 = match connection.query_row("PRAGMA user_version", [], |row| row.get(0)) {
        Ok(version) => version,
        Err(error) if is_damage(&error) => return Ok(StartFacts::damaged()),
        Err(error) => return Err(error),
    };
    facts.user_version_ok = version == i64::from(SCHEMA);
    if !facts.user_version_ok {
        return Ok(facts);
    }
    let check: String = match connection.query_row("PRAGMA quick_check", [], |row| row.get(0)) {
        Ok(check) => check,
        Err(error) if is_damage(&error) => return Ok(StartFacts::damaged()),
        Err(error) => return Err(error),
    };
    facts.quick_check_ok = check == "ok";
    if !facts.quick_check_ok {
        return Ok(facts);
    }
    let key = |name: &str| -> rusqlite::Result<Option<String>> {
        match connection
            .query_row("SELECT value FROM catalog WHERE key = ?1", [name], |row| row.get(0))
            .optional()
        {
            Ok(value) => Ok(value),
            // No `catalog` table: not our schema, which a build remakes.
            Err(rusqlite::Error::SqliteFailure(
                rusqlite::ffi::Error {
                    code: rusqlite::ErrorCode::Unknown,
                    ..
                },
                _,
            )) => Ok(None),
            Err(error) => Err(error),
        }
    };
    facts.store_id_ok = key("store_id")?.as_deref() == Some(store_id);
    facts.clean_stop = key("clean_stop")?.as_deref() == Some("1");
    Ok(facts)
}

/// Writes the catalog's mark into a new file's header, before WAL journaling is turned on, so the mark
/// is in the main file at once.
pub(crate) fn mark_new(connection: &Connection) -> rusqlite::Result<()> {
    connection.pragma_update(None, "application_id", APPLICATION_ID)
}

/// `write` in one transaction committed with `synchronous = FULL`, which in WAL mode syncs the WAL at
/// the commit, then `synchronous = NORMAL` again. For the one write that must survive a power cut.
pub(crate) fn durably(
    connection: &Connection,
    write: impl FnOnce(&Connection) -> rusqlite::Result<()>,
) -> rusqlite::Result<()> {
    connection.pragma_update(None, "synchronous", "FULL")?;
    let written = connection.unchecked_transaction().and_then(|transaction| {
        write(&transaction)?;
        transaction.commit()
    });
    let back = connection.pragma_update(None, "synchronous", "NORMAL");
    written.and(back)
}

/// `clean_stop = 0` at the open of a file that is not built again, durably: under `synchronous =
/// NORMAL` a power cut could roll it back to the last server's 1, and the next start would then open the
/// file with no resync and miss this whole session. (A build's own `clean_stop = 0` needs no such care:
/// rolled back, the file is as it was, and the next start builds it again.)
pub(crate) fn mark_running(connection: &Connection, why: &str) -> rusqlite::Result<()> {
    durably(connection, |connection| {
        set_key(connection, "clean_stop", "0")?;
        set_key(connection, "last_rebuild", why)
    })
}

/// Every table of the file dropped and schema 2 made, in one transaction, with the catalog's keys.
pub(crate) fn make_schema(connection: &mut Connection, store_id: &str, why: &str) -> rusqlite::Result<()> {
    let names: Vec<(String, String)> = {
        let mut statement = connection.prepare(
            "SELECT type, name FROM sqlite_master WHERE type IN ('table', 'index') AND name NOT LIKE 'sqlite_%'",
        )?;
        let rows = statement.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
        rows.collect::<rusqlite::Result<_>>()?
    };
    let transaction = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    for (_, name) in names.iter().filter(|(kind, _)| kind == "table") {
        transaction.execute_batch(&format!("DROP TABLE IF EXISTS \"{}\";", name.replace('"', "\"\"")))?;
    }
    transaction.execute_batch(TABLES)?;
    transaction.pragma_update(None, "user_version", i64::from(SCHEMA))?;
    transaction.pragma_update(None, "application_id", APPLICATION_ID)?;
    for (key, value) in [
        ("store_id", store_id.to_string()),
        ("built_by", env!("CARGO_PKG_VERSION").to_string()),
        ("clean_stop", "0".to_string()),
        ("last_rebuild", why.to_string()),
    ] {
        transaction.execute(
            "INSERT OR REPLACE INTO catalog (key, value) VALUES (?1, ?2)",
            rusqlite::params![key, value],
        )?;
    }
    transaction.commit()
}

/// Sets one of the catalog's own keys.
pub(crate) fn set_key(connection: &Connection, key: &str, value: &str) -> rusqlite::Result<()> {
    connection.execute(
        "INSERT OR REPLACE INTO catalog (key, value) VALUES (?1, ?2)",
        rusqlite::params![key, value],
    )?;
    Ok(())
}

/// `<name>.damaged-<ms>`, with the file's `-wal` and `-shm` moved beside it under the same new name,
/// so the three can still be opened together. Returns the new name.
pub(crate) fn move_aside(path: &Path, now_ms: i64) -> std::io::Result<PathBuf> {
    let mut aside = path.as_os_str().to_os_string();
    aside.push(format!(".damaged-{now_ms}"));
    let aside = PathBuf::from(aside);
    for suffix in ["-wal", "-shm"] {
        let mut from = path.as_os_str().to_os_string();
        from.push(suffix);
        let mut to = aside.as_os_str().to_os_string();
        to.push(suffix);
        match std::fs::rename(&from, &to) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    std::fs::rename(path, &aside)?;
    Ok(aside)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn case(name: &str) -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/wave_an/cases.json");
        let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        document["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == name)
            .unwrap_or_else(|| panic!("no case {name}"))
            .clone()
    }

    /// The shared case `catalog_rebuild_reasons`: section 1.5's table, row by row.
    #[test]
    fn catalog_rebuild_reasons() {
        let case = case("catalog_rebuild_reasons");
        let inputs = case["input"].as_array().unwrap();
        let expect = case["expect"].as_array().unwrap();
        assert_eq!(inputs.len(), expect.len());
        for (input, expect) in inputs.iter().zip(expect) {
            let flag = |name: &str| input[name].as_bool().unwrap();
            let facts = StartFacts {
                file: flag("file"),
                user_version_ok: flag("user_version_ok"),
                quick_check_ok: flag("quick_check_ok"),
                store_id_ok: flag("store_id_ok"),
                clean_stop: flag("clean_stop"),
            };
            let action = start_action(&facts);
            assert_eq!(action.as_str(), expect["action"], "{input}");
            assert_eq!(
                action.why().map(Value::from).unwrap_or(Value::Null),
                expect["why"],
                "{input}"
            );
        }
    }

    /// The facts read from real files: none, a new one made, one of another schema number, one of
    /// another store, one stopped cleanly, and one that is not a database.
    #[test]
    fn the_facts_are_read_from_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.sqlite3");
        let mut connection = open_writer(&path).unwrap();
        assert_eq!(
            start_action(&read_facts(&connection, false, "s").unwrap()),
            StartAction::Build(BuildWhy::Missing)
        );
        assert_eq!(
            start_action(&read_facts(&connection, true, "s").unwrap()),
            StartAction::Build(BuildWhy::Version)
        );
        settle(&connection).unwrap();
        make_schema(&mut connection, "s", "missing").unwrap();
        assert_eq!(
            start_action(&read_facts(&connection, true, "s").unwrap()),
            StartAction::Resync
        );
        assert_eq!(
            start_action(&read_facts(&connection, true, "t").unwrap()),
            StartAction::Build(BuildWhy::StoreReplaced)
        );
        set_key(&connection, "clean_stop", "1").unwrap();
        assert_eq!(
            start_action(&read_facts(&connection, true, "s").unwrap()),
            StartAction::Open
        );
        connection
            .pragma_update(None, "user_version", i64::from(SCHEMA) + 1)
            .unwrap();
        assert_eq!(
            start_action(&read_facts(&connection, true, "s").unwrap()),
            StartAction::Build(BuildWhy::Version)
        );
        make_schema(&mut connection, "s", "version").unwrap();
        let tables: Vec<String> = connection
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(tables, TABLE_NAMES);
        let mode: String = connection
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        drop(connection);
        let junk = dir.path().join("junk.sqlite3");
        std::fs::write(&junk, b"this is not a SQLite file, and is longer than a header would be: 0123456789 0123456789 0123456789 0123456789").unwrap();
        let connection = open_writer(&junk).unwrap();
        let facts = read_facts(&connection, true, "s").unwrap();
        assert_eq!(start_action(&facts), StartAction::Build(BuildWhy::Damaged), "{facts:?}");
    }

    /// Only a SQLite file with the catalog's mark is ours; a folder, a file that is not SQLite and
    /// another program's SQLite file are not, and an unreadable one is not judged.
    #[test]
    fn only_a_file_with_the_catalogs_mark_is_ours() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        assert_eq!(inspect(&at("none")), Found::Missing);
        std::fs::write(at("empty"), b"").unwrap();
        assert_eq!(inspect(&at("empty")), Found::Empty);
        assert!(matches!(inspect(dir.path()), Found::NotOurs(what) if what == "a folder"));
        std::fs::write(at("text"), vec![b'x'; 4096]).unwrap();
        assert!(matches!(inspect(&at("text")), Found::NotOurs(what) if what.contains("not a SQLite")));
        std::fs::write(at("short"), b"SQLite format 3").unwrap();
        assert!(matches!(inspect(&at("short")), Found::NotOurs(_)));
        let other = Connection::open(at("other")).unwrap();
        other
            .execute_batch("CREATE TABLE t (x); INSERT INTO t VALUES (1);")
            .unwrap();
        drop(other);
        assert!(matches!(inspect(&at("other")), Found::NotOurs(what) if what.contains("another program")));
        let mut ours = open_writer(&at("ours")).unwrap();
        mark_new(&ours).unwrap();
        settle(&ours).unwrap();
        assert_eq!(
            inspect(&at("ours")),
            Found::Ours,
            "the mark is in the main file before any WAL commit"
        );
        make_schema(&mut ours, "s", "missing").unwrap();
        assert_eq!(inspect(&at("ours")), Found::Ours);
        drop(ours);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(at("ours"), std::fs::Permissions::from_mode(0o000)).unwrap();
            assert!(matches!(inspect(&at("ours")), Found::Unreadable(_)));
            std::fs::set_permissions(at("ours"), std::fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    /// The open's `clean_stop = 0` is committed with `synchronous = FULL` (2), and NORMAL (1) holds
    /// again after it.
    #[test]
    fn clean_stop_zero_is_committed_with_synchronous_full() {
        let dir = tempfile::tempdir().unwrap();
        let mut connection = open_writer(&dir.path().join("c.sqlite3")).unwrap();
        mark_new(&connection).unwrap();
        settle(&connection).unwrap();
        make_schema(&mut connection, "s", "missing").unwrap();
        set_key(&connection, "clean_stop", "1").unwrap();
        let level = |connection: &Connection| -> i64 {
            connection
                .query_row("PRAGMA synchronous", [], |row| row.get(0))
                .unwrap()
        };
        assert_eq!(level(&connection), 1);
        let mut inside = None;
        durably(&connection, |connection| {
            inside = Some(level(connection));
            set_key(connection, "clean_stop", "0")
        })
        .unwrap();
        assert_eq!(inside, Some(2), "FULL while the write is made and committed");
        assert_eq!(level(&connection), 1, "NORMAL again after it");
        set_key(&connection, "clean_stop", "1").unwrap();
        mark_running(&connection, "unclean_stop").unwrap();
        let key = |name: &str| -> String {
            connection
                .query_row("SELECT value FROM catalog WHERE key = ?1", [name], |row| row.get(0))
                .unwrap()
        };
        assert_eq!(
            (key("clean_stop"), key("last_rebuild")),
            ("0".to_string(), "unclean_stop".to_string())
        );
        assert_eq!(level(&connection), 1);
    }

    #[test]
    fn a_damaged_file_is_moved_aside_with_its_journal() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.sqlite3");
        for name in ["c.sqlite3", "c.sqlite3-wal", "c.sqlite3-shm"] {
            std::fs::write(dir.path().join(name), name).unwrap();
        }
        let aside = move_aside(&path, 42).unwrap();
        assert_eq!(aside, dir.path().join("c.sqlite3.damaged-42"));
        let mut names: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(
            names,
            [
                "c.sqlite3.damaged-42",
                "c.sqlite3.damaged-42-shm",
                "c.sqlite3.damaged-42-wal"
            ]
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join("c.sqlite3.damaged-42-wal")).unwrap(),
            "c.sqlite3-wal"
        );
    }
}
