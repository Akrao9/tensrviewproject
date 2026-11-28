//! Schema 1 of the catalog (`WAVE_AN_CONTRACT.md` section 1.3, Q34's answer), how its file is opened,
//! and what a server does with the file it finds at start (section 1.5).
//!
//! Every column is derived from an object already in the store; none is the only copy of anything.
//! Schema 1 holds `catalog`, `runs`, `ranks`, `attempts`, `files`, `reports`, `incidents` and
//! `kind_checks`; `files.family` is `part` or `scalars`. The columns `listed_in` and `retired_in` and
//! the tables `manifests` and `snapshots` are 0.2.0's, which raises the number.
//!
//! **A schema change, with no migration crate:** any change to a table or to what a column means
//! raises [`SCHEMA`]. The number is in the file's name (`place::file_name`), so a new binary makes a
//! new file and builds it from the store, and the old file is left to the old binary.

use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::{Connection, OpenFlags, OptionalExtension};

/// The catalog's schema number, held in `PRAGMA user_version` and in the file's name.
pub const SCHEMA: u32 = 1;

/// The tables of schema 1.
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
CREATE TABLE attempts (
    run_id TEXT NOT NULL,
    rank INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    position INTEGER,
    placed_by TEXT,
    first_step INTEGER,
    last_step INTEGER,
    PRIMARY KEY (run_id, rank, attempt)
);
CREATE TABLE files (
    key TEXT PRIMARY KEY NOT NULL,
    run_id TEXT NOT NULL,
    rank INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    family TEXT NOT NULL,
    first_step INTEGER,
    last_step INTEGER,
    first_seq INTEGER,
    last_seq INTEGER,
    rows INTEGER,
    bytes INTEGER,
    layout INTEGER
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

/// The table names of schema 1, in the order [`TABLES`] makes them.
pub const TABLE_NAMES: [&str; 8] = [
    "catalog",
    "runs",
    "ranks",
    "attempts",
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

/// What the server does with the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartAction {
    /// Build every run from the store, for the reason given.
    Build(BuildWhy),
    /// Resync every run that was not finished (the last server did not stop cleanly).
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

/// The facts of an opened file, beyond whether it existed: its schema number, its `quick_check`, its
/// store ID and its clean stop, each read only when the ones before it hold. A file whose schema number
/// cannot be read at all (not a SQLite file, or one SQLite cannot open) reads as damaged, as section 1.5
/// has a file that cannot be opened; an unreadable key counts as not holding.
pub(crate) fn read_facts(connection: &Connection, file: bool, store_id: &str) -> StartFacts {
    let mut facts = StartFacts {
        file,
        user_version_ok: false,
        quick_check_ok: false,
        store_id_ok: false,
        clean_stop: false,
    };
    if !file {
        return facts;
    }
    let version: Option<i64> = connection.query_row("PRAGMA user_version", [], |row| row.get(0)).ok();
    let Some(version) = version else {
        facts.user_version_ok = true;
        return facts;
    };
    facts.user_version_ok = version == i64::from(SCHEMA);
    if !facts.user_version_ok {
        return facts;
    }
    let check: Option<String> = connection.query_row("PRAGMA quick_check", [], |row| row.get(0)).ok();
    facts.quick_check_ok = check.as_deref() == Some("ok");
    if !facts.quick_check_ok {
        return facts;
    }
    let key = |name: &str| -> Option<String> {
        connection
            .query_row("SELECT value FROM catalog WHERE key = ?1", [name], |row| row.get(0))
            .optional()
            .ok()
            .flatten()
    };
    facts.store_id_ok = key("store_id").as_deref() == Some(store_id);
    facts.clean_stop = key("clean_stop").as_deref() == Some("1");
    facts
}

/// Every table of the file dropped and schema 1 made, in one transaction, with the catalog's keys.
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
            start_action(&read_facts(&connection, false, "s")),
            StartAction::Build(BuildWhy::Missing)
        );
        assert_eq!(
            start_action(&read_facts(&connection, true, "s")),
            StartAction::Build(BuildWhy::Version)
        );
        settle(&connection).unwrap();
        make_schema(&mut connection, "s", "missing").unwrap();
        assert_eq!(start_action(&read_facts(&connection, true, "s")), StartAction::Resync);
        assert_eq!(
            start_action(&read_facts(&connection, true, "t")),
            StartAction::Build(BuildWhy::StoreReplaced)
        );
        set_key(&connection, "clean_stop", "1").unwrap();
        assert_eq!(start_action(&read_facts(&connection, true, "s")), StartAction::Open);
        connection.pragma_update(None, "user_version", 2).unwrap();
        assert_eq!(
            start_action(&read_facts(&connection, true, "s")),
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
        let facts = read_facts(&connection, true, "s");
        assert_eq!(start_action(&facts), StartAction::Build(BuildWhy::Damaged), "{facts:?}");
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
