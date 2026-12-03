//! The catalog's read side (`WAVE_AN_CONTRACT.md` sections 1.3 and 2.2): read-only connections, opened
//! after the writer's and handed out behind a semaphore by a guard that throws its connection away,
//! rather than return it, when the thread holding it is unwinding from a panic (D1). A connection
//! thrown away is opened again on the next read that finds none idle.
//!
//! Every call here is blocking and short: it takes a connection, reads inside one read transaction (so a
//! page sees one state of the file, never half of a writer's handful) and gives the connection back
//! before it returns. The read API calls it from a blocking task (`tokio::task::spawn_blocking`), never
//! across an await. A read that waits more than [`BUSY_AFTER`] for a connection is [`ReadError::Busy`],
//! which the read API answers `503 busy` (section 2.5).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use rusqlite::{params, Connection, OptionalExtension};

use super::events::{CatalogState, Shared};
use super::schema;
use crate::lock::locked;

/// How long a read waits for a connection before it is busy (section 2.5).
pub const BUSY_AFTER: Duration = Duration::from_secs(2);
/// `/v1/runs`'s `limit`: its default and its maximum (section 2.2).
pub const RUNS_LIMIT_DEFAULT: usize = 100;
pub const RUNS_LIMIT_MAX: usize = 1_000;
/// `/v1/runs/{run_id}/ranks`'s `limit` (Q35's answer).
pub const RANKS_LIMIT_DEFAULT: usize = 1_000;
pub const RANKS_LIMIT_MAX: usize = 10_000;
/// The ranks `/v1/runs/{run_id}` lists, the lowest; the others are counted in `ranks_omitted` (Q35).
pub const RUN_RANKS_LISTED: usize = 1_000;

/// Why a read gave nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    /// Every connection was in use for longer than [`BUSY_AFTER`].
    Busy,
    /// A parameter out of range, named.
    BadParameter { name: &'static str, message: String },
    /// SQLite's own error, for the log.
    Catalog(String),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Busy => write!(f, "every catalog connection is in use"),
            ReadError::BadParameter { name, message } => write!(f, "{name}: {message}"),
            ReadError::Catalog(error) => write!(f, "the catalog: {error}"),
        }
    }
}

impl std::error::Error for ReadError {}

impl From<rusqlite::Error> for ReadError {
    fn from(error: rusqlite::Error) -> Self {
        ReadError::Catalog(error.to_string())
    }
}

/// `catalog` in `/v1/status`: `{"state", "stale", "built_at_ms"}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogStatus {
    pub state: CatalogState,
    /// Messages not applied since their run was last resynced.
    pub stale: u64,
    /// When the last build or resync of every run ended; none before the first.
    pub built_at_ms: Option<i64>,
}

impl CatalogStatus {
    pub(crate) fn of(shared: &Shared) -> Self {
        use std::sync::atomic::Ordering;
        let built = shared.built_at_ms.load(Ordering::Acquire);
        Self {
            state: shared.state(),
            stale: shared.stale.load(Ordering::Acquire),
            built_at_ms: (built > 0).then_some(built),
        }
    }
}

/// Where a page of runs ended: the read API wraps it in its opaque page token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunsCursor {
    pub status_written_ms: Option<i64>,
    pub run_id: String,
}

/// `/v1/runs`'s parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunsQuery {
    pub project: Option<String>,
    /// The status summary (`active`, `finished`, ...).
    pub state: Option<String>,
    /// 1 to [`RUNS_LIMIT_MAX`]; 0 takes [`RUNS_LIMIT_DEFAULT`].
    pub limit: usize,
    pub after: Option<RunsCursor>,
}

/// A run's first incident: the lowest step of any rank, then the lowest rank, then the kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FirstIncident {
    pub rank: i32,
    /// The incident's entry in the rank's report, as JSON.
    pub entry_json: String,
}

/// One run of `/v1/runs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunSummary {
    pub run_id: String,
    pub project: Option<String>,
    pub name: Option<String>,
    /// The status summary.
    pub state: Option<String>,
    pub last_step: Option<i64>,
    /// Ranks the status, a report or a stored file names.
    pub ranks: u64,
    pub status_written_ms: Option<i64>,
    pub incidents_by_class: BTreeMap<String, u64>,
    pub first_incident: Option<FirstIncident>,
    /// Kinds by their `kind_checks` value over every rank (`checked`, `unavailable`, ...).
    pub kind_checks: BTreeMap<String, u64>,
}

/// `/v1/runs`: a page, newest status first, then by run ID, a run with no status last. `next` is none
/// on the last page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunsPage {
    pub runs: Vec<RunSummary>,
    pub next: Option<RunsCursor>,
}

/// A rank's report in brief.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportSummary {
    pub attempt: Option<i64>,
    pub last_step: Option<i64>,
    pub steps: Option<i64>,
    pub rebuilds: Option<i64>,
    pub written_ms: Option<i64>,
    pub incidents: u64,
}

/// A rank's state and report summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankSummary {
    pub rank: i32,
    pub state: Option<String>,
    pub severity: Option<String>,
    pub owner_attempt: Option<i64>,
    pub last_step: Option<i64>,
    pub end_state: Option<String>,
    pub host: Option<String>,
    pub report: Option<ReportSummary>,
}

/// `/v1/runs/{run_id}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunDetail {
    pub summary: RunSummary,
    pub run_id_source: Option<String>,
    pub world_size: Option<i64>,
    /// `run.json` as compact JSON.
    pub manifest_json: Option<String>,
    /// At most [`RUN_RANKS_LISTED`], the lowest.
    pub ranks: Vec<RankSummary>,
    /// The ranks left out, only when some are.
    pub ranks_omitted: Option<u64>,
}

/// `/v1/runs/{run_id}/ranks`: `next` is the last rank of the page, none on the last.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RanksPage {
    pub ranks: Vec<RankSummary>,
    pub next: Option<i32>,
}

/// `/v1/runs/{run_id}/ranks/{rank}/report`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredReport {
    /// `incidents.json` as compact JSON.
    pub document_json: String,
    pub attempt: Option<i64>,
    pub last_step: Option<i64>,
    /// The highest last step of the report's attempt's stored parts: the report is `behind` when its
    /// `last_step` is below it.
    pub stored_last_step: Option<i64>,
}

/// One incident of `/v1/runs/{run_id}/incidents`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankIncident {
    pub rank: i32,
    pub kind: String,
    pub class: Option<String>,
    pub step: Option<i64>,
    pub entry_json: String,
}

struct PoolState {
    idle: Vec<Connection>,
    out: usize,
}

struct Pool {
    path: PathBuf,
    max: usize,
    state: Mutex<PoolState>,
    ready: Condvar,
    shared: Arc<Shared>,
}

/// The catalog's readers. Cloned freely; every clone shares the connections.
#[derive(Clone)]
pub struct CatalogReader {
    pool: Arc<Pool>,
}

/// A connection taken from the pool, given back when dropped, or thrown away when dropped while its
/// thread unwinds from a panic.
struct ReadGuard<'a> {
    pool: &'a Pool,
    connection: Option<Connection>,
}

impl std::ops::Deref for ReadGuard<'_> {
    type Target = Connection;
    fn deref(&self) -> &Connection {
        self.connection.as_ref().expect("held until dropped")
    }
}

impl std::ops::DerefMut for ReadGuard<'_> {
    fn deref_mut(&mut self) -> &mut Connection {
        self.connection.as_mut().expect("held until dropped")
    }
}

impl Drop for ReadGuard<'_> {
    fn drop(&mut self) {
        let connection = self.connection.take();
        let mut state = locked(&self.pool.state);
        state.out -= 1;
        if !std::thread::panicking() {
            state.idle.extend(connection);
        }
        drop(state);
        self.pool.ready.notify_one();
    }
}

impl CatalogReader {
    /// `readers` read-only connections at most (2 to 4, section 1.3), the first opened now.
    pub(crate) fn open(path: PathBuf, readers: usize, shared: Arc<Shared>) -> rusqlite::Result<Self> {
        let first = schema::open_reader(&path)?;
        Ok(Self {
            pool: Arc::new(Pool {
                path,
                max: readers.clamp(1, 64),
                state: Mutex::new(PoolState {
                    idle: vec![first],
                    out: 0,
                }),
                ready: Condvar::new(),
                shared,
            }),
        })
    }

    fn take(&self) -> Result<ReadGuard<'_>, ReadError> {
        let pool = &*self.pool;
        let deadline = Instant::now() + BUSY_AFTER;
        let mut state = locked(&pool.state);
        loop {
            if let Some(connection) = state.idle.pop() {
                state.out += 1;
                return Ok(ReadGuard {
                    pool,
                    connection: Some(connection),
                });
            }
            if state.out < pool.max {
                state.out += 1;
                drop(state);
                return match schema::open_reader(&pool.path) {
                    Ok(connection) => Ok(ReadGuard {
                        pool,
                        connection: Some(connection),
                    }),
                    Err(error) => {
                        locked(&pool.state).out -= 1;
                        pool.ready.notify_one();
                        Err(error.into())
                    }
                };
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(ReadError::Busy);
            }
            // Not through `lock::locked`: that takes a mutex, and a condvar's wait hands back the guard it
            // was given, re-taken, as a `LockResult` of its own. Taking it out of a `PoisonError` here is
            // what `locked` does, for the same reason: a reader that panicked holding this lock left only
            // counts behind, which the guard's drop keeps right.
            state = pool
                .ready
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// `f` over one connection, inside one read transaction.
    fn read<T>(&self, f: impl FnOnce(&rusqlite::Transaction<'_>) -> Result<T, ReadError>) -> Result<T, ReadError> {
        let mut connection = self.take()?;
        let transaction = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Deferred)?;
        let out = f(&transaction)?;
        transaction.finish()?;
        Ok(out)
    }

    /// `catalog` in `/v1/status`.
    pub fn status(&self) -> CatalogStatus {
        CatalogStatus::of(&self.pool.shared)
    }

    /// Whether `run_id` is not built yet, so a read of it is answered from the store and says
    /// `catalog: "building"` (section 1.5): a run a build or resync has listed and not applied, or,
    /// while the catalog is building, any run it does not hold yet.
    pub fn is_building(&self, run_id: &str) -> Result<bool, ReadError> {
        if locked(&self.pool.shared.pending).contains(run_id) {
            return Ok(true);
        }
        if self.pool.shared.state() != CatalogState::Building {
            return Ok(false);
        }
        self.read(|transaction| Ok(!has_run(transaction, run_id)?))
    }

    /// `/v1/runs`.
    pub fn runs_page(&self, query: &RunsQuery) -> Result<RunsPage, ReadError> {
        let limit = checked_limit("limit", query.limit, RUNS_LIMIT_DEFAULT, RUNS_LIMIT_MAX)?;
        self.read(|transaction| {
            let (after_written, after_run, after_null) = match &query.after {
                None => (None, None, 0),
                Some(cursor) => (
                    cursor.status_written_ms,
                    Some(cursor.run_id.as_str()),
                    i64::from(cursor.status_written_ms.is_none()),
                ),
            };
            // Newest status first, then run ID, a run with no status last; the page starts just after
            // the cursor in that order.
            let mut statement = transaction.prepare_cached(
                "SELECT run_id FROM runs
                 WHERE (?1 IS NULL OR project = ?1) AND (?2 IS NULL OR state = ?2)
                   AND (?4 IS NULL
                        OR (?5 = 0 AND (status_written_ms IS NULL
                                        OR status_written_ms < ?3
                                        OR (status_written_ms = ?3 AND run_id > ?4)))
                        OR (?5 = 1 AND status_written_ms IS NULL AND run_id > ?4))
                 ORDER BY status_written_ms IS NULL, status_written_ms DESC, run_id
                 LIMIT ?6",
            )?;
            let ids: Vec<String> = statement
                .query_map(
                    params![
                        query.project,
                        query.state,
                        after_written,
                        after_run,
                        after_null,
                        (limit + 1) as i64
                    ],
                    |row| row.get(0),
                )?
                .collect::<Result<_, _>>()?;
            let more = ids.len() > limit;
            let mut runs = Vec::with_capacity(limit.min(ids.len()));
            for run_id in ids.into_iter().take(limit) {
                if let Some(summary) = run_summary(transaction, &run_id)? {
                    runs.push(summary);
                }
            }
            let next = more.then(|| {
                let last = runs.last().expect("a page before more holds a run");
                RunsCursor {
                    status_written_ms: last.status_written_ms,
                    run_id: last.run_id.clone(),
                }
            });
            Ok(RunsPage { runs, next })
        })
    }

    /// `/v1/runs/{run_id}`; none for a run the catalog does not hold.
    pub fn run(&self, run_id: &str) -> Result<Option<RunDetail>, ReadError> {
        self.read(|transaction| {
            let Some(summary) = run_summary(transaction, run_id)? else {
                return Ok(None);
            };
            let (run_id_source, world_size, manifest_json) = transaction
                .prepare_cached("SELECT run_id_source, world_size, manifest_json FROM runs WHERE run_id = ?1")?
                .query_row([run_id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
            let ranks = rank_summaries(transaction, run_id, None, RUN_RANKS_LISTED + 1)?;
            let total = summary.ranks;
            let listed: Vec<RankSummary> = ranks.into_iter().take(RUN_RANKS_LISTED).collect();
            let ranks_omitted = (total > listed.len() as u64).then(|| total - listed.len() as u64);
            Ok(Some(RunDetail {
                summary,
                run_id_source,
                world_size,
                manifest_json,
                ranks: listed,
                ranks_omitted,
            }))
        })
    }

    /// `/v1/runs/{run_id}/ranks`; none for a run the catalog does not hold.
    pub fn ranks_page(&self, run_id: &str, limit: usize, after: Option<i32>) -> Result<Option<RanksPage>, ReadError> {
        let limit = checked_limit("limit", limit, RANKS_LIMIT_DEFAULT, RANKS_LIMIT_MAX)?;
        self.read(|transaction| {
            if !has_run(transaction, run_id)? {
                return Ok(None);
            }
            let mut ranks = rank_summaries(transaction, run_id, after, limit + 1)?;
            let more = ranks.len() > limit;
            ranks.truncate(limit);
            let next = more.then(|| ranks.last().expect("a page before more holds a rank").rank);
            Ok(Some(RanksPage { ranks, next }))
        })
    }

    /// `/v1/runs/{run_id}/ranks/{rank}/report`; none when the catalog holds no report of the rank.
    pub fn report(&self, run_id: &str, rank: i32) -> Result<Option<StoredReport>, ReadError> {
        self.read(|transaction| {
            let found: Option<(String, Option<i64>, Option<i64>)> = transaction
                .prepare_cached(
                    "SELECT document_json, attempt, last_step FROM reports WHERE run_id = ?1 AND rank = ?2",
                )?
                .query_row(params![run_id, rank], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
                .optional()?;
            let Some((document_json, attempt, last_step)) = found else {
                return Ok(None);
            };
            let stored_last_step: Option<i64> = transaction
                .prepare_cached(
                    "SELECT max(last_step) FROM files
                     WHERE run_id = ?1 AND rank = ?2 AND family = 'part' AND (?3 IS NULL OR attempt = ?3)",
                )?
                .query_row(params![run_id, rank, attempt], |row| row.get(0))?;
            Ok(Some(StoredReport {
                document_json,
                attempt,
                last_step,
                stored_last_step,
            }))
        })
    }

    /// `/v1/runs/{run_id}/incidents`: every rank's, by rank then step; none for a run the catalog does
    /// not hold.
    pub fn incidents(&self, run_id: &str) -> Result<Option<Vec<RankIncident>>, ReadError> {
        self.read(|transaction| {
            if !has_run(transaction, run_id)? {
                return Ok(None);
            }
            let mut statement = transaction.prepare_cached(
                "SELECT rank, kind, class, step, entry_json FROM incidents WHERE run_id = ?1
                 ORDER BY rank, step IS NULL, step, kind",
            )?;
            let incidents = statement
                .query_map([run_id], |row| {
                    Ok(RankIncident {
                        rank: row.get(0)?,
                        kind: row.get(1)?,
                        class: row.get(2)?,
                        step: row.get(3)?,
                        entry_json: row.get(4)?,
                    })
                })?
                .collect::<Result<_, _>>()?;
            Ok(Some(incidents))
        })
    }

    /// The store keys of a rank's files the catalog holds, in key order (for tests and for the
    /// `behind` check; `/v1/runs/{run_id}/files` is 0.2.0's).
    pub fn file_keys(&self, run_id: &str, rank: i32) -> Result<Vec<String>, ReadError> {
        self.read(|transaction| {
            let mut statement =
                transaction.prepare_cached("SELECT key FROM files WHERE run_id = ?1 AND rank = ?2 ORDER BY key")?;
            let keys = statement
                .query_map(params![run_id, rank], |row| row.get(0))?
                .collect::<Result<_, _>>()?;
            Ok(keys)
        })
    }
}

fn checked_limit(name: &'static str, limit: usize, default: usize, max: usize) -> Result<usize, ReadError> {
    match limit {
        0 => Ok(default),
        limit if limit <= max => Ok(limit),
        limit => Err(ReadError::BadParameter {
            name,
            message: format!("{limit} is above the maximum, {max}"),
        }),
    }
}

fn has_run(transaction: &rusqlite::Transaction<'_>, run_id: &str) -> rusqlite::Result<bool> {
    transaction
        .prepare_cached("SELECT 1 FROM runs WHERE run_id = ?1")?
        .query_row([run_id], |_| Ok(()))
        .optional()
        .map(|found| found.is_some())
}

fn run_summary(transaction: &rusqlite::Transaction<'_>, run_id: &str) -> Result<Option<RunSummary>, ReadError> {
    let found = transaction
        .prepare_cached("SELECT project, name, state, last_step, status_written_ms FROM runs WHERE run_id = ?1")?
        .query_row([run_id], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?))
        })
        .optional()?;
    let Some((project, name, state, last_step, status_written_ms)) = found else {
        return Ok(None);
    };
    let ranks: i64 = transaction
        .prepare_cached(
            "SELECT count(*) FROM (SELECT rank FROM ranks WHERE run_id = ?1
                                   UNION SELECT rank FROM reports WHERE run_id = ?1
                                   UNION SELECT rank FROM files WHERE run_id = ?1)",
        )?
        .query_row([run_id], |row| row.get(0))?;
    // A missing value (NULL) and the empty string are one key, the empty string: their groups' counts are added,
    // not the one read last kept.
    let counts = |sql: &str| -> rusqlite::Result<BTreeMap<String, u64>> {
        let mut statement = transaction.prepare_cached(sql)?;
        let rows = statement.query_map([run_id], |row| {
            Ok((
                row.get::<_, Option<String>>(0)?.unwrap_or_default(),
                row.get::<_, i64>(1)? as u64,
            ))
        })?;
        let mut counts = BTreeMap::new();
        for row in rows {
            let (key, count) = row?;
            *counts.entry(key).or_insert(0) += count;
        }
        Ok(counts)
    };
    let incidents_by_class = counts("SELECT class, count(*) FROM incidents WHERE run_id = ?1 GROUP BY class")?;
    let kind_checks = counts("SELECT state, count(*) FROM kind_checks WHERE run_id = ?1 GROUP BY state")?;
    let first_incident = transaction
        .prepare_cached(
            "SELECT rank, entry_json FROM incidents WHERE run_id = ?1 ORDER BY step IS NULL, step, rank, kind LIMIT 1",
        )?
        .query_row([run_id], |row| {
            Ok(FirstIncident {
                rank: row.get(0)?,
                entry_json: row.get(1)?,
            })
        })
        .optional()?;
    Ok(Some(RunSummary {
        run_id: run_id.to_string(),
        project,
        name,
        state,
        last_step,
        ranks: ranks as u64,
        status_written_ms,
        incidents_by_class,
        first_incident,
        kind_checks,
    }))
}

/// Up to `limit` ranks of a run above `after`, lowest first: every rank the status, a report or a file
/// names, with what the catalog holds of each.
fn rank_summaries(
    transaction: &rusqlite::Transaction<'_>,
    run_id: &str,
    after: Option<i32>,
    limit: usize,
) -> Result<Vec<RankSummary>, ReadError> {
    let mut statement = transaction.prepare_cached(
        "WITH known (rank) AS (SELECT rank FROM ranks WHERE run_id = ?1
                               UNION SELECT rank FROM reports WHERE run_id = ?1
                               UNION SELECT rank FROM files WHERE run_id = ?1)
         SELECT known.rank, k.state, k.severity, k.owner_attempt, k.last_step, k.end_state, k.host,
                r.rank IS NOT NULL, r.attempt, r.last_step, r.steps, r.rebuilds, r.written_ms,
                (SELECT count(*) FROM incidents i WHERE i.run_id = ?1 AND i.rank = known.rank)
         FROM known
         LEFT JOIN ranks k ON k.run_id = ?1 AND k.rank = known.rank
         LEFT JOIN reports r ON r.run_id = ?1 AND r.rank = known.rank
         WHERE ?2 IS NULL OR known.rank > ?2
         ORDER BY known.rank
         LIMIT ?3",
    )?;
    let ranks = statement
        .query_map(params![run_id, after, limit as i64], |row| {
            let reported: bool = row.get(7)?;
            Ok(RankSummary {
                rank: row.get(0)?,
                state: row.get(1)?,
                severity: row.get(2)?,
                owner_attempt: row.get(3)?,
                last_step: row.get(4)?,
                end_state: row.get(5)?,
                host: row.get(6)?,
                report: if reported {
                    Some(ReportSummary {
                        attempt: row.get(8)?,
                        last_step: row.get(9)?,
                        steps: row.get(10)?,
                        rebuilds: row.get(11)?,
                        written_ms: row.get(12)?,
                        incidents: row.get::<_, i64>(13)? as u64,
                    })
                } else {
                    None
                },
            })
        })?
        .collect::<Result<_, _>>()?;
    Ok(ranks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reader(max: usize) -> (tempfile::TempDir, CatalogReader) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.sqlite3");
        let mut writer = schema::open_writer(&path).unwrap();
        schema::settle(&writer).unwrap();
        schema::make_schema(&mut writer, "s", "missing").unwrap();
        let reader = CatalogReader::open(path, max, Arc::new(Shared::default())).unwrap();
        (dir, reader)
    }

    /// A reader that panics while it holds a connection loses it (D1): the pool does not get it back,
    /// and the next read opens another.
    #[test]
    fn a_connection_held_through_a_panic_is_thrown_away_and_another_opened() {
        let (_dir, reader) = reader(2);
        let held = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = reader.take().unwrap();
            panic!("a panic while a catalog connection is held, from a lane AN-1 test");
        }));
        assert!(held.is_err());
        {
            let state = locked(&reader.pool.state);
            assert_eq!((state.idle.len(), state.out), (0, 0));
        }
        assert_eq!(reader.runs_page(&RunsQuery::default()).unwrap().runs, []);
        assert_eq!(
            locked(&reader.pool.state).idle.len(),
            1,
            "given back after an ordinary read"
        );
    }

    /// With every connection held, a read waits [`BUSY_AFTER`] and is busy.
    #[test]
    fn a_read_with_every_connection_held_is_busy_after_two_seconds() {
        let (_dir, reader) = reader(1);
        let guard = reader.take().unwrap();
        let started = Instant::now();
        let other = reader.clone();
        let waited = std::thread::spawn(move || other.runs_page(&RunsQuery::default()).map(|_| ()))
            .join()
            .unwrap();
        assert_eq!(waited, Err(ReadError::Busy));
        assert!(started.elapsed() >= BUSY_AFTER, "{:?}", started.elapsed());
        drop(guard);
        assert!(reader.runs_page(&RunsQuery::default()).is_ok());
    }

    #[test]
    fn a_limit_above_its_maximum_is_refused_and_zero_is_the_default() {
        assert_eq!(checked_limit("limit", 0, 100, 1_000), Ok(100));
        assert_eq!(checked_limit("limit", 1_000, 100, 1_000), Ok(1_000));
        assert!(matches!(
            checked_limit("limit", 1_001, 100, 1_000),
            Err(ReadError::BadParameter { name: "limit", .. })
        ));
    }
}
