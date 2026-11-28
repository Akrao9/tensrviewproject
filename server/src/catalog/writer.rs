//! The catalog's one writer (`WAVE_AN_CONTRACT.md` sections 1.3 to 1.5): a thread of its own that owns
//! the one read-write connection, drains the channel a handful of messages at a time and applies each
//! handful inside one `BEGIN IMMEDIATE` transaction.
//!
//! Every statement is an insert-or-replace that is safe to repeat, and it replaces a row only when the
//! message is newer than what the row holds: a status by its `written_at_ms`; a report, a manifest and
//! an attempt order by when their put returned (an event) or when their read began (a build), an
//! event winning a tie. So a message that arrives late changes nothing, and a build that reads while
//! events arrive leaves the newer of the two. Files are immutable and keyed by their store key; a part
//! learned from a listing gets its row count and layout when its event is applied, and an event's
//! values are never replaced by a listing's nulls.
//!
//! A handful that cannot be applied (its transaction fails or panics) is counted, not retried: each of
//! its messages goes on the stale count and its run on the list for a resync, at the next tick or the
//! next status written. A panic is caught there, so the thread lives on; the server joins the thread
//! when it stops.

use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use rusqlite::{params, Connection, OptionalExtension, Transaction};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use super::build::{sweep, RunSnapshot, Sweep};
use super::events::{now_ms, CatalogEvent, CatalogState, Message, Shared};
use super::schema::{self, StartAction};
use crate::lock::locked;
use crate::storage::{AttemptOrder, ObjectFamily, Storage};

/// What the thread reports once its file is open.
#[derive(Debug)]
pub(crate) struct Opened {
    pub action: StartAction,
    /// Where a damaged file was moved.
    pub moved_aside: Option<PathBuf>,
}

/// What the thread is given.
pub(crate) struct WriterSetup {
    pub path: PathBuf,
    pub store_id: String,
    pub receiver: mpsc::Receiver<Message>,
    pub sender: mpsc::Sender<Message>,
    pub shared: Arc<Shared>,
    pub storage: Storage,
    pub runtime: tokio::runtime::Handle,
    /// The most messages applied in one transaction.
    pub batch: usize,
}

/// The writer thread, and where its open's outcome arrives.
pub(crate) type Spawned = (std::thread::JoinHandle<()>, oneshot::Receiver<Result<Opened, String>>);

/// Starts the writer thread. The receiver gets the open's outcome: an error means the catalog is off.
pub(crate) fn spawn(setup: WriterSetup) -> std::io::Result<Spawned> {
    let (reply, opened) = oneshot::channel();
    let thread = std::thread::Builder::new()
        .name("tensorquill-catalog".to_string())
        .spawn(move || run(setup, reply))?;
    Ok((thread, opened))
}

/// When a newer message may replace what a row holds.
#[derive(Clone, Copy, Debug)]
struct Stamp {
    ms: i64,
    /// From an event: wins a tie with a read.
    event: bool,
}

impl Stamp {
    fn replaces(self, stored: Option<i64>) -> bool {
        stored.is_none_or(|stored| self.ms > stored || (self.ms == stored && self.event))
    }
}

/// The writer's state between handfuls.
struct Writer {
    connection: Connection,
    shared: Arc<Shared>,
    sender: mpsc::Sender<Message>,
    storage: Storage,
    runtime: tokio::runtime::Handle,
    /// When each run's manifest and each rank's attempt order last applied was put or read. Held in
    /// memory: a restarted server rebuilds or resyncs from the store, which is newer than any of it.
    manifests: HashMap<String, i64>,
    attempts: HashMap<(String, i32), i64>,
    /// A sweep is reading the store.
    sweeping: bool,
    /// A sweep since the last tick could not read the store: the runs it listed wait for the next tick,
    /// so a read that keeps failing is tried once a tick, not again at once.
    wait_for_tick: bool,
    /// The thread was told to stop or halt.
    ended: bool,
}

fn run(setup: WriterSetup, reply: oneshot::Sender<Result<Opened, String>>) {
    let WriterSetup {
        path,
        store_id,
        mut receiver,
        sender,
        shared,
        storage,
        runtime,
        batch,
    } = setup;
    let (connection, opened) = match open(&path, &store_id) {
        Ok(found) => found,
        Err(error) => {
            shared.set_state(CatalogState::Off);
            let _ = reply.send(Err(error));
            return;
        }
    };
    let action = opened.action;
    let mut writer = Writer {
        connection,
        shared,
        sender,
        storage,
        runtime,
        manifests: HashMap::new(),
        attempts: HashMap::new(),
        sweeping: false,
        wait_for_tick: false,
        ended: false,
    };
    match action {
        StartAction::Build(_) => writer.start_sweep(Sweep::All),
        StartAction::Resync => {
            let finished = writer.finished_runs();
            writer.start_sweep(Sweep::Unfinished(finished));
        }
        StartAction::Open => {
            let built: Option<i64> = writer
                .connection
                .query_row("SELECT value FROM catalog WHERE key = 'built_at_ms'", [], |row| {
                    row.get::<_, String>(0)
                })
                .optional()
                .ok()
                .flatten()
                .and_then(|value| value.parse().ok());
            writer.shared.built_at_ms.store(built.unwrap_or(0), Ordering::Release);
            writer.shared.set_state(CatalogState::Ready);
        }
    }
    if reply.send(Ok(opened)).is_err() {
        return;
    }
    let mut handful: Vec<Message> = Vec::with_capacity(batch);
    while !writer.ended {
        let Some(first) = receiver.blocking_recv() else {
            break;
        };
        handful.push(first);
        while handful.len() < batch {
            match receiver.try_recv() {
                Ok(message) => handful.push(message),
                Err(_) => break,
            }
        }
        writer.take(&mut handful, &mut receiver);
    }
}

/// Opens the file and brings it to schema 1 as section 1.5's table says, after the busy timeout and the
/// pragmas of section 1.3.
fn open(path: &Path, store_id: &str) -> Result<(Connection, Opened), String> {
    let file = path.exists();
    let opened = schema::open_writer(path);
    let facts = match &opened {
        Ok(connection) => schema::read_facts(connection, file, store_id),
        // A file that cannot be opened is damaged (section 1.5).
        Err(_) => schema::StartFacts {
            file,
            user_version_ok: true,
            quick_check_ok: false,
            store_id_ok: false,
            clean_stop: false,
        },
    };
    let action = schema::start_action(&facts);
    let mut moved_aside = None;
    let mut connection = match (action, opened) {
        (StartAction::Build(schema::BuildWhy::Damaged), opened) => {
            drop(opened);
            moved_aside = Some(
                schema::move_aside(path, now_ms())
                    .map_err(|error| format!("cannot move the damaged catalog {} aside: {error}", path.display()))?,
            );
            schema::open_writer(path).map_err(|error| format!("cannot make the catalog {}: {error}", path.display()))?
        }
        (_, Ok(connection)) => connection,
        (_, Err(error)) => return Err(format!("cannot open the catalog {}: {error}", path.display())),
    };
    schema::settle(&connection).map_err(|error| format!("the catalog {}: {error}", path.display()))?;
    match action {
        StartAction::Build(why) => schema::make_schema(&mut connection, store_id, why.as_str())
            .map_err(|error| format!("cannot make the catalog's tables in {}: {error}", path.display()))?,
        StartAction::Resync | StartAction::Open => {
            schema::set_key(&connection, "clean_stop", "0")
                .and_then(|()| schema::set_key(&connection, "last_rebuild", action.why().unwrap_or("none")))
                .map_err(|error| format!("cannot write to the catalog {}: {error}", path.display()))?;
        }
    }
    Ok((connection, Opened { action, moved_aside }))
}

impl Writer {
    /// The runs the catalog holds as finished.
    fn finished_runs(&self) -> HashSet<String> {
        let read = || -> rusqlite::Result<HashSet<String>> {
            let mut statement = self
                .connection
                .prepare("SELECT run_id FROM runs WHERE state = 'finished'")?;
            let runs = statement.query_map([], |row| row.get(0))?;
            runs.collect()
        };
        read().unwrap_or_default()
    }

    fn start_sweep(&mut self, plan: Sweep) {
        self.sweeping = true;
        if !matches!(plan, Sweep::Runs(_)) {
            self.shared.set_state(CatalogState::Building);
        }
        self.runtime.spawn(sweep(
            self.storage.clone(),
            self.sender.clone(),
            Arc::clone(&self.shared),
            plan,
        ));
    }

    /// Starts a sweep of the runs whose messages were not applied, unless one is reading already.
    fn resync_stale(&mut self) {
        if self.sweeping {
            return;
        }
        let runs: Vec<String> = locked(&self.shared.stale_runs).keys().cloned().collect();
        if runs.is_empty() {
            return;
        }
        if runs.iter().any(String::is_empty) {
            // A listing of the store failed: read every run again.
            self.start_sweep(Sweep::All);
        } else {
            self.start_sweep(Sweep::Runs(runs));
        }
    }

    /// Applies a handful: the events and runs between two control messages in one transaction each,
    /// the control messages in order between them.
    fn take(&mut self, handful: &mut Vec<Message>, receiver: &mut mpsc::Receiver<Message>) {
        let mut data: Vec<Message> = Vec::new();
        for message in handful.drain(..) {
            match message {
                Message::Event { .. } | Message::Run(_) => data.push(message),
                control => {
                    self.apply(&mut data);
                    self.control(control, receiver);
                    if self.ended {
                        return;
                    }
                }
            }
        }
        self.apply(&mut data);
    }

    fn control(&mut self, message: Message, receiver: &mut mpsc::Receiver<Message>) {
        match message {
            Message::Listed(runs) => locked(&self.shared.pending).extend(runs),
            Message::Done { full, drops_through } => {
                self.sweeping = false;
                if full {
                    let now = now_ms();
                    self.shared.built_at_ms.store(now, Ordering::Release);
                    let _ = schema::set_key(&self.connection, "built_at_ms", &now.to_string());
                    self.shared.resynced("", drops_through);
                    if locked(&self.shared.stale_runs).get("").is_none() {
                        self.shared.set_state(CatalogState::Ready);
                    }
                }
                if !self.wait_for_tick {
                    self.resync_stale();
                }
            }
            Message::Failed { runs, error } => {
                self.wait_for_tick = true;
                eprintln!("tensorquill-server: the catalog is behind the store ({error}); it reads them again at its next tick");
                match runs {
                    Some(runs) => runs.iter().for_each(|run| self.shared.dropped(run)),
                    None => self.shared.dropped(""),
                }
            }
            Message::Tick => {
                self.wait_for_tick = false;
                self.resync_stale();
            }
            Message::Stop => {
                // What is already queued is applied first, then the clean stop is written.
                let mut rest: Vec<Message> = Vec::new();
                while let Ok(message) = receiver.try_recv() {
                    if matches!(message, Message::Event { .. } | Message::Run(_)) {
                        rest.push(message);
                    }
                }
                self.apply(&mut rest);
                // A clean stop only when the file is level with every message it was offered: no sweep
                // half read and nothing counted stale. Otherwise the next start resyncs.
                let level = !self.sweeping && self.shared.stale.load(Ordering::Acquire) == 0;
                if level {
                    let _ = schema::set_key(&self.connection, "clean_stop", "1");
                }
                self.ended = true;
            }
            Message::Halt => self.ended = true,
            Message::Event { .. } | Message::Run(_) => unreachable!("data messages are applied, not handled"),
        }
    }

    /// One transaction over `data`; on failure or panic, every message is counted and its run listed.
    fn apply(&mut self, data: &mut Vec<Message>) {
        if data.is_empty() {
            return;
        }
        let messages = std::mem::take(data);
        let connection = &mut self.connection;
        let manifests = &mut self.manifests;
        let attempts = &mut self.attempts;
        let outcome = catch_unwind(AssertUnwindSafe(|| -> rusqlite::Result<()> {
            let transaction = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            for message in &messages {
                match message {
                    Message::Event { event, at_ms } => apply_event(&transaction, manifests, attempts, event, *at_ms)?,
                    Message::Run(snapshot) => apply_snapshot(&transaction, manifests, attempts, snapshot)?,
                    _ => {}
                }
            }
            transaction.commit()
        }));
        let failed = match outcome {
            Ok(Ok(())) => None,
            Ok(Err(error)) => Some(error.to_string()),
            Err(_) => Some("a panic while applying them".to_string()),
        };
        if let Some(why) = failed {
            eprintln!(
                "tensorquill-server: the catalog could not apply {} messages ({why}); their runs are read again from the store",
                messages.len()
            );
            // What the memo said may not have been committed.
            self.manifests.clear();
            self.attempts.clear();
            for message in &messages {
                match message {
                    Message::Event { event, .. } => {
                        if let Some(run) = event.run_id() {
                            self.shared.dropped(run);
                        }
                    }
                    Message::Run(snapshot) => self.shared.dropped(&snapshot.run_id),
                    _ => {}
                }
            }
            return;
        }
        let mut status_written = false;
        for message in &messages {
            match message {
                Message::Run(snapshot) => {
                    self.shared.resynced(&snapshot.run_id, snapshot.drops_through);
                    locked(&self.shared.pending).remove(&snapshot.run_id);
                }
                Message::Event {
                    event: CatalogEvent::Status { .. },
                    ..
                } => status_written = true,
                _ => {}
            }
        }
        // The next status tick picks up the runs listed for a resync (section 1.4).
        if status_written && !self.wait_for_tick {
            self.resync_stale();
        }
    }
}

/// A document as the catalog keeps it: compact JSON of what the store holds.
fn text(value: &Value) -> String {
    value.to_string()
}

fn integer(value: &Value) -> Option<i64> {
    value.as_i64()
}

fn string(value: &Value) -> Option<String> {
    value.as_str().map(str::to_string)
}

/// A value kept as text: a string as it is, anything else but null as JSON.
fn as_text(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    }
}

fn apply_event(
    transaction: &Transaction<'_>,
    manifests: &mut HashMap<String, i64>,
    attempts: &mut HashMap<(String, i32), i64>,
    event: &CatalogEvent,
    at_ms: i64,
) -> rusqlite::Result<()> {
    let stamp = Stamp { ms: at_ms, event: true };
    // Every run the store holds an object of is a run of the catalog, as a build lists it, before its
    // first status or manifest.
    if let Some(run_id) = event.run_id() {
        transaction
            .prepare_cached("INSERT OR IGNORE INTO runs (run_id) VALUES (?1)")?
            .execute([run_id])?;
    }
    let parse = |document: &bytes::Bytes| serde_json::from_slice::<Value>(document).ok();
    match event {
        CatalogEvent::Part {
            run_id,
            rank,
            attempt,
            key,
            first_step,
            last_step,
            rows,
            bytes,
            layout,
        } => {
            put_file(
                transaction,
                key,
                run_id,
                *rank,
                *attempt,
                ObjectFamily::Part,
                Some((*first_step, *last_step)),
                Some(*rows),
                Some(*bytes),
                layout.map(i64::from),
            )?;
        }
        CatalogEvent::Scalars {
            run_id,
            rank,
            attempt,
            key,
            first_seq,
            last_seq,
            rows,
            bytes,
        } => {
            put_file(
                transaction,
                key,
                run_id,
                *rank,
                *attempt,
                ObjectFamily::Scalars,
                Some((*first_seq, *last_seq)),
                *rows,
                *bytes,
                None,
            )?;
        }
        CatalogEvent::Attempts { run_id, rank, document } => {
            if let Some(order) = parse(document).as_ref().and_then(AttemptOrder::from_json) {
                put_attempts(transaction, attempts, run_id, *rank, &order, stamp)?;
            }
        }
        CatalogEvent::Manifest { run_id, document } => {
            if let Some(manifest) = parse(document) {
                put_manifest(transaction, manifests, run_id, &manifest, stamp)?;
            }
        }
        CatalogEvent::Status { run_id, document } => {
            if let Some(status) = parse(document) {
                put_status(transaction, run_id, &status)?;
            }
        }
        CatalogEvent::Report { run_id, rank, document } => {
            if let Some(report) = parse(document) {
                put_report(transaction, run_id, *rank, &report, stamp)?;
            }
        }
        CatalogEvent::StoreId { .. } => {
            // The file is named by the store's ID and was opened for it: nothing to change.
        }
    }
    Ok(())
}

fn apply_snapshot(
    transaction: &Transaction<'_>,
    manifests: &mut HashMap<String, i64>,
    attempts: &mut HashMap<(String, i32), i64>,
    snapshot: &RunSnapshot,
) -> rusqlite::Result<()> {
    let stamp = Stamp {
        ms: snapshot.read_ms,
        event: false,
    };
    let run_id = &snapshot.run_id;
    transaction.execute("INSERT OR IGNORE INTO runs (run_id) VALUES (?1)", [run_id])?;
    if let Some(manifest) = &snapshot.manifest {
        put_manifest(transaction, manifests, run_id, manifest, stamp)?;
    }
    if let Some(status) = &snapshot.status {
        put_status(transaction, run_id, status)?;
    }
    for rank in &snapshot.ranks {
        if let Some(order) = &rank.attempts {
            put_attempts(transaction, attempts, run_id, rank.rank, order, stamp)?;
        }
        if let Some(report) = &rank.report {
            put_report(transaction, run_id, rank.rank, report, stamp)?;
        }
        for object in &rank.objects {
            put_file(
                transaction,
                object.location.as_ref(),
                run_id,
                rank.rank,
                object.attempt,
                object.family,
                object.range,
                None,
                Some(object.bytes),
                None,
            )?;
        }
    }
    Ok(())
}

/// One stored object; a part also widens its attempt's step span.
#[allow(clippy::too_many_arguments)]
fn put_file(
    transaction: &Transaction<'_>,
    key: &str,
    run_id: &str,
    rank: i32,
    attempt: i64,
    family: ObjectFamily,
    range: Option<(i64, i64)>,
    rows: Option<u64>,
    bytes: Option<u64>,
    layout: Option<i64>,
) -> rusqlite::Result<()> {
    let (first, last) = (range.map(|(first, _)| first), range.map(|(_, last)| last));
    let (first_step, last_step, first_seq, last_seq) = match family {
        ObjectFamily::Part => (first, last, None, None),
        ObjectFamily::Scalars => (None, None, first, last),
    };
    let rows = rows.map(|rows| rows as i64);
    let bytes = bytes.map(|bytes| bytes as i64);
    transaction
        .prepare_cached(
            "INSERT INTO files (key, run_id, rank, attempt, family, first_step, last_step, first_seq, last_seq, rows, bytes, layout)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
             ON CONFLICT (key) DO UPDATE SET
                 rows = coalesce(excluded.rows, rows),
                 bytes = coalesce(excluded.bytes, bytes),
                 layout = coalesce(excluded.layout, layout)",
        )?
        .execute(params![
            key,
            run_id,
            rank,
            attempt,
            family.as_str(),
            first_step,
            last_step,
            first_seq,
            last_seq,
            rows,
            bytes,
            layout
        ])?;
    if let (ObjectFamily::Part, Some((first, last))) = (family, range) {
        transaction
            .prepare_cached(
                "INSERT INTO attempts (run_id, rank, attempt, first_step, last_step) VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT (run_id, rank, attempt) DO UPDATE SET
                     first_step = min(coalesce(first_step, excluded.first_step), excluded.first_step),
                     last_step = max(coalesce(last_step, excluded.last_step), excluded.last_step)",
            )?
            .execute(params![run_id, rank, attempt, first, last])?;
    }
    Ok(())
}

fn put_attempts(
    transaction: &Transaction<'_>,
    memo: &mut HashMap<(String, i32), i64>,
    run_id: &str,
    rank: i32,
    order: &AttemptOrder,
    stamp: Stamp,
) -> rusqlite::Result<()> {
    let key = (run_id.to_string(), rank);
    if !stamp.replaces(memo.get(&key).copied()) {
        return Ok(());
    }
    memo.insert(key, stamp.ms);
    for (position, entry) in order.entries.iter().enumerate() {
        transaction
            .prepare_cached(
                "INSERT INTO attempts (run_id, rank, attempt, position, placed_by) VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT (run_id, rank, attempt) DO UPDATE SET position = excluded.position, placed_by = excluded.placed_by",
            )?
            .execute(params![run_id, rank, entry.attempt, position as i64, entry.by.as_str()])?;
    }
    Ok(())
}

fn put_manifest(
    transaction: &Transaction<'_>,
    memo: &mut HashMap<String, i64>,
    run_id: &str,
    manifest: &Value,
    stamp: Stamp,
) -> rusqlite::Result<()> {
    if !stamp.replaces(memo.get(run_id).copied()) {
        return Ok(());
    }
    memo.insert(run_id.to_string(), stamp.ms);
    transaction
        .prepare_cached(
            "INSERT INTO runs (run_id, project, name, run_id_source, world_size, manifest_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT (run_id) DO UPDATE SET
                 project = excluded.project,
                 name = excluded.name,
                 run_id_source = excluded.run_id_source,
                 world_size = coalesce(world_size, excluded.world_size),
                 manifest_json = excluded.manifest_json",
        )?
        .execute(params![
            run_id,
            string(&manifest["project"]),
            string(&manifest["name"]),
            string(&manifest["run_id_source"]),
            integer(&manifest["world_size"]),
            text(manifest)
        ])?;
    Ok(())
}

/// The run's status and its ranks' entries, when the status is not older than the one held.
fn put_status(transaction: &Transaction<'_>, run_id: &str, status: &Value) -> rusqlite::Result<()> {
    let written = integer(&status["written_at_ms"]);
    let held: Option<i64> = transaction
        .prepare_cached("SELECT status_written_ms FROM runs WHERE run_id = ?1")?
        .query_row([run_id], |row| row.get(0))
        .optional()?
        .flatten();
    if let (Some(held), Some(written)) = (held, written) {
        if written < held {
            return Ok(());
        }
    } else if held.is_some() && written.is_none() {
        return Ok(());
    }
    let ranks = status["ranks"].as_array().map_or(&[][..], Vec::as_slice);
    let last_step = ranks.iter().filter_map(|rank| rank["last_step"].as_i64()).max();
    transaction
        .prepare_cached(
            "INSERT INTO runs (run_id, world_size, state, last_step, status_written_ms) VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT (run_id) DO UPDATE SET
                 world_size = coalesce(excluded.world_size, world_size),
                 state = excluded.state,
                 last_step = excluded.last_step,
                 status_written_ms = excluded.status_written_ms",
        )?
        .execute(params![
            run_id,
            integer(&status["world_size"]),
            string(&status["summary"]),
            last_step,
            written
        ])?;
    let mut statement = transaction.prepare_cached(
        "INSERT OR REPLACE INTO ranks (run_id, rank, state, severity, owner_attempt, last_step, end_state, host, status_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
    )?;
    for entry in ranks {
        let Some(rank) = entry["rank"].as_i64() else {
            continue;
        };
        statement.execute(params![
            run_id,
            rank,
            string(&entry["state"]),
            string(&entry["severity"]),
            integer(&entry["attempt"]),
            integer(&entry["last_step"]),
            as_text(&entry["end_state"]),
            string(&entry["host"]),
            text(entry)
        ])?;
    }
    Ok(())
}

/// The rank's report, its incidents and its kind checks, when it is newer than the one held.
fn put_report(
    transaction: &Transaction<'_>,
    run_id: &str,
    rank: i32,
    report: &Value,
    stamp: Stamp,
) -> rusqlite::Result<()> {
    let held: Option<i64> = transaction
        .prepare_cached("SELECT written_ms FROM reports WHERE run_id = ?1 AND rank = ?2")?
        .query_row(params![run_id, rank], |row| row.get(0))
        .optional()?
        .flatten();
    if !stamp.replaces(held) {
        return Ok(());
    }
    transaction
        .prepare_cached(
            "INSERT OR REPLACE INTO reports (run_id, rank, attempt, last_step, steps, rebuilds, written_ms, document_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        )?
        .execute(params![
            run_id,
            rank,
            integer(&report["attempt"]),
            integer(&report["last_step"]),
            integer(&report["steps"]),
            integer(&report["rebuilds"]),
            stamp.ms,
            text(report)
        ])?;
    transaction
        .prepare_cached("DELETE FROM incidents WHERE run_id = ?1 AND rank = ?2")?
        .execute(params![run_id, rank])?;
    transaction
        .prepare_cached("DELETE FROM kind_checks WHERE run_id = ?1 AND rank = ?2")?
        .execute(params![run_id, rank])?;
    // One row a kind: the first of the report's entries for it, in the report's order.
    let mut incidents = transaction.prepare_cached(
        "INSERT OR IGNORE INTO incidents (run_id, rank, kind, class, step, reportable_step, entry_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?;
    for entry in report["incidents"].as_array().map_or(&[][..], Vec::as_slice) {
        let Some(kind) = entry["kind"].as_str() else {
            continue;
        };
        incidents.execute(params![
            run_id,
            rank,
            kind,
            string(&entry["class"]),
            integer(&entry["step"]),
            integer(&entry["reportable_step"]),
            text(entry)
        ])?;
    }
    let mut checks = transaction.prepare_cached(
        "INSERT OR REPLACE INTO kind_checks (run_id, rank, kind, state, records, records_needed, enough_history)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?;
    if let Some(entries) = report["kind_checks"].as_object() {
        for (kind, entry) in entries {
            checks.execute(params![
                run_id,
                rank,
                kind,
                string(&entry["value"]),
                integer(&entry["records"]),
                integer(&entry["records_needed"]),
                entry["enough_history"].as_bool().map(i64::from)
            ])?;
        }
    }
    Ok(())
}
