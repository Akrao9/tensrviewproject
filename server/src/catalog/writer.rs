//! The catalog's one writer (`WAVE_AN_CONTRACT.md` sections 1.3 to 1.5): a thread of its own that owns
//! the one read-write connection and the lock beside the file, drains the channel a handful of messages
//! at a time and applies each handful inside one `BEGIN IMMEDIATE` transaction.
//!
//! Every statement is an insert-or-replace that is safe to repeat, and a document (a status, a report,
//! a manifest, an attempt order) replaces what a row holds only when its message comes later in the
//! catalog's order (`Shared::next_seq`): an event takes its number when it is offered, after its put
//! returned; a build or resync takes one before each read. The order is a counter in this process, not
//! the wall clock, so a clock stepping back loses nothing; wall times are kept only as data. Within a
//! process the numbers held for each row are kept in memory and changed only when a transaction
//! commits; a new process starts with none, since everything it applies came after what the file holds
//! (a clean stop leaves the file level with the store; any other start resyncs or builds from it).
//! Files are immutable and keyed by their store key; a part learned from a listing gets its row count
//! and layout when its event is applied, and an event's values are never replaced by a listing's nulls.
//!
//! A handful that cannot be applied (its transaction fails or panics) is counted, not retried: each of
//! its messages goes on the stale count and its run on the list for a resync, which waits for the next
//! tick, so a store or a disk that keeps failing is read once a tick and not in a loop. A panic is
//! caught there, so the thread lives on; the server joins the thread when it stops.

use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use rusqlite::{params, Connection, OptionalExtension, Transaction};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use super::build::{sweep, Doc, RunSnapshot, Sweep};
use super::events::{now_ms, CatalogEvent, CatalogState, Message, Shared};
use super::schema::{self, Found, StartAction};
use crate::lock::locked;
use crate::storage::{AttemptOrder, ObjectFamily, Storage};

/// What the thread reports once its file is open.
#[derive(Debug)]
pub(crate) struct Opened {
    pub action: StartAction,
    /// Where a damaged file was moved.
    pub moved_aside: Option<PathBuf>,
}

/// Why the file was not opened.
#[derive(Debug)]
pub(crate) enum OpenError {
    /// Something that is not provably a catalog of ours is at the path (a folder, a file that is not
    /// SQLite, a SQLite file without the catalog's application ID): never moved aside or written.
    NotOurs(String),
    /// The file could not be read or set up this time (permissions, too many open files, busy, WAL
    /// refused): off for this start, the file left as it is.
    Passing(String),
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
    /// The exclusive lock on `<file>.lock`, held by the thread for as long as it can write.
    pub lock: std::fs::File,
}

/// The writer thread, and where its open's outcome arrives.
pub(crate) type Spawned = (
    std::thread::JoinHandle<()>,
    oneshot::Receiver<Result<Opened, OpenError>>,
);

/// Starts the writer thread. The receiver gets the open's outcome: an error means the catalog is off.
pub(crate) fn spawn(setup: WriterSetup) -> std::io::Result<Spawned> {
    let (reply, opened) = oneshot::channel();
    let thread = std::thread::Builder::new()
        .name("tensorquill-catalog".to_string())
        .spawn(move || run(setup, reply))?;
    Ok((thread, opened))
}

/// A message's place in the catalog's order, and its wall time (data only).
#[derive(Clone, Copy, Debug)]
struct Stamp {
    seq: u64,
    ms: i64,
}

/// A row a document replaces.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Held {
    Manifest(String),
    Status(String),
    Attempts(String, i32),
    Report(String, i32),
}

/// The number of the message each row last took, as committed, and as staged by the transaction under
/// way. A failed transaction discards what it staged, so the numbers always say what the file holds.
#[derive(Debug, Default)]
struct Memo {
    committed: HashMap<Held, u64>,
    staged: HashMap<Held, u64>,
}

impl Memo {
    /// Whether a message numbered `seq` replaces what `key` holds; if so, stages it.
    fn admit(&mut self, key: Held, seq: u64) -> bool {
        let held = self.staged.get(&key).or_else(|| self.committed.get(&key)).copied();
        if held.is_some_and(|held| held >= seq) {
            return false;
        }
        self.staged.insert(key, seq);
        true
    }

    fn commit(&mut self) {
        self.committed.extend(self.staged.drain());
    }

    fn discard(&mut self) {
        self.staged.clear();
    }
}

/// The writer's state between handfuls.
struct Writer {
    connection: Connection,
    shared: Arc<Shared>,
    sender: mpsc::Sender<Message>,
    storage: Storage,
    runtime: tokio::runtime::Handle,
    batch: usize,
    memo: Memo,
    /// A sweep is reading the store.
    sweeping: bool,
    /// A sweep or a transaction failed since the last tick: the runs it listed wait for the next tick,
    /// so a failure that repeats is tried once a tick, not again at once.
    wait_for_tick: bool,
    /// Told to stop: no sweep is started any more.
    stopping: bool,
    /// The thread was told to stop or halt.
    ended: bool,
}

fn run(setup: WriterSetup, reply: oneshot::Sender<Result<Opened, OpenError>>) {
    let WriterSetup {
        path,
        store_id,
        mut receiver,
        sender,
        shared,
        storage,
        runtime,
        batch,
        lock,
    } = setup;
    // Dropped when the thread ends, and not before: no writer runs without the lock.
    let _lock = lock;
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
        batch,
        memo: Memo::default(),
        sweeping: false,
        wait_for_tick: false,
        stopping: false,
        ended: false,
    };
    match action {
        // After a stop that was not clean, every run is read again, finished ones too: an event lost
        // in the channel at a crash is known to no list, and a finished run can still be written to.
        StartAction::Build(_) | StartAction::Resync => writer.start_sweep(Sweep::All),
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
    let mut handful: VecDeque<Message> = VecDeque::with_capacity(batch);
    while !writer.ended && !writer.shared.halt.load(Ordering::Acquire) {
        let Some(first) = receiver.blocking_recv() else {
            break;
        };
        handful.push_back(first);
        while handful.len() < batch {
            match receiver.try_recv() {
                Ok(message) => handful.push_back(message),
                Err(_) => break,
            }
        }
        writer.take(&mut handful, &mut receiver);
    }
}

/// Opens the file and brings it to schema 1 as section 1.5's table says, after the busy timeout and the
/// pragmas of section 1.3. Only a file that is provably a catalog of ours (`schema::inspect`) is ever
/// moved aside or rebuilt; a passing error leaves the file as it is.
fn open(path: &Path, store_id: &str) -> Result<(Connection, Opened), OpenError> {
    let shown = path.display();
    let file = match schema::inspect(path) {
        Found::Missing | Found::Empty => false,
        Found::Ours => true,
        Found::NotOurs(what) => {
            return Err(OpenError::NotOurs(format!(
                "{shown} is {what}, not a TensorQuill catalog; it is left as it is"
            )))
        }
        Found::Unreadable(error) => return Err(OpenError::Passing(format!("cannot read {shown}: {error}"))),
    };
    let passing = |what: &str, error: &dyn std::fmt::Display| OpenError::Passing(format!("{what} {shown}: {error}"));
    let facts = match schema::open_writer(path) {
        Ok(connection) => match schema::read_facts(&connection, file, store_id) {
            Ok(facts) => Ok((connection, facts)),
            Err(error) => return Err(passing("cannot read the catalog", &error)),
        },
        Err(error) if file && schema::is_damage(&error) => Err(error),
        Err(error) => return Err(passing("cannot open the catalog", &error)),
    };
    let (opened, facts) = match facts {
        Ok((connection, facts)) => (Some(connection), facts),
        // Ours by its header, and SQLite calls it corrupt: damaged (section 1.5).
        Err(_) => (None, schema::StartFacts::damaged()),
    };
    let action = schema::start_action(&facts);
    let mut moved_aside = None;
    let mut connection = match (action, opened) {
        (StartAction::Build(schema::BuildWhy::Damaged), opened) => {
            drop(opened);
            moved_aside = Some(
                schema::move_aside(path, now_ms())
                    .map_err(|error| passing("cannot move aside the damaged catalog", &error))?,
            );
            schema::open_writer(path).map_err(|error| passing("cannot make the catalog", &error))?
        }
        (_, Some(connection)) => connection,
        (_, None) => unreachable!("only a damaged file has no connection"),
    };
    if matches!(
        action,
        StartAction::Build(schema::BuildWhy::Missing | schema::BuildWhy::Damaged)
    ) {
        schema::mark_new(&connection).map_err(|error| passing("cannot mark the new catalog", &error))?;
    }
    schema::settle(&connection).map_err(|error| passing("cannot set up the catalog", &error))?;
    match action {
        StartAction::Build(why) => schema::make_schema(&mut connection, store_id, why.as_str())
            .map_err(|error| passing("cannot make the catalog's tables in", &error))?,
        StartAction::Resync | StartAction::Open => schema::mark_running(&connection, action.why().unwrap_or("none"))
            .map_err(|error| passing("cannot write to the catalog", &error))?,
    }
    Ok((connection, Opened { action, moved_aside }))
}

impl Writer {
    fn start_sweep(&mut self, plan: Sweep) {
        if self.stopping {
            return;
        }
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

    /// Starts a sweep of the runs whose messages were not applied, unless one is reading already or a
    /// failure since the last tick says to wait for it.
    fn resync_stale(&mut self) {
        if self.sweeping || self.wait_for_tick || self.stopping {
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
    fn take(&mut self, handful: &mut VecDeque<Message>, receiver: &mut mpsc::Receiver<Message>) {
        let mut data: Vec<Message> = Vec::new();
        while let Some(message) = handful.pop_front() {
            match message {
                Message::Event { .. } | Message::Run(_) => data.push(message),
                Message::Stop => {
                    self.apply(&mut data);
                    self.stop(std::mem::take(handful), receiver);
                    return;
                }
                control => {
                    self.apply(&mut data);
                    self.control(control);
                    if self.ended {
                        return;
                    }
                }
            }
        }
        self.apply(&mut data);
    }

    fn control(&mut self, message: Message) {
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
                self.resync_stale();
            }
            Message::Failed { runs, error } => {
                self.wait_for_tick = true;
                crate::say_err!("tensorquill-server: the catalog is behind the store ({error}); it reads them again at its next tick");
                match runs {
                    Some(runs) => runs.iter().for_each(|run| self.shared.dropped(run)),
                    None => self.shared.dropped(""),
                }
            }
            Message::Tick => {
                self.wait_for_tick = false;
                self.resync_stale();
            }
            Message::Halt => self.ended = true,
            Message::Stop | Message::Event { .. } | Message::Run(_) => {
                unreachable!("data and Stop are taken by `take`")
            }
        }
    }

    /// The stop (`Catalog::stop`): the channel is closed, so an offer from here on is refused and
    /// counted; every message already in it, and the rest of the handful, is applied or handled in
    /// order (a sweep's `Done` ends the sweep, a `Failed` counts its runs); no sweep is started; then
    /// `clean_stop = 1` is written only when the file is level with everything it was offered: no sweep
    /// still reading and nothing counted stale. Otherwise the next start resyncs.
    ///
    /// The rule the caller keeps: stop after the server's last put. A put after the stop is counted
    /// stale and never applied, and if it comes after the clean stop is written, the next start opens
    /// a file that lacks it.
    fn stop(&mut self, mut rest: VecDeque<Message>, receiver: &mut mpsc::Receiver<Message>) {
        self.stopping = true;
        receiver.close();
        while let Ok(message) = receiver.try_recv() {
            rest.push_back(message);
        }
        let mut data: Vec<Message> = Vec::new();
        for message in rest {
            match message {
                Message::Event { .. } | Message::Run(_) => {
                    data.push(message);
                    if data.len() >= self.batch {
                        self.apply(&mut data);
                    }
                }
                Message::Listed(_) | Message::Done { .. } | Message::Failed { .. } => {
                    self.apply(&mut data);
                    self.control(message);
                }
                Message::Tick | Message::Stop | Message::Halt => {}
            }
        }
        self.apply(&mut data);
        let level = !self.sweeping && self.shared.stale.load(Ordering::Acquire) == 0;
        if level {
            let _ = schema::set_key(&self.connection, "clean_stop", "1");
        }
        self.ended = true;
    }

    /// One transaction over `data`; on failure or panic, every message is counted, its run listed, and
    /// the next resync waits for the tick.
    fn apply(&mut self, data: &mut Vec<Message>) {
        if data.is_empty() {
            return;
        }
        let messages = std::mem::take(data);
        let connection = &mut self.connection;
        let memo = &mut self.memo;
        let outcome = catch_unwind(AssertUnwindSafe(|| -> rusqlite::Result<()> {
            let transaction = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            for message in &messages {
                match message {
                    Message::Event { event, seq, at_ms } => {
                        apply_event(&transaction, memo, event, Stamp { seq: *seq, ms: *at_ms })?
                    }
                    Message::Run(snapshot) => apply_snapshot(&transaction, memo, snapshot)?,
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
            self.memo.discard();
            self.wait_for_tick = true;
            crate::say_err!(
                "tensorquill-server: the catalog could not apply {} messages ({why}); their runs are read again from the store at its next tick",
                messages.len()
            );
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
        self.memo.commit();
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
        if status_written {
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
    memo: &mut Memo,
    event: &CatalogEvent,
    stamp: Stamp,
) -> rusqlite::Result<()> {
    // A run whose ID the read API takes for none (`read::possible_run_id`, the rule ingest also takes a run ID
    // by since Dec 2, 2026; an object store written before then can hold one longer than a folder's name) is not
    // a run here either, as a build passes its folder over.
    if event
        .run_id()
        .is_some_and(|run_id| !crate::read::possible_run_id(run_id))
    {
        return Ok(());
    }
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
                put_attempts(transaction, memo, run_id, *rank, &order, stamp)?;
            }
        }
        CatalogEvent::Manifest { run_id, document } => {
            if let Some(manifest) = Doc::parse(document) {
                put_manifest(transaction, memo, run_id, &manifest, stamp)?;
            }
        }
        CatalogEvent::Status { run_id, document } => {
            if let Some(status) = Doc::parse(document) {
                put_status(transaction, memo, run_id, &status, stamp)?;
            }
        }
        CatalogEvent::Report { run_id, rank, document } => {
            if let Some(report) = Doc::parse(document) {
                put_report(transaction, memo, run_id, *rank, &report, stamp)?;
            }
        }
        CatalogEvent::StoreId { .. } => {
            // The file is named by the store's ID and was opened for it: nothing to change.
        }
    }
    Ok(())
}

fn apply_snapshot(transaction: &Transaction<'_>, memo: &mut Memo, snapshot: &RunSnapshot) -> rusqlite::Result<()> {
    let stamp = Stamp {
        seq: snapshot.read_seq,
        ms: snapshot.read_ms,
    };
    let status_stamp = Stamp {
        seq: snapshot.status_seq,
        ms: snapshot.read_ms,
    };
    let run_id = &snapshot.run_id;
    transaction.execute("INSERT OR IGNORE INTO runs (run_id) VALUES (?1)", [run_id])?;
    if let Some(manifest) = &snapshot.manifest {
        put_manifest(transaction, memo, run_id, manifest, stamp)?;
    }
    if let Some(status) = &snapshot.status {
        put_status(transaction, memo, run_id, status, status_stamp)?;
    }
    for rank in &snapshot.ranks {
        if let Some(order) = &rank.attempts {
            put_attempts(transaction, memo, run_id, rank.rank, order, stamp)?;
        }
        if let Some(report) = &rank.report {
            put_report(transaction, memo, run_id, rank.rank, report, stamp)?;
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
    memo: &mut Memo,
    run_id: &str,
    rank: i32,
    order: &AttemptOrder,
    stamp: Stamp,
) -> rusqlite::Result<()> {
    if !memo.admit(Held::Attempts(run_id.to_string(), rank), stamp.seq) {
        return Ok(());
    }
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
    memo: &mut Memo,
    run_id: &str,
    document: &Doc,
    stamp: Stamp,
) -> rusqlite::Result<()> {
    let manifest = &document.value;
    if !memo.admit(Held::Manifest(run_id.to_string()), stamp.seq) {
        return Ok(());
    }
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
            document.text()
        ])?;
    Ok(())
}

/// The run's status and its ranks' entries, when its message comes later than the one held. An entry
/// whose rank is not a number in the range of an `i32` (every rank the server takes is below 100,000) is
/// left out, so one bad entry cannot fail a page of runs or ranks.
fn put_status(
    transaction: &Transaction<'_>,
    memo: &mut Memo,
    run_id: &str,
    document: &Doc,
    stamp: Stamp,
) -> rusqlite::Result<()> {
    let status = &document.value;
    if !memo.admit(Held::Status(run_id.to_string()), stamp.seq) {
        return Ok(());
    }
    let written = integer(&status["written_at_ms"]);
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
    // The status's ranks replace the run's: a rank a later status no longer lists is not kept from an earlier one,
    // as the store, which holds only the latest status, does not keep it.
    transaction
        .prepare_cached("DELETE FROM ranks WHERE run_id = ?1")?
        .execute([run_id])?;
    let mut statement = transaction.prepare_cached(
        "INSERT OR REPLACE INTO ranks (run_id, rank, state, severity, owner_attempt, last_step, end_state, host, status_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
    )?;
    for (at, entry) in ranks.iter().enumerate() {
        let Some(rank) = entry["rank"].as_i64().and_then(|rank| i32::try_from(rank).ok()) else {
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
            document.entry_text("ranks", at).unwrap_or_else(|| text(entry))
        ])?;
    }
    Ok(())
}

/// The rank's report, its incidents and its kind checks, when its message comes later than the one
/// held. `written_ms` is the message's wall time, as data.
fn put_report(
    transaction: &Transaction<'_>,
    memo: &mut Memo,
    run_id: &str,
    rank: i32,
    document: &Doc,
    stamp: Stamp,
) -> rusqlite::Result<()> {
    let report = &document.value;
    if !memo.admit(Held::Report(run_id.to_string(), rank), stamp.seq) {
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
            document.text()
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
    for (at, entry) in report["incidents"]
        .as_array()
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .enumerate()
    {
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
            document.entry_text("incidents", at).unwrap_or_else(|| text(entry))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A row takes only a message that comes later in the order, whatever the wall clock says; what a
    /// failed transaction staged is discarded, so an older snapshot queued behind it still cannot
    /// replace what was committed.
    #[test]
    fn a_row_takes_only_a_later_message_and_a_failed_transaction_changes_nothing() {
        let mut memo = Memo::default();
        let key = || Held::Manifest("r".to_string());
        assert!(memo.admit(key(), 5));
        memo.commit();
        assert!(
            !memo.admit(key(), 4),
            "an earlier message, though its wall time may be later"
        );
        assert!(!memo.admit(key(), 5));
        assert!(memo.admit(key(), 9));
        memo.discard();
        assert!(
            !memo.admit(key(), 3),
            "after a failed transaction the committed number still holds"
        );
        assert!(memo.admit(key(), 6));
        assert!(!memo.admit(key(), 6), "staged within one transaction");
        memo.commit();
        assert_eq!(memo.committed[&key()], 6);
        assert!(
            memo.admit(Held::Report("r".to_string(), 0), 1),
            "each row has its own number"
        );
    }
}
