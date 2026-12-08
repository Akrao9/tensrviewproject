//! Letting go of settled runs (RS13) and what is remembered of them: a run finished or abandoned for `evict_after` is let
//! go of when none of its buffers is busy ([`buffer_busy`], `Ingest::idle_runs`, `Ingest::note_settled`,
//! `Ingest::evict_settled`, `Ingest::evict_runs`), its status kept in a bounded memory ([`LetGoRuns`], [`Remembered`],
//! pinned while in use by [`Pinned`]), against which later news of it is judged: nothing new changes nothing
//! (`Ingest::nothing_new`, `Ingest::refusal_remembered`, `Ingest::older_than_settled`), anything else brings the run back
//! first (`Ingest::recall`, `Ingest::come_back`). It may use the parent's types and methods and the watchdog's.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tonic::Status;

use super::{Comeback, Ingest, Key, RankBuffer};
use crate::lock::locked;

impl Ingest {
    /// Whether a folder's look at `key` shows nothing new about a rank of a settled run this server let go
    /// of (finished or abandoned, written so, and let go of by `evict_run`, or found settled at a restart or
    /// on the store): then the look changes nothing and writes nothing, and the caller returns at once.
    /// `unchanged` compares the look with the rank's digest ([`watchdog::LetGo`]). A rank the watchdog holds,
    /// one of a run whose status is not settled or that has none, and one the status does not name, are never
    /// so: every look at them is taken. A look that shows something new brings the run back first, every rank
    /// it named with it (`come_back`, `how` saying whether the news is a resume), and is then taken. A run
    /// neither held nor remembered is first recalled from the store (`recall`).
    ///
    /// The caller holds the run pinned (`pinned`) from before this until it has told the watchdog, so what was
    /// recalled is what is judged, and what the news brings back (round 6 of lane FR-4: until then another
    /// folder's recall could push the run out of memory between, and the look opened it fresh).
    pub(super) async fn nothing_new(
        &self,
        key: &Key,
        how: Comeback,
        unchanged: impl Fn(&crate::watchdog::LetGo) -> bool,
    ) -> Result<bool, Status> {
        if self.watchdog.holds(key) {
            return Ok(false);
        }
        self.recall(key).await?;
        let _telling = self.telling.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut let_go = locked(&self.let_go);
        let verdict = match let_go.get(&key.0) {
            Some(Some(remembered)) => remembered.ranks.get(&key.1).map(&unchanged),
            _ => return Ok(false),
        };
        if verdict == Some(true) && !self.watchdog.holds(key) {
            return Ok(true);
        }
        self.come_back_from(&mut let_go, key, how);
        Ok(false)
    }

    /// Holds `run_id` pinned in what is remembered of the runs let go of until the guard is dropped: while
    /// pinned it is never the run forgotten to make room (`LetGoRuns::insert`), whether it is remembered now
    /// or only once a pass lets it go meanwhile. A folder's rows, a folder's look and a heartbeat hold it from
    /// before they look at the run until they have told the watchdog (round 6 of lane FR-4), so the memory may
    /// hold more runs than its cap by the entries in flight.
    pub(super) fn pinned(&self, run_id: &str) -> Pinned<'_> {
        locked(&self.let_go).pin(run_id);
        Pinned {
            let_go: &self.let_go,
            run_id: run_id.to_string(),
        }
    }

    /// Tells the watchdog news of `key` (`tell`, any call of it that may meet a rank of a run let go of) in one
    /// step with bringing the run back: a rank the watchdog does not hold of a run remembered comes back first,
    /// every rank the run named with it (`come_back`, `how` saying whether the news is a resume), and the
    /// news is told before any pass can let the run go again (`telling`, which `evict_runs` holds for writing).
    /// So news that found its rank held and then waited on the store (placing its attempt) while a pass let the
    /// run go brings it back whole (round 6 of lane FR-4: until then the rank was taken up alone). Nothing is
    /// awaited.
    pub(super) fn told<R>(&self, key: &Key, how: Comeback, tell: impl FnOnce() -> R) -> R {
        let _telling = self.telling.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.watchdog.holds(key) {
            self.come_back(key, how);
        }
        tell()
    }

    /// Whether `key` is a rank the watchdog does not hold of a settled run remembered (`let_go`) that had refused a
    /// batch of `source` for `column` beginning at or past `at` (`LetGo::refused_before`). Memory alone. A refusal of a
    /// column and source past the `REFUSALS_KEPT` places the run was let go of with is not, and brings the run back
    /// counted again (`Ingest::batch_refused`).
    pub(super) fn refusal_remembered(&self, key: &Key, column: &str, source: &str, at: [i64; 2]) -> bool {
        !self.watchdog.holds(key)
            && locked(&self.let_go).get(&key.0).is_some_and(|run| {
                run.as_ref().is_some_and(|run| {
                    run.ranks
                        .get(&key.1)
                        .is_some_and(|rank| rank.refused_before(column, source, at))
                })
            })
    }

    /// Whether a beat naming `attempt` is of an attempt older than the one a rank of a settled run let go of
    /// settled with: one the store's order of the rank (`attempts.json`) places before it. Such a beat is nothing
    /// new (round 7 of lane FR-4): an attempt that does not own the rank is never taken (contract 1), and
    /// taking it as news brought the run back as a resume, the rank starting again. An attempt the order does
    /// not hold is a new claim, placed after every attempt known, and is news. One read of the store, only for a
    /// rank not held of a run remembered whose attempt is another; the caller holds the run pinned.
    pub(super) async fn older_than_settled(&self, key: &Key, attempt: i64) -> Result<bool, Status> {
        if self.watchdog.holds(key) {
            return Ok(false);
        }
        self.recall(key).await?;
        let settled = match locked(&self.let_go).get(&key.0) {
            Some(Some(run)) => run.ranks.get(&key.1).map(crate::watchdog::LetGo::attempt),
            _ => None,
        };
        let Some(settled) = settled.filter(|settled| *settled != attempt) else {
            return Ok(false);
        };
        let order = self
            .storage
            .read_attempts(&key.0, key.1)
            .await
            .map_err(|error| Status::unavailable(format!("cannot read the store: {error}")))?;
        Ok(order.is_some_and(|order| {
            matches!((order.position(attempt), order.position(settled)), (Some(older), Some(newer)) if older < newer)
        }))
    }

    /// Whether `key` is a rank the watchdog does not hold of a settled run this server remembers letting go
    /// of (`let_go`): memory alone, no read of the store. For a folder's rows, under the rank buffer lock.
    pub(super) fn remembered_let_go(&self, key: &Key) -> bool {
        !self.watchdog.holds(key) && locked(&self.let_go).get(&key.0).is_some_and(|run| run.is_some())
    }

    /// The store is the truth, the memory its cache (round 5 of lane FR-4): before a folder's rows or look
    /// open fresh a rank of a run neither held nor remembered, the run's status is read from the store,
    /// once, and remembered again (the least recently asked run forgotten if the memory is full), so that the
    /// same rules apply to it as to a run remembered all along. Only for a run whose status this server knows
    /// is on the store (`statused`): a records folder's first open reads nothing for its new runs. The run is
    /// remembered only when no rank of it is held by then (a stream may have opened one meanwhile: it is
    /// then the watchdog's, as on the base). A read that fails refuses the look or the batch with
    /// `UNAVAILABLE`, and the reader tries again; nothing changed.
    ///
    /// The caller holds the run pinned (`pinned`), so what is recalled stays remembered until it is used.
    pub(super) async fn recall(&self, key: &Key) -> Result<(), Status> {
        if self.watchdog.holds(key) || locked(&self.let_go).contains(&key.0) || !locked(&self.statused).contains(&key.0)
        {
            return Ok(());
        }
        let status = self
            .storage
            .read_status(&key.0)
            .await
            .map_err(|error| Status::unavailable(format!("cannot read the store: {error}")))?;
        let remembered = status.as_ref().and_then(Remembered::of);
        let mut let_go = locked(&self.let_go);
        if !let_go.contains(&key.0) && self.watchdog.rank_keys(&key.0).is_empty() {
            let_go.insert(key.0.clone(), remembered);
        }
        Ok(())
    }

    /// News of `key`, a rank of a settled run this server remembers letting go of, brings the run back before
    /// it is applied: every rank the remembered status names is taken up again ([`Watchdog::take_up`]), as a
    /// resume when `how` says the news is of a newer attempt than the rank last showed (or of none known),
    /// the rank whose news it is then watched afresh as on the base, and in their settled states, that rank
    /// with them, when it is of the same attempt. The run's memory goes: it is held again, and remembered
    /// anew when it is let go of again. Nothing for a run not remembered.
    ///
    /// Nothing is awaited (round 5 of lane FR-4): the memory holds what the ranks are taken up from, and the
    /// run leaves the memory and its ranks enter the watchdog under the memory's one lock, the ranks in one
    /// change of the watchdog's, so no other entry of the run (a stream's opening, a heartbeat, a folder's
    /// rows or look) finds it neither remembered nor held, and no status pass sees it in between.
    fn come_back(&self, key: &Key, how: Comeback) {
        let mut let_go = locked(&self.let_go);
        self.come_back_from(&mut let_go, key, how);
    }

    /// [`Ingest::come_back`], the memory's lock held.
    fn come_back_from(&self, let_go: &mut LetGoRuns, key: &Key, how: Comeback) {
        let Some(Some(remembered)) = let_go.remove(&key.0) else {
            return;
        };
        let resume = match how {
            Comeback::Same => false,
            Comeback::Unknown => true,
            // News of an attempt the store's order places before the one the rank settled with (a late row of
            // an earlier attempt) is not a resume: that attempt does not own the rank, and the rank keeps its
            // settled state and its `last_step`. The order is the one the news placed its attempts in, read
            // from the store before (`place`); none is known for news that placed nothing.
            Comeback::Attempt(attempt) => remembered.ranks.get(&key.1).is_none_or(|rank| {
                let settled = rank.attempt();
                let order = self.watchdog.order(key);
                settled != attempt
                    && !matches!((order.position(attempt), order.position(settled)), (Some(older), Some(newer)) if older < newer)
            }),
        };
        match serde_json::from_str::<serde_json::Value>(&remembered.status) {
            Ok(status) => {
                let except = resume.then_some(key.1);
                self.watchdog.take_up(&key.0, &status, resume, except, Instant::now());
            }
            Err(error) => crate::say_err!(
                "tensorquill-server: the remembered status of {} cannot be read: {error}",
                key.0
            ),
        }
    }

    /// Of the runs settled in `statuses` (finished or abandoned), those none of whose rank buffers holds rows
    /// or a report to be tried again ([`buffer_busy`]).
    pub(super) fn idle_runs(
        &self,
        statuses: &BTreeMap<String, serde_json::Value>,
    ) -> std::collections::HashSet<String> {
        let mut idle: std::collections::HashSet<String> = statuses
            .iter()
            .filter(|(_, status)| status["summary"] == "finished" || status["abandoned"] == true)
            .map(|(run_id, _)| run_id.clone())
            .collect();
        if idle.is_empty() {
            return idle;
        }
        let buffers = locked(&self.buffers);
        for (key, buffer) in buffers.iter() {
            if idle.contains(&key.0) && buffer_busy(buffer) {
                idle.remove(&key.0);
            }
        }
        idle
    }

    /// Notes whether a run's status, written (or with the file off, read) as of `now`, is settled:
    /// finished or abandoned, with the server running.
    pub(super) fn note_settled(&self, run_id: &str, status: &serde_json::Value, now: Instant) {
        let mut settled = locked(&self.settled);
        if status["server_running"] == true && (status["summary"] == "finished" || status["abandoned"] == true) {
            settled.entry(run_id.to_string()).or_insert(now);
        } else {
            settled.remove(run_id);
        }
    }

    /// Lets go of every run that has been settled for `evict_after` (RS13). Until Nov 19, 2026 a
    /// long-lived server kept every run it had seen: each rank's buffer and detectors (the server's own, until
    /// Nov 30, 2026), its report, the batch hashes, the manifest, the watchdog's clocks, and rebuilt every run's status
    /// at every pass. A run is let go of as a restart lets it go: a restarted server does not take
    /// up a finished or abandoned run either, and a rank of it that comes back is taken as after a
    /// restart (its watermark read from the store, the watchdog watching it afresh; until Nov 30,
    /// 2026 also the server's own detectors rebuilt from the store). What that loses is the same as after a restart: a finished
    /// rank whose job starts again is not seen as reopened, and the run's ranks that do not come
    /// back are not in its new status.
    ///
    /// `as_written`: what the pass just wrote of each run it may let go of (`write_watchdog`), none with the
    /// status file off.
    pub(super) fn evict_settled(&self, as_written: Option<&HashMap<String, String>>) {
        let now = Instant::now();
        let mut due: std::collections::HashSet<String> = locked(&self.settled)
            .iter()
            .filter(|(_, since)| now.saturating_duration_since(**since) >= self.config.evict_after)
            .map(|(run_id, _)| run_id.clone())
            .collect();
        // What a folder's rows with nothing new made for a run let go of: such a run is not held, so never
        // settled again, and is let go of here once it is idle. One that came back since is the watchdog's
        // again, and let go of when it settles.
        let residue: Vec<String> = locked(&self.residue).iter().cloned().collect();
        let mut back = Vec::new();
        for run_id in residue {
            if self.watchdog.rank_keys(&run_id).is_empty() {
                due.insert(run_id);
            } else {
                back.push(run_id);
            }
        }
        if due.is_empty() && back.is_empty() {
            return;
        }
        let evicted = self.evict_runs(&due, now, as_written);
        let mut settled = locked(&self.settled);
        let mut residue = locked(&self.residue);
        for run_id in evicted.iter().chain(&back) {
            settled.remove(run_id);
            residue.remove(run_id);
        }
    }

    /// Lets go of one run (`evict_runs` of one). For the tests of this crate.
    #[cfg(test)]
    pub(super) fn evict_run(&self, run_id: &str, now: Instant) -> bool {
        let runs = std::collections::HashSet::from([run_id.to_string()]);
        !self.evict_runs(&runs, now, None).is_empty()
    }

    /// Lets go of every run of `runs` whose buffers are all idle and that the watchdog finds still settled
    /// (the others are tried again at the next pass), in one sweep over each map, so letting go of thousands
    /// of runs in one pass is linear in what is held (round 5 of lane FR-4; until then each run's eviction
    /// scanned every buffer and every map, quadratic in the runs let go of together). A buffer is taken out
    /// of the map only while the map holds the one handle to it: a stream that holds another could write
    /// rows into a buffer no flush would ever find. The buffers map stays locked until every trace of the
    /// runs is gone, so a stream of one that starts meanwhile finds nothing and starts afresh: no batch can
    /// find its rank's buffer for the sweep, nor any stream open, nor the watchdog take any event for the
    /// part of it spent in [`Watchdog::evict_many`]. Each run let go of is remembered with the status it was
    /// let go of with, and known to have its status on the store (`statused`). Returns the runs let go of.
    ///
    /// `as_written`, from the pass (`write_watchdog`): a run held is let go of only when what of its status
    /// was written is still what it is ([`Watchdog::evict_many`]), and one it does not name (its status not
    /// written, or a buffer busy when it was made) is kept for the next pass (round 6 of lane FR-4). The whole
    /// sweep holds `telling` for writing, so news told of a run is told either before it is let go of, and
    /// then keeps it, or after it is remembered, and then brings it back whole (`told`).
    fn evict_runs(
        &self,
        runs: &std::collections::HashSet<String>,
        now: Instant,
        as_written: Option<&HashMap<String, String>>,
    ) -> Vec<String> {
        let _telling = self.telling.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut buffers = locked(&self.buffers);
        let mut busy: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut keys: Vec<Key> = Vec::new();
        for (key, buffer) in buffers.iter() {
            if !runs.contains(&key.0) {
                continue;
            }
            keys.push(key.clone());
            if buffer_busy(buffer) {
                busy.insert(&key.0);
            }
        }
        let candidates: std::collections::HashSet<String> = runs
            .iter()
            .filter(|run| !busy.contains(run.as_str()))
            .cloned()
            .collect();
        let evicted = self.watchdog.evict_many(&candidates, now, as_written);
        if evicted.is_empty() {
            return Vec::new();
        }
        {
            // What a look or a folder's rows at a run are compared against from now (its status as it was
            // let go of with). When nothing of it was held (what rows with nothing new made, let go of again),
            // what is remembered of it stays.
            let mut let_go = locked(&self.let_go);
            let mut statused = locked(&self.statused);
            for (run_id, status) in &evicted {
                if let Some(remembered) = status.as_ref().and_then(Remembered::of) {
                    let_go.insert(run_id.clone(), Some(remembered));
                    statused.insert(run_id.clone());
                }
            }
        }
        for key in keys.iter().filter(|key| evicted.contains_key(&key.0)) {
            if let Some(buffer) = buffers.remove(key) {
                if let Ok(mut guard) = buffer.try_lock() {
                    guard.proofs.release_unacknowledged(&self.used);
                }
            }
        }
        let gone = |run: &String| evicted.contains_key(run);
        locked(&self.held).retain(|key, _| !gone(&key.0));
        locked(&self.reports).retain(|key, _| !gone(&key.0));
        locked(&self.stored).retain(|key, _| !gone(&key.0));
        locked(&self.order_locks).retain(|key, _| !gone(&key.0));
        locked(&self.dropped_log).retain(|key, _| !gone(&key.0));
        locked(&self.end_log).retain(|(key, _), _| !gone(&key.0));
        {
            let (mut manifests, mut written) = (locked(&self.manifests), locked(&self.written));
            for run_id in evicted.keys() {
                manifests.remove(run_id);
                locked(&self.intake).remove(run_id);
                written.remove(run_id);
            }
        }
        drop(buffers);
        evicted.into_keys().collect()
    }
}

/// Whether a rank buffer keeps its run from being let go of: another handle to it is held (a stream's, a
/// folder's rows), it is locked, or it holds rows (step rows or scalar-only rows, section 4.5), an offset not
/// yet acknowledged, an acknowledgement channel or a sealed part. Asked under the buffers map's lock.
fn buffer_busy(buffer: &Arc<tokio::sync::Mutex<RankBuffer>>) -> bool {
    if Arc::strong_count(buffer) > 1 {
        return true;
    }
    let Ok(held) = buffer.try_lock() else {
        return true;
    };
    !held.batches.is_empty() || !held.scalars.batches.is_empty() || !held.owed.is_empty() || held.sealed
}

/// A run pinned in what is remembered of the runs let go of ([`Ingest::pinned`]), until dropped.
pub(super) struct Pinned<'a> {
    let_go: &'a Mutex<LetGoRuns>,
    run_id: String,
}

impl Drop for Pinned<'_> {
    fn drop(&mut self) {
        locked(self.let_go).unpin(&self.run_id);
    }
}

/// What is remembered of one settled run let go of (`Ingest::let_go`): each rank's digest, compared against a
/// folder's look or rows, and the run's settled status cut to what takes its ranks up again (`world_size`,
/// `ranks`, `restart`) as compact JSON text, so a comeback awaits nothing (round 5 of lane FR-4).
pub(super) struct Remembered {
    ranks: HashMap<i32, crate::watchdog::LetGo>,
    status: String,
}

impl Remembered {
    /// The memory of a settled run from its status; none for a status that is not settled.
    pub(super) fn of(status: &serde_json::Value) -> Option<Self> {
        let ranks = crate::watchdog::let_go_ranks(status)?;
        let kept = serde_json::json!({
            "world_size": status["world_size"],
            "ranks": status["ranks"],
            "restart": status["restart"],
        });
        Some(Self {
            ranks,
            status: kept.to_string(),
        })
    }
}

/// The settled runs a server let go of, or found settled at a restart or on the store, for at most `cap`
/// runs and `max_bytes` bytes of their statuses: inserting past either forgets the run least recently asked
/// (`get` or `insert`), found in `order` in logarithmic time. `None` for a run whose status was read and is
/// not settled. A run pinned (`pins`, by run ID whether remembered or not, so a pin outlives the run's
/// coming back and being let go of again) is never the one forgotten: past the cap by the runs pinned, until
/// they are unpinned (round 6 of lane FR-4). `order` holds the remembered runs not pinned, by when each was
/// last asked; a pinned run keeps when it was in `runs` and goes back into `order` with it once unpinned.
pub(super) struct LetGoRuns {
    cap: usize,
    max_bytes: usize,
    bytes: usize,
    clock: u64,
    runs: HashMap<String, (u64, Option<Remembered>)>,
    order: BTreeMap<u64, String>,
    pins: HashMap<String, usize>,
}

impl LetGoRuns {
    pub(super) fn new(cap: usize, max_bytes: usize) -> Self {
        Self {
            cap,
            max_bytes,
            bytes: 0,
            clock: 0,
            runs: HashMap::new(),
            order: BTreeMap::new(),
            pins: HashMap::new(),
        }
    }

    /// One pin more of `run_id`; a remembered run pinned leaves `order`, the runs that may be forgotten.
    pub(super) fn pin(&mut self, run_id: &str) {
        let pins = self.pins.entry(run_id.to_string()).or_default();
        *pins += 1;
        if *pins == 1 {
            if let Some((asked, _)) = self.runs.get(run_id) {
                self.order.remove(asked);
            }
        }
    }

    /// One pin of `run_id` less; a remembered run no longer pinned is back in `order`, as last asked when it
    /// was, and then what is over the cap is forgotten.
    pub(super) fn unpin(&mut self, run_id: &str) {
        if let Some(pins) = self.pins.get_mut(run_id) {
            *pins -= 1;
            if *pins == 0 {
                self.pins.remove(run_id);
                if let Some((asked, _)) = self.runs.get(run_id) {
                    self.order.insert(*asked, run_id.to_string());
                }
            }
        }
        self.trim();
    }

    /// Forgets the runs least recently asked while over the cap or the byte limit. `order` holds the runs not
    /// pinned alone (round 7 of lane FR-4: until then it held them all and this walked past every pinned run at
    /// each insert or unpin, so a mass comeback took time in the square of the runs pinned), so each run forgotten
    /// costs one step, whatever the number pinned.
    fn trim(&mut self) {
        while self.runs.len() > self.cap || (self.bytes > self.max_bytes && self.runs.len() > 1) {
            let Some((_, oldest)) = self.order.pop_first() else {
                break;
            };
            if let Some((_, gone)) = self.runs.remove(&oldest) {
                self.bytes -= gone.as_ref().map_or(0, |run| run.status.len());
            }
        }
    }

    pub(super) fn contains(&self, run_id: &str) -> bool {
        self.runs.contains_key(run_id)
    }

    fn get(&mut self, run_id: &str) -> Option<&Option<Remembered>> {
        self.clock += 1;
        let clock = self.clock;
        let (asked, remembered) = self.runs.get_mut(run_id)?;
        if !self.pins.contains_key(run_id) {
            self.order.remove(asked);
            self.order.insert(clock, run_id.to_string());
        }
        *asked = clock;
        Some(remembered)
    }

    pub(super) fn insert(&mut self, run_id: String, remembered: Option<Remembered>) {
        self.remove(&run_id);
        self.clock += 1;
        self.bytes += remembered.as_ref().map_or(0, |run| run.status.len());
        if !self.pins.contains_key(&run_id) {
            self.order.insert(self.clock, run_id.clone());
        }
        self.runs.insert(run_id, (self.clock, remembered));
        self.trim();
    }

    fn remove(&mut self, run_id: &str) -> Option<Option<Remembered>> {
        let (asked, remembered) = self.runs.remove(run_id)?;
        self.order.remove(&asked);
        self.bytes -= remembered.as_ref().map_or(0, |run| run.status.len());
        Some(remembered)
    }

    pub(super) fn len(&self) -> usize {
        self.runs.len()
    }
}
