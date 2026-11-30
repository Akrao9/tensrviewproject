//! The ingest's side of the judge's intake (one-engine contract section 3; the HTTP side and the checks of
//! what is given are in `judge.rs`): a rank's report stored as its `incidents.json` and held for the run
//! state (I3 to I5, I7), a run's cross-rank object held and written into its statuses (I6), and, at a start
//! or when a run comes back, the reports and the cross-rank object stored before taken up (I8).
//!
//! **One at a time.** Every intake call holds `intake_lock` from its first look at what is held to its
//! last change, so two reports of a rank are compared, written and held in the order they came, and the
//! server's stop waits for the one in progress before its last statuses (`Ingest::stop`); a call that
//! comes once the server is stopping is `503`.
//!
//! **What is looked at.** A report's rank is looked up in the store, not in memory: one listing of the
//! rank's folder and one read of its `attempts.json` a call ([`Storage::newest_part`]), so a rank with no
//! part is `404` and a report is dated against what is stored also after a restart. What the server holds
//! of a rank is the last report taken (`reports`), or, with none held, the rank's stored `incidents.json`
//! (one read more); one before it in the rank's order of attempts, or of the same attempt with a lower
//! `last_step`, is `409 report_before_held`; the same `(attempt, last_step)` again replaces it. A report ahead of
//! the store (I5b, the coordinator's rule of Nov 30, 2026: its attempt has no part stored for the rank, or it stops
//! after the last step stored for its attempt) is `409 report_ahead_of_store`, and nothing is held or written; a
//! report whose `last_step` is null judged no step, so it is never ahead (it is taken, and reads behind). A stored
//! report ahead of the store (written before I5b) is not compared with and not taken up.
//!
//! **Taken up again.** A stored report is taken up at a start, or when its run comes back, when it is of the
//! attempt of the rank's newest part and stops at that part's last step (neither behind nor, since I5b, ahead):
//! only the attempt and the last step are looked at, not the report's `checked` kinds or `thresholds` as
//! `read_server_report` in `evidence.py` looks at them. The run's cross-rank fields are taken from its status at the
//! first status pass that holds the run (`intake_loaded`), at a start as when a run comes back.
//!
//! **Runs the server does not watch.** A report of a rank of a run let go of (finished, and settled past
//! `evict_after`, or found finished at a start) is stored, and brings the run back as news of it does
//! (`recall`, `told`), so its status is written again with the new report (a finished run let go of keeps
//! its finished state). A run with no status this server knows of (the status file off) is stored and not
//! held: nothing would read it.

use std::collections::HashSet;
use std::sync::atomic::Ordering;

use futures::future::BoxFuture;
use futures::StreamExt;
use serde_json::{json, Value};

use super::{behind, folder_key, locked, reported, Comeback, Ingest, Key, Stored, RESTORE_CONCURRENCY};
use crate::judge::{check_cross_rank, read_report, with_attempt_order, JudgeIntake, Refusal};
use crate::storage::StoredParts;
use crate::watchdog::{Judging, RankReport};

/// What the intake holds of a run the watchdog holds: the last cross-rank object, by its version (a count
/// of the objects taken, so a new one rewrites the status), and the ranks whose stored report was looked
/// for. A run is here once the cross-rank fields of its status written before (if any) have been taken up.
#[derive(Default)]
pub(super) struct IntakeRun {
    pub(super) cross_rank: Option<(u64, Value)>,
    pub(super) looked: HashSet<i32>,
}

/// The cross-rank fields of a status written before, as the judge gives them: none when it has none of
/// them, or when they are not in the shapes the judge's object must have.
fn cross_rank_of_status(status: &Value) -> Option<Value> {
    let fields = ["duplicate_batches", "ranks_compared", "replica"];
    if !fields.iter().any(|key| status.get(key).is_some()) {
        return None;
    }
    let object = json!({
        "duplicate_batches": status.get("duplicate_batches").cloned().unwrap_or(Value::Null),
        "ranks_compared": status.get("ranks_compared").cloned().unwrap_or_else(|| json!([])),
        "replica": status.get("replica").cloned().unwrap_or(Value::Null),
    });
    check_cross_rank(&object).is_ok().then_some(object)
}

/// I5b: why a report at `(attempt, last_step)` is ahead of the rank's stored parts, if it is: its attempt has no
/// part stored for the rank, or it stops after the last step stored for that attempt.
fn ahead_of_store(attempt: i64, last_step: Option<i64>, parts: &StoredParts) -> Option<Refusal> {
    let ahead = |why: String| {
        Some(Refusal::new(
            409,
            "report_ahead_of_store",
            format!("the report is ahead of the store: {why}"),
        ))
    };
    let Some(stored) = parts.last_steps.get(&attempt) else {
        return ahead(format!("attempt {attempt} has no part stored for the rank"));
    };
    match last_step {
        Some(step) if step > *stored => ahead(format!(
            "it stops at step {step} of attempt {attempt}, and the newest part stored for that attempt ends at step {stored}"
        )),
        _ => None,
    }
}

fn store_refusal(error: impl std::fmt::Display) -> Refusal {
    crate::say_err!("tensorquill-server: the judge's intake cannot use the store: {error}");
    Refusal::new(
        503,
        "store_unavailable",
        "the store refused the request; the server's log has the cause",
    )
}

impl Ingest {
    /// Where this server's reports come from, for the run state's words.
    pub(super) fn judging(&self) -> Judging {
        if self.config.detect {
            Judging::Detectors
        } else if self.config.judge_intake {
            Judging::Judge
        } else {
            Judging::Off
        }
    }

    fn intake_refusal(&self) -> Option<Refusal> {
        if !self.config.judge_intake {
            return Some(Refusal::not_found("this server takes no reports from a judge"));
        }
        if *self.stopping.borrow() {
            return Some(Refusal::new(503, "stopping", "the server is stopping"));
        }
        None
    }

    fn next_intake_version(&self) -> u64 {
        self.intake_version.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// I3 to I5, I7: `report`, the judge's text, read and checked, stored as the rank's `incidents.json` with
    /// `attempt_order` added, and held for the run state when the watchdog holds the rank. A run ID no run can
    /// have (`read::possible_run_id`, the read API's rule: the characters a stream's run ID may hold, and no
    /// longer than a folder's name) is `404` before the store is asked.
    async fn take_report(&self, run_id: &str, rank: i32, report: Vec<u8>) -> Result<(), Refusal> {
        if let Some(refusal) = self.intake_refusal() {
            return Err(refusal);
        }
        let facts = read_report(&report, run_id, rank)?;
        let no_part = || Refusal::not_found(format!("no part is stored for run {run_id:?} rank {rank}"));
        if !crate::read::possible_run_id(run_id) {
            return Err(no_part());
        }
        let key = folder_key(run_id, rank).map_err(|_| no_part())?;
        let _one = self.intake_lock.lock().await;
        if *self.stopping.borrow() {
            return Err(Refusal::new(503, "stopping", "the server is stopping"));
        }
        let _pinned = self.pinned(&key.0);
        let parts = self
            .storage
            .newest_part(&key.0, key.1)
            .await
            .map_err(store_refusal)?
            .ok_or_else(no_part)?;
        let (listed, order) = (parts.newest, &parts.order);
        let (attempt, last_step) = (facts.attempt, facts.last_step);
        // I5b (the coordinator, Nov 30, 2026): a report ahead of the store is refused, and nothing is held or written.
        // A report with no last step judged no step: it is before every stored one, never ahead.
        if let Some(refusal) = ahead_of_store(attempt, last_step, &parts) {
            return Err(refusal);
        }
        let taken = RankReport::of_names(attempt, last_step, facts.kinds, facts.checks);
        // An attempt the rank has no part of is placed before every attempt it has (`None` before `Some`): the judge
        // reads stored parts only, so such a report is a judge's fault, and never holds back one of a stored attempt.
        let place = |at: (i64, i64)| (order.position(at.0), at.1);
        // What is held, or with nothing held (before the first status pass after a start, a run let go of, the
        // status file off), the report the store holds.
        let in_memory = locked(&self.reports).get(&key).map(reported);
        let held = match in_memory {
            Some(held) => Some(held),
            None => self.stored_report_at(&key, &parts).await.map_err(store_refusal)?,
        };
        if let Some(held) = held {
            if place(reported(&taken)) < place(held) {
                return Err(Refusal::new(
                    409,
                    "report_before_held",
                    format!(
                        "the report stops at step {} of attempt {attempt}, before the one held (step {} of attempt {}) in the rank's order of attempts",
                        last_step.map_or_else(|| "none".to_string(), |step| step.to_string()),
                        if held.1 == i64::MIN { "none".to_string() } else { held.1.to_string() },
                        held.0
                    ),
                ));
            }
        }
        let text = bytes::Bytes::from(with_attempt_order(report, order.kind()));
        self.storage
            .write_incidents_text(&key.0, key.1, text)
            .await
            .map_err(store_refusal)?;
        // A run let go of comes back (its status written again with this report); one this server has no status
        // of is not held.
        if let Err(error) = self.recall(&key).await {
            crate::say_err!(
                "tensorquill-server: the judge's report of {} rank {} is stored; the run's status is not read: {}",
                key.0,
                key.1,
                error.message()
            );
            return Ok(());
        }
        self.told(&key, Comeback::Same, || {
            if !self.watchdog.holds(&key) {
                return;
            }
            let at = reported(&taken);
            locked(&self.reports).insert(key.clone(), taken);
            let mut stored = locked(&self.stored);
            let entry = stored.entry(key.clone()).or_insert(Stored {
                newest: listed,
                behind_since: None,
            });
            // Today's rule (I4): a report that covers the newest part clears the rank's time behind; one that
            // trails it is behind from when the rank first fell behind, at once when that is not known (a
            // part stored before this server started).
            if !behind(at, entry.newest) {
                entry.behind_since = None;
            }
        });
        Ok(())
    }

    /// Where the rank's stored `incidents.json` stops, when it is a report (the keys the intake checks): what a
    /// report given while nothing is held is compared with (I5).
    /// A stored report ahead of the store (one written before I5b) is not one: nothing is compared with it.
    async fn stored_report_at(
        &self,
        key: &Key,
        parts: &StoredParts,
    ) -> Result<Option<(i64, i64)>, crate::storage::Error> {
        let Some(text) = self.storage.read_incidents_text(&key.0, key.1).await? else {
            return Ok(None);
        };
        Ok(read_report(&text, &key.0, key.1)
            .ok()
            .filter(|facts| ahead_of_store(facts.attempt, facts.last_step, parts).is_none())
            .map(|facts| (facts.attempt, facts.last_step.unwrap_or(i64::MIN))))
    }

    /// I6: the run's cross-rank object (checked), held and written into every status of the run from its next
    /// write. A run with no part stored is `404`.
    async fn take_cross_rank(&self, run_id: &str, object: Value) -> Result<(), Refusal> {
        if let Some(refusal) = self.intake_refusal() {
            return Err(refusal);
        }
        check_cross_rank(&object)?;
        let no_part = || Refusal::not_found(format!("no part is stored for run {run_id:?}"));
        // A run ID no run can have has nothing stored: refused before the store is touched.
        if !crate::read::possible_run_id(run_id) {
            return Err(no_part());
        }
        folder_key(run_id, 0).map_err(|_| no_part())?;
        let _one = self.intake_lock.lock().await;
        if *self.stopping.borrow() {
            return Err(Refusal::new(503, "stopping", "the server is stopping"));
        }
        let _pinned = self.pinned(run_id);
        let mut with_part = None;
        for rank in self.storage.list_ranks(run_id).await.map_err(store_refusal)? {
            if self
                .storage
                .newest_part(run_id, rank)
                .await
                .map_err(store_refusal)?
                .is_some()
            {
                with_part = Some(rank);
                break;
            }
        }
        let rank = with_part.ok_or_else(no_part)?;
        let key = folder_key(run_id, rank).map_err(|_| no_part())?;
        if let Err(error) = self.recall(&key).await {
            crate::say_err!(
                "tensorquill-server: the judge's cross-rank object of {run_id} is not held: the run's status is not read: {}",
                error.message()
            );
            return Err(Refusal::new(
                503,
                "store_unavailable",
                "the store refused the request; the server's log has the cause",
            ));
        }
        let version = self.next_intake_version();
        self.told(&key, Comeback::Same, || {
            if self.watchdog.rank_keys(run_id).is_empty() {
                return;
            }
            locked(&self.intake).entry(run_id.to_string()).or_default().cross_rank = Some((version, object));
        });
        Ok(())
    }

    /// I8: the run's status written before, read at the first status pass that holds the run (`intake_loaded`, at a
    /// start as when the run comes back), gives the intake its cross-rank object. (Until lane 2S's third round
    /// `restore_watchdog` also called this with the status it had read: the same status, read once more here.)
    pub(super) fn seed_intake(&self, run_id: &str, status: Option<&Value>) {
        let cross_rank = status.and_then(cross_rank_of_status);
        let version = cross_rank.as_ref().map(|_| self.next_intake_version());
        locked(&self.intake)
            .entry(run_id.to_string())
            .or_insert_with(|| IntakeRun {
                cross_rank: version.zip(cross_rank),
                looked: HashSet::new(),
            });
    }

    /// Before a status pass, with the intake on: whether the run's status written before has been taken up
    /// (read once when it was not, as at a start or when the run came back; a read that fails is logged and
    /// tried at the next pass, and the run's status is not written meanwhile, so it does not lose the
    /// cross-rank object it holds), and each rank the watchdog holds whose report was not looked for yet has
    /// its stored `incidents.json` taken (`load_stored_report`), 32 ranks at a time.
    pub(super) async fn intake_loaded(&self, run_id: &str) -> bool {
        if !locked(&self.intake).contains_key(run_id) {
            match self.storage.read_status(run_id).await {
                Ok(status) => self.seed_intake(run_id, status.as_ref()),
                Err(error) => {
                    crate::say_err!(
                        "tensorquill-server: cannot read the status of {run_id} to take up the judge's cross-rank object: {error}"
                    );
                    return false;
                }
            }
        }
        let keys: Vec<Key> = {
            let intake = locked(&self.intake);
            let looked = intake.get(run_id).map(|run| &run.looked);
            self.watchdog
                .rank_keys(run_id)
                .into_iter()
                .filter(|key| looked.is_none_or(|looked| !looked.contains(&key.1)))
                .collect()
        };
        if keys.is_empty() {
            return true;
        }
        let results: Vec<_> = futures::stream::iter(keys)
            .map(|key| async move { (self.load_stored_report(&key).await, key) })
            .buffer_unordered(RESTORE_CONCURRENCY)
            .collect()
            .await;
        let mut intake = locked(&self.intake);
        for (result, key) in results {
            match result {
                Ok(()) => {
                    if let Some(run) = intake.get_mut(&key.0) {
                        run.looked.insert(key.1);
                    }
                }
                Err(error) => crate::say_err!(
                    "tensorquill-server: the stored report of {} rank {} is read at the next pass: {error}",
                    key.0,
                    key.1
                ),
            }
        }
        true
    }

    /// I8: the rank's stored `incidents.json` held for the run state when it has none, if it is a report (the
    /// keys the intake checks), of the attempt of the rank's newest part, and stops at that part's last step
    /// (not before it, and, since I5b refuses a report ahead of the store, not after it either). The newest part is then what the server knows is stored for the rank, unless a part was stored
    /// since this server started. That is all this "current" looks at: unlike `read_server_report` in
    /// `evidence.py`, it does not ask that the report's `checked` cover the server's kinds or that its
    /// `thresholds` be this version's.
    async fn load_stored_report(&self, key: &Key) -> Result<(), crate::storage::Error> {
        if locked(&self.reports).contains_key(key) {
            return Ok(());
        }
        let Some(text) = self.storage.read_incidents_text(&key.0, key.1).await? else {
            return Ok(());
        };
        let Ok(facts) = read_report(&text, &key.0, key.1) else {
            return Ok(());
        };
        drop(text);
        let Some(parts) = self.storage.newest_part(&key.0, key.1).await? else {
            return Ok(());
        };
        let newest = parts.newest;
        let report = RankReport::of_names(facts.attempt, facts.last_step, facts.kinds, facts.checks);
        // Current: of the newest part's attempt and stopping at its last step, no earlier (behind) and no later
        // (ahead of the store, I5b).
        if reported(&report) != newest {
            return Ok(());
        }
        // Under the teller's lock, so a pass that lets the run go is before or after this, never between.
        let _telling = self.telling.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.watchdog.holds(key) {
            locked(&self.stored).entry(key.clone()).or_insert(Stored {
                newest,
                behind_since: None,
            });
            locked(&self.reports).entry(key.clone()).or_insert(report);
        }
        Ok(())
    }

    /// The run's cross-rank object from the judge, written into `status` in the shapes a status carries them:
    /// `ranks_compared` always, `replica` and `duplicate_batches` when they are objects (omitted when null, as
    /// a status of a server with `--no-detect` omits them), and the status's `incidents` again when
    /// `duplicate_batches` is one; `replica_version` is the object's version, for the status's signature. False
    /// when the intake holds none for the run.
    pub(super) fn cross_rank_into(&self, run_id: &str, status: &mut Value) -> bool {
        if !self.config.judge_intake {
            return false;
        }
        let intake = locked(&self.intake);
        let Some((version, object)) = intake.get(run_id).and_then(|run| run.cross_rank.as_ref()) else {
            return false;
        };
        if object["replica"].is_object() {
            status["replica"] = object["replica"].clone();
        }
        status["replica_version"] = json!(version);
        status["ranks_compared"] = object["ranks_compared"].clone();
        if object["duplicate_batches"].is_object() {
            status["duplicate_batches"] = object["duplicate_batches"].clone();
            status["incidents"] = json!(crate::watchdog::incidents(status));
        }
        true
    }
}

impl JudgeIntake for Ingest {
    fn put_report<'a>(&'a self, run_id: &'a str, rank: i32, report: Vec<u8>) -> BoxFuture<'a, Result<(), Refusal>> {
        Box::pin(self.take_report(run_id, rank, report))
    }

    fn put_cross_rank<'a>(&'a self, run_id: &'a str, object: Value) -> BoxFuture<'a, Result<(), Refusal>> {
        Box::pin(self.take_cross_rank(run_id, object))
    }
}
