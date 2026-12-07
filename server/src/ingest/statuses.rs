//! The watchdog's statuses as ingest writes them: every run's status as the server sees it now with its cross-rank data
//! ([`Ingest::watchdog_statuses`]), the runs a stopped server left unfinished taken up again at a start
//! ([`Ingest::restore_watchdog`]), each changed status written to the store ([`Ingest::write_watchdog`], rewritten when
//! older than `status_refresh`, [`status_refresh_due`]) by a timed task ([`Ingest::spawn_watchdog`]), and the last
//! write before the server stops ([`Ingest::write_watchdog_stopped`]). It may use the parent's types and methods, the
//! memory of the runs let go of ([`let_go`](super::let_go)) and the watchdog's.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;

#[cfg(test)]
use super::injected;
use super::{behind, reported, Ingest, Remembered, RESTORE_CONCURRENCY};
use crate::lock::locked;
use crate::watchdog::{RankReport, DEFAULT_WATCHDOG_INTERVAL};

impl Ingest {
    /// The progress status of every run, as the server sees it now.
    pub fn watchdog_statuses(&self) -> std::collections::BTreeMap<String, serde_json::Value> {
        let mut statuses = self.with_data(self.watchdog.statuses(Instant::now(), true));
        for status in statuses.values_mut() {
            if let Some(status) = status.as_object_mut() {
                status.remove("replica_version");
            }
        }
        statuses
    }

    /// Adds each run's cross-rank data to its status: the judge's cross-rank object when the intake holds one
    /// (`cross_rank_into`), and otherwise `ranks_compared` as an empty list (no rank's batch hashes were
    /// compared) and no `replica` or `duplicate_batches`.
    fn with_data(&self, mut statuses: BTreeMap<String, serde_json::Value>) -> BTreeMap<String, serde_json::Value> {
        for (run_id, status) in statuses.iter_mut() {
            if !self.cross_rank_into(run_id, status) {
                status["ranks_compared"] = serde_json::json!([]);
            }
        }
        statuses
    }

    /// Takes up the watching of every run a stopped server left unfinished, from the
    /// `watchdog.json` it wrote last, before this server serves any stream (see `watchdog`
    /// for what is carried and the rules). One listing of `runs/` and one small read per run,
    /// 32 at a time; finished and abandoned runs are left as they are. A run whose status
    /// cannot be used is logged and watched afresh when its ranks connect. Returns the number
    /// of runs taken up; an error means the store could not be listed.
    pub async fn restore_watchdog(&self) -> Result<usize, crate::storage::Error> {
        let runs = self.storage.list_runs().await?;
        let documents: Vec<_> = futures::stream::iter(runs)
            .map(|run_id| async move {
                let status = self.storage.read_status(&run_id).await;
                (run_id, status)
            })
            .buffer_unordered(RESTORE_CONCURRENCY)
            .collect()
            .await;
        let now = Instant::now();
        let mut restored = 0;
        let mut taken_up = Vec::new();
        let mut settled = Vec::new();
        for (run_id, status) in documents {
            if let Ok(Some(_)) = &status {
                // Its status is on the store: a folder's rows or look recall it once forgotten.
                locked(&self.statused).insert(run_id.clone());
            }
            match status {
                Ok(Some(status)) => match self.watchdog.restore(&run_id, &status, now) {
                    Ok(true) => {
                        restored += 1;
                        taken_up.extend(self.watchdog.rank_keys(&run_id));
                    }
                    Ok(false) => {
                        // A settled run is let go of from the start: a folder's rows read again before any
                        // look at it (an offset object behind what is stored) change nothing.
                        if let Some(remembered) = Remembered::of(&status) {
                            settled.push((
                                status["written_at_ms"].as_i64().unwrap_or(0),
                                run_id.clone(),
                                remembered,
                            ));
                        }
                    }
                    Err(reason) => {
                        crate::say_err!("tensorquill-server: not resuming the watchdog of {run_id}: {reason}")
                    }
                },
                Ok(None) => {}
                Err(error) => {
                    crate::say_err!("tensorquill-server: cannot read the watchdog status of {run_id}: {error}")
                }
            }
        }
        // The newest last, so that past `let_go_runs` the oldest are the ones forgotten.
        settled.sort_by_key(|(written_at, _, _)| *written_at);
        {
            let mut let_go = locked(&self.let_go);
            for (_, run_id, remembered) in settled {
                let_go.insert(run_id, Some(remembered));
            }
        }
        // Each rank taken up gets its order of attempts from the store's `attempts.json`, one small
        // read per rank (contract 1): a claim the store kept after the status was last written owns
        // the rank from now. A rank with no such file (a store written before it), or whose file
        // cannot be read now, reads its order at its first heartbeat or batch.
        let read: Vec<_> = futures::stream::iter(taken_up)
            .map(|key| async move { (self.storage.read_attempts(&key.0, key.1).await, key) })
            .buffer_unordered(RESTORE_CONCURRENCY)
            .collect()
            .await;
        for (result, key) in read {
            match result {
                Ok(Some(order)) => self.watchdog.load_order(&key, order, now),
                Ok(None) => {}
                Err(error) => crate::say_err!(
                    "tensorquill-server: the attempt order of {} rank {} is read later: {error}",
                    key.0,
                    key.1
                ),
            }
        }
        Ok(restored)
    }

    /// Writes `runs/<run_id>/watchdog.json` for each run whose status changed since it was last
    /// written: its summary, a rank's state, stream or last step, its counts of rows dropped, batches
    /// refused, rows not newer and steps confirmed late (the last three since wave AF; until then a
    /// status that only gained one of them waited for the periodic write), the ranks missing or compared. The
    /// clock fields change every time, so they do not count. An unchanged status is still
    /// written again once `status_refresh` has passed, unless the run finished: a reader has
    /// only this file to tell that the server is still watching a run in which nothing moves.
    pub async fn write_watchdog(&self) {
        if self.config.judge_intake {
            for run_id in self.watchdog.run_ids() {
                self.intake_loaded(&run_id).await;
            }
        }
        // A run is let go of only as its status was written (round 6 of lane FR-4): of a run settled now whose
        // buffers are all idle once its status is made, what of it was written is handed to the letting go,
        // which lets go of it only if it is still so (`Watchdog::evict_many`). Its buffers are looked at after
        // the status is made and before its data is added (`with_data`): a part stored before that look is in
        // what is written, and one stored after it needs rows told after the status was made, which change it.
        let statuses = self.watchdog.statuses(Instant::now(), true);
        let idle = self.idle_runs(&statuses);
        let written = self.write_statuses(self.with_data(statuses), &idle).await;
        self.evict_settled(Some(&written));
    }

    /// The last write before the server stops. A finished run keeps its verdict, which does not
    /// depend on the server; every other run's status says the server stopped.
    pub async fn write_watchdog_stopped(&self) {
        self.write_watchdog().await;
        let now = Instant::now();
        // Both views from one look at the ranks (round 7 of lane FR-4): until then two looks were taken, the live
        // statuses indexed by the stopped ones' keys, and a run whose first rank came between them (a heartbeat,
        // a stream's opening, a folder's look) panicked the last write ("no entry found for key"), the server
        // exiting 101 at its stop with no status written stopped. A rank taken after the look is in neither.
        let (live, stopped) = self.watchdog.statuses_live_and_stopped(now);
        #[cfg(test)]
        if let Some(run) = injected::run_between_views(self as *const Self as usize) {
            self.watchdog.stream_opened(&(run, 0), now);
        }
        let mut stopped = self.with_data(stopped);
        stopped.retain(|run_id, _| live.get(run_id).is_none_or(|status| status["summary"] != "finished"));
        self.write_statuses(stopped, &std::collections::HashSet::new()).await;
    }

    /// Writes each status that changed (`write_watchdog`). Returns, for the runs of `idle` whose status is now
    /// on the store as given (written, or unchanged since it was), what of it the watchdog made
    /// ([`crate::watchdog::status_key`]): what letting the run go is decided against.
    async fn write_statuses(
        &self,
        statuses: std::collections::BTreeMap<String, serde_json::Value>,
        idle: &std::collections::HashSet<String>,
    ) -> HashMap<String, String> {
        let mut as_written = HashMap::new();
        let now = Instant::now();
        // The reports first and the parts stored after: a part stored in between can only make a
        // report read behind, never current.
        let all_reports = locked(&self.reports).clone();
        let stored = locked(&self.stored).clone();
        for (run_id, mut status) in statuses {
            // With the judge's intake, a run whose cross-rank object written before has not been taken up (its status
            // could not be read) is not written: the file would lose that object (lane Z3's rule, kept for the judge's).
            if self.config.judge_intake && !locked(&self.intake).contains_key(&run_id) {
                continue;
            }
            // The comparison's version is for the signature below, not for readers.
            let replica_version = status
                .as_object_mut()
                .and_then(|status| status.remove("replica_version"))
                .unwrap_or_default();
            status["refresh_seconds"] = serde_json::json!(self.config.status_refresh.as_secs_f64());
            // A report that stops before the newest part stored for its rank, and has for longer
            // than `report_grace`, is behind: its rank is not judged until it catches up, and its
            // incidents are still listed. Rows still in the buffer are not stored, and do not make a
            // report behind.
            let reports: std::collections::BTreeMap<i32, RankReport> = all_reports
                .iter()
                .filter(|((run, _), _)| *run == run_id)
                .map(|(key, report)| {
                    let behind = stored.get(key).is_some_and(|stored| {
                        behind(reported(report), stored.newest)
                            && stored
                                .behind_since
                                .is_none_or(|since| now.saturating_duration_since(since) >= self.config.report_grace)
                    });
                    (
                        key.1,
                        RankReport {
                            behind,
                            ..report.clone()
                        },
                    )
                })
                .collect();
            status["run_state"] = crate::watchdog::run_state_with_intake(&status, &reports, self.config.judge_intake);
            let watched = crate::watchdog::status_key(&status);
            let signature = serde_json::json!({
                "watched": watched,
                "duplicates": status["duplicate_batches"],
                "compared": status["ranks_compared"],
                "replica": replica_version,
                "run_state": status["run_state"],
            })
            .to_string();
            let fresh = locked(&self.written).get(&run_id).is_some_and(|(written, at)| {
                *written == signature
                    && (status["summary"] == "finished"
                        || status["abandoned"] == true
                        || !status_refresh_due(now.saturating_duration_since(*at), self.config.status_refresh))
            });
            if fresh {
                self.note_settled(&run_id, &status, now);
                if idle.contains(&run_id) {
                    as_written.insert(run_id, watched);
                }
                continue;
            }
            let started = Instant::now();
            match self.storage.write_status(&run_id, &status).await {
                Ok(()) => {
                    self.note_settled(&run_id, &status, started);
                    if idle.contains(&run_id) {
                        as_written.insert(run_id.clone(), watched);
                    }
                    locked(&self.written).insert(run_id, (signature, started));
                }
                Err(error) => {
                    crate::say_err!("tensorquill-server: cannot write the watchdog status of {run_id}: {error}")
                }
            }
        }
        as_written
    }

    /// Runs `write_watchdog` every `watchdog_interval` until `stop`, which lets a write in
    /// progress finish, so no live status can land after the stopped one. With an interval of
    /// zero no file is written: every `DEFAULT_WATCHDOG_INTERVAL` the runs settled in memory are
    /// let go of (`evict_settled`), and nothing else.
    pub fn spawn_watchdog(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let ingest = self.clone();
        let mut stopping = self.stopping.subscribe();
        tokio::spawn(async move {
            let period = ingest.config.watchdog_interval;
            let mut ticker = tokio::time::interval(if period.is_zero() {
                DEFAULT_WATCHDOG_INTERVAL
            } else {
                period
            });
            loop {
                tokio::select! {
                    biased;
                    _ = stopping.wait_for(|stop| *stop) => return,
                    _ = ticker.tick() => {}
                }
                if period.is_zero() {
                    let now = Instant::now();
                    for (run_id, status) in ingest.watchdog.statuses(now, true) {
                        ingest.note_settled(&run_id, &status, now);
                    }
                    ingest.evict_settled(None);
                } else {
                    ingest.write_watchdog().await;
                }
            }
        })
    }
}

/// Returns whether a cached watchdog status older than `elapsed` should be rewritten.
///
/// Subtracts a small fraction of `status_refresh` (capped at 500 ms) so sub-second timer and
/// write-latency jitter on discrete watchdog ticks does not defer a 30 s refresh to 40 s.
pub(super) fn status_refresh_due(elapsed: Duration, status_refresh: Duration) -> bool {
    let margin = (status_refresh / 10).min(Duration::from_millis(500));
    elapsed >= status_refresh.saturating_sub(margin)
}
