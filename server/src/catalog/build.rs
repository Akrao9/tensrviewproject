//! Builds and resyncs (`WAVE_AN_CONTRACT.md` section 1.5): what is read from the store to bring the
//! catalog level with it. These are tasks on the server's runtime; what they read goes to the catalog's
//! one writer thread as messages, so the writer goes on taking events while a build reads.
//!
//! A build reads `store.json` (the ID the file is named by, read before the catalog opens), lists `runs/`
//! with a delimiter, and for each run reads `watchdog.json` and `run.json`, lists the run's folder with a
//! delimiter for its ranks, and for each rank reads `attempts.json` and `incidents.json` and lists the
//! rank's folder once for its files. It reads no part: a file learned from a listing has its size and
//! the steps or `seq` its name gives, and no row count or layout. Runs are read newest status first.
//! A resync of some runs reads the same objects for those runs only.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::mpsc;

use super::events::{now_ms, Message, Shared};
use crate::storage::{AttemptOrder, RankObject, Storage};

/// One rank as read from the store.
#[derive(Debug)]
pub(crate) struct RankSnapshot {
    pub rank: i32,
    pub attempts: Option<AttemptOrder>,
    pub report: Option<Value>,
    pub objects: Vec<RankObject>,
}

/// One run as read from the store. A snapshot is ordered against live events by numbers from the same
/// counter (`Shared::next_seq`): `status_seq` is taken before its status was read and `read_seq` before
/// its other objects were. An event whose number is lower was offered after its put had returned, so
/// before the read began, and the read saw that put or a later one; an event whose number is higher may
/// hold a put the read did not see, and wins. `read_ms` is the wall time of the read, kept only as data.
#[derive(Debug)]
pub(crate) struct RunSnapshot {
    pub run_id: String,
    pub status_seq: u64,
    pub read_seq: u64,
    pub read_ms: i64,
    pub manifest: Option<Value>,
    pub status: Option<Value>,
    pub ranks: Vec<RankSnapshot>,
    /// The drop count when the sweep began: applying this run clears its drops numbered up to here.
    pub drops_through: u64,
}

/// Which runs a sweep reads.
#[derive(Debug)]
pub(crate) enum Sweep {
    /// Every run under `runs/`: a build.
    All,
    /// These runs: the resync of runs whose messages were not applied.
    Runs(Vec<String>),
}

/// Reads the runs `plan` names and sends each to the writer, then `Done`. A failed listing or read is
/// sent as `Failed`, and those runs are tried again at the writer's next tick.
pub(crate) async fn sweep(storage: Storage, sender: mpsc::Sender<Message>, shared: Arc<Shared>, plan: Sweep) {
    let drops_through = shared.drops.load(Ordering::Acquire);
    let full = !matches!(plan, Sweep::Runs(_));
    let runs = match plan {
        Sweep::Runs(runs) => runs,
        Sweep::All => match storage.list_runs().await {
            Ok(runs) => runs,
            Err(error) => {
                let _ = sender
                    .send(Message::Failed {
                        runs: None,
                        error: format!("cannot list the store's runs: {error}"),
                    })
                    .await;
                let _ = sender
                    .send(Message::Done {
                        full: false,
                        drops_through,
                    })
                    .await;
                return;
            }
        },
    };
    let mut statuses: Vec<(String, Option<Value>, u64)> = Vec::with_capacity(runs.len());
    let mut failed: Vec<String> = Vec::new();
    for run in runs {
        let status_seq = shared.next_seq();
        match storage.read_status(&run).await {
            Ok(status) => statuses.push((run, status, status_seq)),
            Err(error) => {
                eprintln!("tensorquill-server: the catalog cannot read the status of {run}: {error}");
                failed.push(run);
            }
        }
    }
    // Newest status first, then by run ID; a run with no status last.
    statuses.sort_by(|(a, a_status, _), (b, b_status, _)| {
        let written = |status: &Option<Value>| status.as_ref().and_then(|status| status["written_at_ms"].as_i64());
        (written(b_status), a).cmp(&(written(a_status), b))
    });
    if sender
        .send(Message::Listed(
            statuses.iter().map(|(run, _, _)| run.clone()).collect(),
        ))
        .await
        .is_err()
    {
        return;
    }
    for (run, status, status_seq) in statuses {
        match read_run(&storage, &shared, &run, status, status_seq, drops_through).await {
            Ok(snapshot) => {
                if sender.send(Message::Run(Box::new(snapshot))).await.is_err() {
                    return;
                }
            }
            Err(error) => {
                eprintln!("tensorquill-server: the catalog cannot read {run} from the store: {error}");
                failed.push(run);
            }
        }
    }
    if !failed.is_empty() {
        let _ = sender
            .send(Message::Failed {
                runs: Some(failed),
                error: "some runs could not be read".to_string(),
            })
            .await;
    }
    let _ = sender.send(Message::Done { full, drops_through }).await;
}

/// One run's objects, its status already read.
async fn read_run(
    storage: &Storage,
    shared: &Shared,
    run_id: &str,
    status: Option<Value>,
    status_seq: u64,
    drops_through: u64,
) -> Result<RunSnapshot, crate::storage::Error> {
    let read_seq = shared.next_seq();
    let read_ms = now_ms();
    let manifest = storage.read_manifest(run_id).await?;
    let mut ranks = Vec::new();
    for rank in storage.list_ranks(run_id).await? {
        ranks.push(RankSnapshot {
            rank,
            attempts: storage.read_attempts(run_id, rank).await?,
            report: storage.read_incidents(run_id, rank).await?,
            objects: storage.rank_objects(run_id, rank).await?,
        });
    }
    Ok(RunSnapshot {
        run_id: run_id.to_string(),
        status_seq,
        read_seq,
        read_ms,
        manifest,
        status,
        ranks,
        drops_through,
    })
}
