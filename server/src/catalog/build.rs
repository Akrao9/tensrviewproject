//! Builds and resyncs (`WAVE_AN_CONTRACT.md` section 1.5): what is read from the store to bring the
//! catalog level with it. These are tasks on the server's runtime; what they read goes to the catalog's
//! one writer thread as messages, so the writer goes on taking events while a build reads.
//!
//! A build reads `store.json` (the ID the file is named by, read before the catalog opens), lists `runs/`
//! with a delimiter, and for each run reads `watchdog.json` and `run.json`, lists the run's folder with a
//! delimiter for its ranks, and for each rank reads `incidents.json` and lists the rank's folder once
//! for its files. It reads no part: a part learned from a listing has the last step its name gives. Runs are read newest status first.
//! A resync of some runs reads the same objects for those runs only.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use tokio::sync::mpsc;

use object_store::ObjectStoreExt;

use crate::read::Json;

use super::events::{now_ms, Message, Shared};
use crate::storage::{RankObject, Storage};

/// Bound on cached `watchdog.json` documents held across runs while `sweep` sorts newest-first.
/// Above this byte budget, `sweep` keeps only `(run_id, written_at_ms)` and re-reads the status when streaming that run.
const SWEEP_STATUS_CACHE_BYTES: usize = 16 * 1024 * 1024;

/// A JSON document as stored, kept once in its own member order (`read::Json`) so the catalog neither
/// double-parses nor holds two DOM trees in memory.
#[derive(Clone, Debug)]
pub(crate) struct Doc {
    pub json: Json,
}

impl Doc {
    /// The document in `bytes`; none when they are not JSON.
    pub(crate) fn parse(bytes: &[u8]) -> Option<Doc> {
        let json = Json::parse(bytes)?;
        Some(Doc { json })
    }

    /// The compact text of the document in its own order.
    pub(crate) fn text(&self) -> String {
        self.json.text()
    }

    /// The compact text, in its own order, of the `at`th entry of the array `key`.
    pub(crate) fn entry_text(&self, key: &str, at: usize) -> Option<String> {
        Some(self.json.get(key)?.as_array()?.get(at)?.text())
    }
}

/// The document at `relative` under the store's root, read whole up to `BODY_CAP`; none when there is
/// none, it exceeds the cap, or it is not JSON.
async fn read_doc(storage: &Storage, relative: &[&str]) -> Result<Option<(Doc, usize)>, crate::storage::Error> {
    let (store, root) = storage.object_store();
    let path = relative.iter().fold(root, |path, part| path.join(*part));
    match store.get(&path).await {
        Ok(response) => {
            if response.meta.size > crate::judge::BODY_CAP as u64 {
                crate::say_err!(
                    "tensorquill-server: the catalog skipped {path} ({} bytes, over {} limit)",
                    response.meta.size,
                    crate::judge::BODY_CAP
                );
                return Ok(None);
            }
            let bytes = response.bytes().await?;
            let len = bytes.len();
            Ok(Doc::parse(&bytes).map(|doc| (doc, len)))
        }
        Err(object_store::Error::NotFound { .. }) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// One rank as read from the store.
#[derive(Debug)]
pub(crate) struct RankSnapshot {
    pub rank: i32,
    pub report: Option<Doc>,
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
    pub manifest: Option<Doc>,
    pub status: Option<Doc>,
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
            // A folder whose name ingest refuses is not a run, on this path as on the store path: one
            // rule, `read::possible_run_id`.
            Ok(runs) => runs
                .into_iter()
                .filter(|run| crate::read::possible_run_id(run))
                .collect(),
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
    struct SweepStatus {
        run: String,
        written: Option<i64>,
        doc: Option<Doc>,
        seq: u64,
        reread: bool,
    }
    let mut statuses: Vec<SweepStatus> = Vec::with_capacity(runs.len());
    let mut cached_bytes: usize = 0;
    let mut failed: Vec<String> = Vec::new();
    for run in runs {
        let status_seq = shared.next_seq();
        match read_doc(&storage, &["runs", &run, "watchdog.json"]).await {
            Ok(Some((doc, len))) => {
                let written = doc.json.get("written_at_ms").and_then(Json::as_exact_i64);
                let (held, reread) = if cached_bytes.saturating_add(len) <= SWEEP_STATUS_CACHE_BYTES {
                    cached_bytes += len;
                    (Some(doc), false)
                } else {
                    (None, true)
                };
                statuses.push(SweepStatus {
                    run,
                    written,
                    doc: held,
                    seq: status_seq,
                    reread,
                });
            }
            Ok(None) => statuses.push(SweepStatus {
                run,
                written: None,
                doc: None,
                seq: status_seq,
                reread: false,
            }),
            Err(error) => {
                crate::say_err!("tensorquill-server: the catalog cannot read the status of {run}: {error}");
                failed.push(run);
            }
        }
    }
    // Newest status first, then by run ID; a run with no status last.
    statuses.sort_by(|a, b| (b.written, &a.run).cmp(&(a.written, &b.run)));
    if sender
        .send(Message::Listed(statuses.iter().map(|s| s.run.clone()).collect()))
        .await
        .is_err()
    {
        return;
    }
    for entry in statuses {
        let (run, mut status_seq) = (entry.run, entry.seq);
        let status = if entry.reread {
            status_seq = shared.next_seq();
            match read_doc(&storage, &["runs", &run, "watchdog.json"]).await {
                Ok(found) => found.map(|(doc, _)| doc),
                Err(error) => {
                    crate::say_err!("tensorquill-server: the catalog cannot read the status of {run}: {error}");
                    failed.push(run);
                    continue;
                }
            }
        } else {
            entry.doc
        };
        match read_run(&storage, &shared, &run, status, status_seq, drops_through).await {
            Ok(snapshot) => {
                if sender.send(Message::Run(Box::new(snapshot))).await.is_err() {
                    return;
                }
            }
            Err(error) => {
                crate::say_err!("tensorquill-server: the catalog cannot read {run} from the store: {error}");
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
    status: Option<Doc>,
    status_seq: u64,
    drops_through: u64,
) -> Result<RunSnapshot, crate::storage::Error> {
    let read_seq = shared.next_seq();
    let read_ms = now_ms();
    let manifest = read_doc(storage, &["runs", run_id, "run.json"])
        .await?
        .map(|(doc, _)| doc);
    let mut ranks = Vec::new();
    for rank in storage.list_ranks(run_id).await? {
        ranks.push(RankSnapshot {
            rank,
            report: read_doc(storage, &["runs", run_id, &format!("rank={rank}"), "incidents.json"])
                .await?
                .map(|(doc, _)| doc),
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
