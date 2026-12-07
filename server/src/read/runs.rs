//! The runs as the store path lists them: `GET /v1/runs`, a run's detail, its ranks and their incidents read from the
//! store alone, and the summaries they are made of, derived from the stored documents as the catalog derives its
//! `runs` row and its counts (`run_summary`, `rank_summary`, `report_summary`, `incident_rows`).
//!
//! It uses the parent's `StoreReader`, the digests of its sibling `digest`, the bodies of `bodies`, and the
//! catalog's read types for the rows it fills.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use futures::{StreamExt, TryStreamExt};

use crate::catalog::read::{
    FirstIncident, RankIncident, RankSummary, RanksPage, ReportSummary, RunDetail, RunSummary, RunsCursor,
};
use crate::storage::{name_seqs, name_steps, SCALARS_PREFIX};
use crate::watchdog::MAX_RANKS;

use super::bodies::run_json;
use super::digest::DIGESTS_AT_ONCE;
use super::error::ReadError;
use super::json::Json;
use super::query::possible_run_id;
use super::seams::{Page, RunsQuery};
use super::{StoreReader, FAN_OUT, LISTED_RANKS};

/// Each rank's entry of a status's `ranks`, by rank.
fn status_ranks(status: Option<&Json>) -> BTreeMap<i32, &Json> {
    status
        .and_then(|status| status.get("ranks"))
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|entry| Some((i32::try_from(strict_integer(entry.get("rank")?)?).ok()?, entry)))
        .collect()
}

fn string_of(document: Option<&Json>, key: &str) -> Option<String> {
    document?.get(key)?.as_str().map(str::to_string)
}

/// An integer the document holds as an integer: a number written with a fraction or an exponent (`9.0`,
/// `1E5`) is none, as the catalog reads it (`serde_json`'s `as_i64`).
pub(super) fn integer_of(document: Option<&Json>, key: &str) -> Option<i64> {
    strict_integer(document?.get(key)?)
}

fn strict_integer(value: &Json) -> Option<i64> {
    match value {
        Json::Int(value) => Some(*value),
        Json::UInt(value) => i64::try_from(*value).ok(),
        _ => None,
    }
}

/// The catalog's `as_text`: a string as it is, anything else but null as JSON text.
fn text_of(document: Option<&Json>, key: &str) -> Option<String> {
    match document?.get(key)? {
        Json::Null => None,
        Json::Str(text) => Some(text.clone()),
        other => Some(other.text()),
    }
}

/// A report's incidents as the catalog keeps them: the first entry of each kind, in the report's order.
fn incident_rows(rank: i32, report: &Json) -> Vec<RankIncident> {
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    for entry in report.get("incidents").and_then(Json::as_array).unwrap_or(&[]) {
        let Some(kind) = entry.get("kind").and_then(Json::as_str) else {
            continue;
        };
        if !seen.insert(kind.to_string()) {
            continue;
        }
        rows.push(RankIncident {
            rank,
            kind: kind.to_string(),
            class: string_of(Some(entry), "class"),
            step: integer_of(Some(entry), "step"),
            entry_json: entry.text(),
        });
    }
    rows
}

fn incident_order(incident: &RankIncident) -> (bool, i64, i32, String) {
    (
        incident.step.is_none(),
        incident.step.unwrap_or(0),
        incident.rank,
        incident.kind.clone(),
    )
}

fn report_summary(report: &Json, rank: i32) -> ReportSummary {
    ReportSummary {
        attempt: integer_of(Some(report), "attempt"),
        last_step: integer_of(Some(report), "last_step"),
        steps: integer_of(Some(report), "steps"),
        rebuilds: integer_of(Some(report), "rebuilds"),
        written_ms: None,
        incidents: incident_rows(rank, report).len() as u64,
    }
}

fn rank_summary(rank: i32, entry: Option<&Json>, report: Option<&Json>) -> RankSummary {
    RankSummary {
        rank,
        state: string_of(entry, "state"),
        severity: string_of(entry, "severity"),
        owner_attempt: integer_of(entry, "attempt"),
        last_step: integer_of(entry, "last_step"),
        end_state: text_of(entry, "end_state"),
        host: string_of(entry, "host"),
        report: report.map(|report| report_summary(report, rank)),
    }
}

/// A run's summary from its stored documents, as the catalog derives its `runs` row and its counts.
fn run_summary(
    run_id: &str,
    manifest: Option<&Json>,
    status: Option<&Json>,
    ranks: usize,
    reports: &[(i32, Json)],
) -> RunSummary {
    let mut incidents_by_class: BTreeMap<String, u64> = BTreeMap::new();
    let mut kind_checks: BTreeMap<String, u64> = BTreeMap::new();
    let mut first: Option<RankIncident> = None;
    for (rank, report) in reports {
        for incident in incident_rows(*rank, report) {
            *incidents_by_class
                .entry(incident.class.clone().unwrap_or_default())
                .or_default() += 1;
            if first
                .as_ref()
                .is_none_or(|known| incident_order(&incident) < incident_order(known))
            {
                first = Some(incident);
            }
        }
        if let Some(Json::Obj(checks)) = report.get("kind_checks") {
            for (_, check) in checks {
                *kind_checks
                    .entry(string_of(Some(check), "value").unwrap_or_default())
                    .or_default() += 1;
            }
        }
    }
    RunSummary {
        run_id: run_id.to_string(),
        project: string_of(manifest, "project"),
        name: string_of(manifest, "name"),
        state: string_of(status, "summary"),
        last_step: status_ranks(status)
            .values()
            .filter_map(|entry| integer_of(Some(entry), "last_step"))
            .max(),
        ranks: ranks as u64,
        status_written_ms: integer_of(status, "written_at_ms"),
        incidents_by_class,
        first_incident: first.map(|first| FirstIncident {
            rank: first.rank,
            entry_json: first.entry_json,
        }),
        kind_checks,
    }
}

/// A run as a listing reads it: its ID, its status and its manifest's digests.
type ListedRun = (String, Option<Json>, Option<Json>);

/// The runs a listing read, those the store refused to give left out (each cause logged), as the catalog
/// leaves out a run its build could not read; the store's error when it refused every one, so that a store
/// that holds runs and gives none of them is not read as a store with none.
fn left_out_if_refused<T>(read: Vec<Result<T, ReadError>>) -> Result<Vec<T>, ReadError> {
    let mut kept = Vec::with_capacity(read.len());
    let mut first: Option<ReadError> = None;
    for one in read {
        match one {
            Ok(one) => kept.push(one),
            Err(error) if error.code == "store_unavailable" => {
                crate::say_err!("tensorquill-server: the read API leaves a run out of a listing: {error}");
                first.get_or_insert(error);
            }
            Err(error) => return Err(error),
        }
    }
    match first {
        Some(error) if kept.is_empty() => Err(error),
        _ => Ok(kept),
    }
}

/// A run's place in the listing: newest status first, a run with no status after every run with one, then
/// by run ID. Compared as it is, with no arithmetic on the stored or given time.
pub(super) fn listing_key(written: Option<i64>, run_id: &str) -> (bool, Reverse<i64>, String) {
    (written.is_none(), Reverse(written.unwrap_or(0)), run_id.to_string())
}

impl StoreReader {
    /// The run IDs under `runs/`: one delimited listing.
    pub async fn run_ids(&self) -> Result<Vec<String>, ReadError> {
        let listing = self.list_dir(&self.runs_dir()).await?;
        Ok(listing
            .common_prefixes
            .iter()
            .filter_map(|prefix| prefix.filename().map(String::from))
            .filter(|run_id| possible_run_id(run_id))
            .collect())
    }

    /// Whether the store holds anything under `runs/<run_id>/`, and the ranks its folders name.
    pub async fn run_folders(&self, run_id: &str) -> Result<Option<BTreeSet<i32>>, ReadError> {
        if !possible_run_id(run_id) {
            return Ok(None);
        }
        let listing = self.list_dir(&self.run_dir(run_id)).await?;
        if listing.objects.is_empty() && listing.common_prefixes.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            listing
                .common_prefixes
                .iter()
                .filter_map(|prefix| prefix.filename()?.strip_prefix("rank=")?.parse::<i32>().ok())
                .filter(|rank| (0..MAX_RANKS).contains(rank))
                .collect(),
        ))
    }

    /// A run's ranks, as the catalog counts them (its `ranks`, `reports` and `files`): those its status
    /// lists, and those whose folder holds an `incidents.json`, a part or a `scalars-*` object. A folder
    /// holding only `attempts.json` (or nothing the catalog keeps) is not a rank of the run.
    async fn ranks_of(&self, run_id: &str, status: Option<&Json>) -> Result<Option<BTreeSet<i32>>, ReadError> {
        let Some(folders) = self.run_folders(run_id).await? else {
            return Ok(None);
        };
        let listed = status_ranks(status);
        let mut ranks: BTreeSet<i32> = listed.keys().copied().collect();
        let unlisted: Vec<i32> = folders.into_iter().filter(|rank| !listed.contains_key(rank)).collect();
        let held: Vec<(i32, bool)> = futures::stream::iter(unlisted)
            .map(|rank| async move {
                let dir = self.rank_dir(run_id, rank);
                let objects = self.list_all(&dir).await?;
                let files = objects.iter().any(|object| {
                    let name = object.location.filename().unwrap_or_default();
                    (name.starts_with("part-") && name_steps(&object.location).is_some())
                        || (name.starts_with(SCALARS_PREFIX) && name_seqs(&object.location).is_some())
                });
                let report = objects.iter().any(|object| {
                    let depth = object.location.prefix_match(&dir).map_or(0, |below| below.count());
                    depth == 1 && object.location.filename() == Some("incidents.json")
                });
                // A report counts the rank only when it reads, as the catalog keeps only a report it
                // could read.
                let kept = files || (report && self.rank_report(run_id, rank).await?.is_some());
                Ok::<_, ReadError>((rank, kept))
            })
            .buffered(FAN_OUT)
            .try_collect()
            .await?;
        ranks.extend(held.into_iter().filter(|(_, kept)| *kept).map(|(rank, _)| rank));
        Ok(Some(ranks))
    }

    /// Whether `rank` is one of the run's (a folder, or an entry of its status).
    pub async fn has_rank(&self, run_id: &str, rank: i32) -> Result<bool, ReadError> {
        let listing = self.list_dir(&self.rank_dir(run_id, rank)).await?;
        if !listing.objects.is_empty() || !listing.common_prefixes.is_empty() {
            return Ok(true);
        }
        Ok(status_ranks(self.status(run_id).await?.as_ref()).contains_key(&rank))
    }

    /// Every rank's report of a run, for the ranks given.
    async fn reports(&self, run_id: &str, ranks: impl IntoIterator<Item = i32>) -> Result<Vec<(i32, Json)>, ReadError> {
        let found: Vec<(i32, Option<Json>)> = futures::stream::iter(ranks)
            .map(|rank| async move { self.rank_report(run_id, rank).await.map(|report| (rank, report)) })
            .buffered(DIGESTS_AT_ONCE)
            .try_collect()
            .await?;
        Ok(found
            .into_iter()
            .filter_map(|(rank, report)| Some((rank, report?)))
            .collect())
    }

    /// `GET /v1/runs` from the store: one delimited listing of `runs/` and every run's `watchdog.json`
    /// (its `run.json` when it has no status or a project is asked for); then, for the page's runs, a
    /// delimited listing of the run's folder and each rank's `incidents.json`. Every run folder is listed,
    /// as the catalog lists every run it holds an object of.
    pub async fn runs_page(&self, query: &RunsQuery) -> Result<Page, ReadError> {
        let after = query.cursor()?;
        let ids = self.run_ids().await?;
        // A run whose documents the store refuses to give is left out (its cause in the log), as the
        // catalog leaves out a run its build could not read; a store that refuses every run is the
        // store's failure.
        let read: Vec<Result<ListedRun, ReadError>> = futures::stream::iter(ids)
            .map(|run_id| async move {
                let status = self.status(&run_id).await?;
                let manifest = if status.is_none() || query.project.is_some() {
                    self.manifest_digest(&run_id).await?
                } else {
                    None
                };
                Ok::<_, ReadError>((run_id, status, manifest))
            })
            .buffer_unordered(DIGESTS_AT_ONCE)
            .collect()
            .await;
        let mut runs = left_out_if_refused(read)?;
        // Every run folder is a run, with or without its run.json and watchdog.json, as the catalog lists
        // it (a build or an event of the run makes its row).
        runs.retain(|(_, status, manifest)| {
            query
                .state
                .as_deref()
                .is_none_or(|wanted| string_of(status.as_ref(), "summary").as_deref() == Some(wanted))
                && query
                    .project
                    .as_deref()
                    .is_none_or(|wanted| string_of(manifest.as_ref(), "project").as_deref() == Some(wanted))
        });
        let key = |(run_id, status, _): &(String, Option<Json>, Option<Json>)| {
            listing_key(integer_of(status.as_ref(), "written_at_ms"), run_id)
        };
        runs.sort_by_cached_key(key);
        if let Some(after) = &after {
            let after = listing_key(after.status_written_ms, &after.run_id);
            runs.retain(|run| key(run) > after);
        }
        let more = runs.len() > query.limit;
        runs.truncate(query.limit);
        let next_page_token = match (more, runs.last()) {
            (true, Some((run_id, status, _))) => Some(query.token(&RunsCursor {
                status_written_ms: integer_of(status.as_ref(), "written_at_ms"),
                run_id: run_id.clone(),
            })),
            _ => None,
        };
        let items: Vec<Result<Json, ReadError>> = futures::stream::iter(runs)
            .map(|(run_id, status, manifest)| async move {
                let manifest = match manifest {
                    Some(manifest) => Some(manifest),
                    None => self.manifest_digest(&run_id).await?,
                };
                let ranks = self.ranks_of(&run_id, status.as_ref()).await?.unwrap_or_default();
                let reports = self.reports(&run_id, ranks.iter().copied()).await?;
                Ok::<_, ReadError>(run_json(&run_summary(
                    &run_id,
                    manifest.as_ref(),
                    status.as_ref(),
                    ranks.len(),
                    &reports,
                )))
            })
            .buffered(DIGESTS_AT_ONCE)
            .collect()
            .await;
        Ok(Page {
            items: left_out_if_refused(items)?,
            next_page_token,
        })
    }

    /// `GET /v1/runs/{run_id}` from the store; none for a run the store does not hold.
    pub async fn run_detail(&self, run_id: &str) -> Result<Option<RunDetail>, ReadError> {
        let status = self.status(run_id).await?;
        let Some(ranks) = self.ranks_of(run_id, status.as_ref()).await? else {
            return Ok(None);
        };
        let manifest = self.manifest(run_id).await?;
        let reports = self.reports(run_id, ranks.iter().copied()).await?;
        let entries = status_ranks(status.as_ref());
        let by_rank: BTreeMap<i32, &Json> = reports.iter().map(|(rank, report)| (*rank, report)).collect();
        let listed: Vec<RankSummary> = ranks
            .iter()
            .take(LISTED_RANKS)
            .map(|rank| rank_summary(*rank, entries.get(rank).copied(), by_rank.get(rank).copied()))
            .collect();
        let omitted = ranks.len().saturating_sub(listed.len());
        Ok(Some(RunDetail {
            summary: run_summary(run_id, manifest.as_ref(), status.as_ref(), ranks.len(), &reports),
            run_id_source: string_of(manifest.as_ref(), "run_id_source"),
            world_size: integer_of(status.as_ref(), "world_size")
                .or_else(|| integer_of(manifest.as_ref(), "world_size")),
            manifest_json: manifest.as_ref().map(Json::text),
            ranks: listed,
            ranks_omitted: (omitted > 0).then_some(omitted as u64),
        }))
    }

    /// `GET /v1/runs/{run_id}/ranks` from the store; none for a run the store does not hold.
    pub async fn ranks_page(
        &self,
        run_id: &str,
        limit: usize,
        after: Option<i32>,
    ) -> Result<Option<RanksPage>, ReadError> {
        let status = self.status(run_id).await?;
        let Some(ranks) = self.ranks_of(run_id, status.as_ref()).await? else {
            return Ok(None);
        };
        let entries = status_ranks(status.as_ref());
        let mut left: Vec<i32> = ranks
            .into_iter()
            .filter(|rank| after.is_none_or(|after| *rank > after))
            .collect();
        let more = left.len() > limit;
        left.truncate(limit);
        let reports = self.reports(run_id, left.iter().copied()).await?;
        let by_rank: BTreeMap<i32, &Json> = reports.iter().map(|(rank, report)| (*rank, report)).collect();
        let summaries: Vec<RankSummary> = left
            .iter()
            .map(|rank| rank_summary(*rank, entries.get(rank).copied(), by_rank.get(rank).copied()))
            .collect();
        let next = if more { left.last().copied() } else { None };
        Ok(Some(RanksPage { ranks: summaries, next }))
    }

    /// `GET .../incidents` from the store; none for a run the store does not hold.
    pub async fn rank_incidents(&self, run_id: &str) -> Result<Option<Vec<RankIncident>>, ReadError> {
        let status = self.status(run_id).await?;
        let Some(ranks) = self.ranks_of(run_id, status.as_ref()).await? else {
            return Ok(None);
        };
        let mut incidents: Vec<RankIncident> = self
            .reports(run_id, ranks)
            .await?
            .iter()
            .flat_map(|(rank, report)| incident_rows(*rank, report))
            .collect();
        incidents.sort_by_key(|incident| {
            (
                incident.rank,
                incident.step.is_none(),
                incident.step.unwrap_or(0),
                incident.kind.clone(),
            )
        });
        Ok(Some(incidents))
    }
}
