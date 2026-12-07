//! Listing and reading what a store holds: the runs under `runs/`, a run's ranks, a rank's parts and scalars objects
//! ([`StoredPart`], [`StoredParts`], [`RankObject`], [`ObjectFamily`]) in its attempts' order, one part's rows, and
//! an object by name (a listing of a folder or below it, a HEAD, a GET).
//!
//! It uses `Storage` (its store and root), `object_store`'s listings and gets, parquet's reader for a part's rows,
//! and the attempts' order and name tests of its siblings.

use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStoreExt};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::attempts::{distinct_attempts, AttemptOrder};
use super::names::{attempt_of, is_part, is_scalars, name_min_step, name_seqs, name_steps};
use super::{Error, Storage};

/// One stored part of a rank, as its path says: `attempt=<attempt>/part-<first>-<last>.parquet`.
#[derive(Clone, Debug)]
pub struct StoredPart {
    pub attempt: i64,
    /// The first step in the part; unknown for a part this server did not name.
    pub first_step: Option<i64>,
    pub location: Path,
}

/// A rank's parts as the judge's intake reads them ([`Storage::newest_part`]).
#[derive(Clone, Debug)]
pub struct StoredParts {
    /// `(attempt, last step)` of the newest part: the attempt last in `order` among those with a part.
    pub newest: (i64, i64),
    pub order: AttemptOrder,
    /// Each attempt with a part, and the highest last step its parts' names give.
    pub last_steps: std::collections::BTreeMap<i64, i64>,
}

/// Which family a stored object of a rank is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectFamily {
    /// `part-<first>-<last>.parquet`: step rows.
    Part,
    /// `scalars-<first_seq>-<last_seq>.parquet`: scalar-only rows.
    Scalars,
}

impl ObjectFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            ObjectFamily::Part => "part",
            ObjectFamily::Scalars => "scalars",
        }
    }
}

/// One object of a rank as a listing gives it ([`Storage::rank_objects`]).
#[derive(Clone, Debug)]
pub struct RankObject {
    pub location: Path,
    pub attempt: i64,
    pub family: ObjectFamily,
    /// The first and last step (a part) or `seq` (a scalars object) its name gives; none for a name
    /// this server did not give.
    pub range: Option<(i64, i64)>,
}

impl Storage {
    /// The run IDs under `runs/`: one delimiter listing (a request per 1,000 runs on S3), not
    /// a walk of every part.
    pub async fn list_runs(&self) -> Result<Vec<String>, Error> {
        let runs = self.root.clone().join("runs");
        let listing = self.store.list_with_delimiter(Some(&runs)).await?;
        Ok(listing
            .common_prefixes
            .iter()
            .filter_map(|prefix| prefix.filename().map(String::from))
            .collect())
    }

    /// The ranks of a run, from its `rank=<rank>` folders: one delimiter listing of the run's folder,
    /// in numeric order. Read by the catalog's build.
    pub async fn list_ranks(&self, run_id: &str) -> Result<Vec<i32>, Error> {
        let run = self.root.clone().join("runs").join(run_id);
        let listing = self.store.list_with_delimiter(Some(&run)).await?;
        let mut ranks: Vec<i32> = listing
            .common_prefixes
            .iter()
            .filter_map(|prefix| prefix.filename()?.strip_prefix("rank=")?.parse().ok())
            .collect();
        ranks.sort_unstable();
        Ok(ranks)
    }

    /// The parts and scalars objects of a rank, from one listing of its folder, each with what its name says, in key order; no object is read. For the catalog's `files` table.
    pub async fn rank_objects(&self, run_id: &str, rank: i32) -> Result<Vec<RankObject>, Error> {
        let dir = self.rank_dir(run_id, rank);
        let objects: Vec<_> = self.store.list(Some(&dir)).try_collect().await?;
        let mut found: Vec<RankObject> = objects
            .into_iter()
            .filter_map(|object| {
                let (family, range) = if is_part(&object.location) {
                    (ObjectFamily::Part, name_steps(&object.location))
                } else if is_scalars(&object.location) {
                    (ObjectFamily::Scalars, name_seqs(&object.location))
                } else {
                    return None;
                };
                Some(RankObject {
                    attempt: attempt_of(&dir, &object.location),
                    family,
                    range,
                    location: object.location,
                })
            })
            .collect();
        found.sort_by(|a, b| a.location.as_ref().cmp(b.location.as_ref()));
        Ok(found)
    }

    pub(super) fn rank_dir(&self, run_id: &str, rank: i32) -> Path {
        self.root.clone().join("runs").join(run_id).join(format!("rank={rank}"))
    }

    /// Every part stored for a rank, ordered by the rank's attempt order (`attempt_order`: its
    /// `attempts.json`, or numeric for a store without one), then first step, then name. Until
    /// Nov 19, 2026 by attempt number (RS05).
    pub async fn rank_parts(&self, run_id: &str, rank: i32) -> Result<Vec<StoredPart>, Error> {
        let mut parts = self.list_parts(run_id, rank).await?;
        let order = self.order_of(run_id, rank, distinct_attempts(&parts)).await?;
        let place = |attempt: i64| order.position(attempt).unwrap_or(usize::MAX);
        parts.sort_by(|a, b| {
            (
                place(a.attempt),
                a.attempt,
                a.first_step.unwrap_or(0),
                a.location.filename(),
            )
                .cmp(&(
                    place(b.attempt),
                    b.attempt,
                    b.first_step.unwrap_or(0),
                    b.location.filename(),
                ))
        });
        Ok(parts)
    }

    /// What a rank's parts say for the judge's intake (one-engine contract I3 to I5b, I8): the rank's order of
    /// attempts (`attempt_order`); each attempt with a part and the highest last step its parts' names give
    /// (`i64::MAX` as soon as one of its parts has a name that gives no steps, so no report reads current or ahead
    /// beside it); and the newest, the
    /// attempt that comes last in that order among them. None when the rank has no part. One listing of the rank's
    /// folder and one read of its `attempts.json`.
    pub async fn newest_part(&self, run_id: &str, rank: i32) -> Result<Option<StoredParts>, Error> {
        let parts = self.list_parts(run_id, rank).await?;
        if parts.is_empty() {
            return Ok(None);
        }
        let order = self.order_of(run_id, rank, distinct_attempts(&parts)).await?;
        let mut last_steps: std::collections::BTreeMap<i64, i64> = std::collections::BTreeMap::new();
        for part in &parts {
            let last = name_steps(&part.location).map_or(i64::MAX, |(_, last)| last);
            let entry = last_steps.entry(part.attempt).or_insert(last);
            *entry = (*entry).max(last);
        }
        let place = |attempt: i64| order.position(attempt).unwrap_or(usize::MAX);
        let Some((&attempt, &last)) = last_steps
            .iter()
            .max_by_key(|(attempt, _)| (place(**attempt), **attempt))
        else {
            return Ok(None);
        };
        Ok(Some(StoredParts {
            newest: (attempt, last),
            order,
            last_steps,
        }))
    }

    /// Every part of a rank, unordered.
    pub(super) async fn list_parts(&self, run_id: &str, rank: i32) -> Result<Vec<StoredPart>, Error> {
        let dir = self.rank_dir(run_id, rank);
        let objects: Vec<_> = self.store.list(Some(&dir)).try_collect().await?;
        let parts: Vec<StoredPart> = objects
            .into_iter()
            .filter(|object| is_part(&object.location))
            .map(|object| StoredPart {
                // The partition directly under the rank's folder, read relative to it: a folder
                // above it (in the store's root) that looks like a partition says nothing about
                // the part (until Nov 19, 2026 the first `attempt=` anywhere in the path was taken).
                attempt: attempt_of(&dir, &object.location),
                first_step: name_min_step(&object.location),
                location: object.location,
            })
            .collect();
        Ok(parts)
    }

    /// The rows of one part, in order, with every column: what was sent, probe arrays included.
    /// Every reader takes this one, so a read loses nothing (the owner's choice, Nov 24, 2026, for Phase 4's
    /// read API; the server's detectors, which left the probe's heavy arrays out, were taken out on Nov 30,
    /// 2026).
    pub async fn read_part(&self, location: &Path) -> Result<Vec<RecordBatch>, Error> {
        let bytes = self.store.get(location).await?.bytes().await?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)?.build()?;
        Ok(reader.collect::<Result<Vec<_>, _>>()?)
    }

    pub(crate) fn attempt_dir(&self, run_id: &str, rank: i32, attempt: i64) -> Path {
        self.root
            .clone()
            .join("runs")
            .join(run_id)
            .join(format!("rank={rank}"))
            .join(format!("attempt={attempt}"))
    }

    /// Every object under `prefix`, in no particular order: the ledger's listing of its folder.
    pub(crate) async fn list_under(&self, prefix: &Path) -> Result<Vec<ObjectMeta>, Error> {
        Ok(self.store.list(Some(prefix)).try_collect().await?)
    }

    /// The objects directly in the folder `prefix`, not those in folders below it (`list_with_delimiter`): an attempt's
    /// parts and scalars objects without its `ledger/` entries.
    pub(crate) async fn list_folder(&self, prefix: &Path) -> Result<Vec<ObjectMeta>, Error> {
        Ok(self.store.list_with_delimiter(Some(prefix)).await?.objects)
    }

    /// The object at `path` asked for by name (HEAD): none when there is none (lane S2, round 5: a listing that misses
    /// an object the ledger names is checked so).
    pub(crate) async fn head(&self, path: &Path) -> Result<Option<ObjectMeta>, Error> {
        match self.store.head(path).await {
            Ok(meta) => Ok(Some(meta)),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// The bytes of the object at `path`; none when there is none.
    pub(crate) async fn read_object(&self, path: &Path) -> Result<Option<Bytes>, Error> {
        match self.store.get(path).await {
            Ok(got) => Ok(Some(got.bytes().await?)),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}
