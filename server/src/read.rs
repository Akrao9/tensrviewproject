//! The read side of the store, for the read API (`WAVE_AN_CONTRACT.md` sections 2 to 5): what each
//! path of `http.rs` answers, from the catalog when it serves the path and from the store alone
//! otherwise (section 2.6, the store path).
//!
//! A read never writes: every call here is a `get`, a `head` or a listing of the store, or a read of
//! the catalog, and nothing here takes a lock that `ingest.rs` takes. Decoding Parquet, building rows
//! and writing a page's JSON run on the blocking pool of the read API's own runtime (`http.rs`), never
//! on a worker that serves Flight; how many reads run at once is bounded by `HttpConfig::max_reads`.
//!
//! Two seams, each behind a trait with the store path as its default:
//! - [`Index`]: the runs listing, a run, its ranks, a rank's report and a run's incidents. The catalog
//!   (lane AN-1) serves them through [`CatalogIndex`] once it is level; while it builds a run, and while
//!   it is off, they are answered from the store, with the same bodies: both sources are turned into the
//!   catalog's own types (`catalog::read`) and written by one set of functions here.
//! - [`HeldRows`]: the rows a rank's stream holds and has not written (section 4), which lane FR-4 adds
//!   to `ingest.rs`; until then no source is given and every answer carries `held: null`.
//!
//! JSON is written by `serde_json`, from [`Json`] (a value whose objects keep the order they are given and
//! read stored documents in their own order) and, for a page of rows, from each Parquet cell (`Cell`).
//! [`Json`] stays a type of its own rather than `serde_json::Value`: a `Value` holds neither a non-finite
//! number, which this debugger exists to show (serde_json writes it as null), nor a 32-bit float as one (it
//! widens `0.1` to `0.10000000149011612`), and its objects sort their keys unless the `preserve_order`
//! feature is on for every `Value` of the crate. Both serialize non-finite numbers as the SDK writes them,
//! `"nan"`, `"inf"` and `"-inf"` (section 3.1), and a 32-bit float through `serialize_f32`, which
//! serde_json writes in its own shortest form.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};
use parquet::file::metadata::ParquetMetaDataReader;

use crate::storage::{FooterSuffixFetch, FOOTER_PREFETCH_BYTES, STORE_FILE};

mod router_counts;
pub use router_counts::{RouterPrepared, RouterQuery, ROUTER_CELLS, ROUTER_EXPERTS};

mod json;

pub use json::{Json, Pieces, PIECE};

mod hold;

use hold::RESERVE_FLOOR_BYTES;
pub use hold::{RowsPrepared, SeriesPrepared, SortHold, KEEP_BYTES, POINT_BYTES, SMALL_PART, SORTED_POINT_BYTES};

mod stream;

#[cfg(test)]
use stream::Compactor;
pub use stream::{DocumentStream, STREAM_COST};

mod digest;

pub use digest::{text_off_the_workers, DIGESTS_AT_ONCE, DIGESTS_AT_ONCE_BYTES};

mod error;

pub use error::ReadError;

mod query;

pub use query::{parse_rank, possible_run_id, Query};

mod seams;

use seams::held_json;
pub use seams::{Held, HeldRows, Index, NoIndex, Page, RunsQuery};

mod bodies;

pub use bodies::{detail_json, incidents_json, rank_json, run_json};

mod catalog_index;

pub use catalog_index::{ranks_token, CatalogIndex};

mod rank_view;
#[cfg(test)]
use rank_view::cutoffs;
use rank_view::RankObject;
use rank_view::RankView;

mod runs;
#[cfg(test)]
use runs::listing_key;

mod cells;
use cells::attention_value;
use cells::integer;
use cells::json_number;
use cells::map_entry;
use cells::number;
use cells::scalar_value;
use cells::struct_entry;
use cells::text;

mod rows;

#[cfg(test)]
use query::token_from;
#[cfg(test)]
use query::token_of;
use rows::decode;
use rows::in_range;
use rows::meets;
pub use rows::RowsQuery;

mod scalars;
use scalars::merge_scalars;
use scalars::ScalarMerge;
use scalars::SmallScalars;

mod buckets;

pub use buckets::downsample;
use buckets::point_number;
use buckets::Bucketer;
#[cfg(test)]
use std::collections::BTreeMap;

/// The read API's path version: `/v1`, and `read_api` in `/v1/status` (section 14: new numbers start at 1).
pub const READ_API: u32 = 1;

/// A page of JSON is cut here, with a token for the rest, so a page of wide rows stays bounded
/// (section 2.4). The cut is made while the page is built, part by part and batch by batch.
pub const PAGE_BYTES: usize = 16 * 1024 * 1024;

/// `/v1/runs/{run_id}` lists at most this many ranks, the lowest, and counts the rest in
/// `ranks_omitted` (Q35), as the catalog does (`catalog::read::RUN_RANKS_LISTED`).
pub const LISTED_RANKS: usize = crate::catalog::read::RUN_RANKS_LISTED;

/// How many store requests one read makes at once when it reads many small objects (each run's
/// `watchdog.json` for a page of runs, each rank's `incidents.json`).
const FAN_OUT: usize = 64;

/// Parts a series or a scan reads at once.
pub const PARTS_AT_ONCE: usize = 8;

/// Rows a scan decodes at once: a part is read in batches of this many, and a page stops between two.
const SCAN_BATCH_ROWS: usize = 256;

/// The longest run ID a run can have on local disk: a run ID is a folder's name (255 bytes on Linux and
/// macOS).
pub const MAX_RUN_ID_BYTES: usize = 255;

// --- the store ----------------------------------------------------------------------------------

/// The read API's view of the store: the paths it reads, each a `get`, a `head` or a listing.
/// Whether the store refused a path because one of its folders is a file (`ENOTDIR` on a local disk: a
/// stray file directly under `runs/` asked as a run). Nothing is under a file, so such a path holds
/// nothing: the run is not found, as on an object store, where a key is never a folder.
fn under_a_file(error: &object_store::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(cause) = source {
        if let Some(io) = cause.downcast_ref::<std::io::Error>() {
            if io.kind() == std::io::ErrorKind::NotADirectory {
                return true;
            }
        }
        source = cause.source();
    }
    false
}

#[derive(Clone)]
pub struct StoreReader {
    store: Arc<dyn ObjectStore>,
    root: Path,
}

impl StoreReader {
    pub fn new(store: Arc<dyn ObjectStore>, root: Path) -> Self {
        Self { store, root }
    }

    /// `/healthz`'s question to the store: its `store.json`, which every store a server has started on
    /// holds at its root (L3). Missing, the store's root is gone or was wiped, which a listing of an
    /// empty folder cannot tell.
    pub async fn probe(&self) -> Result<(), String> {
        match self.store.head(&self.root.clone().join(STORE_FILE)).await {
            Ok(_) => Ok(()),
            Err(object_store::Error::NotFound { .. }) => Err(format!("the store has no {STORE_FILE} at its root")),
            Err(error) => Err(format!("the store refused the request: {error}")),
        }
    }

    fn runs_dir(&self) -> Path {
        self.root.clone().join("runs")
    }

    fn run_dir(&self, run_id: &str) -> Path {
        self.runs_dir().join(run_id)
    }

    fn rank_dir(&self, run_id: &str, rank: i32) -> Path {
        self.run_dir(run_id).join(format!("rank={rank}"))
    }

    async fn get(&self, location: &Path) -> Result<Option<Bytes>, ReadError> {
        match self.store.get(location).await {
            Err(error) if under_a_file(&error) => Ok(None),
            Ok(response) => Ok(Some(
                response
                    .bytes()
                    .await
                    .map_err(|error| ReadError::store(format!("{location}: {error}")))?,
            )),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(ReadError::store(format!("{location}: {error}"))),
        }
    }

    async fn list_dir(&self, prefix: &Path) -> Result<object_store::ListResult, ReadError> {
        match self.store.list_with_delimiter(Some(prefix)).await {
            Err(error) if under_a_file(&error) => Ok(object_store::ListResult {
                common_prefixes: Vec::new(),
                objects: Vec::new(),
                extensions: Default::default(),
            }),
            listed => listed.map_err(|error| ReadError::store(format!("listing {prefix}: {error}"))),
        }
    }

    async fn list_all(&self, prefix: &Path) -> Result<Vec<ObjectMeta>, ReadError> {
        match self.store.list(Some(prefix)).try_collect().await {
            Err(error) if under_a_file(&error) => Ok(Vec::new()),
            listed => listed.map_err(|error| ReadError::store(format!("listing {prefix}: {error}"))),
        }
    }
}

/// What a series reads (section 3.1): `kind`, and `name` where the kind needs one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A Float64 column of its own: `grad_norm`, `weight_norm`, `clip_grad_norm`, `grad_scale`,
    /// `data_wait`, `step_time`.
    Column(&'static str),
    /// `lr`: the first parameter group's.
    Lr,
    /// `param_grad`, `param_weight`, `param_update`: a parameter's entry of `grad_norms`,
    /// `weight_norms` or `update_rms`.
    Param(&'static str, String),
    /// `layer`: `<module>.<field>` of `layers`.
    Layer(String, String),
    /// `moe`: `<router>.<field>` of `moe_stats`.
    Moe(String, String),
    /// `scalar`: a logged scalar (section 5).
    Scalar(String),
    /// `attention`: `<module>.<stat>` of a probe's `attention` in `probe_json` (a probe step's row only):
    /// `entropy_share` the mean of the heads' finite shares, `max_logit` the largest finite logit, as
    /// `evidence._attention_values` reads them.
    Attention(String, String),
    /// `memory` and `gpu`: a number of the `system` object's `cuda` or `nvml` part in `system_json`, which
    /// the capture writes on the last row of each flush only.
    System(&'static str, String),
    /// `token_entropy`: a router's mean token entropy over the step, `token_entropy.<router>.mean`, which has
    /// no column and travels in `extra_json`.
    TokenEntropy(String),
}

impl Kind {
    fn parse(kind: Option<&str>, name: Option<&str>) -> Result<Kind, ReadError> {
        let kind = kind.ok_or_else(|| ReadError::bad_parameter("kind", "is required"))?;
        let named = |what: &str| {
            name.filter(|name| !name.is_empty())
                .map(str::to_string)
                .ok_or_else(|| ReadError::bad_parameter("name", format!("is required with kind={kind}: {what}")))
        };
        let split = |what: &str| -> Result<(String, String), ReadError> {
            let full = named(what)?;
            match full.rsplit_once('.') {
                Some((owner, field)) if !owner.is_empty() && !field.is_empty() => Ok((owner.into(), field.into())),
                _ => Err(ReadError::bad_parameter("name", format!("{full:?} is not {what}"))),
            }
        };
        let plain = |column: &'static str| {
            if name.is_some() {
                Err(ReadError::bad_parameter(
                    "name",
                    format!("is not taken with kind={kind}"),
                ))
            } else {
                Ok(Kind::Column(column))
            }
        };
        match kind {
            "grad_norm" => plain("grad_norm"),
            "weight_norm" => plain("weight_norm"),
            "clip_grad_norm" => plain("clip_grad_norm"),
            "grad_scale" => plain("grad_scale"),
            "data_wait" => plain("data_wait"),
            "step_time" => plain("step_time"),
            "lr" => plain("lr").map(|_| Kind::Lr),
            "param_grad" => Ok(Kind::Param("grad_norms", named("the parameter's name")?)),
            "param_weight" => Ok(Kind::Param("weight_norms", named("the parameter's name")?)),
            "param_update" => Ok(Kind::Param("update_rms", named("the parameter's name")?)),
            "layer" => split("<module>.<field>").map(|(module, field)| Kind::Layer(module, field)),
            "moe" => split("<router>.<field>").map(|(router, field)| Kind::Moe(router, field)),
            "scalar" => Ok(Kind::Scalar(named("the scalar's name")?)),
            "attention" => {
                let (module, stat) = split("<module>.<stat>")?;
                if stat != "entropy_share" && stat != "max_logit" {
                    return Err(ReadError::bad_parameter(
                        "name",
                        format!("{stat:?} is not an attention statistic: give entropy_share or max_logit"),
                    ));
                }
                Ok(Kind::Attention(module, stat))
            }
            "memory" => Ok(Kind::System(
                "cuda",
                named("a field of the CUDA memory reading, such as allocated")?,
            )),
            "gpu" => Ok(Kind::System(
                "nvml",
                named("a field of the NVML reading, such as sm_clock_mhz")?,
            )),
            "token_entropy" => Ok(Kind::TokenEntropy(named("the router's name")?)),
            other => Err(ReadError::bad_parameter(
                "kind",
                format!(
                    "{other:?} is not one of scalar, grad_norm, weight_norm, clip_grad_norm, grad_scale, lr, layer, \
                     param_grad, param_weight, param_update, moe, data_wait, step_time, attention, memory, gpu, \
                     token_entropy"
                ),
            )),
        }
    }

    /// The columns a part is read for, `step` among them.
    fn columns(&self) -> Vec<String> {
        let names: &[&str] = match self {
            Kind::Column(column) => &[column],
            Kind::Lr => &["lr"],
            Kind::Param(column, _) => &[column],
            Kind::Layer(..) => &["layers"],
            Kind::Moe(..) => &["moe_stats"],
            Kind::Scalar(_) => &["scalars", "extra_json"],
            Kind::Attention(..) => &["probe_json"],
            Kind::System(..) => &["system_json"],
            Kind::TokenEntropy(_) => &["extra_json"],
        };
        std::iter::once("step")
            .chain(names.iter().copied())
            .map(String::from)
            .collect()
    }

    /// The value at `row` of a batch, none where the row has none. A logged scalar comes back as it was
    /// recorded (`scalar_value`); every other kind is a number.
    fn value(&self, batch: &RecordBatch, row: usize) -> Option<Json> {
        let column = |name: &str| batch.column_by_name(name).map(|array| array.as_ref());
        let number = match self {
            Kind::Column(name) => number(column(name)?, row),
            Kind::Lr => {
                let lr = column("lr")?;
                if lr.is_null(row) {
                    return None;
                }
                let groups = match lr.data_type() {
                    DataType::List(_) => lr.as_list::<i32>().value(row),
                    DataType::LargeList(_) => lr.as_list::<i64>().value(row),
                    _ => return None,
                };
                number(groups.as_ref(), 0)
            }
            Kind::Param(name, key) => {
                let map = column(name)?.as_map_opt()?;
                let at = map_entry(map, row, key)?;
                number(map.values().as_ref(), at)
            }
            Kind::Scalar(key) => return scalar_value(batch, row, key),
            Kind::Layer(owner, field) => struct_entry(batch, row, "layers", owner, field),
            Kind::Moe(owner, field) => struct_entry(batch, row, "moe_stats", owner, field),
            Kind::Attention(module, stat) => attention_value(text(column("probe_json")?, row)?, module, stat),
            Kind::System(part, field) => {
                let document: serde_json::Value = serde_json::from_str(text(column("system_json")?, row)?).ok()?;
                json_number(document.get(*part)?.get(field)?)
            }
            Kind::TokenEntropy(router) => {
                // Most rows' extra_json holds no token entropy: such a row is passed over unparsed.
                let extra = text(column("extra_json")?, row).filter(|extra| extra.contains("\"token_entropy\""))?;
                let document: serde_json::Value = serde_json::from_str(extra).ok()?;
                json_number(document.get("token_entropy")?.get(router)?.get("mean")?)
            }
        };
        number.map(Json::Float)
    }
}

/// One point of a series: its attempt, its step, its `seq` (none for a training row) and its value.
type Point = (i64, i64, Option<i64>, Json);

/// What `.../series` asks for (section 3.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeriesQuery {
    pub kind: Kind,
    pub from_step: Option<i64>,
    pub to_step: Option<i64>,
    /// 5 to 10,000; 1,000 by default.
    pub points: usize,
    /// `attempts=all`: every attempt's points, as `[attempt, step, value]`.
    pub all: bool,
}

impl SeriesQuery {
    pub fn parse(query: &Query) -> Result<Self, ReadError> {
        query.only(&["kind", "name", "from_step", "to_step", "points", "attempts"])?;
        let (from_step, to_step) = query.steps()?;
        Ok(Self {
            kind: Kind::parse(query.get("kind"), query.get("name"))?,
            from_step,
            to_step,
            points: query.int("points", Some(1000), 5, 10_000)?.unwrap_or(1000) as usize,
            all: query.attempts()?,
        })
    }
}

/// Runs `work` on the blocking pool of the runtime the read is on (the read API's own).
async fn blocking<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T, ReadError> {
    tokio::task::spawn_blocking(work).await.map_err(ReadError::internal)
}

impl StoreReader {
    /// What a series will hold, read from the rank's listing and the footers of its scalars objects:
    /// the parts read at once, what the count pass keeps of small parts, each scalars object's largest
    /// row group (each is read by its row groups, all at once), and the points kept.
    pub async fn series_estimate(
        &self,
        run_id: &str,
        rank: i32,
        query: &SeriesQuery,
    ) -> Result<SeriesPrepared, ReadError> {
        let view = self.rank_view(run_id, rank).await?;
        let mut sizes: Vec<u64> = view.parts.iter().map(|part| part.size).collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        let at_once: u64 = sizes.iter().take(PARTS_AT_ONCE).sum();
        let small: u64 = view
            .parts
            .iter()
            .filter(|part| part.size <= SMALL_PART)
            .map(|part| part.size * 8)
            .sum::<u64>()
            .min(KEEP_BYTES as u64);
        // A small scalars object is read whole and its points held (about eight times its size); a
        // larger one is read by its row groups, the largest of them held at once.
        let mut scalars = 0u64;
        if matches!(query.kind, Kind::Scalar(_)) {
            for object in &view.scalars {
                scalars += if object.size <= SMALL_PART {
                    object.size * 8
                } else {
                    self.largest_row_group(object).await?.unwrap_or(object.size)
                };
            }
        }
        let cost = (at_once + small + scalars) as usize + query.points * POINT_BYTES + RESERVE_FLOOR_BYTES;
        Ok(SeriesPrepared { view, cost })
    }

    /// The compressed bytes of an object's largest row group, from its footer.
    async fn largest_row_group(&self, object: &RankObject) -> Result<Option<u64>, ReadError> {
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(FooterSuffixFetch {
                store: self.store.as_ref(),
                path: &object.location,
                size: object.size,
            })
            .await
            .map_err(|error| ReadError::unreadable(&object.location, error))?;
        Ok(metadata
            .row_groups()
            .iter()
            .map(|group| group.compressed_size().max(0) as u64)
            .max())
    }

    /// `GET .../series` with what `series_estimate` read.
    pub async fn series(
        &self,
        run_id: &str,
        rank: i32,
        query: &SeriesQuery,
        held: Option<Held>,
    ) -> Result<String, ReadError> {
        let prepared = self.series_estimate(run_id, rank, query).await?;
        self.series_prepared(run_id, rank, query, held, prepared, SortHold::uncharged(usize::MAX))
            .await
    }

    /// `GET .../series`: one rank's series (section 3.1), or a logged scalar's (section 5), read whole and
    /// downsampled while it is read, all of it on one thread of the blocking pool (its store requests
    /// waited for there), in memory bounded by the points kept, not by the series' length:
    ///
    /// 1. A first pass counts the points, `of`: a small part (at most `SMALL_PART` bytes, which its
    ///    footer's read fetches whole) is decoded and its points kept for the second pass while they fit
    ///    in `KEEP_BYTES`; a larger one is counted from its footer where the footer gives the count exactly
    ///    (a column of its own, each row group within the range and below its attempt's cutoff, by its
    ///    statistics), and otherwise by decoding it. For a logged scalar the pass is the merge below,
    ///    counted.
    /// 2. A second pass reads the parts in the series' order and merges in a logged scalar's scalar-only
    ///    points, streamed from every `scalars-*` object at once by its row groups and merged in step order
    ///    (section 5's rule: one stands over a training value at its step, the later attempt then the
    ///    higher `seq` winning); it keeps each bucket's lowest, highest and first non-finite point with the
    ///    first and the last (`downsample`'s rule over the same positions).
    ///
    /// The writer guarantees no step order within a `scalars-*` object (its rows are in `seq` order, each
    /// step as logged): one whose steps go back is read whole and sorted, its points held. A store whose
    /// training rows do not come in the series' order (a step twice, parts whose steps cross, which ingest
    /// never writes), or that changed between the passes, is read once more with every point held. Points
    /// held past `cap` bytes are refused (`store_unavailable`), so the body is the same in every case
    /// that is answered.
    pub async fn series_prepared(
        &self,
        run_id: &str,
        rank: i32,
        query: &SeriesQuery,
        held: Option<Held>,
        prepared: SeriesPrepared,
        cap: SortHold,
    ) -> Result<String, ReadError> {
        let _ = (run_id, rank);
        let reader = self.clone();
        let query = query.clone();
        let handle = tokio::runtime::Handle::current();
        blocking(move || reader.series_blocking(&handle, &query, held, prepared.view, &cap)).await?
    }

    fn series_blocking(
        &self,
        handle: &tokio::runtime::Handle,
        query: &SeriesQuery,
        held: Option<Held>,
        view: RankView,
        cap: &SortHold,
    ) -> Result<String, ReadError> {
        let plan = SeriesPlan {
            kind: query.kind.clone(),
            from: query.from_step,
            to: query.to_step,
            all: query.all,
            cutoffs: view.cutoffs.clone(),
            positions: view.positions(),
        };
        let mut parts: Vec<RankObject> = view
            .parts
            .iter()
            .filter(|part| {
                meets(part, plan.from, plan.to)
                    && (plan.all || plan.cut(part.attempt).is_none_or(|cut| part.first < cut))
            })
            .cloned()
            .collect();
        parts.sort_by_key(|part| plan.key(part.attempt, part.first));
        let scalar = matches!(plan.kind, Kind::Scalar(_));
        let mut scalars: Vec<RankObject> = if scalar { view.scalars.clone() } else { Vec::new() };
        scalars.sort_by_key(|object| (plan.position(object.attempt), object.first));
        let mut cache = PartCache::default();
        let small = if scalar {
            SmallScalars::read(self, handle, &plan, &scalars)?
        } else {
            SmallScalars::default()
        };
        // Objects found out of step order are read whole and sorted from then on.
        let mut sorted_whole: BTreeSet<usize> = BTreeSet::new();
        let n = loop {
            let counted = if scalar {
                let mut counter = Bucketer::counting(Box::new(ScalarMerge::open(
                    self,
                    handle,
                    &plan,
                    &scalars,
                    &small,
                    &sorted_whole,
                    cap,
                )?));
                self.training_pass(
                    handle,
                    &plan,
                    &parts,
                    &mut cache,
                    true,
                    &mut |key, attempt, step, value| counter.training(key, attempt, step, value),
                )?;
                counter.finish();
                counter.feed_result().map(|()| (counter.disorder, counter.seen))
            } else {
                let mut total = 0usize;
                self.count_pass(handle, &plan, &parts, &mut cache, &mut total)?;
                Ok((false, total))
            };
            match counted {
                Ok((false, n)) => break Some(n),
                Ok((true, _)) => break None,
                Err(Disorder::Scalars(object)) => {
                    sorted_whole.insert(object);
                }
                Err(Disorder::Read(error)) => return Err(error),
            }
        };
        let outcome = match n {
            None => None,
            Some(n) => loop {
                let mut kept = Bucketer::with_feed(
                    n,
                    query.points,
                    Box::new(ScalarMerge::open(
                        self,
                        handle,
                        &plan,
                        &scalars,
                        &small,
                        &sorted_whole,
                        cap,
                    )?),
                );
                self.training_pass(
                    handle,
                    &plan,
                    &parts,
                    &mut cache,
                    false,
                    &mut |key, attempt, step, value| kept.training(key, attempt, step, value),
                )?;
                kept.finish();
                match kept.feed_result() {
                    Ok(()) if !kept.disorder && kept.seen == n => {
                        let buckets = kept.buckets;
                        break Some((kept.points(), buckets, n));
                    }
                    Ok(()) => break None,
                    Err(Disorder::Scalars(object)) => {
                        sorted_whole.insert(object);
                    }
                    Err(Disorder::Read(error)) => return Err(error),
                }
            },
        };
        drop(cache);
        let (points, buckets, n) = match outcome {
            Some(outcome) => outcome,
            None => self.series_held(handle, &plan, &parts, &scalars, query.points, cap)?,
        };
        let all = plan.all;
        let written: Vec<Json> = points
            .into_iter()
            .map(|(attempt, step, value)| {
                let mut point = Vec::with_capacity(3);
                if all {
                    point.push(Json::Int(attempt));
                }
                point.extend([Json::Int(step), value]);
                Json::Arr(point)
            })
            .collect();
        Ok(Json::obj()
            .with("points", Json::Arr(written))
            .with("downsampled", buckets.is_some())
            .with("of", n)
            .with("buckets", buckets)
            .with("stored_through", view.stored_through())
            .with("held", held_json(held))
            .text())
    }

    /// The first pass of a series of a kind that is not a logged scalar: its points counted into
    /// `total`, a small part's points kept in `cache`.
    fn count_pass(
        &self,
        handle: &tokio::runtime::Handle,
        plan: &SeriesPlan,
        parts: &[RankObject],
        cache: &mut PartCache,
        total: &mut usize,
    ) -> Result<(), ReadError> {
        // A small part is fetched whole and decoded on a thread of its own, several at once (the cost
        // of a store of many small parts is theirs); a larger one is counted from its footer.
        let counted = futures::stream::iter(parts.iter().enumerate())
            .map(|(at, part)| async move {
                if part.size > SMALL_PART {
                    if let Some(count) = self.footer_count(part, plan).await? {
                        return Ok::<_, ReadError>((at, Counted::Count(count)));
                    }
                    return Ok((at, Counted::Bytes(self.object_bytes(part).await?)));
                }
                let bytes = self.object_bytes(part).await?;
                let decoder = plan.decoder();
                let attempt = part.attempt;
                let points = blocking(move || {
                    let mut points = Vec::new();
                    decoder
                        .points(bytes, attempt, false, |step, _, value| points.push((step, value)))
                        .map(|_| points)
                })
                .await?
                .map_err(|cause| ReadError::unreadable(&part.location, cause))?;
                Ok((at, Counted::Points(points)))
            })
            .buffered(PARTS_AT_ONCE);
        let mut counted = counted;
        while let Some(read) = handle.block_on(counted.next()) {
            let (at, counted) = read?;
            let part = &parts[at];
            match counted {
                Counted::Count(count) => *total += count,
                Counted::Points(points) => {
                    *total += points.len();
                    cache.keep(at, part, points);
                }
                Counted::Bytes(bytes) => {
                    let mut count = 0usize;
                    plan.points(bytes, part.attempt, false, |_, _, _| count += 1)
                        .map_err(|cause| ReadError::unreadable(&part.location, cause))?;
                    *total += count;
                }
            }
        }
        Ok(())
    }

    /// One pass over the training parts in the series' order, each point handed to `each` with its key;
    /// a part kept in `cache` is not fetched again. `keep`: the pass may keep small parts' points.
    fn training_pass(
        &self,
        handle: &tokio::runtime::Handle,
        plan: &SeriesPlan,
        parts: &[RankObject],
        cache: &mut PartCache,
        keep: bool,
        each: &mut dyn FnMut(SeriesKey, i64, i64, Json),
    ) -> Result<(), ReadError> {
        // The parts not kept, fetched in their order, several at once.
        let wanted: Vec<usize> = (0..parts.len()).filter(|at| !cache.has(*at)).collect();
        let mut fetched = futures::stream::iter(wanted)
            .map(|at| async move { self.object_bytes(&parts[at]).await.map(|bytes| (at, bytes)) })
            .buffered(PARTS_AT_ONCE);
        for (at, part) in parts.iter().enumerate() {
            let attempt = part.attempt;
            if let Some(points) = cache.get(at) {
                for (step, value) in points {
                    each(plan.key(attempt, *step), attempt, *step, value.clone());
                }
                continue;
            }
            let bytes = match handle.block_on(fetched.next()) {
                Some(Ok((fetched_at, bytes))) if fetched_at == at => bytes,
                Some(Err(error)) => return Err(error),
                _ => return Err(ReadError::internal("a part was fetched out of its turn")),
            };
            if keep && part.size <= SMALL_PART {
                let mut points = Vec::new();
                plan.points(bytes, attempt, false, |step, _, value| points.push((step, value)))
                    .map_err(|cause| ReadError::unreadable(&part.location, cause))?;
                for (step, value) in &points {
                    each(plan.key(attempt, *step), attempt, *step, value.clone());
                }
                cache.keep(at, part, points);
            } else {
                plan.points(bytes, attempt, false, |step, _, value| {
                    each(plan.key(attempt, step), attempt, step, value)
                })
                .map_err(|cause| ReadError::unreadable(&part.location, cause))?;
            }
        }
        Ok(())
    }

    /// A part's count of points from its footer alone, when the footer gives it exactly: a kind that is
    /// a column of its own of a number type, each row group's steps (by its statistics) within the
    /// range and below the attempt's cutoff, no null step, and the value column's null count known.
    /// None when the part must be decoded to be counted.
    async fn footer_count(&self, part: &RankObject, plan: &SeriesPlan) -> Result<Option<usize>, ReadError> {
        let Kind::Column(column) = &plan.kind else {
            return Ok(None);
        };
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(FooterSuffixFetch {
                store: self.store.as_ref(),
                path: &part.location,
                size: part.size,
            })
            .await
            .map_err(|error| ReadError::unreadable(&part.location, error))?;
        Ok(footer_count(&metadata, column, plan, part.attempt))
    }

    /// Every point of the series held, then merged and downsampled: the series as it was read before the
    /// streaming rule, for a store whose rows do not come in the series' order. Gives the points kept,
    /// the buckets and `of`, the points held. Refused past `cap` bytes of points held (about
    /// `POINT_BYTES` a point).
    fn series_held(
        &self,
        handle: &tokio::runtime::Handle,
        plan: &SeriesPlan,
        parts: &[RankObject],
        scalars: &[RankObject],
        wanted: usize,
        hold: &SortHold,
    ) -> Result<SeriesHeld, ReadError> {
        let cap = hold.cap;
        let scalar = matches!(plan.kind, Kind::Scalar(_));
        let objects: Vec<(&RankObject, bool)> = parts
            .iter()
            .map(|part| (part, false))
            .chain(scalars.iter().filter(|_| scalar).map(|object| (object, true)))
            .collect();
        let mut fetched = futures::stream::iter(objects.iter())
            .map(|(object, scalar_only)| async move {
                self.object_bytes(object)
                    .await
                    .map(|bytes| (*object, *scalar_only, bytes))
            })
            .buffered(PARTS_AT_ONCE);
        let mut points: Vec<Point> = Vec::new();
        while let Some(read) = handle.block_on(fetched.next()) {
            let (object, scalar_only, bytes) = read?;
            let attempt = object.attempt;
            plan.points(bytes, attempt, scalar_only, |step, seq, value| {
                points.push((attempt, step, seq, value))
            })
            .map_err(|cause| ReadError::unreadable(&object.location, cause))?;
            if points.len().saturating_mul(POINT_BYTES) > cap {
                return Err(ReadError::out_of_order(points.len(), cap));
            }
            (hold.charge)(points.len().saturating_mul(POINT_BYTES));
        }
        let position = |attempt: i64| plan.position(attempt);
        let keep = |_: i64, _: i64| true;
        let points: Vec<(i64, i64, Json)> = if scalar {
            merge_scalars(points, plan.all, &position, &keep)
        } else {
            let mut kept: Vec<(i64, i64, Json)> = points.into_iter().map(|(a, s, _, v)| (a, s, v)).collect();
            kept.sort_by_key(|(attempt, step, _)| plan.key(*attempt, *step));
            kept
        };
        let numbers: Vec<f64> = points.iter().map(|(_, _, value)| point_number(value)).collect();
        let (chosen, buckets) = downsample(&numbers, wanted);
        let of = points.len();
        let mut points: Vec<Option<(i64, i64, Json)>> = points.into_iter().map(Some).collect();
        Ok((
            chosen.into_iter().filter_map(|at| points[at].take()).collect(),
            buckets,
            of,
        ))
    }
}

/// A point's place in a series: `(0, step)`, or with `attempts=all` `(the attempt's position, step)`.
type SeriesKey = (usize, i64);

/// What a series reads, shared by its passes.
#[derive(Clone)]
struct SeriesPlan {
    kind: Kind,
    from: Option<i64>,
    to: Option<i64>,
    all: bool,
    cutoffs: HashMap<i64, Option<i64>>,
    positions: HashMap<i64, usize>,
}

impl SeriesPlan {
    /// A copy for a decoding thread of its own.
    fn decoder(&self) -> SeriesPlan {
        self.clone()
    }

    fn cut(&self, attempt: i64) -> Option<i64> {
        self.cutoffs.get(&attempt).copied().flatten()
    }

    fn position(&self, attempt: i64) -> usize {
        self.positions.get(&attempt).copied().unwrap_or(usize::MAX)
    }

    fn key(&self, attempt: i64, step: i64) -> SeriesKey {
        if self.all {
            (self.position(attempt), step)
        } else {
            (0, step)
        }
    }

    /// Decodes an object's columns of the kind and hands each point it holds to `each` (its step, its
    /// `seq` and its value), in the object's row order: the rows within the range and, but with
    /// `attempts=all`, below the attempt's cutoff. An object of scalar-only rows gives its rows with a
    /// `seq` only; a part's rows are training rows, given with no `seq`. On the blocking pool.
    fn points(
        &self,
        bytes: Bytes,
        attempt: i64,
        scalar_only: bool,
        mut each: impl FnMut(i64, Option<i64>, Json),
    ) -> Result<(), String> {
        let mut columns = self.kind.columns();
        columns.push("seq".into());
        decode(bytes, &columns, |batch| {
            self.batch_points(batch, attempt, scalar_only, &mut each);
            true
        })
        .map(|_| ())
    }

    /// One decoded batch's points, as `points` gives them.
    fn batch_points(
        &self,
        batch: &RecordBatch,
        attempt: i64,
        scalar_only: bool,
        each: &mut dyn FnMut(i64, Option<i64>, Json),
    ) {
        let cut = if self.all { None } else { self.cut(attempt) };
        let Some(steps) = batch.column_by_name("step") else {
            return;
        };
        let seqs = batch.column_by_name("seq");
        for row in 0..batch.num_rows() {
            let seq = seqs.and_then(|seqs| integer(seqs.as_ref(), row));
            if scalar_only && seq.is_none() {
                continue;
            }
            let Some(step) = integer(steps.as_ref(), row) else {
                continue;
            };
            if !in_range(step, self.from, self.to) || cut.is_some_and(|cut| step >= cut) {
                continue;
            }
            if let Some(value) = self.kind.value(batch, row) {
                each(step, if scalar_only { seq } else { None }, value);
            }
        }
    }
}

/// A part's count of points from its footer, when it gives the count exactly (`StoreReader::footer_count`).
fn footer_count(
    metadata: &parquet::file::metadata::ParquetMetaData,
    column: &str,
    plan: &SeriesPlan,
    attempt: i64,
) -> Option<usize> {
    use parquet::file::statistics::Statistics;
    let schema = metadata.file_metadata().schema_descr();
    let leaf = |name: &str| {
        (0..schema.num_columns()).find(|at| {
            let column = schema.column(*at);
            let parts = column.path().parts();
            parts.len() == 1 && parts[0] == name
        })
    };
    let arrow = parquet::arrow::parquet_to_arrow_schema(schema, metadata.file_metadata().key_value_metadata()).ok()?;
    let number_type = |name: &str| arrow.field_with_name(name).ok().map(|field| field.data_type().clone());
    let step_at = leaf("step")?;
    if !matches!(number_type("step")?, DataType::Int64 | DataType::Int32) {
        return None;
    }
    let Some(value_at) = leaf(column) else {
        // No column of that name gives no point; a nested one of that name is decoded.
        return number_type(column).is_none().then_some(0);
    };
    if !matches!(
        number_type(column)?,
        DataType::Float64 | DataType::Float32 | DataType::Int64 | DataType::Int32
    ) {
        return None;
    }
    let cut = if plan.all { None } else { plan.cut(attempt) };
    let mut count = 0usize;
    for group in metadata.row_groups() {
        let steps = group.column(step_at).statistics()?;
        if steps.null_count_opt()? != 0 {
            return None;
        }
        let (low, high) = match steps {
            Statistics::Int64(steps) => (*steps.min_opt()?, *steps.max_opt()?),
            Statistics::Int32(steps) => (i64::from(*steps.min_opt()?), i64::from(*steps.max_opt()?)),
            _ => return None,
        };
        if !in_range(low, plan.from, plan.to)
            || !in_range(high, plan.from, plan.to)
            || cut.is_some_and(|cut| high >= cut)
        {
            return None;
        }
        let nulls = usize::try_from(group.column(value_at).statistics()?.null_count_opt()?).ok()?;
        count += usize::try_from(group.num_rows()).ok()?.checked_sub(nulls)?;
    }
    Some(count)
}

/// A series read with every point held: the points kept, the buckets and `of`.
type SeriesHeld = (Vec<(i64, i64, Json)>, Option<usize>, usize);

/// What a series' first pass got of one part.
enum Counted {
    Count(usize),
    Points(Vec<(i64, Json)>),
    Bytes(Bytes),
}

/// Why a pass of a series stopped: a scalars object whose steps go back (it is then read whole and
/// sorted), or a read that failed.
enum Disorder {
    Scalars(usize),
    Read(ReadError),
}

/// The parts' points a first pass kept for the second (small parts, fetched whole by their footer's
/// read), at most `KEEP_BYTES` of them, about `POINT_BYTES` a point.
#[derive(Default)]
struct PartCache {
    points: HashMap<usize, Vec<(i64, Json)>>,
    bytes: usize,
}

impl PartCache {
    fn keep(&mut self, at: usize, part: &RankObject, points: Vec<(i64, Json)>) {
        let cost = points.len() * POINT_BYTES + 64;
        if part.size <= SMALL_PART && self.bytes + cost <= KEEP_BYTES && !self.points.contains_key(&at) {
            self.bytes += cost;
            self.points.insert(at, points);
        }
    }

    fn has(&self, at: usize) -> bool {
        self.points.contains_key(&at)
    }

    fn get(&self, at: usize) -> Option<&Vec<(i64, Json)>> {
        self.points.get(&at)
    }
}

#[cfg(test)]
mod tests;
