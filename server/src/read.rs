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

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};

use crate::storage::STORE_FILE;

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
use cells::integer;
use cells::map_entry;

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

mod buckets;

pub use buckets::downsample;
#[cfg(test)]
use std::collections::BTreeMap;

mod series;

#[cfg(test)]
use buckets::Bucketer;
#[cfg(test)]
use parquet::file::metadata::ParquetMetaDataReader;
#[cfg(test)]
use series::SeriesPlan;
pub use series::{Kind, SeriesQuery};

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

/// Runs `work` on the blocking pool of the runtime the read is on (the read API's own).
async fn blocking<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T, ReadError> {
    tokio::task::spawn_blocking(work).await.map_err(ReadError::internal)
}

#[cfg(test)]
mod tests;
