//! Parquet part files under `{store_root}/runs/{run_id}/rank={rank}/attempt={attempt}/`.
//!
//! Beside the parts, the same folder holds the attempt's scalar-only rows (`WAVE_AL_CONTRACT.md`
//! section 4.5): `scalars-<first_seq:08>-<last_seq:08>.parquet`, each created once and never replaced.
//! They are their own family: `is_part`, `rank_parts` and `max_step` never list them, so a scalar row never
//! raises the step watermark (D8).
//!
//! Since Dec 4, 2026 (lane S1) parts and scalars objects are created only (`PutMode::Create`), never replaced: a name met
//! is compared row by row ([`Outcome`], [`CreateRefused`]). The attempt's ledger (`ledger.rs`) sits in the same
//! folder under `ledger/`; nothing here that lists a rank's parts or scalars objects takes one of its entries.

use std::sync::Arc;
use std::time::Duration;

use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::catalog::events::{CatalogEvent, CatalogEvents};

mod staging;

#[cfg(test)]
use staging::Written;
pub use staging::{remove_staging, staged_object, StagingSwept};

mod attempts;

use attempts::distinct_attempts;
pub use attempts::{AttemptEntry, AttemptOrder, PlacedBy, ATTEMPTS_FILE};

mod names;

use names::name_min_step;
pub(crate) use names::{attempt_of, is_part, is_scalars, name_seqs, name_steps};

mod footer;

pub(crate) use footer::{leaf_index, FooterSuffixFetch, ObjectFile, FOOTER_PREFETCH_BYTES};
#[cfg(test)]
use names::name_max_step;
#[cfg(test)]
use object_store::GetOptions;
#[cfg(test)]
use object_store::GetRange;
pub use proofs::{PartProofs, ProofPlace, ProofRow, PLACE_COLUMNS, RECORD_SHA256};
#[cfg(test)]
use std::ops::Range;

mod create;

pub use create::{CreateRefused, Created, Outcome, PROBE_PREFIX};
#[cfg(test)]
use parquet::arrow::ArrowWriter;
#[cfg(test)]
use parquet::file::properties::WriterProperties;

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// Why a store with no `store.json` whose backend cannot create one atomically gets none, and the
/// two ways out.
fn no_conditional_create(path: &Path) -> String {
    format!(
        "the store has no {STORE_FILE} and its backend cannot create one atomically (a conditional \
         create is not supported), so the server writes none: two servers starting at once could each \
         write their own and give one store two IDs. Either provision the ID once by putting a \
         {STORE_FILE} at the store root (the object `{path}`) holding {{\"store_id\": \"<32 lowercase \
         hex digits, such as `openssl rand -hex 16` prints>\"}}, or turn on conditional writes for the backend (on S3, AWS_CONDITIONAL_PUT=etag, \
         its default, on a service that honours If-None-Match); the second is needed to store anything, since every part \
         and scalars object is created only if no object has its name"
    )
}

/// A new store ID: 128 bits from the operating system's random source, as 32 lowercase hex digits.
pub(crate) fn new_store_id() -> Result<String, Error> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|error| format!("cannot draw a store ID: {error}"))?;
    Ok(hex::encode(bytes))
}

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

/// The file at the store root that names the store (L3, decided by the author on Nov 20, 2026):
/// `{"store_id": "<32 lowercase hex digits>", "created_at_ms": <Unix milliseconds>}`. Written once,
/// by the first server to find none, and returned with every acknowledgement, so a sender can tell
/// a store wiped and recreated behind the same address from the one its offset was saved against.
pub const STORE_FILE: &str = "store.json";

/// The rank's report: `runs/<run_id>/rank=<rank>/incidents.json`, what the judge found (through the judge's
/// intake), or, in a store written before Nov 30, 2026, what the server's own detectors found.
pub const INCIDENTS_FILE: &str = "incidents.json";

/// What the server asks of a cloud store besides its URL.
#[derive(Clone, Debug)]
pub struct StoreOptions {
    /// How long a failing request is retried (with backoff) before its error is returned.
    /// `object_store` retries a transient error (a timeout, a 5xx, `SlowDown`) up to ten times
    /// over three minutes; the server holds a rank's buffer, and so its stream, for the whole
    /// of that, and at shutdown waits for it. Thirty seconds lets a stream be answered with
    /// `UNAVAILABLE` (the sender keeps its rows and retries) and keeps SIGTERM bounded. A
    /// request that is refused outright (403, 404) is never retried.
    pub retry_timeout: Duration,
    /// A store on local disk syncs every object it writes, and the folder that holds it, to the disk before the
    /// write returns, so an acknowledgement follows a part a power loss keeps (`object_store`'s `with_fsync`, which
    /// is off by default). On by default since Dec 2, 2026; `--no-fsync` turns it off. Its cost was measured with
    /// `examples/live_streams.rs` on an Apple M1 Pro's SSD (APFS, where a sync is a full flush of the drive's cache):
    /// 64 ranks of 2,000 steps went from 49,000 to 52,500 steps/s to 8,500 to 9,300, and one rank's acknowledgement
    /// from 3.8 to 11.5 to 12.3 ms at the median. Not measured on Linux. A cloud store ignores it.
    pub fsync: bool,
}

impl Default for StoreOptions {
    fn default() -> Self {
        Self {
            retry_timeout: Duration::from_secs(30),
            fsync: true,
        }
    }
}

/// The environment variables of one cloud provider, as `object_store` reads them (its own
/// `from_env` takes every `AWS_*` or `GOOGLE_*` variable). Nothing else is passed on: the
/// builders also accept bare names (`token`, `region`, `endpoint`), so handing them the whole
/// environment would let an unrelated `TOKEN` or `ENDPOINT` configure the store.
#[cfg(any(feature = "s3", feature = "gcs"))]
fn provider_env(env: impl IntoIterator<Item = (String, String)>, prefix: &str) -> Vec<(String, String)> {
    env.into_iter()
        .filter(|(key, _)| key.starts_with(prefix))
        .map(|(key, value)| (key.to_ascii_lowercase(), value))
        .collect()
}

#[cfg(any(feature = "s3", feature = "gcs"))]
fn retry_config(options: &StoreOptions) -> object_store::RetryConfig {
    object_store::RetryConfig {
        retry_timeout: options.retry_timeout,
        ..Default::default()
    }
}

#[derive(Clone)]
pub struct Storage {
    store: Arc<dyn ObjectStore>,
    root: Path,
    /// The catalog's events (`WAVE_AN_CONTRACT.md` section 1.4): one offered after each put has
    /// returned. None for a storage made without them, which sends nothing (every test).
    events: Option<CatalogEvents>,
}

impl Storage {
    pub fn new(store: Arc<dyn ObjectStore>, root: Path) -> Self {
        Self {
            store,
            root,
            events: None,
        }
    }

    /// The same storage, offering the catalog an event after each of its puts has returned: a part, a
    /// scalars object, `attempts.json`, `run.json`, `watchdog.json` and `incidents.json` written, and
    /// `store.json` read or written. The offer never waits and never fails a put
    /// (`CatalogEvents::offer`); what a put writes, and what it returns, is unchanged.
    pub fn with_events(mut self, events: CatalogEvents) -> Self {
        self.events = Some(events);
        self
    }

    /// The object store and the store's root, for a reader of its own that only gets and lists (the
    /// read API, `read.rs`): it offers no catalog event, since it puts nothing.
    pub fn object_store(&self) -> (Arc<dyn ObjectStore>, Path) {
        (Arc::clone(&self.store), self.root.clone())
    }

    /// Offers the event `make` gives, made only when there is a catalog to offer it to.
    fn offer(&self, make: impl FnOnce() -> CatalogEvent) {
        if let Some(events) = &self.events {
            events.offer(make());
        }
    }

    /// `file:///var/lib/tensorquill`, `s3://bucket/prefix`, `gs://bucket/prefix`, or a local
    /// directory path. Cloud credentials come from the usual environment variables and
    /// instance mechanisms, see [`Storage::open`].
    pub fn from_url(location: &str) -> Result<Self, Error> {
        Self::open(location, std::env::vars(), &StoreOptions::default())
    }

    /// Opens a store from `location`, reading cloud settings from `env`.
    ///
    /// S3 (`s3://`, `s3a://`): the `AWS_*` variables that `object_store` knows, among them
    /// `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION` or
    /// `AWS_DEFAULT_REGION`, `AWS_ENDPOINT_URL` (an S3-compatible service; with `http://`
    /// also `AWS_ALLOW_HTTP=true`), the web-identity and container-credential variables.
    /// Without keys it asks the instance metadata service. Shared credential files and
    /// `AWS_PROFILE` are not read.
    ///
    /// GCS (`gs://`): the `GOOGLE_*` variables that `object_store` knows
    /// (`GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_SERVICE_ACCOUNT`, `GOOGLE_SERVICE_ACCOUNT_KEY`,
    /// `GOOGLE_BASE_URL`), then the application default credentials and the metadata server.
    ///
    /// Values are handed to `object_store` and never printed or logged here.
    pub fn open(
        location: &str,
        env: impl IntoIterator<Item = (String, String)>,
        options: &StoreOptions,
    ) -> Result<Self, Error> {
        let url = match url::Url::parse(location) {
            Ok(url) if url.scheme().len() > 1 => url,
            _ => {
                let dir = std::path::absolute(location)?;
                std::fs::create_dir_all(&dir)?;
                url::Url::from_directory_path(&dir).map_err(|_| format!("bad store path {location}"))?
            }
        };
        let (scheme, root) = object_store::ObjectStoreScheme::parse(&url)?;
        let _ = (&env, options); // used only by the cloud arms, which a local-only build leaves out
        let store: Arc<dyn ObjectStore> = match scheme {
            object_store::ObjectStoreScheme::Local => {
                std::fs::create_dir_all(url.to_file_path().map_err(|_| format!("bad store URL {location}"))?)?;
                Arc::new(object_store::local::LocalFileSystem::new().with_fsync(options.fsync))
            }
            #[cfg(feature = "s3")]
            object_store::ObjectStoreScheme::AmazonS3 => {
                use object_store::aws::AmazonS3Builder;
                let mut builder = AmazonS3Builder::new()
                    .with_url(url.as_str())
                    .with_retry(retry_config(options));
                let settings = provider_env(env, "AWS_");
                let setting = |name: &str| {
                    settings
                        .iter()
                        .find(|(key, _)| key == name)
                        .map(|(_, value)| value.as_str())
                };
                let plain_endpoint = ["aws_endpoint_url_s3", "aws_endpoint_url", "aws_endpoint"]
                    .into_iter()
                    .find_map(setting)
                    .is_some_and(|endpoint| endpoint.starts_with("http://"));
                // The values `object_store` itself reads as true: 1, true, on, yes, y (any case).
                let allowed = setting("aws_allow_http").is_some_and(|value| {
                    ["1", "true", "on", "yes", "y"]
                        .iter()
                        .any(|yes| value.eq_ignore_ascii_case(yes))
                });
                if plain_endpoint && !allowed {
                    return Err(
                        "the S3 endpoint (AWS_ENDPOINT_URL) is http://, which needs AWS_ALLOW_HTTP=true".into(),
                    );
                }
                for (key, value) in settings {
                    if let Ok(key) = key.parse() {
                        builder = builder.with_config(key, value);
                    }
                }
                Arc::new(builder.build()?)
            }
            #[cfg(feature = "gcs")]
            object_store::ObjectStoreScheme::GoogleCloudStorage => {
                use object_store::gcp::GoogleCloudStorageBuilder;
                let mut builder = GoogleCloudStorageBuilder::new()
                    .with_url(url.as_str())
                    .with_retry(retry_config(options));
                for (key, value) in provider_env(env, "GOOGLE_") {
                    if let Ok(key) = key.parse() {
                        builder = builder.with_config(key, value);
                    }
                }
                Arc::new(builder.build()?)
            }
            #[cfg(not(feature = "s3"))]
            object_store::ObjectStoreScheme::AmazonS3 => {
                return Err("this build of tensorquill-server has no S3 support (rebuild with --features s3)".into())
            }
            #[cfg(not(feature = "gcs"))]
            object_store::ObjectStoreScheme::GoogleCloudStorage => {
                return Err("this build of tensorquill-server has no GCS support (rebuild with --features gcs)".into())
            }
            _ => return Err("--store must be a directory, file://, s3:// or gs:// location".into()),
        };
        Ok(Self::new(store, root))
    }

    /// The store's ID, from `store.json` at its root, written first when there is none (L3). An
    /// existing `store.json` that names an ID is used on any backend. The write is a create that
    /// fails if the file exists (`PutMode::Create`: a hard link on local disk, `If-None-Match` on S3,
    /// a generation match on GCS), so two servers that start on an empty store at once both end with
    /// the one that was written first.
    ///
    /// A backend that cannot create conditionally (`NotImplemented`: S3 with `AWS_CONDITIONAL_PUT`
    /// set to `disabled`; none of the supported backends by default) gets no `store.json` written:
    /// the call fails with an error that says how to provision the ID or turn conditional writes on. Since Dec 4,
    /// 2026 such a backend can hold an ID but no part or scalars object (each is created only; `write_part`), so
    /// the error says that turning conditional writes on is needed to store anything.
    /// Until Nov 20, 2026 it wrote plainly and read back, and two servers starting at once could each
    /// read back their own ID and acknowledge two IDs for one store. A `store.json` that is not a store
    /// ID is an error, never replaced: replacing it would make every sender start its file again for
    /// nothing.
    pub async fn store_id(&self) -> Result<String, Error> {
        let id = self.store_id_unoffered().await?;
        self.offer(|| CatalogEvent::StoreId { store_id: id.clone() });
        Ok(id)
    }

    /// [`Storage::store_id`] before its event is offered.
    async fn store_id_unoffered(&self) -> Result<String, Error> {
        if let Some(id) = self.read_store_id().await? {
            return Ok(id);
        }
        let id = new_store_id()?;
        let created_at_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as u64);
        let document = serde_json::json!({"store_id": id, "created_at_ms": created_at_ms});
        let payload = || PutPayload::from(Bytes::from(serde_json::to_vec_pretty(&document).expect("JSON")));
        let path = self.store_file();
        let create = PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        match self.store.put_opts(&path, payload(), create).await {
            Ok(_) => return Ok(id),
            Err(object_store::Error::AlreadyExists { .. }) => {}
            Err(object_store::Error::NotImplemented { .. }) => return Err(no_conditional_create(&path).into()),
            Err(error) => return Err(error.into()),
        }
        self.read_store_id()
            .await?
            .ok_or_else(|| "store.json was written but cannot be read back".into())
    }

    /// The ID `store.json` names, none when there is no such file.
    async fn read_store_id(&self) -> Result<Option<String>, Error> {
        let bytes = match self.store.get(&self.store_file()).await {
            Ok(response) => response.bytes().await?,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let id = serde_json::from_slice::<serde_json::Value>(&bytes)
            .ok()
            .and_then(|document| document.get("store_id")?.as_str().map(String::from))
            .filter(|id| {
                !id.is_empty() && id.len() <= 128 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
            });
        match id {
            Some(id) => Ok(Some(id)),
            None => Err(format!(
                "{} at the store root does not name a store ID; move it away to let the server write a new one",
                STORE_FILE
            )
            .into()),
        }
    }

    fn store_file(&self) -> Path {
        self.root.clone().join(STORE_FILE)
    }

    /// Replaces `runs/<run_id>/watchdog.json`, the run's progress status. One `PUT`: a reader
    /// sees the old document or the new one, never a mixture, on local disk (`object_store`
    /// writes a temporary file and renames it), S3 and GCS alike.
    pub async fn write_status(&self, run_id: &str, document: &serde_json::Value) -> Result<(), Error> {
        let path = self.status_path(run_id);
        let bytes = Bytes::from(serde_json::to_vec_pretty(document)?);
        self.store.put(&path, PutPayload::from(bytes.clone())).await?;
        self.offer(|| CatalogEvent::Status {
            run_id: run_id.to_string(),
            document: bytes,
        });
        Ok(())
    }

    fn status_path(&self, run_id: &str) -> Path {
        self.root.clone().join("runs").join(run_id).join(STATUS_FILE)
    }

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

    /// `runs/<run_id>/watchdog.json` as it was last written, or none if it was never written or
    /// is not JSON.
    pub async fn read_status(&self, run_id: &str) -> Result<Option<serde_json::Value>, Error> {
        match self.store.get(&self.status_path(run_id)).await {
            Ok(response) => Ok(serde_json::from_slice(&response.bytes().await?).ok()),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// The rank's `incidents.json` as it was last written, or none if it was never written or is not
    /// JSON. Only tests read it.
    #[cfg(test)]
    pub async fn read_incidents(&self, run_id: &str, rank: i32) -> Result<Option<serde_json::Value>, Error> {
        match self.store.get(&self.rank_dir(run_id, rank).join(INCIDENTS_FILE)).await {
            Ok(response) => Ok(serde_json::from_slice(&response.bytes().await?).ok()),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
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

    /// Replaces `runs/<run_id>/run.json`, the run's manifest: its project, name and setup, as
    /// rank 0's sender gave it.
    pub async fn write_manifest(&self, run_id: &str, document: &serde_json::Value) -> Result<(), Error> {
        let path = self.manifest_path(run_id);
        let bytes = Bytes::from(serde_json::to_vec_pretty(document)?);
        self.store.put(&path, PutPayload::from(bytes.clone())).await?;
        self.offer(|| CatalogEvent::Manifest {
            run_id: run_id.to_string(),
            document: bytes,
        });
        Ok(())
    }

    fn manifest_path(&self, run_id: &str) -> Path {
        self.root.clone().join("runs").join(run_id).join(MANIFEST_FILE)
    }

    /// The rank's `incidents.json` as the text stored, or none if it was never written. For the judge's intake,
    /// which reads a report without building a tree of it (`judge::read_report`).
    pub async fn read_incidents_text(&self, run_id: &str, rank: i32) -> Result<Option<Bytes>, Error> {
        match self.store.get(&self.rank_dir(run_id, rank).join(INCIDENTS_FILE)).await {
            Ok(response) => Ok(Some(response.bytes().await?)),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Replaces `runs/<run_id>/rank=<rank>/incidents.json` with `text` as it is (a judge's report, one JSON object
    /// checked by the intake), one `PUT` as [`Storage::write_incidents`], and offers it to the catalog.
    pub async fn write_incidents_text(&self, run_id: &str, rank: i32, text: Bytes) -> Result<(), Error> {
        let path = self.rank_dir(run_id, rank).join(INCIDENTS_FILE);
        self.store.put(&path, PutPayload::from(text.clone())).await?;
        self.offer(|| CatalogEvent::Report {
            run_id: run_id.to_string(),
            rank,
            document: text,
        });
        Ok(())
    }

    /// Replaces `runs/<run_id>/rank=<rank>/incidents.json` with `document`, written as pretty JSON. The judge's
    /// reports are written as their text (`write_incidents_text`); this one is for tests and tools.
    pub async fn write_incidents(&self, run_id: &str, rank: i32, document: &serde_json::Value) -> Result<(), Error> {
        let path = self.rank_dir(run_id, rank).join(INCIDENTS_FILE);
        let bytes = Bytes::from(serde_json::to_vec_pretty(document)?);
        self.store.put(&path, PutPayload::from(bytes.clone())).await?;
        self.offer(|| CatalogEvent::Report {
            run_id: run_id.to_string(),
            rank,
            document: bytes,
        });
        Ok(())
    }

    fn rank_dir(&self, run_id: &str, rank: i32) -> Path {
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
    async fn list_parts(&self, run_id: &str, rank: i32) -> Result<Vec<StoredPart>, Error> {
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

    /// The key, hash and place columns of one part or scalars object, read alone (a footer read and the column
    /// chunks of those columns, through Parquet's async reader): `attempt`, `step` (a part) or `seq` (a scalars
    /// object), `record_sha256` and `source_start`, `source_end`, `source_line`, `source_lines`. An object without
    /// the hash or place columns (every part stored before the proof) gives its keys with `hashed` or `placed` false
    /// and the columns it lacks in `missing`. An object without an `attempt` column takes its folder's attempt. An
    /// object whose name is neither a part's nor a scalars object's, or whose key or proof column has another type, is
    /// an error that names it.
    pub async fn part_proofs(&self, location: &Path) -> Result<PartProofs, Error> {
        proofs::read(self.store.clone(), location, None).await
    }

    /// [`Storage::part_proofs`] of an object whose size the caller knows (a HEAD it has just made, round 6 of lane
    /// S2): no second HEAD.
    pub(crate) async fn part_proofs_sized(&self, location: &Path, size: Option<u64>) -> Result<PartProofs, Error> {
        proofs::read(self.store.clone(), location, size).await
    }
}

/// [`Storage::part_proofs`]: an object's key, hash and place columns, read alone.
mod proofs;

/// The name every object of scalar-only rows starts with (section 4.5).
pub const SCALARS_PREFIX: &str = "scalars-";

/// The column that numbers a scalar-only row within its attempt.
const SEQ: &str = "seq";

/// The run's status, `runs/<run_id>/watchdog.json`, and its manifest, `runs/<run_id>/run.json`.
pub const STATUS_FILE: &str = "watchdog.json";
pub const MANIFEST_FILE: &str = "run.json";

#[cfg(test)]
mod staging_tests;

#[cfg(test)]
mod tests;
