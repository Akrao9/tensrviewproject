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

use bytes::Bytes;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload};

use crate::catalog::events::{CatalogEvent, CatalogEvents};

mod attempts;
mod create;
mod documents;
mod footer;
mod listing;
mod names;
mod staging;

pub use attempts::{AttemptEntry, AttemptOrder, PlacedBy, ATTEMPTS_FILE};
pub use create::{CreateRefused, Created, Outcome, PROBE_PREFIX};
pub use documents::{INCIDENTS_FILE, MANIFEST_FILE, STATUS_FILE};
pub(crate) use footer::{leaf_index, FooterSuffixFetch, ObjectFile, FOOTER_PREFETCH_BYTES};
pub use listing::{ObjectFamily, RankObject, StoredPart, StoredParts};
pub(crate) use names::{attempt_of, is_part, is_scalars, name_seqs, name_steps};
pub use proofs::{PartProofs, ProofPlace, ProofRow, PLACE_COLUMNS, RECORD_SHA256};
pub use staging::{remove_staging, staged_object, StagingSwept};

#[cfg(test)]
use arrow::record_batch::RecordBatch;
#[cfg(test)]
use futures::TryStreamExt;
#[cfg(test)]
use names::{name_max_step, name_min_step};
#[cfg(test)]
use object_store::{GetOptions, GetRange};
#[cfg(test)]
use parquet::arrow::ArrowWriter;
#[cfg(test)]
use parquet::file::properties::WriterProperties;
#[cfg(test)]
use staging::Written;
#[cfg(test)]
use std::ops::Range;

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

/// The file at the store root that names the store (L3, decided by the author on Nov 20, 2026):
/// `{"store_id": "<32 lowercase hex digits>", "created_at_ms": <Unix milliseconds>}`. Written once,
/// by the first server to find none, and returned with every acknowledgement, so a sender can tell
/// a store wiped and recreated behind the same address from the one its offset was saved against.
pub const STORE_FILE: &str = "store.json";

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

#[cfg(test)]
mod staging_tests;

#[cfg(test)]
mod tests;
