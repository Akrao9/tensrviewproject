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

use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, TryFutureExt, TryStreamExt};
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectMeta, ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::async_reader::{MetadataFetch, MetadataSuffixFetch};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, ZstdLevel};
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::properties::WriterProperties;
use parquet::file::statistics::Statistics;

use crate::catalog::events::{CatalogEvent, CatalogEvents};

/// The first read from the end of a part. The server's own parts have footers of about
/// 7.2 to 7.7 KiB (measured Nov 14, 2026 on router-only and full captures), and longer
/// statistics or more columns make them grow; 64 KiB leaves room and stays small next to
/// a part. A larger footer costs a second read, never a wrong answer.
pub(crate) const FOOTER_PREFETCH_BYTES: usize = 64 * 1024;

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

/// Why a create-only write of a part or a scalars object was refused ([`Storage::write_part`],
/// [`Storage::write_scalars`]). Returned inside the crate's boxed [`Error`], so a caller tells it from a store
/// error with `error.downcast_ref::<CreateRefused>()`. Nothing was written or replaced in either case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateRefused {
    /// An object of that name is stored and holds other rows than those written (compared as decoded rows, not
    /// as file bytes): other values, fewer or more rows, or other columns. `said` is the sentence.
    Differs {
        location: Path,
        family: ObjectFamily,
        said: String,
    },
    /// The store answered that it cannot create an object only when none of its name exists (`NotImplemented`
    /// to `PutMode::Create`, as S3 with conditional puts turned off does). [`Storage::probe_create_only`] at the
    /// start keeps a server off such a store; this is what a write says if it meets one anyway.
    NotSupported { location: Path, said: String },
}

impl std::fmt::Display for CreateRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CreateRefused::Differs { said, .. } | CreateRefused::NotSupported { said, .. } => f.write_str(said),
        }
    }
}

impl std::error::Error for CreateRefused {}

/// What a create-only write found under the object's name ([`Storage::create_part`], [`Storage::create_scalars`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// No object had the name: these rows are stored now.
    New,
    /// An object of the name holds the same rows: an earlier put of them landed (a put that reported failure
    /// after the store had committed it, tried again). Nothing was written.
    Same,
    /// An object of the name holds other rows; nothing was written or replaced.
    Differs(CreateRefused),
}

/// A create-only write's result: the object's name, what was found, and the object's rows and bytes as stored
/// (for `Same` and `Differs`, those of the object already there).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Created {
    pub location: Path,
    pub outcome: Outcome,
    pub rows: u64,
    pub bytes: u64,
    /// Whether the rows written have the `record_sha256` column (the ledger's `hashed`).
    pub hashed: bool,
}

/// The place of a record in its source, from a part's four place columns (contract point 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofPlace {
    pub start: i64,
    pub end: i64,
    pub line: i32,
    pub lines: i32,
}

/// One row of a part or scalars object as [`Storage::part_proofs`] reads it: its key, and its hash and place
/// where the object has them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofRow {
    pub attempt: i64,
    /// The row's step (a part) or `seq` (a scalars object); none for a row whose key column is null.
    pub key: Option<i64>,
    pub sha256: Option<[u8; 32]>,
    pub place: Option<ProofPlace>,
}

/// The key, hash and place columns of one stored object, in row order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartProofs {
    pub location: Path,
    pub family: ObjectFamily,
    pub rows: Vec<ProofRow>,
    /// Whether the object has the `record_sha256` column (every part stored before Dec 2026 has not).
    pub hashed: bool,
    /// Whether the object has all four place columns.
    pub placed: bool,
    /// The columns of `attempt`, `record_sha256`, `source_start`, `source_end`, `source_line` and `source_lines` the
    /// object does not have (`attempt` also when it is not Int64; the folder's attempt is then taken), in that
    /// order: empty for an object written with the proof.
    pub missing: Vec<&'static str>,
}

/// The file at the store root that names the store (L3, decided by the author on Nov 20, 2026):
/// `{"store_id": "<32 lowercase hex digits>", "created_at_ms": <Unix milliseconds>}`. Written once,
/// by the first server to find none, and returned with every acknowledgement, so a sender can tell
/// a store wiped and recreated behind the same address from the one its offset was saved against.
pub const STORE_FILE: &str = "store.json";

/// The file beside a rank's parts that keeps the order of its attempts (contract 1, decided Nov 19,
/// 2026): `runs/<run_id>/rank=<rank>/attempts.json`.
pub const ATTEMPTS_FILE: &str = "attempts.json";

/// The rank's report: `runs/<run_id>/rank=<rank>/incidents.json`, what the judge found (through the judge's
/// intake), or, in a store written before Nov 30, 2026, what the server's own detectors found.
pub const INCIDENTS_FILE: &str = "incidents.json";

/// How an attempt got its place in a rank's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacedBy {
    /// Its own process named it: a heartbeat's `attempt`, or a batch's `sender_attempt`.
    Claim,
    /// Only its rows were seen (a backlog sent by a later process, or a process the server never heard).
    Rows,
    /// It was in the store before the store kept an order: numeric order among such attempts.
    Store,
}

impl PlacedBy {
    pub fn as_str(self) -> &'static str {
        match self {
            PlacedBy::Claim => "claim",
            PlacedBy::Rows => "rows",
            PlacedBy::Store => "store",
        }
    }

    fn parse(word: &str) -> Option<Self> {
        match word {
            "claim" => Some(PlacedBy::Claim),
            "rows" => Some(PlacedBy::Rows),
            "store" => Some(PlacedBy::Store),
            _ => None,
        }
    }
}

/// One attempt in a rank's order. `first_seen_ms` is for people to read; it never orders anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttemptEntry {
    pub attempt: i64,
    pub by: PlacedBy,
    pub first_seen_ms: i64,
}

/// The attempts of one rank, oldest first (contract 1). The newest owns the rank's live progress.
/// An attempt is placed once and never moves: one its own process claims goes after every attempt
/// known; one seen only in rows goes just before the attempt whose process sent them. When the
/// sender named none (every SDK before Nov 19, 2026), nothing but the attempt's number says whether
/// its rows are a backlog or a new process whose first beat has not arrived: it is the session's
/// start time, so a number above the newest's goes after it (the job started again; until then a
/// new attempt whose rows beat its first heartbeat lost the rank for good) and any other just
/// before it (a backlog). Otherwise attempt numbers order nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AttemptOrder {
    pub entries: Vec<AttemptEntry>,
    /// The order is the one in the store's `attempts.json`. False for a rank whose store has no
    /// such file yet (stored before contract 1, or nothing stored): written at the first placement.
    pub on_disk: bool,
}

impl AttemptOrder {
    /// The attempts already stored for a rank with no `attempts.json`: numeric order, except
    /// `owner`, the attempt a restored status names as the rank's own, which goes last (the server
    /// last saw it live; a replacement with a lower number than its predecessor is one).
    pub fn legacy(stored: &[i64], owner: Option<i64>) -> Self {
        let mut attempts: Vec<i64> = stored
            .iter()
            .copied()
            .filter(|attempt| Some(*attempt) != owner)
            .collect();
        attempts.sort_unstable();
        attempts.dedup();
        attempts.extend(owner);
        Self {
            entries: attempts
                .into_iter()
                .map(|attempt| AttemptEntry {
                    attempt,
                    by: PlacedBy::Store,
                    first_seen_ms: 0,
                })
                .collect(),
            on_disk: false,
        }
    }

    pub fn attempts(&self) -> Vec<i64> {
        self.entries.iter().map(|entry| entry.attempt).collect()
    }

    pub fn newest(&self) -> Option<i64> {
        self.entries.last().map(|entry| entry.attempt)
    }

    pub fn position(&self, attempt: i64) -> Option<usize> {
        self.entries.iter().position(|entry| entry.attempt == attempt)
    }

    pub fn contains(&self, attempt: i64) -> bool {
        self.position(attempt).is_some()
    }

    /// Places an attempt its own process named. True when it was not known.
    pub fn place_claim(&mut self, attempt: i64, now_ms: i64) -> bool {
        if self.contains(attempt) {
            return false;
        }
        self.entries.push(AttemptEntry {
            attempt,
            by: PlacedBy::Claim,
            first_seen_ms: now_ms,
        });
        true
    }

    /// Places an attempt seen in rows that `sender` sent (the stream's `sender_attempt`, none from
    /// an older sender). True when it was not known.
    pub fn place_rows(&mut self, attempt: i64, sender: Option<i64>, now_ms: i64) -> bool {
        if self.contains(attempt) {
            return false;
        }
        let entry = AttemptEntry {
            attempt,
            by: PlacedBy::Rows,
            first_seen_ms: now_ms,
        };
        let at = match (sender.and_then(|sender| self.position(sender)), self.entries.last()) {
            (Some(at), _) => at,
            (None, Some(newest)) if attempt < newest.attempt => self.entries.len() - 1,
            (None, _) => self.entries.len(),
        };
        self.entries.insert(at, entry);
        true
    }

    /// Places the attempts of `stored` that the order does not list, as a reader of the store takes
    /// them: just before the newest listed attempt, whatever placed it, by number among such; with no
    /// attempt listed, by number. This is the rule of Python's reader (`evidence._attempt_place`),
    /// so both engines read one store in one order (BUG-08, wave AO). Attempt numbers order nothing
    /// else here (contract 1). Until then the reader used `place_rows` with no sender, the live rule
    /// for rows of a sender older than claims, which puts an attempt numbered above the newest after
    /// it: a clock ahead then made an earlier attempt the newest for the Rust reader alone.
    pub fn place_unlisted(&mut self, stored: &[i64]) {
        let mut unlisted: Vec<i64> = stored
            .iter()
            .copied()
            .filter(|attempt| !self.contains(*attempt))
            .collect();
        unlisted.sort_unstable();
        unlisted.dedup();
        let at = self.entries.len().saturating_sub(1);
        self.entries.splice(
            at..at,
            unlisted.into_iter().map(|attempt| AttemptEntry {
                attempt,
                by: PlacedBy::Rows,
                first_seen_ms: 0,
            }),
        );
    }

    /// What reports say of the order: `first_seen` when the store's file has kept it from the
    /// start, `numeric` when the store has no file, `numeric_then_first_seen` when the file began
    /// with attempts stored before it.
    pub fn kind(&self) -> &'static str {
        if !self.on_disk {
            "numeric"
        } else if self.entries.iter().any(|entry| entry.by == PlacedBy::Store) {
            "numeric_then_first_seen"
        } else {
            "first_seen"
        }
    }

    pub fn to_json(&self, run_id: &str, rank: i32) -> serde_json::Value {
        serde_json::json!({
            "schema_version": 1,
            "run_id": run_id,
            "rank": rank,
            "attempts": self.entries.iter().map(|entry| serde_json::json!({
                "attempt": entry.attempt,
                "by": entry.by.as_str(),
                "first_seen_ms": entry.first_seen_ms,
            })).collect::<Vec<_>>(),
        })
    }

    /// The order an `attempts.json` holds; `None` when it is not one (another schema, an attempt
    /// twice, a field missing).
    pub fn from_json(document: &serde_json::Value) -> Option<Self> {
        if document["schema_version"] != 1 {
            return None;
        }
        let mut order = Self {
            entries: Vec::new(),
            on_disk: true,
        };
        for entry in document["attempts"].as_array()? {
            let attempt = entry["attempt"].as_i64()?;
            if order.contains(attempt) {
                return None;
            }
            order.entries.push(AttemptEntry {
                attempt,
                by: PlacedBy::parse(entry["by"].as_str()?)?,
                first_seen_ms: entry["first_seen_ms"].as_i64().unwrap_or(0),
            });
        }
        Some(order)
    }
}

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

    /// The attempts a rank has parts of, in numeric order, each once.
    pub async fn stored_attempts(&self, run_id: &str, rank: i32) -> Result<Vec<i64>, Error> {
        Ok(distinct_attempts(&self.list_parts(run_id, rank).await?))
    }

    /// The attempts a rank has rows of, in numeric order, each once: those with parts and those with
    /// `scalars-*` objects (section 4.5), so an attempt that logged only scalar-only records is one
    /// of the rank's attempts in its order (BUG-08, wave AO; until then a folder holding only such
    /// objects was not, and a store read in numeric order left it out of the order the server then
    /// wrote, where Python's reader places it by number). The parts alone are still what
    /// `rank_parts` and `max_step` read (D8).
    pub async fn attempts_with_rows(&self, run_id: &str, rank: i32) -> Result<Vec<i64>, Error> {
        let dir = self.rank_dir(run_id, rank);
        let objects: Vec<_> = self.store.list(Some(&dir)).try_collect().await?;
        let mut attempts: Vec<i64> = objects
            .iter()
            .filter(|object| is_part(&object.location) || is_scalars(&object.location))
            .map(|object| attempt_of(&dir, &object.location))
            .collect();
        attempts.sort_unstable();
        attempts.dedup();
        Ok(attempts)
    }

    fn attempts_path(&self, run_id: &str, rank: i32) -> Path {
        self.rank_dir(run_id, rank).join(ATTEMPTS_FILE)
    }

    /// The rank's `attempts.json` (contract 1), `None` when there is none. A file that cannot be
    /// read as one is logged and taken as none: the rank is then read in numeric order, as a store
    /// written before the file existed, rather than refused for good.
    pub async fn read_attempts(&self, run_id: &str, rank: i32) -> Result<Option<AttemptOrder>, Error> {
        match self.store.get(&self.attempts_path(run_id, rank)).await {
            Ok(response) => {
                let bytes = response.bytes().await?;
                let order = serde_json::from_slice(&bytes)
                    .ok()
                    .and_then(|document| AttemptOrder::from_json(&document));
                if order.is_none() {
                    crate::say_err!(
                        "tensorquill-server: {ATTEMPTS_FILE} of {run_id} rank {rank} cannot be read; its attempts are taken in numeric order"
                    );
                }
                Ok(order)
            }
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Replaces the rank's `attempts.json` with `order`.
    pub async fn write_attempts(&self, run_id: &str, rank: i32, order: &AttemptOrder) -> Result<(), Error> {
        let bytes = Bytes::from(serde_json::to_vec_pretty(&order.to_json(run_id, rank))?);
        self.store
            .put(&self.attempts_path(run_id, rank), PutPayload::from(bytes.clone()))
            .await?;
        self.offer(|| CatalogEvent::Attempts {
            run_id: run_id.to_string(),
            rank,
        });
        Ok(())
    }

    /// The order of a rank's attempts, oldest first, as every reader of the store takes it: its
    /// `attempts.json`, with any attempt stored but not in the file just before the newest, by number
    /// among such (`AttemptOrder::place_unlisted`). With no file, the stored attempts in numeric
    /// order (`kind` says `numeric`). The stored attempts are those with parts or `scalars-*`
    /// objects (`attempts_with_rows`).
    pub async fn attempt_order(&self, run_id: &str, rank: i32) -> Result<AttemptOrder, Error> {
        let stored = self.attempts_with_rows(run_id, rank).await?;
        self.order_of(run_id, rank, stored).await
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

    /// `attempt_order` for attempts already listed.
    async fn order_of(&self, run_id: &str, rank: i32, stored: Vec<i64>) -> Result<AttemptOrder, Error> {
        Ok(match self.read_attempts(run_id, rank).await? {
            Some(mut order) => {
                order.place_unlisted(&stored);
                order
            }
            None => AttemptOrder::legacy(&stored, None),
        })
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

    /// Writes `batches` as one immutable part, `attempt=<a>/part-<min_step:08>-<max_step:08>.parquet`, and returns its
    /// path. All batches share a schema. The part is created only if no object has its name ([`Storage::create_part`]):
    /// one met there that holds the same rows is these rows stored by an earlier put and is `Ok`; one that holds other
    /// rows is the error [`CreateRefused::Differs`], and the stored part stays as it was. Until Dec 4, 2026 this was a
    /// plain put, and a second write of a name replaced the part, also with other values or fewer rows.
    pub async fn write_part(
        &self,
        run_id: &str,
        rank: i32,
        attempt: i64,
        batches: &[RecordBatch],
        min_step: i64,
        max_step: i64,
    ) -> Result<Path, Error> {
        let created = self
            .create_part(run_id, rank, attempt, batches, min_step, max_step)
            .await?;
        created.into_written()
    }

    /// Writes `batches`, scalar-only rows of one attempt whose `seq` rises from `first_seq` to
    /// `last_seq`, as `attempt=<a>/scalars-<first_seq:08>-<last_seq:08>.parquet` (`WAVE_AL_CONTRACT.md`
    /// section 4.5), and returns its path. All batches share a schema.
    ///
    /// The object is created only if there is none of that name ([`Storage::create_scalars`]), so a stored object is
    /// never replaced. A create that meets an existing object compares its rows with these: the same rows are these
    /// rows stored (a `PUT` that reported failure after storing them, tried again under the same name), and `Ok`;
    /// other rows are the error [`CreateRefused::Differs`], and the caller keeps the rows. Until Dec 4, 2026 only the
    /// first and last `seq` were compared, so changed values or a missing middle row passed; and a backend that
    /// cannot create conditionally was asked whether the object existed and then written plainly, which is now the
    /// error [`CreateRefused::NotSupported`].
    pub async fn write_scalars(
        &self,
        run_id: &str,
        rank: i32,
        attempt: i64,
        batches: &[RecordBatch],
        first_seq: i64,
        last_seq: i64,
    ) -> Result<Path, Error> {
        let created = self
            .create_scalars(run_id, rank, attempt, batches, first_seq, last_seq)
            .await?;
        created.into_written()
    }

    /// Writes `batches` as one part, created only if no object has its name, and says what it found there
    /// ([`Outcome`]): `New`, `Same` (an earlier put of these rows landed) or `Differs` (nothing written). The
    /// catalog is offered the part for `New` and `Same`. An error is a store error, or
    /// [`CreateRefused::NotSupported`] for a backend that cannot create conditionally.
    pub async fn create_part(
        &self,
        run_id: &str,
        rank: i32,
        attempt: i64,
        batches: &[RecordBatch],
        min_step: i64,
        max_step: i64,
    ) -> Result<Created, Error> {
        let path = self
            .attempt_dir(run_id, rank, attempt)
            .join(format!("part-{min_step:08}-{max_step:08}.parquet"));
        let these = format!("step {min_step} to {max_step}");
        let created = self.create_object(&path, ObjectFamily::Part, batches, &these).await?;
        if !matches!(created.outcome, Outcome::Differs(_)) {
            self.offer(|| CatalogEvent::Part {
                run_id: run_id.to_string(),
                rank,
                attempt,
                key: path.to_string(),
                last_step: max_step,
            });
        }
        Ok(created)
    }

    /// Writes `batches` as one scalars object, created only if no object has its name, and says what it found there
    /// ([`Outcome`]), as [`Storage::create_part`] does. The catalog is offered the object for `New`
    /// and `Same`.
    pub async fn create_scalars(
        &self,
        run_id: &str,
        rank: i32,
        attempt: i64,
        batches: &[RecordBatch],
        first_seq: i64,
        last_seq: i64,
    ) -> Result<Created, Error> {
        let path = self
            .attempt_dir(run_id, rank, attempt)
            .join(format!("{SCALARS_PREFIX}{first_seq:08}-{last_seq:08}.parquet"));
        let these = format!("seq {first_seq} to {last_seq}");
        let created = self
            .create_object(&path, ObjectFamily::Scalars, batches, &these)
            .await?;
        if matches!(created.outcome, Outcome::Differs(_)) {
            return Ok(created);
        }
        self.offer(|| CatalogEvent::Scalars {
            run_id: run_id.to_string(),
            rank,
            attempt,
            key: path.to_string(),
        });
        Ok(created)
    }

    /// Creates the object `path` of `family` from `batches` (`PutMode::Create`: a hard link on local disk,
    /// `If-None-Match: *` on S3, a generation match on GCS). On `AlreadyExists` the stored object is read and its
    /// rows compared with these, decoded from the bytes this write would have stored so that both sides go through
    /// the same Parquet round trip: names, types and values of every column, row by row (a NaN equals itself, as
    /// Arrow compares values by their bits). `these` says the rows' range in the refusal.
    async fn create_object(
        &self,
        path: &Path,
        family: ObjectFamily,
        batches: &[RecordBatch],
        these: &str,
    ) -> Result<Created, Error> {
        let bytes = Bytes::from(parquet_bytes(batches)?);
        let rows: u64 = batches.iter().map(|batch| batch.num_rows() as u64).sum();
        let hashed = batches
            .first()
            .is_some_and(|batch| batch.schema().field_with_name(RECORD_SHA256).is_ok());
        let create = PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        match self.store.put_opts(path, PutPayload::from(bytes.clone()), create).await {
            Ok(_) => {
                return Ok(Created {
                    location: path.clone(),
                    outcome: Outcome::New,
                    rows,
                    bytes: bytes.len() as u64,
                    hashed,
                })
            }
            Err(object_store::Error::AlreadyExists { .. }) => {}
            Err(object_store::Error::NotImplemented { .. }) => {
                return Err(Box::new(CreateRefused::NotSupported {
                    location: path.clone(),
                    said: format!(
                        "cannot write {path}: the store cannot create an object only when no object of its name \
                         exists (a conditional create is not supported), and the server never replaces a stored \
                         part or scalars object; on S3 turn conditional puts on (AWS_CONDITIONAL_PUT=etag, its \
                         default, on a service that honours If-None-Match), or keep the store on a local filesystem \
                         with hard links"
                    ),
                }))
            }
            Err(error) => return Err(error.into()),
        }
        let stored = self.store.get(path).await?.bytes().await?;
        let stored_size = stored.len() as u64;
        let (held, stored_rows) = match decode_whole(stored) {
            Ok(held) => {
                let count = held.num_rows() as u64;
                (Ok(held), count)
            }
            Err(error) => (Err(error), 0),
        };
        let written = decode_whole(bytes)?;
        let differs = match &held {
            Ok(held) => rows_differ(held, &written),
            Err(error) => Some(format!("it cannot be read as Parquet: {error}")),
        };
        let outcome = match differs {
            None => Outcome::Same,
            Some(reason) => {
                let holds = match family {
                    ObjectFamily::Part => "other rows".to_string(),
                    ObjectFamily::Scalars => held.as_ref().ok().and_then(|held| key_range(held, SEQ)).map_or_else(
                        || "no seq".to_string(),
                        |(first, last)| format!("seq {first} to {last}"),
                    ),
                };
                Outcome::Differs(CreateRefused::Differs {
                    location: path.clone(),
                    family,
                    said: format!(
                        "{path} already exists and holds {holds}, not these rows of {these} ({reason}); the rows \
                         are kept and nothing is replaced"
                    ),
                })
            }
        };
        Ok(Created {
            location: path.clone(),
            outcome,
            rows: stored_rows,
            bytes: stored_size,
            hashed,
        })
    }

    /// Whether the store refuses to create an object whose name is taken, which every part, scalars object and
    /// ledger entry is written by: one probe object, `create-probe-<32 hex digits>.json` at the store's root, is
    /// created twice under one fresh name, and the store passes only if the first create succeeds and the second is
    /// refused with `AlreadyExists`. The probe is removed afterwards when the store lets it be (a removal that fails
    /// is not an error: the object is a few bytes, and a later sweep of staging files never takes it for one).
    ///
    /// Fails with one sentence that says why and the way out for a store that answers `NotImplemented` (S3 with
    /// conditional puts off), for one whose second create succeeds (a service that ignores `If-None-Match`, or the
    /// GCS emulator, which ignores the generation precondition), and for a local filesystem whose hard link fails (an
    /// exFAT volume answered "Unable to rename file: Operation not supported" on Dec 4, 2026). Any other error is the
    /// store's own, said as such. Meant for the start, before the first write; nothing calls it yet.
    pub async fn probe_create_only(&self) -> Result<(), Error> {
        let name = format!("{PROBE_PREFIX}{}.json", new_store_id()?);
        let path = self.root.clone().join(name.as_str());
        let create = || PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        let payload = || PutPayload::from(Bytes::from_static(b"{\"probe\": \"tensorquill-server\"}"));
        let first = self.store.put_opts(&path, payload(), create()).await;
        let second = match first {
            Ok(_) => Some(self.store.put_opts(&path, payload(), create()).await),
            Err(_) => None,
        };
        // Removed on every way out, also when the first create's reply was lost after it landed: a probe left
        // behind is harmless, but not to be left on purpose. A removal that fails is not said.
        let _ = self.store.delete(&path).await;
        let second = match (first, second) {
            (Err(error), _) => return Err(probe_refusal(&path, error).into()),
            (Ok(_), Some(second)) => second,
            (Ok(_), None) => unreachable!("a second create follows a first that succeeded"),
        };
        match second {
            Err(object_store::Error::AlreadyExists { .. }) => Ok(()),
            Ok(_) => Err(format!(
                "the store let a second create of the probe {path} succeed over the first, so it cannot keep a stored \
                 part from being replaced (a service that ignores If-None-Match, or the GCS emulator, which ignores \
                 the generation precondition, does this): use a service that honours conditional writes (on S3 \
                 AWS_CONDITIONAL_PUT=etag on one that honours If-None-Match) or a local filesystem with hard links"
            )
            .into()),
            Err(error) => Err(probe_refusal(&path, error).into()),
        }
    }

    /// Creates the ledger entry at `path` from `bytes` (`PutMode::Create`), for `ledger.rs`, so that every object under
    /// an attempt's folder is written here: true when it is created, false when an object of that name exists (its
    /// caller reads it). A backend that cannot create conditionally is [`CreateRefused::NotSupported`].
    pub(crate) async fn create_ledger_entry(&self, path: &Path, bytes: Bytes) -> Result<bool, Error> {
        let create = PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        match self.store.put_opts(path, PutPayload::from(bytes), create).await {
            Ok(_) => Ok(true),
            Err(object_store::Error::AlreadyExists { .. }) => Ok(false),
            Err(object_store::Error::NotImplemented { .. }) => Err(Box::new(CreateRefused::NotSupported {
                location: path.clone(),
                said: format!(
                    "cannot write the ledger entry {path}: the store cannot create an object only when no object of \
                     its name exists (a conditional create is not supported); on S3 turn conditional puts on \
                     (AWS_CONDITIONAL_PUT=etag, its default, on a service that honours If-None-Match), or keep the \
                     store on a local filesystem with hard links"
                ),
            })),
            Err(error) => Err(error.into()),
        }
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

    /// The highest step already stored for this attempt of this rank, from the `step` column statistics in
    /// the Parquet footers. Only the parts whose file name claims the highest last step are
    /// opened; a part whose name gives no step range is always opened.
    ///
    /// A failure of the listing is an error of the store, whatever its kind (lane S2, round 5, Dec 5, 2026): the
    /// caller answers UNAVAILABLE and keeps nothing, and the next batch lists again. Only the read of one named part's
    /// footer can find that part unreadable (`ledger::is_unreadable`, asked about that part alone): its name's last
    /// step is taken for it (a part whose name gives none adds nothing). Until round 5 the caller asked
    /// `is_unreadable` about whatever this returned, so a listing refused for permission (a folder of mode 644)
    /// read as an unreadable part, and the watermark came from another listing that had passed every object over:
    /// none, kept for the server's life, and rows stored twice.
    ///
    /// The parts are those [`rank_parts`](Self::rank_parts) lists (`part-*.parquet`),
    /// and no other file: a row that only some other file holds would be below the watermark,
    /// dropped by ingest, and never read (RS09, lane V7, Nov 19, 2026). A part whose footer has
    /// no statistics for the step column is read for its step column.
    pub async fn max_step(&self, run_id: &str, rank: i32, attempt: i64) -> Result<Option<i64>, Error> {
        let dir = self.attempt_dir(run_id, rank, attempt);
        let objects: Vec<_> = self.store.list(Some(&dir)).try_collect().await?;
        let mut named: Vec<(Option<i64>, Path, u64)> = objects
            .into_iter()
            .filter(|object| is_part(&object.location))
            .map(|object| (name_max_step(&object.location), object.location, object.size))
            .collect();
        let newest = named.iter().filter_map(|(step, _, _)| *step).max();
        named.retain(|(step, _, _)| step.is_none() || *step == newest);
        let mut max = None;
        for (step, path, size) in named {
            let held = match self.footer_max(&path, size, "step").await {
                Ok(held) => held,
                Err(error) if crate::ledger::is_unreadable(&path, error.as_ref()) => step,
                Err(error) => return Err(error),
            };
            max = max.max(held);
        }
        Ok(max)
    }

    /// The highest `seq` already stored for this attempt of this rank: its scalar-only rows' own
    /// watermark (`WAVE_AL_CONTRACT.md` section 4.5), from the names of the attempt's
    /// `scalars-<first>-<last>.parquet` objects, the highest last `seq` they name. An object whose
    /// name gives no `seq` range is read by its footer (the `seq` column's statistics, or the column
    /// itself without them), as `max_step` reads a part. None when the attempt has no such object. As in
    /// `max_step`, a failure of the listing is an error of the store, and only one named object's footer can be
    /// unreadable: such an object, whose name gives no range, adds nothing.
    pub async fn max_seq(&self, run_id: &str, rank: i32, attempt: i64) -> Result<Option<i64>, Error> {
        let dir = self.attempt_dir(run_id, rank, attempt);
        let objects: Vec<_> = self.store.list(Some(&dir)).try_collect().await?;
        let mut max = None;
        for object in objects.into_iter().filter(|object| is_scalars(&object.location)) {
            let held = match name_seqs(&object.location) {
                Some((_, last)) => Some(last),
                None => match self.footer_max(&object.location, object.size, SEQ).await {
                    Ok(held) => held,
                    Err(error) if crate::ledger::is_unreadable(&object.location, error.as_ref()) => None,
                    Err(error) => return Err(error),
                },
            };
            max = max.max(held);
        }
        Ok(max)
    }

    /// The highest value of the Int64 column `name` in the Parquet file at `path` of `size` bytes, from
    /// the row-group statistics in its footer, or from the column itself where they are missing; none
    /// when the file has no such column.
    async fn footer_max(&self, path: &Path, size: u64, name: &str) -> Result<Option<i64>, Error> {
        // The default PageIndexPolicy::Skip: the row-group statistics in the footer hold
        // the step range, so the page indexes, stored before the footer, are never fetched.
        // (Loading them after a suffix read sliced the wrong bytes before parquet 60.0,
        // arrow-rs#11207, fixed by #11208; the pinned 60.2.0 has the fix.)
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(FooterSuffixFetch {
                store: self.store.as_ref(),
                path,
                size,
            })
            .await?;
        let Some(column) = leaf_index(metadata.file_metadata().schema_descr(), name) else {
            return Ok(None);
        };
        let mut max = None;
        let mut complete = true;
        for row_group in metadata.row_groups() {
            match row_group.column(column).statistics() {
                Some(Statistics::Int64(stats)) if stats.max_opt().is_some() => {
                    max = max.max(stats.max_opt().copied());
                }
                // No statistics, or none for this row group (all its values null, which no
                // writer makes for a step, gives none too): its values are read.
                _ => complete = complete && row_group.num_rows() == 0,
            }
        }
        if !complete {
            max = max.max(self.highest_step(path, column).await?);
        }
        Ok(max)
    }

    /// The highest value in a part's Int64 column (leaf `column`, its step or `seq`), read alone.
    async fn highest_step(&self, path: &Path, column: usize) -> Result<Option<i64>, Error> {
        use arrow::array::{Array, Int64Array};
        let bytes = self.store.get(path).await?.bytes().await?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
        let mask = ProjectionMask::leaves(builder.parquet_schema(), [column]);
        let mut max = None;
        for batch in builder.with_projection(mask).build()? {
            let batch = batch?;
            if let Some(steps) = batch.column(0).as_any().downcast_ref::<Int64Array>() {
                max = max.max(steps.iter().flatten().max());
            }
        }
        Ok(max)
    }
}

/// The column of a record's SHA-256 (contract point 1): `FixedSizeBinary(32)`, nullable.
pub const RECORD_SHA256: &str = "record_sha256";

/// The four place columns (contract point 2), in the order [`PartProofs::missing`] names them after
/// [`RECORD_SHA256`].
pub const PLACE_COLUMNS: [&str; 4] = ["source_start", "source_end", "source_line", "source_lines"];

/// The name every probe object of [`Storage::probe_create_only`] starts with; the rest is 32 lowercase hex digits
/// and `.json`.
pub const PROBE_PREFIX: &str = "create-probe-";

/// Whether `name` is a probe object's: `create-probe-<32 lowercase hex digits>.json`.
fn is_probe(name: &str) -> bool {
    name.strip_prefix(PROBE_PREFIX)
        .and_then(|rest| rest.strip_suffix(".json"))
        .is_some_and(|hex| hex.len() == 32 && hex.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')))
}

impl Created {
    /// The location for `New` and `Same`; the refusal, boxed, for `Differs`: what `write_part` and
    /// `write_scalars` return.
    pub fn into_written(self) -> Result<Path, Error> {
        match self.outcome {
            Outcome::Differs(refused) => Err(Box::new(refused)),
            Outcome::New | Outcome::Same => Ok(self.location),
        }
    }
}

/// The rows of a Parquet file, every column, as one batch.
fn decode_whole(bytes: Bytes) -> Result<RecordBatch, Error> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    let schema = builder.schema().clone();
    let batches = builder.build()?.collect::<Result<Vec<_>, _>>()?;
    Ok(arrow::compute::concat_batches(&schema, &batches)?)
}

/// How `stored` differs from `written`, first difference only: other columns (by name and type), another number of
/// rows, or the first column and row whose values differ (Arrow's equality: nulls and values, floats by their bits).
/// None when they are the same rows.
fn rows_differ(stored: &RecordBatch, written: &RecordBatch) -> Option<String> {
    let columns = |batch: &RecordBatch| -> Vec<String> {
        batch
            .schema()
            .fields()
            .iter()
            .map(|field| format!("{} {}", field.name(), field.data_type()))
            .collect()
    };
    let (held, these) = (columns(stored), columns(written));
    if held != these {
        return Some(format!(
            "other columns: stored {}; written {}",
            held.join(", "),
            these.join(", ")
        ));
    }
    if stored.num_rows() != written.num_rows() {
        return Some(format!(
            "{} rows stored, {} written",
            stored.num_rows(),
            written.num_rows()
        ));
    }
    let schema = stored.schema();
    for (index, field) in schema.fields().iter().enumerate() {
        let (held, these) = (stored.column(index), written.column(index));
        if held.to_data() == these.to_data() {
            continue;
        }
        let row = (0..held.len())
            .find(|&row| held.slice(row, 1).to_data() != these.slice(row, 1).to_data())
            .unwrap_or(0);
        let key = [SEQ, "step"]
            .iter()
            .find_map(|name| key_at(written, name, row).map(|value| format!(", {name} {value}")))
            .unwrap_or_default();
        return Some(format!("column {} differs first at row {row}{key}", field.name()));
    }
    None
}

/// The value of the Int64 column `name` at `row`, if the batch has it and it is not null there.
fn key_at(batch: &RecordBatch, name: &str, row: usize) -> Option<i64> {
    use arrow::array::{Array, Int64Array};
    let column = batch.column_by_name(name)?.as_any().downcast_ref::<Int64Array>()?;
    (!column.is_null(row)).then(|| column.value(row))
}

/// The lowest and highest value of the Int64 column `name`; none without the column or a value in it.
fn key_range(batch: &RecordBatch, name: &str) -> Option<(i64, i64)> {
    use arrow::array::Int64Array;
    let column = batch.column_by_name(name)?.as_any().downcast_ref::<Int64Array>()?;
    let values = column.iter().flatten();
    values.fold(None, |range, value| {
        Some(range.map_or((value, value), |(low, high): (i64, i64)| {
            (low.min(value), high.max(value))
        }))
    })
}

/// The operating system's error number of the first `std::io::Error` in `error`'s chain of sources, itself included.
fn io_errno(error: &(dyn std::error::Error + 'static)) -> Option<i32> {
    let mut at: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = at {
        if let Some(io) = error.downcast_ref::<std::io::Error>() {
            return io.raw_os_error();
        }
        at = error.source();
    }
    None
}

/// The sentence of a probe that failed with `error`: why, and the way out.
fn probe_refusal(path: &Path, error: object_store::Error) -> String {
    match error {
        object_store::Error::NotImplemented { .. } => format!(
            "the store cannot create an object only when no object of its name exists (it answered the probe {path} \
             that a conditional create is not supported), and every part, scalars object and ledger entry is written \
             that way so that nothing stored is ever replaced: on S3 turn conditional puts on \
             (AWS_CONDITIONAL_PUT=etag, its default, on a service that honours If-None-Match), or keep the store on a \
             local filesystem with hard links"
        ),
        object_store::Error::Generic {
            store: "LocalFileSystem",
            ref source,
        } if source.to_string().starts_with("Unable to rename file") => {
            // `LocalFileSystem` gives this text for any failure of its hard link but an existing name: a filesystem
            // without hard links, and a refusal of permission alike. The operating system's error number, which its
            // error keeps as its source, tells them apart where it is there.
            let io = source
                .source()
                .and_then(|inner| inner.downcast_ref::<std::io::Error>())
                .or_else(|| source.downcast_ref::<std::io::Error>());
            match io.and_then(std::io::Error::raw_os_error) {
                Some(errno) if [libc::ENOTSUP, libc::EOPNOTSUPP, libc::ENOSYS].contains(&errno) => format!(
                    "the store's local filesystem has no hard links, which a create-only write needs (the probe \
                     {path} gave \"{source}\", as an exFAT volume did on Dec 4, 2026): keep the store on a \
                     filesystem with hard links, such as APFS, ext4 or XFS"
                ),
                Some(errno) if [libc::EACCES, libc::EROFS].contains(&errno) => format!(
                    "the server may not write the probe {path} in the store's folder (\"{source}\"): give the server's \
                     user write access to the store's folder, or keep the store where it may write"
                ),
                _ => format!(
                    "the store's local filesystem refused the hard link that a create-only write needs (the probe \
                     {path} gave \"{source}\"), either because it has no hard links (an exFAT volume answered so on \
                     Dec 4, 2026) or because the server may not write there: keep the store on a filesystem with hard \
                     links, such as APFS, ext4 or XFS, in a folder the server's user may write"
                ),
            }
        }
        // Any other step of a local put (the staging file, its folder) refused for permission or a read-only
        // filesystem, before any hard link is tried.
        object_store::Error::Generic {
            store: "LocalFileSystem",
            ref source,
        } if io_errno(source.as_ref()).is_some_and(|errno| [libc::EACCES, libc::EROFS].contains(&errno)) => format!(
            "the server may not write the probe {path} in the store's folder (\"{source}\"): give the server's user write \
             access to the store's folder, or keep the store where it may write"
        ),
        other => format!("the store could not be tried for create-only writes: the probe {path} gave {other}"),
    }
}

/// [`Storage::part_proofs`]: an object's key, hash and place columns, read alone.
mod proofs {
    use std::sync::Arc;

    use arrow::array::{Array, FixedSizeBinaryArray, Int32Array, Int64Array, RecordBatch};
    use futures::TryStreamExt;
    use object_store::path::Path;
    use object_store::{ObjectStore, ObjectStoreExt};
    use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};

    use super::{
        is_part, is_scalars, leaf_index, Error, ObjectFamily, ObjectFile, PartProofs, ProofPlace, ProofRow,
        PLACE_COLUMNS, RECORD_SHA256, SEQ,
    };

    /// The attempt of the folder an object is in (`attempt=<a>/<name>`), 0 when its folder is no attempt's.
    fn folder_attempt(location: &Path) -> i64 {
        let parts: Vec<_> = location.parts().collect();
        parts
            .len()
            .checked_sub(2)
            .and_then(|at| parts[at].as_ref().strip_prefix("attempt=")?.parse().ok())
            .unwrap_or(0)
    }

    /// The Int64 or Int32 column `name` of `batch`, by position in the projection; an error naming the object if
    /// it has another type.
    fn int64<'b>(batch: &'b RecordBatch, name: &str, location: &Path) -> Result<Option<&'b Int64Array>, Error> {
        match batch.column_by_name(name) {
            None => Ok(None),
            Some(column) => column
                .as_any()
                .downcast_ref::<Int64Array>()
                .map(Some)
                .ok_or_else(|| format!("{location}: its column {name} is {}, not Int64", column.data_type()).into()),
        }
    }

    fn int32<'b>(batch: &'b RecordBatch, name: &str, location: &Path) -> Result<Option<&'b Int32Array>, Error> {
        match batch.column_by_name(name) {
            None => Ok(None),
            Some(column) => column
                .as_any()
                .downcast_ref::<Int32Array>()
                .map(Some)
                .ok_or_else(|| format!("{location}: its column {name} is {}, not Int32", column.data_type()).into()),
        }
    }

    pub(super) async fn read(
        store: Arc<dyn ObjectStore>,
        location: &Path,
        size: Option<u64>,
    ) -> Result<PartProofs, Error> {
        let (family, key) = if is_part(location) {
            (ObjectFamily::Part, "step")
        } else if is_scalars(location) {
            (ObjectFamily::Scalars, SEQ)
        } else {
            return Err(format!("{location} is neither a part nor a scalars object").into());
        };
        // The object's size, for the footer's place: asked for (HEAD) unless the caller has just asked (round 6).
        let size = match size {
            Some(size) => size,
            None => store.head(location).await?.size,
        };
        let file = ObjectFile {
            store,
            path: location.clone(),
            size,
        };
        let builder = ParquetRecordBatchStreamBuilder::new(file).await?;
        let wanted: Vec<&str> = ["attempt", key, RECORD_SHA256]
            .into_iter()
            .chain(PLACE_COLUMNS)
            .collect();
        let schema = builder.parquet_schema();
        let leaves: Vec<usize> = wanted.iter().filter_map(|name| leaf_index(schema, name)).collect();
        let has = |name: &str| leaf_index(schema, name).is_some();
        if !has(key) {
            return Err(format!("{location} has no {key} column").into());
        }
        let hashed = has(RECORD_SHA256);
        let placed = PLACE_COLUMNS.iter().all(|name| has(name));
        let mut missing: Vec<&'static str> = std::iter::once(RECORD_SHA256)
            .chain(PLACE_COLUMNS)
            .filter(|name| !has(name))
            .collect();
        let has_attempt = has("attempt");
        let mask = ProjectionMask::leaves(schema, leaves);
        let batches: Vec<RecordBatch> = builder.with_projection(mask).build()?.try_collect().await?;
        let attempt_here = folder_attempt(location);
        // An `attempt` column that is absent or not Int64 is reported missing and the folder's attempt taken: the
        // folder names the attempt the object was written for, so nothing of the proof rests on the column.
        let attempt_typed = batches
            .first()
            .and_then(|batch| batch.column_by_name("attempt"))
            .map_or(has_attempt, |column| {
                column.as_any().downcast_ref::<Int64Array>().is_some()
            });
        if !has_attempt || !attempt_typed {
            missing.insert(0, "attempt");
        }
        let mut rows = Vec::new();
        for batch in &batches {
            let attempts = if attempt_typed {
                int64(batch, "attempt", location)?
            } else {
                None
            };
            let keys = int64(batch, key, location)?.ok_or_else(|| format!("{location} has no {key} column"))?;
            let shas = match batch.column_by_name(RECORD_SHA256) {
                None => None,
                Some(column) => Some(
                    column
                        .as_any()
                        .downcast_ref::<FixedSizeBinaryArray>()
                        .filter(|shas| shas.value_length() == 32)
                        .ok_or_else(|| {
                            format!(
                                "{location}: its column {RECORD_SHA256} is {}, not FixedSizeBinary(32)",
                                column.data_type()
                            )
                        })?,
                ),
            };
            let starts = int64(batch, PLACE_COLUMNS[0], location)?;
            let ends = int64(batch, PLACE_COLUMNS[1], location)?;
            let lines = int32(batch, PLACE_COLUMNS[2], location)?;
            let counts = int32(batch, PLACE_COLUMNS[3], location)?;
            for row in 0..batch.num_rows() {
                let attempt = attempts
                    .filter(|attempts| !attempts.is_null(row))
                    .map_or(attempt_here, |attempts| attempts.value(row));
                let sha256 = shas.filter(|shas| !shas.is_null(row)).map(|shas| {
                    let mut sha = [0u8; 32];
                    sha.copy_from_slice(shas.value(row));
                    sha
                });
                let place = match (starts, ends, lines, counts) {
                    (Some(starts), Some(ends), Some(lines), Some(counts))
                        if !(starts.is_null(row) || ends.is_null(row) || lines.is_null(row) || counts.is_null(row)) =>
                    {
                        Some(ProofPlace {
                            start: starts.value(row),
                            end: ends.value(row),
                            line: lines.value(row),
                            lines: counts.value(row),
                        })
                    }
                    _ => None,
                };
                rows.push(ProofRow {
                    attempt,
                    key: (!keys.is_null(row)).then(|| keys.value(row)),
                    sha256,
                    place,
                });
            }
        }
        Ok(PartProofs {
            location: location.clone(),
            family,
            rows,
            hashed,
            placed,
            missing,
        })
    }
}

/// The name every object of scalar-only rows starts with (section 4.5).
pub const SCALARS_PREFIX: &str = "scalars-";

/// The column that numbers a scalar-only row within its attempt.
const SEQ: &str = "seq";

/// `batches` as the bytes of one Parquet file, compressed as every part is.
fn parquet_bytes(batches: &[RecordBatch]) -> Result<Vec<u8>, Error> {
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, batches[0].schema(), Some(properties))?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.close()?;
    Ok(bytes)
}

/// The leaf of a Parquet schema whose path is `name`, a top-level column.
pub(crate) fn leaf_index(schema: &parquet::schema::types::SchemaDescriptor, name: &str) -> Option<usize> {
    schema
        .columns()
        .iter()
        .position(|column| column.path().string() == name)
}

fn to_parquet_err(err: object_store::Error) -> ParquetError {
    ParquetError::External(Box::new(err))
}

/// An object of the store read by ranges, for Parquet's stream reader (a row group's columns at a time), its footer
/// read as [`FooterSuffixFetch`] reads it. The read API's scans and series read parts through it too.
pub(crate) struct ObjectFile {
    pub(crate) store: Arc<dyn ObjectStore>,
    pub(crate) path: Path,
    pub(crate) size: u64,
}

impl parquet::arrow::async_reader::AsyncFileReader for ObjectFile {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        async move {
            self.store
                .get_range(&self.path, range)
                .await
                .map_err(|error| ParquetError::External(Box::new(error)))
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        _options: Option<&'a parquet::arrow::arrow_reader::ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<parquet::file::metadata::ParquetMetaData>>> {
        async move {
            let metadata = ParquetMetaDataReader::new()
                .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
                .load_via_suffix_and_finish(FooterSuffixFetch {
                    store: self.store.as_ref(),
                    path: &self.path,
                    size: self.size,
                })
                .await?;
            Ok(Arc::new(metadata))
        }
        .boxed()
    }
}

/// A Parquet footer read from the end of an object (`max_step`, `max_seq`, and the read API's column
/// check in `read.rs`).
pub(crate) struct FooterSuffixFetch<'a> {
    pub(crate) store: &'a dyn ObjectStore,
    pub(crate) path: &'a Path,
    pub(crate) size: u64,
}

impl MetadataFetch for FooterSuffixFetch<'_> {
    fn fetch(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        self.store.get_range(self.path, range).map_err(to_parquet_err).boxed()
    }
}

impl MetadataSuffixFetch for FooterSuffixFetch<'_> {
    fn fetch_suffix(&mut self, suffix: usize) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        let options = GetOptions {
            range: Some(GetRange::Suffix(suffix as u64)),
            ..Default::default()
        };
        async move {
            match self.store.get_opts(self.path, options).await {
                Ok(response) => response.bytes().await.map_err(to_parquet_err),
                Err(object_store::Error::NotSupported { .. }) => {
                    let start = self.size.saturating_sub(suffix as u64);
                    self.store
                        .get_range(self.path, start..self.size)
                        .await
                        .map_err(to_parquet_err)
                }
                Err(err) => Err(to_parquet_err(err)),
            }
        }
        .boxed()
    }
}

/// Whether `path` is a part: a `part-*.parquet` file, the only files `rank_parts`, `max_step`
/// and Python's `_parquet_parts` read.
/// The attempts `parts` belong to, in numeric order, each once.
/// The attempt an object under the rank's folder `dir` belongs to: the partition directly under it,
/// read relative to it; 0 for an object in no `attempt=` partition.
pub(crate) fn attempt_of(dir: &Path, location: &Path) -> i64 {
    location
        .prefix_match(dir)
        .and_then(|mut below| below.next())
        .and_then(|part| {
            part.as_ref()
                .strip_prefix("attempt=")
                .and_then(|attempt| attempt.parse().ok())
        })
        .unwrap_or(0)
}

fn distinct_attempts(parts: &[StoredPart]) -> Vec<i64> {
    let mut attempts: Vec<i64> = parts.iter().map(|part| part.attempt).collect();
    attempts.sort_unstable();
    attempts.dedup();
    attempts
}

pub(crate) fn is_part(path: &Path) -> bool {
    path.extension() == Some("parquet") && path.filename().is_some_and(|name| name.starts_with("part-"))
}

/// A part's step range as its name gives it: `part-00000000-00000049.parquet` -> `(0, 49)`,
/// and `part--0000010--0000001.parquet` -> `(-10, -1)`. The `-` between the two numbers is
/// the first one after the first number's own digits; each number may start with a sign.
pub(crate) fn name_steps(path: &Path) -> Option<(i64, i64)> {
    let name = path.filename()?.strip_prefix("part-")?.strip_suffix(".parquet")?;
    let at = name.get(1..)?.find('-')? + 1;
    Some((name[..at].parse().ok()?, name[at + 1..].parse().ok()?))
}

/// Whether `path` is an object of scalar-only rows: a `scalars-*.parquet` file (section 4.5). Never a
/// part.
pub(crate) fn is_scalars(path: &Path) -> bool {
    path.extension() == Some("parquet") && path.filename().is_some_and(|name| name.starts_with(SCALARS_PREFIX))
}

/// An object of scalar-only rows' `seq` range as its name gives it:
/// `scalars-00000000-00000004.parquet` -> `(0, 4)`. A `seq` is never negative, so the name has no sign.
pub(crate) fn name_seqs(path: &Path) -> Option<(i64, i64)> {
    let name = path
        .filename()?
        .strip_prefix(SCALARS_PREFIX)?
        .strip_suffix(".parquet")?;
    let (first, last) = name.split_once('-')?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if !digits(first) || !digits(last) {
        return None;
    }
    Some((first.parse().ok()?, last.parse().ok()?))
}

/// `part-00000000-00000049.parquet` -> `49`.
fn name_max_step(path: &Path) -> Option<i64> {
    name_steps(path).map(|(_, last)| last)
}

/// `part-00000000-00000049.parquet` -> `0`.
fn name_min_step(path: &Path) -> Option<i64> {
    name_steps(path).map(|(first, _)| first)
}

/// The most names of staging files said in the start line ([`StagingSwept::line`]); the count says the rest.
const STAGING_NAMES_SAID: usize = 3;

/// The run's status, `runs/<run_id>/watchdog.json`, and its manifest, `runs/<run_id>/run.json`.
pub const STATUS_FILE: &str = "watchdog.json";
pub const MANIFEST_FILE: &str = "run.json";

/// The object a staging file was made for, from its name: what a store on local disk writes an object into before it
/// renames it to the object's own name (`object_store`'s `LocalFileSystem`, 0.14: `<object name>#<n>`, `n` a whole
/// number from 1). A write stopped part-way (the server killed with SIGKILL, the machine powered off) leaves it there,
/// and nothing lists or reads it. No object name the server writes holds a `#` on disk: `object_store` writes one in
/// a name as `%23` (a records file `exp#1.rank0.jsonl` has the offset object `folder/exp%231.rank0.jsonl.json`), so the
/// `#` of a staging file of the server's objects is the only one in its name, and splitting at the last `#` or at the
/// first, as `LocalFileSystem` does to leave a name out of a listing, finds the same object. None for any other name.
pub fn staged_object(name: &str) -> Option<&str> {
    let (object, number) = name.rsplit_once('#')?;
    (!object.is_empty() && !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())).then_some(object)
}

/// The folders of a store the server writes objects in, as [`remove_staging`] walks them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Written {
    /// The store's root: `store.json`.
    Root,
    /// `runs/`: the run folders, no object of its own.
    Runs,
    /// `runs/<run_id>/`: `watchdog.json` and `run.json`.
    Run,
    /// `runs/<run_id>/rank=<rank>/`: `incidents.json` and `attempts.json`.
    Rank,
    /// `runs/<run_id>/rank=<rank>/attempt=<attempt>/`: `part-*.parquet` and `scalars-*.parquet`.
    Attempt,
    /// `runs/<run_id>/rank=<rank>/attempt=<attempt>/ledger/`: the ledger's entries, `<n:020>.json` (`ledger.rs`).
    Ledger,
    /// `folder/`: the folder reader's offsets, `<records file name>.json` (`folder::offset`).
    Offsets,
}

impl Written {
    /// The folder of this kind a subfolder named `name` is, if the server writes in it.
    fn child(self, name: &str) -> Option<Written> {
        match self {
            Written::Root => match name {
                "runs" => Some(Written::Runs),
                crate::folder::offset::OFFSETS_FOLDER => Some(Written::Offsets),
                _ => None,
            },
            Written::Runs => crate::read::possible_run_id(name).then_some(Written::Run),
            Written::Run => name
                .strip_prefix("rank=")
                .filter(|rank| written_number(rank) && rank.parse::<i32>().is_ok())
                .map(|_| Written::Rank),
            Written::Rank => name
                .strip_prefix("attempt=")
                .filter(|attempt| written_number(attempt) && attempt.parse::<i64>().is_ok())
                .map(|_| Written::Attempt),
            Written::Attempt => (name == crate::ledger::LEDGER_FOLDER).then_some(Written::Ledger),
            Written::Ledger | Written::Offsets => None,
        }
    }

    /// Whether the server writes an object named `object` in a folder of this kind.
    fn writes(self, object: &str) -> bool {
        match self {
            Written::Root => object == STORE_FILE || is_probe(object),
            Written::Runs => false,
            Written::Run => object == STATUS_FILE || object == MANIFEST_FILE,
            Written::Rank => object == INCIDENTS_FILE || object == ATTEMPTS_FILE,
            Written::Attempt => {
                object.ends_with(".parquet") && (object.starts_with("part-") || object.starts_with(SCALARS_PREFIX))
            }
            Written::Ledger => crate::ledger::entry_number(object).is_some(),
            Written::Offsets => object
                .strip_suffix(".json")
                .is_some_and(|records| crate::folder::names::records_name(records).is_some()),
        }
    }
}

/// Whether `text` is a number as the server writes a rank or an attempt in a folder's name (`rank={rank}`,
/// `attempt={attempt}`, Rust's `Display` of a number ingest takes only when it is not negative): ASCII digits, no sign,
/// and no leading zero but `0` itself. `rank=007`, `rank=+0` and `attempt=-1` are no folder the server writes.
fn written_number(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()) && (text == "0" || !text.starts_with('0'))
}

/// Whether `folder` holds a store of its own (its lock file or its `store.json`, each a regular file): a store nested
/// in this one, whose staging files are its own server's. A folder of such a name (a run named `store.json` is a run
/// ID the server takes) is no marker.
fn holds_a_store(folder: &std::path::Path) -> bool {
    [crate::store_lock::LOCK_FILE, STORE_FILE]
        .iter()
        .any(|marker| std::fs::symlink_metadata(folder.join(marker)).is_ok_and(|found| found.is_file()))
}

/// The staging files [`remove_staging`] removed and those it could not, and the folders it could not list, each with
/// its path under the store root.
#[derive(Debug, Default)]
pub struct StagingSwept {
    pub removed: Vec<std::path::PathBuf>,
    pub failed: Vec<(std::path::PathBuf, String)>,
    pub unlisted: Vec<(std::path::PathBuf, String)>,
}

impl StagingSwept {
    /// The start line: how many were removed and the first few by name, how many could not be, and the folders that
    /// could not be listed; none when there is nothing of these to say.
    pub fn line(&self) -> Option<String> {
        if self.removed.is_empty() && self.failed.is_empty() && self.unlisted.is_empty() {
            return None;
        }
        let mut line = format!(
            "tensorquill-server: removed {} staging {} that a write stopped part-way left in the store (never a \
             stored object; a server killed while it wrote leaves them)",
            self.removed.len(),
            if self.removed.len() == 1 { "file" } else { "files" },
        );
        if !self.removed.is_empty() {
            let mut shown: Vec<String> = self
                .removed
                .iter()
                .take(STAGING_NAMES_SAID)
                .map(|path| path.display().to_string())
                .collect();
            if self.removed.len() > STAGING_NAMES_SAID {
                shown.push(format!("and {} more", self.removed.len() - STAGING_NAMES_SAID));
            }
            line.push_str(&format!(": {}", shown.join(", ")));
        }
        let first = |list: &[(std::path::PathBuf, String)]| {
            let (path, error) = &list[0];
            format!(
                "{}: {error}{}",
                path.display(),
                if list.len() > 1 { ", and others" } else { "" }
            )
        };
        if !self.failed.is_empty() {
            line.push_str(&format!(
                "; {} staging {} could not be removed and stay ({})",
                self.failed.len(),
                if self.failed.len() == 1 { "file" } else { "files" },
                first(&self.failed)
            ));
        }
        if !self.unlisted.is_empty() {
            line.push_str(&format!(
                "; {} {} could not be listed, so staging files in {} were not looked for ({})",
                self.unlisted.len(),
                if self.unlisted.len() == 1 { "folder" } else { "folders" },
                if self.unlisted.len() == 1 { "it" } else { "them" },
                first(&self.unlisted)
            ));
        }
        Some(line)
    }
}

/// Removes the staging files a write stopped part-way left under `root`, a store on local disk, and says which. Only
/// the folders the server writes objects in are read (the root, `runs/` down to each attempt's folder, and the folder
/// reader's `folder/`), each once, and only a regular file whose name is `<object>#<n>` for an object the server
/// writes in that folder is removed ([`Written::writes`]): `store.json`, the probe `create-probe-<hex>.json`,
/// `watchdog.json`, `run.json`, `incidents.json`, `attempts.json`, `part-*.parquet`, `scalars-*.parquet`, a
/// ledger entry `ledger/<n:020>.json` and `<records file>.json`. Anything
/// else is left and never counted: another program's files beside the store, a folder or a link, and every folder
/// below the root that holds a store of its own ([`holds_a_store`]). No link is followed. Until a check of Dec 4,
/// 2026 the walk read every folder under the root and removed any `<anything>#<n>`, so a store given as a folder
/// holding other data lost such files of it.
///
/// Only the ingest server that holds the store's lock on a filesystem read as local calls it, at start and before its
/// first write (`main.rs`), so no other writer of this store is in the middle of one; never a read-only server,
/// never on an object store. A folder that cannot be listed (`unlisted`) and a file that cannot be removed
/// (`failed`) are said and change nothing else.
pub fn remove_staging(root: &std::path::Path) -> StagingSwept {
    let mut swept = StagingSwept::default();
    // A path under the root as said in the line: the root itself as `.`.
    let shown = |path: &std::path::Path| match path.strip_prefix(root) {
        Ok(under) if under.as_os_str().is_empty() => std::path::PathBuf::from("."),
        Ok(under) => under.to_path_buf(),
        Err(_) => path.to_path_buf(),
    };
    let mut folders = vec![(root.to_path_buf(), Written::Root)];
    while let Some((folder, written)) = folders.pop() {
        if written != Written::Root && holds_a_store(&folder) {
            continue;
        }
        let entries = match std::fs::read_dir(&folder) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                swept.unlisted.push((shown(&folder), error.to_string()));
                continue;
            }
        };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let path = entry.path();
            if kind.is_dir() {
                if let Some(child) = written.child(name) {
                    folders.push((path, child));
                }
            } else if kind.is_file() && staged_object(name).is_some_and(|object| written.writes(object)) {
                match std::fs::remove_file(&path) {
                    Ok(()) => swept.removed.push(shown(&path)),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => swept.failed.push((shown(&path), error.to_string())),
                }
            }
        }
    }
    swept.removed.sort();
    swept
}

#[cfg(test)]
mod staging_tests;

#[cfg(test)]
mod tests;
