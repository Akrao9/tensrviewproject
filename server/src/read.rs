//! The read side of the store, for the read API (`WAVE_AN_CONTRACT.md` sections 2 to 5): what each
//! path of `http.rs` answers, read from the store alone (section 2.6, the store path; no catalog).
//!
//! A read never writes: every call here is a `get`, a `list` or a `list_with_delimiter` on the
//! store, and nothing here holds a lock that `ingest.rs` takes. Parquet is decoded on Tokio's blocking
//! pool (`spawn_blocking`), so a long read does not hold a worker thread that a stream needs; how many
//! reads run at once is bounded by `http.rs` (`HttpConfig::max_reads`).
//!
//! Two seams are left for later lanes, each behind a trait with the store path as its default:
//! - [`RunsListing`]: the page of runs behind `GET /v1/runs`, which the catalog (lane AN-1) serves at
//!   the seam without listing the store; [`StoreRuns`] is the store path.
//! - [`HeldRows`]: the rows a rank's stream holds and has not written (section 4), which lane FR-4
//!   adds to `ingest.rs`; until then no source is given and every answer carries `held: null`.
//!
//! JSON is written by hand ([`Json`]): this crate's `serde_json` has no `preserve_order` feature,
//! so its `Value` sorts the keys of an object, and a document "as stored" or a map "in its stored
//! order" (`WAVE_AL_CONTRACT.md` D1) would come back reordered. [`Json`] keeps the order it is given
//! and reads stored documents in their own order.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, MapArray, StructArray};
use arrow::datatypes::{
    DataType, Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type, UInt32Type, UInt64Type,
    UInt8Type,
};
use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryFutureExt, TryStreamExt};
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectMeta, ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::async_reader::{MetadataFetch, MetadataSuffixFetch};
use parquet::arrow::ProjectionMask;
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaDataReader;
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::storage::{AttemptOrder, ATTEMPTS_FILE, SCALARS_PREFIX};
use crate::watchdog::MAX_RANKS;

/// The read API's path version: `/v1`, and `read_api` in `/v1/status` (section 14: new numbers start at 1).
pub const READ_API: u32 = 1;

/// A page of JSON is cut here, with a token for the rest, so a page of wide rows stays bounded
/// (section 2.4).
pub const PAGE_BYTES: usize = 16 * 1024 * 1024;

/// `/v1/runs/{run_id}` lists at most this many ranks, the lowest, and counts the rest in
/// `ranks_omitted` (Q35), as a run's status lists its missing ranks (`watchdog::LISTED_RANKS`).
pub const LISTED_RANKS: usize = 1_000;

/// How many store requests one read makes at once when it reads many small objects (each run's
/// `watchdog.json` for a page of runs, each rank's `incidents.json`). Not measured beyond the run
/// listing of section 13.2.
const FAN_OUT: usize = 64;

/// The first read from the end of a part when only its columns are wanted, as `storage.rs` reads a
/// footer (the server's own footers were 7.2 to 7.7 KiB on Nov 14, 2026).
const FOOTER_PREFETCH_BYTES: usize = 64 * 1024;

// --- JSON, written in the order given ---------------------------------------------------------

/// A JSON value whose objects keep their members' order. Non-finite numbers are written as the SDK
/// writes them, `"nan"`, `"inf"` and `"-inf"` (section 3.1).
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    /// A 32-bit float, written in its own shortest form (`0.1`, not `0.10000000149011612`).
    Float32(f32),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn obj() -> Self {
        Json::Obj(Vec::new())
    }

    /// Adds a member (to an object; a no-op on anything else) and returns the object.
    pub fn with(mut self, key: &str, value: impl Into<Json>) -> Self {
        self.push(key, value);
        self
    }

    pub fn push(&mut self, key: &str, value: impl Into<Json>) {
        if let Json::Obj(members) = self {
            members.push((key.to_string(), value.into()));
        }
    }

    /// The member `key` of an object (its first, when a stored document has it twice).
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(members) => members.iter().find(|(name, _)| name == key).map(|(_, value)| value),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Int(value) => Some(*value),
            Json::UInt(value) => i64::try_from(*value).ok(),
            Json::Float(value) if value.fract() == 0.0 && value.abs() < 9.0e15 => Some(*value as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Int(value) => Some(*value as f64),
            Json::UInt(value) => Some(*value as f64),
            Json::Float(value) => Some(*value),
            Json::Float32(value) => Some(f64::from(*value)),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(text) => Some(text),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(items) => Some(items),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// The value as JSON text.
    pub fn text(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    pub fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Json::Int(value) => out.push_str(&value.to_string()),
            Json::UInt(value) => out.push_str(&value.to_string()),
            Json::Float(value) => write_float(out, *value),
            Json::Float32(value) if value.is_finite() => {
                out.push_str(&serde_json::to_string(value).unwrap_or_else(|_| "null".into()))
            }
            Json::Float32(value) => write_float(out, f64::from(*value)),
            Json::Str(text) => write_str(out, text),
            Json::Arr(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Json::Obj(members) => {
                out.push('{');
                for (index, (key, value)) in members.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_str(out, key);
                    out.push(':');
                    value.write(out);
                }
                out.push('}');
            }
        }
    }

    /// A stored JSON document, its objects in their stored order. None when it is not JSON.
    pub fn parse(bytes: &[u8]) -> Option<Json> {
        serde_json::from_slice(bytes).ok()
    }
}

fn write_float(out: &mut String, value: f64) {
    if value.is_nan() {
        out.push_str("\"nan\"");
    } else if value.is_infinite() {
        out.push_str(if value > 0.0 { "\"inf\"" } else { "\"-inf\"" });
    } else {
        out.push_str(&serde_json::to_string(&value).unwrap_or_else(|_| "null".into()));
    }
}

fn write_str(out: &mut String, text: &str) {
    out.push_str(&serde_json::to_string(text).unwrap_or_else(|_| "\"\"".into()));
}

impl From<bool> for Json {
    fn from(value: bool) -> Self {
        Json::Bool(value)
    }
}
impl From<i64> for Json {
    fn from(value: i64) -> Self {
        Json::Int(value)
    }
}
impl From<i32> for Json {
    fn from(value: i32) -> Self {
        Json::Int(value.into())
    }
}
impl From<u32> for Json {
    fn from(value: u32) -> Self {
        Json::Int(value.into())
    }
}
impl From<usize> for Json {
    fn from(value: usize) -> Self {
        Json::UInt(value as u64)
    }
}
impl From<u64> for Json {
    fn from(value: u64) -> Self {
        Json::UInt(value)
    }
}
impl From<f64> for Json {
    fn from(value: f64) -> Self {
        Json::Float(value)
    }
}
impl From<&str> for Json {
    fn from(value: &str) -> Self {
        Json::Str(value.to_string())
    }
}
impl From<String> for Json {
    fn from(value: String) -> Self {
        Json::Str(value)
    }
}
impl From<Vec<Json>> for Json {
    fn from(value: Vec<Json>) -> Self {
        Json::Arr(value)
    }
}
impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(value: Option<T>) -> Self {
        value.map_or(Json::Null, Into::into)
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct JsonVisitor;
        impl<'de> Visitor<'de> for JsonVisitor {
            type Value = Json;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_bool<E>(self, value: bool) -> Result<Json, E> {
                Ok(Json::Bool(value))
            }
            fn visit_i64<E>(self, value: i64) -> Result<Json, E> {
                Ok(Json::Int(value))
            }
            fn visit_u64<E>(self, value: u64) -> Result<Json, E> {
                Ok(i64::try_from(value).map_or(Json::UInt(value), Json::Int))
            }
            fn visit_f64<E>(self, value: f64) -> Result<Json, E> {
                Ok(Json::Float(value))
            }
            fn visit_str<E>(self, value: &str) -> Result<Json, E> {
                Ok(Json::Str(value.to_string()))
            }
            fn visit_string<E>(self, value: String) -> Result<Json, E> {
                Ok(Json::Str(value))
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_none<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
                Json::deserialize(deserializer)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element::<Json>()? {
                    items.push(item);
                }
                Ok(Json::Arr(items))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
                let mut members = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, Json>()? {
                    members.push((key, value));
                }
                Ok(Json::Obj(members))
            }
        }
        deserializer.deserialize_any(JsonVisitor)
    }
}

// --- errors -------------------------------------------------------------------------------------

/// An error of section 2.5: its HTTP status, its code and a sentence. `http.rs` writes it as
/// `{"error": {"code", "message"}}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadError {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
    /// Seconds for `Retry-After`, on `busy`.
    pub retry_after: Option<u64>,
}

impl ReadError {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            retry_after: None,
        }
    }

    pub fn bad_parameter(name: &str, why: impl fmt::Display) -> Self {
        Self::new(400, "bad_parameter", format!("{name}: {why}"))
    }

    pub fn unknown_column(name: &str) -> Self {
        Self::new(
            400,
            "unknown_column",
            format!("no part of this rank has a column {name:?}"),
        )
    }

    pub fn run_not_found(run_id: &str) -> Self {
        Self::new(404, "run_not_found", format!("the store holds no run {run_id:?}"))
    }

    pub fn rank_not_found(run_id: &str, rank: i32) -> Self {
        Self::new(404, "rank_not_found", format!("run {run_id:?} has no rank {rank}"))
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, "not_found", message)
    }

    pub fn view_changed() -> Self {
        Self::new(
            409,
            "view_changed",
            "an attempt that starts at or below this page's boundary was stored since the token was given; start again without page_token",
        )
    }

    pub fn store(error: impl fmt::Display) -> Self {
        Self::new(503, "store_unavailable", format!("the store did not answer: {error}"))
    }

    pub fn internal(error: impl fmt::Display) -> Self {
        Self::new(500, "internal", format!("{error}"))
    }

    pub fn busy(waited: std::time::Duration) -> Self {
        let mut error = Self::new(
            503,
            "busy",
            format!("every read was in use for {:.1} s; try again", waited.as_secs_f64()),
        );
        error.retry_after = Some(1);
        error
    }

    /// The error's JSON body.
    pub fn body(&self) -> String {
        Json::obj()
            .with(
                "error",
                Json::obj()
                    .with("code", self.code)
                    .with("message", self.message.as_str()),
            )
            .text()
    }
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} {}: {}", self.status, self.code, self.message)
    }
}

// --- the query string ---------------------------------------------------------------------------

/// A query string's parameters, decoded with `url::form_urlencoded` (the `query` feature of axum is
/// not built; D9).
#[derive(Clone, Debug, Default)]
pub struct Query {
    pairs: Vec<(String, String)>,
}

impl Query {
    pub fn parse(query: Option<&str>) -> Self {
        Self {
            pairs: url::form_urlencoded::parse(query.unwrap_or("").as_bytes())
                .map(|(key, value)| (key.into_owned(), value.into_owned()))
                .collect(),
        }
    }

    /// Refuses a parameter the path does not take, and one given twice, naming it.
    pub fn only(&self, allowed: &[&str]) -> Result<(), ReadError> {
        let mut seen = BTreeSet::new();
        for (key, _) in &self.pairs {
            if !allowed.contains(&key.as_str()) {
                return Err(ReadError::bad_parameter(
                    key,
                    format!("not a parameter of this path (it takes {})", allowed.join(", ")),
                ));
            }
            if !seen.insert(key.as_str()) {
                return Err(ReadError::bad_parameter(key, "given more than once"));
            }
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    /// A whole number from `low` to `high`, `default` when the parameter is not given. A value out of
    /// range is refused, never cut (section 2.4).
    pub fn int(&self, name: &str, default: Option<i64>, low: i64, high: i64) -> Result<Option<i64>, ReadError> {
        let Some(text) = self.get(name) else {
            return Ok(default);
        };
        let value: i64 = text
            .trim()
            .parse()
            .map_err(|_| ReadError::bad_parameter(name, format!("{text:?} is not a whole number")))?;
        if value < low || value > high {
            return Err(ReadError::bad_parameter(
                name,
                format!("{value} is out of range: give {low} to {high}"),
            ));
        }
        Ok(Some(value))
    }

    fn attempts(&self) -> Result<bool, ReadError> {
        match self.get("attempts") {
            None | Some("resolved") => Ok(false),
            Some("all") => Ok(true),
            Some(other) => Err(ReadError::bad_parameter(
                "attempts",
                format!("{other:?} is neither resolved nor all"),
            )),
        }
    }

    fn steps(&self) -> Result<(Option<i64>, Option<i64>), ReadError> {
        let from = self.int("from_step", None, i64::MIN, i64::MAX)?;
        let to = self.int("to_step", None, i64::MIN, i64::MAX)?;
        if let (Some(from), Some(to)) = (from, to) {
            if from > to {
                return Err(ReadError::bad_parameter(
                    "to_step",
                    format!("{to} is below from_step {from}"),
                ));
            }
        }
        Ok((from, to))
    }
}

/// A rank given in a path: a whole number from 0 to 99,999 (`watchdog::MAX_RANKS`; Q35).
pub fn parse_rank(text: &str) -> Result<i32, ReadError> {
    let rank: i64 = text
        .parse()
        .map_err(|_| ReadError::bad_parameter("rank", format!("{text:?} is not a whole number")))?;
    if !(0..i64::from(MAX_RANKS)).contains(&rank) {
        return Err(ReadError::bad_parameter(
            "rank",
            format!("{rank} is out of range: a rank is 0 to {}", MAX_RANKS - 1),
        ));
    }
    Ok(rank as i32)
}

// --- page tokens --------------------------------------------------------------------------------

/// A page token: JSON text as lowercase hex, so it travels in a query string as it is (the targets and
/// `runs_listing.py` append it unencoded). Opaque to a client, which sends back the one it was given
/// (section 2.4).
fn token_of(document: &Json) -> String {
    document.text().bytes().map(|byte| format!("{byte:02x}")).collect()
}

fn token_from(text: &str) -> Result<Json, ReadError> {
    let bad = || ReadError::bad_parameter("page_token", "not a token this server gave");
    if !text.len().is_multiple_of(2) || text.len() > 2 * 1024 * 1024 {
        return Err(bad());
    }
    let bytes: Option<Vec<u8>> = (0..text.len())
        .step_by(2)
        .map(|at| text.get(at..at + 2).and_then(|pair| u8::from_str_radix(pair, 16).ok()))
        .collect();
    let document = bytes.and_then(|bytes| Json::parse(&bytes)).ok_or_else(bad)?;
    if document.get("v").and_then(Json::as_i64) != Some(1) {
        return Err(bad());
    }
    Ok(document)
}

fn token_query(document: &Json, query: &str) -> Result<(), ReadError> {
    if document.get("q").and_then(Json::as_str) == Some(query) {
        Ok(())
    } else {
        Err(ReadError::bad_parameter(
            "page_token",
            "was given for another query of this path: send the same parameters with it",
        ))
    }
}

// --- the two seams ------------------------------------------------------------------------------

/// What `GET /v1/runs` asks for (section 2.2).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunsQuery {
    pub project: Option<String>,
    pub state: Option<String>,
    /// 1 to 1,000; 100 by default.
    pub limit: usize,
    pub page_token: Option<String>,
}

/// One page of a listing: its items and the token for the next, none on the last page.
#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    pub items: Vec<Json>,
    pub next_page_token: Option<String>,
}

/// The page of runs behind `GET /v1/runs`. [`StoreRuns`] answers it from the store (section 2.6);
/// at the seam the catalog (lane AN-1) answers it from its `runs`, `ranks` and `reports` tables, and
/// a first page then makes no store listing (section 13.2). Each item is one run, newest status
/// first and then by run ID, with the keys `StoreRuns` writes.
pub trait RunsListing: Send + Sync {
    fn runs_page<'a>(&'a self, query: &'a RunsQuery) -> BoxFuture<'a, Result<Page, ReadError>>;

    /// `/v1/status`'s `catalog`: `{"state": "ready" | "building" | "off", "stale": N, "built_at_ms"}`.
    fn catalog(&self) -> Json {
        Json::obj()
            .with("state", "off")
            .with("stale", 0i64)
            .with("built_at_ms", Json::Null)
    }
}

/// What a rank's stream holds above `stored_through` and has not written (section 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub rows: u64,
    pub first_step: i64,
    pub last_step: i64,
}

/// The source of [`Held`]: lane FR-4's counters in `ingest.rs` at the seam, read without taking the
/// rank buffer lock. None when nothing is held or this server holds no stream for the rank.
pub trait HeldRows: Send + Sync {
    fn held(&self, run_id: &str, rank: i32) -> Option<Held>;
}

fn held_json(held: Option<Held>) -> Json {
    held.map_or(Json::Null, |held| {
        Json::obj()
            .with("rows", held.rows)
            .with("first_step", held.first_step)
            .with("last_step", held.last_step)
    })
}

// --- the store ----------------------------------------------------------------------------------

/// Opens the store at `location` for reading, as `Storage::open` resolves a local store: a directory or
/// a `file://` URL. The read API serves a store on local disk in 0.1.0; `s3://` and `gs://` reads
/// through it are 0.2.0's (D15), and such a store is refused here with the reason.
pub fn open_local(location: &str) -> Result<(Arc<dyn ObjectStore>, Path), String> {
    let url = match url::Url::parse(location) {
        Ok(url) if url.scheme().len() > 1 => url,
        _ => {
            let dir = std::path::absolute(location).map_err(|error| format!("bad store path {location}: {error}"))?;
            url::Url::from_directory_path(&dir).map_err(|_| format!("bad store path {location}"))?
        }
    };
    match object_store::ObjectStoreScheme::parse(&url) {
        Ok((object_store::ObjectStoreScheme::Local, root)) => {
            Ok((Arc::new(object_store::local::LocalFileSystem::new()), root))
        }
        Ok(_) => Err(format!(
            "--http-listen: the read API reads a store on local disk in this version; {}:// stores are read through it from 0.2.0",
            url.scheme()
        )),
        Err(error) => Err(format!("bad store location {location}: {error}")),
    }
}

/// One stored object of a rank: a part (`first` and `last` its steps) or a `scalars-*` object
/// (`first` and `last` its `seq`), as its name gives them.
#[derive(Clone, Debug)]
struct RankObject {
    attempt: i64,
    first: Option<i64>,
    last: Option<i64>,
    location: Path,
    size: u64,
}

/// A rank's objects from one listing, and its attempts in order with their cutoffs (`detect::resolve`).
struct RankView {
    parts: Vec<RankObject>,
    scalars: Vec<RankObject>,
    /// The rank's attempts, oldest first: `attempts.json` with any attempt stored but not in it placed
    /// as `Storage::attempt_order` places it, or numeric order with no file.
    order: Vec<i64>,
    /// Each attempt's first and last stored training step, from its parts.
    steps: HashMap<i64, (i64, i64)>,
    /// Each attempt's cutoff: its rows at or past it were rolled back by a later attempt.
    cutoffs: HashMap<i64, Option<i64>>,
}

impl RankView {
    fn position(&self, attempt: i64) -> usize {
        self.order.iter().position(|a| *a == attempt).unwrap_or(usize::MAX)
    }

    fn kept(&self, attempt: i64, step: i64) -> bool {
        self.cutoffs
            .get(&attempt)
            .copied()
            .flatten()
            .is_none_or(|cut| step < cut)
    }

    /// `stored_through` (section 4): the newest attempt with parts, and its highest stored step.
    fn stored_through(&self) -> Json {
        self.order
            .iter()
            .rev()
            .find_map(|attempt| self.steps.get(attempt).map(|(_, last)| (*attempt, *last)))
            .map_or(Json::Null, |(attempt, step)| {
                Json::obj().with("attempt", attempt).with("step", step)
            })
    }

    /// The scan's view at a boundary (section 3.2): each attempt, in order, that starts at or below it.
    fn view(&self, boundary: i64) -> Json {
        Json::Arr(
            self.order
                .iter()
                .filter_map(|attempt| {
                    let (first, _) = self.steps.get(attempt)?;
                    (*first <= boundary).then(|| Json::Arr(vec![Json::Int(*attempt), Json::Int(*first)]))
                })
                .collect(),
        )
    }

    /// The view of `attempts=all` after a row of `attempt`: the attempts up to it, in order, each with
    /// its first step. None when the attempt is no longer in the order.
    fn view_all(&self, attempt: i64) -> Option<Json> {
        let at = self.order.iter().position(|a| *a == attempt)?;
        Some(Json::Arr(
            self.order[..=at]
                .iter()
                .map(|a| Json::Arr(vec![Json::Int(*a), self.steps.get(a).map(|(first, _)| *first).into()]))
                .collect(),
        ))
    }
}

/// The cutoffs of `resolve` (`detect.rs`) over a rank's whole order, each attempt with its first
/// training step or none: an attempt with no training row (only scalar-only rows) cuts nothing and
/// still takes the cutoff of the attempts after it, as `resolve_attempts` in `evidence.py` gives it.
fn cutoffs(order: &[(i64, Option<i64>)]) -> HashMap<i64, Option<i64>> {
    let mut out = HashMap::new();
    let mut cut: Option<i64> = None;
    for (attempt, first) in order.iter().rev() {
        out.insert(*attempt, cut);
        if let Some(first) = first {
            cut = Some(cut.map_or(*first, |cut| cut.min(*first)));
        }
    }
    out
}

/// The read API's view of the store: the paths it reads, each a `get` or a listing.
pub struct StoreReader {
    store: Arc<dyn ObjectStore>,
    root: Path,
    /// When the store last answered a request of this reader, in Unix milliseconds; 0 before any.
    last_answer_ms: AtomicI64,
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as i64)
}

/// `attempt=<a>` directly under the rank's folder, as `storage.rs` reads it; 0 for an object in no
/// such folder.
fn attempt_of(dir: &Path, location: &Path) -> i64 {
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

/// `part-<first>-<last>.parquet` -> its steps, each of which may carry a sign, as `storage.rs` reads it.
fn part_steps(name: &str) -> Option<(i64, i64)> {
    let name = name.strip_prefix("part-")?.strip_suffix(".parquet")?;
    let at = name.get(1..)?.find('-')? + 1;
    Some((name[..at].parse().ok()?, name[at + 1..].parse().ok()?))
}

/// `scalars-<first>-<last>.parquet` -> its `seq` range, digits only.
fn scalar_seqs(name: &str) -> Option<(i64, i64)> {
    let name = name.strip_prefix(SCALARS_PREFIX)?.strip_suffix(".parquet")?;
    let (first, last) = name.split_once('-')?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if !digits(first) || !digits(last) {
        return None;
    }
    Some((first.parse().ok()?, last.parse().ok()?))
}

struct SuffixFetch<'a> {
    store: &'a dyn ObjectStore,
    path: &'a Path,
    size: u64,
}

fn parquet_error(error: object_store::Error) -> ParquetError {
    ParquetError::External(Box::new(error))
}

impl MetadataFetch for SuffixFetch<'_> {
    fn fetch(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        self.store.get_range(self.path, range).map_err(parquet_error).boxed()
    }
}

impl MetadataSuffixFetch for SuffixFetch<'_> {
    fn fetch_suffix(&mut self, suffix: usize) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        let start = self.size.saturating_sub(suffix as u64);
        let options = GetOptions {
            range: Some(GetRange::Bounded(start..self.size)),
            ..Default::default()
        };
        async move {
            let response = self.store.get_opts(self.path, options).await.map_err(parquet_error)?;
            response.bytes().await.map_err(parquet_error)
        }
        .boxed()
    }
}

/// A number from a numeric column at `row`; none for a null or another type.
fn number(array: &dyn Array, row: usize) -> Option<f64> {
    if row >= array.len() || array.is_null(row) {
        return None;
    }
    match array.data_type() {
        DataType::Float64 => Some(array.as_primitive::<Float64Type>().value(row)),
        DataType::Float32 => Some(f64::from(array.as_primitive::<Float32Type>().value(row))),
        DataType::Int64 => Some(array.as_primitive::<Int64Type>().value(row) as f64),
        DataType::Int32 => Some(f64::from(array.as_primitive::<Int32Type>().value(row))),
        _ => None,
    }
}

fn integer(array: &dyn Array, row: usize) -> Option<i64> {
    if row >= array.len() || array.is_null(row) {
        return None;
    }
    match array.data_type() {
        DataType::Int64 => Some(array.as_primitive::<Int64Type>().value(row)),
        DataType::Int32 => Some(array.as_primitive::<Int32Type>().value(row).into()),
        _ => None,
    }
}

fn text(array: &dyn Array, row: usize) -> Option<&str> {
    if row >= array.len() || array.is_null(row) {
        return None;
    }
    match array.data_type() {
        DataType::Utf8 => Some(array.as_string::<i32>().value(row)),
        DataType::LargeUtf8 => Some(array.as_string::<i64>().value(row)),
        DataType::Utf8View => Some(array.as_string_view().value(row)),
        _ => None,
    }
}

/// The value of map `map` at `row` under the string key `key` (the first such entry), as an index into
/// its values.
fn map_entry(map: &MapArray, row: usize, key: &str) -> Option<usize> {
    if row >= map.len() || map.is_null(row) {
        return None;
    }
    let offsets = map.value_offsets();
    let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
    let keys = map.keys();
    (start..end).find(|at| text(keys.as_ref(), *at) == Some(key))
}

/// A number read from JSON text as the capture writes one: a JSON number, or "nan", "inf", "-inf".
fn json_number(value: &serde_json::Value) -> Option<f64> {
    match value {
        serde_json::Value::Number(number) => number.as_f64(),
        serde_json::Value::String(text) => match text.as_str() {
            "nan" => Some(f64::NAN),
            "inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            _ => None,
        },
        _ => None,
    }
}

/// A cell of a Parquet column as JSON: maps and structs as objects in their stored order (D1), lists as
/// arrays, non-finite floats as the SDK's strings. A type with no JSON form of its own is written as the
/// text Arrow displays for it.
fn cell(array: &dyn Array, row: usize) -> Json {
    if row >= array.len() || array.is_null(row) {
        return Json::Null;
    }
    match array.data_type() {
        DataType::Boolean => Json::Bool(array.as_boolean().value(row)),
        DataType::Int8 => Json::Int(array.as_primitive::<Int8Type>().value(row).into()),
        DataType::Int16 => Json::Int(array.as_primitive::<Int16Type>().value(row).into()),
        DataType::Int32 => Json::Int(array.as_primitive::<Int32Type>().value(row).into()),
        DataType::Int64 => Json::Int(array.as_primitive::<Int64Type>().value(row)),
        DataType::UInt8 => Json::Int(array.as_primitive::<UInt8Type>().value(row).into()),
        DataType::UInt16 => Json::Int(array.as_primitive::<UInt16Type>().value(row).into()),
        DataType::UInt32 => Json::Int(array.as_primitive::<UInt32Type>().value(row).into()),
        DataType::UInt64 => Json::UInt(array.as_primitive::<UInt64Type>().value(row)),
        DataType::Float32 => Json::Float32(array.as_primitive::<Float32Type>().value(row)),
        DataType::Float64 => Json::Float(array.as_primitive::<Float64Type>().value(row)),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            text(array, row).map_or(Json::Null, |text| Json::Str(text.to_string()))
        }
        DataType::List(_) => list(&array.as_list::<i32>().value(row)),
        DataType::LargeList(_) => list(&array.as_list::<i64>().value(row)),
        DataType::FixedSizeList(_, _) => list(&array.as_fixed_size_list().value(row)),
        DataType::Struct(_) => {
            let fields = array.as_struct();
            Json::Obj(
                fields
                    .fields()
                    .iter()
                    .zip(fields.columns())
                    .map(|(field, column)| (field.name().clone(), cell(column.as_ref(), row)))
                    .collect(),
            )
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
            let (keys, values) = (map.keys(), map.values());
            if matches!(
                keys.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) {
                Json::Obj(
                    (start..end)
                        .map(|at| {
                            (
                                text(keys.as_ref(), at).unwrap_or_default().to_string(),
                                cell(values.as_ref(), at),
                            )
                        })
                        .collect(),
                )
            } else {
                Json::Arr(
                    (start..end)
                        .map(|at| Json::Arr(vec![cell(keys.as_ref(), at), cell(values.as_ref(), at)]))
                        .collect(),
                )
            }
        }
        _ => {
            let options = arrow::util::display::FormatOptions::default();
            match arrow::util::display::ArrayFormatter::try_new(array, &options) {
                Ok(formatter) => Json::Str(formatter.value(row).to_string()),
                Err(_) => Json::Null,
            }
        }
    }
}

fn list(values: &ArrayRef) -> Json {
    Json::Arr((0..values.len()).map(|at| cell(values.as_ref(), at)).collect())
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
    /// `layer`: `<module>.<field>` of `layers` (protocol 5) or `layers_json` (protocol 4).
    Layer(String, String),
    /// `moe`: `<router>.<field>` of `moe_stats` or `moe_stats_json`.
    Moe(String, String),
    /// `scalar`: a logged scalar (section 5).
    Scalar(String),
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
            other => Err(ReadError::bad_parameter(
                "kind",
                format!(
                    "{other:?} is not one of scalar, grad_norm, weight_norm, clip_grad_norm, grad_scale, lr, layer, \
                     param_grad, param_weight, param_update, moe, data_wait, step_time"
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
            Kind::Layer(..) => &["layers", "layers_json"],
            Kind::Moe(..) => &["moe_stats", "moe_stats_json"],
            Kind::Scalar(_) => &["scalars", "extra_json"],
        };
        std::iter::once("step")
            .chain(names.iter().copied())
            .map(String::from)
            .collect()
    }

    /// The value at `row` of a batch, none where the row has none.
    fn value(&self, batch: &RecordBatch, row: usize) -> Option<f64> {
        let column = |name: &str| batch.column_by_name(name).map(|array| array.as_ref());
        match self {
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
            Kind::Scalar(key) => {
                let from_map = column("scalars")
                    .and_then(|array| array.as_map_opt())
                    .filter(|map| !map.is_null(row));
                if let Some(map) = from_map {
                    let at = map_entry(map, row, key)?;
                    return number(map.values().as_ref(), at);
                }
                // A row whose `scalars` the column could not hold carries them in `extra_json`, as
                // `detect.rs` and Python's `row_to_record` read it.
                let extra = text(column("extra_json")?, row).filter(|extra| extra.contains("\"scalars\""))?;
                let document: serde_json::Value = serde_json::from_str(extra).ok()?;
                json_number(document.get("scalars")?.get(key.as_str())?)
            }
            Kind::Layer(owner, field) => struct_entry(batch, row, "layers", "layers_json", owner, field),
            Kind::Moe(owner, field) => struct_entry(batch, row, "moe_stats", "moe_stats_json", owner, field),
        }
    }
}

/// `owner.field` of a map of structs (protocol 5) or of its JSON text column (protocol 4).
fn struct_entry(batch: &RecordBatch, row: usize, typed: &str, json: &str, owner: &str, field: &str) -> Option<f64> {
    if let Some(map) = batch.column_by_name(typed).and_then(|array| array.as_map_opt()) {
        let at = map_entry(map, row, owner)?;
        let values: &StructArray = map.values().as_struct_opt()?;
        return number(values.column_by_name(field)?.as_ref(), at);
    }
    let document: serde_json::Value = serde_json::from_str(text(batch.column_by_name(json)?.as_ref(), row)?).ok()?;
    json_number(document.get(owner)?.get(field)?)
}

/// One point of a series: its attempt, its step and its value.
type Point = (i64, i64, f64);

/// Section 3.1's buckets (Q8): every point when there are no more than `limit`; otherwise
/// `B = (limit - 2) / 3` buckets by position, each keeping its lowest finite value, its highest finite
/// value and its first non-finite value (first occurrence on ties), with the first and last points.
/// Returns the positions kept, in order, and `B` (none when not downsampled). The rule of
/// `series` in `sdk/tests/test_wave_an_contract.py`.
pub fn downsample(values: &[f64], limit: usize) -> (Vec<usize>, Option<usize>) {
    let n = values.len();
    if n <= limit {
        return ((0..n).collect(), None);
    }
    let buckets = (limit.saturating_sub(2) / 3).max(1);
    let mut kept = BTreeSet::from([0, n - 1]);
    for bucket in 0..buckets {
        let (lo, hi) = (bucket * n / buckets, (bucket + 1) * n / buckets);
        let (mut low, mut high, mut odd): (Option<usize>, Option<usize>, Option<usize>) = (None, None, None);
        for at in lo..hi {
            let value = values[at];
            if !value.is_finite() {
                odd = odd.or(Some(at));
                continue;
            }
            if low.is_none_or(|low| value < values[low]) {
                low = Some(at);
            }
            if high.is_none_or(|high| value > values[high]) {
                high = Some(at);
            }
        }
        kept.extend([low, high, odd].into_iter().flatten());
    }
    (kept.into_iter().collect(), Some(buckets))
}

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

/// What `.../rows` asks for (section 3.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowsQuery {
    pub columns: Vec<String>,
    pub from_step: Option<i64>,
    pub to_step: Option<i64>,
    /// 1 to 10,000; 1,000 by default.
    pub page_size: usize,
    pub page_token: Option<String>,
    pub all: bool,
}

const IDENTITY: [&str; 4] = ["run_id", "rank", "attempt", "step"];

impl RowsQuery {
    pub fn parse(query: &Query) -> Result<Self, ReadError> {
        query.only(&["columns", "from_step", "to_step", "page_size", "page_token", "attempts"])?;
        let (from_step, to_step) = query.steps()?;
        let mut columns: Vec<String> = Vec::new();
        for name in query.get("columns").unwrap_or("").split(',').map(str::trim) {
            if !name.is_empty() && !IDENTITY.contains(&name) && !columns.iter().any(|known| known == name) {
                columns.push(name.to_string());
            }
        }
        Ok(Self {
            columns,
            from_step,
            to_step,
            page_size: query.int("page_size", Some(1000), 1, 10_000)?.unwrap_or(1000) as usize,
            page_token: query.get("page_token").map(str::to_string),
            all: query.attempts()?,
        })
    }

    /// What a token is bound to: every parameter but the page's size and the token.
    fn fingerprint(&self) -> String {
        format!(
            "{}|{:?}|{:?}|{}",
            self.columns.join(","),
            self.from_step,
            self.to_step,
            if self.all { "all" } else { "resolved" }
        )
    }
}

fn in_range(step: i64, from: Option<i64>, to: Option<i64>) -> bool {
    from.is_none_or(|from| step >= from) && to.is_none_or(|to| step < to)
}

/// A part's steps meet `[from, to)`: unknown steps always do.
fn meets(object: &RankObject, from: Option<i64>, to: Option<i64>) -> bool {
    match (object.first, object.last) {
        (Some(first), Some(last)) => from.is_none_or(|from| last >= from) && to.is_none_or(|to| first < to),
        _ => true,
    }
}

/// One scanned row: its key and its JSON.
struct ScanRow {
    attempt: i64,
    step: i64,
    json: Json,
}

/// The rows read from one part for a scan.
struct ScanPart {
    columns: Vec<String>,
    rows: Vec<ScanRow>,
}

impl StoreReader {
    pub fn new(store: Arc<dyn ObjectStore>, root: Path) -> Self {
        Self {
            store,
            root,
            last_answer_ms: AtomicI64::new(0),
        }
    }

    /// When the store last answered a request of this reader (Unix milliseconds), 0 before any.
    pub fn last_answer_ms(&self) -> i64 {
        self.last_answer_ms.load(Ordering::Relaxed)
    }

    fn answered(&self) {
        self.last_answer_ms.store(now_ms(), Ordering::Relaxed);
    }

    /// Asks the store one cheap question (a listing of the store root's `runs/`, delimited) and says
    /// whether it answered: `/healthz`'s probe when no read has had an answer recently.
    pub async fn probe(&self) -> bool {
        self.list_dir(&self.runs_dir()).await.is_ok()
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

    /// The bytes of an object, none when there is none.
    async fn get(&self, location: &Path) -> Result<Option<Bytes>, ReadError> {
        match self.store.get(location).await {
            Ok(response) => {
                let bytes = response.bytes().await.map_err(ReadError::store)?;
                self.answered();
                Ok(Some(bytes))
            }
            Err(object_store::Error::NotFound { .. }) => {
                self.answered();
                Ok(None)
            }
            Err(error) => Err(ReadError::store(error)),
        }
    }

    /// A stored JSON document in its own order; none when there is none or it is not JSON.
    async fn document(&self, location: &Path) -> Result<Option<Json>, ReadError> {
        Ok(self.get(location).await?.and_then(|bytes| Json::parse(&bytes)))
    }

    async fn list_dir(&self, prefix: &Path) -> Result<object_store::ListResult, ReadError> {
        let listing = self
            .store
            .list_with_delimiter(Some(prefix))
            .await
            .map_err(ReadError::store)?;
        self.answered();
        Ok(listing)
    }

    async fn list_all(&self, prefix: &Path) -> Result<Vec<ObjectMeta>, ReadError> {
        let objects: Vec<ObjectMeta> = self
            .store
            .list(Some(prefix))
            .try_collect()
            .await
            .map_err(ReadError::store)?;
        self.answered();
        Ok(objects)
    }

    /// The run IDs under `runs/`: one delimited listing.
    pub async fn run_ids(&self) -> Result<Vec<String>, ReadError> {
        let listing = self.list_dir(&self.runs_dir()).await?;
        Ok(listing
            .common_prefixes
            .iter()
            .filter_map(|prefix| prefix.filename().map(String::from))
            .collect())
    }

    /// Whether the store holds anything under `runs/<run_id>/`, and the ranks its folders name.
    pub async fn run_folders(&self, run_id: &str) -> Result<Option<BTreeSet<i32>>, ReadError> {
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

    pub async fn status(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.document(&self.run_dir(run_id).join("watchdog.json")).await
    }

    pub async fn manifest(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.document(&self.run_dir(run_id).join("run.json")).await
    }

    pub async fn rank_report(&self, run_id: &str, rank: i32) -> Result<Option<Json>, ReadError> {
        self.document(&self.rank_dir(run_id, rank).join("incidents.json")).await
    }

    /// A run's ranks: those with a folder in the store and those its status lists.
    async fn ranks_of(&self, run_id: &str, status: Option<&Json>) -> Result<Option<BTreeSet<i32>>, ReadError> {
        let folders = self.run_folders(run_id).await?;
        let Some(mut ranks) = folders else {
            return Ok(None);
        };
        ranks.extend(status_ranks(status).keys().copied());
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

    /// A rank's objects from one listing of its folder, its attempt order and its cutoffs. A part whose
    /// name gives no steps is read for its `step` column.
    async fn rank_view(&self, run_id: &str, rank: i32) -> Result<RankView, ReadError> {
        let dir = self.rank_dir(run_id, rank);
        let objects = self.list_all(&dir).await?;
        let mut parts = Vec::new();
        let mut scalars = Vec::new();
        let mut attempts_file = false;
        for object in &objects {
            let Some(name) = object.location.filename() else {
                continue;
            };
            let attempt = attempt_of(&dir, &object.location);
            let entry = |range: Option<(i64, i64)>| RankObject {
                attempt,
                first: range.map(|(first, _)| first),
                last: range.map(|(_, last)| last),
                location: object.location.clone(),
                size: object.size,
            };
            if !name.ends_with(".parquet") {
                attempts_file |= name == ATTEMPTS_FILE
                    && object
                        .location
                        .prefix_match(&dir)
                        .is_some_and(|below| below.count() == 1);
            } else if name.starts_with("part-") {
                parts.push(entry(part_steps(name)));
            } else if name.starts_with(SCALARS_PREFIX) {
                scalars.push(entry(scalar_seqs(name)));
            }
        }
        for part in parts.iter_mut().filter(|part| part.first.is_none()) {
            let steps = self
                .read_part(part.location.clone(), vec!["step".into()], |batches, _| {
                    let steps: Vec<i64> = batches
                        .iter()
                        .filter_map(|batch| batch.column_by_name("step"))
                        .flat_map(|steps| {
                            (0..steps.len())
                                .filter_map(|row| integer(steps.as_ref(), row))
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    (steps.iter().min().copied(), steps.iter().max().copied())
                })
                .await?;
            (part.first, part.last) = steps;
        }
        let mut with_rows: Vec<i64> = parts.iter().chain(&scalars).map(|object| object.attempt).collect();
        with_rows.sort_unstable();
        with_rows.dedup();
        let listed = if attempts_file {
            self.get(&dir.clone().join(ATTEMPTS_FILE))
                .await?
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .and_then(|document| AttemptOrder::from_json(&document))
        } else {
            None
        };
        let order = match listed {
            Some(mut order) => {
                order.place_unlisted(&with_rows);
                order.attempts()
            }
            None => AttemptOrder::legacy(&with_rows, None).attempts(),
        };
        let mut steps: HashMap<i64, (i64, i64)> = HashMap::new();
        for part in &parts {
            if let (Some(first), Some(last)) = (part.first, part.last) {
                let known = steps.entry(part.attempt).or_insert((first, last));
                *known = (known.0.min(first), known.1.max(last));
            }
        }
        let firsts: Vec<(i64, Option<i64>)> = order
            .iter()
            .map(|attempt| (*attempt, steps.get(attempt).map(|(first, _)| *first)))
            .collect();
        Ok(RankView {
            cutoffs: cutoffs(&firsts),
            parts,
            scalars,
            order,
            steps,
        })
    }

    /// Reads the columns `wanted` of a Parquet object (those it has) and hands the batches and the
    /// object's own top-level column names to `then`, both on the blocking pool.
    async fn read_part<T: Send + 'static>(
        &self,
        location: Path,
        wanted: Vec<String>,
        then: impl FnOnce(&[RecordBatch], Vec<String>) -> T + Send + 'static,
    ) -> Result<T, ReadError> {
        let bytes = self
            .get(&location)
            .await?
            .ok_or_else(|| ReadError::store(format!("{location} was listed and is gone")))?;
        let name = location.to_string();
        tokio::task::spawn_blocking(move || -> Result<T, ReadError> {
            let unreadable = |error: ParquetError| ReadError::internal(format!("{name} cannot be read: {error}"));
            let builder = ParquetRecordBatchReaderBuilder::try_new(bytes).map_err(unreadable)?;
            let names: Vec<String> = builder
                .schema()
                .fields()
                .iter()
                .map(|field| field.name().clone())
                .collect();
            let kept: Vec<usize> = names
                .iter()
                .enumerate()
                .filter(|(_, name)| wanted.iter().any(|wanted| wanted == *name))
                .map(|(index, _)| index)
                .collect();
            let mask = ProjectionMask::roots(builder.parquet_schema(), kept);
            let batches = builder
                .with_projection(mask)
                .build()
                .map_err(unreadable)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| ReadError::internal(format!("{name} cannot be read: {error}")))?;
            Ok(then(&batches, names))
        })
        .await
        .map_err(ReadError::internal)?
    }

    /// The top-level column names of a part, from its footer alone.
    async fn part_columns(&self, object: &RankObject) -> Result<Vec<String>, ReadError> {
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(SuffixFetch {
                store: self.store.as_ref(),
                path: &object.location,
                size: object.size,
            })
            .await
            .map_err(|error| ReadError::store(format!("{}: {error}", object.location)))?;
        self.answered();
        Ok(metadata
            .file_metadata()
            .schema_descr()
            .root_schema()
            .get_fields()
            .iter()
            .map(|field| field.name().to_string())
            .collect())
    }

    /// `GET /v1/runs/{run_id}/status`: `watchdog.json` as stored.
    pub async fn status_text(&self, run_id: &str) -> Result<String, ReadError> {
        let bytes = self
            .get(&self.run_dir(run_id).join("watchdog.json"))
            .await?
            .ok_or_else(|| ReadError::not_found(format!("run {run_id:?} has no watchdog.json yet")))?;
        let document = Json::parse(&bytes)
            .ok_or_else(|| ReadError::internal(format!("watchdog.json of run {run_id:?} is not JSON")))?;
        Ok(document.text())
    }

    /// `GET /v1/runs/{run_id}/ranks/{rank}/report`: `incidents.json` as stored, with `behind` when
    /// its `last_step` is below the stored steps (or it is of another attempt than the newest stored).
    pub async fn report(&self, run_id: &str, rank: i32) -> Result<Json, ReadError> {
        let report = self
            .rank_report(run_id, rank)
            .await?
            .ok_or_else(|| ReadError::not_found(format!("rank {rank} of run {run_id:?} has no incidents.json yet")))?;
        let view = self.rank_view(run_id, rank).await?;
        let mut members = match report {
            Json::Obj(members) => members,
            _ => {
                return Err(ReadError::internal(format!(
                    "incidents.json of rank {rank} is not an object"
                )))
            }
        };
        members.retain(|(key, _)| key != "behind");
        let behind = behind(&Json::Obj(members.clone()), &view);
        members.push(("behind".into(), Json::Bool(behind)));
        Ok(Json::Obj(members))
    }

    /// `GET /v1/runs/{run_id}/incidents`: every rank's incidents, each with its rank, ranks in order.
    pub async fn incidents(&self, run_id: &str) -> Result<Json, ReadError> {
        let status = self.status(run_id).await?;
        let ranks = self.ranks_of(run_id, status.as_ref()).await?.unwrap_or_default();
        let reports: Vec<(i32, Option<Json>)> = futures::stream::iter(ranks)
            .map(|rank| async move { self.rank_report(run_id, rank).await.map(|report| (rank, report)) })
            .buffered(FAN_OUT)
            .try_collect()
            .await?;
        let mut incidents = Vec::new();
        for (rank, report) in reports {
            for incident in report
                .as_ref()
                .and_then(|report| report.get("incidents"))
                .and_then(Json::as_array)
                .unwrap_or(&[])
            {
                if let Json::Obj(members) = incident {
                    let mut with_rank = vec![("rank".to_string(), Json::Int(rank.into()))];
                    with_rank.extend(members.iter().filter(|(key, _)| key != "rank").cloned());
                    incidents.push(Json::Obj(with_rank));
                }
            }
        }
        Ok(Json::obj()
            .with("run_id", run_id)
            .with("incidents", Json::Arr(incidents)))
    }

    /// One rank's state (from the run's status) and the summary of its report.
    async fn rank_summary(&self, run_id: &str, rank: i32, entry: Option<&Json>) -> Result<Json, ReadError> {
        let report = self.rank_report(run_id, rank).await?;
        let mut summary = Json::obj().with("rank", rank);
        for key in ["state", "severity", "attempt", "last_step", "stream"] {
            summary.push(
                key,
                entry.and_then(|entry| entry.get(key)).cloned().unwrap_or(Json::Null),
            );
        }
        let report = match report {
            Some(report) => {
                let view = self.rank_view(run_id, rank).await?;
                report_summary(&report, Some(behind(&report, &view)))
            }
            None => Json::Null,
        };
        summary.push("report", report);
        Ok(summary)
    }

    /// `GET /v1/runs/{run_id}`: `run.json` as stored, the status's summary, and the state and report
    /// summary of at most 1,000 ranks, the lowest, with `ranks_omitted` when some are left out (Q35).
    pub async fn run(&self, run_id: &str) -> Result<Json, ReadError> {
        let status = self.status(run_id).await?;
        let ranks = self
            .ranks_of(run_id, status.as_ref())
            .await?
            .ok_or_else(|| ReadError::run_not_found(run_id))?;
        let manifest = self.manifest(run_id).await?;
        let entries = status_ranks(status.as_ref());
        let listed: Vec<i32> = ranks.iter().copied().take(LISTED_RANKS).collect();
        let summaries: Vec<Json> = futures::stream::iter(listed)
            .map(|rank| self.rank_summary(run_id, rank, entries.get(&rank).copied()))
            .buffered(FAN_OUT)
            .try_collect()
            .await?;
        let mut run = Json::obj()
            .with("run_id", run_id)
            .with("manifest", manifest.unwrap_or(Json::Null))
            .with("status", status.as_ref().map_or(Json::Null, status_summary))
            .with("ranks", Json::Arr(summaries));
        if ranks.len() > LISTED_RANKS {
            run.push("ranks_omitted", ranks.len() - LISTED_RANKS);
        }
        Ok(run)
    }

    /// `GET /v1/runs/{run_id}/ranks`: a page of the run's ranks in order, each with its state and report
    /// summary (Q35).
    pub async fn ranks_page(&self, run_id: &str, limit: usize, token: Option<&str>) -> Result<Json, ReadError> {
        let after = match token {
            Some(token) => {
                let document = token_from(token)?;
                token_query(&document, "ranks")?;
                document.get("r").and_then(Json::as_i64)
            }
            None => None,
        };
        let status = self.status(run_id).await?;
        let ranks = self
            .ranks_of(run_id, status.as_ref())
            .await?
            .ok_or_else(|| ReadError::run_not_found(run_id))?;
        let entries = status_ranks(status.as_ref());
        let mut left: Vec<i32> = ranks
            .into_iter()
            .filter(|rank| after.is_none_or(|after| i64::from(*rank) > after))
            .collect();
        let more = left.len() > limit;
        left.truncate(limit);
        let next = (more && !left.is_empty()).then(|| {
            token_of(
                &Json::obj()
                    .with("v", 1i64)
                    .with("q", "ranks")
                    .with("r", *left.last().unwrap_or(&0)),
            )
        });
        let summaries: Vec<Json> = futures::stream::iter(left)
            .map(|rank| self.rank_summary(run_id, rank, entries.get(&rank).copied()))
            .buffered(FAN_OUT)
            .try_collect()
            .await?;
        let mut page = Json::obj().with("run_id", run_id).with("ranks", Json::Arr(summaries));
        if let Some(next) = next {
            page.push("next_page_token", next);
        }
        Ok(page)
    }

    /// `GET .../series`: a bounded series of one rank (section 3.1), or of a logged scalar (section 5).
    pub async fn series(
        &self,
        run_id: &str,
        rank: i32,
        query: &SeriesQuery,
        held: Option<Held>,
    ) -> Result<Json, ReadError> {
        let view = self.rank_view(run_id, rank).await?;
        let mut points: Vec<Point> = match &query.kind {
            Kind::Scalar(name) => self.scalar_points(&view, name, query).await?,
            kind => self.kind_points(&view, kind, query).await?,
        };
        if query.all {
            points.sort_by_key(|(attempt, step, _)| (view.position(*attempt), *step));
        } else {
            points.sort_by_key(|(_, step, _)| *step);
        }
        let values: Vec<f64> = points.iter().map(|(_, _, value)| *value).collect();
        let (kept, buckets) = downsample(&values, query.points);
        let written: Vec<Json> = kept
            .iter()
            .map(|at| {
                let (attempt, step, value) = points[*at];
                let mut point = Vec::with_capacity(3);
                if query.all {
                    point.push(Json::Int(attempt));
                }
                point.extend([Json::Int(step), Json::Float(value)]);
                Json::Arr(point)
            })
            .collect();
        Ok(Json::obj()
            .with("points", Json::Arr(written))
            .with("downsampled", buckets.is_some())
            .with("of", points.len())
            .with("buckets", buckets)
            .with("stored_through", view.stored_through())
            .with("held", held_json(held)))
    }

    async fn kind_points(&self, view: &RankView, kind: &Kind, query: &SeriesQuery) -> Result<Vec<Point>, ReadError> {
        let parts: Vec<RankObject> = view
            .parts
            .iter()
            .filter(|part| meets(part, query.from_step, query.to_step))
            .filter(|part| {
                query.all
                    || view
                        .cutoffs
                        .get(&part.attempt)
                        .copied()
                        .flatten()
                        .is_none_or(|cut| part.first.is_none_or(|first| first < cut))
            })
            .cloned()
            .collect();
        let read: Vec<Vec<Point>> = futures::stream::iter(parts)
            .map(|part: RankObject| {
                let kind = kind.clone();
                let attempt = part.attempt;
                self.read_part(part.location.clone(), kind.columns(), move |batches, _| {
                    let mut points = Vec::new();
                    for batch in batches {
                        let Some(steps) = batch.column_by_name("step") else {
                            continue;
                        };
                        for row in 0..batch.num_rows() {
                            if let (Some(step), Some(value)) = (integer(steps.as_ref(), row), kind.value(batch, row)) {
                                points.push((attempt, step, value));
                            }
                        }
                    }
                    points
                })
            })
            .buffered(4)
            .try_collect()
            .await?;
        Ok(read
            .into_iter()
            .flatten()
            .filter(|(attempt, step, _)| {
                in_range(*step, query.from_step, query.to_step) && (query.all || view.kept(*attempt, *step))
            })
            .collect())
    }

    /// A logged scalar's points (section 5, `WAVE_AL_CONTRACT.md` section 4.6): the training rows'
    /// `scalars` values and the scalar-only rows' points by step; at one step a scalar-only point stands
    /// over a training value, and among scalar-only points the later attempt's, then the highest `seq`.
    /// Resolved, both kinds of row take the training rows' cutoffs; with `attempts=all` each attempt keeps
    /// its own points. The same points as `evidence.scalar_series` on the same store.
    async fn scalar_points(&self, view: &RankView, name: &str, query: &SeriesQuery) -> Result<Vec<Point>, ReadError> {
        let kind = Kind::Scalar(name.to_string());
        let read = |objects: &[RankObject], with_seq: bool| {
            let objects: Vec<RankObject> = objects.to_vec();
            let kind = kind.clone();
            async move {
                futures::stream::iter(objects)
                    .map(|object| {
                        let kind = kind.clone();
                        let mut columns = kind.columns();
                        columns.push("seq".into());
                        self.read_part(object.location.clone(), columns, move |batches, _| {
                            let mut points = Vec::new();
                            for batch in batches {
                                let Some(steps) = batch.column_by_name("step") else {
                                    continue;
                                };
                                let seqs = batch.column_by_name("seq");
                                for row in 0..batch.num_rows() {
                                    let seq = seqs.and_then(|seqs| integer(seqs.as_ref(), row));
                                    // A part's rows are training rows; an object of scalar-only rows is read
                                    // for rows with a `seq` only.
                                    if with_seq && seq.is_none() {
                                        continue;
                                    }
                                    if let (Some(step), Some(value)) =
                                        (integer(steps.as_ref(), row), kind.value(batch, row))
                                    {
                                        points.push((object.attempt, step, seq.unwrap_or(0), value));
                                    }
                                }
                            }
                            points
                        })
                    })
                    .buffered(4)
                    .try_collect::<Vec<Vec<(i64, i64, i64, f64)>>>()
                    .await
                    .map(|read| read.into_iter().flatten().collect::<Vec<_>>())
            }
        };
        let training = read(&view.parts, false).await?;
        let mut scalar_only = read(&view.scalars, true).await?;
        let keep = |attempt: i64, step: i64| {
            in_range(step, query.from_step, query.to_step) && (query.all || view.kept(attempt, step))
        };
        scalar_only.sort_by_key(|(attempt, _, seq, _)| (view.position(*attempt), *seq));
        if query.all {
            let mut by_attempt: BTreeMap<(usize, i64), BTreeMap<i64, f64>> = BTreeMap::new();
            for (attempt, step, _, value) in training.iter().chain(&scalar_only) {
                if keep(*attempt, *step) {
                    by_attempt
                        .entry((view.position(*attempt), *attempt))
                        .or_default()
                        .insert(*step, *value);
                }
            }
            return Ok(by_attempt
                .into_iter()
                .flat_map(|((_, attempt), points)| points.into_iter().map(move |(step, value)| (attempt, step, value)))
                .collect());
        }
        let mut training: Vec<(i64, i64, i64, f64)> =
            training.into_iter().filter(|(a, s, _, _)| keep(*a, *s)).collect();
        training.sort_by_key(|(_, step, _, _)| *step);
        let mut points: BTreeMap<i64, (i64, f64)> = BTreeMap::new();
        for (attempt, step, _, value) in training
            .into_iter()
            .chain(scalar_only.into_iter().filter(|(a, s, _, _)| keep(*a, *s)))
        {
            points.insert(step, (attempt, value));
        }
        Ok(points
            .into_iter()
            .map(|(step, (attempt, value))| (attempt, step, value))
            .collect())
    }

    /// `GET .../rows`: a page of a complete scan by step range with named columns (section 3.2).
    pub async fn rows(
        &self,
        run_id: &str,
        rank: i32,
        query: &RowsQuery,
        held: Option<Held>,
    ) -> Result<Json, ReadError> {
        let view = self.rank_view(run_id, rank).await?;
        let fingerprint = query.fingerprint();
        // Where the page starts: after the token's row, whose view must still be the store's.
        let after: Option<(usize, i64, i64)> = match &query.page_token {
            Some(token) => {
                let document = token_from(token)?;
                token_query(&document, &fingerprint)?;
                let (Some(attempt), Some(step)) = (
                    document.get("a").and_then(Json::as_i64),
                    document.get("s").and_then(Json::as_i64),
                ) else {
                    return Err(ReadError::bad_parameter("page_token", "not a token this server gave"));
                };
                let now = if query.all {
                    view.view_all(attempt)
                } else {
                    Some(view.view(step))
                };
                if now.as_ref() != document.get("view") {
                    return Err(ReadError::view_changed());
                }
                Some((view.position(attempt), attempt, step))
            }
            None => None,
        };
        let key = |attempt: i64, step: i64| {
            if query.all {
                (view.position(attempt), step)
            } else {
                (0, step)
            }
        };
        let past = |attempt: i64, step: i64| match after {
            None => true,
            Some((position, _, at)) => key(attempt, step) > if query.all { (position, at) } else { (0, at) },
        };
        let wanted: Vec<String> = IDENTITY
            .iter()
            .map(|name| name.to_string())
            .chain(query.columns.iter().cloned())
            .collect();
        // The parts that can hold a row of this page, in the order their rows come.
        let mut parts: Vec<&RankObject> = view
            .parts
            .iter()
            .filter(|part| meets(part, query.from_step, query.to_step))
            .filter(|part| {
                query.all
                    || view
                        .cutoffs
                        .get(&part.attempt)
                        .copied()
                        .flatten()
                        .is_none_or(|cut| part.first.is_none_or(|first| first < cut))
            })
            .filter(|part| part.last.is_none_or(|last| past(part.attempt, last)))
            .collect();
        parts.sort_by_key(|part| key(part.attempt, part.first.unwrap_or(i64::MIN)));
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut read: BTreeSet<Path> = BTreeSet::new();
        let mut rows: Vec<ScanRow> = Vec::new();
        for part in &parts {
            if rows.len() > query.page_size {
                let boundary = key(rows[query.page_size].attempt, rows[query.page_size].step);
                if key(part.attempt, part.first.unwrap_or(i64::MIN)) > boundary {
                    break;
                }
            }
            let (attempt, run, columns) = (part.attempt, run_id.to_string(), query.columns.clone());
            let scanned: ScanPart = self
                .read_part(part.location.clone(), wanted.clone(), move |batches, names| {
                    scan_part(batches, names, attempt, &run, rank, &columns)
                })
                .await?;
            read.insert(part.location.clone());
            seen.extend(scanned.columns);
            rows.extend(scanned.rows.into_iter().filter(|row| {
                in_range(row.step, query.from_step, query.to_step)
                    && (query.all || view.kept(row.attempt, row.step))
                    && past(row.attempt, row.step)
            }));
            rows.sort_by_key(|row| key(row.attempt, row.step));
        }
        // A column no part of the rank has is refused (section 3.2); the parts not read are asked by
        // their footers only when a named column was in none of the parts read.
        let mut missing: Vec<&String> = query.columns.iter().filter(|name| !seen.contains(*name)).collect();
        if !missing.is_empty() {
            for part in view.parts.iter().filter(|part| !read.contains(&part.location)) {
                seen.extend(self.part_columns(part).await?);
                missing.retain(|name| !seen.contains(*name));
                if missing.is_empty() {
                    break;
                }
            }
        }
        if let Some(name) = missing.first() {
            return Err(ReadError::unknown_column(name));
        }
        let mut written: Vec<Json> = Vec::new();
        let mut bytes = 0usize;
        let mut last: Option<(i64, i64)> = None;
        let total = rows.len();
        for row in rows.into_iter().take(query.page_size) {
            let text_len = row.json.text().len() + 1;
            if !written.is_empty() && bytes + text_len > PAGE_BYTES {
                break;
            }
            bytes += text_len;
            last = Some((row.attempt, row.step));
            written.push(row.json);
        }
        let more = total > written.len();
        let mut page = Json::obj().with("rows", Json::Arr(written));
        if let (true, Some((attempt, step))) = (more, last) {
            let view_now = if query.all {
                view.view_all(attempt).unwrap_or(Json::Null)
            } else {
                view.view(step)
            };
            page.push(
                "next_page_token",
                token_of(
                    &Json::obj()
                        .with("v", 1i64)
                        .with("q", fingerprint.as_str())
                        .with("a", attempt)
                        .with("s", step)
                        .with("view", view_now),
                ),
            );
        }
        page.push("stored_through", view.stored_through());
        page.push("held", held_json(held));
        Ok(page)
    }
}

/// The rows of one part as a scan writes them: the identity keys, then each named column (null where
/// the part has none).
fn scan_part(
    batches: &[RecordBatch],
    names: Vec<String>,
    attempt: i64,
    run_id: &str,
    rank: i32,
    columns: &[String],
) -> ScanPart {
    let mut rows = Vec::new();
    for batch in batches {
        let Some(steps) = batch.column_by_name("step") else {
            continue;
        };
        let runs = batch.column_by_name("run_id");
        let ranks = batch.column_by_name("rank");
        let named: Vec<Option<&ArrayRef>> = columns.iter().map(|name| batch.column_by_name(name)).collect();
        for row in 0..batch.num_rows() {
            let Some(step) = integer(steps.as_ref(), row) else {
                continue;
            };
            let mut json = Json::obj()
                .with(
                    "run_id",
                    runs.and_then(|runs| text(runs.as_ref(), row)).unwrap_or(run_id),
                )
                .with(
                    "rank",
                    ranks
                        .and_then(|ranks| integer(ranks.as_ref(), row))
                        .unwrap_or(rank.into()),
                )
                .with("attempt", attempt)
                .with("step", step);
            for (name, column) in columns.iter().zip(&named) {
                json.push(name, column.map_or(Json::Null, |column| cell(column.as_ref(), row)));
            }
            rows.push(ScanRow { attempt, step, json });
        }
    }
    ScanPart { columns: names, rows }
}

/// Each rank's entry of a status's `ranks`, by rank.
fn status_ranks(status: Option<&Json>) -> BTreeMap<i32, &Json> {
    status
        .and_then(|status| status.get("ranks"))
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|entry| Some((i32::try_from(entry.get("rank")?.as_i64()?).ok()?, entry)))
        .collect()
}

/// The keys of a status a run's answer carries: its summary and when it was written, the world size,
/// whether the server that wrote it was running, and the missing ranks.
fn status_summary(status: &Json) -> Json {
    let mut summary = Json::obj();
    for (from, to) in [
        ("summary", "state"),
        ("written_at_ms", "written_at_ms"),
        ("world_size", "world_size"),
        ("server_running", "server_running"),
        ("abandoned", "abandoned"),
        ("missing_ranks", "missing_ranks"),
        ("missing_ranks_omitted", "missing_ranks_omitted"),
    ] {
        if let Some(value) = status.get(from) {
            summary.push(to, value.clone());
        }
    }
    summary
}

/// A report that stops before the newest stored part of the newest attempt with parts, or is of another
/// attempt: `behind` in `ingest.rs`, as `read_server_report` in `evidence.py` reads a report.
fn behind(report: &Json, view: &RankView) -> bool {
    let newest = view
        .order
        .iter()
        .rev()
        .find_map(|attempt| view.steps.get(attempt).map(|(_, last)| (*attempt, *last)));
    let Some((attempt, last)) = newest else {
        return false;
    };
    let at = (
        report.get("attempt").and_then(Json::as_i64),
        report.get("last_step").and_then(Json::as_i64).unwrap_or(i64::MIN),
    );
    at.0 != Some(attempt) || at.1 < last
}

/// What a run's answer says of a rank's report: where it stops, how many incidents of each class it
/// holds, how many kinds it could not check, and whether it is behind the store.
fn report_summary(report: &Json, behind: Option<bool>) -> Json {
    let incidents = report.get("incidents").and_then(Json::as_array).unwrap_or(&[]);
    let mut by_class: BTreeMap<String, u64> = BTreeMap::new();
    for incident in incidents {
        *by_class.entry(class_of(incident)).or_default() += 1;
    }
    let mut summary = Json::obj()
        .with("attempt", report.get("attempt").cloned().unwrap_or(Json::Null))
        .with("last_step", report.get("last_step").cloned().unwrap_or(Json::Null))
        .with("steps", report.get("steps").cloned().unwrap_or(Json::Null))
        .with("incidents", incidents.len())
        .with(
            "by_class",
            Json::Obj(by_class.into_iter().map(|(class, n)| (class, Json::UInt(n))).collect()),
        )
        .with(
            "not_checked",
            report
                .get("not_checked")
                .and_then(Json::as_array)
                .map_or(0, <[Json]>::len),
        );
    if let Some(behind) = behind {
        summary.push("behind", behind);
    }
    summary
}

/// An incident's class: its own `class`, else its kind's (`detect::incident_class`), else `unknown`.
fn class_of(incident: &Json) -> String {
    incident
        .get("class")
        .and_then(Json::as_str)
        .or_else(|| {
            incident
                .get("kind")
                .and_then(Json::as_str)
                .and_then(crate::detect::incident_class)
        })
        .unwrap_or("unknown")
        .to_string()
}

// --- the runs listing from the store (section 2.6) ---------------------------------------------

/// `GET /v1/runs` from the store alone: one delimited listing of `runs/`, every run's
/// `watchdog.json` (and `run.json` when `project` is asked for), then for the page's runs their
/// `run.json`, a delimited listing of each run's folder and each rank's `incidents.json`. What the
/// catalog answers without a listing; the cost grows with the runs in the store (section 13.2).
pub struct StoreRuns {
    reader: Arc<StoreReader>,
}

impl StoreRuns {
    pub fn new(reader: Arc<StoreReader>) -> Self {
        Self { reader }
    }
}

/// A run's place in the listing: newest status first (a run with none after every run with one), then by
/// run ID.
fn listing_key(written: Option<i64>, run_id: &str) -> (bool, i64, String) {
    (
        written.is_none(),
        written.map_or(0, |written| -written),
        run_id.to_string(),
    )
}

impl RunsListing for StoreRuns {
    fn runs_page<'a>(&'a self, query: &'a RunsQuery) -> BoxFuture<'a, Result<Page, ReadError>> {
        async move {
            let filters = format!("{:?}|{:?}", query.project, query.state);
            let after = match &query.page_token {
                Some(token) => {
                    let document = token_from(token)?;
                    token_query(&document, &filters)?;
                    let run = document.get("r").and_then(Json::as_str).unwrap_or_default().to_string();
                    Some(listing_key(document.get("w").and_then(Json::as_i64), &run))
                }
                None => None,
            };
            let reader = &self.reader;
            let ids = reader.run_ids().await?;
            let mut runs: Vec<(String, Option<Json>, Option<Json>)> = futures::stream::iter(ids)
                .map(|run_id| async move {
                    let status = reader.status(&run_id).await?;
                    let manifest = if query.project.is_some() {
                        reader.manifest(&run_id).await?
                    } else {
                        None
                    };
                    Ok::<_, ReadError>((run_id, status, manifest))
                })
                .buffer_unordered(FAN_OUT)
                .try_collect()
                .await?;
            runs.retain(|(_, status, manifest)| {
                let state = status
                    .as_ref()
                    .and_then(|status| status.get("summary"))
                    .and_then(Json::as_str);
                let project = manifest
                    .as_ref()
                    .and_then(|manifest| manifest.get("project"))
                    .and_then(Json::as_str);
                query.state.as_deref().is_none_or(|wanted| state == Some(wanted))
                    && query.project.as_deref().is_none_or(|wanted| project == Some(wanted))
            });
            let written = |status: &Option<Json>| {
                status
                    .as_ref()
                    .and_then(|status| status.get("written_at_ms"))
                    .and_then(Json::as_i64)
            };
            runs.sort_by_cached_key(|(run_id, status, _)| listing_key(written(status), run_id));
            if let Some(after) = &after {
                runs.retain(|(run_id, status, _)| listing_key(written(status), run_id) > *after);
            }
            let more = runs.len() > query.limit;
            runs.truncate(query.limit);
            let next_page_token = match (more, runs.last()) {
                (true, Some((run_id, status, _))) => Some(token_of(
                    &Json::obj()
                        .with("v", 1i64)
                        .with("q", filters.as_str())
                        .with("w", written(status))
                        .with("r", run_id.as_str()),
                )),
                _ => None,
            };
            let items: Vec<Json> = futures::stream::iter(runs)
                .map(|(run_id, status, manifest)| async move {
                    let manifest = match manifest {
                        Some(manifest) => Some(manifest),
                        None => reader.manifest(&run_id).await?,
                    };
                    let ranks = reader.ranks_of(&run_id, status.as_ref()).await?.unwrap_or_default();
                    let run = run_id.as_str();
                    let reports: Vec<(i32, Option<Json>)> = futures::stream::iter(ranks.iter().copied())
                        .map(|rank| async move { reader.rank_report(run, rank).await.map(|report| (rank, report)) })
                        .buffered(FAN_OUT)
                        .try_collect()
                        .await?;
                    Ok::<_, ReadError>(run_entry(
                        &run_id,
                        manifest.as_ref(),
                        status.as_ref(),
                        ranks.len(),
                        &reports,
                    ))
                })
                .buffered(FAN_OUT)
                .try_collect()
                .await?;
            Ok(Page { items, next_page_token })
        }
        .boxed()
    }
}

/// One run of `GET /v1/runs` (section 2.2), the keys of the catalog's `runs` row (section 1.3) with the
/// incident counts by class, the first incident and the `kind_checks` coverage of its ranks' reports.
pub fn run_entry(
    run_id: &str,
    manifest: Option<&Json>,
    status: Option<&Json>,
    ranks: usize,
    reports: &[(i32, Option<Json>)],
) -> Json {
    let field = |document: Option<&Json>, key: &str| {
        document
            .and_then(|document| document.get(key))
            .cloned()
            .unwrap_or(Json::Null)
    };
    let last_step = status_ranks(status)
        .values()
        .filter_map(|entry| entry.get("last_step").and_then(Json::as_i64))
        .chain(
            reports
                .iter()
                .filter_map(|(_, report)| report.as_ref()?.get("last_step")?.as_i64()),
        )
        .max();
    let mut by_class: BTreeMap<String, u64> = BTreeMap::new();
    let mut coverage: BTreeMap<String, u64> = BTreeMap::new();
    let mut first: Option<(i64, i32, Json)> = None;
    for (rank, report) in reports {
        let Some(report) = report else { continue };
        for incident in report.get("incidents").and_then(Json::as_array).unwrap_or(&[]) {
            let class = class_of(incident);
            *by_class.entry(class.clone()).or_default() += 1;
            let step = incident.get("step").and_then(Json::as_i64).unwrap_or(i64::MAX);
            if first.as_ref().is_none_or(|(at, by, _)| (step, *rank) < (*at, *by)) {
                let entry = Json::obj()
                    .with("rank", *rank)
                    .with("kind", incident.get("kind").cloned().unwrap_or(Json::Null))
                    .with("class", class)
                    .with("step", incident.get("step").cloned().unwrap_or(Json::Null));
                first = Some((step, *rank, entry));
            }
        }
        if let Some(Json::Obj(checks)) = report.get("kind_checks") {
            for (_, check) in checks {
                let state = check
                    .get("state")
                    .and_then(Json::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                *coverage.entry(state).or_default() += 1;
            }
        }
    }
    let counts = |map: BTreeMap<String, u64>| Json::Obj(map.into_iter().map(|(key, n)| (key, Json::UInt(n))).collect());
    Json::obj()
        .with("run_id", run_id)
        .with("project", field(manifest, "project"))
        .with("name", field(manifest, "name"))
        .with("state", field(status, "summary"))
        .with("last_step", last_step)
        .with("ranks", ranks)
        .with("world_size", field(status, "world_size"))
        .with("status_written_ms", field(status, "written_at_ms"))
        .with("incidents", counts(by_class))
        .with("first_incident", first.map_or(Json::Null, |(_, _, entry)| entry))
        .with("kind_checks", counts(coverage))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_keeps_the_order_it_reads_and_writes_non_finite_numbers_as_the_sdk_does() {
        let document = Json::parse(br#"{"z": 1, "a": [1.5, null, "x"], "m": {"b": 2, "a": 3}}"#).unwrap();
        assert_eq!(document.text(), r#"{"z":1,"a":[1.5,null,"x"],"m":{"b":2,"a":3}}"#);
        let numbers = Json::Arr(vec![
            Json::Float(f64::NAN),
            Json::Float(f64::INFINITY),
            Json::Float(f64::NEG_INFINITY),
            Json::Float(1.0),
            Json::Float32(0.1),
        ]);
        assert_eq!(numbers.text(), r#"["nan","inf","-inf",1.0,0.1]"#);
    }

    #[test]
    fn a_token_reads_back_and_anything_else_is_refused() {
        let token = token_of(&Json::obj().with("v", 1i64).with("q", "x").with("s", 3i64));
        assert!(token.bytes().all(|byte| byte.is_ascii_hexdigit()));
        let back = token_from(&token).unwrap();
        assert_eq!(back.get("s").and_then(Json::as_i64), Some(3));
        for bad in ["", "zz", "abc", "7b7d"] {
            let error = token_from(bad).unwrap_err();
            assert_eq!((error.status, error.code), (400, "bad_parameter"), "{bad}");
        }
    }

    #[test]
    fn a_rank_outside_the_limit_is_a_bad_parameter() {
        assert_eq!(parse_rank("0"), Ok(0));
        assert_eq!(parse_rank("99999"), Ok(99_999));
        for bad in ["100000", "-1", "x", "1.5", ""] {
            assert_eq!(parse_rank(bad).unwrap_err().code, "bad_parameter", "{bad}");
        }
    }

    #[test]
    fn the_cutoffs_are_resolves_and_an_attempt_of_scalar_rows_only_cuts_nothing() {
        let cut = cutoffs(&[(1, Some(0)), (2, None), (3, Some(6))]);
        assert_eq!((cut[&1], cut[&2], cut[&3]), (Some(6), Some(6), None));
        let resolved = crate::detect::resolve(&[(1, 0), (3, 6)]);
        assert_eq!((resolved[&1], resolved[&3]), (cut[&1], cut[&3]));
    }

    #[test]
    fn a_query_refuses_what_its_path_does_not_take_and_a_value_out_of_range() {
        let query = Query::parse(Some("limit=5&typo=1"));
        assert_eq!(query.only(&["limit"]).unwrap_err().code, "bad_parameter");
        let query = Query::parse(Some("limit=5&limit=6"));
        assert!(query.only(&["limit"]).unwrap_err().message.contains("more than once"));
        let query = Query::parse(Some("limit=0"));
        assert_eq!(
            query.int("limit", Some(100), 1, 1000).unwrap_err().code,
            "bad_parameter"
        );
        assert_eq!(Query::parse(None).int("limit", Some(100), 1, 1000), Ok(Some(100)));
    }

    #[test]
    fn a_kind_needs_its_name_and_a_plain_kind_takes_none() {
        assert_eq!(
            Kind::parse(Some("layer"), Some("model.blocks.0.mlp.rms")).unwrap(),
            Kind::Layer("model.blocks.0.mlp".into(), "rms".into())
        );
        assert_eq!(Kind::parse(Some("grad_norm"), None).unwrap(), Kind::Column("grad_norm"));
        for (kind, name) in [
            (Some("layer"), Some("nodot")),
            (Some("scalar"), None),
            (Some("grad_norm"), Some("x")),
            (None, None),
            (Some("loss"), None),
        ] {
            assert_eq!(
                Kind::parse(kind, name).unwrap_err().code,
                "bad_parameter",
                "{kind:?} {name:?}"
            );
        }
    }
}
