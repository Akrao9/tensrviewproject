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
//! JSON is written by hand ([`Json`]): this crate's `serde_json` has no `preserve_order` feature, so its
//! `Value` sorts the keys of an object. [`Json`] keeps the order it is given and reads stored documents
//! in their own order. A document the catalog holds was written there through `Value`, so its keys come
//! back sorted (`catalog/writer.rs`, `text`); the same document read from the store keeps its own order.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, MapArray, StructArray};
use arrow::datatypes::{
    DataType, Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type, UInt32Type, UInt64Type,
    UInt8Type,
};
use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use parquet::file::metadata::ParquetMetaDataReader;
use serde::de::{Deserialize, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::catalog::read::{
    FirstIncident, RankIncident, RankSummary, RanksPage, ReportSummary, RunDetail, RunSummary, RunsCursor,
};
use crate::catalog::{CatalogReader, CatalogState};
use crate::storage::{
    attempt_of, name_seqs, name_steps, AttemptOrder, FooterSuffixFetch, ATTEMPTS_FILE, SCALARS_PREFIX, STORE_FILE,
};
use crate::watchdog::MAX_RANKS;

mod router_counts;
pub use router_counts::{RouterPrepared, RouterQuery, ROUTER_CELLS, ROUTER_EXPERTS};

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

/// The first read from the end of a part when only its columns are wanted, as `storage.rs` reads a
/// footer.
const FOOTER_PREFETCH_BYTES: usize = 64 * 1024;

/// Parts a series or a scan reads at once.
pub const PARTS_AT_ONCE: usize = 8;

/// Rows a scan decodes at once: a part is read in batches of this many, and a page stops between two.
const SCAN_BATCH_ROWS: usize = 256;

/// The longest run ID a run can have on local disk: a run ID is a folder's name (255 bytes on Linux and
/// macOS).
pub const MAX_RUN_ID_BYTES: usize = 255;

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
            // An object of the read API's own never names a key twice (a stored document is read as it is).
            debug_assert!(
                !members.iter().any(|(name, _)| name == key),
                "the key {key:?} is written twice"
            );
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

    pub fn write<O: Out + ?Sized>(&self, out: &mut O) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Json::Int(value) => {
                let _ = std::fmt::Write::write_fmt(out, format_args!("{value}"));
            }
            Json::UInt(value) => {
                let _ = std::fmt::Write::write_fmt(out, format_args!("{value}"));
            }
            Json::Float(value) => write_float(out, *value),
            Json::Float32(value) if value.is_finite() => {
                let _ = std::fmt::Write::write_fmt(out, format_args!("{value:?}"));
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

/// Where JSON text is written: a `String`, or a body in pieces (`Pieces`).
pub trait Out: std::fmt::Write {
    fn push_str(&mut self, text: &str);
    fn push(&mut self, c: char);
}

impl Out for String {
    fn push_str(&mut self, text: &str) {
        String::push_str(self, text);
    }
    fn push(&mut self, c: char) {
        String::push(self, c);
    }
}

/// A body written in pieces of at most `PIECE` bytes, each allocated whole when it is begun: no body,
/// however long, is one large allocation. This Mac's allocator keeps a freed large block in a cache
/// it does not give back (`malloc_zone_pressure_relief` gave back none, Nov 28, 2026), so bodies of
/// one large block left the process a body larger after each read; blocks of 1 MiB are its medium
/// blocks, reused by the next body.
#[derive(Default)]
pub struct Pieces {
    done: Vec<String>,
    current: String,
    len: usize,
}

/// A piece of a body.
pub const PIECE: usize = 1024 * 1024;

impl Pieces {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The pieces, in order.
    pub fn into_strings(mut self) -> Vec<String> {
        if !self.current.is_empty() {
            self.done.push(std::mem::take(&mut self.current));
        }
        self.done
    }
}

impl From<String> for Pieces {
    fn from(text: String) -> Self {
        Self {
            len: text.len(),
            done: Vec::new(),
            current: text,
        }
    }
}

impl Out for Pieces {
    fn push_str(&mut self, mut text: &str) {
        self.len += text.len();
        while !text.is_empty() {
            if self.current.capacity() == 0 {
                self.current.reserve_exact(PIECE);
            }
            let room = PIECE.saturating_sub(self.current.len());
            if text.len() <= room {
                self.current.push_str(text);
                return;
            }
            let mut cut = room;
            while cut > 0 && !text.is_char_boundary(cut) {
                cut -= 1;
            }
            self.current.push_str(&text[..cut]);
            text = &text[cut..];
            self.done.push(std::mem::take(&mut self.current));
        }
    }

    fn push(&mut self, c: char) {
        let mut buf = [0u8; 4];
        Out::push_str(self, c.encode_utf8(&mut buf));
    }
}

impl std::fmt::Write for Pieces {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        Out::push_str(self, text);
        Ok(())
    }
}

/// A finite number in Rust's shortest form that reads back as the same number (`{:?}`: `1.0`, `0.1`,
/// `1e21`), written in place with no allocation; a non-finite one as the SDK's string.
fn write_float<O: Out + ?Sized>(out: &mut O, value: f64) {
    if value.is_nan() {
        out.push_str("\"nan\"");
    } else if value.is_infinite() {
        out.push_str(if value > 0.0 { "\"inf\"" } else { "\"-inf\"" });
    } else {
        let _ = write!(out, "{value:?}");
    }
}

/// A JSON string, escaped in place (`"`, `\\`, and every control character), its runs of plain
/// characters written whole.
fn write_str<O: Out + ?Sized>(out: &mut O, text: &str) {
    out.push('"');
    let mut plain = 0usize;
    for (at, c) in text.char_indices() {
        let escaped = match c {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            c if (c as u32) < 0x20 => "",
            _ => continue,
        };
        out.push_str(&text[plain..at]);
        if escaped.is_empty() {
            let _ = write!(out, "\\u{:04x}", c as u32);
        } else {
            out.push_str(escaped);
        }
        plain = at + c.len_utf8();
    }
    out.push_str(&text[plain..]);
    out.push('"');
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
                // A key named twice keeps its first place and its last value, as Python's `json` reads
                // it into a `dict` (the SDK's readers are the reference), and as serde_json's own map
                // keeps the last value: one document reads the same on the store path and in the catalog.
                // A small object is searched in place; past 16 keys an index of their places is kept.
                let mut members: Vec<(String, Json)> = Vec::new();
                let mut places: Option<HashMap<String, usize>> = None;
                while let Some((key, value)) = map.next_entry::<String, Json>()? {
                    let at = match &places {
                        Some(places) => places.get(&key).copied(),
                        None => members.iter().position(|(name, _)| *name == key),
                    };
                    match at {
                        Some(at) => members[at].1 = value,
                        None => {
                            if let Some(places) = places.as_mut() {
                                places.insert(key.clone(), members.len());
                            }
                            members.push((key, value));
                            if places.is_none() && members.len() >= 16 {
                                places = Some(
                                    members
                                        .iter()
                                        .enumerate()
                                        .map(|(at, (name, _))| (name.clone(), at))
                                        .collect(),
                                );
                            }
                        }
                    }
                }
                Ok(Json::Obj(members))
            }
        }
        deserializer.deserialize_any(JsonVisitor)
    }
}

// --- what a read will hold ----------------------------------------------------------------------

/// The least a read reserves of the budget: a listing's or a status's body and buffers.
const RESERVE_FLOOR_BYTES: usize = 64 * 1024;

/// What a page of rows reserves beyond its rows: brackets, token, `stored_through` and `held`.
const PAGE_WRAPPER_BYTES: usize = 64 * 1024;

/// A row's identity as JSON (`run_id`, `rank`, `attempt`, `step` and their names).
const ROW_IDENTITY_BYTES: usize = 96;

/// A part this small is fetched whole by its footer's read (`FOOTER_PREFETCH_BYTES`): a series decodes
/// it in its first pass and keeps its points for the second.
pub const SMALL_PART: u64 = FOOTER_PREFETCH_BYTES as u64;

/// What a series' first pass keeps of small parts' points for its second.
pub const KEEP_BYTES: usize = 16 * 1024 * 1024;

/// A point held in memory (its step, its value and their place in a vector), taken as this many bytes.
pub const POINT_BYTES: usize = 64;

/// What a series may hold of points to sort (objects whose steps go back, or a store read with every
/// point held): at most `cap` bytes at once, counted for the whole read, not for each object; each new
/// most is told to `charge` while it is held, which the read API overdraws on the read's share
/// (`http.rs`), so those bytes are counted in the budget while the series holds them.
#[derive(Clone)]
pub struct SortHold {
    pub cap: usize,
    pub charge: Arc<dyn Fn(usize) + Send + Sync>,
}

impl SortHold {
    /// At most `cap` bytes, charged to nothing.
    pub fn uncharged(cap: usize) -> Self {
        Self {
            cap,
            charge: Arc::new(|_| {}),
        }
    }
}

/// A point of a scalars object whose steps go back, held to be sorted: its step, its number and its
/// place (a value that is not a number is held beside, in a map).
pub const SORTED_POINT_BYTES: usize = 20;

/// How many bytes of JSON a byte of a column's uncompressed Parquet becomes: a string or bytes column
/// about its own size (its quotes, few escapes), a number about three times (an 8-byte double is up to
/// 24 characters). Nested columns are counted by their leaves.
fn json_width(physical: parquet::basic::Type) -> f64 {
    match physical {
        parquet::basic::Type::BYTE_ARRAY | parquet::basic::Type::FIXED_LEN_BYTE_ARRAY => 1.1,
        _ => 3.0,
    }
}

/// What a page of rows read and will hold: the rank's view and its cost in bytes.
pub struct RowsPrepared {
    view: RankView,
    cost: usize,
}

/// The most bytes a part's footer may count for a row's width, a row group fetched or a batch decoded (2^60, an
/// exbibyte, on a 64-bit host; far past any part a server writes): a footer that counts more cannot be the store's, and with one past it
/// the page's estimate, and the budget it is taken from, could count past what a `usize` holds.
const LARGEST_SHAPE: usize = usize::MAX / 16;

/// A part whose footer counts more bytes than [`LARGEST_SHAPE`], or more than an `i64` holds: unreadable.
fn past_counting(location: &Path) -> ReadError {
    ReadError::unreadable(location, "its footer counts more bytes than any part holds")
}

/// A part as a page's estimate sizes it (`StoreReader::part_shape`): a row's JSON width, the bytes a scan
/// fetches of its largest row group, and a decoded batch.
#[derive(Clone, Copy, Default)]
struct PartShape {
    width: usize,
    fetch: usize,
    batch: usize,
}

/// What decoding a part holds whatever its size (its readers' and codec's buffers): 0.95 MB live at the peak
/// of a page of five narrow rows from a part of 50, against a counting allocator (Nov 29, 2026).
const DECODE_FLOOR_BYTES: usize = 1024 * 1024;

/// The footers a page's estimate reads at once, ahead of its walk over the parts. A page reads at most
/// `page_size` and one parts (each holds a row at least), and its estimate reads each one's footer.
const FOOTERS_AT_ONCE: usize = 16;

impl RowsPrepared {
    pub fn cost(&self) -> usize {
        self.cost
    }
}

/// What a series read and will hold: the rank's view and its cost in bytes.
pub struct SeriesPrepared {
    view: RankView,
    cost: usize,
}

impl SeriesPrepared {
    pub fn cost(&self) -> usize {
        self.cost
    }
}

// --- documents written as they are read ------------------------------------------------------------

/// A document's bytes as they are read from the store, compact, a piece at a time.
pub type DocumentStream = tokio::sync::mpsc::Receiver<Result<Bytes, std::io::Error>>;

/// What a document written as it is read holds of the budget: the pieces in the channel, the one being
/// read and the one being written, and the floor.
pub const STREAM_COST: usize = 4 * STREAM_PIECE + RESERVE_FLOOR_BYTES;

/// A stored JSON document written compact as it is read: the white space between its tokens left out,
/// every other byte as stored (a number, a string's escapes, a key named twice), so its text is the
/// document's own. With `behind`, its top-level `behind` is written `true` at its place, or last.
struct Compactor {
    behind: bool,
    in_string: bool,
    escape: bool,
    depth: usize,
    /// At the top level: a key is next, or being read (its bytes); the last key read; members so far.
    expect_key: bool,
    key: Option<Vec<u8>>,
    last_key: Vec<u8>,
    members: usize,
    wrote_behind: bool,
    /// The top-level value being passed over (a stored `behind` written `true`), and its nesting.
    skipping: bool,
    skip_depth: usize,
}

impl Compactor {
    fn new(behind: bool) -> Self {
        Self {
            behind,
            in_string: false,
            escape: false,
            depth: 0,
            expect_key: false,
            key: None,
            last_key: Vec::new(),
            members: 0,
            wrote_behind: false,
            skipping: false,
            skip_depth: 0,
        }
    }

    fn feed(&mut self, bytes: &[u8], out: &mut Vec<u8>) {
        for &byte in bytes {
            if self.skipping && !self.skip(byte) {
                continue;
            }
            if self.in_string {
                out.push(byte);
                if self.escape {
                    self.escape = false;
                } else if byte == b'\\' {
                    self.escape = true;
                } else if byte == b'"' {
                    self.in_string = false;
                    if let Some(key) = self.key.take() {
                        self.last_key = key;
                        self.members += 1;
                    }
                    continue;
                }
                if let Some(key) = self.key.as_mut() {
                    key.push(byte);
                }
                continue;
            }
            match byte {
                b' ' | b'\t' | b'\n' | b'\r' => {}
                b'"' => {
                    self.in_string = true;
                    if self.depth == 1 && self.expect_key {
                        self.key = Some(Vec::new());
                        self.expect_key = false;
                    }
                    out.push(byte);
                }
                b'{' | b'[' => {
                    self.depth += 1;
                    if self.depth == 1 && byte == b'{' {
                        self.expect_key = true;
                    }
                    out.push(byte);
                }
                b'}' | b']' => {
                    if self.depth == 1 && byte == b'}' && self.behind && !self.wrote_behind {
                        out.extend_from_slice(if self.members > 0 {
                            b",\"behind\":true".as_slice()
                        } else {
                            b"\"behind\":true".as_slice()
                        });
                        self.wrote_behind = true;
                    }
                    self.depth = self.depth.saturating_sub(1);
                    out.push(byte);
                }
                b':' => {
                    out.push(byte);
                    if self.depth == 1 && self.behind && self.last_key == b"behind" {
                        out.extend_from_slice(b"true");
                        self.wrote_behind = true;
                        self.skipping = true;
                        self.skip_depth = 0;
                    }
                    self.last_key.clear();
                }
                b',' => {
                    out.push(byte);
                    if self.depth == 1 {
                        self.expect_key = true;
                    }
                }
                _ => out.push(byte),
            }
        }
    }

    /// One byte of the value passed over; true when it ends the value (a `,` or the `}` at the top
    /// level), and the byte is then written as any other.
    fn skip(&mut self, byte: u8) -> bool {
        if self.in_string {
            if self.escape {
                self.escape = false;
            } else if byte == b'\\' {
                self.escape = true;
            } else if byte == b'"' {
                self.in_string = false;
            }
            return false;
        }
        match byte {
            b'"' => self.in_string = true,
            b'{' | b'[' => self.skip_depth += 1,
            b'}' | b']' if self.skip_depth > 0 => self.skip_depth -= 1,
            b'}' | b',' if self.skip_depth == 0 => {
                self.skipping = false;
                return true;
            }
            _ => {}
        }
        false
    }
}

/// Where a document checked by `check_document` is read again to be written: the same open file, or the
/// version the store named. A document replaced by rename (as the server and `object_store` write one) is
/// always written as one whole version: the open file is the one checked. One rewritten in place by an
/// outside writer is refused when its version changed during the check (`file_version`), but a rewrite
/// between the start of the copy and its end is not seen: such a body can join two versions.
enum Checked {
    #[cfg(not(target_arch = "wasm32"))]
    File(std::fs::File, std::ops::Range<u64>),
    Version(Option<String>),
}

/// A document checked before it is written: what its first read found (`keys` of its top level, null for
/// one that is not an object), the length of its compact text without and with `behind`, and where it is
/// read again.
struct CheckedDocument {
    top: Json,
    plain_length: u64,
    behind_length: u64,
    from: Checked,
}

/// A reader that counts, as it reads, the compact text of what it reads, without and with `behind`.
struct Counting<R> {
    inner: R,
    plain: Compactor,
    behind: Compactor,
    plain_length: u64,
    behind_length: u64,
    scratch: Vec<u8>,
}

impl<R: std::io::Read> std::io::Read for Counting<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(out)?;
        self.scratch.clear();
        self.plain.feed(&out[..n], &mut self.scratch);
        self.plain_length += self.scratch.len() as u64;
        self.scratch.clear();
        self.behind.feed(&out[..n], &mut self.scratch);
        self.behind_length += self.scratch.len() as u64;
        Ok(n)
    }
}

/// A file's version as `object_store`'s local store names it (its `e_tag`: the inode, the modification
/// time in microseconds and the size), from the open file's own metadata.
#[cfg(not(target_arch = "wasm32"))]
fn file_version(metadata: &std::fs::Metadata) -> String {
    #[cfg(unix)]
    let inode = std::os::unix::fs::MetadataExt::ino(metadata);
    #[cfg(not(unix))]
    let inode = 0u64;
    let mtime = metadata
        .modified()
        .ok()
        .and_then(|mtime| mtime.duration_since(std::time::SystemTime::UNIX_EPOCH).ok())
        .unwrap_or_default()
        .as_micros();
    let size = metadata.len();
    format!("\"{inode:x}-{mtime:x}-{size:x}\"")
}

/// What a document stream reads and writes at a time.
const STREAM_PIECE: usize = 256 * 1024;

/// Writes the document at `location` as it is read, compact (`Compactor`), into a channel of a few
/// pieces: a file is read a piece at a time on the blocking pool, another store's bytes as they come. A
/// failure of the store midway is sent as an error, which ends the body short.
fn stream_document(store: Arc<dyn ObjectStore>, location: Path, behind: bool, from: Checked) -> DocumentStream {
    let (sender, receiver) = tokio::sync::mpsc::channel(2);
    tokio::spawn(async move {
        let failed = |error: &dyn fmt::Display| std::io::Error::other(format!("{location}: {error}"));
        let mut compactor = Compactor::new(behind);
        let (payload, range) = match from {
            #[cfg(not(target_arch = "wasm32"))]
            Checked::File(file, range) => (
                object_store::GetResultPayload::File(file, std::path::PathBuf::new()),
                range,
            ),
            Checked::Version(e_tag) => {
                // The version that was checked, or a failure: a body never mixes two versions.
                let options = object_store::GetOptions {
                    if_match: e_tag,
                    ..Default::default()
                };
                match store.get_opts(&location, options).await {
                    Ok(got) => {
                        let range = got.range.clone();
                        (got.payload, range)
                    }
                    Err(error) => {
                        let _ = sender.send(Err(failed(&error))).await;
                        return;
                    }
                }
            }
        };
        match payload {
            #[cfg(not(target_arch = "wasm32"))]
            object_store::GetResultPayload::File(file, _) => {
                let mut held = Some((file, compactor));
                let mut at = range.start;
                while at < range.end {
                    let Some((mut file, mut compactor)) = held.take() else {
                        return;
                    };
                    let end = range.end;
                    let read = tokio::task::spawn_blocking(move || {
                        use std::io::{Read, Seek};
                        file.seek(std::io::SeekFrom::Start(at))?;
                        let mut buf = vec![0u8; STREAM_PIECE.min((end - at) as usize)];
                        let n = file.read(&mut buf)?;
                        buf.truncate(n);
                        let mut out = Vec::with_capacity(n);
                        compactor.feed(&buf, &mut out);
                        Ok::<_, std::io::Error>((file, compactor, n, out))
                    })
                    .await;
                    match read {
                        Ok(Ok((file, compactor, n, out))) if n > 0 => {
                            at += n as u64;
                            if !out.is_empty() && sender.send(Ok(Bytes::from(out))).await.is_err() {
                                return;
                            }
                            held = Some((file, compactor));
                        }
                        Ok(Ok(_)) => {
                            let _ = sender.send(Err(failed(&"it ended before its size"))).await;
                            return;
                        }
                        Ok(Err(error)) => {
                            let _ = sender.send(Err(failed(&error))).await;
                            return;
                        }
                        Err(error) => {
                            let _ = sender.send(Err(failed(&error))).await;
                            return;
                        }
                    }
                }
            }
            object_store::GetResultPayload::Stream(mut stream) => {
                while let Some(piece) = stream.next().await {
                    match piece {
                        Ok(piece) => {
                            let mut out = Vec::with_capacity(piece.len());
                            compactor.feed(&piece, &mut out);
                            if !out.is_empty() && sender.send(Ok(Bytes::from(out))).await.is_err() {
                                return;
                            }
                        }
                        Err(error) => {
                            let _ = sender.send(Err(failed(&error))).await;
                            return;
                        }
                    }
                }
            }
        }
    });
    receiver
}

// --- documents read as streams --------------------------------------------------------------------

/// The buffer a document is read through.
const DOCUMENT_BUFFER: usize = 64 * 1024;

/// Documents of one read digested at once.
pub const DIGESTS_AT_ONCE: usize = PARTS_AT_ONCE;

/// What the digests of one read hold at once: each its stream's buffer, and what it keeps (a status's
/// ranks, a report's first incident of each kind), taken as 256 KiB each.
pub const DIGESTS_AT_ONCE_BYTES: usize = DIGESTS_AT_ONCE * (DOCUMENT_BUFFER + 256 * 1024);

/// The keys of `watchdog.json` a summary reads (`run_summary`, `rank_summary`, `status_ranks`).
const STATUS_KEYS: &[&str] = &["written_at_ms", "summary", "ranks", "world_size"];

/// The keys of `run.json` a listing reads.
const MANIFEST_KEYS: &[&str] = &["project", "name"];

/// The keys of `incidents.json` a summary reads (`report_summary`, `incident_rows`, `run_summary`);
/// of `incidents` only the first entry of each kind is kept, which is all `incident_rows` takes.
const REPORT_KEYS: &[&str] = &["attempt", "last_step", "steps", "rebuilds", "kind_checks", "incidents"];

/// Runs `work` on the blocking pool and writes the JSON it gives as text there: a body is never written
/// on a worker of the read API's runtime.
pub async fn text_off_the_workers(work: impl FnOnce() -> Json + Send + 'static) -> Result<String, ReadError> {
    blocking(move || work().text()).await
}

/// An object store's byte stream read as `std::io::Read` on a blocking thread, each piece waited for
/// with `block_on` (this thread is the blocking pool's, never a worker).
struct StreamRead {
    handle: tokio::runtime::Handle,
    stream: futures::stream::BoxStream<'static, object_store::Result<Bytes>>,
    buf: Bytes,
}

impl std::io::Read for StreamRead {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.buf.is_empty() {
            match self.handle.block_on(self.stream.next()) {
                None => return Ok(0),
                Some(Ok(piece)) => self.buf = piece,
                Some(Err(error)) => return Err(std::io::Error::other(error)),
            }
        }
        let n = out.len().min(self.buf.len());
        out[..n].copy_from_slice(&self.buf[..n]);
        bytes::Buf::advance(&mut self.buf, n);
        Ok(n)
    }
}

/// A document's digest: an object kept to the top-level keys given (a key named twice: its last value at
/// its first place, as `Json` reads it), the rest passed over unparsed; a document that is not an object
/// digests to null.
struct Digest(&'static [&'static str]);

impl<'de> DeserializeSeed<'de> for Digest {
    type Value = Json;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Digest {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON document")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut members: Vec<(String, Json)> = Vec::new();
        while let Some(key) = map.next_key::<String>()? {
            if !self.0.contains(&key.as_str()) {
                map.next_value_seed(Skip)?;
                continue;
            }
            let value = if key == "incidents" {
                map.next_value_seed(FirstOfEachKind)?
            } else {
                map.next_value::<Json>()?
            };
            match members.iter_mut().find(|(name, _)| *name == key) {
                Some(member) => member.1 = value,
                None => members.push((key, value)),
            }
        }
        Ok(Json::Obj(members))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        while seq.next_element_seed(Skip)?.is_some() {}
        Ok(Json::Null)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_str<E>(self, _: &str) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }
}

/// A value read and dropped, checked as `Json` reads it (a string's UTF-8, a number's range), holding
/// nothing: a digest takes for unreadable exactly what a whole read does, as the catalog reads it.
struct Skip;

impl<'de> DeserializeSeed<'de> for Skip {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Skip {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }
    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_none<E>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Skip)?.is_some() {}
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_key::<String>()?.is_some() {
            map.next_value_seed(Skip)?;
        }
        Ok(())
    }
}

/// A report's `incidents` kept to the first entry of each kind (an entry whose `kind` is a string), in
/// order; anything that is not an array is kept as it is.
struct FirstOfEachKind;

impl<'de> DeserializeSeed<'de> for FirstOfEachKind {
    type Value = Json;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for FirstOfEachKind {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut seen = BTreeSet::new();
        let mut kept = Vec::new();
        while let Some(entry) = seq.next_element::<Json>()? {
            if let Some(kind) = entry.get("kind").and_then(Json::as_str) {
                if seen.insert(kind.to_string()) {
                    kept.push(entry);
                }
            }
        }
        Ok(Json::Arr(kept))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Json, A::Error> {
        Json::deserialize(serde::de::value::MapAccessDeserializer::new(map))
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
    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }
}

// --- errors -------------------------------------------------------------------------------------

/// An error of section 2.5: its HTTP status, its code and a sentence for the client. `cause`, when there
/// is one, is for the server's log only (it can name a local path or the store's own words); `http.rs`
/// writes the error as `{"error": {"code", "message"}}` and logs the cause of every 5xx but `busy`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadError {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
    /// Seconds for `Retry-After`, on `busy`.
    pub retry_after: Option<u64>,
    /// What the log says: never in the body.
    pub cause: Option<String>,
}

impl ReadError {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            retry_after: None,
            cause: None,
        }
    }

    fn because(mut self, cause: impl fmt::Display) -> Self {
        self.cause = Some(cause.to_string());
        self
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
        let shown: String = run_id.chars().take(80).collect();
        Self::new(404, "run_not_found", format!("the store holds no run {shown:?}"))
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

    /// The store failed a request: the body says so, the log says what and where.
    pub fn store(cause: impl fmt::Display) -> Self {
        Self::new(
            503,
            "store_unavailable",
            "the store did not answer this read; the server's log has the cause",
        )
        .because(cause)
    }

    /// Anything else: the body says the read failed, the log says why.
    pub fn internal(cause: impl fmt::Display) -> Self {
        Self::new(500, "internal", "the read failed; the server's log has the cause").because(cause)
    }

    /// What the store holds cannot be read as what the route needs (a part that is not Parquet or does
    /// not decode, a document that is not JSON, an object the store refuses to give): `503
    /// store_unavailable`, the store's failure to give the route what it needs, never `500`, which is
    /// the server's own. The log names the object and the cause; the body names neither (section 2.5).
    pub fn unreadable(location: &Path, cause: impl fmt::Display) -> Self {
        Self::new(
            503,
            "store_unavailable",
            "what the store holds for this read cannot be read as it should be; the server's log names it",
        )
        .because(format!("{location} cannot be read: {cause}"))
    }

    /// A document whose whole read would cost more than the whole budget is not read: `503
    /// store_unavailable` saying its size and the most the read API reads whole.
    pub fn out_of_order(points: usize, cap: usize) -> Self {
        Self::new(
            503,
            "store_unavailable",
            format!(
                "the store holds this rank's rows out of step order; ordering them would hold {points} points, \
                 more than the {cap} bytes the read API holds for a read"
            ),
        )
    }

    pub fn too_large(name: &str, size: u64, most: usize) -> Self {
        Self::new(
            503,
            "store_unavailable",
            format!(
                "the store's {name} is {size} bytes; the read API reads a document of at most {most} bytes whole \
                 (its bodies' budget)"
            ),
        )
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

    /// `Retry-After` in `seconds`: what the wait it stands for needs (`http::Budget::take`).
    pub fn retry_in(mut self, seconds: u64) -> Self {
        self.retry_after = Some(seconds.max(1));
        self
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
        write!(f, "{} {}: {}", self.status, self.code, self.message)?;
        if let Some(cause) = &self.cause {
            write!(f, " ({cause})")?;
        }
        Ok(())
    }
}

/// A catalog read's error as the read API answers it (section 2.5).
fn from_catalog(error: crate::catalog::ReadError) -> ReadError {
    match error {
        crate::catalog::ReadError::Busy => ReadError::busy(crate::catalog::read::BUSY_AFTER),
        crate::catalog::ReadError::BadParameter { name, message } => ReadError::bad_parameter(name, message),
        crate::catalog::ReadError::Catalog(cause) => ReadError::internal(format!("the catalog: {cause}")),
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

/// A rank given in a path: a whole number from 0 to 99,999 (`watchdog::MAX_RANKS`; Q35), in its one
/// spelling: decimal digits with no sign and no leading zero.
pub fn parse_rank(text: &str) -> Result<i32, ReadError> {
    let canonical =
        text == "0" || (!text.starts_with('0') && !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()));
    if !canonical {
        return Err(ReadError::bad_parameter(
            "rank",
            format!(
                "{text:?} is not a rank: give 0 to {} in decimal digits, with no sign or leading zero",
                MAX_RANKS - 1
            ),
        ));
    }
    let rank: i64 = text
        .parse()
        .map_err(|_| ReadError::bad_parameter("rank", format!("{text:?} is out of range")))?;
    if rank >= i64::from(MAX_RANKS) {
        return Err(ReadError::bad_parameter(
            "rank",
            format!("{rank} is out of range: a rank is 0 to {}", MAX_RANKS - 1),
        ));
    }
    Ok(rank as i32)
}

/// Whether `run_id` is one a run can have, the one rule of the server: ASCII letters, digits, `-`, `_` and
/// `.`, not empty, not `.` or `..`, and no longer than a folder's name (`MAX_RUN_ID_BYTES`), since a run ID
/// becomes a folder's name in the store. Ingest refuses a stream or a beat of any other run ID with
/// INVALID_ARGUMENT, the folder reader lists its records file as not read, and the read API answers
/// `run_not_found` before the store is asked.
pub fn possible_run_id(run_id: &str) -> bool {
    !run_id.is_empty()
        && run_id.len() <= MAX_RUN_ID_BYTES
        && run_id != "."
        && run_id != ".."
        && run_id.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}

// --- page tokens --------------------------------------------------------------------------------

/// A page token: JSON text as lowercase hex, so it travels in a query string as it is. Opaque to a
/// client, which sends back the one it was given (section 2.4).
fn token_of(document: &Json) -> String {
    document.text().bytes().map(|byte| format!("{byte:02x}")).collect()
}

fn token_from(text: &str) -> Result<Json, ReadError> {
    let bad = || ReadError::bad_parameter("page_token", "not a token this server gave");
    if !text.len().is_multiple_of(2) || text.len() > 64 * 1024 {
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
            "was given for another query: send it with the path and parameters it came with",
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

impl RunsQuery {
    /// What a runs token is bound to: the filters, not the page's size.
    fn filters(&self) -> String {
        format!("{:?}|{:?}", self.project, self.state)
    }

    /// Where the page starts: the token's cursor, the same for the catalog and the store path.
    pub fn cursor(&self) -> Result<Option<RunsCursor>, ReadError> {
        let Some(token) = &self.page_token else {
            return Ok(None);
        };
        let document = token_from(token)?;
        token_query(&document, &self.filters())?;
        let run_id = document
            .get("r")
            .and_then(Json::as_str)
            .ok_or_else(|| ReadError::bad_parameter("page_token", "not a token this server gave"))?;
        Ok(Some(RunsCursor {
            status_written_ms: document.get("w").and_then(Json::as_i64),
            run_id: run_id.to_string(),
        }))
    }

    fn token(&self, cursor: &RunsCursor) -> String {
        token_of(
            &Json::obj()
                .with("v", 1i64)
                .with("q", self.filters())
                .with("w", cursor.status_written_ms)
                .with("r", cursor.run_id.as_str()),
        )
    }
}

/// One page of a listing: its items and the token for the next, none on the last page.
#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    pub items: Vec<Json>,
    pub next_page_token: Option<String>,
}

/// The reads an index of the store can serve. Each gives `Ok(None)` when it does not serve this read
/// now, and the read is answered from the store (section 2.6): every method's default, so [`NoIndex`]
/// is the store path alone. [`CatalogIndex`] is the catalog's.
pub trait Index: Send + Sync {
    /// `GET /v1/runs`: newest status first, then by run ID, a run with no status last.
    fn runs_page<'a>(&'a self, _query: &'a RunsQuery) -> BoxFuture<'a, Result<Option<Page>, ReadError>> {
        async { Ok(None) }.boxed()
    }

    /// `GET /v1/runs/{run_id}`: its body.
    fn run<'a>(&'a self, _run_id: &'a str) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async { Ok(None) }.boxed()
    }

    /// `GET /v1/runs/{run_id}/ranks`, from just after rank `after`: its body.
    fn ranks_page<'a>(
        &'a self,
        _run_id: &'a str,
        _limit: usize,
        _after: Option<i32>,
    ) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async { Ok(None) }.boxed()
    }

    /// `GET /v1/runs/{run_id}/incidents`: its body.
    fn incidents<'a>(&'a self, _run_id: &'a str) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async { Ok(None) }.boxed()
    }

    /// `/v1/status`'s `catalog`: `{"state": "ready" | "building" | "off", "stale": N, "built_at_ms"}`.
    fn catalog(&self) -> Json {
        Json::obj()
            .with("state", "off")
            .with("stale", 0i64)
            .with("built_at_ms", Json::Null)
    }
}

/// No index: every read from the store.
pub struct NoIndex;

impl Index for NoIndex {}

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

/// The ingest's counters (lane FR-4's `Ingest::held`) as the read API's held rows: read without the rank
/// buffer lock.
impl HeldRows for crate::ingest::Ingest {
    fn held(&self, run_id: &str, rank: i32) -> Option<Held> {
        crate::ingest::Ingest::held(self, run_id, rank).map(|held| Held {
            rows: held.rows,
            first_step: held.first_step,
            last_step: held.last_step,
        })
    }
}

fn held_json(held: Option<Held>) -> Json {
    held.map_or(Json::Null, |held| {
        Json::obj()
            .with("rows", held.rows)
            .with("first_step", held.first_step)
            .with("last_step", held.last_step)
    })
}

// --- the bodies, from the catalog's types --------------------------------------------------------

/// A count's key: the catalog keeps a missing class or `kind_checks` value as the empty string.
fn count_key(key: &str) -> String {
    if key.is_empty() {
        "unknown".to_string()
    } else {
        key.to_string()
    }
}

fn counts(map: &BTreeMap<String, u64>) -> Json {
    let mut merged: BTreeMap<String, u64> = BTreeMap::new();
    for (key, n) in map {
        *merged.entry(count_key(key)).or_default() += n;
    }
    Json::Obj(merged.into_iter().map(|(key, n)| (key, Json::UInt(n))).collect())
}

/// A JSON document kept as text (the catalog's `*_json` columns), or null.
fn document(text: Option<&str>) -> Json {
    text.and_then(|text| Json::parse(text.as_bytes())).unwrap_or(Json::Null)
}

fn first_incident(first: &FirstIncident) -> Json {
    let entry = document(Some(&first.entry_json));
    let field = |key: &str| entry.get(key).cloned().unwrap_or(Json::Null);
    Json::obj()
        .with("rank", first.rank)
        .with("kind", field("kind"))
        .with("class", field("class"))
        .with("step", field("step"))
}

/// One run of `GET /v1/runs` (section 2.2): the catalog's `runs` row (section 1.3) with the incidents by
/// class, the first incident and the `kind_checks` values of its ranks' reports.
pub fn run_json(summary: &RunSummary) -> Json {
    Json::obj()
        .with("run_id", summary.run_id.as_str())
        .with("project", summary.project.clone())
        .with("name", summary.name.clone())
        .with("state", summary.state.clone())
        .with("last_step", summary.last_step)
        .with("ranks", summary.ranks)
        .with("status_written_ms", summary.status_written_ms)
        .with("incidents", counts(&summary.incidents_by_class))
        .with(
            "first_incident",
            summary.first_incident.as_ref().map_or(Json::Null, first_incident),
        )
        .with("kind_checks", counts(&summary.kind_checks))
}

fn report_summary_json(report: &ReportSummary) -> Json {
    Json::obj()
        .with("attempt", report.attempt)
        .with("last_step", report.last_step)
        .with("steps", report.steps)
        .with("rebuilds", report.rebuilds)
        .with("incidents", report.incidents)
}

/// A rank's state, from its entry of the run's status, and its report in brief: `incidents` counts the
/// kinds with an incident (one a kind, as the catalog keeps them).
pub fn rank_json(rank: &RankSummary) -> Json {
    Json::obj()
        .with("rank", rank.rank)
        .with("state", rank.state.clone())
        .with("severity", rank.severity.clone())
        .with("attempt", rank.owner_attempt)
        .with("last_step", rank.last_step)
        .with("end_state", rank.end_state.clone())
        .with("host", rank.host.clone())
        .with("report", rank.report.as_ref().map_or(Json::Null, report_summary_json))
}

/// `GET /v1/runs/{run_id}`: the run as listed, `run.json`, and its lowest ranks.
pub fn detail_json(detail: &RunDetail) -> Json {
    // The listing's `ranks` is a count; here `ranks` is the lowest ranks themselves (section 2.2), and
    // `ranks_omitted` counts the others, so the count is left out: it is the array's length plus that.
    let Json::Obj(mut members) = run_json(&detail.summary) else {
        unreachable!("an object")
    };
    members.retain(|(key, _)| key != "ranks");
    let mut run = Json::Obj(members);
    run.push("run_id_source", detail.run_id_source.clone());
    run.push("world_size", detail.world_size);
    run.push("manifest", document(detail.manifest_json.as_deref()));
    run.push("ranks", Json::Arr(detail.ranks.iter().map(rank_json).collect()));
    if let Some(omitted) = detail.ranks_omitted {
        run.push("ranks_omitted", Json::UInt(omitted));
    }
    run
}

fn ranks_json(run_id: &str, page: &RanksPage) -> Json {
    let mut body = Json::obj()
        .with("run_id", run_id)
        .with("ranks", Json::Arr(page.ranks.iter().map(rank_json).collect()));
    if let Some(after) = page.next {
        body.push(
            "next_page_token",
            token_of(
                &Json::obj()
                    .with("v", 1i64)
                    .with("q", format!("ranks|{run_id}"))
                    .with("r", after),
            ),
        );
    }
    body
}

/// `GET .../incidents`: each rank's incidents, one a kind (the first of the report's entries for it), by
/// rank, then step (none last), then kind; each with its rank.
pub fn incidents_json(run_id: &str, incidents: &[RankIncident]) -> Json {
    let entries = incidents
        .iter()
        .map(|incident| {
            let mut members = vec![("rank".to_string(), Json::Int(incident.rank.into()))];
            if let Json::Obj(entry) = document(Some(&incident.entry_json)) {
                members.extend(entry.into_iter().filter(|(key, _)| key != "rank"));
            }
            Json::Obj(members)
        })
        .collect();
    Json::obj().with("run_id", run_id).with("incidents", Json::Arr(entries))
}

/// The ranks page token's `after`: the last rank of the page before.
fn ranks_after(run_id: &str, token: Option<&str>) -> Result<Option<i32>, ReadError> {
    let Some(token) = token else { return Ok(None) };
    let document = token_from(token)?;
    token_query(&document, &format!("ranks|{run_id}"))?;
    document
        .get("r")
        .and_then(Json::as_i64)
        .and_then(|rank| i32::try_from(rank).ok())
        .map(Some)
        .ok_or_else(|| ReadError::bad_parameter("page_token", "not a token this server gave"))
}

// --- the store ----------------------------------------------------------------------------------

/// One stored object of a rank whose name gives its range: a part (`first` and `last` its steps) or a
/// `scalars-*` object (its `seq`).
#[derive(Clone, Debug)]
struct RankObject {
    attempt: i64,
    first: i64,
    last: i64,
    location: Path,
    size: u64,
}

/// A rank's objects from one listing of its folder, and its attempts in order with their cutoffs.
///
/// An object is a part when its name is `part-<first>-<last>.parquet` with both steps numbers, and a
/// scalar-only object when it is `scalars-<first>-<last>.parquet`; any other name is passed over (a
/// copy, a file another tool left). `storage.rs` takes any `part-*.parquet` as a part
/// (`is_part`) and reads one whose name gives no steps; this side does not.
struct RankView {
    parts: Vec<RankObject>,
    scalars: Vec<RankObject>,
    order: Vec<i64>,
    /// Each attempt's first and last stored training step, from its parts' names.
    steps: HashMap<i64, (i64, i64)>,
    cutoffs: HashMap<i64, Option<i64>>,
}

impl RankView {
    fn positions(&self) -> HashMap<i64, usize> {
        self.order
            .iter()
            .enumerate()
            .map(|(at, attempt)| (*attempt, at))
            .collect()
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

    /// The highest last step of the parts of `attempt` (all attempts for none): the catalog's
    /// `stored_last_step` of a report.
    fn stored_last_step(&self, attempt: Option<i64>) -> Option<i64> {
        self.parts
            .iter()
            .filter(|part| attempt.is_none_or(|attempt| part.attempt == attempt))
            .map(|part| part.last)
            .max()
    }
}

/// The cutoffs of `resolve_attempts` (`evidence.py`; the server's `detect.rs` had a `resolve` that gave the same until
/// Nov 30, 2026) over a rank's whole order, each attempt with its first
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
fn integer_of(document: Option<&Json>, key: &str) -> Option<i64> {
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
fn listing_key(written: Option<i64>, run_id: &str) -> (bool, Reverse<i64>, String) {
    (written.is_none(), Reverse(written.unwrap_or(0)), run_id.to_string())
}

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

    /// A stored document read as a stream on the blocking pool by `parse`, never whole in memory: none
    /// when there is none; `Some(Err)` when it cannot be read as `parse` reads it (not JSON); a failure
    /// of the store to give its bytes is the store's error.
    async fn read_document<T: Send + 'static>(
        &self,
        location: &Path,
        parse: impl FnOnce(&mut dyn std::io::Read) -> Result<T, serde_json::Error> + Send + 'static,
    ) -> Result<Option<Result<T, ReadError>>, ReadError> {
        let got = match self.store.get(location).await {
            Err(error) if under_a_file(&error) => return Ok(None),
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(ReadError::store(format!("{location}: {error}"))),
            Ok(got) => got,
        };
        let handle = tokio::runtime::Handle::current();
        let location = location.clone();
        blocking(move || {
            let range = got.range.clone();
            let parsed = match got.payload {
                #[cfg(not(target_arch = "wasm32"))]
                object_store::GetResultPayload::File(mut file, _) => {
                    use std::io::{Read, Seek};
                    file.seek(std::io::SeekFrom::Start(range.start))
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    let mut reader = std::io::BufReader::with_capacity(
                        DOCUMENT_BUFFER,
                        file.take(range.end.saturating_sub(range.start)),
                    );
                    parse(&mut reader)
                }
                object_store::GetResultPayload::Stream(stream) => {
                    let mut reader = std::io::BufReader::with_capacity(
                        DOCUMENT_BUFFER,
                        StreamRead {
                            handle,
                            stream,
                            buf: Bytes::new(),
                        },
                    );
                    parse(&mut reader)
                }
            };
            match parsed {
                Ok(value) => Ok(Some(Ok(value))),
                Err(error) if error.is_io() => Err(ReadError::store(format!("{location}: {error}"))),
                Err(error) => Ok(Some(Err(ReadError::unreadable(&location, error)))),
            }
        })
        .await?
    }

    /// A document read for a summary, kept to the top-level keys `keys` (`"incidents"` the first entry
    /// of each kind): none when there is none or it is not JSON, which a summary reads as absent, as the
    /// catalog does.
    async fn digest(&self, location: &Path, keys: &'static [&'static str]) -> Result<Option<Json>, ReadError> {
        Ok(self
            .read_document(location, move |reader| {
                let mut deserializer = serde_json::Deserializer::from_reader(reader);
                let value = serde::de::DeserializeSeed::deserialize(Digest(keys), &mut deserializer)?;
                deserializer.end()?;
                Ok(value)
            })
            .await?
            .and_then(Result::ok))
    }

    /// A document read whole into a tree (a run's `run.json`, which a run's detail gives as it is).
    async fn document(&self, location: &Path) -> Result<Option<Json>, ReadError> {
        Ok(self
            .read_document(location, |reader| serde_json::from_reader(reader))
            .await?
            .and_then(Result::ok))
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

    /// A run's `watchdog.json`, to the keys a summary reads.
    pub async fn status(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.digest(&self.run_dir(run_id).join("watchdog.json"), STATUS_KEYS)
            .await
    }

    /// A run's `run.json`, whole (a run's detail gives it).
    pub async fn manifest(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.document(&self.run_dir(run_id).join("run.json")).await
    }

    /// A run's `run.json`, to the keys a listing reads.
    async fn manifest_digest(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.digest(&self.run_dir(run_id).join("run.json"), MANIFEST_KEYS).await
    }

    /// A rank's `incidents.json`, to the keys a summary reads and the first incident of each kind.
    pub async fn rank_report(&self, run_id: &str, rank: i32) -> Result<Option<Json>, ReadError> {
        self.digest(&self.rank_dir(run_id, rank).join("incidents.json"), REPORT_KEYS)
            .await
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

    /// A rank's objects from one listing of its folder, its attempt order and its cutoffs. Nothing is
    /// read but `attempts.json`.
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
            let entry = |(first, last): (i64, i64)| RankObject {
                attempt,
                first,
                last,
                location: object.location.clone(),
                size: object.size,
            };
            if name == ATTEMPTS_FILE {
                attempts_file |= object
                    .location
                    .prefix_match(&dir)
                    .is_some_and(|below| below.count() == 1);
            } else if name.starts_with("part-") {
                parts.extend(name_steps(&object.location).map(entry));
            } else if name.starts_with(SCALARS_PREFIX) {
                scalars.extend(name_seqs(&object.location).map(entry));
            }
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
            let known = steps.entry(part.attempt).or_insert((part.first, part.last));
            *known = (known.0.min(part.first), known.1.max(part.last));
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

    /// The bytes of a part or scalars object that was listed; one that is gone is a store error.
    async fn object_bytes(&self, object: &RankObject) -> Result<Bytes, ReadError> {
        self.get(&object.location)
            .await?
            .ok_or_else(|| ReadError::store(format!("{} was listed and is gone", object.location)))
    }

    /// The top-level column names of a part, from its footer alone.
    async fn part_columns(&self, object: &RankObject) -> Result<Vec<String>, ReadError> {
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
            .file_metadata()
            .schema_descr()
            .root_schema()
            .get_fields()
            .iter()
            .map(|field| field.name().to_string())
            .collect())
    }

    /// The size of a run's `watchdog.json`, from one listing of the run's folder: `None` for a run the
    /// store does not hold, `Some(0)` for one with no status yet.
    pub async fn status_size(&self, run_id: &str) -> Result<Option<u64>, ReadError> {
        if !possible_run_id(run_id) {
            return Ok(None);
        }
        let listing = self.list_dir(&self.run_dir(run_id)).await?;
        if listing.objects.is_empty() && listing.common_prefixes.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            listing
                .objects
                .iter()
                .find(|object| object.location.filename() == Some("watchdog.json"))
                .map_or(0, |object| object.size),
        ))
    }

    /// `GET /v1/runs/{run_id}/status`: `watchdog.json` as stored, written compact as it is read
    /// (`stream_document`), after a first read checks it is JSON (`Skip`, which reads it as the catalog
    /// does): one that is not is unreadable (`ReadError::unreadable`), one that is not there not found.
    pub async fn status_stream(&self, run_id: &str) -> Result<(DocumentStream, u64), ReadError> {
        let location = self.run_dir(run_id).join("watchdog.json");
        let checked = self
            .check_document(&location, &[])
            .await?
            .ok_or_else(|| ReadError::not_found(format!("run {run_id:?} has no watchdog.json yet")))?;
        let length = checked.plain_length;
        Ok((
            stream_document(Arc::clone(&self.store), location, false, checked.from),
            length,
        ))
    }

    /// A document's first read: checked as JSON as the catalog reads it (`Digest` of `keys`, which
    /// passes over the rest with `Skip`), the length of its compact text counted, and kept to be read
    /// again as the same version. None when there is none; an unreadable one is an error.
    async fn check_document(
        &self,
        location: &Path,
        keys: &'static [&'static str],
    ) -> Result<Option<CheckedDocument>, ReadError> {
        let got = match self.store.get(location).await {
            Err(error) if under_a_file(&error) => return Ok(None),
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(ReadError::store(format!("{location}: {error}"))),
            Ok(got) => got,
        };
        let handle = tokio::runtime::Handle::current();
        let location = location.clone();
        let e_tag = got.meta.e_tag.clone();
        let range = got.range.clone();
        blocking(move || {
            let parse = |reader: &mut dyn std::io::Read| -> Result<(Json, u64, u64), serde_json::Error> {
                let mut counting = Counting {
                    inner: reader,
                    plain: Compactor::new(false),
                    behind: Compactor::new(true),
                    plain_length: 0,
                    behind_length: 0,
                    scratch: Vec::with_capacity(DOCUMENT_BUFFER),
                };
                let top = {
                    let mut buffered = std::io::BufReader::with_capacity(DOCUMENT_BUFFER, &mut counting);
                    let mut deserializer = serde_json::Deserializer::from_reader(&mut buffered);
                    let top = serde::de::DeserializeSeed::deserialize(Digest(keys), &mut deserializer)?;
                    deserializer.end()?;
                    top
                };
                Ok((top, counting.plain_length, counting.behind_length))
            };
            let (parsed, from) = match got.payload {
                #[cfg(not(target_arch = "wasm32"))]
                object_store::GetResultPayload::File(mut file, _) => {
                    use std::io::{Read, Seek};
                    file.seek(std::io::SeekFrom::Start(range.start))
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    let parsed = {
                        let mut taken = (&mut file).take(range.end.saturating_sub(range.start));
                        parse(&mut taken)
                    };
                    file.seek(std::io::SeekFrom::Start(range.start))
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    // The copy starts from this file: it must still be the version opened.
                    let now = file
                        .metadata()
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    if e_tag.is_some() && Some(file_version(&now)) != e_tag {
                        return Err(ReadError::store(format!(
                            "{location}: it was rewritten while it was read"
                        )));
                    }
                    (parsed, Checked::File(file, range))
                }
                object_store::GetResultPayload::Stream(stream) => {
                    let mut reader = StreamRead {
                        handle,
                        stream,
                        buf: Bytes::new(),
                    };
                    (parse(&mut reader), Checked::Version(e_tag))
                }
            };
            match parsed {
                Ok((top, plain_length, behind_length)) => Ok(Some(CheckedDocument {
                    top,
                    plain_length,
                    behind_length,
                    from,
                })),
                Err(error) if error.is_io() => Err(ReadError::store(format!("{location}: {error}"))),
                Err(error) => Err(ReadError::unreadable(&location, error)),
            }
        })
        .await?
    }

    /// `GET .../report`: `incidents.json` as stored, written compact as it is read, with `behind` when
    /// its `last_step` is below its attempt's stored parts (the catalog's `stored_last_step`): a first
    /// read checks it is a JSON object and takes its `attempt` and `last_step` (the last of a key named
    /// twice, as Python reads it). None when the rank has no `incidents.json`.
    pub async fn report_stream(&self, run_id: &str, rank: i32) -> Result<Option<(DocumentStream, u64)>, ReadError> {
        let location = self.rank_dir(run_id, rank).join("incidents.json");
        let Some(checked) = self.check_document(&location, &["attempt", "last_step"]).await? else {
            return Ok(None);
        };
        let top = &checked.top;
        let Json::Obj(_) = top else {
            return Err(ReadError::unreadable(&location, "a report that is not a JSON object"));
        };
        let view = self.rank_view(run_id, rank).await?;
        let attempt = integer_of(Some(top), "attempt");
        let last_step = integer_of(Some(top), "last_step");
        let stored = view.stored_last_step(attempt);
        let behind = stored.is_some_and(|stored| last_step.is_none_or(|last| last < stored));
        let length = if behind {
            checked.behind_length
        } else {
            checked.plain_length
        };
        Ok(Some((
            stream_document(Arc::clone(&self.store), location, behind, checked.from),
            length,
        )))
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

fn text_of_array(array: &dyn Array, row: usize) -> Option<&str> {
    text(array, row)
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
            Kind::Layer(..) => &["layers", "layers_json"],
            Kind::Moe(..) => &["moe_stats", "moe_stats_json"],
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
            Kind::Layer(owner, field) => struct_entry(batch, row, "layers", "layers_json", owner, field),
            Kind::Moe(owner, field) => struct_entry(batch, row, "moe_stats", "moe_stats_json", owner, field),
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

/// A logged scalar's value at a row as Python's `row_to_record` rebuilds it (`flight.py`): the
/// `scalars` map, with `extra_json`'s `scalars` laid over it, an entry there standing over the map's
/// (an integer the column holds only rounded, a Boolean, a value the column cannot hold at all). A
/// null is no value, as `merged_scalar_points` takes it.
fn scalar_value(batch: &RecordBatch, row: usize, key: &str) -> Option<Json> {
    let extra = batch
        .column_by_name("extra_json")
        .and_then(|column| text(column.as_ref(), row))
        .filter(|extra| extra.contains("\"scalars\""))
        .and_then(|extra| Json::parse(extra.as_bytes()));
    if let Some(Json::Obj(scalars)) = extra.as_ref().and_then(|extra| extra.get("scalars")) {
        if let Some((_, value)) = scalars.iter().find(|(name, _)| name == key) {
            return (!value.is_null()).then(|| value.clone());
        }
    }
    let map = batch.column_by_name("scalars")?.as_map_opt()?;
    let at = map_entry(map, row, key)?;
    number(map.values().as_ref(), at).map(Json::Float)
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

/// An attention module's statistic of a probe's light part (`probe_json`), as `evidence._attention_values` reads
/// it: the mean of the finite `entropy_share` of its heads, or the largest finite `max_logit`; none when no head
/// has a finite one (a probe that failed, or rows all masked).
fn attention_value(probe: &str, module: &str, stat: &str) -> Option<f64> {
    let document: serde_json::Value = serde_json::from_str(probe).ok()?;
    let heads = document.get("attention")?.get(module)?.get(stat)?.as_array()?;
    let finite: Vec<f64> = heads
        .iter()
        .filter_map(json_number)
        .filter(|value| value.is_finite())
        .collect();
    if finite.is_empty() {
        return None;
    }
    if stat == "max_logit" {
        return finite.into_iter().reduce(f64::max);
    }
    Some(finite.iter().sum::<f64>() / finite.len() as f64)
}

/// One point of a series: its attempt, its step, its `seq` (none for a training row) and its value.
type Point = (i64, i64, Option<i64>, Json);

/// The number a point is ordered by in the buckets: a Boolean as 0 or 1, a string (the SDK's "nan",
/// "inf", "-inf", or any other) and anything else not a number as non-finite, as the contract test's
/// `series` takes any string.
fn point_number(value: &Json) -> f64 {
    match value {
        Json::Bool(value) => f64::from(u8::from(*value)),
        other => other.as_f64().unwrap_or(f64::NAN),
    }
}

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

    /// What a token is bound to: its run and rank, and every parameter but the page's size and the
    /// token.
    fn fingerprint(&self, run_id: &str, rank: i32) -> String {
        format!(
            "{run_id}|{rank}|{}|{:?}|{:?}|{}",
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

/// An object's range meets `[from, to)`.
fn meets(object: &RankObject, from: Option<i64>, to: Option<i64>) -> bool {
    from.is_none_or(|from| object.last >= from) && to.is_none_or(|to| object.first < to)
}

/// Decodes the columns `wanted` of a Parquet object (those it has) batch by batch, handing each batch to
/// `each` until it says to stop; gives the object's own top-level column names. On the blocking pool.
fn decode(bytes: Bytes, wanted: &[String], mut each: impl FnMut(&RecordBatch) -> bool) -> Result<Vec<String>, String> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes).map_err(|error| error.to_string())?;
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
    let reader = builder
        .with_projection(mask)
        .with_batch_size(SCAN_BATCH_ROWS)
        .build()
        .map_err(|error| error.to_string())?;
    for batch in reader {
        if !each(&batch.map_err(|error| error.to_string())?) {
            break;
        }
    }
    Ok(names)
}

/// A part as a page's scan reads it: its bytes whole, or by ranges, a row group's columns asked at a time.
enum Source {
    Whole(Bytes),
    Ranges(StoreFile, tokio::runtime::Handle),
}

impl Source {
    /// As `decode`: the columns `wanted` batch by batch to `each`, and the part's top-level column names.
    /// On the blocking pool (a part read by ranges waits there for its row groups).
    fn decode(self, wanted: &[String], mut each: impl FnMut(&RecordBatch) -> bool) -> Result<Vec<String>, String> {
        let (file, handle) = match self {
            Source::Whole(bytes) => return decode(bytes, wanted, each),
            Source::Ranges(file, handle) => (file, handle),
        };
        let builder = handle
            .block_on(parquet::arrow::ParquetRecordBatchStreamBuilder::new(file))
            .map_err(|error| error.to_string())?;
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
        let mut stream = builder
            .with_projection(mask)
            .with_batch_size(SCAN_BATCH_ROWS)
            .build()
            .map_err(|error| error.to_string())?;
        while let Some(batch) = handle.block_on(stream.next()) {
            if !each(&batch.map_err(|error| error.to_string())?) {
                break;
            }
        }
        Ok(names)
    }
}

/// Runs `work` on the blocking pool of the runtime the read is on (the read API's own).
async fn blocking<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T, ReadError> {
    tokio::task::spawn_blocking(work).await.map_err(ReadError::internal)
}

/// One scanned row: its place in the scan's order, and its JSON text, a string of its own. A page's rows
/// are many middle-sized strings, which this Mac's allocator gives back to its own pools after a page;
/// one string a part (tried on Nov 28, 2026) left the server's footprint about twice as high under four
/// wide readers, the freed large blocks being kept in the allocator's cache.
struct ScanRow {
    key: (usize, i64),
    attempt: i64,
    step: i64,
    text: String,
}

impl ScanRow {
    fn len(&self) -> usize {
        self.text.len() + 1
    }
}

/// Sorts rows and keeps what a page can use: the rows the page writes (at most `page_size`, and no row
/// after the first that takes it past `PAGE_BYTES`, the writer's rule in `rows_prepared`) and the one
/// row after them, which says there is more: a page whose one row is wider than `PAGE_BYTES` still
/// carries the token for the rest (sections 2.4 and 3.2). Gives whether the page is full (a row is
/// known past it).
fn trim_rows(rows: &mut Vec<ScanRow>, page_size: usize) -> bool {
    rows.sort_by_key(|row| row.key);
    let mut size = 0usize;
    let mut written = 0usize;
    for row in rows.iter() {
        if written >= page_size || (written > 0 && size + row.len() > PAGE_BYTES) {
            break;
        }
        size += row.len();
        written += 1;
    }
    rows.truncate((written + 1).min(rows.len()));
    rows.len() > written
}

/// What a scan holds between parts: the rows kept.
#[derive(Default)]
struct Scanned {
    rows: Vec<ScanRow>,
}

impl Scanned {
    /// Sorts the rows and keeps what a page can use: at most `page_size + 1` rows, and no row after the
    /// first that takes the page past `PAGE_BYTES`. Gives whether the page is full.
    fn trim(&mut self, page_size: usize) -> bool {
        trim_rows(&mut self.rows, page_size)
    }
}

/// What a scan keeps of a part's rows, and in what order (section 3.2).
struct Plan {
    run_id: String,
    rank: i32,
    columns: Vec<String>,
    from: Option<i64>,
    to: Option<i64>,
    all: bool,
    cutoffs: HashMap<i64, Option<i64>>,
    positions: HashMap<i64, usize>,
    /// The key of the token's row: the page starts after it.
    after: Option<(usize, i64)>,
    page_size: usize,
}

impl Plan {
    fn key(&self, attempt: i64, step: i64) -> (usize, i64) {
        if self.all {
            (self.positions.get(&attempt).copied().unwrap_or(usize::MAX), step)
        } else {
            (0, step)
        }
    }

    fn wanted(&self, attempt: i64, step: i64) -> bool {
        in_range(step, self.from, self.to)
            && (self.all
                || self
                    .cutoffs
                    .get(&attempt)
                    .copied()
                    .flatten()
                    .is_none_or(|cut| step < cut))
            && self.after.is_none_or(|after| self.key(attempt, step) > after)
    }

    /// The rows of one part this page can use, each written as JSON into a string of its own, in the
    /// part's order, at most a page of them (rows and bytes) while the part's rows come in order; added
    /// to `scanned`. Gives the part's columns.
    fn scan(&self, source: Source, attempt: i64, scanned: &mut Scanned) -> Result<Vec<String>, String> {
        let mut rows: Vec<ScanRow> = Vec::new();
        let mut size = 0usize;
        // Once the rows kept fill a page, the last of them bounds the rows worth making.
        let mut bound: Option<(usize, i64)> = None;
        let mut wanted: Vec<String> = IDENTITY.iter().map(|name| name.to_string()).collect();
        wanted.extend(self.columns.iter().cloned());
        let mut last_len = 256usize;
        let names = source.decode(&wanted, |batch| {
            let Some(steps) = batch.column_by_name("step") else {
                return true;
            };
            let runs = batch.column_by_name("run_id");
            let ranks = batch.column_by_name("rank");
            let named: Vec<Option<&ArrayRef>> = self.columns.iter().map(|name| batch.column_by_name(name)).collect();
            for row in 0..batch.num_rows() {
                let Some(step) = integer(steps.as_ref(), row) else {
                    continue;
                };
                if !self.wanted(attempt, step) {
                    continue;
                }
                let key = self.key(attempt, step);
                if bound.is_some_and(|bound| key > bound) {
                    continue;
                }
                // Sized from the row before, so a row's string is one allocation.
                let mut text = String::with_capacity(last_len + last_len / 8);
                text.push_str("{\"run_id\":");
                write_str(
                    &mut text,
                    runs.and_then(|runs| text_of_array(runs.as_ref(), row))
                        .unwrap_or(&self.run_id),
                );
                let rank = ranks
                    .and_then(|ranks| integer(ranks.as_ref(), row))
                    .unwrap_or(self.rank.into());
                let _ = std::fmt::Write::write_fmt(
                    &mut text,
                    format_args!(",\"rank\":{rank},\"attempt\":{attempt},\"step\":{step}"),
                );
                for (name, column) in self.columns.iter().zip(&named) {
                    text.push(',');
                    write_str(&mut text, name);
                    text.push(':');
                    match column {
                        Some(column) => write_cell(column.as_ref(), row, &mut text),
                        None => text.push_str("null"),
                    }
                }
                text.push('}');
                last_len = text.len();
                size += text.len() + 1;
                rows.push(ScanRow {
                    key,
                    attempt,
                    step,
                    text,
                });
                // Every row of the part is looked at, in whatever order the part holds them (one another
                // tool wrote need not be in step order); what is held stays within a page and a quarter.
                if rows.len() > self.page_size + 1 + self.page_size / 4 + 1 || size > PAGE_BYTES + PAGE_BYTES / 4 {
                    let full = trim_rows(&mut rows, self.page_size);
                    size = rows.iter().map(ScanRow::len).sum();
                    bound = full.then(|| rows.last().map(|row| row.key)).flatten();
                }
            }
            true
        })?;
        scanned.rows.extend(rows);
        Ok(names)
    }
}

/// A cell written as JSON in place, as [`cell`] gives it: maps and structs as objects in their stored
/// order, lists as arrays, non-finite floats as the SDK's strings; the rest through [`cell`].
fn write_cell(array: &dyn Array, row: usize, out: &mut String) {
    if row >= array.len() || array.is_null(row) {
        out.push_str("null");
        return;
    }
    let write_list = |values: &ArrayRef, out: &mut String| {
        out.push('[');
        for at in 0..values.len() {
            if at > 0 {
                out.push(',');
            }
            write_cell(values.as_ref(), at, out);
        }
        out.push(']');
    };
    match array.data_type() {
        DataType::Float64 => write_float(out, array.as_primitive::<Float64Type>().value(row)),
        DataType::Float32 => Json::Float32(array.as_primitive::<Float32Type>().value(row)).write(out),
        DataType::Int64 => {
            let _ = std::fmt::Write::write_fmt(out, format_args!("{}", array.as_primitive::<Int64Type>().value(row)));
        }
        DataType::Int32 => {
            let _ = std::fmt::Write::write_fmt(out, format_args!("{}", array.as_primitive::<Int32Type>().value(row)));
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => match text(array, row) {
            Some(text) => write_str(out, text),
            None => out.push_str("null"),
        },
        DataType::List(_) => write_list(&array.as_list::<i32>().value(row), out),
        DataType::LargeList(_) => write_list(&array.as_list::<i64>().value(row), out),
        DataType::Struct(_) => {
            let fields = array.as_struct();
            out.push('{');
            for (at, (field, column)) in fields.fields().iter().zip(fields.columns()).enumerate() {
                if at > 0 {
                    out.push(',');
                }
                write_str(out, field.name());
                out.push(':');
                write_cell(column.as_ref(), row, out);
            }
            out.push('}');
        }
        DataType::Map(_, _)
            if matches!(
                array.as_map().keys().data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) =>
        {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
            let (keys, values) = (map.keys(), map.values());
            out.push('{');
            for at in start..end {
                if at > start {
                    out.push(',');
                }
                write_str(out, text(keys.as_ref(), at).unwrap_or_default());
                out.push(':');
                write_cell(values.as_ref(), at, out);
            }
            out.push('}');
        }
        _ => cell(array, row).write(out),
    }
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

    /// `GET .../rows`: a page of a complete scan by step range with named columns (section 3.2). The
    /// parts are read in the scan's order, each in batches, and the page stops at `page_size` rows or
    /// `PAGE_BYTES` of JSON while it is built; the rows are made and the body written on the blocking pool.
    pub async fn rows(
        &self,
        run_id: &str,
        rank: i32,
        query: &RowsQuery,
        held: Option<Held>,
    ) -> Result<String, ReadError> {
        let prepared = self.rows_estimate(run_id, rank, query).await?;
        Ok(self
            .rows_prepared(run_id, rank, query, held, prepared)
            .await?
            .into_strings()
            .concat())
    }

    /// What a page of rows will hold, from the rank's listing and the footers of the parts it reads, before
    /// any value is decoded: the rows it takes of each part (`page_size` and one in all, as many as the
    /// page's bytes take, at most the rows the part's name gives in range), each as wide as the part's
    /// footer gives a row of the columns asked written as JSON (`json_width`); a page and a quarter of
    /// that (the rows a scan holds), the largest row group's columns asked as stored (only they are
    /// fetched) and a batch of them decoded, twice; or twice the page, while the body is written.
    pub async fn rows_estimate(&self, run_id: &str, rank: i32, query: &RowsQuery) -> Result<RowsPrepared, ReadError> {
        let view = self.rank_view(run_id, rank).await?;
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
                        .is_none_or(|cut| part.first < cut)
            })
            .collect();
        let positions = view.positions();
        let key_of = |attempt: i64, step: i64| {
            if query.all {
                (positions.get(&attempt).copied().unwrap_or(usize::MAX), step)
            } else {
                (0, step)
            }
        };
        parts.sort_by_key(|part| key_of(part.attempt, part.first));
        // A page after a token starts past the token's row, as `rows_prepared` reads it (a token it refuses
        // is refused there).
        let after: Option<(usize, i64)> = query
            .page_token
            .as_deref()
            .and_then(|token| token_from(token).ok())
            .and_then(|document| {
                let attempt = document.get("a").and_then(Json::as_i64)?;
                let step = document.get("s").and_then(Json::as_i64)?;
                Some(key_of(attempt, step))
            });
        parts.retain(|part| after.is_none_or(|after| key_of(part.attempt, part.last) > after));
        // The parts the page reads, in order, until its rows and its bytes are filled, each sized from its own
        // footer (`part_shape`), `FOOTERS_AT_ONCE` of them read ahead of the walk: every part the page reads
        // is sized, wherever its wide part sits among them.
        // As the writer takes them: rows while the page has room (its first row whatever its size), then
        // one row past them, which tells it a token is owed.
        let (mut written, mut size) = (0u64, 0u64);
        let mut page = 0usize;
        let mut largest = PartShape::default();
        let columns = &query.columns;
        let pending: Vec<BoxFuture<'_, Result<PartShape, ReadError>>> = parts
            .iter()
            .map(|part| self.part_shape(part, columns).boxed())
            .collect();
        let mut shapes = futures::stream::iter(pending).buffered(FOOTERS_AT_ONCE);
        for part in parts.iter() {
            let Some(shape) = shapes.next().await else {
                break;
            };
            let shape = shape?;
            let mut first = query.from_step.map_or(part.first, |from| part.first.max(from));
            if let Some((position, step)) = after {
                if key_of(part.attempt, first) <= (position, step) {
                    first = first.max(step + 1);
                }
            }
            let last = query.to_step.map_or(part.last, |to| part.last.min(to - 1));
            // In i128: a part from step 0 to i64::MAX holds more steps than i64 counts.
            let in_part = u64::try_from((i128::from(last) - i128::from(first) + 1).max(0)).unwrap_or(u64::MAX);
            largest = PartShape {
                width: largest.width.max(shape.width),
                fetch: largest.fetch.max(shape.fetch),
                batch: largest.batch.max(shape.batch),
            };
            let width = shape.width.max(1) as u64;
            let room = (query.page_size as u64).saturating_sub(written);
            let fits = if written == 0 {
                (PAGE_BYTES as u64 / width).max(1)
            } else {
                (PAGE_BYTES as u64).saturating_sub(size) / width
            };
            let take = in_part.min(room).min(fits);
            written += take;
            size += take * width;
            page += (take * width) as usize;
            if take < in_part {
                // The row past the page's, from this part.
                page += width as usize;
                break;
            }
        }
        drop(shapes);
        let page = page + PAGE_WRAPPER_BYTES;
        // While it scans: the rows kept (a page and a quarter), the row group fetched and a decoded batch,
        // the batch's pages decompressed beside it; while it writes: the rows and the body they are copied
        // into. Measured against a counting allocator (`read_api_page_memory`).
        let scan = page + page / 4 + largest.fetch + 2 * largest.batch;
        let cost = scan.max(2 * page) + DECODE_FLOOR_BYTES;
        Ok(RowsPrepared { view, cost })
    }

    /// A part's shape for a page, from its footer: a row's JSON width (the columns asked by their
    /// uncompressed bytes a row, each `json_width` times, and their names, with the identity); the largest
    /// row group's columns read (the asked and the identity) as stored, which a scan fetches (a small part
    /// is fetched whole); and a batch of them decoded (`SCAN_BATCH_ROWS` of that row group's rows).
    async fn part_shape(&self, part: &RankObject, columns: &[String]) -> Result<PartShape, ReadError> {
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(FooterSuffixFetch {
                store: self.store.as_ref(),
                path: &part.location,
                size: part.size,
            })
            .await
            .map_err(|error| ReadError::unreadable(&part.location, error))?;
        let rows = metadata.file_metadata().num_rows().max(1) as f64;
        let schema = metadata.file_metadata().schema_descr();
        let mut bytes = 0f64;
        let mut read: Vec<usize> = Vec::new();
        for at in 0..schema.num_columns() {
            let column = schema.column(at);
            let Some(root) = column.path().parts().first() else {
                continue;
            };
            let asked = columns.iter().any(|name| name == root);
            if asked || IDENTITY.contains(&root.as_str()) {
                read.push(at);
            }
            if !asked {
                continue;
            }
            let uncompressed = metadata
                .row_groups()
                .iter()
                .try_fold(0i64, |sum, group| sum.checked_add(group.column(at).uncompressed_size()))
                .ok_or_else(|| past_counting(&part.location))?;
            bytes += uncompressed.max(0) as f64 * json_width(column.physical_type());
        }
        let names: usize = columns.iter().map(|name| name.len() + 4).sum();
        let (mut fetch, mut batch) = (0usize, 0usize);
        for group in metadata.row_groups() {
            let sum = |size: fn(&parquet::file::metadata::ColumnChunkMetaData) -> i64| {
                read.iter()
                    .try_fold(0i64, |sum, at| sum.checked_add(size(group.column(*at)).max(0)))
                    .and_then(|sum| usize::try_from(sum).ok())
                    .ok_or_else(|| past_counting(&part.location))
            };
            let stored = sum(parquet::file::metadata::ColumnChunkMetaData::compressed_size)?;
            let decoded = sum(parquet::file::metadata::ColumnChunkMetaData::uncompressed_size)?;
            let group_rows = group.num_rows().max(1) as usize;
            fetch = fetch.max(stored);
            batch = batch.max((decoded / group_rows).saturating_mul(group_rows.min(SCAN_BATCH_ROWS)));
        }
        if part.size <= SMALL_PART {
            fetch = part.size as usize;
        }
        // A width past what a `usize` holds is held as its largest, and refused below.
        let width = ((bytes / rows) as usize).saturating_add(names + ROW_IDENTITY_BYTES);
        if [width, fetch, batch].iter().any(|size| *size > LARGEST_SHAPE) {
            return Err(past_counting(&part.location));
        }
        Ok(PartShape { width, fetch, batch })
    }

    /// `GET .../rows` with what `rows_estimate` read.
    pub async fn rows_prepared(
        &self,
        run_id: &str,
        rank: i32,
        query: &RowsQuery,
        held: Option<Held>,
        prepared: RowsPrepared,
    ) -> Result<Pieces, ReadError> {
        let view = prepared.view;
        let fingerprint = query.fingerprint(run_id, rank);
        let positions = view.positions();
        let key_of = |attempt: i64, step: i64| {
            if query.all {
                (positions.get(&attempt).copied().unwrap_or(usize::MAX), step)
            } else {
                (0, step)
            }
        };
        let after: Option<(usize, i64)> = match &query.page_token {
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
                Some(key_of(attempt, step))
            }
            None => None,
        };
        let plan = Arc::new(Plan {
            run_id: run_id.to_string(),
            rank,
            columns: query.columns.clone(),
            from: query.from_step,
            to: query.to_step,
            all: query.all,
            cutoffs: view.cutoffs.clone(),
            positions: positions.clone(),
            after,
            page_size: query.page_size,
        });
        let mut parts: Vec<RankObject> = view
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
                        .is_none_or(|cut| part.first < cut)
            })
            .filter(|part| after.is_none_or(|after| key_of(part.attempt, part.last) > after))
            .cloned()
            .collect();
        parts.sort_by_key(|part| key_of(part.attempt, part.first));
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut read: BTreeSet<Path> = BTreeSet::new();
        let mut scanned = Scanned::default();
        let mut full = false;
        for part in &parts {
            let last_key = scanned.rows.last().map(|last| last.key);
            if full && last_key.is_some_and(|last| key_of(part.attempt, part.first) > last) {
                break;
            }
            // A small part is fetched whole; a larger one by the row groups' columns the page reads.
            let source = if part.size <= SMALL_PART {
                Source::Whole(self.object_bytes(part).await?)
            } else {
                Source::Ranges(
                    StoreFile {
                        store: Arc::clone(&self.store),
                        path: part.location.clone(),
                        size: part.size,
                    },
                    tokio::runtime::Handle::current(),
                )
            };
            let (plan, attempt, mut holding) = (Arc::clone(&plan), part.attempt, std::mem::take(&mut scanned));
            let page_size = query.page_size;
            let (names, kept, now_full) = blocking(move || {
                let names = plan.scan(source, attempt, &mut holding)?;
                let full = holding.trim(page_size);
                Ok::<_, String>((names, holding, full))
            })
            .await?
            .map_err(|cause| ReadError::unreadable(&part.location, cause))?;
            scanned = kept;
            full = now_full;
            read.insert(part.location.clone());
            seen.extend(names);
        }
        // A column no part of the rank has is refused (section 3.2); the parts not read are asked by their
        // footers only when a named column was in none of the parts read.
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
        let page_size = query.page_size;
        let all = query.all;
        let stored_through = view.stored_through();
        blocking(move || {
            // Written in pieces, each row's own string given back once written: the rows and the body
            // together hold about a page.
            let mut body = Pieces::new();
            let total = scanned.rows.len();
            body.push_str("{\"rows\":[");
            let mut size = 0usize;
            let mut written = 0usize;
            let mut last: Option<(i64, i64)> = None;
            for row in scanned.rows.iter_mut() {
                if written >= page_size || (written > 0 && size + row.len() > PAGE_BYTES) {
                    break;
                }
                if written > 0 {
                    body.push(',');
                }
                size += row.len();
                body.push_str(&std::mem::take(&mut row.text));
                written += 1;
                last = Some((row.attempt, row.step));
            }
            body.push(']');
            if let (true, Some((attempt, step))) = (total > written, last) {
                let view_now = if all {
                    view.view_all(attempt).unwrap_or(Json::Null)
                } else {
                    view.view(step)
                };
                let token = token_of(
                    &Json::obj()
                        .with("v", 1i64)
                        .with("q", fingerprint.as_str())
                        .with("a", attempt)
                        .with("s", step)
                        .with("view", view_now),
                );
                body.push_str(",\"next_page_token\":");
                Json::Str(token).write(&mut body);
            }
            body.push_str(",\"stored_through\":");
            stored_through.write(&mut body);
            body.push_str(",\"held\":");
            held_json(held).write(&mut body);
            body.push('}');
            drop(scanned);
            body
        })
        .await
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

/// A point a bucket keeps: its position, its number, its attempt, its step and its value.
type Kept = (usize, f64, i64, i64, Json);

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

/// The scalar-only points of a series in key order, each key's standing point once (section 5's rule).
trait ScalarFeed {
    fn peek(&mut self) -> Option<SeriesKey>;
    fn take(&mut self) -> Option<(SeriesKey, i64, Json)>;
    /// What stopped the feed early, if anything did.
    fn stopped(&mut self) -> Option<Disorder> {
        None
    }
}

/// Scalar-only points already merged in a map (the tests' feed).
#[cfg(test)]
struct MapFeed(std::iter::Peekable<std::collections::btree_map::IntoIter<SeriesKey, (i64, i64, Json)>>);

#[cfg(test)]
impl ScalarFeed for MapFeed {
    fn peek(&mut self) -> Option<SeriesKey> {
        self.0.peek().map(|(key, _)| *key)
    }
    fn take(&mut self) -> Option<(SeriesKey, i64, Json)> {
        self.0.next().map(|(key, (attempt, _, value))| (key, attempt, value))
    }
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

/// A pass of a series: the training points in the series' order with the scalar-only points merged in,
/// downsampled as they come by `downsample`'s rule over the `n` positions the first pass counted (or,
/// counting, only counted). Holds the points kept and one bucket's three candidates.
struct Bucketer<'a> {
    n: usize,
    counting: bool,
    buckets: Option<usize>,
    /// Points given so far, the next one's position.
    seen: usize,
    last: Option<SeriesKey>,
    /// A training point came at or before the one before it: the series is read again, held.
    disorder: bool,
    scalars: Box<dyn ScalarFeed + 'a>,
    bucket: usize,
    bucket_end: usize,
    low: Option<Kept>,
    high: Option<Kept>,
    odd: Option<Kept>,
    kept: BTreeMap<usize, (i64, i64, Json)>,
}

impl<'a> Bucketer<'a> {
    #[cfg(test)]
    fn new(n: usize, limit: usize, scalars: BTreeMap<SeriesKey, (i64, i64, Json)>) -> Bucketer<'static> {
        Bucketer::with_feed(n, limit, Box::new(MapFeed(scalars.into_iter().peekable())))
    }

    fn with_feed(n: usize, limit: usize, scalars: Box<dyn ScalarFeed + 'a>) -> Self {
        let buckets = (n > limit).then(|| (limit.saturating_sub(2) / 3).max(1));
        let mut bucketer = Self {
            n,
            counting: false,
            buckets,
            seen: 0,
            last: None,
            disorder: false,
            scalars,
            bucket: 0,
            bucket_end: 0,
            low: None,
            high: None,
            odd: None,
            kept: BTreeMap::new(),
        };
        bucketer.bucket_end = bucketer.end_of(0);
        bucketer
    }

    /// A pass that only counts the merged points.
    fn counting(scalars: Box<dyn ScalarFeed + 'a>) -> Self {
        let mut bucketer = Self::with_feed(usize::MAX, usize::MAX, scalars);
        bucketer.counting = true;
        bucketer
    }

    /// The feed's own failure, after `finish`.
    fn feed_result(&mut self) -> Result<(), Disorder> {
        match self.scalars.stopped() {
            Some(disorder) => Err(disorder),
            None => Ok(()),
        }
    }

    /// The position after bucket `bucket`'s last: `(bucket + 1) * n / B`.
    fn end_of(&self, bucket: usize) -> usize {
        let buckets = self.buckets.unwrap_or(1) as u128;
        ((bucket as u128 + 1) * self.n as u128 / buckets) as usize
    }

    /// A training point; a scalar-only point at its key stands over it.
    fn training(&mut self, key: SeriesKey, attempt: i64, step: i64, value: Json) {
        if self.disorder {
            return;
        }
        if self.last.is_some_and(|last| key <= last) {
            self.disorder = true;
            return;
        }
        self.last = Some(key);
        while self.scalars.peek().is_some_and(|at| at < key) {
            if let Some(((_, step), attempt, value)) = self.scalars.take() {
                self.emit(attempt, step, value);
            }
        }
        if self.scalars.peek() == Some(key) {
            if let Some((_, attempt, value)) = self.scalars.take() {
                self.emit(attempt, step, value);
            }
        } else {
            self.emit(attempt, step, value);
        }
    }

    /// The scalar-only points after the last training point, and the last bucket.
    fn finish(&mut self) {
        if self.disorder {
            return;
        }
        while let Some(((_, step), attempt, value)) = self.scalars.take() {
            self.emit(attempt, step, value);
        }
        self.close();
    }

    fn emit(&mut self, attempt: i64, step: i64, value: Json) {
        let at = self.seen;
        self.seen += 1;
        if self.counting {
            return;
        }
        if at >= self.n {
            // More points than counted (the store changed between the passes): read again, held.
            return;
        }
        if self.buckets.is_none() {
            self.kept.insert(at, (attempt, step, value));
            return;
        }
        while at >= self.bucket_end {
            self.close();
            self.bucket += 1;
            self.bucket_end = self.end_of(self.bucket);
        }
        if at == 0 || at + 1 == self.n {
            self.kept.insert(at, (attempt, step, value.clone()));
        }
        let number = point_number(&value);
        if !number.is_finite() {
            if self.odd.is_none() {
                self.odd = Some((at, number, attempt, step, value));
            }
            return;
        }
        if self.low.as_ref().is_none_or(|low| number < low.1) {
            self.low = Some((at, number, attempt, step, value.clone()));
        }
        if self.high.as_ref().is_none_or(|high| number > high.1) {
            self.high = Some((at, number, attempt, step, value));
        }
    }

    fn close(&mut self) {
        for (at, _, attempt, step, value) in [self.low.take(), self.high.take(), self.odd.take()]
            .into_iter()
            .flatten()
        {
            self.kept.insert(at, (attempt, step, value));
        }
    }

    fn points(self) -> Vec<(i64, i64, Json)> {
        self.kept.into_values().collect()
    }
}

/// A scalar-only point of one `scalars-*` object: its key, attempt, `seq` and value.
struct ScalarPoint {
    key: SeriesKey,
    attempt: i64,
    seq: i64,
    value: Json,
}

/// One `scalars-*` object's points in its row order: streamed by its row groups, or (one whose steps go
/// back) read whole and sorted.
enum ObjectPoints {
    Streamed {
        stream: parquet::arrow::async_reader::ParquetRecordBatchStream<StoreFile>,
        batch: std::collections::VecDeque<ScalarPoint>,
        attempt: i64,
    },
    /// An object whose steps go back, read whole, held compact and sorted.
    Compact {
        steps: Vec<i64>,
        values: Vec<f64>,
        others: HashMap<u32, Json>,
        order: Vec<u32>,
        next: usize,
        attempt: i64,
        first: i64,
    },
    /// A small object's points, read once for both passes, sorted.
    Kept(Arc<Vec<ScalarPoint>>, usize),
}

/// The points of a rank's small `scalars-*` objects (at most `SMALL_PART` bytes each, the shape the
/// writer gives a flush's few values), each read whole once, decoded several at once on threads of
/// their own and sorted, for both passes of a series.
#[derive(Default)]
struct SmallScalars(HashMap<usize, Arc<Vec<ScalarPoint>>>);

impl SmallScalars {
    fn read(
        reader: &StoreReader,
        handle: &tokio::runtime::Handle,
        plan: &SeriesPlan,
        objects: &[RankObject],
    ) -> Result<Self, ReadError> {
        let mut kept = HashMap::new();
        let mut reads = futures::stream::iter(
            objects
                .iter()
                .enumerate()
                .filter(|(_, object)| object.size <= SMALL_PART),
        )
        .map(|(at, object)| async move {
            let bytes = reader.object_bytes(object).await?;
            let decoder = plan.decoder();
            let attempt = object.attempt;
            let points = blocking(move || {
                let mut points = Vec::new();
                decoder
                    .points(bytes, attempt, true, |step, seq, value| {
                        points.push(ScalarPoint {
                            key: decoder.key(attempt, step),
                            attempt,
                            seq: seq.unwrap_or(i64::MIN),
                            value,
                        })
                    })
                    .map(|_| {
                        points.sort_by_key(|point| (point.key, point.seq));
                        points
                    })
            })
            .await?
            .map_err(|cause| ReadError::unreadable(&object.location, cause))?;
            Ok::<_, ReadError>((at, points))
        })
        .buffered(PARTS_AT_ONCE);
        while let Some(read) = handle.block_on(reads.next()) {
            let (at, points) = read?;
            kept.insert(at, Arc::new(points));
        }
        Ok(Self(kept))
    }
}

/// The scalar-only points of every `scalars-*` object of a rank merged in key order, all objects read at
/// once by their row groups (each holds one row group's columns of the kind and a batch): at one key the
/// point of the later attempt, then of the higher `seq`, stands (`merge_scalars`' rule); of two alike,
/// the one of the object read later.
struct ScalarMerge<'a> {
    handle: &'a tokio::runtime::Handle,
    plan: &'a SeriesPlan,
    objects: Vec<ObjectPoints>,
    heads: Vec<Option<ScalarPoint>>,
    last: Vec<Option<SeriesKey>>,
    locations: Vec<Path>,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(SeriesKey, usize)>>,
    stopped: Option<Disorder>,
}

impl<'a> ScalarMerge<'a> {
    fn open(
        reader: &StoreReader,
        handle: &'a tokio::runtime::Handle,
        plan: &'a SeriesPlan,
        objects: &[RankObject],
        small: &SmallScalars,
        sorted_whole: &BTreeSet<usize>,
        hold: &SortHold,
    ) -> Result<Self, ReadError> {
        let cap = hold.cap;
        // What the objects read whole hold together, for the read's one cap.
        let mut held = 0usize;
        let mut opened = Vec::with_capacity(objects.len());
        for (at, object) in objects.iter().enumerate() {
            if let Some(points) = small.0.get(&at) {
                opened.push(ObjectPoints::Kept(Arc::clone(points), 0));
                continue;
            }
            if sorted_whole.contains(&at) {
                // Held compact (a step, a number and its place: `SORTED_POINT_BYTES`), sorted by step,
                // the sort stable: a step's points keep their row order, which is their `seq` order (the
                // writer's), and each is given `first + its row` as its `seq`, which orders it as its own
                // `seq` does among this object's and every other object's of the attempt (their ranges
                // do not meet).
                let bytes = handle.block_on(reader.object_bytes(object))?;
                let (mut steps, mut values, mut others) = (Vec::new(), Vec::new(), HashMap::new());
                let mut points = 0usize;
                plan.points(bytes, object.attempt, true, |step, _, value| {
                    points += 1;
                    if held.saturating_add(points.saturating_mul(SORTED_POINT_BYTES)) > cap {
                        return;
                    }
                    match value {
                        Json::Float(number) => values.push(number),
                        other => {
                            others.insert(values.len() as u32, other);
                            values.push(0.0);
                        }
                    }
                    steps.push(step);
                })
                .map_err(|cause| ReadError::unreadable(&object.location, cause))?;
                if held.saturating_add(points.saturating_mul(SORTED_POINT_BYTES)) > cap {
                    // The read's count: the objects sorted before this one and this one's.
                    return Err(ReadError::out_of_order(held / SORTED_POINT_BYTES + points, cap));
                }
                held += points.saturating_mul(SORTED_POINT_BYTES);
                (hold.charge)(held);
                let mut order: Vec<u32> = (0..steps.len() as u32).collect();
                order.sort_by_key(|at| steps[*at as usize]);
                opened.push(ObjectPoints::Compact {
                    steps,
                    values,
                    others,
                    order,
                    next: 0,
                    attempt: object.attempt,
                    first: object.first,
                });
                continue;
            }
            let file = StoreFile {
                store: Arc::clone(&reader.store),
                path: object.location.clone(),
                size: object.size,
            };
            let builder = handle
                .block_on(parquet::arrow::ParquetRecordBatchStreamBuilder::new(file))
                .map_err(|error| ReadError::unreadable(&object.location, error))?;
            let wanted: Vec<String> = plan.kind.columns().into_iter().chain(["seq".to_string()]).collect();
            let kept: Vec<usize> = builder
                .schema()
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, field)| wanted.iter().any(|name| name == field.name()))
                .map(|(at, _)| at)
                .collect();
            let mask = ProjectionMask::roots(builder.parquet_schema(), kept);
            let stream = builder
                .with_projection(mask)
                .with_batch_size(SCAN_BATCH_ROWS)
                .build()
                .map_err(|error| ReadError::unreadable(&object.location, error))?;
            opened.push(ObjectPoints::Streamed {
                stream,
                batch: std::collections::VecDeque::new(),
                attempt: object.attempt,
            });
        }
        let mut merge = Self {
            handle,
            plan,
            heads: (0..opened.len()).map(|_| None).collect(),
            last: vec![None; opened.len()],
            objects: opened,
            locations: objects.iter().map(|object| object.location.clone()).collect(),
            heap: std::collections::BinaryHeap::new(),
            stopped: None,
        };
        for at in 0..merge.objects.len() {
            merge.advance(at);
        }
        Ok(merge)
    }

    /// The next point of object `at` into its head and the heap; a key below the object's last stops the
    /// merge (`Disorder::Scalars`), as does a read that fails.
    fn advance(&mut self, at: usize) {
        if self.stopped.is_some() {
            return;
        }
        let (handle, plan) = (self.handle, self.plan);
        let next = match &mut self.objects[at] {
            ObjectPoints::Compact {
                steps,
                values,
                others,
                order,
                next,
                attempt,
                first,
            } => order.get(*next).map(|at| {
                *next += 1;
                let at = *at as usize;
                ScalarPoint {
                    key: plan.key(*attempt, steps[at]),
                    attempt: *attempt,
                    seq: *first + at as i64,
                    value: others.remove(&(at as u32)).unwrap_or(Json::Float(values[at])),
                }
            }),
            ObjectPoints::Kept(points, next) => {
                let point = points.get(*next).map(|point| ScalarPoint {
                    key: point.key,
                    attempt: point.attempt,
                    seq: point.seq,
                    value: point.value.clone(),
                });
                *next += 1;
                point
            }
            ObjectPoints::Streamed { stream, batch, attempt } => loop {
                if let Some(point) = batch.pop_front() {
                    break Some(point);
                }
                match handle.block_on(stream.next()) {
                    None => break None,
                    Some(Err(error)) => {
                        self.stopped = Some(Disorder::Read(ReadError::unreadable(&self.locations[at], error)));
                        break None;
                    }
                    Some(Ok(record)) => {
                        let attempt = *attempt;
                        plan.batch_points(&record, attempt, true, &mut |step, seq, value| {
                            batch.push_back(ScalarPoint {
                                key: plan.key(attempt, step),
                                attempt,
                                seq: seq.unwrap_or(i64::MIN),
                                value,
                            })
                        });
                    }
                }
            },
        };
        if let Some(point) = next {
            if self.last[at].is_some_and(|last| point.key < last) {
                self.stopped = Some(Disorder::Scalars(at));
                return;
            }
            self.last[at] = Some(point.key);
            self.heap.push(std::cmp::Reverse((point.key, at)));
            self.heads[at] = Some(point);
        }
    }
}

impl ScalarFeed for ScalarMerge<'_> {
    fn peek(&mut self) -> Option<SeriesKey> {
        if self.stopped.is_some() {
            return None;
        }
        self.heap.peek().map(|std::cmp::Reverse((key, _))| *key)
    }

    fn take(&mut self) -> Option<(SeriesKey, i64, Json)> {
        if self.stopped.is_some() {
            return None;
        }
        let std::cmp::Reverse((key, first)) = self.heap.pop()?;
        let mut best = self.heads[first].take()?;
        self.advance(first);
        while let Some(std::cmp::Reverse((next, at))) = self.heap.peek().copied() {
            if next != key {
                break;
            }
            self.heap.pop();
            let point = self.heads[at].take()?;
            self.advance(at);
            if (self.plan.position(point.attempt), point.seq) >= (self.plan.position(best.attempt), best.seq) {
                best = point;
            }
        }
        Some((key, best.attempt, best.value))
    }

    fn stopped(&mut self) -> Option<Disorder> {
        self.stopped.take()
    }
}

/// An object of the store read by ranges, for Parquet's stream reader (a row group's columns at a time).
struct StoreFile {
    store: Arc<dyn ObjectStore>,
    path: Path,
    size: u64,
}

impl parquet::arrow::async_reader::AsyncFileReader for StoreFile {
    fn get_bytes(&mut self, range: std::ops::Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        async move {
            self.store
                .get_range(&self.path, range)
                .await
                .map_err(|error| parquet::errors::ParquetError::External(Box::new(error)))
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

/// A logged scalar's points (section 5, `WAVE_AL_CONTRACT.md` section 4.6), as `merged_scalar_points`
/// gives them: the training rows' values and the scalar-only rows' points by step; at one step a
/// scalar-only point stands over a training value, and among scalar-only points the later attempt's,
/// then the highest `seq`. Resolved, both kinds of row take the training rows' cutoffs; with
/// `attempts=all` each attempt keeps its own points. The same points as `evidence.scalar_series`.
fn merge_scalars(
    points: Vec<Point>,
    all: bool,
    position: &dyn Fn(i64) -> usize,
    keep: &dyn Fn(i64, i64) -> bool,
) -> Vec<(i64, i64, Json)> {
    let (mut training, mut scalar_only): (Vec<Point>, Vec<Point>) = (Vec::new(), Vec::new());
    for point in points.into_iter().filter(|(attempt, step, _, _)| keep(*attempt, *step)) {
        if point.2.is_some() {
            scalar_only.push(point);
        } else {
            training.push(point);
        }
    }
    scalar_only.sort_by_key(|(attempt, _, seq, _)| (position(*attempt), *seq));
    if all {
        let mut by_attempt: BTreeMap<(usize, i64), BTreeMap<i64, Json>> = BTreeMap::new();
        for (attempt, step, _, value) in training.into_iter().chain(scalar_only) {
            by_attempt
                .entry((position(attempt), attempt))
                .or_default()
                .insert(step, value);
        }
        return by_attempt
            .into_iter()
            .flat_map(|((_, attempt), points)| points.into_iter().map(move |(step, value)| (attempt, step, value)))
            .collect();
    }
    training.sort_by_key(|(_, step, _, _)| *step);
    let mut merged: BTreeMap<i64, (i64, Json)> = BTreeMap::new();
    for (attempt, step, _, value) in training.into_iter().chain(scalar_only) {
        merged.insert(step, (attempt, value));
    }
    merged
        .into_iter()
        .map(|(step, (attempt, value))| (attempt, step, value))
        .collect()
}

// --- the catalog's side of the seam --------------------------------------------------------------

/// The catalog (lane AN-1) behind [`Index`]. Every catalog read blocks, so each runs on the blocking pool
/// of the read API's runtime. `GET /v1/runs` is the catalog's only while it is level (`ready`); a run
/// is the catalog's unless it is being built or resynced (`CatalogReader::is_building`), or the catalog
/// holds no such run (a run stored before its `run.json` or `watchdog.json`), and is then answered from
/// the store. A busy catalog is `503 busy`, not a fall back to the store (section 2.5).
pub struct CatalogIndex {
    reader: CatalogReader,
}

impl CatalogIndex {
    pub fn new(reader: CatalogReader) -> Self {
        Self { reader }
    }

    async fn read<T: Send + 'static>(
        &self,
        work: impl FnOnce(&CatalogReader) -> Result<T, crate::catalog::ReadError> + Send + 'static,
    ) -> Result<T, ReadError> {
        let reader = self.reader.clone();
        blocking(move || work(&reader)).await?.map_err(from_catalog)
    }

    fn off(&self) -> bool {
        self.reader.status().state == CatalogState::Off
    }

    /// A read of one run, none while the run is being built or the catalog is off.
    async fn of_run<T: Send + 'static>(
        &self,
        run_id: &str,
        work: impl FnOnce(&CatalogReader, &str) -> Result<Option<T>, crate::catalog::ReadError> + Send + 'static,
    ) -> Result<Option<T>, ReadError> {
        if self.off() {
            return Ok(None);
        }
        let run_id = run_id.to_string();
        self.read(move |reader| {
            if reader.is_building(&run_id)? {
                Ok(None)
            } else {
                work(reader, &run_id)
            }
        })
        .await
    }
}

impl Index for CatalogIndex {
    fn runs_page<'a>(&'a self, query: &'a RunsQuery) -> BoxFuture<'a, Result<Option<Page>, ReadError>> {
        async move {
            if self.reader.status().state != CatalogState::Ready {
                return Ok(None);
            }
            let asked = crate::catalog::read::RunsQuery {
                project: query.project.clone(),
                state: query.state.clone(),
                limit: query.limit,
                after: query.cursor()?,
            };
            // The page's runs are rendered in the catalog read's own blocking task, not on a worker.
            let (items, next) = self
                .read(move |reader| {
                    let page = reader.runs_page(&asked)?;
                    Ok((page.runs.iter().map(run_json).collect::<Vec<Json>>(), page.next))
                })
                .await?;
            Ok(Some(Page {
                items,
                next_page_token: next.as_ref().map(|cursor| query.token(cursor)),
            }))
        }
        .boxed()
    }

    // Each body is written in the catalog read's own blocking task, never on a worker.
    fn run<'a>(&'a self, run_id: &'a str) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async move {
            self.of_run(run_id, |reader, run_id| {
                Ok(reader.run(run_id)?.as_ref().map(|detail| detail_json(detail).text()))
            })
            .await
        }
        .boxed()
    }

    fn ranks_page<'a>(
        &'a self,
        run_id: &'a str,
        limit: usize,
        after: Option<i32>,
    ) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async move {
            self.of_run(run_id, move |reader, run_id| {
                Ok(reader
                    .ranks_page(run_id, limit, after)?
                    .as_ref()
                    .map(|page| ranks_json(run_id, page).text()))
            })
            .await
        }
        .boxed()
    }

    fn incidents<'a>(&'a self, run_id: &'a str) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async move {
            self.of_run(run_id, |reader, run_id| {
                Ok(reader
                    .incidents(run_id)?
                    .as_deref()
                    .map(|incidents| incidents_json(run_id, incidents).text()))
            })
            .await
        }
        .boxed()
    }

    fn catalog(&self) -> Json {
        let status = self.reader.status();
        Json::obj()
            .with("state", status.state.as_str())
            .with("stale", status.stale)
            .with("built_at_ms", status.built_at_ms)
    }
}

/// The store path's answers to the reads an index can serve, with the bodies the catalog's give, each
/// written on the blocking pool.
impl StoreReader {
    pub async fn run_json(&self, run_id: &str) -> Result<Option<String>, ReadError> {
        let detail = self.run_detail(run_id).await?;
        blocking(move || detail.as_ref().map(|detail| detail_json(detail).text())).await
    }

    pub async fn ranks_json(
        &self,
        run_id: &str,
        limit: usize,
        after: Option<i32>,
    ) -> Result<Option<String>, ReadError> {
        let page = self.ranks_page(run_id, limit, after).await?;
        let run_id = run_id.to_string();
        blocking(move || page.as_ref().map(|page| ranks_json(&run_id, page).text())).await
    }

    pub async fn incidents_json(&self, run_id: &str) -> Result<Option<String>, ReadError> {
        let incidents = self.rank_incidents(run_id).await?;
        let run_id = run_id.to_string();
        blocking(move || {
            incidents
                .as_deref()
                .map(|incidents| incidents_json(&run_id, incidents).text())
        })
        .await
    }
}

/// `/v1/runs/{run_id}/ranks`'s token, read into the rank it ends after.
pub fn ranks_token(run_id: &str, token: Option<&str>) -> Result<Option<i32>, ReadError> {
    ranks_after(run_id, token)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key named twice keeps its first place and its last value, in a small object and past 16 keys.
    #[test]
    fn a_key_named_twice_keeps_its_first_place_and_its_last_value() {
        let small = Json::parse(br#"{"a": 1, "b": 2, "a": 3}"#).unwrap();
        assert_eq!(small.text(), r#"{"a":3,"b":2}"#);
        let keys: Vec<String> = (0..20).map(|at| format!("\"k{at}\": {at}")).collect();
        let big = Json::parse(format!("{{{}, \"k3\": 99, \"k19\": -1}}", keys.join(", ")).as_bytes()).unwrap();
        assert_eq!(big.get("k3").and_then(Json::as_i64), Some(99));
        assert_eq!(big.get("k19").and_then(Json::as_i64), Some(-1));
        assert!(matches!(&big, Json::Obj(members) if members.len() == 20 && members[3].0 == "k3"));
    }

    /// A part ingest writes is counted from its footer: `grad_norm` with a null among its rows, and none
    /// when a row group crosses the range's end or the attempt's cutoff, or the kind is not a column.
    #[tokio::test]
    async fn a_part_is_counted_from_its_footer_where_the_footer_gives_the_count() {
        use arrow::array::{Float64Array, Int32Array, Int64Array, StringArray};
        use arrow::datatypes::{Field, Schema};
        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let storage = crate::storage::Storage::new(Arc::clone(&store), Path::from(""));
        let schema = Arc::new(Schema::new(vec![
            Field::new("run_id", DataType::Utf8, false),
            Field::new("rank", DataType::Int32, false),
            Field::new("attempt", DataType::Int64, false),
            Field::new("step", DataType::Int64, false),
            Field::new("grad_norm", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["r"; 10])),
                Arc::new(Int32Array::from(vec![0; 10])),
                Arc::new(Int64Array::from(vec![1; 10])),
                Arc::new(Int64Array::from((0..10).collect::<Vec<i64>>())),
                Arc::new(Float64Array::from(
                    (0..10).map(|s| (s != 3).then_some(s as f64)).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        storage.write_part("r", 0, 1, &[batch], 0, 9).await.unwrap();
        let reader = StoreReader::new(store, Path::from(""));
        let view = reader.rank_view("r", 0).await.unwrap();
        let part = view.parts[0].clone();
        let plan = |kind: Kind, to: Option<i64>| SeriesPlan {
            kind,
            from: None,
            to,
            all: false,
            cutoffs: view.cutoffs.clone(),
            positions: view.positions(),
        };
        let count = |plan: SeriesPlan| {
            let reader = &reader;
            let part = part.clone();
            async move { reader.footer_count(&part, &plan).await.unwrap() }
        };
        assert_eq!(count(plan(Kind::Column("grad_norm"), None)).await, Some(9));
        assert_eq!(count(plan(Kind::Column("weight_norm"), None)).await, Some(0));
        assert_eq!(count(plan(Kind::Column("grad_norm"), Some(5))).await, None);
        assert_eq!(count(plan(Kind::Scalar("loss".into()), None)).await, None);
    }

    /// A part whose footer counts more bytes than any part holds (here a column of one row that says it is
    /// `i64::MAX` bytes uncompressed) is refused as unreadable when a page of rows is sized, and a footer whose sizes
    /// add past an `i64` likewise. Until Dec 3, 2026 the width was added past what a `usize` holds, a panic in a
    /// debug build and a wrapped estimate in a release one.
    #[tokio::test]
    async fn a_footer_that_counts_past_any_part_is_unreadable_when_a_page_is_sized() {
        use arrow::array::{Float64Array, Int32Array, Int64Array, StringArray};
        use arrow::datatypes::{Field, Schema};
        use object_store::PutPayload;
        use parquet::file::metadata::ParquetMetaDataWriter;
        let schema = Arc::new(Schema::new(vec![
            Field::new("run_id", DataType::Utf8, false),
            Field::new("rank", DataType::Int32, false),
            Field::new("attempt", DataType::Int64, false),
            Field::new("step", DataType::Int64, false),
            Field::new("grad_norm", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["r"])),
                Arc::new(Int32Array::from(vec![0])),
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(Int64Array::from(vec![0])),
                Arc::new(Float64Array::from(vec![Some(1.0)])),
            ],
        )
        .unwrap();
        // `grad_norm`'s uncompressed size in every row group set to `sizes` in turn, one more group per size.
        let forged = |sizes: Vec<i64>| {
            let batch = batch.clone();
            async move {
                let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
                let storage = crate::storage::Storage::new(Arc::clone(&store), Path::from(""));
                storage.write_part("r", 0, 1, &[batch], 0, 0).await.unwrap();
                let reader = StoreReader::new(Arc::clone(&store), Path::from(""));
                let location = reader.rank_view("r", 0).await.unwrap().parts[0].location.clone();
                let bytes = store.get(&location).await.unwrap().bytes().await.unwrap();
                let metadata = ParquetMetaDataReader::new().parse_and_finish(&bytes).unwrap();
                let footer = u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap()) as usize;
                let mut builder = metadata.into_builder();
                let group = builder.take_row_groups().remove(0);
                let at = group
                    .schema_descr()
                    .columns()
                    .iter()
                    .position(|column| column.name() == "grad_norm")
                    .unwrap();
                for size in sizes {
                    let mut columns = group.columns().to_vec();
                    columns[at] = columns[at]
                        .clone()
                        .into_builder()
                        .set_total_uncompressed_size(size)
                        .build()
                        .unwrap();
                    builder = builder.add_row_group(
                        group
                            .clone()
                            .into_builder()
                            .set_column_metadata(columns)
                            .build()
                            .unwrap(),
                    );
                }
                let mut written = bytes[..bytes.len() - 8 - footer].to_vec();
                ParquetMetaDataWriter::new(&mut written, &builder.build())
                    .finish()
                    .unwrap();
                store.put(&location, PutPayload::from(written)).await.unwrap();
                let query = RowsQuery::parse(&Query::parse(Some("columns=grad_norm"))).unwrap();
                StoreReader::new(store, Path::from(""))
                    .rows_estimate("r", 0, &query)
                    .await
                    .err()
            }
        };
        // The same rewrite with a size a part can hold is sized as before.
        assert!(forged(vec![64]).await.is_none());
        // A width past what a `usize` holds; a group's columns past an `i64`; a column's groups past one.
        for sizes in [
            vec![7_000_000_000_000_000_000],
            vec![i64::MAX],
            vec![i64::MAX / 2 + 1, i64::MAX / 2 + 1],
        ] {
            let refused = forged(sizes.clone()).await.expect("refused");
            assert_eq!((refused.status, refused.code), (503, "store_unavailable"), "{sizes:?}");
            assert!(
                refused
                    .cause
                    .as_deref()
                    .unwrap_or("")
                    .contains("counts more bytes than any part holds"),
                "{sizes:?}: {refused}"
            );
        }
    }

    /// A document written compact as it is read: white space between tokens out, every other byte as
    /// stored (numbers, escapes, a key named twice), `behind` written `true` at its place or last, in any
    /// split of the input.
    #[test]
    fn a_document_is_written_compact_as_it_is_read_with_behind_where_it_belongs() {
        let run = |text: &str, behind: bool| {
            let bytes = text.as_bytes();
            let whole = {
                let mut out = Vec::new();
                Compactor::new(behind).feed(bytes, &mut out);
                String::from_utf8(out).unwrap()
            };
            for split in 1..bytes.len() {
                let mut out = Vec::new();
                let mut compactor = Compactor::new(behind);
                compactor.feed(&bytes[..split], &mut out);
                compactor.feed(&bytes[split..], &mut out);
                assert_eq!(String::from_utf8(out).unwrap(), whole, "{text:?} split at {split}");
            }
            whole
        };
        let stored = "{ \"a\" : -0, \"b\": [1E5, 18446744073709551616, \"x y \\\" } , \"],\n \"a\": {\"behind\": 1} }";
        assert_eq!(
            run(stored, false),
            "{\"a\":-0,\"b\":[1E5,18446744073709551616,\"x y \\\" } , \"],\"a\":{\"behind\":1}}"
        );
        assert_eq!(
            run(stored, true),
            "{\"a\":-0,\"b\":[1E5,18446744073709551616,\"x y \\\" } , \"],\"a\":{\"behind\":1},\"behind\":true}"
        );
        assert_eq!(
            run("{\"behind\": {\"x\": [1, 2]}, \"n\": 1}", true),
            "{\"behind\":true,\"n\":1}"
        );
        assert_eq!(run("{\"n\": 1, \"behind\": false}", true), "{\"n\":1,\"behind\":true}");
        assert_eq!(run("{ }", true), "{\"behind\":true}");
    }

    /// The streaming downsampler keeps the points `downsample` keeps over the same values, for lengths
    /// around the limit and values with ties and non-finite ones.
    #[test]
    fn the_buckets_kept_while_reading_are_downsamples_own() {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed >> 33
        };
        for n in [0usize, 1, 2, 5, 6, 19, 20, 21, 64, 1000, 4099] {
            for limit in [5usize, 8, 20, 1000] {
                let values: Vec<f64> = (0..n)
                    .map(|_| match next() % 10 {
                        0 => f64::NAN,
                        1 => f64::INFINITY,
                        _ => (next() % 7) as f64,
                    })
                    .collect();
                let (chosen, buckets) = downsample(&values, limit);
                let mut bucketer = Bucketer::new(n, limit, BTreeMap::new());
                for (step, value) in values.iter().enumerate() {
                    bucketer.training((0, step as i64), 1, step as i64, Json::Float(*value));
                }
                bucketer.finish();
                assert_eq!(bucketer.seen, n);
                assert_eq!(bucketer.buckets, buckets, "{n} {limit}");
                let kept: Vec<usize> = bucketer.points().iter().map(|(_, step, _)| *step as usize).collect();
                assert_eq!(kept, chosen, "{n} points, limit {limit}");
            }
        }
    }

    /// A scalar-only point stands over a training value at its step, and one at a step of its own is
    /// merged in step order; a training point out of order is noticed.
    #[test]
    fn scalar_only_points_are_merged_in_step_order_and_disorder_is_noticed() {
        let scalars = BTreeMap::from([((0, 1), (2, 0, Json::Float(-1.0))), ((0, 9), (2, 1, Json::Float(-2.0)))]);
        let mut bucketer = Bucketer::new(5, 100, scalars);
        for step in [0i64, 1, 2, 3] {
            bucketer.training((0, step), 1, step, Json::Float(step as f64));
        }
        bucketer.finish();
        let points: Vec<(i64, f64)> = bucketer
            .points()
            .into_iter()
            .map(|(_, step, value)| (step, value.as_f64().unwrap()))
            .collect();
        assert_eq!(points, [(0, 0.0), (1, -1.0), (2, 2.0), (3, 3.0), (9, -2.0)]);
        let mut bucketer = Bucketer::new(2, 100, BTreeMap::new());
        bucketer.training((0, 5), 1, 5, Json::Float(0.0));
        bucketer.training((0, 5), 1, 5, Json::Float(0.0));
        assert!(bucketer.disorder);
    }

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
        assert_eq!(Json::parse(b"9007199254740993").unwrap().text(), "9007199254740993");
    }

    #[test]
    fn a_token_reads_back_and_anything_else_is_refused() {
        let token = token_of(&Json::obj().with("v", 1i64).with("q", "x").with("s", 3i64));
        assert!(token.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert_eq!(token_from(&token).unwrap().get("s").and_then(Json::as_i64), Some(3));
        for bad in ["", "zz", "abc", "7b7d"] {
            let error = token_from(bad).unwrap_err();
            assert_eq!((error.status, error.code), (400, "bad_parameter"), "{bad}");
        }
    }

    #[test]
    fn a_rank_has_one_spelling_and_a_limit() {
        assert_eq!(parse_rank("0"), Ok(0));
        assert_eq!(parse_rank("99999"), Ok(99_999));
        for bad in [
            "100000",
            "-1",
            "x",
            "1.5",
            "",
            "00",
            "+0",
            "01",
            " 1",
            "99999999999999999999",
        ] {
            assert_eq!(parse_rank(bad).unwrap_err().code, "bad_parameter", "{bad}");
        }
    }

    #[test]
    fn a_run_id_no_run_can_have_is_told_before_the_store() {
        assert!(possible_run_id("an-run_1.2"));
        for bad in ["", ".", "..", "a/b", "a b", "é", &"a".repeat(256)] {
            assert!(!possible_run_id(bad), "{bad}");
        }
        assert!(possible_run_id(&"a".repeat(255)));
    }

    #[test]
    fn the_listing_orders_the_lowest_and_highest_times_without_arithmetic() {
        let mut keys = [
            listing_key(Some(i64::MIN), "a"),
            listing_key(None, "n"),
            listing_key(Some(i64::MAX), "z"),
            listing_key(Some(0), "m"),
        ];
        keys.sort();
        let order: Vec<&str> = keys.iter().map(|key| key.2.as_str()).collect();
        assert_eq!(order, ["z", "m", "a", "n"]);
    }

    #[test]
    fn the_cutoffs_are_resolves_and_an_attempt_of_scalar_rows_only_cuts_nothing() {
        let cut = cutoffs(&[(1, Some(0)), (2, None), (3, Some(6))]);
        assert_eq!((cut[&1], cut[&2], cut[&3]), (Some(6), Some(6), None));
        // As `resolve_attempts` in `evidence.py` gives them, and as `detect.rs`'s `resolve` gave them while the server
        // had detectors (compared here until Nov 30, 2026): each attempt is cut at the first step of the next.
        let both = cutoffs(&[(1, Some(0)), (3, Some(6))]);
        assert_eq!((both[&1], both[&3]), (Some(6), None));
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

    #[test]
    fn an_error_body_carries_no_cause() {
        let error = ReadError::store("/a/local/path: permission denied");
        assert!(!error.body().contains("/a/local/path"));
        assert!(error.to_string().contains("/a/local/path"));
    }
}
