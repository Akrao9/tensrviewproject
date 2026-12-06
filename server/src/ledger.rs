//! The ledger: for each run, rank and attempt, the numbered record in the store of the files committed, the
//! source ranges received and the findings (conflicts, gaps, late rows), as point 5 of the wave-1 contract (Dec 4,
//! 2026) sets it out, with the changes of the review of Dec 5, 2026. "Manifest" already means `run.json`, hence the
//! name.
//!
//! **Objects.** `runs/<run>/rank=<r>/attempt=<a>/ledger/<n:020>.json`, `n` from 1, each created once
//! (`PutMode::Create`, through [`Storage`], the only writer under an attempt's folder) and never rewritten or deleted:
//! zero-padded so that a listing's order is the entries' order, as influxdb3's catalog log names its files. A delta:
//!
//! ```json
//! {"ledger":1,"n":7,"kind":"delta","folds":1,"writer":{"server":"<32 hex>","store_id":"<32 hex>"},"at_ms":0,
//!  "files":[{"key":"part-00000000-00000049.parquet","kind":"part","first":0,"last":49,"rows":50,"bytes":9000,"hashed":true}],
//!  "receipts":{"<source_id>":[[0,4096]]},"unplaced":[[0,512]],
//!  "findings":[{"kind":"conflict","source_id":"...","place":[0,80,0],"attempt":1,"step":3,
//!               "sent_sha256":"...","stored_sha256":"...","file":"part-00000000-00000049.parquet"}]}
//! ```
//!
//! A checkpoint adds `"prev"` (the previous checkpoint's number, `null` for the first) and `"totals"`:
//! `{"part":{"files":f,"rows":r,"bytes":b,"first":i,"last":j},"scalars":{...}}` over every file listed.
//!
//! A **delta** holds only what it adds. A **checkpoint** holds receipts (with `receipt_lines` and `member_lines`, a
//! gzip member taken in part) and unplaced ranges whole (ranges joined where they adjoin or overlap) and the totals
//! (files by family, findings by kind), but only the **files listed and the findings recorded since the previous
//! checkpoint** (those of the deltas between, and its own; findings so since Dec 5, 2026): every file and finding is
//! read on demand by walking `prev` ([`Ledger::all_findings`] for findings)
//! ([`Ledger::all_files`]). Until the review of Dec 5, 2026 a checkpoint held every file, so one-part appends wrote
//! bytes that grew with the square of the parts (100.8 MB for a state of 2.4 MB at 20,000 parts); now they grow with
//! the run. A file's `key` is its name within the attempt's folder; `"adopted": true` marks a file taken from the
//! store rather than written through an entry. `folds`: for a checkpoint, the highest entry it folds in (`n - 1`);
//! for a delta, the checkpoint it extends, so that a reader of the newest entry knows which one to read.
//!
//! **Findings** are deduplicated by a 16-byte digest of each ([`digest`]), held for every finding recorded (the older
//! checkpoints' read once, at the first append that adds findings), never the findings themselves; additions that
//! hold only what the ledger has write no entry ([`Appended::Unchanged`]). Until Dec 5, 2026 every checkpoint held every
//! finding, and the state held them all: such a ledger opens and dedupes the same way. Measured in memory on an Apple
//! M1 Pro, Dec 5, 2026: 20,000 findings in 40 appends of 500 wrote no entry over three appends' findings
//! (`tests/ledger/proof_findings.rs`). An object of the attempt that cannot be read is passed over by the first open
//! and by [`Ledger::orphans_and_unreadable`], named, not adopted.
//!
//! **When a checkpoint is written.** Entry 1 is always one, and so is the first entry of an attempt stored before the
//! ledger. Otherwise an append is a checkpoint when 256 entries ([`CHECKPOINT_EVERY`]) would otherwise lie between the
//! newest and its checkpoint, or when the deltas since the checkpoint, this one included, would hold more bytes than
//! the larger of the checkpoint and [`DELTAS_FLOOR_BYTES`] (64 KiB). The floor keeps checkpoints, and so the walk of
//! `prev`, to about one in 256 entries for small deltas; the size rule bounds what an open reads.
//!
//! **Bounded reads.** [`Ledger::open`] lists the folder (from a checkpoint the caller knows, with `list_with_offset`,
//! or whole), reads the newest entry, then its checkpoint and the deltas between: at most 256 objects, and at most the
//! checkpoint plus the larger of it and 64 KiB plus one delta in bytes. A checkpoint is bounded apart from its
//! findings and receipts: its files are those of at most 256 entries. The in-memory state holds the files of the
//! newest checkpoint and of the deltas after it, never every file.
//!
//! **Writers.** Each entry names its writer: a 128-bit token drawn once per process and the store's ID. When the
//! create of entry `n` meets an existing one, entry `n` is read: another writer's is a lost race
//! ([`Appended::LostRace`]), after which this handle publishes nothing more for the attempt; this writer's own is an
//! earlier put whose reply was lost, success when it holds the same content (the time apart), and otherwise taken as
//! written, with the new additions going into the next entry, so the number returned can be more than `last + 1`.
//! Each entry also stores, inside `"writer"`, a `"handle"`: 128 bits drawn at each [`Ledger::open`], which is what
//! tells "my own entry" from another's. Two handles of one process, or of one `Writer`, on one attempt are two writers:
//! the one that loses a race is told [`Appended::LostRace`] with the winner's `Writer` (which may equal its own). A
//! lost reply is still known as one by the handle that wrote it. (Until the second review of Dec 5, 2026 the
//! process's token alone was compared, and a stale handle took another handle's entries as its own.)
//!
//! **Files taken from the store.** An attempt with parts or scalars objects and no entry opens with those objects in
//! [`LedgerState::adopt`]; the first entry written is a checkpoint that lists them, marked `adopted` (`hashed` where
//! the object has the `record_sha256` column). An adopted file makes no receipt and no unplaced range: a gap is only
//! a key not stored whose place lies inside a receipt, so it cannot make one (the coordinator's word of Dec 5, 2026,
//! in place of the contract's "source ranges unplaced"). A part stored after the last entry and in no entry (a crash
//! between the two) is listed by [`Ledger::orphans`], also marked adopted; one whose first entry was lost is taken as
//! a store from before the ledger is, with no check of its hashes.
//!
//! **Files listed once.** An append drops a file whose key the window the state holds (the files since the previous
//! checkpoint) already lists with the same facts, and refuses one listed there with other facts, an error naming the
//! key. A key listed before the window is **not detected**: it would be listed again, the totals would count it twice,
//! and [`Ledger::orphans`] could take its short cut on counts that agree and miss one stored part in no entry. So a
//! caller adds a file only when it is not listed: a part just created (`Outcome::New`) or an orphan.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;

use bytes::Bytes;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::ObjectMeta;
use parquet::file::metadata::ParquetMetaDataReader;
use serde::{Deserialize, Deserializer, Serialize};

use crate::storage::{
    is_part, is_scalars, leaf_index, name_seqs, name_steps, new_store_id, Error, FooterSuffixFetch, Storage,
    FOOTER_PREFETCH_BYTES, RECORD_SHA256,
};

/// The ledger's folder under an attempt's folder.
pub const LEDGER_FOLDER: &str = "ledger";

/// The version of an entry this server writes and reads (`"ledger": 1`).
pub const LEDGER_VERSION: u32 = 1;

/// The most entries from a checkpoint to the newest entry, the checkpoint included: a checkpoint is written at least
/// every 256 entries.
pub const CHECKPOINT_EVERY: u64 = 256;

/// The bytes of deltas after a checkpoint below which no checkpoint is written for their size, whatever the
/// checkpoint's own size (module doc).
pub const DELTAS_FLOOR_BYTES: u64 = 64 * 1024;

/// How many entries are read at once.
const READ_AT_ONCE: usize = 8;

/// The entry number of a ledger object's name: `00000000000000000007.json` is 7. Exactly 20 digits and `.json`.
pub fn entry_number(name: &str) -> Option<u64> {
    let digits = name.strip_suffix(".json")?;
    if digits.len() != 20 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn entry_name(n: u64) -> String {
    format!("{n:020}.json")
}

/// Who wrote an entry: this process's token and the store's ID.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Writer {
    /// 128 bits as 32 lowercase hex digits, one per server process.
    pub server: String,
    pub store_id: String,
}

impl Writer {
    pub fn new(server: impl Into<String>, store_id: impl Into<String>) -> Self {
        Writer {
            server: server.into(),
            store_id: store_id.into(),
        }
    }

    /// This process's writer on the store `store_id`: the token is drawn once, on the first call, from the operating
    /// system's random source.
    pub fn of_this_process(store_id: &str) -> Result<Self, Error> {
        static TOKEN: OnceLock<String> = OnceLock::new();
        let token = match TOKEN.get() {
            Some(token) => token.clone(),
            None => {
                let drawn = new_store_id()?;
                TOKEN.get_or_init(|| drawn).clone()
            }
        };
        Ok(Writer::new(token, store_id))
    }
}

/// The family of a file an entry lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileKind {
    Part,
    Scalars,
}

/// One file committed: its name within the attempt's folder, its family, its first and last step (a part) or
/// `seq` (a scalars object), its rows and bytes, and whether it has the `record_sha256` column.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FileEntry {
    pub key: String,
    pub kind: FileKind,
    pub first: i64,
    pub last: i64,
    pub rows: u64,
    pub bytes: u64,
    pub hashed: bool,
    /// Taken from the store without having been written through an entry: a part or scalars object of a store from
    /// before the ledger, or one whose entry was lost to a crash ([`Ledger::orphans`]). Left out of the entry when
    /// false. An adopted file makes no receipt and no unplaced range.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub adopted: bool,
}

/// The totals of one family of files: how many, their rows and bytes, and the lowest first and highest last key
/// (none before the first file).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KindTotals {
    pub files: u64,
    pub rows: u64,
    pub bytes: u64,
    pub first: Option<i64>,
    pub last: Option<i64>,
}

/// The count of every finding recorded, by kind (lane S2, Dec 5, 2026): a checkpoint holds only the findings since the
/// previous one, so these say how many there are in all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FindingTotals {
    #[serde(default)]
    pub conflict: u64,
    #[serde(default)]
    pub gap: u64,
    #[serde(default)]
    pub late: u64,
    #[serde(default)]
    pub unproven: u64,
    #[serde(default)]
    pub dropped: u64,
}

impl FindingTotals {
    fn add(&mut self, kind: FindingKind) {
        match kind {
            FindingKind::Conflict => self.conflict += 1,
            FindingKind::Gap => self.gap += 1,
            FindingKind::Late => self.late += 1,
            FindingKind::Unproven => self.unproven += 1,
            FindingKind::Dropped => self.dropped += 1,
        }
    }
}

/// The totals of every file listed, by family, and of every finding, by kind: what a checkpoint holds in place of the
/// whole lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Totals {
    pub part: KindTotals,
    pub scalars: KindTotals,
    #[serde(default)]
    pub findings: FindingTotals,
}

impl Totals {
    /// Counts one more file.
    fn add(&mut self, file: &FileEntry) {
        let kind = match file.kind {
            FileKind::Part => &mut self.part,
            FileKind::Scalars => &mut self.scalars,
        };
        kind.files += 1;
        kind.rows += file.rows;
        kind.bytes += file.bytes;
        kind.first = Some(kind.first.map_or(file.first, |first| first.min(file.first)));
        kind.last = Some(kind.last.map_or(file.last, |last| last.max(file.last)));
    }

    /// Every file counted.
    pub fn files(&self) -> u64 {
        self.part.files + self.scalars.files
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FindingKind {
    Conflict,
    Gap,
    Late,
    /// Stored, but neither the hashes nor the rows could be compared (lane S2, Dec 5, 2026).
    Unproven,
    /// A row of a version 3 batch that could not be stored (a key null or unreadable, a version not read): its
    /// place, its hash and `reason`, the key it lacked (lane S2, Dec 5, 2026).
    Dropped,
}

/// One finding of the proof (contract point 3). `place` is `[start, end, line]`; a step row has `step`, a
/// scalar-only row `seq`. Keys that do not apply are left out of the entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Finding {
    pub kind: FindingKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<[i64; 3]>,
    pub attempt: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stored_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Why a row was dropped (`dropped`): the key it lacked, as ingest counts it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// What one append adds: files committed, receipts (source ranges `[start, end)` by source ID), unplaced ranges (an
/// old sender's byte ranges, with no source ID) and findings. Adding what the state already holds changes nothing:
/// a file of a key already listed is kept as first listed, a range is joined, a finding already held is not held
/// twice.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Additions {
    pub files: Vec<FileEntry>,
    pub receipts: BTreeMap<String, Vec<[i64; 2]>>,
    /// Receipts of single lines of a gzip member, `[start, end, line]` by source (lane S2): a member taken in part.
    /// A line covered by a receipt of its whole member is dropped.
    pub receipt_lines: BTreeMap<String, Vec<[i64; 3]>>,
    /// The line counts of gzip members taken in part, `[start, end, lines]` by source; one covered by a receipt of its
    /// whole member is dropped.
    pub member_lines: BTreeMap<String, Vec<[i64; 3]>>,
    pub unplaced: Vec<[i64; 2]>,
    pub findings: Vec<Finding>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EntryKind {
    Delta,
    Checkpoint,
}

/// What an append did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Appended {
    /// Entry `n` holds the additions (or, after a reply lost, held them already).
    Written { n: u64, kind: EntryKind },
    /// Entry `n` is another writer's: nothing of the additions is published, and this handle publishes nothing
    /// more for the attempt (every later append answers the same without writing).
    LostRace { n: u64, winner: Writer },
    /// The additions held nothing the ledger had not (findings already recorded, files already listed): no entry is
    /// written, and `n` is the newest entry, which holds them already (lane S2, Dec 5, 2026).
    Unchanged { n: u64 },
}

/// The state of an attempt's ledger as of its newest entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LedgerState {
    /// The files the newest checkpoint lists (those listed since the checkpoint before it) and those the deltas after
    /// it list, in the order they were listed: **not every file** once there is more than one checkpoint
    /// ([`Ledger::all_files`] reads every one, [`LedgerState::totals`] counts them). At most the files of the entries
    /// from the previous checkpoint to the newest entry, so it does not grow with the run.
    pub files: Vec<FileEntry>,
    /// The totals of every file listed, by family.
    pub totals: Totals,
    /// Receipts by source ID, each a sorted list of joined `[start, end)` ranges.
    pub receipts: BTreeMap<String, Vec<[i64; 2]>>,
    /// Receipts of single lines by source ID, sorted, once each, none covered by a receipt in `receipts`.
    pub receipt_lines: BTreeMap<String, Vec<[i64; 3]>>,
    /// The line count of each gzip member taken in part, `[start, end, lines]` by source, fixed by the first batch that
    /// named it; gone once a receipt of the whole member covers it.
    pub member_lines: BTreeMap<String, Vec<[i64; 3]>>,
    pub unplaced: Vec<[i64; 2]>,
    /// The findings of the newest checkpoint (those added since the checkpoint before it) and of the deltas after it,
    /// in the order they were added: **not every finding** once there is more than one checkpoint (since Dec 5, 2026;
    /// [`Ledger::all_findings`] reads every one, [`Totals::findings`] counts them). A ledger written before then holds
    /// every finding in each checkpoint, and is read the same way.
    pub findings: Vec<Finding>,
    /// The newest entry's number; 0 when there is none.
    pub last: u64,
    /// The newest entry's writer.
    pub last_writer: Option<Writer>,
    /// The number of the newest checkpoint; 0 when there is none. A caller can keep it to open later with
    /// `known_checkpoint`.
    pub checkpoint: u64,
    /// The newest checkpoint's previous checkpoint; none for the first.
    pub prev: Option<u64>,
    /// The parts and scalars objects of an attempt that has no entry (a store from before the ledger), in key order,
    /// marked adopted: the first entry, a checkpoint, lists them. Empty once an entry exists.
    pub adopt: Vec<FileEntry>,
    /// The objects of an attempt with no entry that could not be read as a part or scalars object (fetched, but not
    /// readable: not Parquet, or no key column), by name: not adopted, so that the attempt's ledger goes on; a caller
    /// records each as a finding `unproven` (lane S2, Dec 5, 2026).
    pub unreadable: Vec<String>,
}

/// One entry as stored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Entry {
    ledger: u32,
    n: u64,
    kind: EntryKind,
    folds: u64,
    /// A checkpoint's previous checkpoint: `Some(None)` is `"prev": null` (the first), `None` no key (a delta).
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present")]
    prev: Option<Option<u64>>,
    writer: StoredWriter,
    at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    totals: Option<Totals>,
    #[serde(default)]
    files: Vec<FileEntry>,
    #[serde(default)]
    receipts: BTreeMap<String, Vec<[i64; 2]>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    receipt_lines: BTreeMap<String, Vec<[i64; 3]>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    member_lines: BTreeMap<String, Vec<[i64; 3]>>,
    #[serde(default)]
    unplaced: Vec<[i64; 2]>,
    #[serde(default)]
    findings: Vec<Finding>,
}

/// An entry's writer as stored: the process's [`Writer`] and the token of the handle that wrote it, drawn at each
/// [`Ledger::open`] (second review, Dec 5, 2026: two handles of one process shared the process's token, so a stale
/// one took the other's entries as its own and listed a file again). Entries written before have no handle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredWriter {
    server: String,
    store_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    handle: Option<String>,
}

impl StoredWriter {
    fn writer(&self) -> Writer {
        Writer::new(self.server.clone(), self.store_id.clone())
    }
}

/// A key that is there, `null` or a number, as `Some`.
fn present<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Option<u64>>, D::Error> {
    Option::<u64>::deserialize(deserializer).map(Some)
}

/// Only the version, read before the rest.
#[derive(Deserialize)]
struct Version {
    ledger: u32,
}

/// Sorts `ranges` and joins those that adjoin or overlap.
fn join(ranges: &mut Vec<[i64; 2]>) {
    ranges.sort_unstable();
    let mut joined: Vec<[i64; 2]> = Vec::with_capacity(ranges.len());
    for range in ranges.drain(..) {
        match joined.last_mut() {
            Some(last) if range[0] <= last[1] => last[1] = last[1].max(range[1]),
            _ => joined.push(range),
        }
    }
    *ranges = joined;
}

/// Sorts `lines`, keeps each once, and drops those a range of `ranges` (sorted, joined) covers.
fn settle_lines(lines: &mut Vec<[i64; 3]>, ranges: Option<&Vec<[i64; 2]>>) {
    lines.sort_unstable();
    lines.dedup();
    if let Some(ranges) = ranges {
        lines.retain(|line| {
            let at = ranges.partition_point(|range| range[0] <= line[0]);
            !(at > 0 && ranges[at - 1][1] >= line[1])
        });
    }
}

/// `lines` by source, each settled against `receipts`, sources left with none taken out.
fn settle_all_lines(lines: &mut BTreeMap<String, Vec<[i64; 3]>>, receipts: &BTreeMap<String, Vec<[i64; 2]>>) {
    for (source, held) in lines.iter_mut() {
        settle_lines(held, receipts.get(source));
    }
    lines.retain(|_, held| !held.is_empty());
}

/// Whether `error`, met getting or decoding the one stored object `object`, makes that object unreadable rather than
/// missing or the store failing, decided by kind (lane S2, Dec 5, 2026; by kind exactly since the review of the joined
/// tip). Asked only about the get or the decode of one named object (round 5): a failure of a listing is always the
/// store's, UNAVAILABLE, whatever its kind, since a listing refused for permission (a folder of mode 644) is no
/// object's fault and says nothing of what the folder holds.
///
/// - no `object_store` error anywhere in its chain: bytes fetched that do not decode (not Parquet, a footer or
///   column that does not parse, no key column): unreadable;
/// - the store's `PermissionDenied` on the get of the one object, or the local disk's I/O error of that kind under
///   `Generic` (how `LocalFileSystem` says it: a part of mode 000): unreadable;
/// - `NotFound`: not unreadable, missing (the callers ask that first);
/// - every other error (a timeout, a connection, a 5xx, `Unauthenticated`, any other `Generic`): not unreadable, a
///   failure of the store, UNAVAILABLE and tried again.
///
/// An unreadable object is named in a finding `unproven`, replays against it are unproven, and a watermark its footer
/// would have given comes from the objects' names. A permission failure of the whole store is not taken for an
/// unreadable object for long: it fails the writes too (the part, the ledger's entry), and nothing is acknowledged
/// before those succeed, so no offset is ever acknowledged on the strength of it.
pub fn is_unreadable(object: &Path, error: &(dyn std::error::Error + 'static)) -> bool {
    // The object's name is asked for so that a caller holds one: a listing, or anything not about one named object,
    // has none to give, and its failure is the store's (lane S2, round 5, Dec 5, 2026).
    let _ = object;
    let mut at: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = at {
        if let Some(store) = error.downcast_ref::<object_store::Error>() {
            return match store {
                object_store::Error::PermissionDenied { .. } => true,
                object_store::Error::Generic { source, .. } => io_permission_denied(source.as_ref()),
                _ => false,
            };
        }
        at = error.source();
    }
    true
}

/// Whether an I/O error of kind `PermissionDenied` is in `error`'s chain.
fn io_permission_denied(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut at: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = at {
        if error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::PermissionDenied)
        {
            return true;
        }
        at = error.source();
    }
    false
}

/// A finding's digest for deduplication (lane S2, Dec 5, 2026): the first 16 bytes of SHA-256 over its kind, attempt,
/// key, place, hashes, file and reason, as one JSON text, so that the ledger holds 16 bytes a finding in memory, not
/// the finding.
pub fn digest(finding: &Finding) -> [u8; 16] {
    let text = serde_json::json!([
        finding.kind,
        finding.attempt,
        finding.step,
        finding.seq,
        finding.place,
        finding.source_id,
        finding.sent_sha256,
        finding.stored_sha256,
        finding.file,
        finding.reason,
    ])
    .to_string();
    let full = crate::proof::sha256(text.as_bytes());
    let mut digest = [0u8; 16];
    digest.copy_from_slice(&full[..16]);
    digest
}

/// One attempt's ledger, opened by one writer.
pub struct Ledger {
    storage: Storage,
    attempt_dir: Path,
    folder: Path,
    writer: Writer,
    /// This handle's token, 128 bits drawn at open: an entry of the same `Writer` and another handle is another
    /// writer's.
    handle: String,
    state: LedgerState,
    /// The keys of `state.files`, each with the place of its first listing there, and where in it the files of the
    /// deltas after the newest checkpoint start.
    window: HashMap<String, usize>,
    since: usize,
    /// A digest of every finding recorded (`digest`), for deduplication without holding the findings; complete once
    /// the older checkpoints' findings were read (`load_seen`), done at the first append that adds findings.
    seen: HashSet<[u8; 16]>,
    seen_complete: bool,
    /// Where in `state.findings` the findings of the deltas after the newest checkpoint start.
    findings_since: usize,
    /// The bytes of the newest checkpoint, and of the deltas written after it.
    checkpoint_bytes: u64,
    deltas_bytes: u64,
    /// Set by a lost race: the entry and its writer.
    lost: Option<(u64, Writer)>,
}

impl Ledger {
    /// Opens the ledger of `attempt` of `rank` of `run_id` for `writer`: lists the ledger's folder (after
    /// `known_checkpoint`'s entry, with `list_with_offset`, when the caller knows one; otherwise whole), reads the
    /// newest entry and, unless it is a checkpoint, the checkpoint it extends and the deltas between. An attempt with
    /// no entry is read for its parts and scalars objects (footers only), which the first entry will list
    /// ([`LedgerState::adopt`]). Nothing is written.
    ///
    /// An error names the object: a hole in the numbering the listing shows, an entry numbered so that no number
    /// follows it, an entry that cannot be read or is not JSON (empty, cut short), of another version, holding
    /// another number than its name, a checkpoint without `prev` or whose `prev` is not before it, a delta whose
    /// `folds` is 0, after it, 256 or more entries before it or not a checkpoint.
    pub async fn open(
        storage: &Storage,
        run_id: &str,
        rank: i32,
        attempt: i64,
        writer: Writer,
        known_checkpoint: Option<u64>,
    ) -> Result<Ledger, Error> {
        let attempt_dir = storage.attempt_dir(run_id, rank, attempt);
        let folder = attempt_dir.clone().join(LEDGER_FOLDER);
        let mut ledger = Ledger {
            storage: storage.clone(),
            attempt_dir,
            folder,
            writer,
            handle: new_store_id()?,
            state: LedgerState::default(),
            window: HashMap::new(),
            since: 0,
            seen: HashSet::new(),
            seen_complete: false,
            findings_since: 0,
            checkpoint_bytes: 0,
            deltas_bytes: 0,
            lost: None,
        };
        let known = known_checkpoint.filter(|n| *n > 0);
        let offset = known.map(|n| ledger.entry_path(n));
        let listed = ledger.storage.list_under(&ledger.folder, offset.as_ref()).await?;
        let mut numbers: Vec<u64> = listed
            .iter()
            .filter_map(|meta| ledger.number_of(&meta.location))
            .chain(known)
            .collect();
        numbers.sort_unstable();
        numbers.dedup();
        let Some(&newest) = numbers.last() else {
            let (adopt, unreadable) = ledger.stored_files().await?;
            ledger.state.adopt = adopt;
            ledger.state.unreadable = unreadable;
            ledger.seen_complete = true;
            return Ok(ledger);
        };
        if newest == u64::MAX {
            return Err(format!(
                "ledger entry {} is numbered {newest}, which leaves no number for the next entry",
                ledger.entry_path(newest)
            )
            .into());
        }
        let first = known.unwrap_or(1);
        // The listing is the numbers from the first (1, or the known checkpoint) to the newest, each once: a number
        // missing is a hole.
        let hole = if numbers[0] != first {
            Some(first)
        } else {
            numbers
                .windows(2)
                .find(|pair| pair[1] != pair[0] + 1)
                .map(|pair| pair[0] + 1)
        };
        if let Some(missing) = hole {
            return Err(format!(
                "ledger entry {} is missing, though a later entry follows it (no entry is ever deleted)",
                ledger.entry_path(missing)
            )
            .into());
        }
        let (last, last_size) = ledger.read_entry(newest).await?;
        let base = match last.kind {
            EntryKind::Checkpoint => newest,
            EntryKind::Delta => last.folds,
        };
        if base == 0 || base > newest {
            return Err(format!(
                "ledger entry {} is a delta that names entry {base} as its checkpoint, which cannot be one",
                ledger.entry_path(newest)
            )
            .into());
        }
        if newest - base >= CHECKPOINT_EVERY {
            return Err(format!(
                "ledger entry {} lies {} entries after its checkpoint {base}, where a checkpoint is written at least \
                 every {CHECKPOINT_EVERY}",
                ledger.entry_path(newest),
                newest - base
            )
            .into());
        }
        let earlier: Vec<(Entry, u64)> = futures::stream::iter(base..newest)
            .map(|n| ledger.read_entry(n))
            .buffered(READ_AT_ONCE)
            .try_collect()
            .await?;
        let mut entries = earlier.into_iter().chain(std::iter::once((last, last_size)));
        let (checkpoint, checkpoint_size) = entries.next().expect("the newest entry at least");
        if checkpoint.kind != EntryKind::Checkpoint {
            return Err(format!(
                "ledger entry {} is named as a checkpoint by a later delta but is a delta",
                ledger.entry_path(base)
            )
            .into());
        }
        ledger.take(checkpoint, checkpoint_size);
        for (entry, size) in entries {
            ledger.take(entry, size);
        }
        // The newest checkpoint is the first: every finding is in the state, and so in `seen`.
        ledger.seen_complete = ledger.state.prev.is_none();
        Ok(ledger)
    }

    /// What the newest entry and the entries it rests on say; its `files` are not every file (see there).
    pub fn state(&self) -> &LedgerState {
        &self.state
    }

    pub fn writer(&self) -> &Writer {
        &self.writer
    }

    /// Every file the ledger lists, once each, in the order they were listed: the checkpoints' files from the first
    /// checkpoint on, found by walking `prev` from the newest, then those of the deltas after the newest. The walk
    /// reads each older checkpoint twice (once to find the chain, once as the stream reaches it), one at a time, and
    /// holds only their numbers and the checkpoint being streamed: about two in 256 entries' bytes. A `prev` that is
    /// missing, names a delta or is not before its checkpoint is an error naming the object, before or during the
    /// stream.
    pub async fn all_files(&self) -> Result<BoxStream<'_, Result<FileEntry, Error>>, Error> {
        let older = self.older_checkpoints().await?;
        let read = futures::stream::iter(older.into_iter().rev())
            .then(move |n| async move {
                let (entry, _) = self.read_entry(n).await?;
                Ok::<_, Error>(futures::stream::iter(entry.files.into_iter().map(Ok)))
            })
            .try_flatten();
        let held = futures::stream::iter(self.state.files.clone().into_iter().map(Ok));
        Ok(read.chain(held).boxed())
    }

    /// The checkpoint `p` that checkpoint `at` names as its previous one, read and checked by the walk itself: `p`
    /// before `at` (so that a walk always ends, even were the check made when an entry is read taken away), and a
    /// checkpoint. An error names the object.
    async fn previous(&self, at: u64, p: u64) -> Result<Entry, Error> {
        // A long walk over a store that answers at once never waits otherwise: it lets the runtime's other tasks
        // (and a caller's timeout) run between checkpoints.
        tokio::task::yield_now().await;
        if p >= at {
            return Err(format!(
                "ledger entry {} names entry {p} as its previous checkpoint, which is not before it",
                self.entry_path(at)
            )
            .into());
        }
        let (entry, _) = self.read_entry(p).await?;
        if entry.kind != EntryKind::Checkpoint {
            return Err(format!(
                "ledger entry {} is named as the previous checkpoint by {} but is a delta",
                self.entry_path(p),
                self.entry_path(at)
            )
            .into());
        }
        Ok(entry)
    }

    /// Reads the findings of the checkpoints before the newest into `seen` (their digests only), so that a finding
    /// recorded before them is not recorded again: once, at the first append that adds findings.
    async fn load_seen(&mut self) -> Result<(), Error> {
        for n in self.older_checkpoints().await? {
            let (entry, _) = self.read_entry(n).await?;
            self.seen.extend(entry.findings.iter().map(digest));
        }
        self.seen_complete = true;
        Ok(())
    }

    /// Every finding the ledger holds, once each, in the order recorded: the older checkpoints' by walking `prev`,
    /// then the state's. Reads each older checkpoint once. Only tests read it.
    #[cfg(test)]
    pub async fn all_findings(&self) -> Result<Vec<Finding>, Error> {
        let mut chain = self.older_checkpoints().await?;
        chain.reverse();
        let mut seen = HashSet::new();
        let mut all = Vec::new();
        for n in chain {
            let (entry, _) = self.read_entry(n).await?;
            for finding in entry.findings {
                if seen.insert(digest(&finding)) {
                    all.push(finding);
                }
            }
        }
        for finding in &self.state.findings {
            if seen.insert(digest(finding)) {
                all.push(finding.clone());
            }
        }
        Ok(all)
    }

    /// The checkpoints before the newest, newest first, by walking `prev`.
    async fn older_checkpoints(&self) -> Result<Vec<u64>, Error> {
        let mut chain = Vec::new();
        let mut at = self.state.checkpoint;
        let mut prev = self.state.prev;
        while let Some(p) = prev {
            let entry = self.previous(at, p).await?;
            chain.push(p);
            at = p;
            prev = entry.prev.flatten();
        }
        Ok(chain)
    }

    /// Appends `additions` as entry `last + 1`, created only if there is none of that number: a delta, or a
    /// checkpoint when one is due (module doc). One object is created per entry written. An entry met under the
    /// number is read: another writer's is [`Appended::LostRace`] (and every later append answers it again without
    /// writing); this writer's own with the same content, the time apart, is `Written` (an earlier put whose reply
    /// was lost); this writer's own with other content is taken as written and the additions go into the next number.
    /// A store error leaves the state as it was, so the same append can be tried again. A newest entry numbered so
    /// that no number follows is an error naming it.
    pub async fn append(&mut self, additions: Additions) -> Result<Appended, Error> {
        let at_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as i64);
        if !additions.findings.is_empty() && !self.seen_complete {
            self.load_seen().await?;
        }
        loop {
            if let Some((n, winner)) = &self.lost {
                return Ok(Appended::LostRace {
                    n: *n,
                    winner: winner.clone(),
                });
            }
            let last = self.state.last;
            let n = last.checked_add(1).ok_or_else(|| {
                format!(
                    "ledger entry {} is numbered {last}, which leaves no number for the next entry",
                    self.entry_path(last)
                )
            })?;
            let (entry, bytes, adds_nothing) = self.make_entry(n, at_ms, &additions)?;
            // Additions that held something, all of it held already: nothing is written (an empty append still writes
            // an entry, as before).
            if adds_nothing && additions != Additions::default() {
                return Ok(Appended::Unchanged { n: last });
            }
            let size = bytes.len() as u64;
            let path = self.entry_path(n);
            if self.storage.create_ledger_entry(&path, Bytes::from(bytes)).await? {
                let kind = entry.kind;
                self.take(entry, size);
                return Ok(Appended::Written { n, kind });
            }
            let (found, found_size) = self.read_entry(n).await?;
            if found.writer != self.stored_writer() {
                self.lost = Some((n, found.writer.writer()));
                continue;
            }
            let same = Entry {
                at_ms: 0,
                ..found.clone()
            } == Entry { at_ms: 0, ..entry };
            let kind = found.kind;
            self.take(found, found_size);
            if same {
                return Ok(Appended::Written { n, kind });
            }
        }
    }

    /// The parts and scalars objects stored in the attempt's folder that no entry lists and that are not waiting to
    /// be listed by the first one ([`LedgerState::adopt`]), in key order, marked adopted: those stored after an entry
    /// with no entry of their own (a crash between the object and its entry). An entry that lists one adopts it.
    ///
    /// Cost: one listing of the attempt's folder with a delimiter (its objects, not the ledger's entries below it), and
    /// nothing more when it holds as many parts and scalars objects as
    /// the totals count and every file the state holds is among them. That rests on each file being listed once
    /// (module doc) and every listed file being stored, which the order of writes gives (an object before its entry,
    /// and nothing deletes either). Otherwise the objects the state's files do not name
    /// are looked for in the older checkpoints, walking `prev` until all are found or the chain ends (at worst every
    /// checkpoint read once), and each orphan's footer is read.
    pub async fn orphans(&self) -> Result<Vec<FileEntry>, Error> {
        Ok(self.orphans_and_unreadable().await?.0)
    }

    /// [`Ledger::orphans`], and the names of the unlisted objects that could not be read (fetched, but not readable:
    /// [`is_unreadable`]), passed over rather than failing (lane S2, Dec 5, 2026); a failure to fetch is still an error.
    pub async fn orphans_and_unreadable(&self) -> Result<(Vec<FileEntry>, Vec<String>), Error> {
        let listed = self.storage.list_folder(&self.attempt_dir).await?;
        let stored: Vec<&ObjectMeta> = listed
            .iter()
            .filter(|meta| self.stored_name(&meta.location).is_some())
            .collect();
        let names: HashSet<&str> = stored
            .iter()
            .filter_map(|meta| self.stored_name(&meta.location))
            .collect();
        if stored.len() as u64 == self.state.totals.files() + self.state.adopt.len() as u64
            && self.window.len() == self.state.files.len()
            && self.window.keys().all(|key| names.contains(key.as_str()))
        {
            return Ok((Vec::new(), Vec::new()));
        }
        let adopt: HashSet<&str> = self.state.adopt.iter().map(|file| file.key.as_str()).collect();
        let mut unlisted: BTreeMap<String, &ObjectMeta> = stored
            .into_iter()
            .filter_map(|meta| {
                let name = self.stored_name(&meta.location)?;
                (!self.window.contains_key(name) && !adopt.contains(name)).then(|| (name.to_string(), meta))
            })
            .collect();
        if !unlisted.is_empty() {
            let mut at = self.state.checkpoint;
            let mut prev = self.state.prev;
            while let Some(p) = prev {
                if unlisted.is_empty() {
                    break;
                }
                let entry = self.previous(at, p).await?;
                for file in &entry.files {
                    unlisted.remove(&file.key);
                }
                at = p;
                prev = entry.prev.flatten();
            }
        }
        let mut orphans = Vec::new();
        let mut unreadable = Vec::new();
        for (name, meta) in unlisted {
            match self.describe(meta).await {
                Ok(file) => orphans.push(file),
                Err(error) if is_unreadable(&meta.location, error.as_ref()) => unreadable.push(name),
                Err(error) => return Err(error),
            }
        }
        Ok((orphans, unreadable))
    }

    /// The entry `n`, as it would be written now: a delta of what the additions add, or a checkpoint when one is due.
    fn make_entry(&self, n: u64, at_ms: i64, additions: &Additions) -> Result<(Entry, Vec<u8>, bool), Error> {
        let mut receipts = additions.receipts.clone();
        receipts.retain(|_, ranges| !ranges.is_empty());
        for ranges in receipts.values_mut() {
            join(ranges);
        }
        let mut unplaced = additions.unplaced.clone();
        join(&mut unplaced);
        // Line receipts: those this entry adds, none the state holds or a range of the state or of this entry covers.
        let mut receipt_lines = additions.receipt_lines.clone();
        for (source, lines) in receipt_lines.iter_mut() {
            settle_lines(lines, receipts.get(source));
            settle_lines(lines, self.state.receipts.get(source));
            if let Some(held) = self.state.receipt_lines.get(source) {
                lines.retain(|line| held.binary_search(line).is_err());
            }
        }
        receipt_lines.retain(|_, lines| !lines.is_empty());
        // A key the window holds, or one these additions hold already, is dropped when its facts are the same and
        // refused when they are not.
        let mut files: Vec<FileEntry> = Vec::new();
        for file in &additions.files {
            let held = match self.window.get(&file.key) {
                Some(&at) => Some(&self.state.files[at]),
                None => files.iter().find(|held| held.key == file.key),
            };
            match held {
                None => files.push(file.clone()),
                Some(held) if held == file => {}
                Some(held) => {
                    return Err(format!(
                        "the file {} is already listed by the ledger of {} with other facts ({held:?}, not {file:?}); \
                         nothing is written",
                        file.key, self.attempt_dir
                    )
                    .into())
                }
            }
        }
        let mut new_findings: HashSet<[u8; 16]> = HashSet::new();
        let findings: Vec<Finding> = additions
            .findings
            .iter()
            .filter(|finding| {
                let digest = digest(finding);
                !self.seen.contains(&digest) && new_findings.insert(digest)
            })
            .cloned()
            .collect();
        // Member line counts: those this entry adds, none the state holds or a range covers.
        let mut member_lines = additions.member_lines.clone();
        for (source, members) in member_lines.iter_mut() {
            settle_lines(members, receipts.get(source));
            settle_lines(members, self.state.receipts.get(source));
            if let Some(held) = self.state.member_lines.get(source) {
                members.retain(|member| !held.iter().any(|known| known[0] == member[0] && known[1] == member[1]));
            }
        }
        member_lines.retain(|_, members| !members.is_empty());
        let delta = Entry {
            ledger: LEDGER_VERSION,
            n,
            kind: EntryKind::Delta,
            folds: self.state.checkpoint,
            prev: None,
            writer: self.stored_writer(),
            at_ms,
            totals: None,
            files,
            receipts,
            receipt_lines,
            member_lines,
            unplaced,
            findings,
        };
        let delta_bytes = serde_json::to_vec(&delta)?;
        let adds_nothing = delta.files.is_empty()
            && delta.receipts.is_empty()
            && delta.receipt_lines.is_empty()
            && delta.member_lines.is_empty()
            && delta.unplaced.is_empty()
            && delta.findings.is_empty();
        let due = self.state.checkpoint == 0
            || !self.state.adopt.is_empty()
            || n - self.state.checkpoint >= CHECKPOINT_EVERY
            || self.deltas_bytes + delta_bytes.len() as u64 > self.checkpoint_bytes.max(DELTAS_FLOOR_BYTES);
        if !due {
            return Ok((delta, delta_bytes, adds_nothing));
        }
        // The files since the previous checkpoint: those taken from the store first, then the deltas' since the newest
        // checkpoint, then this entry's.
        let mut totals = self.state.totals;
        let mut taken: HashSet<&str> = HashSet::new();
        let mut files: Vec<FileEntry> = Vec::new();
        for file in &self.state.adopt {
            if taken.insert(file.key.as_str()) {
                totals.add(file);
                files.push(file.clone());
            }
        }
        for file in &self.state.files[self.since..] {
            if taken.insert(file.key.as_str()) {
                files.push(file.clone());
            }
        }
        for file in &delta.files {
            if taken.insert(file.key.as_str()) {
                totals.add(file);
                files.push(file.clone());
            }
        }
        let mut receipts = self.state.receipts.clone();
        for (source, ranges) in &delta.receipts {
            let held = receipts.entry(source.clone()).or_default();
            held.extend_from_slice(ranges);
            join(held);
        }
        let mut receipt_lines = self.state.receipt_lines.clone();
        for (source, lines) in &delta.receipt_lines {
            receipt_lines
                .entry(source.clone())
                .or_default()
                .extend_from_slice(lines);
        }
        settle_all_lines(&mut receipt_lines, &receipts);
        let mut unplaced = self.state.unplaced.clone();
        unplaced.extend_from_slice(&delta.unplaced);
        join(&mut unplaced);
        let mut member_lines = self.state.member_lines.clone();
        for (source, members) in &delta.member_lines {
            member_lines
                .entry(source.clone())
                .or_default()
                .extend_from_slice(members);
        }
        settle_all_lines(&mut member_lines, &receipts);
        // The findings since the previous checkpoint: the deltas' since the newest checkpoint, then this entry's; the
        // older ones are read by walking `prev` (`all_findings`), and the totals count them all.
        let mut findings = self.state.findings[self.findings_since.min(self.state.findings.len())..].to_vec();
        findings.extend_from_slice(&delta.findings);
        for finding in &delta.findings {
            totals.findings.add(finding.kind);
        }
        let checkpoint = Entry {
            kind: EntryKind::Checkpoint,
            folds: n - 1,
            prev: Some((self.state.checkpoint > 0).then_some(self.state.checkpoint)),
            totals: Some(totals),
            files,
            receipts,
            receipt_lines,
            member_lines,
            unplaced,
            findings,
            ..delta
        };
        let bytes = serde_json::to_vec(&checkpoint)?;
        Ok((checkpoint, bytes, adds_nothing))
    }

    /// Takes a written or read entry of `size` bytes into the state.
    fn take(&mut self, entry: Entry, size: u64) {
        match entry.kind {
            EntryKind::Checkpoint => {
                self.state.totals = entry.totals.unwrap_or_default();
                self.state.receipts = entry.receipts;
                self.state.receipt_lines = entry.receipt_lines;
                self.state.member_lines = entry.member_lines;
                self.state.unplaced = entry.unplaced;
                self.seen.extend(entry.findings.iter().map(digest));
                self.state.findings = entry.findings;
                self.findings_since = self.state.findings.len();
                self.window = HashMap::new();
                for (at, file) in entry.files.iter().enumerate() {
                    self.window.entry(file.key.clone()).or_insert(at);
                }
                self.state.files = entry.files;
                self.since = self.state.files.len();
                self.state.adopt.clear();
                self.state.checkpoint = entry.n;
                self.state.prev = entry.prev.flatten();
                self.checkpoint_bytes = size;
                self.deltas_bytes = 0;
            }
            EntryKind::Delta => {
                for file in entry.files {
                    if !self.window.contains_key(&file.key) {
                        self.window.insert(file.key.clone(), self.state.files.len());
                        self.state.totals.add(&file);
                        self.state.files.push(file);
                    }
                }
                let lines_or_ranges = !entry.receipt_lines.is_empty() || !entry.receipts.is_empty();
                for (source, ranges) in entry.receipts {
                    let held = self.state.receipts.entry(source).or_default();
                    held.extend_from_slice(&ranges);
                    join(held);
                }
                for (source, lines) in entry.receipt_lines {
                    self.state.receipt_lines.entry(source).or_default().extend(lines);
                }
                for (source, members) in entry.member_lines {
                    self.state.member_lines.entry(source).or_default().extend(members);
                }
                if lines_or_ranges && !self.state.receipt_lines.is_empty() {
                    settle_all_lines(&mut self.state.receipt_lines, &self.state.receipts);
                }
                if !self.state.member_lines.is_empty() {
                    settle_all_lines(&mut self.state.member_lines, &self.state.receipts);
                }
                if !entry.unplaced.is_empty() {
                    self.state.unplaced.extend_from_slice(&entry.unplaced);
                    join(&mut self.state.unplaced);
                }
                for finding in entry.findings {
                    if self.seen.insert(digest(&finding)) {
                        self.state.totals.findings.add(finding.kind);
                        self.state.findings.push(finding);
                    }
                }
                self.deltas_bytes += size;
            }
        }
        self.state.last = entry.n;
        self.state.last_writer = Some(entry.writer.writer());
    }

    /// This handle's writer as an entry stores it.
    fn stored_writer(&self) -> StoredWriter {
        StoredWriter {
            server: self.writer.server.clone(),
            store_id: self.writer.store_id.clone(),
            handle: Some(self.handle.clone()),
        }
    }

    fn entry_path(&self, n: u64) -> Path {
        self.folder.clone().join(entry_name(n).as_str())
    }

    /// The entry number of an object directly in the ledger's folder.
    fn number_of(&self, location: &Path) -> Option<u64> {
        let name = location.filename()?;
        (self.folder.clone().join(name) == *location)
            .then(|| entry_number(name))
            .flatten()
    }

    /// The name of a part or scalars object directly in the attempt's folder.
    fn stored_name<'p>(&self, location: &'p Path) -> Option<&'p str> {
        let name = location.filename()?;
        let direct = self.attempt_dir.clone().join(name) == *location;
        (direct && (is_part(location) || is_scalars(location))).then_some(name)
    }

    /// Entry `n` and its size in bytes, checked: JSON of this version, the number of its name, and for a checkpoint a
    /// `prev` before it.
    async fn read_entry(&self, n: u64) -> Result<(Entry, u64), Error> {
        let path = self.entry_path(n);
        let said = |error: &dyn std::fmt::Display| format!("ledger entry {path} cannot be read: {error}");
        let Some(bytes) = self.storage.read_object(&path).await.map_err(|error| said(&error))? else {
            return Err(format!(
                "ledger entry {path} is missing, though a later entry needs it (no entry is ever deleted)"
            )
            .into());
        };
        let version: Version = serde_json::from_slice(&bytes).map_err(|error| said(&error))?;
        if version.ledger != LEDGER_VERSION {
            return Err(format!(
                "ledger entry {path} is of version {}, which this server does not read (it reads {LEDGER_VERSION})",
                version.ledger
            )
            .into());
        }
        let entry: Entry = serde_json::from_slice(&bytes).map_err(|error| said(&error))?;
        if entry.n != n {
            return Err(format!("ledger entry {path} holds the number {}", entry.n).into());
        }
        if entry.kind == EntryKind::Checkpoint {
            match entry.prev {
                None => {
                    return Err(format!(
                        "ledger entry {path} is a checkpoint without prev, which only builds before Dec 5, 2026 wrote; \
                         this server reads a ledger begun after that"
                    )
                    .into())
                }
                Some(Some(prev)) if prev >= n => {
                    return Err(format!(
                        "ledger entry {path} names entry {prev} as its previous checkpoint, which is not before it"
                    )
                    .into())
                }
                Some(_) => {}
            }
            if entry.totals.is_none() {
                return Err(format!("ledger entry {path} is a checkpoint without totals").into());
            }
        }
        Ok((entry, bytes.len() as u64))
    }

    /// Every part and scalars object in the attempt's folder, described and marked adopted, in key order.
    async fn stored_files(&self) -> Result<(Vec<FileEntry>, Vec<String>), Error> {
        let listed = self.storage.list_folder(&self.attempt_dir).await?;
        let mut files = Vec::new();
        let mut unreadable = Vec::new();
        for meta in &listed {
            if let Some(name) = self.stored_name(&meta.location) {
                match self.describe(meta).await {
                    Ok(file) => files.push(file),
                    Err(error) if is_unreadable(&meta.location, error.as_ref()) => unreadable.push(name.to_string()),
                    Err(error) => return Err(error),
                }
            }
        }
        files.sort_by(|a, b| a.key.cmp(&b.key));
        unreadable.sort();
        Ok((files, unreadable))
    }

    /// A stored part or scalars object as an entry lists it when it is taken from the store (`adopted`): its rows
    /// and whether it has `record_sha256` from its footer, its first and last key from its name (or, for a name that
    /// gives none, from its key column).
    async fn describe(&self, meta: &ObjectMeta) -> Result<FileEntry, Error> {
        let location = &meta.location;
        let key = location.filename().unwrap_or_default().to_string();
        let (kind, named) = if is_part(location) {
            (FileKind::Part, name_steps(location))
        } else {
            (FileKind::Scalars, name_seqs(location))
        };
        let (store, _) = self.storage.object_store();
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(FooterSuffixFetch {
                store: store.as_ref(),
                path: location,
                size: meta.size,
            })
            .await
            .map_err(|error| format!("{location} cannot be read for the ledger: {error}"))?;
        let rows = metadata.file_metadata().num_rows().max(0) as u64;
        let hashed = leaf_index(metadata.file_metadata().schema_descr(), RECORD_SHA256).is_some();
        let (first, last) = match named {
            Some(range) => range,
            None => {
                let proofs = self.storage.part_proofs(location).await?;
                let keys = proofs.rows.iter().filter_map(|row| row.key);
                let (low, high) = keys.fold((i64::MAX, i64::MIN), |(low, high), key| (low.min(key), high.max(key)));
                if low > high {
                    return Err(format!("{location} has no key to list it by").into());
                }
                (low, high)
            }
        };
        Ok(FileEntry {
            key,
            kind,
            first,
            last,
            rows,
            bytes: meta.size,
            hashed,
            adopted: true,
        })
    }
}
