//! The ledger: for each run, rank and attempt, the numbered record in the store of the files committed, the
//! source ranges received and the findings (conflicts, gaps, late rows), as point 5 of the wave-1 contract (Dec 4,
//! 2026) sets it out. "Manifest" already means `run.json`, hence the name.
//!
//! **Objects.** `runs/<run>/rank=<r>/attempt=<a>/ledger/<n:020>.json`, `n` from 1, each created once
//! (`PutMode::Create`) and never rewritten or deleted: zero-padded so that a listing's order is the entries' order,
//! as influxdb3's catalog log names its files. One entry:
//!
//! ```json
//! {"ledger":1,"n":7,"kind":"delta","folds":1,"writer":{"server":"<32 hex>","store_id":"<32 hex>"},"at_ms":0,
//!  "files":[{"key":"part-00000000-00000049.parquet","kind":"part","first":0,"last":49,"rows":50,"bytes":9000,"hashed":true}],
//!  "receipts":{"<source_id>":[[0,4096]]},"unplaced":[[0,512]],
//!  "findings":[{"kind":"conflict","source_id":"...","place":[0,80,0],"attempt":1,"step":3,
//!               "sent_sha256":"...","stored_sha256":"...","file":"part-00000000-00000049.parquet"}]}
//! ```
//!
//! A **delta** holds only what it adds; a **checkpoint** holds the whole state as of itself, its receipt ranges and
//! unplaced ranges joined where they adjoin or overlap. A file's `key` is its name within the attempt's folder.
//! `folds`: for a checkpoint, the highest entry it folds in (`n - 1`; it also holds what it adds itself); for a
//! delta, the checkpoint it extends, so that a reader of the newest entry knows which one to read without walking
//! back (an addition to the contract's entry, which named `folds` without saying what a delta holds in it).
//!
//! **Bounded reads.** Entry 1 is always a checkpoint. An append is written as a checkpoint when 256 entries
//! ([`CHECKPOINT_EVERY`]) would otherwise lie between the newest and its checkpoint, or when the deltas since the
//! checkpoint, this one included, would hold more bytes than the checkpoint itself. [`Ledger::open`] lists the
//! folder (from a checkpoint the caller knows, with `list_with_offset`, or whole) and reads the newest entry, then
//! its checkpoint and the deltas between: at most 256 objects and at most twice the checkpoint's bytes. The listing
//! itself still names every entry (no entry is deleted in wave 1).
//!
//! **Writers.** Each entry names its writer: a 128-bit token drawn once per process and the store's ID. When the
//! create of entry `n` meets an existing one, entry `n` is read: another writer's is a lost race
//! ([`Appended::LostRace`]), after which this handle publishes nothing more for the attempt; this writer's own is an
//! earlier put whose reply was lost, success when it holds the same content (the time apart), and otherwise taken as
//! written, with the new additions going into the next entry.
//!
//! **A store from before the ledger.** An attempt with parts or scalars objects and no entry opens with those objects
//! in [`LedgerState::adopt`]; the first entry written is a checkpoint that lists them (`hashed` where the object has
//! the `record_sha256` column), with no receipt for them, so nothing stored before the change is lost or called a gap.
//! A part stored after the last entry and in no entry (a crash between the two) is listed by [`Ledger::orphans`].

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, OnceLock};

use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload};
use parquet::file::metadata::ParquetMetaDataReader;
use serde::{Deserialize, Serialize};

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

/// How many entries [`Ledger::open`] reads at once.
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

/// The totals of one family of files: how many, their rows and bytes, and the lowest first and highest last key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KindTotals {
    pub files: u64,
    pub rows: u64,
    pub bytes: u64,
    pub first: Option<i64>,
    pub last: Option<i64>,
}

/// The totals of every file listed, by family: what a checkpoint holds in place of the whole file list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Totals {
    pub part: KindTotals,
    pub scalars: KindTotals,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FindingKind {
    Conflict,
    Gap,
    Late,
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
}

/// What one append adds: files committed, receipts (source ranges `[start, end)` by source ID), unplaced ranges (an
/// old sender's byte ranges, with no source ID) and findings. Adding what the state already holds changes nothing:
/// a file of a key already listed is kept as first listed, a range is joined, a finding already held is not held
/// twice.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Additions {
    pub files: Vec<FileEntry>,
    pub receipts: BTreeMap<String, Vec<[i64; 2]>>,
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
}

/// The state of an attempt's ledger as of its newest entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LedgerState {
    /// The files committed, in the order they were listed.
    pub files: Vec<FileEntry>,
    /// The totals of every file listed.
    pub totals: Totals,
    /// The newest checkpoint's previous checkpoint; none for the first.
    pub prev: Option<u64>,
    /// Receipts by source ID, each a sorted list of joined `[start, end)` ranges.
    pub receipts: BTreeMap<String, Vec<[i64; 2]>>,
    pub unplaced: Vec<[i64; 2]>,
    /// The findings, in the order they were added.
    pub findings: Vec<Finding>,
    /// The newest entry's number; 0 when there is none.
    pub last: u64,
    /// The newest entry's writer.
    pub last_writer: Option<Writer>,
    /// The number of the newest checkpoint; 0 when there is none. A caller can keep it to open later with
    /// `known_checkpoint`.
    pub checkpoint: u64,
    /// The parts and scalars objects of an attempt that has no entry (a store from before the ledger), in key order:
    /// the first entry, a checkpoint, lists them. Empty once an entry exists.
    pub adopt: Vec<FileEntry>,
}

/// One entry as stored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Entry {
    ledger: u32,
    n: u64,
    kind: EntryKind,
    folds: u64,
    writer: Writer,
    at_ms: i64,
    #[serde(default)]
    files: Vec<FileEntry>,
    #[serde(default)]
    receipts: BTreeMap<String, Vec<[i64; 2]>>,
    #[serde(default)]
    unplaced: Vec<[i64; 2]>,
    #[serde(default)]
    findings: Vec<Finding>,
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

impl LedgerState {
    /// Adds files, ranges and findings; `seen` is the set of findings held.
    fn add(
        &mut self,
        seen: &mut HashSet<Finding>,
        files: &[FileEntry],
        receipts: &BTreeMap<String, Vec<[i64; 2]>>,
        unplaced: &[[i64; 2]],
        findings: &[Finding],
    ) {
        for file in files {
            if !self.files.iter().any(|held| held.key == file.key) {
                self.files.push(file.clone());
            }
        }
        for (source, ranges) in receipts {
            let held = self.receipts.entry(source.clone()).or_default();
            held.extend_from_slice(ranges);
            join(held);
        }
        if !unplaced.is_empty() {
            self.unplaced.extend_from_slice(unplaced);
            join(&mut self.unplaced);
        }
        for finding in findings {
            if seen.insert(finding.clone()) {
                self.findings.push(finding.clone());
            }
        }
    }

    /// The state replaced by a checkpoint's.
    fn replace_with(&mut self, seen: &mut HashSet<Finding>, checkpoint: &Entry) {
        self.files.clear();
        self.receipts.clear();
        self.unplaced.clear();
        self.findings.clear();
        self.adopt.clear();
        seen.clear();
        self.add(
            seen,
            &checkpoint.files,
            &checkpoint.receipts,
            &checkpoint.unplaced,
            &checkpoint.findings,
        );
        self.checkpoint = checkpoint.n;
    }
}

/// One attempt's ledger, opened by one writer.
pub struct Ledger {
    store: Arc<dyn ObjectStore>,
    storage: Storage,
    attempt_dir: Path,
    folder: Path,
    writer: Writer,
    state: LedgerState,
    seen: HashSet<Finding>,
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
    /// ([`LedgerState::adopt`]). Nothing is written. An entry that cannot be read, is of another version, is missing
    /// between a checkpoint and the newest, or does not hold the number of its name is an error naming the object.
    pub async fn open(
        storage: &Storage,
        run_id: &str,
        rank: i32,
        attempt: i64,
        writer: Writer,
        known_checkpoint: Option<u64>,
    ) -> Result<Ledger, Error> {
        let (store, _) = storage.object_store();
        let attempt_dir = storage.attempt_dir(run_id, rank, attempt);
        let folder = attempt_dir.clone().join(LEDGER_FOLDER);
        let mut ledger = Ledger {
            store,
            storage: storage.clone(),
            attempt_dir,
            folder,
            writer,
            state: LedgerState::default(),
            seen: HashSet::new(),
            checkpoint_bytes: 0,
            deltas_bytes: 0,
            lost: None,
        };
        let known = known_checkpoint.filter(|n| *n > 0);
        let listed: Vec<ObjectMeta> = match known {
            Some(n) => {
                let offset = ledger.entry_path(n);
                ledger
                    .store
                    .list_with_offset(Some(&ledger.folder), &offset)
                    .try_collect()
                    .await?
            }
            None => ledger.store.list(Some(&ledger.folder)).try_collect().await?,
        };
        let newest = listed
            .iter()
            .filter_map(|meta| ledger.number_of(&meta.location))
            .chain(known)
            .max();
        let Some(newest) = newest else {
            ledger.state.adopt = ledger.stored_files().await?;
            return Ok(ledger);
        };
        let (last, last_size) = ledger.read_entry(newest).await?;
        let base = match last.kind {
            EntryKind::Checkpoint => newest,
            EntryKind::Delta => last.folds,
        };
        if base == 0 || base > newest || newest - base >= CHECKPOINT_EVERY {
            return Err(format!(
                "ledger entry {} is a delta that names entry {base} as its checkpoint, which cannot be one",
                ledger.entry_path(newest)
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
        Ok(ledger)
    }

    pub fn state(&self) -> &LedgerState {
        &self.state
    }

    /// Every file the ledger lists, once each, in the order they were listed. Not built yet.
    pub async fn all_files(&self) -> Result<futures::stream::BoxStream<'_, Result<FileEntry, Error>>, Error> {
        Err("all_files is not built yet".into())
    }

    pub fn writer(&self) -> &Writer {
        &self.writer
    }

    /// Appends `additions` as entry `last + 1`, created only if there is none of that number: a delta, or a
    /// checkpoint when one is due (module doc) or when the attempt's first entry lists the objects of a store from
    /// before the ledger. One object is created per entry written. An entry met under the number is read: another
    /// writer's is [`Appended::LostRace`] (and every later append answers it again without writing); this writer's
    /// own with the same content, the time apart, is `Written` (an earlier put whose reply was lost); this writer's
    /// own with other content is taken as written and the additions go into the next number. A store error leaves
    /// the state as it was, so the same append can be tried again.
    pub async fn append(&mut self, additions: Additions) -> Result<Appended, Error> {
        let at_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as i64);
        loop {
            if let Some((n, winner)) = &self.lost {
                return Ok(Appended::LostRace {
                    n: *n,
                    winner: winner.clone(),
                });
            }
            let n = self.state.last + 1;
            let (entry, bytes) = self.make_entry(n, at_ms, &additions)?;
            let size = bytes.len() as u64;
            let create = PutOptions {
                mode: PutMode::Create,
                ..PutOptions::default()
            };
            match self
                .store
                .put_opts(&self.entry_path(n), PutPayload::from(bytes), create)
                .await
            {
                Ok(_) => {
                    let kind = entry.kind;
                    self.take(entry, size);
                    return Ok(Appended::Written { n, kind });
                }
                Err(object_store::Error::AlreadyExists { .. }) => {
                    let (found, found_size) = self.read_entry(n).await?;
                    if found.writer != self.writer {
                        self.lost = Some((n, found.writer));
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
                Err(error) => return Err(error.into()),
            }
        }
    }

    /// The parts and scalars objects stored in the attempt's folder that no entry lists and that are not waiting to
    /// be listed by the first one ([`LedgerState::adopt`]), in key order: those stored after the newest entry with
    /// no entry of their own (a crash between the object and its entry). Each is described from its name and footer,
    /// as an entry would list it; an entry that lists it adopts it. One listing of the folder and one footer read
    /// per orphan.
    pub async fn orphans(&self) -> Result<Vec<FileEntry>, Error> {
        let listed: Vec<ObjectMeta> = self.store.list(Some(&self.attempt_dir)).try_collect().await?;
        let mut orphans = Vec::new();
        for meta in listed {
            let Some(name) = self.stored_name(&meta.location) else {
                continue;
            };
            if self.state.files.iter().any(|file| file.key == name)
                || self.state.adopt.iter().any(|file| file.key == name)
            {
                continue;
            }
            orphans.push(self.describe(&meta).await?);
        }
        orphans.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(orphans)
    }

    /// The entry `n`, as it would be written now: a delta of what the additions add to the state, or a checkpoint of
    /// the state with them, when one is due.
    fn make_entry(&self, n: u64, at_ms: i64, additions: &Additions) -> Result<(Entry, Vec<u8>), Error> {
        let mut receipts = additions.receipts.clone();
        receipts.retain(|_, ranges| !ranges.is_empty());
        for ranges in receipts.values_mut() {
            join(ranges);
        }
        let mut unplaced = additions.unplaced.clone();
        join(&mut unplaced);
        let mut files: Vec<FileEntry> = Vec::new();
        for file in &additions.files {
            if !self.state.files.iter().any(|held| held.key == file.key)
                && !files.iter().any(|held| held.key == file.key)
            {
                files.push(file.clone());
            }
        }
        let mut new_findings = HashSet::new();
        let findings: Vec<Finding> = additions
            .findings
            .iter()
            .filter(|finding| !self.seen.contains(*finding) && new_findings.insert((*finding).clone()))
            .cloned()
            .collect();
        let delta = Entry {
            ledger: LEDGER_VERSION,
            n,
            kind: EntryKind::Delta,
            folds: self.state.checkpoint,
            writer: self.writer.clone(),
            at_ms,
            files,
            receipts,
            unplaced,
            findings,
        };
        let delta_bytes = serde_json::to_vec(&delta)?;
        let due = self.state.checkpoint == 0
            || !self.state.adopt.is_empty()
            || n - self.state.checkpoint >= CHECKPOINT_EVERY
            || self.deltas_bytes + delta_bytes.len() as u64 > self.checkpoint_bytes;
        if !due {
            return Ok((delta, delta_bytes));
        }
        let mut whole = self.state.clone();
        let mut seen = self.seen.clone();
        let adopt = std::mem::take(&mut whole.adopt);
        whole.add(&mut seen, &adopt, &BTreeMap::new(), &[], &[]);
        whole.add(
            &mut seen,
            &delta.files,
            &delta.receipts,
            &delta.unplaced,
            &delta.findings,
        );
        let checkpoint = Entry {
            kind: EntryKind::Checkpoint,
            folds: n - 1,
            files: whole.files,
            receipts: whole.receipts,
            unplaced: whole.unplaced,
            findings: whole.findings,
            ..delta
        };
        let bytes = serde_json::to_vec(&checkpoint)?;
        Ok((checkpoint, bytes))
    }

    /// Takes a written or read entry of `size` bytes into the state.
    fn take(&mut self, entry: Entry, size: u64) {
        match entry.kind {
            EntryKind::Checkpoint => {
                self.state.replace_with(&mut self.seen, &entry);
                self.checkpoint_bytes = size;
                self.deltas_bytes = 0;
            }
            EntryKind::Delta => {
                self.state.add(
                    &mut self.seen,
                    &entry.files,
                    &entry.receipts,
                    &entry.unplaced,
                    &entry.findings,
                );
                self.deltas_bytes += size;
            }
        }
        self.state.last = entry.n;
        self.state.last_writer = Some(entry.writer);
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

    /// Entry `n` and its size in bytes.
    async fn read_entry(&self, n: u64) -> Result<(Entry, u64), Error> {
        let path = self.entry_path(n);
        let said = |error: &dyn std::fmt::Display| format!("ledger entry {path} cannot be read: {error}");
        let bytes = match self.store.get(&path).await {
            Ok(got) => got.bytes().await.map_err(|error| said(&error))?,
            Err(object_store::Error::NotFound { .. }) => {
                return Err(format!(
                    "ledger entry {path} is missing, though a later entry needs it (no entry is ever deleted)"
                )
                .into())
            }
            Err(error) => return Err(said(&error).into()),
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
        Ok((entry, bytes.len() as u64))
    }

    /// Every part and scalars object in the attempt's folder, described, in key order.
    async fn stored_files(&self) -> Result<Vec<FileEntry>, Error> {
        let listed: Vec<ObjectMeta> = self.store.list(Some(&self.attempt_dir)).try_collect().await?;
        let mut files = Vec::new();
        for meta in listed {
            if self.stored_name(&meta.location).is_some() {
                files.push(self.describe(&meta).await?);
            }
        }
        files.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(files)
    }

    /// A stored part or scalars object as an entry lists it: its rows and whether it has `record_sha256` from its
    /// footer, its first and last key from its name (or, for a name that gives none, from its key column).
    async fn describe(&self, meta: &ObjectMeta) -> Result<FileEntry, Error> {
        let location = &meta.location;
        let key = location.filename().unwrap_or_default().to_string();
        let (kind, named) = if is_part(location) {
            (FileKind::Part, name_steps(location))
        } else {
            (FileKind::Scalars, name_seqs(location))
        };
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(FooterSuffixFetch {
                store: self.store.as_ref(),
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
            adopted: false,
        })
    }
}
