//! The proof on ingest's drop path (lane S2 of wave 1, Dec 2026; the pure rules are `proof.rs`'s, the ledger
//! `ledger.rs`'s): what a rank's buffer keeps of it, the verdict on every row at or below its watermark, and the
//! ledger's append before an acknowledgement.
//!
//! - **Kept rows** (above the watermark) wait in the buffer with their receipts ([`Buffered`]): a plain line's place
//!   as a `[start, end)` range, joined with the next where they meet, and a gzip member's line as `[start, end, line]`.
//!   They are counted `stored`, and their receipts become the attempt's, only once their part or scalars object is
//!   created (`New`, or `Same`: an earlier put of the same rows). A create that meets other rows under the name
//!   (`Differs`) judges each row against the object found there: the same hash and place (or the same row), replayed;
//!   another, a conflict; a key the object does not hold, late (not stored). A batch of metadata version 1 or 2 has no
//!   places: its `[start, end)` is kept as unplaced.
//! - **Rows at or below the watermark** are judged on their key: first against the buffer (rows not stored yet),
//!   then against the attempt's stored objects, found by the ranges their names give (the attempt's folder is
//!   listed once, at the first need, and every object a create meets is added to that list), each read for its key,
//!   hash and place columns alone (`Storage::part_proofs`). A row whose stored twin or itself has no hash is compared
//!   row by row (`proof::compare_rows`); rows of two layouts are `unproven`. A row judged against the buffer is held
//!   with the buffered rows and settled with them when their object is created: as judged for `New` and `Same`,
//!   against the object found for `Differs`. Conflicts, gaps, late and unproven rows are findings; so is a row of a
//!   version 3 batch that cannot be stored (`dropped`, with the key it lacked).
//! - **The ledger** of each attempt is opened at the attempt's first use (`Ledger::open`, one handle per attempt in
//!   the rank's buffer, behind its lock, never opened again after a lost race), and `orphans`, whose files the next
//!   entry lists. A flush appends, per attempt, the files it created (`New` only, and a `Same` that no entry lists, by
//!   `orphans`), the receipts, the unplaced ranges and the findings, and only then acknowledges. Nothing new to record
//!   writes no entry.
//! - **The counts** of an acknowledgement are of the batches its offset covers: each batch counts under its own
//!   number while `accept` takes it, and its counts join the acknowledgement's only once it is taken whole; a batch
//!   that fails partway has its counts, and its replays held with the buffer, dropped (its rows already kept stay,
//!   uncounted, and the batch sent again judges them against the buffer).
//!
//! **What a rank holds in memory for the proof**, beside its buffered rows: per attempt seen, its ledger's state (the
//! files of at most 256 entries, the receipts, unplaced ranges and findings whole) and the names and ranges of the
//! attempt's objects once listed; the proofs of at most two stored objects read (key, hash and place: 96 bytes a row by `size_of` on an Apple M1
//! Pro, Dec 2026, and about 24 more in its index by key: about 60 KB for a part of 500 rows, an estimate; held in
//! `Proofs::recent` across attempts); the decoded rows of one
//! object, only while one batch's row comparisons run (`Ingest::judge`), released at its end; per row replayed
//! against the buffer, its key, hashes and place, and, only when the row sent has no hash, the row itself (one row
//! of its batch, which keeps that batch's message in memory until the flush).
//!
//! Cost: a batch of new rows above the watermark reads nothing more from the store than before; it costs the
//! tiling check (one sort of its units) and one walk of its kept rows' places to make their receipts. Only a row at
//! or below the watermark makes a lookup, and only one not in the buffer or the two objects held makes a read.
//!
//! Limits: an object held in memory is not read again, so a part deleted from under a running server is still taken
//! as stored until a restart, or until two other objects have been read since. A receipt holds only places of rows
//! stored or replayed, so a skipped line between two rows of a plain file starts a new range: a source's receipts
//! grow with the number of its skipped lines, which nothing joins. On the Flight route `replayed` proves that the
//! sender claims the same line as stored, not that the row sent equals the row stored (`proof::Verdict`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use arrow::array::{Array, Int64Array};
use arrow::record_batch::RecordBatch;
use object_store::path::Path;
use tonic::Status;

use super::{BatchMetadata, Ingest, Key, RankBuffer, Refused};
use crate::ledger::{Additions, Appended, FileEntry, FileKind, Finding, FindingKind, Ledger, Writer};
use crate::proof::{self, Compared, Place, Verdict, Verdicts};
use crate::storage::{name_seqs, name_steps, Created, ObjectFamily, Outcome, PartProofs};

/// What a batch's metadata says of its proof (`batch_proof`).
#[derive(Clone, Debug, Default)]
pub(super) struct BatchProof {
    /// Metadata version 3: the rows carry their hash and place.
    pub(super) proved: bool,
    pub(super) source_id: Option<Arc<str>>,
    /// `[start, end)` of the batch in its source: `start_byte_offset` as the metadata gives it, or the end of the
    /// last batch the stream sent (a version 1 or 2 sender from before wave AE names none); none when neither is
    /// known.
    pub(super) start: Option<i64>,
    pub(super) end: i64,
}

/// A refusal of a batch for its proof: the refusal, and whether it is of the rows themselves (marked so that a
/// folder's reader leaves the line out, as for a key column) or of how the batch was cut (a gap in the batch, not
/// marked: the same lines in another cut are taken).
pub(super) struct ProofRefused {
    pub(super) refused: Refused,
    pub(super) rows: bool,
}

/// `metadata` and `batch`'s proof, checked (contract points 2, 3 and 6): for version 3, the five proof columns of
/// their types where there are rows, `source_id` as 64 hex digits, `start_byte_offset`, `skipped` readable,
/// `source_base` (0 when absent) neither negative nor above the start, and the rows' places with the skipped units
/// tiling `[start_byte_offset - source_base, end_byte_offset - source_base)` exactly; else a refusal naming the
/// column or key. Only a batch that claims no bytes (no rows, nothing skipped, and a start equal to its end) is not
/// checked for its tiling: an empty batch over a range nothing tiles is refused like any other (decided Dec 5, 2026).
/// An empty batch that names no start starts at `accepted`, the end of its stream's last batch taken, and with none
/// is refused naming `start_byte_offset`. A batch of version 1 or 2 is not checked: its proof columns, if it has some, are read where they can
/// be and passed over where they cannot.
pub(super) fn batch_proof(
    batch: &RecordBatch,
    metadata: &BatchMetadata,
    accepted: Option<i64>,
) -> Result<BatchProof, ProofRefused> {
    let mut checked = BatchProof {
        proved: false,
        source_id: None,
        start: metadata.start_byte_offset,
        end: metadata.end_byte_offset,
    };
    if metadata.schema_version < proof::PROOF_SCHEMA_VERSION {
        return Ok(checked);
    }
    checked.proved = true;
    let refuse = |column: &'static str, said: String, rows: bool| ProofRefused {
        refused: Refused {
            column: Some(column),
            status: Status::invalid_argument(said),
        },
        rows,
    };
    let columns = proof::proof_columns(batch).map_err(|refused| refuse(refused.column, refused.said, true))?;
    let skipped = proof::parse_skipped(metadata.skipped.as_ref())
        .map_err(|said| refuse("skipped", format!("{said}; the batch is refused"), false))?;
    let rows = batch.num_rows();
    if let Some(source_id) = &metadata.source_id {
        if source_id.len() != 64 || !source_id.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(refuse(
                "source_id",
                "source_id is not 64 lowercase hex digits (the SHA-256 of the source's first unit); the batch is \
                 refused"
                    .to_string(),
                false,
            ));
        }
        checked.source_id = Some(Arc::from(source_id.as_str()));
    }
    let end = metadata.end_byte_offset;
    // An empty batch that names no start starts where the stream's last batch taken ended (`accepted`): the end batch
    // of a stream that sent rows claims no bytes. With no start to take, it is refused below.
    let start = match metadata.start_byte_offset {
        None if rows == 0 && skipped.is_empty() => accepted,
        start => start,
    };
    if rows == 0 && skipped.is_empty() && start == Some(end) {
        return Ok(checked);
    }
    let columns = match columns {
        Some(columns) => Some(columns),
        None if rows == 0 => None,
        None => {
            return Err(refuse(
                proof::RECORD_SHA256,
                "a batch of metadata version 3 carries the five proof columns (record_sha256, source_start, \
                 source_end, source_line, source_lines) beside its rows; this one has none; the batch is refused"
                    .to_string(),
                true,
            ))
        }
    };
    if rows > 0 && checked.source_id.is_none() {
        return Err(refuse(
            "source_id",
            "a batch of metadata version 3 with rows names its source_id; this one does not; the batch is refused"
                .to_string(),
            false,
        ));
    }
    let Some(start) = start else {
        return Err(refuse(
            "start_byte_offset",
            "a batch of metadata version 3 names its start_byte_offset (an empty one that names none starts where \
             its stream's last batch ended); this one does not, and its stream has sent none; the batch is refused"
                .to_string(),
            false,
        ));
    };
    // The base the offsets have over the source's own bytes, which the places are: never negative, never above the
    // start, and the subtractions checked (a number of the sender's).
    let base = metadata.source_base.unwrap_or(0);
    let shifted = (base >= 0 && base <= start)
        .then(|| Some((start.checked_sub(base)?, end.checked_sub(base)?)))
        .flatten();
    let Some((from, to)) = shifted else {
        return Err(refuse(
            "source_base",
            format!(
                "source_base {base} is negative, above the batch's start_byte_offset {start} or out of range of its \
                 end_byte_offset {end}; the batch is refused"
            ),
            false,
        ));
    };
    let places = (0..rows).map(|row| columns.as_ref().and_then(|columns| columns.place(row)));
    proof::check_tiling(places, &skipped, from, to).map_err(|reason| {
        refuse(
            proof::PLACE_COLUMNS[0],
            format!(
                "the rows' places and the skipped units do not tile bytes {start} to {end} of the source: {reason}; \
                 the batch is refused whole and nothing of it is stored"
            ),
            false,
        )
    })?;
    Ok(checked)
}

/// A receipt as it waits with the buffered rows: a range of a plain file (or a member of one line), or one line of a
/// gzip member, with the member's count of lines.
#[derive(Clone, Copy, Debug)]
enum Receipt {
    Range([i64; 2]),
    Line(Place),
}

/// One batch of the buffered rows: the number of the `accept` that took it (0 once that `accept` failed: its rows
/// are stored uncounted), its rows and its source.
#[derive(Clone, Debug)]
struct BatchInfo {
    batch: u64,
    rows: u64,
    source: Option<Arc<str>>,
}

/// A row sent at or below the watermark whose twin is in the buffer, held until the buffer's object is created.
#[derive(Clone, Debug)]
struct HeldJudgement {
    batch: u64,
    key: i64,
    /// As judged against the buffered row: what it is once that row is stored.
    verdict: Verdict,
    sent: Option<[u8; 32]>,
    /// The buffered row's hash.
    stored: Option<[u8; 32]>,
    place: Option<Place>,
    source: Option<Arc<str>>,
    proved: bool,
    unplaced: Option<[i64; 2]>,
    /// The row sent, when it has no hash (a version 1 or 2 batch's): to compare it with another object's row.
    row: Option<RecordBatch>,
}

/// What waits with a part or scalars object in the buffer: its batches, its rows' receipts and unplaced ranges, and
/// the rows judged against it (`HeldJudgement`). Settled by `Ingest::object_created`.
#[derive(Default)]
pub(super) struct Buffered {
    batches: Vec<BatchInfo>,
    receipts: Vec<(Arc<str>, Receipt)>,
    unplaced: Vec<[i64; 2]>,
    held: Vec<HeldJudgement>,
}

/// An object of the attempt as its folder's listing gives it.
struct Listed {
    location: Path,
    family: ObjectFamily,
    range: Option<(i64, i64)>,
}

/// One object's proofs, held in memory, with its rows found by `(attempt, key)`.
struct Held {
    name: String,
    proofs: PartProofs,
    by_key: HashMap<(i64, i64), usize>,
}

impl Held {
    fn of(location: &Path, proofs: PartProofs) -> Held {
        let by_key = proofs
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row, proof)| Some(((proof.attempt, proof.key?), row)))
            .collect();
        Held {
            name: location.filename().unwrap_or_default().to_string(),
            proofs,
            by_key,
        }
    }
}

/// One attempt's proof state: its ledger, what it knows of its stored objects, and what the next entry records.
pub(super) struct AttemptProof {
    ledger: Ledger,
    listed: Option<Vec<Listed>>,
    pending: Additions,
    known: HashSet<Finding>,
}

/// The two objects' proofs held in memory for a rank, the newest last.
const RECENT: usize = 2;

/// The counts of the batch being taken, which is not yet counted in an acknowledgement.
const LOOSE: u64 = u64::MAX;

/// A rank's proof state, in its buffer: per attempt, the objects' proofs held, and the counts by batch with the
/// attempts they touched.
#[derive(Default)]
pub(super) struct Proofs {
    attempts: HashMap<i64, AttemptProof>,
    /// At most [`RECENT`] objects' proofs, of any attempt of the rank.
    recent: VecDeque<Arc<Held>>,
    /// Counts by batch number, and whether that batch was taken whole.
    counts: Vec<(u64, Verdicts, bool)>,
    /// The batch being taken, and the last number given.
    current: Option<u64>,
    numbered: u64,
    touched: Vec<i64>,
    /// The lost race was said on stderr.
    lost_said: bool,
}

impl Proofs {
    /// A batch begins to be taken: its number, under which it counts.
    pub(super) fn begin(&mut self) -> u64 {
        self.numbered += 1;
        self.current = Some(self.numbered);
        self.numbered
    }

    /// The batch being taken was taken whole: its counts join the acknowledgement's.
    pub(super) fn commit(&mut self) {
        if let Some(batch) = self.current.take() {
            for (number, _, taken) in &mut self.counts {
                if *number == batch {
                    *taken = true;
                }
            }
        }
    }

    fn count(&mut self, batch: u64, verdict: Verdict, rows: u64) {
        if batch == 0 || rows == 0 {
            return;
        }
        let batch = if batch == LOOSE {
            self.current.unwrap_or(LOOSE)
        } else {
            batch
        };
        let taken = self.current != Some(batch);
        match self.counts.iter_mut().find(|(number, _, _)| *number == batch) {
            Some((_, counts, _)) => counts.add(verdict, rows),
            None => {
                let mut counts = Verdicts::default();
                counts.add(verdict, rows);
                self.counts.push((batch, counts, taken));
            }
        }
    }

    /// Forgets the verdicts held for an acknowledgement that will not be sent (its stream ended or another took it).
    pub(super) fn forget_verdicts(&mut self) {
        self.counts.retain(|(_, _, taken)| !taken);
        self.touched.clear();
    }

    fn touch(&mut self, attempt: i64) {
        if self.touched.last() != Some(&attempt) {
            self.touched.retain(|held| *held != attempt);
            self.touched.push(attempt);
        }
    }

    /// The keys an acknowledgement gains (contract point 7): `verdicts` (all seven counts of the batches taken since
    /// the last acknowledgement) and `ledger`, the newest entry of the last attempt touched (null when it has none),
    /// with `ledgers` by attempt when more than one was touched. Then the counts start again.
    pub(super) fn acknowledged(&mut self, reply: &mut serde_json::Value) {
        let mut verdicts = Verdicts::default();
        for (_, counts, taken) in &self.counts {
            if *taken {
                verdicts.merge(counts);
            }
        }
        reply["verdicts"] = verdicts.to_json();
        let entry = |attempt: &i64| {
            self.attempts
                .get(attempt)
                .map(|held| held.ledger.state().last)
                .filter(|last| *last > 0)
        };
        reply["ledger"] = serde_json::json!(self.touched.last().and_then(entry));
        if self.touched.len() > 1 {
            let ledgers: serde_json::Map<String, serde_json::Value> = self
                .touched
                .iter()
                .map(|attempt| (attempt.to_string(), serde_json::json!(entry(attempt))))
                .collect();
            reply["ledgers"] = serde_json::Value::Object(ledgers);
        }
        self.forget_verdicts();
    }

    #[cfg(test)]
    fn keep(&mut self, location: &Path, proofs: PartProofs) -> Arc<Held> {
        keep_recent(&mut self.recent, location, proofs)
    }

    #[cfg(test)]
    pub(super) fn recent_len(&self) -> usize {
        self.recent.len()
    }
}

/// The verdicts held for an acknowledgement that will not be sent (its stream ended, or another stream took the rank)
/// are forgotten, and the rows waiting in the buffer, and the replays held with them, will be recorded but counted
/// in no acknowledgement: the offsets that covered them were another stream's, whose sender sends them again and has
/// them judged then (so a record is never counted both stored and replayed).
pub(super) fn forget(buffer: &mut RankBuffer) {
    buffer.proofs.forget_verdicts();
    for buffered in [&mut buffer.buffered, &mut buffer.scalars.buffered] {
        for info in &mut buffered.batches {
            info.batch = 0;
        }
        for held in &mut buffered.held {
            held.batch = 0;
        }
    }
}

/// The batch being taken failed partway (`Ingest::accept`): its counts go, its replays held with the buffer go, and
/// its rows already kept stay in the buffer uncounted (the batch sent again judges them against the buffer).
pub(super) fn abandon(buffer: &mut RankBuffer) {
    let Some(batch) = buffer.proofs.current.take() else {
        return;
    };
    buffer.proofs.counts.retain(|(number, _, _)| *number != batch);
    for buffered in [&mut buffer.buffered, &mut buffer.scalars.buffered] {
        buffered.held.retain(|held| held.batch != batch);
        for info in &mut buffered.batches {
            if info.batch == batch {
                info.batch = 0;
            }
        }
    }
}

/// Holds `proofs` of the object `location` among the [`RECENT`] kept, the oldest let go.
fn keep_recent(recent: &mut VecDeque<Arc<Held>>, location: &Path, proofs: PartProofs) -> Arc<Held> {
    let held = Arc::new(Held::of(location, proofs));
    recent.retain(|recent| recent.proofs.location != *location);
    while recent.len() >= RECENT {
        recent.pop_front();
    }
    recent.push_back(held.clone());
    held
}

/// Adds `[start, end)` to the joined ranges `ranges`.
fn add_range(ranges: &mut Vec<[i64; 2]>, range: [i64; 2]) {
    let at = ranges.partition_point(|held| held[0] < range[0]);
    ranges.insert(at, range);
    let mut joined: Vec<[i64; 2]> = Vec::with_capacity(ranges.len());
    for range in ranges.drain(..) {
        match joined.last_mut() {
            Some(last) if range[0] <= last[1] => last[1] = last[1].max(range[1]),
            _ => joined.push(range),
        }
    }
    *ranges = joined;
}

/// Whether nothing is to be appended.
fn nothing(additions: &Additions) -> bool {
    additions.files.is_empty()
        && additions.receipts.values().all(Vec::is_empty)
        && additions.receipt_lines.values().all(Vec::is_empty)
        && additions.unplaced.is_empty()
        && additions.findings.is_empty()
}

/// Whether `place` of `source` is inside a receipt of the attempt, its ledger's or pending: inside a range, or, for a
/// line of a gzip member taken in part, that line received (decided Dec 5, 2026).
fn received(held: &AttemptProof, source: &str, place: Place) -> bool {
    let state = held.ledger.state();
    let ranged = [state.receipts.get(source), held.pending.receipts.get(source)]
        .into_iter()
        .flatten()
        .any(|ranges| proof::inside(ranges, place.start, place.end));
    ranged
        || (place.lines > 1
            && [state.receipt_lines.get(source), held.pending.receipt_lines.get(source)]
                .into_iter()
                .flatten()
                .any(|lines| lines.contains(&place.triple())))
}

/// Adds the receipt of `place` of `source` to the attempt's pending additions, unless one holds it: a range for a
/// plain line (or a member of one line), else the line, and its whole member once every line of it is received.
fn add_receipt(held: &mut AttemptProof, source: &str, place: Place) {
    if received(held, source, place) {
        return;
    }
    if place.lines <= 1 {
        add_range(
            held.pending.receipts.entry(source.to_string()).or_default(),
            [place.start, place.end],
        );
        return;
    }
    let lines = held.pending.receipt_lines.entry(source.to_string()).or_default();
    lines.push(place.triple());
    let state = held.ledger.state();
    let mut of_member: Vec<i64> = [state.receipt_lines.get(source), held.pending.receipt_lines.get(source)]
        .into_iter()
        .flatten()
        .flatten()
        .filter(|line| line[0] == place.start && line[1] == place.end)
        .map(|line| line[2])
        .collect();
    of_member.sort_unstable();
    of_member.dedup();
    if of_member.len() == place.lines as usize {
        add_range(
            held.pending.receipts.entry(source.to_string()).or_default(),
            [place.start, place.end],
        );
        if let Some(lines) = held.pending.receipt_lines.get_mut(source) {
            lines.retain(|line| !(line[0] == place.start && line[1] == place.end));
        }
    }
}

/// The Int64 key column (`step` or `seq`) of a batch of `family`.
fn keys(batch: &RecordBatch, family: ObjectFamily) -> Option<&Int64Array> {
    let name = match family {
        ObjectFamily::Part => "step",
        ObjectFamily::Scalars => super::SEQ_COLUMN,
    };
    batch.column_by_name(name)?.as_any().downcast_ref::<Int64Array>()
}

/// The row of `batches` (whose keys rise from row to row and batch to batch) holding `key`.
fn find_held(batches: &[RecordBatch], family: ObjectFamily, key: i64) -> Option<(usize, usize)> {
    batches.iter().enumerate().find_map(|(index, batch)| {
        let keys = keys(batch, family)?;
        keys.values().binary_search(&key).ok().map(|row| (index, row))
    })
}

/// How one judged row is recorded.
struct Judged {
    row: usize,
    verdict: Verdict,
    key: i64,
    sent: Option<[u8; 32]>,
    stored: Option<[u8; 32]>,
    place: Option<Place>,
    file: Option<String>,
}

fn status(error: impl std::fmt::Display) -> Status {
    Status::unavailable(format!("cannot read the store: {error}"))
}

/// Whether a store error is the object's absence.
fn is_missing(error: &crate::storage::Error) -> bool {
    matches!(
        error.downcast_ref::<object_store::Error>(),
        Some(object_store::Error::NotFound { .. })
    )
}

/// The row of `rows` (an object's rows read whole) holding `(attempt, key)` of `family`.
fn row_of(rows: &RecordBatch, family: ObjectFamily, attempt: i64, key: i64) -> Option<usize> {
    let keys = keys(rows, family)?;
    let attempts = rows
        .column_by_name("attempt")
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>());
    (0..rows.num_rows()).find(|row| {
        keys.is_valid(*row)
            && keys.value(*row) == key
            && attempts.is_none_or(|attempts| attempts.is_null(*row) || attempts.value(*row) == attempt)
    })
}

/// The finding of a verdict (none for `stored` and `replayed`).
#[allow(clippy::too_many_arguments)]
fn finding_of(
    verdict: Verdict,
    family: ObjectFamily,
    attempt: i64,
    key: Option<i64>,
    source: Option<&Arc<str>>,
    place: Option<Place>,
    sent: Option<[u8; 32]>,
    stored: Option<[u8; 32]>,
    file: Option<String>,
    reason: Option<&str>,
) -> Option<Finding> {
    let kind = match verdict {
        Verdict::Conflict => FindingKind::Conflict,
        Verdict::Gap => FindingKind::Gap,
        Verdict::Late => FindingKind::Late,
        Verdict::Unproven => FindingKind::Unproven,
        Verdict::Dropped => FindingKind::Dropped,
        Verdict::Stored | Verdict::Replayed => return None,
    };
    Some(Finding {
        kind,
        source_id: source.map(|source| source.to_string()),
        place: place.map(|place| place.triple()),
        attempt,
        step: key.filter(|_| family == ObjectFamily::Part),
        seq: key.filter(|_| family == ObjectFamily::Scalars),
        sent_sha256: sent.as_ref().map(proof::hex),
        stored_sha256: stored.as_ref().map(proof::hex),
        file,
        reason: reason.map(String::from),
    })
}

/// Records `finding` for the attempt's next entry, once.
fn record(held: &mut AttemptProof, finding: Option<Finding>) {
    if let Some(finding) = finding {
        if held.known.insert(finding.clone()) {
            held.pending.findings.push(finding);
        }
    }
}

impl Ingest {
    /// The attempt's proof state, its ledger opened at its first use (with the files of `orphans` waiting for the
    /// next entry).
    pub(super) async fn attempt_proof<'b>(
        &self,
        key: &Key,
        attempt: i64,
        proofs: &'b mut Proofs,
    ) -> Result<&'b mut AttemptProof, Status> {
        let vacant = match proofs.attempts.entry(attempt) {
            std::collections::hash_map::Entry::Occupied(held) => return Ok(held.into_mut()),
            std::collections::hash_map::Entry::Vacant(vacant) => vacant,
        };
        let store_id = self.store_id().await.map_err(status)?;
        let writer = Writer::of_this_process(&store_id).map_err(status)?;
        let ledger = Ledger::open(&self.storage, &key.0, key.1, attempt, writer, None)
            .await
            .map_err(|error| {
                Status::unavailable(format!(
                    "cannot open the ledger of {} rank {} attempt {attempt}: {error}",
                    key.0, key.1
                ))
            })?;
        let orphans = ledger.orphans().await.map_err(|error| {
            Status::unavailable(format!(
                "cannot list the files of {} rank {} attempt {attempt} for its ledger: {error}",
                key.0, key.1
            ))
        })?;
        let known = ledger.state().findings.iter().cloned().collect();
        Ok(vacant.insert(AttemptProof {
            ledger,
            listed: None,
            pending: Additions {
                files: orphans,
                ..Additions::default()
            },
            known,
        }))
    }

    /// The stored twin of `(attempt, key)` among the attempt's stored objects of `family`, if any: its object's proofs
    /// and row. An object listed and gone (deleted from under the server) is dropped from the list.
    #[allow(clippy::too_many_arguments)]
    async fn find_stored(
        &self,
        run: &Key,
        attempt: i64,
        family: ObjectFamily,
        key: i64,
        listed: &mut Option<Vec<Listed>>,
        recent: &mut VecDeque<Arc<Held>>,
    ) -> Result<Option<(Arc<Held>, usize)>, Status> {
        for held in recent.iter() {
            if held.proofs.family == family {
                if let Some(row) = held.by_key.get(&(attempt, key)) {
                    return Ok(Some((held.clone(), *row)));
                }
            }
        }
        if listed.is_none() {
            let folder = self.storage.attempt_dir(&run.0, run.1, attempt);
            let objects = self.storage.list_folder(&folder).await.map_err(status)?;
            *listed = Some(
                objects
                    .into_iter()
                    .filter_map(|object| {
                        let location = object.location;
                        if crate::storage::is_part(&location) {
                            let range = name_steps(&location);
                            Some(Listed {
                                location,
                                family: ObjectFamily::Part,
                                range,
                            })
                        } else if crate::storage::is_scalars(&location) {
                            let range = name_seqs(&location);
                            Some(Listed {
                                location,
                                family: ObjectFamily::Scalars,
                                range,
                            })
                        } else {
                            None
                        }
                    })
                    .collect(),
            );
        }
        let candidates: Vec<Path> = listed
            .iter()
            .flatten()
            .filter(|listed| listed.family == family)
            .filter(|listed| listed.range.is_none_or(|(first, last)| first <= key && key <= last))
            .filter(|listed| !recent.iter().any(|held| held.proofs.location == listed.location))
            .map(|listed| listed.location.clone())
            .collect();
        for location in candidates {
            let read = match self.storage.part_proofs(&location).await {
                Ok(read) => read,
                Err(error) if is_missing(&error) => {
                    if let Some(listed) = listed.as_mut() {
                        listed.retain(|listed| listed.location != location);
                    }
                    continue;
                }
                Err(error) => return Err(status(error)),
            };
            let held = keep_recent(recent, &location, read);
            if let Some(row) = held.by_key.get(&(attempt, key)) {
                return Ok(Some((held.clone(), *row)));
            }
        }
        Ok(None)
    }

    /// The rows of the stored object `location`, read whole; kept in `read` for the rest of one batch's comparisons
    /// (one object at a time), which its caller drops at the batch's end.
    async fn object_rows(
        &self,
        location: &Path,
        read: &mut Option<(Path, RecordBatch)>,
    ) -> Result<RecordBatch, Status> {
        if let Some((held, rows)) = read.as_ref() {
            if held == location {
                return Ok(rows.clone());
            }
        }
        *read = None;
        let batches = self.storage.read_part(location).await.map_err(status)?;
        let schema = batches
            .first()
            .map(|batch| batch.schema())
            .ok_or_else(|| Status::unavailable(format!("{location} holds no rows to compare")))?;
        let rows =
            arrow::compute::concat_batches(&schema, &batches).map_err(|error| Status::internal(error.to_string()))?;
        *read = Some((location.clone(), rows.clone()));
        Ok(rows)
    }

    /// Takes the kept rows `batch` of one attempt, the batch being taken's, into `buffered`: its rows to be counted
    /// `stored` and its receipts (or the batch's unplaced range) to be recorded, once their object is created.
    pub(super) fn note_kept(
        proofs: &mut Proofs,
        buffered: &mut Buffered,
        attempt: i64,
        batch: &RecordBatch,
        checked: &BatchProof,
    ) {
        proofs.touch(attempt);
        buffered.batches.push(BatchInfo {
            batch: proofs.current.unwrap_or(0),
            rows: batch.num_rows() as u64,
            source: checked.source_id.clone(),
        });
        match (&checked.source_id, proof::proof_columns(batch).ok().flatten()) {
            (Some(source), Some(columns)) if checked.proved => {
                // The kept rows' places: one walk of the place columns, ranges joined where they meet.
                let mut run: Option<[i64; 2]> = None;
                for row in 0..columns.len() {
                    let Some(place) = columns.place(row) else { continue };
                    if place.lines > 1 {
                        buffered.receipts.push((source.clone(), Receipt::Line(place)));
                        continue;
                    }
                    run = match run {
                        Some(mut range) if place.start <= range[1] && place.end >= range[0] => {
                            range[0] = range[0].min(place.start);
                            range[1] = range[1].max(place.end);
                            Some(range)
                        }
                        Some(range) => {
                            buffered.receipts.push((source.clone(), Receipt::Range(range)));
                            Some([place.start, place.end])
                        }
                        None => Some([place.start, place.end]),
                    };
                }
                if let Some(range) = run {
                    buffered.receipts.push((source.clone(), Receipt::Range(range)));
                }
            }
            _ => {
                if let Some(start) = checked.start.filter(|start| *start < checked.end) {
                    buffered.unplaced.push([start, checked.end]);
                }
            }
        }
    }

    /// Records the rows of a batch that could not be stored (`drop_unstorable_rows`): each counted `dropped`, and, for a
    /// version 3 batch, a finding `dropped` with its place, its hash and the key it lacked, in the ledger of its
    /// attempt (its own when it names one, else `attempt`, the batch's).
    pub(super) async fn record_dropped(
        &self,
        key: &Key,
        sent: &RecordBatch,
        dropped: &[(usize, &'static str)],
        attempt: i64,
        checked: &BatchProof,
        proofs: &mut Proofs,
    ) -> Result<(), Status> {
        proofs.count(LOOSE, Verdict::Dropped, dropped.len() as u64);
        if !checked.proved || dropped.is_empty() {
            return Ok(());
        }
        let columns = proof::proof_columns(sent).ok().flatten();
        let int64 = |name: &str| {
            sent.column_by_name(name)
                .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
                .cloned()
        };
        let (steps, seqs) = (int64("step"), int64(super::SEQ_COLUMN));
        let value = |column: &Option<Int64Array>, row: usize| {
            column
                .as_ref()
                .filter(|column| column.is_valid(row))
                .map(|column| column.value(row))
        };
        for &(row, reason) in dropped {
            // Filed under the batch's attempt (placed before anything of the batch was taken), never one a dropped row
            // names: that number is the sender's, unplaced, and may be anything.
            let of = attempt;
            let seq = value(&seqs, row);
            let (family, number) = match seq {
                Some(seq) => (ObjectFamily::Scalars, Some(seq)),
                None => (ObjectFamily::Part, value(&steps, row)),
            };
            let finding = finding_of(
                Verdict::Dropped,
                family,
                of,
                number,
                checked.source_id.as_ref(),
                columns.as_ref().and_then(|columns| columns.place(row)),
                columns.as_ref().and_then(|columns| columns.hash(row)),
                None,
                None,
                Some(reason),
            );
            proofs.touch(of);
            let held = self.attempt_proof(key, of, proofs).await?;
            record(held, finding);
        }
        Ok(())
    }

    /// Judges the rows `rows` of `sent` (one attempt's rows of `family`, at or below its watermark, by their index in
    /// `sent`) on their key (contract point 4). A row whose twin is in the buffer is held with it (`HeldJudgement`);
    /// the others are counted and their findings and widened receipts kept for the attempt's next entry.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn judge(
        &self,
        key: &Key,
        attempt: i64,
        family: ObjectFamily,
        sent: &RecordBatch,
        rows: &[usize],
        buffer: &mut RankBuffer,
        checked: &BatchProof,
    ) -> Result<(), Status> {
        if rows.is_empty() {
            return Ok(());
        }
        let columns = proof::proof_columns(sent).ok().flatten();
        let Some(sent_keys) = keys(sent, family) else {
            return Ok(());
        };
        let RankBuffer {
            proofs,
            batches,
            attempt: buffered_attempt,
            scalars,
            buffered,
            ..
        } = buffer;
        let (held_batches, held_buffer): (&[RecordBatch], Option<&mut Buffered>) = match family {
            ObjectFamily::Part if *buffered_attempt == attempt => (batches, Some(buffered)),
            ObjectFamily::Scalars if scalars.attempt == attempt => (&scalars.batches, Some(&mut scalars.buffered)),
            _ => (&[], None),
        };
        let batch = proofs.current.unwrap_or(0);
        self.attempt_proof(key, attempt, proofs).await?;
        proofs.touch(attempt);
        let Proofs {
            attempts,
            recent,
            counts,
            current,
            ..
        } = &mut *proofs;
        let held = attempts.get_mut(&attempt).expect("opened above");
        // Rows judged against the buffer, held; and the others, judged now (some by comparing rows, below).
        let mut holding: Vec<HeldJudgement> = Vec::new();
        let mut judged: Vec<Judged> = Vec::with_capacity(rows.len());
        let mut compare: Vec<(usize, Arc<Held>, usize)> = Vec::new();
        let unplaced = checked
            .start
            .filter(|start| *start < checked.end)
            .map(|start| [start, checked.end]);
        for &row in rows {
            let value = sent_keys.value(row);
            let sent_hash = columns.as_ref().and_then(|columns| columns.hash(row));
            let place = columns.as_ref().and_then(|columns| columns.place(row));
            if let Some((index, at)) = find_held(held_batches, family, value) {
                let buffered_columns = proof::proof_columns(&held_batches[index]).ok().flatten();
                let stored_hash = buffered_columns.as_ref().and_then(|columns| columns.hash(at));
                let stored_place = buffered_columns.as_ref().and_then(|columns| columns.place(at));
                let (verdict, kept_row) = match (sent_hash, stored_hash) {
                    (Some(sent_hash), Some(stored_hash)) => (
                        if sent_hash == stored_hash && place == stored_place {
                            Verdict::Replayed
                        } else {
                            Verdict::Conflict
                        },
                        None,
                    ),
                    _ => {
                        let internal = |error: String| Status::internal(error);
                        let one =
                            proof::round_trip(&proof::take_rows(sent, &[row]).map_err(internal)?).map_err(internal)?;
                        let other =
                            proof::round_trip(&proof::take_rows(&held_batches[index], &[at]).map_err(internal)?)
                                .map_err(internal)?;
                        let verdict = match proof::compare_rows(&other, 0, &one, 0) {
                            Compared::Same => Verdict::Replayed,
                            Compared::Differs => Verdict::Conflict,
                            Compared::Incomparable => Verdict::Unproven,
                        };
                        (verdict, sent_hash.is_none().then(|| sent.slice(row, 1)))
                    }
                };
                holding.push(HeldJudgement {
                    batch,
                    key: value,
                    verdict,
                    sent: sent_hash,
                    stored: stored_hash,
                    place,
                    source: checked.source_id.clone(),
                    proved: checked.proved,
                    unplaced,
                    row: kept_row,
                });
                continue;
            }
            let found = self
                .find_stored(key, attempt, family, value, &mut held.listed, recent)
                .await?;
            let Some((object, at)) = found else {
                // Not stored: a gap where a receipt says the place was taken, else late.
                let inside = match (&checked.source_id, place) {
                    (Some(source), Some(place)) => received(held, source, place),
                    _ => false,
                };
                judged.push(Judged {
                    row,
                    verdict: if inside { Verdict::Gap } else { Verdict::Late },
                    key: value,
                    sent: sent_hash,
                    stored: None,
                    place,
                    file: None,
                });
                continue;
            };
            let proof_row = &object.proofs.rows[at];
            let (stored_hash, stored_place) = (proof_row.sha256, proof_row.place.map(Place::from));
            judged.push(Judged {
                row,
                verdict: match (sent_hash, stored_hash) {
                    (Some(sent_hash), Some(stored_hash)) if sent_hash == stored_hash && place == stored_place => {
                        Verdict::Replayed
                    }
                    (Some(_), Some(_)) => Verdict::Conflict,
                    _ => Verdict::Unproven,
                },
                key: value,
                sent: sent_hash,
                stored: stored_hash,
                place,
                file: Some(object.name.clone()),
            });
            if sent_hash.is_none() || stored_hash.is_none() {
                compare.push((judged.len() - 1, object.clone(), at));
            }
        }
        if !compare.is_empty() {
            // Row by row, where a side has no hash: the sent rows through one Parquet round trip, each object's rows
            // read once, one object held at a time, and let go at the end of this batch.
            let picked: Vec<usize> = compare.iter().map(|(index, _, _)| judged[*index].row).collect();
            let internal = |error: String| Status::internal(error);
            let sent_rows = proof::round_trip(&proof::take_rows(sent, &picked).map_err(internal)?).map_err(internal)?;
            let mut read: Option<(Path, RecordBatch)> = None;
            for (position, (index, object, at)) in compare.iter().enumerate() {
                let rows = self.object_rows(&object.proofs.location, &mut read).await?;
                let wanted = &object.proofs.rows[*at];
                let Some(row) = row_of(&rows, family, wanted.attempt, wanted.key.unwrap_or(i64::MIN)) else {
                    continue;
                };
                judged[*index].verdict = match proof::compare_rows(&rows, row, &sent_rows, position) {
                    Compared::Same => Verdict::Replayed,
                    Compared::Differs => Verdict::Conflict,
                    Compared::Incomparable => Verdict::Unproven,
                };
            }
            drop(read);
        }
        for judged in judged {
            if judged.verdict == Verdict::Replayed {
                match (&checked.source_id, judged.place) {
                    (Some(source), Some(place)) if checked.proved => add_receipt(held, source, place),
                    _ => {
                        if let Some(range) = unplaced {
                            if !proof::inside(&held.ledger.state().unplaced, range[0], range[1])
                                && !proof::inside(&held.pending.unplaced, range[0], range[1])
                            {
                                add_range(&mut held.pending.unplaced, range);
                            }
                        }
                    }
                }
            }
            let finding = finding_of(
                judged.verdict,
                family,
                attempt,
                Some(judged.key),
                checked.source_id.as_ref(),
                judged.place,
                judged.sent,
                judged.stored,
                judged.file,
                None,
            );
            record(held, finding);
            proofs_count(counts, *current, batch, judged.verdict);
        }
        if let Some(buffered) = held_buffer {
            buffered.held.extend(holding);
        }
        Ok(())
    }

    /// What the create of the buffer's part or scalars object found, settled for the proof (contract point 8, and the
    /// coordinator's decision of Dec 5, 2026). `New` lists the object in the attempt's next entry; a `Same` that no
    /// entry lists is listed by `orphans`; for both, the rows are counted `stored`, their receipts become the
    /// attempt's, and the rows held against them are counted as judged (a replay receipted, a conflict or an unproven
    /// row recorded, naming the object). `Differs` (an object of the name holds other rows; nothing written) judges
    /// each buffered and each held row against the object found: the same hash and place, or the same row where a
    /// side has no hash, replayed and receipted; another, a conflict; rows that cannot be compared, unproven; a key the
    /// object does not hold, late. Returns whether the rows are stored (not `Differs`). `buffered` is taken only once
    /// nothing below can fail, so a retry keeps it.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn object_created(
        &self,
        key: &Key,
        attempt: i64,
        family: ObjectFamily,
        created: &Created,
        range: (i64, i64),
        batches: &[RecordBatch],
        buffered: &mut Buffered,
        proofs: &mut Proofs,
    ) -> Result<bool, Status> {
        let name = created.location.filename().unwrap_or_default().to_string();
        let held = self.attempt_proof(key, attempt, proofs).await?;
        // The object holds keys of the attempt whatever the create found: once the attempt's folder is listed, the
        // list knows it, so a later replay of those keys is judged against it.
        if let Some(listed) = held.listed.as_mut() {
            if !listed.iter().any(|listed| listed.location == created.location) {
                listed.push(Listed {
                    location: created.location.clone(),
                    family,
                    range: Some(range),
                });
            }
        }
        if let Outcome::Differs(refused) = &created.outcome {
            crate::say_err!(
                "tensorquill-server: {} rank {}: {refused}; its rows are judged against the object found there and \
                 recorded in the ledger",
                key.0,
                key.1
            );
            // The object found, read for its keys; one that cannot be read leaves every row unproven (lane S1 calls
            // an unreadable object Differs too), so nothing here can fail and the flush is never tried again for it.
            let object = self
                .storage
                .part_proofs(&created.location)
                .await
                .ok()
                .map(|object| Held::of(&created.location, object));
            let mut read: Option<(Path, RecordBatch)> = None;
            // Each buffered row, by its batch.
            let mut verdicts: Vec<(u64, Verdict)> = Vec::new();
            for (index, batch) in batches.iter().enumerate() {
                let info = buffered.batches.get(index).cloned().unwrap_or(BatchInfo {
                    batch: 0,
                    rows: 0,
                    source: None,
                });
                let columns = proof::proof_columns(batch).ok().flatten();
                let Some(values) = keys(batch, family) else { continue };
                for row in 0..batch.num_rows() {
                    let value = values.value(row);
                    let sent = columns.as_ref().and_then(|columns| columns.hash(row));
                    let place = columns.as_ref().and_then(|columns| columns.place(row));
                    let one = batch.slice(row, 1);
                    let (verdict, stored) = self
                        .against_object(
                            object.as_ref(),
                            family,
                            attempt,
                            value,
                            sent,
                            place,
                            Some(&one),
                            &mut read,
                        )
                        .await;
                    self.settle(
                        held,
                        family,
                        attempt,
                        value,
                        verdict,
                        info.source.as_ref(),
                        place,
                        sent,
                        stored,
                        &name,
                    );
                    if verdict == Verdict::Replayed {
                        if let (Some(source), Some(place)) = (&info.source, place) {
                            add_receipt(held, source, place);
                        }
                    }
                    verdicts.push((info.batch, verdict));
                }
            }
            for judged in &buffered.held {
                let (verdict, stored) = self
                    .against_object(
                        object.as_ref(),
                        family,
                        attempt,
                        judged.key,
                        judged.sent,
                        judged.place,
                        judged.row.as_ref(),
                        &mut read,
                    )
                    .await;
                self.settle(
                    held,
                    family,
                    attempt,
                    judged.key,
                    verdict,
                    judged.source.as_ref(),
                    judged.place,
                    judged.sent,
                    stored,
                    &name,
                );
                if verdict == Verdict::Replayed {
                    replay_receipt(held, judged);
                }
                verdicts.push((judged.batch, verdict));
            }
            drop(read);
            // Nothing above could fail: what waited with the rows is let go now.
            std::mem::take(buffered);
            for (batch, verdict) in verdicts {
                proofs_count(&mut proofs.counts, proofs.current, batch, verdict);
            }
            proofs.touch(attempt);
            return Ok(false);
        }
        if created.outcome == Outcome::Same
            && !held.ledger.state().files.iter().any(|file| file.key == name)
            && !held.pending.files.iter().any(|file| file.key == name)
        {
            // Rows met under their own name: an earlier create of them landed and its reply was lost, so nothing
            // listed them (a file is listed on `New` alone). The ledger's state and the pending entry do not name
            // it here, so the attempt's unlisted objects are listed (`Ledger::orphans`, which walks the older
            // checkpoints too): the part is then in the ledger once, as an adopted file.
            let orphans = held.ledger.orphans().await.map_err(|error| {
                Status::unavailable(format!(
                    "cannot list the files of {} rank {} attempt {attempt} for its ledger: {error}",
                    key.0, key.1
                ))
            })?;
            for orphan in orphans {
                if !held.pending.files.iter().any(|file| file.key == orphan.key) {
                    held.pending.files.push(orphan);
                }
            }
        }
        // Nothing below can fail: what waited with the rows is taken now.
        let buffered = std::mem::take(buffered);
        if created.outcome == Outcome::New {
            held.pending.files.push(FileEntry {
                key: name.clone(),
                kind: match family {
                    ObjectFamily::Part => FileKind::Part,
                    ObjectFamily::Scalars => FileKind::Scalars,
                },
                first: range.0,
                last: range.1,
                rows: created.rows,
                bytes: created.bytes,
                hashed: created.hashed,
                adopted: false,
            });
        }
        for (source, receipt) in &buffered.receipts {
            match receipt {
                Receipt::Range(range) => {
                    add_range(held.pending.receipts.entry(source.to_string()).or_default(), *range)
                }
                Receipt::Line(place) => add_receipt(held, source, *place),
            }
        }
        for range in &buffered.unplaced {
            add_range(&mut held.pending.unplaced, *range);
        }
        let mut verdicts: Vec<(u64, Verdict, u64)> = buffered
            .batches
            .iter()
            .map(|info| (info.batch, Verdict::Stored, info.rows))
            .collect();
        for judged in &buffered.held {
            match judged.verdict {
                Verdict::Replayed => replay_receipt(held, judged),
                verdict => {
                    let finding = finding_of(
                        verdict,
                        family,
                        attempt,
                        Some(judged.key),
                        judged.source.as_ref(),
                        judged.place,
                        judged.sent,
                        judged.stored,
                        Some(name.clone()),
                        None,
                    );
                    record(held, finding);
                }
            }
            verdicts.push((judged.batch, judged.verdict, 1));
        }
        for (batch, verdict, rows) in verdicts {
            if batch != 0 {
                proofs.count(batch, verdict, rows);
            }
        }
        proofs.touch(attempt);
        Ok(true)
    }

    /// The verdict on a row against the object a `Differs` met under its name, and that object's hash for the key.
    #[allow(clippy::too_many_arguments)]
    async fn against_object(
        &self,
        object: Option<&Held>,
        family: ObjectFamily,
        attempt: i64,
        key: i64,
        sent: Option<[u8; 32]>,
        place: Option<Place>,
        row: Option<&RecordBatch>,
        read: &mut Option<(Path, RecordBatch)>,
    ) -> (Verdict, Option<[u8; 32]>) {
        // An object that cannot be read: its keys cannot be compared.
        let Some(object) = object else {
            return (Verdict::Unproven, None);
        };
        let Some(&at) = object.by_key.get(&(attempt, key)) else {
            return (Verdict::Late, None);
        };
        let proof_row = &object.proofs.rows[at];
        let stored = proof_row.sha256;
        if let (Some(sent), Some(stored)) = (sent, stored) {
            let same = sent == stored && place == proof_row.place.map(Place::from);
            return (if same { Verdict::Replayed } else { Verdict::Conflict }, Some(stored));
        }
        let Some(row) = row else {
            return (Verdict::Unproven, stored);
        };
        let Ok(rows) = self.object_rows(&object.proofs.location, read).await else {
            return (Verdict::Unproven, stored);
        };
        let Some(stored_row) = row_of(&rows, family, attempt, key) else {
            return (Verdict::Unproven, stored);
        };
        let Ok(sent_row) = proof::round_trip(row) else {
            return (Verdict::Unproven, stored);
        };
        let verdict = match proof::compare_rows(&rows, stored_row, &sent_row, 0) {
            Compared::Same => Verdict::Replayed,
            Compared::Differs => Verdict::Conflict,
            Compared::Incomparable => Verdict::Unproven,
        };
        (verdict, stored)
    }

    /// Records the finding of a row settled against an object (`Differs`).
    #[allow(clippy::too_many_arguments)]
    fn settle(
        &self,
        held: &mut AttemptProof,
        family: ObjectFamily,
        attempt: i64,
        key: i64,
        verdict: Verdict,
        source: Option<&Arc<str>>,
        place: Option<Place>,
        sent: Option<[u8; 32]>,
        stored: Option<[u8; 32]>,
        name: &str,
    ) {
        let file = (verdict != Verdict::Late).then(|| name.to_string());
        record(
            held,
            finding_of(
                verdict,
                family,
                attempt,
                Some(key),
                source,
                place,
                sent,
                stored,
                file,
                None,
            ),
        );
    }

    /// Appends each attempt's pending additions to its ledger (contract point 8), before the acknowledgement. An
    /// attempt with nothing new writes nothing. A lost race (another writer's entry under the next number) is
    /// `UNAVAILABLE` naming that writer, and nothing is acknowledged; the additions stay, unpublished, and every later
    /// append of the attempt answers the same at once (`Ledger::append`), so no loop retries it out of sight.
    pub(super) async fn append_ledgers(&self, key: &Key, proofs: &mut Proofs) -> Result<(), Status> {
        let mut attempts: Vec<i64> = proofs
            .attempts
            .iter()
            .filter(|(_, held)| !nothing(&held.pending))
            .map(|(attempt, _)| *attempt)
            .collect();
        attempts.sort_unstable();
        for attempt in attempts {
            let held = proofs.attempts.get_mut(&attempt).expect("listed above");
            let additions = held.pending.clone();
            match held.ledger.append(additions).await {
                Ok(Appended::Written { .. } | Appended::Unchanged { .. }) => {
                    held.pending = Additions::default();
                    proofs.touch(attempt);
                }
                Ok(Appended::LostRace { n, winner }) => {
                    let said = format!(
                        "another server writes the ledger of {} rank {} attempt {attempt}: its entry {n} is the \
                         writer {} of the store {}, not this server; this server acknowledges nothing more for the \
                         rank, and the rows it stored are listed in no entry of its own",
                        key.0, key.1, winner.server, winner.store_id
                    );
                    if !std::mem::replace(&mut proofs.lost_said, true) {
                        crate::say_err!("tensorquill-server: {said}");
                    }
                    return Err(Status::unavailable(said));
                }
                Err(error) => {
                    return Err(Status::unavailable(format!(
                        "cannot write the ledger of {} rank {} attempt {attempt}: {error}",
                        key.0, key.1
                    )))
                }
            }
        }
        Ok(())
    }
}

/// The receipt a replay held against the buffer makes once its row is stored: its place, or its batch's unplaced
/// range for a batch without places.
fn replay_receipt(held: &mut AttemptProof, judged: &HeldJudgement) {
    match (&judged.source, judged.place) {
        (Some(source), Some(place)) if judged.proved => add_receipt(held, source, place),
        _ => {
            if let Some(range) = judged.unplaced {
                if !proof::inside(&held.ledger.state().unplaced, range[0], range[1])
                    && !proof::inside(&held.pending.unplaced, range[0], range[1])
                {
                    add_range(&mut held.pending.unplaced, range);
                }
            }
        }
    }
}

/// Counts one row's verdict under batch `batch` (0: not counted), the counts held apart while that batch is taken.
fn proofs_count(counts: &mut Vec<(u64, Verdicts, bool)>, current: Option<u64>, batch: u64, verdict: Verdict) {
    if batch == 0 {
        return;
    }
    let taken = current != Some(batch);
    match counts.iter_mut().find(|(number, _, _)| *number == batch) {
        Some((_, held, _)) => held.add(verdict, 1),
        None => {
            let mut held = Verdicts::default();
            held.add(verdict, 1);
            counts.push((batch, held, taken));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_joined_where_they_meet_or_overlap() {
        let mut out = Vec::new();
        for range in [[10, 20], [0, 5], [5, 10], [30, 40], [35, 50]] {
            add_range(&mut out, range);
        }
        assert_eq!(out, vec![[0, 20], [30, 50]]);
    }

    #[test]
    fn nothing_is_appended_for_additions_with_nothing_in_them() {
        let mut additions = Additions::default();
        additions.receipts.insert("a".into(), Vec::new());
        assert!(nothing(&additions));
        additions.unplaced.push([0, 1]);
        assert!(!nothing(&additions));
    }

    /// What one row of an object's proofs held in memory costs: the row (measured here by `size_of`) and its entry in
    /// the object's index by key (a `(i64, i64)` key and a `usize`, 24 bytes before the map's own overhead).
    #[test]
    fn a_row_of_proofs_held_is_of_a_known_size() {
        let row = std::mem::size_of::<crate::storage::ProofRow>();
        assert!(row <= 104, "{row}");
        eprintln!("ProofRow: {row} bytes");
    }

    #[test]
    fn the_proofs_held_in_memory_are_two_objects_at_most() {
        let mut proofs = Proofs::default();
        for at in 0..5 {
            let location = Path::from(format!("runs/r/rank=0/attempt=1/part-{at:08}-{at:08}.parquet"));
            proofs.keep(
                &location,
                PartProofs {
                    location: location.clone(),
                    family: ObjectFamily::Part,
                    rows: Vec::new(),
                    hashed: true,
                    placed: true,
                    missing: Vec::new(),
                },
            );
            assert!(proofs.recent_len() <= RECENT);
        }
        assert_eq!(proofs.recent_len(), RECENT);
    }

    #[test]
    fn a_batch_that_fails_partway_leaves_no_count_and_a_batch_taken_whole_is_acknowledged() {
        let mut proofs = Proofs::default();
        let first = proofs.begin();
        proofs.count(first, Verdict::Stored, 5);
        proofs.commit();
        let failed = proofs.begin();
        proofs.count(failed, Verdict::Replayed, 3);
        proofs.current = None;
        proofs.counts.retain(|(number, _, _)| *number != failed);
        let mut reply = serde_json::json!({});
        proofs.acknowledged(&mut reply);
        assert_eq!(reply["verdicts"]["stored"], 5);
        assert_eq!(reply["verdicts"]["replayed"], 0);
        assert_eq!(reply["verdicts"]["dropped"], 0);
    }
}
