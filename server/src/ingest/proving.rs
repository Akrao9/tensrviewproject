//! The proof on ingest's drop path (lane S2 of wave 1, Dec 2026; the pure rules are `proof.rs`'s, the ledger
//! `ledger.rs`'s): what a rank's buffer keeps of it, the verdict on every row at or below its watermark, and the
//! ledger's append before an acknowledgement.
//!
//! - **Kept rows** (above the watermark) wait in the buffer with their receipts ([`Buffered`]): a plain line's place
//!   as a `[start, end)` range, joined with the next where they meet, and a gzip member's line as `[start, end, line]`.
//!   They are counted `stored`, and their receipts become the attempt's, only once their part or scalars object is
//!   created (`New`, or `Same`: an earlier put of the same rows). A create that meets other rows under the name
//!   (`Differs`) judges each row against the object found there: the same hash, place and values, replayed; another,
//!   a conflict; a key the object does not hold, late (not stored).
//! - **The fault model** (decided Dec 5, 2026, round 6 of lane S2): the files the attempt's ledger names are the truth
//!   about what is stored. A listing may leave out objects that exist (LocalFileSystem passes over what it cannot
//!   stat; a store may shorten a listing), so a listing is used only to find what the ledger does not name (orphans,
//!   and an attempt stored before the ledger), never alone as the ground for a gap, a late row or a low watermark:
//!   the step and seq watermarks are floored at the last key the ledger's files name (`AttemptProof::named_last`), the ledger is
//!   opened before a watermark is read, and a row about to be told late or gap asks for the ledger's files that cover
//!   its key and that the listing did not show, each once for the attempt (`Ingest::ask_named`). A stated limit, not
//!   fixed: an attempt with no ledger entry (stored before the ledger, or a crash between its first object and its
//!   first entry) under a listing that leaves objects out is outside what the server can prove; a replay of its rows
//!   is told late.
//! - **Rows at or below the watermark** are judged on their key: first against the buffer (rows not stored yet),
//!   then against the attempt's stored objects, found by the ranges their names give (the attempt's folder is
//!   listed once, at the first need, and every object a create meets is added to that list), each read for its key,
//!   hash and place columns alone (`Storage::part_proofs`). A row whose hash or place differs from its twin's is a
//!   conflict, read no further; every other row is compared with its twin, values and all (`proof::compare_pairs`, as
//!   `proof::compare_rows` row by row; lane S3, Dec 5, 2026); rows that cannot be compared are `unproven`. A row judged
//!   against the buffer is held with the buffered rows and settled with them when their object is created: as judged
//!   for `New` and `Same`, against the object found for `Differs`. Conflicts, gaps, late and unproven rows are
//!   findings; so is a row of a version 3 batch that cannot be stored (`dropped`, with the key it lacked).
//! - **The ledger** of each attempt is opened at the attempt's first use (`Ledger::open`, one handle per attempt in
//!   the rank's buffer, behind its lock, never opened again after a lost race), and `orphans`, whose files the next
//!   entry lists. A flush appends, per attempt, the files it created (`New` only, and a `Same` that no entry lists, by
//!   `orphans`), the receipts and the findings, and only then acknowledges. Nothing new to record
//!   writes no entry.
//! - **The counts** of an acknowledgement are of the batches its offset covers: each batch counts under its own
//!   number while `accept` takes it, and its counts join the acknowledgement's only once it is taken whole; a batch
//!   that fails partway has its counts, and its replays held with the buffer, dropped (its rows already kept stay,
//!   uncounted, and the batch sent again judges them against the buffer).
//! - **Rows sent again** (since Dec 7, 2026): a row not newer, or dropped, is counted in the rank's status
//!   (`rows_not_newer`, `scalars_not_newer`, `dropped_rows`) unless it is sent again: its place holds its hash among
//!   the rows this server received and has not acknowledged (`Proofs`'s `unacknowledged`), and the row there was
//!   counted, or was kept and the row sent is its identical replay (`replayed`). A conflict, a row the proof cannot
//!   compare (`unproven`) and a row without a hash are counted. Until then a batch's rows at or below the highest
//!   place its source told were taken back, as many as the rows it had kept, whatever their kind.
//!
//! **One row, one verdict** (decided Dec 5, 2026): a row at or below the watermark is judged on its stored twin, in
//! the buffer or in a part, by this table, whichever way round the comparison runs:
//!
//! | sent has a hash | stored has a hash | rows comparable | verdict |
//! |---|---|---|---|
//! | yes | yes | yes | another hash or place: conflict; else the rows compared: replayed if equal, else conflict |
//! | yes | yes | no | another hash or place: conflict; else unproven |
//! | yes | no | yes | the rows compared: replayed if equal, else conflict |
//! | yes | no | no | unproven |
//! | no | yes | yes | the rows compared |
//! | no | yes | no | unproven |
//! | no | no | yes | the rows compared |
//! | no | no | no | unproven |
//!
//! Rows are comparable when no column of one name has two types and no column only one side has holds a value
//! (`proof::compare_rows`). Until Dec 6, 2026 rows of protocol 4's layout and protocol 5's were not comparable by
//! their layouts alone (`catalog::events::layout_of`); the server no longer takes protocol 4's.
//!
//! Until lane S3 (Dec 5, 2026) the first row read "yes | yes | either | replayed if the hashes and places are equal,
//! else conflict": the values of a row whose hashes and places matched were never read, and on the Flight route both
//! are the sender's word, so a row sent again with the first send's hash and place and another value read replayed.
//! The rows compared are of the types a stored row reads as (each side through one Parquet round trip, or read from
//! its part); floats by their bits (a NaN equals itself, -0.0 is not 0.0), JSON text as text.
//!
//! A row held against the buffer keeps a copy of itself (one row) unless it is the same line as its twin (both hashed,
//! the same hash and place, and the same values), so that, should its buffered twin meet another object under its
//! name (`Differs`), it is compared with that object's row as a row in a part would be; one held as the same line as
//! its twin is what its twin is against that object.
//! An object that cannot be read is never read again (its rows unproven, and one finding `unproven` naming it, no
//! key; a watermark its footer would give comes from the objects' names), and stalls nothing; what makes an object
//! unreadable is decided by the error's kind (`ledger::is_unreadable`, Dec 5, 2026): bytes fetched that do not
//! decode, or permission denied on the get of that one object (a part of mode 000 on a local store). Missing is
//! missing, and every other failure of the store (a timeout, a connection, a 5xx) is UNAVAILABLE, tried again. The
//! read of an object's rows to compare them (since lane S3, every replay whose hash and place match) follows the
//! same model: unreadable, its rows unproven and the object named once, never fetched again; gone since its proofs
//! were read, its rows here unproven and the object named once, its proofs let go so that the next lookup finds it
//! gone (gap or late); any other failure UNAVAILABLE, nothing of the batch counted or recorded. At a `Differs` the
//! object found is read once, keys and rows, before anything is recorded: gone or unreadable, its keys are unproven;
//! any other failure is UNAVAILABLE and the flush is tried again with everything kept. A
//! permission failure of the whole store fails the writes too (the part, the ledger's entry), and no offset is
//! acknowledged before they succeed, so nothing is acknowledged on the strength of it.
//!
//! **What a rank holds in memory for the proof**, beside its buffered rows: per attempt seen, its ledger's state (the
//! files of at most 256 entries, the receipts and findings whole) and the names and ranges of the
//! attempt's objects once listed (with their locations and names as sets and their ranges in order, `Listing`); the proofs of at most two stored objects read (key, hash and place: 96 bytes a row by `size_of` on an Apple M1
//! Pro, Dec 2026, and about 24 more in its index by key: about 60 KB for a part of 500 rows, an estimate; held in
//! `Proofs::recent` across attempts); the decoded rows of one
//! object, only while one batch's row comparisons run (`Ingest::judge`), released at its end (one object at a time:
//! an object's rows are read once for each batch that replays them, never kept from one batch to the next); per row
//! replayed against the buffer, its key, hashes and place, and, unless it is the same line as its twin, a copy of
//! the row (one row), all of it
//! charged to the ingest quota (`Ingest::hold_judgements`; a full quota stores the rank's rows, which settles them) and
//! counted toward `flush_steps`; per stream, the one message read ahead of a batch being taken, charged to the
//! quota once read and read only when the quota has room for a message of that batch's size (`Ingest::run_stream`);
//! and per row received and not acknowledged, kept or counted not newer or dropped, its source, place and hash
//! (`Proofs`'s `unacknowledged`, not charged to the quota), let go of by the acknowledgement that reaches it, at most
//! [`UNACKNOWLEDGED_MAX`] rows a rank (about 712 KiB).
//!
//! Cost: a batch of new rows above the watermark reads nothing more from the store than before; it costs the
//! tiling check (one sort of its units) and one walk of its kept rows' places to make their receipts and to put each
//! among the rows received and not acknowledged (one hash map insert a row; each acknowledgement walks that map once).
//! Only a row at or below the watermark makes a lookup, and only one not in the buffer or the two objects held makes a
//! read of proofs. Since lane S3 every replay whose hash and place match is compared with its twin: the batch's replayed rows
//! through one Parquet round trip, and each stored object they meet read whole once for the batch. Measured in release
//! on an Apple M1 Pro, Dec 5, 2026: a whole-file resend of 200,000 rows of protocol 5's layout with twelve layers
//! (`send --from-start`, 50 lines a batch, the server's defaults: 500 steps or 10 s a part, synced; the machine shared
//! with other work) used 10.2 to 10.8 s of the server's CPU, against 1.5 to 2.3 s before; peak memory 42 to 45 MB
//! against 20 MB; each 500-row part was read whole ten times, once a batch. 100,000 rows with 10,000 scalar-only rows
//! among them: 8.4 s against 1.5 s, 47 MB against 21 MB. An independent review measured more on the same machine
//! under heavier load (records of its own, Dec 5, 2026):
//! 14.1 to 16.7 s against 1.8 to 2.4 s, linear in rows (2.5 s for 50,000, 51.7 s for 800,000 against 8.9 s), and
//! more with larger parts, since each part a batch meets is read whole: 29.6 s against 1.6 s with 5,000 steps a
//! part, 17.2 s against 9.5 s with 50; a live stream of the same rank beside an 800,000-row resend was not held up
//! (its longest wait for an answer was 12.0 s with and without the change).
//!
//! Limits: an object's proofs held in memory are not read again, so a row whose hash or place differs from its proof
//! is a conflict without a read, even if the part was deleted, until a restart or until two other objects have been
//! read since; a replay whose hash and place match reads the object and finds it gone. A receipt holds only places of
//! rows stored or replayed, so a skipped line between two rows of a plain file starts a new range: a source's receipts
//! grow with the number of its skipped lines, which nothing joins. What a batch finds (findings, receipts, objects met
//! gone or unreadable) is staged and applied only when the batch is taken whole (`Staged`, round 2 of lane S3): a
//! batch answered UNAVAILABLE leaves no trace.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use arrow::array::{Array, Int64Array};
use arrow::record_batch::RecordBatch;
use object_store::path::Path;
use tonic::Status;

use super::{BatchMetadata, Ingest, Key, RankBuffer, Refused, Reservation};
use crate::ledger::{Additions, Appended, FileEntry, FileKind, Finding, FindingKind, Ledger, Writer};
use crate::proof::{self, Compared, Place, Verdict, Verdicts};
use crate::storage::{name_seqs, name_steps, Created, ObjectFamily, Outcome, PartProofs};

/// What a batch's metadata says of its proof (`batch_proof`).
#[derive(Clone, Debug, Default)]
pub(super) struct BatchProof {
    pub(super) source_id: Option<Arc<str>>,
    /// Where the batch begins in its source: `start_byte_offset` as the metadata gives it, or, for an empty batch
    /// that names none, the end of the last batch its stream sent; none only for the store question, which is not
    /// checked.
    pub(super) start: Option<i64>,
}

/// A refusal of a batch for its proof: the refusal, and whether it is of the rows themselves (marked so that a
/// folder's reader leaves the line out, as for a key column) or of how the batch was cut (a gap in the batch, not
/// marked: the same lines in another cut are taken).
pub(super) struct ProofRefused {
    pub(super) refused: Refused,
    pub(super) rows: bool,
}

/// `metadata` and `batch`'s proof, checked (contract points 2, 3 and 6): for version 3, the five proof columns of
/// their types where there are rows, `source_id` as 64 hex digits, `start_byte_offset`, `skipped` readable, and the
/// rows' places with the skipped units tiling `[start_byte_offset, end_byte_offset)` exactly; else a refusal naming the
/// column or key. (Until Dec 6, 2026 a `source_base` could shift the offsets from the places: the folder reader's
/// growing positions, gone, and no other sender sent one; a key `source_base` is now passed over as any unknown one.) Only a batch that claims no bytes (no rows, nothing skipped, and a start equal to its end) is not
/// checked for its tiling: an empty batch over a range nothing tiles is refused like any other (decided Dec 5, 2026).
/// An empty batch that names no start starts at `accepted`, the end of its stream's last batch taken, and with none
/// is refused naming `start_byte_offset`. Version 3 is the only one `batch_metadata` lets through (since Dec 6, 2026;
/// until then a batch of version 1 or 2 was not checked here).
pub(super) fn batch_proof(
    batch: &RecordBatch,
    metadata: &BatchMetadata,
    accepted: Option<i64>,
) -> Result<BatchProof, ProofRefused> {
    let mut checked = BatchProof {
        source_id: None,
        start: metadata.start_byte_offset,
    };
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
        if !proof::is_source_id(source_id) {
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
    let start = match metadata.start_byte_offset {
        None if rows == 0 && skipped.is_empty() => accepted,
        start => start,
    };
    checked.start = start;
    if let Some(start) = start {
        if start < 0 {
            return Err(refuse(
                "start_byte_offset",
                format!("start_byte_offset {start} is negative; a batch's bytes are offsets of its source file; the batch is refused"),
                false,
            ));
        }
        if end < start {
            return Err(refuse(
                "end_byte_offset",
                format!("end_byte_offset {end} is below start_byte_offset {start}; the batch is refused"),
                false,
            ));
        }
    }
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
    let places = (0..rows).map(|row| columns.as_ref().and_then(|columns| columns.place(row)));
    proof::check_tiling(places, &skipped, start, end).map_err(|reason| {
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
#[derive(Debug)]
pub(super) struct HeldJudgement {
    batch: u64,
    key: i64,
    /// As judged against the buffered row: what it is once that row is stored.
    verdict: Verdict,
    sent: Option<[u8; 32]>,
    /// The buffered row's hash.
    stored: Option<[u8; 32]>,
    place: Option<Place>,
    source: Option<Arc<str>>,
    /// The row sent, copied (one row, not a slice that would keep its batch's message), when it or the buffered row
    /// has no hash: to compare it with another object's row, so that its verdict is the same whichever way round the
    /// comparison runs (decided Dec 5, 2026).
    row: Option<RecordBatch>,
    /// The bytes taken from the quota for it (`Ingest::hold_judgements`), given back when it is settled or let go.
    charge: Reservation,
}

impl HeldJudgement {
    /// What it holds in memory: itself and its copied row.
    fn bytes(&self) -> usize {
        std::mem::size_of::<HeldJudgement>()
            + self
                .row
                .as_ref()
                .and_then(|row| super::batch_bytes(row).ok())
                .unwrap_or(0)
    }
}

/// What waits with a part or scalars object in the buffer: its batches, its rows' receipts, and
/// the rows judged against it (`HeldJudgement`). Settled by `Ingest::object_created`.
#[derive(Default)]
pub(super) struct Buffered {
    batches: Vec<BatchInfo>,
    receipts: Vec<(Arc<str>, Receipt)>,
    held: Vec<HeldJudgement>,
}

impl Buffered {
    /// Gives back to the quota what its held rows took, once they are settled.
    fn release(&mut self) {
        for held in &mut self.held {
            held.charge.release();
        }
    }
}

/// The rows held against a rank's buffer (both families), which count toward `flush_steps` (decided Dec 5, 2026).
pub(super) fn held_rows(buffer: &RankBuffer) -> usize {
    buffer.buffered.held.len() + buffer.scalars.buffered.held.len()
}

/// An object of the attempt as its folder's listing gives it.
struct Listed {
    location: Path,
    family: ObjectFamily,
    range: Option<(i64, i64)>,
    /// The object's size when a HEAD of it gave it (`Ingest::ask_named`), so reading it asks no second HEAD.
    size: Option<u64>,
}

/// Key ranges, each with an id, in order of their first key with the largest last key up to each: the ranges that
/// cover a key are found by a binary search and a walk back that stops where no range before reaches the key. A
/// lookup visits the ranges that cover the key and one more where ranges do not overlap; where a range reaches past
/// the ones after it, the walk goes back to it.
#[derive(Default)]
struct Spans {
    by_first: Vec<(i64, i64, usize)>,
    reach: Vec<i64>,
}

impl Spans {
    fn new(mut ranges: Vec<(i64, i64, usize)>) -> Spans {
        ranges.sort_unstable();
        let mut most = i64::MIN;
        let reach = ranges
            .iter()
            .map(|(_, last, _)| {
                most = most.max(*last);
                most
            })
            .collect();
        Spans {
            by_first: ranges,
            reach,
        }
    }

    /// The places of `by_first` a lookup of `key` visits: from the last range that starts at or before `key` back to
    /// the first whose `reach` is below it.
    fn walk(&self, key: i64) -> std::ops::Range<usize> {
        let end = self.by_first.partition_point(|(first, _, _)| *first <= key);
        let start = self.reach[..end].partition_point(|most| *most < key);
        start..end
    }

    /// The ids of the ranges `first <= key <= last`, in no set order, and how many ranges were visited to find them.
    fn covering(&self, key: i64) -> (impl Iterator<Item = usize> + '_, usize) {
        let walk = self.walk(key);
        let visited = walk.len();
        let found = self.by_first[walk]
            .iter()
            .filter(move |(_, last, _)| *last >= key)
            .map(|(_, _, id)| *id);
        (found, visited)
    }
}

/// An attempt's stored objects as its listing showed them, with those added since (`Ingest::ask_named`, a create)
/// and those found gone taken out; kept with what finds them without visiting every one (decided Dec 11, 2026):
/// their locations and file names as sets, and by family the ranges their names give (`Spans`). An object added
/// after the ranges were put in order waits in `added`, visited by every lookup, until there are more than
/// `ADDED_AT_MOST` of them and the ranges are put in order again; an object taken out puts them in order again at the
/// next lookup. An object whose name gives no range is a candidate for every key of its family, as before.
///
/// Measured on Dec 11, 2026 (`server/tests/ingest/proof/replay_scan.rs`, the names visited counted by a counter
/// added for the run and taken out; a debug build on Apple silicon): a batch of 1,000 rows at or below the watermark
/// against 10,000 parts visited 4,000,000 names before (each row that missed the two objects held visiting every
/// listed object, and a row about to be told late every listed name again and every file the ledger names) and 100
/// after in order, 9,950,000 and 995 in a random order, 30,000,000 and 0 for steps no object holds (6.96 s and 37 ms,
/// with no store request), and against 10,000 parts the listing leaves out and the ledger names, 3,220,312 and 29,748
/// in a random order, 10,592,000 and 36,000 for steps no object holds. The verdicts, offsets, findings and store
/// requests were the same before and after. The count leaves out the ranges put in order again: once at the first
/// lookup, once for each `ADDED_AT_MOST` objects added and once after each object taken out.
#[derive(Default)]
struct Listing {
    entries: Vec<Listed>,
    locations: HashSet<Path>,
    names: HashMap<String, usize>,
    spans: Option<[(Spans, Vec<usize>); 2]>,
    added: Vec<usize>,
    /// How many objects lookups have visited, the ranges walked, the objects whose name gives no range and those
    /// in `added`, summed.
    #[cfg(test)]
    visited: u64,
}

/// How many objects added since the ranges were put in order a lookup visits before they are put in order again.
const ADDED_AT_MOST: usize = 64;

fn file_name(location: &Path) -> String {
    location.filename().unwrap_or_default().to_string()
}

fn family_at(family: ObjectFamily) -> usize {
    match family {
        ObjectFamily::Part => 0,
        ObjectFamily::Scalars => 1,
    }
}

impl Listing {
    fn new(entries: Vec<Listed>) -> Listing {
        let mut listing = Listing::default();
        for listed in entries {
            listing.locations.insert(listed.location.clone());
            *listing.names.entry(file_name(&listed.location)).or_default() += 1;
            listing.entries.push(listed);
        }
        listing
    }

    /// Whether an object of the file name `name` is listed, in any folder.
    fn shows(&self, name: &str) -> bool {
        self.names.contains_key(name)
    }

    /// Adds `listed` unless an object of its location is listed already.
    fn add(&mut self, listed: Listed) {
        if self.locations.insert(listed.location.clone()) {
            *self.names.entry(file_name(&listed.location)).or_default() += 1;
            self.entries.push(listed);
            if self.spans.is_some() {
                self.added.push(self.entries.len() - 1);
                if self.added.len() > ADDED_AT_MOST {
                    self.spans = None;
                }
            }
        }
    }

    /// Takes the object at `location` out.
    fn remove(&mut self, location: &Path) {
        if !self.locations.remove(location) {
            return;
        }
        self.entries.retain(|listed| listed.location != *location);
        let name = file_name(location);
        if let Some(count) = self.names.get_mut(&name) {
            *count -= 1;
            if *count == 0 {
                self.names.remove(&name);
            }
        }
        self.spans = None;
    }

    /// The objects of `family` whose name's range covers `key` or gives none, in the listing's order, as
    /// `(location, size)`, but those `skip` says to leave out.
    fn covering(&mut self, family: ObjectFamily, key: i64, skip: impl Fn(&Path) -> bool) -> Vec<(Path, Option<u64>)> {
        let entries = &self.entries;
        if self.spans.is_none() {
            self.added.clear();
        }
        let spans = self.spans.get_or_insert_with(|| {
            let of = |wanted: ObjectFamily| {
                let ranged = entries
                    .iter()
                    .enumerate()
                    .filter(|(_, listed)| listed.family == wanted)
                    .filter_map(|(at, listed)| listed.range.map(|(first, last)| (first, last, at)))
                    .collect();
                let open = entries
                    .iter()
                    .enumerate()
                    .filter(|(_, listed)| listed.family == wanted && listed.range.is_none())
                    .map(|(at, _)| at)
                    .collect();
                (Spans::new(ranged), open)
            };
            [of(ObjectFamily::Part), of(ObjectFamily::Scalars)]
        });
        let (ranged, open) = &spans[family_at(family)];
        let (found, walked) = ranged.covering(key);
        let mut found: Vec<usize> = found.chain(open.iter().copied()).collect();
        found.extend(self.added.iter().copied().filter(|at| {
            let listed = &entries[*at];
            listed.family == family && listed.range.is_none_or(|(first, last)| first <= key && key <= last)
        }));
        #[cfg(test)]
        {
            self.visited += (walked + open.len() + self.added.len()) as u64;
        }
        #[cfg(not(test))]
        let _ = walked;
        found.sort_unstable();
        found
            .into_iter()
            .map(|at| &entries[at])
            .filter(|listed| !skip(&listed.location))
            .map(|listed| (listed.location.clone(), listed.size))
            .collect()
    }
}

/// The files an attempt's ledger names, by name with their family and key range, read once (`Ingest::ask_named`),
/// with their ranges by family as `Spans` over their index in `files` (in name order).
struct Named {
    files: Vec<(String, ObjectFamily, i64, i64)>,
    spans: [Spans; 2],
}

impl Named {
    fn new(named: HashMap<String, (ObjectFamily, i64, i64)>) -> Named {
        let mut files: Vec<(String, ObjectFamily, i64, i64)> = named
            .into_iter()
            .map(|(name, (family, first, last))| (name, family, first, last))
            .collect();
        files.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let of = |wanted: ObjectFamily| {
            Spans::new(
                files
                    .iter()
                    .enumerate()
                    .filter(|(_, file)| file.1 == wanted)
                    .map(|(at, file)| (file.2, file.3, at))
                    .collect(),
            )
        };
        let spans = [of(ObjectFamily::Part), of(ObjectFamily::Scalars)];
        Named { files, spans }
    }

    /// The files of `family` whose range covers `key`, in name order.
    fn covering(&self, family: ObjectFamily, key: i64) -> Vec<&(String, ObjectFamily, i64, i64)> {
        let mut found: Vec<usize> = self.spans[family_at(family)].covering(key).0.collect();
        found.sort_unstable();
        found.into_iter().map(|at| &self.files[at]).collect()
    }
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
    listed: Option<Listing>,
    pending: Additions,
    /// Digests (`ledger::digest`) of the findings recorded by this handle or read with the ledger's state, so that a
    /// finding is not added to the pending entry twice; the ledger dedupes against every finding it holds.
    known: HashSet<[u8; 16]>,
    /// The objects of the attempt fetched and not readable (decided Dec 5, 2026): their rows are unproven.
    unreadable: HashSet<Path>,
    /// The line count of each gzip member taken in part, by source and range, fixed by the first batch that named it.
    members: HashMap<(Arc<str>, i64, i64), i32>,
    /// The files the attempt's ledger names, by name, with their family and key range: read once, at the first row
    /// about to be told gap or late (`Ingest::ask_named`, round 6).
    named: Option<Named>,
    /// Files the ledger names that a HEAD found absent: not asked again (round 6).
    gone: HashSet<String>,
}

/// What a batch being taken found for an attempt, applied to the attempt's state only once the batch is taken whole
/// (`Proofs::commit`) and let go when it fails partway (`abandon`), so that a batch answered UNAVAILABLE leaves no
/// trace (lane S3, Dec 5, 2026, from the review of 764ace6d: a finding recorded for an object met gone at the first
/// object a batch read stayed pending when a later object's read failed, and was written to the create-only ledger
/// though the same batch sent again read replayed whole).
enum Staged {
    Finding(Finding),
    Receipt(Arc<str>, Place),
    /// A gzip member's line count, fixed by the first batch that names it (`check_members`).
    Member(Arc<str>, i64, i64, i32),
    /// An object fetched and found unreadable.
    Unreadable(Path),
    /// An object whose proofs were held and that a fetch found gone: its proofs and listing let go.
    Gone(Path),
    /// A row not kept and counted (not newer, or dropped): its source, place (`[start, end, line]`), hash and stream, among
    /// the rows received and not acknowledged (`Proofs::unacknowledged`).
    Counted(Arc<str>, [i64; 3], [u8; 32], u64),
}

/// The two objects' proofs held in memory for a rank, the newest last.
const RECENT: usize = 2;

/// The counts of the batch being taken, which is not yet counted in an acknowledgement.
const LOOSE: u64 = u64::MAX;

/// A rank's proof state, in its buffer: per attempt, the objects' proofs held, and the counts by batch with the
/// stream that sent each batch and the attempts they touched.
///
/// **Counts are kept per stream** (decided Dec 5, 2026, after the review of the joined tip): a batch's counts, and
/// those of the replays it holds against the buffer, belong to the stream that sent it (`owners`), whenever they
/// settle; an acknowledgement to a stream carries exactly the counts of that stream's batches taken whole, all of
/// which its offset covers (an offset is acknowledged only once every row a stream sent before it is stored, so its
/// batches' counts are settled by then); and a stream that ends forgets only its own counts not yet told
/// ([`forget`]): its rows and findings are stored and recorded all the same, counted in no acknowledgement. Until
/// then a batch of another stream forgot every count so far, while the offset later acknowledged to a stream still
/// covered its earlier batches: two streams of one rank (a sender's old stream and its reconnect, or a live sender and
/// a `send` of a copy of its file) left an honest complete send with rows no count accounted for.
#[derive(Default)]
pub(super) struct Proofs {
    attempts: HashMap<i64, AttemptProof>,
    /// At most [`RECENT`] objects' proofs, of any attempt of the rank.
    recent: VecDeque<Arc<Held>>,
    /// Counts by batch number, and whether that batch was taken whole.
    counts: Vec<(u64, Verdicts, bool)>,
    /// The stream (`AckSender::id`) of each batch numbered and not yet acknowledged or forgotten.
    owners: HashMap<u64, u64>,
    /// The batch being taken, and the last number given.
    current: Option<u64>,
    numbered: u64,
    /// The attempts touched since the last acknowledgements were sent (all those of one flush name the same).
    touched: Vec<i64>,
    /// The lost race was said on stderr.
    lost_said: bool,
    /// What the batch being taken found, by attempt, applied when it is taken whole (`Staged`).
    staged: Vec<(i64, Staged)>,
    /// The rows received and not acknowledged, by source and place (`[start, end, line]`): each row's hash, whether
    /// it was kept (`Ingest::note_kept`, as it is taken, so the rows a batch that fails partway kept are among them) or
    /// counted, not newer or dropped (`Staged::Counted`, once its batch is taken whole). A row not newer, or dropped, is
    /// sent again, and not counted, when its place holds its hash here and the row there was counted, or was kept and
    /// the proof finds the row identical to its twin (`replayed`): see [`sent_again`]; and the stream that sent it. An
    /// acknowledgement to a stream lets go of the rows that end at or before the offset told of that stream and of its
    /// last source (`Proofs::acknowledged_up_to`); a row sent again after it is counted again (`sdk/README.md`, "Rows
    /// that were not newer"). A stream that ends with every batch it sent acknowledged has none left ([`forget`]); the
    /// rows of one that ends before stay until an acknowledgement of their source reaches them, or the bound
    /// ([`UNACKNOWLEDGED_MAX`]) forgets them. A panic's reset, a restart and a run let go of (its rank buffers dropped)
    /// forget them all. Every row forgotten is one whose sending again is counted: over, never under.
    unacknowledged: Received,
    /// The bytes taken from the quota (`Ingest::used`) for `unacknowledged`.
    unacknowledged_charged: Reservation,
}

/// Rows received, by source and place (`[start, end, line]`): each one's hash, whether it was kept, and the stream
/// (`AckSender::id`) whose batch it came in (`Proofs`'s `unacknowledged`).
type Received = HashMap<(Arc<str>, [i64; 3]), ([u8; 32], bool, u64)>;

/// Per-entry charge of `Proofs::unacknowledged` against the ingest quota (entry size plus one control byte).
pub(super) const UNACKNOWLEDGED_ENTRY_BYTES: usize =
    std::mem::size_of::<((Arc<str>, [i64; 3]), ([u8; 32], bool, u64))>() + 1;

/// The default bound on rows received and not acknowledged a rank holds (`Proofs`'s `unacknowledged`): 4,000, eight
/// times the default `flush_steps` (500, `DEFAULT_FLUSH_STEPS`). Scaled up when `IngestConfig::flush_steps` is
/// configured higher (bounded by a quarter of `quota_bytes`), and charged to the ingest quota (`Ingest::used`).
pub(super) const UNACKNOWLEDGED_MAX: usize = 8 * super::DEFAULT_FLUSH_STEPS;

/// Per-rank bound on `Proofs::unacknowledged` for the server's configured `flush_steps` and `quota_bytes`.
pub(super) fn unacknowledged_limit(flush_steps: usize, quota_bytes: usize) -> usize {
    if flush_steps == usize::MAX {
        return UNACKNOWLEDGED_MAX;
    }
    let wanted = 8usize.saturating_mul(flush_steps).max(UNACKNOWLEDGED_MAX);
    let by_quota = (quota_bytes / (4 * UNACKNOWLEDGED_ENTRY_BYTES)).max(UNACKNOWLEDGED_MAX);
    wanted.min(by_quota)
}

/// Puts a row among the rows received and not acknowledged, in place of what its place held when `replace`, else only
/// when its place held nothing; at `limit`, first forgets the rows of the streams opened first.
fn receive(
    received: &mut Received,
    key: (Arc<str>, [i64; 3]),
    row: ([u8; 32], bool, u64),
    replace: bool,
    limit: usize,
) {
    if let Some(held) = received.get_mut(&key) {
        if replace {
            *held = row;
        }
        return;
    }
    if received.len() >= limit {
        let mut by_stream: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
        for (_, _, stream) in received.values() {
            *by_stream.entry(*stream).or_default() += 1;
        }
        let mut left = received.len();
        let mut forgotten = HashSet::new();
        for (stream, rows) in by_stream {
            if left <= limit / 2 {
                break;
            }
            left -= rows;
            forgotten.insert(stream);
        }
        received.retain(|_, (_, _, stream)| !forgotten.contains(stream));
    }
    if received.len() >= received.capacity() {
        let rows = std::mem::take(received);
        *received = HashMap::with_capacity((2 * rows.len()).clamp(16, limit));
        received.extend(rows);
    }
    received.insert(key, row);
}

impl Proofs {
    #[cfg(debug_assertions)]
    pub(super) fn has_attempt(&self, attempt: i64) -> bool {
        self.attempts.contains_key(&attempt)
    }

    /// A batch of the stream `stream` begins to be taken: its number, under which it counts.
    pub(super) fn begin(&mut self, stream: u64) -> u64 {
        self.numbered += 1;
        self.current = Some(self.numbered);
        self.owners.insert(self.numbered, stream);
        self.numbered
    }

    /// The batch being taken was taken whole: its counts join the acknowledgement's.
    #[cfg(test)]
    pub(super) fn commit(&mut self) {
        self.commit_with_limit(UNACKNOWLEDGED_MAX);
    }

    /// The batch being taken was taken whole, bounding `unacknowledged` by `limit`.
    pub(super) fn commit_with_limit(&mut self, limit: usize) {
        let Proofs {
            attempts,
            recent,
            staged,
            unacknowledged,
            ..
        } = self;
        for (attempt, found) in std::mem::take(staged) {
            if let Staged::Counted(source, place, hash, stream) = found {
                receive(unacknowledged, (source, place), (hash, false, stream), false, limit);
                continue;
            }
            let Some(held) = attempts.get_mut(&attempt) else {
                continue;
            };
            match found {
                Staged::Finding(finding) => record(held, Some(finding)),
                Staged::Receipt(source, place) => add_receipt(held, &source, place),
                Staged::Member(source, start, end, lines) => {
                    let member = (source.clone(), start, end);
                    if let std::collections::hash_map::Entry::Vacant(vacant) = held.members.entry(member) {
                        vacant.insert(lines);
                        held.pending.member_lines.entry(source.to_string()).or_default().push([
                            start,
                            end,
                            i64::from(lines),
                        ]);
                    }
                }
                Staged::Unreadable(location) => {
                    held.unreadable.insert(location);
                }
                Staged::Gone(location) => {
                    recent.retain(|object| object.proofs.location != location);
                    if let Some(listed) = held.listed.as_mut() {
                        listed.remove(&location);
                    }
                }
                Staged::Counted(..) => {}
            }
        }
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

    fn touch(&mut self, attempt: i64) {
        if self.touched.last() != Some(&attempt) {
            self.touched.retain(|held| *held != attempt);
            self.touched.push(attempt);
        }
    }

    /// The keys an acknowledgement to the stream `stream` gains (contract point 7): `verdicts` (all seven counts of
    /// that stream's batches taken since its last acknowledgement) and `ledger`, the newest entry of the last attempt
    /// touched (null when it has none), with `ledgers` by attempt when more than one was touched. Then that stream's
    /// counts start again; the attempts touched are let go by [`Proofs::acknowledgements_sent`], once every stream owed
    /// one in the flush is told.
    pub(super) fn acknowledged(&mut self, stream: u64, reply: &mut serde_json::Value) {
        let mut verdicts = Verdicts::default();
        let owners = &self.owners;
        let current = self.current;
        self.counts.retain(|(batch, counts, taken)| {
            let told = *taken && owners.get(batch) == Some(&stream);
            if told {
                verdicts.merge(counts);
            }
            !told && owners.contains_key(batch)
        });
        self.owners
            .retain(|batch, owner| *owner != stream || current == Some(*batch));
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
    }

    /// The acknowledgements of one flush are sent: the attempts touched start again.
    pub(super) fn acknowledgements_sent(&mut self) {
        self.touched.clear();
    }

    /// The stream `stream`, whose last batch named `source`, was acknowledged `offset`: the rows received that end at or
    /// before it, of that stream (whatever their source: every batch it sent before is stored) or of that source (another
    /// stream's, a reconnect's first sending), are no longer unacknowledged.
    pub(super) fn acknowledged_up_to(&mut self, stream: u64, source: Option<&str>, offset: i64) {
        self.unacknowledged.retain(|(of, place), (_, _, sender)| {
            !((*sender == stream || source == Some(&**of)) && place[1] <= offset)
        });
    }

    /// Takes from the quota `used`, or gives back to it, what makes the charge for `unacknowledged` its current size.
    pub(super) fn reconcile_unacknowledged(&mut self, used: &Arc<std::sync::atomic::AtomicUsize>) {
        let now = self.unacknowledged.len().saturating_mul(UNACKNOWLEDGED_ENTRY_BYTES);
        let held = self.unacknowledged_charged.bytes();
        if now > held {
            self.unacknowledged_charged.absorb(Reservation::take(used, now - held));
        } else {
            self.unacknowledged_charged.give_back(held - now);
        }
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

/// The stream `stream` ended before what it sent was acknowledged: its counts not told are forgotten, and its rows
/// waiting in the buffer, and the replays it holds against the buffer, will be stored and recorded (findings and all)
/// but counted in no acknowledgement, since no offset of that stream will be told; its sender sends them again and has
/// them judged then (so a record is never counted both stored and replayed). Other streams' counts are kept. Its rows
/// received and not acknowledged (`Proofs`'s `unacknowledged`) stay, for its sender's next stream: a stream that ended
/// with everything it sent stored and acknowledged has none left, since every row of its batches ends at or before the
/// offset last told it, which let them go (`Proofs::acknowledged_up_to`).
pub(super) fn forget(buffer: &mut RankBuffer, stream: u64) {
    let proofs = &mut buffer.proofs;
    let current = proofs.current;
    let mine: HashSet<u64> = proofs
        .owners
        .iter()
        .filter(|(batch, owner)| **owner == stream && current != Some(**batch))
        .map(|(batch, _)| *batch)
        .collect();
    if mine.is_empty() {
        return;
    }
    proofs.counts.retain(|(batch, _, _)| !mine.contains(batch));
    proofs.owners.retain(|batch, _| !mine.contains(batch));
    for buffered in [&mut buffer.buffered, &mut buffer.scalars.buffered] {
        for info in &mut buffered.batches {
            if mine.contains(&info.batch) {
                info.batch = 0;
            }
        }
        for held in &mut buffered.held {
            if mine.contains(&held.batch) {
                held.batch = 0;
            }
        }
    }
}

/// The batch being taken failed partway (`Ingest::accept`): its counts go, its replays held with the buffer go, and
/// its rows already kept stay in the buffer uncounted (the batch sent again judges them against the buffer). What its
/// held rows took from the quota goes back with them.
pub(super) fn abandon(buffer: &mut RankBuffer) {
    buffer.proofs.staged.clear();
    let Some(batch) = buffer.proofs.current.take() else {
        return;
    };
    buffer.proofs.counts.retain(|(number, _, _)| *number != batch);
    buffer.proofs.owners.remove(&batch);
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
        && additions.member_lines.values().all(Vec::is_empty)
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
    let count = held
        .members
        .get(&(Arc::from(source), place.start, place.end))
        .copied()
        .unwrap_or(place.lines);
    let every = (0..i64::from(count)).all(|line| of_member.binary_search(&line).is_ok());
    if count > 0 && of_member.len() == count as usize && every {
        held.members.remove(&(Arc::from(source), place.start, place.end));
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

/// What a lookup of a key among the attempt's stored objects found (`Ingest::find_stored`).
enum Found {
    /// The key's row: its object's proofs and row.
    At(Arc<Held>, usize),
    /// No object read holds it, and one that cannot be read may: its name.
    Unreadable(String),
    Nothing,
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
/// `at`, the row the object's proofs give for it, is looked at first (an object's proofs are read in its row order, so
/// it is that row unless a row was passed over), and the rows are walked only when it does not hold the key.
fn row_of(rows: &RecordBatch, at: Option<usize>, family: ObjectFamily, attempt: i64, key: i64) -> Option<usize> {
    let keys = keys(rows, family)?;
    let attempts = rows
        .column_by_name("attempt")
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>());
    let holds = |row: usize| {
        keys.is_valid(row)
            && keys.value(row) == key
            && attempts.is_none_or(|attempts| attempts.is_null(row) || attempts.value(row) == attempt)
    };
    match at {
        Some(at) if at < rows.num_rows() && holds(at) => Some(at),
        _ => (0..rows.num_rows()).find(|row| holds(*row)),
    }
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

impl AttemptProof {
    /// The highest last key (step of a part, `seq` of a scalars object) this attempt's ledger names for `family`: its
    /// totals (every file listed, across its checkpoints), its adopted files and the files waiting for its next entry.
    /// No I/O. None when the ledger names no such file (round 6 of lane S2, Dec 5, 2026: the floor of the step and seq
    /// watermarks).
    pub(super) fn named_last(&self, family: ObjectFamily) -> Option<i64> {
        let state = self.ledger.state();
        let (counted, kind) = match family {
            ObjectFamily::Part => (state.totals.part.last, FileKind::Part),
            ObjectFamily::Scalars => (state.totals.scalars.last, FileKind::Scalars),
        };
        state
            .adopt
            .iter()
            .chain(&self.pending.files)
            .filter(|file| file.kind == kind)
            .map(|file| file.last)
            .chain(counted)
            .max()
    }
}

/// The finding of an object of the attempt that cannot be read: unproven, naming it, with no key.
fn object_unproven(attempt: i64, name: String) -> Finding {
    Finding {
        kind: FindingKind::Unproven,
        source_id: None,
        place: None,
        attempt,
        step: None,
        seq: None,
        sent_sha256: None,
        stored_sha256: None,
        file: Some(name),
        reason: None,
    }
}

/// Whether a row not kept (not newer, or dropped) of `source` at `place` with `hash`, judged `verdict`, is sent again
/// (`Proofs::unacknowledged`): its place holds its hash among the rows received and not acknowledged, and the row there
/// was counted, or was kept and this one is its identical replay. A row without a source, place or hash is never sent
/// again: the proof cannot tell it from another, and it is counted.
fn sent_again(
    unacknowledged: &Received,
    source: Option<&Arc<str>>,
    place: Option<Place>,
    hash: Option<[u8; 32]>,
    verdict: Verdict,
) -> bool {
    let (Some(source), Some(place), Some(hash)) = (source, place, hash) else {
        return false;
    };
    unacknowledged
        .get(&(source.clone(), place.triple()))
        .is_some_and(|(held, kept, _)| *held == hash && (!*kept || verdict == Verdict::Replayed))
}

/// Stages a row not kept, counted, of the stream `stream`, among the rows received and not acknowledged, when it has a
/// source, place and hash.
fn stage_counted(
    staged: &mut Vec<(i64, Staged)>,
    attempt: i64,
    stream: u64,
    source: Option<&Arc<str>>,
    place: Option<Place>,
    hash: Option<[u8; 32]>,
) {
    if let (Some(source), Some(place), Some(hash)) = (source, place, hash) {
        staged.push((attempt, Staged::Counted(source.clone(), place.triple(), hash, stream)));
    }
}

/// The stream (`AckSender::id`) of the batch being taken, 0 when none is.
fn stream_of(proofs: &Proofs) -> u64 {
    proofs
        .current
        .and_then(|batch| proofs.owners.get(&batch))
        .copied()
        .unwrap_or(0)
}

/// Records `finding` for the attempt's next entry, once.
fn record(held: &mut AttemptProof, finding: Option<Finding>) {
    if let Some(finding) = finding {
        if held.known.insert(crate::ledger::digest(&finding)) {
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
        let ledger = Ledger::open(&self.storage, &key.0, key.1, attempt, writer)
            .await
            .map_err(|error| {
                Status::unavailable(format!(
                    "cannot open the ledger of {} rank {} attempt {attempt}: {error}",
                    key.0, key.1
                ))
            })?;
        let (orphans, mut unreadable) = ledger.orphans_and_unreadable().await.map_err(|error| {
            Status::unavailable(format!(
                "cannot list the files of {} rank {} attempt {attempt} for its ledger: {error}",
                key.0, key.1
            ))
        })?;
        unreadable.extend(ledger.state().unreadable.iter().cloned());
        let known = ledger.state().findings.iter().map(crate::ledger::digest).collect();
        let members = ledger
            .state()
            .member_lines
            .iter()
            .flat_map(|(source, members)| {
                let source: Arc<str> = Arc::from(source.as_str());
                members
                    .iter()
                    .map(move |member| ((source.clone(), member[0], member[1]), member[2] as i32))
            })
            .collect();
        let folder = self.storage.attempt_dir(&key.0, key.1, attempt);
        let held = vacant.insert(AttemptProof {
            ledger,
            listed: None,
            pending: Additions {
                files: orphans,
                ..Additions::default()
            },
            known,
            unreadable: unreadable
                .iter()
                .map(|name| folder.clone().join(name.as_str()))
                .collect(),
            members,
            named: None,
            gone: HashSet::new(),
        });
        for name in unreadable {
            record(held, Some(object_unproven(attempt, name)));
        }
        Ok(held)
    }

    /// The attempt's part and scalars objects as its folder lists them, kept for the attempt's later lookups. A failure
    /// of the listing is the store's: UNAVAILABLE. Under the fault model of round 6 of lane S2 (Dec 5, 2026) the
    /// files the attempt's ledger names are the truth about what is stored, and a listing may leave out objects that
    /// exist (LocalFileSystem passes over what it cannot stat; a store can shorten a listing): a listing is used to
    /// find what the ledger does not name (orphans, an attempt stored before the ledger), and never alone as the
    /// ground for a gap or a late row (`Ingest::ask_named`). Round 5 compared the listing's count with the ledger's
    /// and walked every checkpoint, asking every named file not listed by name, for each row (15,050 HEADs for one
    /// batch of 50 rows over 300 parts left out of listings, again every batch), and an orphan in the listing made the
    /// count match and hid a missing part; that is gone.
    async fn list_attempt(&self, run: &Key, attempt: i64) -> Result<Vec<Listed>, Status> {
        let folder = self.storage.attempt_dir(&run.0, run.1, attempt);
        let objects = self.storage.list_folder(&folder).await.map_err(status)?;
        Ok(objects
            .into_iter()
            .filter_map(|object| {
                let location = object.location;
                if crate::storage::is_part(&location) {
                    let range = name_steps(&location);
                    Some(Listed {
                        location,
                        family: ObjectFamily::Part,
                        range,
                        size: None,
                    })
                } else if crate::storage::is_scalars(&location) {
                    let range = name_seqs(&location);
                    Some(Listed {
                        location,
                        family: ObjectFamily::Scalars,
                        range,
                        size: None,
                    })
                } else {
                    None
                }
            })
            .collect())
    }

    /// Just before a row would be told late or gap: the files the attempt's ledger names whose key range covers `key`
    /// and which its listing did not show, each asked for by name (HEAD) at most once for the attempt for the server's
    /// life (round 6 of lane S2, Dec 5, 2026). Found: the listing left it out; it is added to the attempt's listing and
    /// its location returned, to be read. Not found: remembered as gone, and the row is gap or late as before. Any
    /// other failure: UNAVAILABLE, nothing remembered. The ledger's files are read once for the attempt, at the first
    /// such row (every checkpoint's, `Ledger::all_files`, with its adopted files and those waiting for its next
    /// entry), and kept as names and key ranges: memory grows with the attempt's files, one entry each.
    async fn ask_named(
        &self,
        run: &Key,
        attempt: i64,
        family: ObjectFamily,
        key: i64,
        held: &mut AttemptProof,
    ) -> Result<Vec<(Path, Option<u64>)>, Status> {
        if held.named.is_none() {
            let mut named: HashMap<String, (ObjectFamily, i64, i64)> = HashMap::new();
            let mut every = held.ledger.all_files().await.map_err(status)?;
            let mut files: Vec<FileEntry> = Vec::new();
            while let Some(file) = futures::StreamExt::next(&mut every).await {
                files.push(file.map_err(status)?);
            }
            drop(every);
            let state = held.ledger.state();
            for file in files.iter().chain(&state.adopt).chain(&held.pending.files) {
                let family = match file.kind {
                    FileKind::Part => ObjectFamily::Part,
                    FileKind::Scalars => ObjectFamily::Scalars,
                };
                named.insert(file.key.clone(), (family, file.first, file.last));
            }
            held.named = Some(Named::new(named));
        }
        let shown = |name: &str| held.listed.as_ref().is_some_and(|listed| listed.shows(name));
        let covering: Vec<(String, (ObjectFamily, i64, i64))> = held
            .named
            .iter()
            .flat_map(|named| named.covering(family, key))
            .filter(|(name, _, _, _)| !shown(name) && !held.gone.contains(name))
            .map(|(name, of, first, last)| (name.clone(), (*of, *first, *last)))
            .collect();
        let folder = self.storage.attempt_dir(&run.0, run.1, attempt);
        let mut found = Vec::new();
        for (name, (family, first, last)) in covering {
            let location = folder.clone().join(name.as_str());
            match self.storage.head(&location).await.map_err(status)? {
                Some(meta) => {
                    held.listed.get_or_insert_with(Listing::default).add(Listed {
                        location: location.clone(),
                        family,
                        range: Some((first, last)),
                        size: Some(meta.size),
                    });
                    found.push((location, Some(meta.size)));
                }
                None => {
                    held.gone.insert(name);
                }
            }
        }
        Ok(found)
    }

    /// The stored twin of `(attempt, key)` among the attempt's stored objects of `family`, if any: its object's proofs
    /// and row. An object listed and gone (deleted from under the server) is dropped from the list. An object fetched
    /// and not readable (`ledger::is_unreadable`, asked of that object's get or decode alone) is kept in the attempt's
    /// `unreadable` and never read again: a key only such an object could hold (its name's range covers it) is
    /// `Found::Unreadable`, whose row is unproven; a failure to fetch (the store down) is UNAVAILABLE, to be tried
    /// again (decided Dec 5, 2026). The attempt's listing is [`Ingest::list_attempt`]'s, kept for the attempt; a key it shows no object for is looked
    /// for among the ledger's files by [`Ingest::ask_named`] before it is called gap or late (round 6).
    async fn find_stored(
        &self,
        run: &Key,
        attempt: i64,
        family: ObjectFamily,
        key: i64,
        held: &mut AttemptProof,
        recent: &mut VecDeque<Arc<Held>>,
    ) -> Result<Found, Status> {
        for object in recent.iter() {
            if object.proofs.family == family {
                if let Some(row) = object.by_key.get(&(attempt, key)) {
                    return Ok(Found::At(object.clone(), *row));
                }
            }
        }
        if held.listed.is_none() {
            held.listed = Some(Listing::new(self.list_attempt(run, attempt).await?));
        }
        let candidates: Vec<(Path, Option<u64>)> = held.listed.as_mut().map_or_else(Vec::new, |listed| {
            listed.covering(family, key, |location| {
                recent.iter().any(|held| held.proofs.location == *location)
            })
        });
        match self.read_candidates(attempt, key, candidates, held, recent).await? {
            Found::Nothing => {}
            found => return Ok(found),
        }
        let named = self.ask_named(run, attempt, family, key, held).await?;
        self.read_candidates(attempt, key, named, held, recent).await
    }

    /// The first of `candidates` (stored objects) that holds `(attempt, key)`, read in turn (`find_stored`).
    async fn read_candidates(
        &self,
        attempt: i64,
        key: i64,
        candidates: Vec<(Path, Option<u64>)>,
        held: &mut AttemptProof,
        recent: &mut VecDeque<Arc<Held>>,
    ) -> Result<Found, Status> {
        let listed = &mut held.listed;
        let unreadable = &mut held.unreadable;
        let mut unreadable_here: Option<String> = None;
        for (location, size) in candidates {
            if unreadable.contains(&location) {
                unreadable_here.get_or_insert_with(|| location.filename().unwrap_or_default().to_string());
                continue;
            }
            let read = match self.storage.part_proofs_sized(&location, size).await {
                Ok(read) => read,
                Err(error) if is_missing(&error) => {
                    if let Some(listed) = listed.as_mut() {
                        listed.remove(&location);
                    }
                    continue;
                }
                Err(error) if crate::ledger::is_unreadable(&location, error.as_ref()) => {
                    unreadable_here.get_or_insert_with(|| location.filename().unwrap_or_default().to_string());
                    unreadable.insert(location);
                    continue;
                }
                Err(error) => return Err(status(error)),
            };
            let object = keep_recent(recent, &location, read);
            if let Some(row) = object.by_key.get(&(attempt, key)) {
                return Ok(Found::At(object.clone(), *row));
            }
        }
        Ok(unreadable_here.map_or(Found::Nothing, Found::Unreadable))
    }

    /// The rows of the stored object `location`, read whole; kept in `read` for the rest of one batch's comparisons
    /// (one object at a time), which its caller drops at the batch's end.
    async fn object_rows(
        &self,
        location: &Path,
        read: &mut Option<(Path, RecordBatch)>,
    ) -> Result<RecordBatch, crate::storage::Error> {
        if let Some((held, rows)) = read.as_ref() {
            if held == location {
                return Ok(rows.clone());
            }
        }
        *read = None;
        let batches = self.storage.read_part(location).await?;
        let schema = batches
            .first()
            .map(|batch| batch.schema())
            .ok_or_else(|| format!("{location} holds no rows to compare"))?;
        let rows = arrow::compute::concat_batches(&schema, &batches)?;
        *read = Some((location.clone(), rows.clone()));
        Ok(rows)
    }

    /// Takes the kept rows `batch` of one attempt, the batch being taken's, into `buffered`: its rows to be counted
    /// `stored` and its receipts to be recorded, once their object is created; and each row with a place and a hash
    /// among the rows received and not acknowledged (`Proofs::unacknowledged`), at once.
    pub(super) fn note_kept(
        &self,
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
        let stream = stream_of(proofs);
        let limit = unacknowledged_limit(self.config.flush_steps, self.config.quota_bytes);
        if let (Some(source), Some(columns)) = (&checked.source_id, proof::proof_columns(batch).ok().flatten()) {
            let mut run: Option<[i64; 2]> = None;
            for row in 0..columns.len() {
                let Some(place) = columns.place(row) else { continue };
                if let Some(hash) = columns.hash(row) {
                    receive(
                        &mut proofs.unacknowledged,
                        (source.clone(), place.triple()),
                        (hash, true, stream),
                        true,
                        limit,
                    );
                }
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
    ) -> Result<Vec<&'static str>, Status> {
        proofs.count(LOOSE, Verdict::Dropped, dropped.len() as u64);
        let mut again = Vec::new();
        if dropped.is_empty() {
            return Ok(again);
        }
        let stream = stream_of(proofs);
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
            let of = attempt;
            let place = columns.as_ref().and_then(|columns| columns.place(row));
            let hash = columns.as_ref().and_then(|columns| columns.hash(row));
            let source = checked.source_id.as_ref();
            if sent_again(&proofs.unacknowledged, source, place, hash, Verdict::Dropped) {
                again.push(reason);
            } else {
                stage_counted(&mut proofs.staged, of, stream, source, place, hash);
            }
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
            self.attempt_proof(key, of, proofs).await?;
            if let Some(finding) = finding {
                proofs.staged.push((of, Staged::Finding(finding)));
            }
        }
        Ok(again)
    }

    /// Records the rows of `sent`, a batch refused for its rows (`said`: a key column missing or of another type, a
    /// negative step, `seq` or attempt), in the ledger of its attempt: each row with a place as a
    /// finding `refused` naming its source, place and hash and the refusal's sentence (`reason`, which names the
    /// column), never its values. A dead letter by reference: Kafka Connect's errant record reporter (KIP-610) names a
    /// failed record's topic, partition and offset with the exception's class and message, and Logstash's dead-letter
    /// entry its reason, the plugin and the time; here the entry's `at_ms` and `writer` say when and by whom. Written
    /// before the refusal is answered: `confirm_refusal` flushes for a refusal that names a column, and `accept` for one that
    /// names none (since Dec 7, 2026; until then such rows waited for the attempt's next entry). Only rows
    /// that will not come again in another cut are recorded: every row of a stream's batch (its sender takes the refused
    /// range as its own and moves past it, `flight.refusal_outcome`), and a folder's batch of one row (`folder`: the
    /// reader halves a refused batch of more, or puts its gzip members' lines alone, and leaves out the line refused
    /// alone). Filed under the sender's attempt, else the rank's; with neither known nothing is recorded, as no ledger
    /// is opened under an attempt only a refused row names (a dropped row's rule). A ledger that cannot be opened
    /// records nothing: the refusal stands, and the next flush says the store's fault. A batch whose proof columns cannot
    /// be read (missing, or not of their types) is refused with nothing recorded, since Dec 6, 2026 by design: it has no
    /// place or hash to record (until then the doc said it was recorded, and the call made for it returned here).
    pub(super) async fn record_refused(
        &self,
        key: &Key,
        sent: &RecordBatch,
        source: Option<&str>,
        sender: Option<i64>,
        said: &Status,
        folder: bool,
    ) {
        if said.code() != tonic::Code::InvalidArgument || (folder && sent.num_rows() != 1) {
            return;
        }
        let Some(attempt) = sender.or_else(|| self.watchdog.owner(key)) else {
            return;
        };
        let Some(columns) = proof::proof_columns(sent).ok().flatten() else {
            return;
        };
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
        let buffer = self.buffer(key);
        let mut buffer = self.hold(&buffer).await;
        let Ok(held) = self.attempt_proof(key, attempt, &mut buffer.proofs).await else {
            return;
        };
        for row in 0..sent.num_rows() {
            let Some(place) = columns.place(row) else { continue };
            let seq = value(&seqs, row);
            record(
                held,
                Some(Finding {
                    kind: FindingKind::Refused,
                    source_id: source.map(String::from),
                    place: Some(place.triple()),
                    attempt,
                    step: value(&steps, row).filter(|_| seq.is_none()),
                    seq,
                    sent_sha256: columns.hash(row).as_ref().map(proof::hex),
                    stored_sha256: None,
                    file: None,
                    reason: Some(said.message().to_string()),
                }),
            );
        }
    }

    /// Judges the rows `rows` of `sent` (one attempt's rows of `family`, at or below its watermark, by their index in
    /// `sent`) on their key (contract point 4). A row whose twin is in the buffer is held with it (`HeldJudgement`);
    /// the others are counted and their findings and widened receipts kept for the attempt's next entry. Returns the
    /// rows held, and how many of `rows` are counted not newer: every one but those sent again ([`sent_again`]).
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
    ) -> Result<(Vec<HeldJudgement>, u64), Status> {
        if rows.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let columns = proof::proof_columns(sent).ok().flatten();
        let Some(sent_keys) = keys(sent, family) else {
            return Ok((Vec::new(), rows.len() as u64));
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
        let stream = stream_of(proofs);
        self.attempt_proof(key, attempt, proofs).await?;
        proofs.touch(attempt);
        let Proofs {
            attempts,
            recent,
            counts,
            current,
            staged,
            unacknowledged,
            ..
        } = &mut *proofs;
        let held = attempts.get_mut(&attempt).expect("opened above");
        let mut holding: Vec<HeldJudgement> = Vec::new();
        let mut holding_rows: Vec<usize> = Vec::new();
        let mut against_buffer: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut judged: Vec<Judged> = Vec::with_capacity(rows.len());
        let mut compare: Vec<(usize, Arc<Held>, usize)> = Vec::new();
        for &row in rows {
            let value = sent_keys.value(row);
            let sent_hash = columns.as_ref().and_then(|columns| columns.hash(row));
            let place = columns.as_ref().and_then(|columns| columns.place(row));
            if let Some((index, at)) = find_held(held_batches, family, value) {
                let buffered_columns = proof::proof_columns(&held_batches[index]).ok().flatten();
                let stored_hash = buffered_columns.as_ref().and_then(|columns| columns.hash(at));
                let stored_place = buffered_columns.as_ref().and_then(|columns| columns.place(at));
                let verdict = match (sent_hash, stored_hash) {
                    (Some(sent_hash), Some(stored_hash)) if sent_hash != stored_hash || place != stored_place => {
                        Verdict::Conflict
                    }
                    _ => Verdict::Unproven,
                };
                if verdict != Verdict::Conflict {
                    against_buffer.push((holding.len(), row, index, at));
                }
                holding_rows.push(row);
                holding.push(HeldJudgement {
                    batch,
                    key: value,
                    verdict,
                    sent: sent_hash,
                    stored: stored_hash,
                    place,
                    source: checked.source_id.clone(),
                    row: None,
                    charge: Reservation::default(),
                });
                continue;
            }
            let found = self.find_stored(key, attempt, family, value, held, recent).await?;
            let (object, at) = match found {
                Found::At(object, at) => (object, at),
                Found::Unreadable(name) => {
                    staged.push((attempt, Staged::Finding(object_unproven(attempt, name.clone()))));
                    judged.push(Judged {
                        row,
                        verdict: Verdict::Unproven,
                        key: value,
                        sent: sent_hash,
                        stored: None,
                        place,
                        file: Some(name),
                    });
                    continue;
                }
                Found::Nothing => {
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
                }
            };
            let proof_row = &object.proofs.rows[at];
            let (stored_hash, stored_place) = (proof_row.sha256, proof_row.place.map(Place::from));
            let verdict = match (sent_hash, stored_hash) {
                (Some(sent_hash), Some(stored_hash)) if sent_hash != stored_hash || place != stored_place => {
                    Verdict::Conflict
                }
                _ => Verdict::Unproven,
            };
            judged.push(Judged {
                row,
                verdict,
                key: value,
                sent: sent_hash,
                stored: stored_hash,
                place,
                file: Some(object.name.clone()),
            });
            if verdict != Verdict::Conflict {
                compare.push((judged.len() - 1, object.clone(), at));
            }
        }
        if !against_buffer.is_empty() {
            let internal = |error: String| Status::internal(error);
            let picked: Vec<usize> = against_buffer.iter().map(|(_, row, _, _)| *row).collect();
            let sent_rows = proof::round_trip(&proof::take_rows(sent, &picked).map_err(internal)?).map_err(internal)?;
            let mut wanted: HashMap<usize, Vec<usize>> = HashMap::new();
            for (_, _, index, at) in &against_buffer {
                wanted.entry(*index).or_default().push(*at);
            }
            let mut twins: HashMap<usize, (RecordBatch, HashMap<usize, usize>)> = HashMap::new();
            for (index, mut ats) in wanted {
                ats.sort_unstable();
                ats.dedup();
                let rows = proof::round_trip(&proof::take_rows(&held_batches[index], &ats).map_err(internal)?)
                    .map_err(internal)?;
                let by_at = ats.iter().enumerate().map(|(position, at)| (*at, position)).collect();
                twins.insert(index, (rows, by_at));
            }
            for (index, (rows, by_at)) in &twins {
                let mine: Vec<(usize, usize, usize)> = against_buffer
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, _, of, _))| of == index)
                    .map(|(position, (slot, _, _, at))| (*slot, by_at[at], position))
                    .collect();
                let pairs: Vec<(usize, usize)> = mine.iter().map(|(_, twin, position)| (*twin, *position)).collect();
                for ((slot, _, _), compared) in mine.iter().zip(proof::compare_pairs(rows, &sent_rows, &pairs)) {
                    holding[*slot].verdict = verdict_of(compared);
                }
            }
        }
        for (judgement, row) in holding.iter_mut().zip(&holding_rows) {
            let same_line =
                judgement.verdict == Verdict::Replayed && judgement.sent.is_some() && judgement.stored.is_some();
            if !same_line {
                judgement.row = Some(proof::take_rows(sent, &[*row]).map_err(Status::internal)?);
            }
        }
        if !compare.is_empty() {
            let picked: Vec<usize> = compare.iter().map(|(index, _, _)| judged[*index].row).collect();
            let internal = |error: String| Status::internal(error);
            let sent_rows = proof::round_trip(&proof::take_rows(sent, &picked).map_err(internal)?).map_err(internal)?;
            let mut read: Option<(Path, RecordBatch)> = None;
            let mut gone: HashSet<Path> = HashSet::new();
            let mut start = 0;
            while start < compare.len() {
                let object = compare[start].1.clone();
                let location = &object.proofs.location;
                let end = start
                    + compare[start..]
                        .iter()
                        .take_while(|(_, other, _)| other.proofs.location == *location)
                        .count();
                let run = start..end;
                start = end;
                if held.unreadable.contains(location) || gone.contains(location) {
                    continue;
                }
                let rows = match self.object_rows(location, &mut read).await {
                    Ok(rows) => rows,
                    Err(error) if is_missing(&error) => {
                        gone.insert(location.clone());
                        staged.push((attempt, Staged::Gone(location.clone())));
                        staged.push((attempt, Staged::Finding(object_unproven(attempt, object.name.clone()))));
                        continue;
                    }
                    Err(error) if crate::ledger::is_unreadable(location, error.as_ref()) => {
                        gone.insert(location.clone());
                        staged.push((attempt, Staged::Unreadable(location.clone())));
                        staged.push((attempt, Staged::Finding(object_unproven(attempt, object.name.clone()))));
                        continue;
                    }
                    Err(error) => return Err(status(error)),
                };
                let mut found: Vec<(usize, (usize, usize))> = Vec::new();
                for position in run {
                    let (index, _, at) = &compare[position];
                    let wanted = &object.proofs.rows[*at];
                    let key = wanted.key.unwrap_or(i64::MIN);
                    if let Some(row) = row_of(&rows, Some(*at), family, wanted.attempt, key) {
                        found.push((*index, (row, position)));
                    }
                }
                let pairs: Vec<(usize, usize)> = found.iter().map(|(_, pair)| *pair).collect();
                for ((index, _), compared) in found.iter().zip(proof::compare_pairs(&rows, &sent_rows, &pairs)) {
                    judged[*index].verdict = verdict_of(compared);
                }
            }
            drop(read);
        }
        let source = checked.source_id.as_ref();
        let mut counted = 0;
        let judgements = holding.iter().map(|held| (held.verdict, held.place, held.sent));
        let others = judged.iter().map(|judged| (judged.verdict, judged.place, judged.sent));
        for (verdict, place, hash) in judgements.chain(others) {
            if !sent_again(unacknowledged, source, place, hash, verdict) {
                counted += 1;
                stage_counted(staged, attempt, stream, source, place, hash);
            }
        }
        for judged in judged {
            if let (Verdict::Replayed, Some(source), Some(place)) = (judged.verdict, &checked.source_id, judged.place) {
                staged.push((attempt, Staged::Receipt(source.clone(), place)));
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
            if let Some(finding) = finding {
                staged.push((attempt, Staged::Finding(finding)));
            }
            proofs_count(counts, *current, batch, judged.verdict);
        }
        let _ = held_buffer;
        Ok((holding, counted))
    }

    /// Checks the line counts a version 3 batch gives the gzip members its rows are in against those the first batch
    /// that named each member gave (decided Dec 5, 2026), and keeps the new ones (in memory and in the attempt's next
    /// entry, `member_lines`). A count that differs is the sentence to refuse the batch with, naming `source_lines`.
    pub(super) async fn check_members(
        &self,
        key: &Key,
        sent: &RecordBatch,
        checked: &BatchProof,
        attempt: i64,
        proofs: &mut Proofs,
    ) -> Result<Result<(), String>, Status> {
        let Some(source) = &checked.source_id else {
            return Ok(Ok(()));
        };
        let Some(columns) = proof::proof_columns(sent).ok().flatten() else {
            return Ok(Ok(()));
        };
        let attempts = sent
            .column_by_name("attempt")
            .and_then(|column| column.as_any().downcast_ref::<Int64Array>());
        let mut seen: HashSet<(i64, i64, i64)> = HashSet::new();
        for row in 0..columns.len() {
            let Some(place) = columns.place(row).filter(|place| place.lines > 1) else {
                continue;
            };
            let of = attempts
                .filter(|attempts| attempts.is_valid(row))
                .map_or(attempt, |attempts| attempts.value(row));
            if !seen.insert((of, place.start, place.end)) {
                continue;
            }
            let held = self.attempt_proof(key, of, proofs).await?;
            let member = (source.clone(), place.start, place.end);
            match held.members.get(&member) {
                Some(&count) if count != place.lines => {
                    return Ok(Err(format!(
                        "the gzip member [{}, {}) of the source is named with {} lines, where a batch before named \
                         {count}; the batch is refused (column source_lines)",
                        place.start, place.end, place.lines
                    )))
                }
                Some(_) => {}
                None => {
                    if received(
                        held,
                        source,
                        Place {
                            line: 0,
                            lines: 1,
                            ..place
                        },
                    ) {
                        continue;
                    }
                    proofs
                        .staged
                        .push((of, Staged::Member(source.clone(), place.start, place.end, place.lines)));
                }
            }
        }
        Ok(Ok(()))
    }

    /// Holds the rows judged against the buffer (`judge`) with the buffered rows of `family`, charging their bytes
    /// to the quota (decided Dec 5, 2026); when the quota cannot take them, the rank's rows are stored now, which settles
    /// every row held with them, these among them, and gives their bytes back.
    pub(super) async fn hold_judgements(
        &self,
        key: &Key,
        family: ObjectFamily,
        mut holding: Vec<HeldJudgement>,
        buffer: &mut RankBuffer,
    ) -> Result<(), Status> {
        if holding.is_empty() {
            return Ok(());
        }
        let bytes: usize = holding.iter().map(HeldJudgement::bytes).sum();
        let reserved = self.reserve(bytes);
        let charged = reserved.is_some();
        if let Some(reserved) = reserved {
            holding[0].charge = reserved;
        }
        let buffered = match family {
            ObjectFamily::Part => &mut buffer.buffered,
            ObjectFamily::Scalars => &mut buffer.scalars.buffered,
        };
        buffered.held.extend(holding);
        if charged {
            return Ok(());
        }
        self.flush(key, buffer).await
    }

    /// What the create of the buffer's part or scalars object found, settled for the proof (contract point 8, and the
    /// coordinator's decision of Dec 5, 2026). `New` lists the object in the attempt's next entry; a `Same` that no
    /// entry lists is listed by `orphans`; for both, the rows are counted `stored`, their receipts become the
    /// attempt's, and the rows held against them are counted as judged (a replay receipted, a conflict or an unproven
    /// row recorded, naming the object). `Differs` (an object of the name holds other rows; nothing written) judges
    /// each buffered and each held row against the object found: the same hash, place and values, replayed and
    /// receipted; another, a conflict; rows that cannot be compared, unproven; a key the object does not hold, late.
    /// Returns whether the rows are stored (not `Differs`). `buffered` is taken only once nothing below can fail, so a
    /// retry keeps it.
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
        if let Some(listed) = held.listed.as_mut() {
            listed.add(Listed {
                location: created.location.clone(),
                family,
                range: Some(range),
                size: None,
            });
        }
        if let Outcome::Differs(refused) = &created.outcome {
            crate::say_err!(
                "tensorquill-server: {} rank {}: {refused}; its rows are judged against the object found there and \
                 recorded in the ledger",
                key.0,
                key.1
            );
            let unread = |error: &crate::storage::Error| {
                is_missing(error) || crate::ledger::is_unreadable(&created.location, error.as_ref())
            };
            let object = match self.storage.part_proofs(&created.location).await {
                Ok(object) => Some(Held::of(&created.location, object)),
                Err(error) if unread(&error) => None,
                Err(error) => return Err(status(error)),
            };
            let rows = match &object {
                Some(_) => match self.storage.read_part(&created.location).await {
                    Ok(batches) => match batches.first().map(|batch| batch.schema()) {
                        Some(schema) => Some(arrow::compute::concat_batches(&schema, &batches).map_err(status)?),
                        None => None,
                    },
                    Err(error) if unread(&error) => None,
                    Err(error) => return Err(status(error)),
                },
                None => None,
            };
            let mut verdicts: Vec<(u64, Verdict)> = Vec::new();
            let mut by_key: HashMap<i64, (Verdict, Option<[u8; 32]>)> = HashMap::new();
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
                    let (verdict, stored) = against_object(
                        object.as_ref(),
                        rows.as_ref(),
                        family,
                        attempt,
                        value,
                        sent,
                        place,
                        Some(&one),
                    );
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
                    by_key.insert(value, (verdict, stored));
                    verdicts.push((info.batch, verdict));
                }
            }
            for judged in &buffered.held {
                let same_line = judged.verdict == Verdict::Replayed && judged.sent.is_some() && judged.stored.is_some();
                let (verdict, stored) = match by_key.get(&judged.key) {
                    Some(&(verdict, stored)) if same_line => (verdict, stored),
                    _ => against_object(
                        object.as_ref(),
                        rows.as_ref(),
                        family,
                        attempt,
                        judged.key,
                        judged.sent,
                        judged.place,
                        judged.row.as_ref(),
                    ),
                };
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
            drop(rows);
            *buffered = Buffered::default();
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
        let mut buffered = std::mem::take(buffered);
        buffered.release();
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
    pub(super) async fn append_ledgers(
        &self,
        key: &Key,
        proofs: &mut Proofs,
        since: &mut Option<std::time::Instant>,
    ) -> Result<(), Status> {
        *since = None;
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
                    *since = Some(std::time::Instant::now());
                    return Err(Status::unavailable(format!(
                        "cannot write the ledger of {} rank {} attempt {attempt}: {error}",
                        key.0, key.1
                    )));
                }
            }
        }
        Ok(())
    }
}

/// The receipt a replay held against the buffer makes once its row is stored: its place.
fn replay_receipt(held: &mut AttemptProof, judged: &HeldJudgement) {
    if let (Some(source), Some(place)) = (&judged.source, judged.place) {
        add_receipt(held, source, place);
    }
}

/// The verdict on a row against the object a `Differs` met under its name (its proofs, and its rows read whole), and
/// that object's hash for the key: another hash or place, a conflict; otherwise the rows compared, values and all
/// (lane S3, Dec 5, 2026), the row sent taken through one Parquet round trip first. A key the object does not hold is
/// late; an object, or rows, that could not be read, or no copy of the row sent, unproven.
#[allow(clippy::too_many_arguments)]
fn against_object(
    object: Option<&Held>,
    rows: Option<&RecordBatch>,
    family: ObjectFamily,
    attempt: i64,
    key: i64,
    sent: Option<[u8; 32]>,
    place: Option<Place>,
    row: Option<&RecordBatch>,
) -> (Verdict, Option<[u8; 32]>) {
    let Some(object) = object else {
        return (Verdict::Unproven, None);
    };
    let Some(&at) = object.by_key.get(&(attempt, key)) else {
        return (Verdict::Late, None);
    };
    let proof_row = &object.proofs.rows[at];
    let stored = proof_row.sha256;
    if let (Some(sent), Some(stored)) = (sent, stored) {
        if sent != stored || place != proof_row.place.map(Place::from) {
            return (Verdict::Conflict, Some(stored));
        }
    }
    let (Some(row), Some(rows)) = (row, rows) else {
        return (Verdict::Unproven, stored);
    };
    let Some(stored_row) = row_of(rows, Some(at), family, attempt, key) else {
        return (Verdict::Unproven, stored);
    };
    let Ok(sent_row) = proof::round_trip(row) else {
        return (Verdict::Unproven, stored);
    };
    let verdict = match proof::compare_rows(rows, stored_row, &sent_row, 0) {
        Compared::Same => Verdict::Replayed,
        Compared::Differs => Verdict::Conflict,
        Compared::Incomparable => Verdict::Unproven,
    };
    (verdict, stored)
}

/// The verdict on a row compared with its stored twin.
fn verdict_of(compared: Compared) -> Verdict {
    match compared {
        Compared::Same => Verdict::Replayed,
        Compared::Differs => Verdict::Conflict,
        Compared::Incomparable => Verdict::Unproven,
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

    /// A small generator of numbers for the cases below (xorshift).
    fn numbers(mut seed: u64) -> impl FnMut(u64) -> u64 {
        move |below| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        }
    }

    /// A lookup in a listing of 100, 1,000 and 10,000 parts of ranges that do not overlap visits at most two of them,
    /// and with objects added since the ranges were put in order, at most those added more; a lookup of the ledger's
    /// files visits at most two.
    #[test]
    fn a_lookup_visits_the_objects_near_its_key_and_not_every_one() {
        for objects in [100i64, 1000, 10_000] {
            let parts = |range: std::ops::Range<i64>| -> Vec<Listed> {
                range
                    .map(|at| Listed {
                        location: Path::from(format!(
                            "runs/r/rank=0/attempt=1/part-{:08}-{:08}.parquet",
                            at * 10,
                            at * 10 + 8
                        )),
                        family: ObjectFamily::Part,
                        range: Some((at * 10, at * 10 + 8)),
                        size: None,
                    })
                    .collect()
            };
            let mut listing = Listing::new(parts(0..objects));
            let keys: Vec<i64> = (0..1000).map(|at| (at * 7919) % (objects * 10)).collect();
            for key in &keys {
                let found = listing.covering(ObjectFamily::Part, *key, |_| false);
                assert_eq!(found.len(), usize::from(key % 10 != 9), "key {key}");
            }
            assert!(
                listing.visited <= 2 * keys.len() as u64,
                "{objects} parts: visited {}",
                listing.visited
            );
            for added in parts(objects..objects + 10) {
                listing.add(added);
            }
            listing.visited = 0;
            for key in &keys {
                listing.covering(ObjectFamily::Part, *key, |_| false);
            }
            assert!(
                listing.visited <= 12 * keys.len() as u64,
                "{objects} parts and 10 added: visited {}",
                listing.visited
            );
            let named: HashMap<String, (ObjectFamily, i64, i64)> = (0..objects)
                .map(|at| (format!("part-{at}"), (ObjectFamily::Part, at * 10, at * 10 + 8)))
                .collect();
            let named = Named::new(named);
            for key in &keys {
                assert!(named.spans[0].walk(*key).len() <= 2, "{objects} files, key {key}");
                assert_eq!(
                    named.covering(ObjectFamily::Part, *key).len(),
                    usize::from(key % 10 != 9)
                );
            }
        }
    }

    /// The objects `Listing::covering` finds for a key are those a scan of every object finds: of the family, a range
    /// that covers the key (ranges overlapping, nested, of one key) or none, in the listing's order, none that `skip`
    /// leaves out; after objects are added (one already listed is not added twice) and taken out, the next lookup finds
    /// what a scan finds; a file name is shown while an object of it is listed. `Named::covering` finds what a scan of
    /// the ledger's files finds. On 500 random listings of up to 40 objects.
    #[test]
    fn the_objects_found_for_a_key_are_those_a_scan_of_every_object_finds() {
        let mut next = numbers(0x9e37_79b9_7f4a_7c15);
        let mut made = 0;
        let mut object = |next: &mut dyn FnMut(u64) -> u64| {
            made += 1;
            let family = if next(3) == 0 {
                ObjectFamily::Scalars
            } else {
                ObjectFamily::Part
            };
            let first = next(50) as i64 - 5;
            let range = (next(8) != 0).then(|| (first, first + next(12) as i64));
            let folder = if next(10) == 0 { "copy/" } else { "" };
            Listed {
                location: Path::from(format!("runs/r/rank=0/attempt=1/{folder}part-{}.parquet", made % 37)),
                family,
                range,
                size: Some(made),
            }
        };
        let scan = |entries: &[Listed], family: ObjectFamily, key: i64, skip: &Path| -> Vec<(Path, Option<u64>)> {
            entries
                .iter()
                .filter(|listed| listed.family == family)
                .filter(|listed| listed.range.is_none_or(|(first, last)| first <= key && key <= last))
                .filter(|listed| listed.location != *skip)
                .map(|listed| (listed.location.clone(), listed.size))
                .collect()
        };
        for _ in 0..500 {
            let mut entries: Vec<Listed> = Vec::new();
            for _ in 0..next(40) {
                let listed = object(&mut next);
                if !entries.iter().any(|other| other.location == listed.location) {
                    entries.push(listed);
                }
            }
            let copy = |listed: &Listed| Listed {
                location: listed.location.clone(),
                family: listed.family,
                range: listed.range,
                size: listed.size,
            };
            let mut listing = Listing::new(entries.iter().map(copy).collect());
            for round in 0..3 {
                let skip = entries
                    .get(next(entries.len() as u64 + 1) as usize)
                    .map_or_else(|| Path::from("none"), |listed| listed.location.clone());
                for key in -8..70 {
                    for family in [ObjectFamily::Part, ObjectFamily::Scalars] {
                        assert_eq!(
                            listing.covering(family, key, |location| *location == skip),
                            scan(&entries, family, key, &skip),
                            "round {round}, key {key}"
                        );
                    }
                }
                for name in (0..37).map(|at| format!("part-{at}.parquet")) {
                    let listed = entries
                        .iter()
                        .any(|listed| listed.location.filename() == Some(name.as_str()));
                    assert_eq!(listing.shows(&name), listed, "{name}");
                }
                for _ in 0..next(4) {
                    let listed = object(&mut next);
                    if !entries.iter().any(|other| other.location == listed.location) {
                        entries.push(copy(&listed));
                    }
                    listing.add(listed);
                }
                for _ in 0..next(4) {
                    if entries.is_empty() {
                        break;
                    }
                    let gone = entries.remove(next(entries.len() as u64) as usize).location;
                    listing.remove(&gone);
                    listing.remove(&gone);
                }
            }
            let named: HashMap<String, (ObjectFamily, i64, i64)> = entries
                .iter()
                .filter_map(|listed| {
                    listed
                        .range
                        .map(|(first, last)| (listed.location.to_string(), (listed.family, first, last)))
                })
                .collect();
            let index = Named::new(named.clone());
            for key in -8..70 {
                for family in [ObjectFamily::Part, ObjectFamily::Scalars] {
                    let mut wanted: Vec<String> = named
                        .iter()
                        .filter(|(_, (of, first, last))| *of == family && *first <= key && key <= *last)
                        .map(|(name, _)| name.clone())
                        .collect();
                    wanted.sort();
                    let found: Vec<String> = index
                        .covering(family, key)
                        .into_iter()
                        .map(|file| file.0.clone())
                        .collect();
                    assert_eq!(found, wanted, "key {key}");
                }
            }
        }
    }

    /// The rows received and not acknowledged stay at or under [`UNACKNOWLEDGED_MAX`] however many streams send rows
    /// and end unacknowledged: at the bound the oldest streams' rows go first, the newest stay, and the map's table does
    /// not grow past what the bound fills. A row forgotten is no longer sent again (it is counted when it comes), and
    /// an entry is the size the bound's bytes are stated with.
    #[test]
    fn the_rows_received_and_not_acknowledged_are_bounded_oldest_streams_forgotten_first() {
        assert_eq!(std::mem::size_of::<((Arc<str>, [i64; 3]), ([u8; 32], bool, u64))>(), 88);
        let mut proofs = Proofs::default();
        let source: Arc<str> = Arc::from("a".repeat(64).as_str());
        let mut capacity = 0;
        for stream in 1..=1000u64 {
            for line in 0..100 {
                let place = [(stream as i64) * 1000 + line, (stream as i64) * 1000 + line + 1, 0];
                proofs
                    .staged
                    .push((1, Staged::Counted(source.clone(), place, [stream as u8; 32], stream)));
            }
            proofs.commit();
            assert!(
                proofs.unacknowledged.len() <= UNACKNOWLEDGED_MAX,
                "{}",
                proofs.unacknowledged.len()
            );
            capacity = capacity.max(proofs.unacknowledged.capacity());
        }
        assert!(capacity <= 7168, "the table grew past 8,192 slots: {capacity}");
        let held: HashSet<u64> = proofs.unacknowledged.values().map(|(_, _, stream)| *stream).collect();
        assert!(held.contains(&1000) && !held.contains(&1), "{held:?}");
        let place = |stream: u64| Place {
            start: (stream as i64) * 1000,
            end: (stream as i64) * 1000 + 1,
            line: 0,
            lines: 1,
        };
        let again = |stream: u64| {
            sent_again(
                &proofs.unacknowledged,
                Some(&source),
                Some(place(stream)),
                Some([stream as u8; 32]),
                Verdict::Late,
            )
        };
        assert!(!again(1), "a row forgotten is counted when it comes again");
        assert!(again(1000), "a row of the newest stream is still known");
        let mut proofs = Proofs::default();
        for cycle in 0..1000i64 {
            for line in 0..2000 {
                let place = [cycle * 10_000 + line, cycle * 10_000 + line + 1, 0];
                proofs
                    .staged
                    .push((1, Staged::Counted(source.clone(), place, [1; 32], 7)));
            }
            proofs.commit();
            proofs.acknowledged_up_to(7, None, cycle * 10_000 + 2000);
            assert!(proofs.unacknowledged.is_empty());
            assert!(
                proofs.unacknowledged.capacity() <= 7168,
                "{}",
                proofs.unacknowledged.capacity()
            );
        }
    }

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
        additions.receipts.insert("b".into(), vec![[0, 1]]);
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
        let first = proofs.begin(1);
        proofs.count(first, Verdict::Stored, 5);
        proofs.commit();
        let failed = proofs.begin(1);
        proofs.count(failed, Verdict::Replayed, 3);
        proofs.current = None;
        proofs.counts.retain(|(number, _, _)| *number != failed);
        let mut reply = serde_json::json!({});
        proofs.acknowledged(1, &mut reply);
        assert_eq!(reply["verdicts"]["stored"], 5);
        assert_eq!(reply["verdicts"]["replayed"], 0);
        assert_eq!(reply["verdicts"]["dropped"], 0);
    }

    #[tokio::test]
    async fn named_last_reads_totals_adopt_and_pending_files_per_family() {
        let store = std::sync::Arc::new(object_store::memory::InMemory::new());
        let storage = crate::storage::Storage::new(store, "".into());
        let writer = Writer::of_this_process("store-id").unwrap();
        let entry = |key: &str, kind: FileKind, first: i64, last: i64, adopted: bool| FileEntry {
            key: key.to_string(),
            kind,
            first,
            last,
            rows: 1,
            bytes: 1,
            hashed: true,
            adopted,
        };
        let mut ledger = Ledger::open(&storage, "run-1", 0, 1, writer.clone()).await.unwrap();
        let mut held = AttemptProof {
            ledger,
            listed: None,
            pending: Additions::default(),
            known: HashSet::new(),
            unreadable: HashSet::new(),
            members: HashMap::new(),
            named: None,
            gone: HashSet::new(),
        };
        assert_eq!(held.named_last(ObjectFamily::Part), None);
        assert_eq!(held.named_last(ObjectFamily::Scalars), None);

        held.pending
            .files
            .push(entry("part-neg.parquet", FileKind::Part, -5, -2, false));
        assert_eq!(held.named_last(ObjectFamily::Part), Some(-2));
        assert_eq!(held.named_last(ObjectFamily::Scalars), None);

        let mut committed = Additions::default();
        committed
            .files
            .push(entry("part-000.parquet", FileKind::Part, 0, 10, false));
        committed
            .files
            .push(entry("scalars-000.parquet", FileKind::Scalars, 0, 4, false));
        held.ledger.append(committed).await.unwrap();
        assert_eq!(held.named_last(ObjectFamily::Part), Some(10));
        assert_eq!(held.named_last(ObjectFamily::Scalars), Some(4));

        held.pending
            .files
            .push(entry("scalars-001.parquet", FileKind::Scalars, 5, 19, false));
        assert_eq!(held.named_last(ObjectFamily::Part), Some(10));
        assert_eq!(held.named_last(ObjectFamily::Scalars), Some(19));

        drop(held);
        let store_adopt = std::sync::Arc::new(object_store::memory::InMemory::new());
        let storage_adopt = crate::storage::Storage::new(store_adopt, "".into());
        let step_batch = arrow::record_batch::RecordBatch::try_new(
            std::sync::Arc::new(arrow::datatypes::Schema::new(vec![arrow::datatypes::Field::new(
                "step",
                arrow::datatypes::DataType::Int64,
                false,
            )])),
            vec![std::sync::Arc::new(arrow::array::Int64Array::from(vec![25]))],
        )
        .unwrap();
        storage_adopt
            .write_part("run-2", 0, 1, &[step_batch], 25, 25)
            .await
            .unwrap();
        ledger = Ledger::open(&storage_adopt, "run-2", 0, 1, writer).await.unwrap();
        let adopted_held = AttemptProof {
            ledger,
            listed: None,
            pending: Additions::default(),
            known: HashSet::new(),
            unreadable: HashSet::new(),
            members: HashMap::new(),
            named: None,
            gone: HashSet::new(),
        };
        assert_eq!(adopted_held.named_last(ObjectFamily::Part), Some(25));
        assert_eq!(adopted_held.named_last(ObjectFamily::Scalars), None);
    }
}
