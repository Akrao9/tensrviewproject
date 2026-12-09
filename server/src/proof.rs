//! The proof that a record sent again is the record stored (lane S2 of wave 1, the contract of Dec 4, 2026): each
//! record's hash and its place in its source, the check that a batch's places leave no gap, and the verdict on a
//! record at or below the stored watermark. Pure: no store, no lock and no I/O here; `ingest.rs` gathers what is
//! stored and calls these.
//!
//! **The columns** a batch of metadata version 3 carries beside the rows, and a part keeps as received:
//! `record_sha256` (FixedSizeBinary(32), nullable), SHA-256 over the record's line without its final newline (the
//! decompressed line of a `.jsonl.gz`), and the place: `source_start`, `source_end` (Int64), `source_line`,
//! `source_lines` (Int32). In a plain file a record's place is its line's byte range, newline included, line 0 of 1;
//! in a gzip file it is the member's range in the file's compressed bytes, the line's index in the member's text
//! and the member's count of lines.
//!
//! **The metadata** of version 3 adds `source_id` (hex SHA-256 of the file's first unit: its first line with its
//! newline for a plain file, as `sdk/tests/fixtures/record_proof/cases.json` has it, or its first member's
//! compressed bytes) and `skipped`, the units the batch does not send as rows: `[start, end]` for a whole unit,
//! `[start, end, line]` for one line of a gzip member. The rows' places and `skipped` tile
//! `[start_byte_offset, end_byte_offset)` exactly ([`check_tiling`]), or the batch is refused whole.
//!
//! **The verdict** on a record at or below the watermark ([`Verdict`]), on its key `(attempt, step)` or
//! `(attempt, seq)`: stored with another hash or place, a conflict, read no further; otherwise the rows themselves are
//! compared ([`compare_rows`], [`compare_pairs`]): the same values, replayed, other values, a conflict, rows that
//! cannot be compared (a column of one name with two types, or a value in a column only one side has), unproven;
//! not stored with its place inside a receipt, a gap; not stored and outside every receipt, late. Until lane S3 (Dec 5, 2026) the rows were compared only where a side had no hash.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, FixedSizeBinaryArray, Int32Array, Int64Array};
use arrow::datatypes::{DataType, Fields, Schema};
use arrow::record_batch::RecordBatch;

pub use crate::storage::{PLACE_COLUMNS, RECORD_SHA256};

/// The batch metadata version that carries the proof.
pub const PROOF_SCHEMA_VERSION: i64 = 3;

/// The five columns of the proof, in the order a batch carries them.
pub const PROOF_COLUMNS: [&str; 5] = [
    RECORD_SHA256,
    PLACE_COLUMNS[0],
    PLACE_COLUMNS[1],
    PLACE_COLUMNS[2],
    PLACE_COLUMNS[3],
];

/// A record's place in its source (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Place {
    pub start: i64,
    pub end: i64,
    pub line: i32,
    pub lines: i32,
}

impl Place {
    /// The place as a finding holds it: `[start, end, line]`.
    pub fn triple(&self) -> [i64; 3] {
        [self.start, self.end, i64::from(self.line)]
    }
}

impl From<crate::storage::ProofPlace> for Place {
    fn from(place: crate::storage::ProofPlace) -> Self {
        Place {
            start: place.start,
            end: place.end,
            line: place.line,
            lines: place.lines,
        }
    }
}

/// What one record at or below the watermark, or above it, was found to be (contract point 4).
///
/// **What `Replayed` proves** (lane S3, Dec 5, 2026): the stored row of the key has the hash and place sent, and the
/// row sent equals it, value by value ([`compare_rows`]). Until then a row whose hash and place equalled the stored
/// ones was replayed on them alone. On the Flight route the server has no line to hash, so both are the sender's word:
/// that proved only that the sender claimed the same line, and a row sent again with the stored hash and place and
/// another value read replayed (the limit decided on Dec 5, 2026, lifted the same day). The hash and place are still
/// the first check; on the folder route the server hashes the line itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Above the watermark: taken to be stored.
    Stored,
    /// Stored with the same hash and place and the same values.
    Replayed,
    /// Stored with another hash, place or value.
    Conflict,
    /// Not stored, its place inside a receipt: the store lost what a receipt says it took.
    Gap,
    /// Not stored, its place outside every receipt.
    Late,
    /// Stored, but the rows cannot be compared (a column of two types, or a value in a column only one side has) or
    /// the stored object cannot be read.
    Unproven,
    /// Not stored: a row of the batch that could not be stored (a key null or unreadable, a version not read).
    Dropped,
}

/// The counts of an acknowledgement's verdicts, every one always present in its JSON.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Verdicts {
    pub stored: u64,
    pub replayed: u64,
    pub conflict: u64,
    pub gap: u64,
    pub late: u64,
    pub unproven: u64,
    pub dropped: u64,
}

impl Verdicts {
    pub fn add(&mut self, verdict: Verdict, rows: u64) {
        match verdict {
            Verdict::Stored => self.stored += rows,
            Verdict::Replayed => self.replayed += rows,
            Verdict::Conflict => self.conflict += rows,
            Verdict::Gap => self.gap += rows,
            Verdict::Late => self.late += rows,
            Verdict::Unproven => self.unproven += rows,
            Verdict::Dropped => self.dropped += rows,
        }
    }

    /// Adds `other`'s counts to these.
    pub fn merge(&mut self, other: &Verdicts) {
        self.stored += other.stored;
        self.replayed += other.replayed;
        self.conflict += other.conflict;
        self.gap += other.gap;
        self.late += other.late;
        self.unproven += other.unproven;
        self.dropped += other.dropped;
    }

    /// `{"stored", "replayed", "conflict", "gap", "late", "unproven", "dropped"}`, all seven.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "stored": self.stored,
            "replayed": self.replayed,
            "conflict": self.conflict,
            "gap": self.gap,
            "late": self.late,
            "unproven": self.unproven,
            "dropped": self.dropped,
        })
    }
}

/// One unit a batch does not send as a row (`skipped` in its metadata).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skipped {
    /// `[start, end]`: a whole line of a plain file, or a whole gzip member.
    Unit { start: i64, end: i64 },
    /// `[start, end, line]`: one line of a gzip member.
    Line { start: i64, end: i64, line: i32 },
}

/// The `skipped` of a batch's metadata: a list of `[start, end]` and `[start, end, line]`; absent or null is
/// none. Anything else is an error that says what.
pub fn parse_skipped(value: Option<&serde_json::Value>) -> Result<Vec<Skipped>, String> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let items = value
        .as_array()
        .ok_or_else(|| "skipped is not a list of [start, end] and [start, end, line]".to_string())?;
    let mut skipped = Vec::with_capacity(items.len());
    for item in items {
        let numbers: Option<Vec<i64>> = item
            .as_array()
            .map(|numbers| numbers.iter().map(serde_json::Value::as_i64).collect())
            .and_then(|numbers: Vec<Option<i64>>| numbers.into_iter().collect());
        match numbers.as_deref() {
            Some([start, end]) => skipped.push(Skipped::Unit {
                start: *start,
                end: *end,
            }),
            Some([start, end, line]) => skipped.push(Skipped::Line {
                start: *start,
                end: *end,
                line: i32::try_from(*line).map_err(|_| format!("skipped holds the line {line}, past an Int32"))?,
            }),
            _ => {
                return Err(format!(
                    "skipped holds {item}, which is neither [start, end] nor [start, end, line]"
                ))
            }
        }
    }
    Ok(skipped)
}

/// The proof columns of a batch as received: the hash and the four place columns, each of its type.
#[derive(Clone, Debug)]
pub struct ProofColumns {
    hashes: FixedSizeBinaryArray,
    starts: Int64Array,
    ends: Int64Array,
    lines: Int32Array,
    counts: Int32Array,
}

impl ProofColumns {
    /// Row `row`'s hash, none where it is null.
    pub fn hash(&self, row: usize) -> Option<[u8; 32]> {
        (!self.hashes.is_null(row)).then(|| {
            let mut hash = [0u8; 32];
            hash.copy_from_slice(self.hashes.value(row));
            hash
        })
    }

    /// Row `row`'s place, none where any of its four columns is null.
    pub fn place(&self, row: usize) -> Option<Place> {
        let null =
            self.starts.is_null(row) || self.ends.is_null(row) || self.lines.is_null(row) || self.counts.is_null(row);
        (!null).then(|| Place {
            start: self.starts.value(row),
            end: self.ends.value(row),
            line: self.lines.value(row),
            lines: self.counts.value(row),
        })
    }

    pub fn len(&self) -> usize {
        self.starts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }
}

/// Why a batch's proof columns cannot be read: the column, and the sentence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnRefused {
    pub column: &'static str,
    pub said: String,
}

/// The proof columns of `batch`: none when it has none of the five (a sender before the proof); an error naming
/// the column when it has some and not all, or one of another type.
pub fn proof_columns(batch: &RecordBatch) -> Result<Option<ProofColumns>, ColumnRefused> {
    let present: Vec<bool> = PROOF_COLUMNS
        .iter()
        .map(|name| batch.column_by_name(name).is_some())
        .collect();
    if present.iter().all(|present| !present) {
        return Ok(None);
    }
    let wanted = [
        DataType::FixedSizeBinary(32),
        DataType::Int64,
        DataType::Int64,
        DataType::Int32,
        DataType::Int32,
    ];
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(5);
    for (name, wanted) in PROOF_COLUMNS.iter().zip(wanted) {
        let Some(column) = batch.column_by_name(name) else {
            return Err(ColumnRefused {
                column: name,
                said: format!("column `{name}` is missing beside the other proof columns; the batch is refused"),
            });
        };
        if *column.data_type() != wanted {
            return Err(ColumnRefused {
                column: name,
                said: format!(
                    "column `{name}` is {}, not {wanted}; the batch is refused",
                    column.data_type()
                ),
            });
        }
        columns.push(column.clone());
    }
    let int64 = |column: &ArrayRef| column.as_any().downcast_ref::<Int64Array>().cloned();
    let int32 = |column: &ArrayRef| column.as_any().downcast_ref::<Int32Array>().cloned();
    let read = || -> Option<ProofColumns> {
        Some(ProofColumns {
            hashes: columns[0].as_any().downcast_ref::<FixedSizeBinaryArray>()?.clone(),
            starts: int64(&columns[1])?,
            ends: int64(&columns[2])?,
            lines: int32(&columns[3])?,
            counts: int32(&columns[4])?,
        })
    };
    read().map(Some).ok_or_else(|| ColumnRefused {
        column: RECORD_SHA256,
        said: "the proof columns cannot be read as their types; the batch is refused".to_string(),
    })
}

/// How one unit of the source is covered in a batch: skipped whole, or line by line.
#[derive(Default)]
struct Cover {
    whole: bool,
    lines: Option<i32>,
    seen: Vec<i32>,
    skipped_lines: usize,
}

/// Whether the rows' places and `skipped` tile `[start, end)` exactly (contract point 3): every unit is a whole
/// unit skipped or a gzip member (or a plain line) whose lines `0..lines` are each a row or a line skipped exactly
/// once, the units joined end to end from `start` to `end` with no hole and no overlap. A unit holding no row is to
/// be skipped whole; a place or unit at a negative byte is none (a source's bytes are offsets of a file). The sentence
/// of the first fault otherwise. A batch's boundaries are never compared with
/// another's: a unit skipped whole says only that this batch sends no row of it, so a later batch may skip whole a
/// gzip member some of whose lines an earlier batch sent as rows (the folder reader claims so a member whose last line
/// it put alone was refused), and the receipts of those lines stand (decided Dec 6, 2026: a skip is no receipt and
/// takes none back).
pub fn check_tiling(
    places: impl IntoIterator<Item = Option<Place>>,
    skipped: &[Skipped],
    start: i64,
    end: i64,
) -> Result<(), String> {
    let mut units: BTreeMap<(i64, i64), Cover> = BTreeMap::new();
    for (row, place) in places.into_iter().enumerate() {
        let place = place.ok_or_else(|| format!("row {row} has no place (a proof column is null there)"))?;
        if place.start < 0 || place.start >= place.end || place.lines < 1 || place.line < 0 || place.line >= place.lines
        {
            return Err(format!(
                "row {row} has the place [{}, {}) line {} of {}, which no unit can be",
                place.start, place.end, place.line, place.lines
            ));
        }
        let cover = units.entry((place.start, place.end)).or_default();
        if cover.whole {
            return Err(format!(
                "row {row} is in [{}, {}), which is skipped whole",
                place.start, place.end
            ));
        }
        if cover.lines.is_some_and(|lines| lines != place.lines) {
            return Err(format!(
                "the rows of [{}, {}) give it {} and {} lines",
                place.start,
                place.end,
                cover.lines.unwrap_or_default(),
                place.lines
            ));
        }
        cover.lines = Some(place.lines);
        cover.seen.push(place.line);
    }
    for item in skipped {
        match *item {
            Skipped::Unit { start: from, end: to } => {
                if from < 0 || from >= to {
                    return Err(format!(
                        "skipped holds the negative, empty or reversed unit [{from}, {to}]"
                    ));
                }
                let cover = units.entry((from, to)).or_default();
                if cover.whole || !cover.seen.is_empty() || cover.skipped_lines > 0 {
                    return Err(format!(
                        "[{from}, {to}) is skipped whole and also sent or skipped by line"
                    ));
                }
                cover.whole = true;
            }
            Skipped::Line {
                start: from,
                end: to,
                line,
            } => {
                if from < 0 || from >= to || line < 0 {
                    return Err(format!("skipped holds [{from}, {to}, {line}], which no line can be"));
                }
                let cover = units.entry((from, to)).or_default();
                if cover.whole {
                    return Err(format!("[{from}, {to}) is skipped whole and also skipped by line"));
                }
                cover.seen.push(line);
                cover.skipped_lines += 1;
            }
        }
    }
    let mut at = start;
    for ((from, to), cover) in &mut units {
        if *from != at {
            return Err(if *from > at {
                format!("bytes {at} to {from} are neither a row's place nor skipped")
            } else {
                format!("[{from}, {to}) overlaps what comes before it, which ends at {at}")
            });
        }
        if !cover.whole {
            let Some(lines) = cover.lines else {
                return Err(format!(
                    "[{from}, {to}) has lines skipped and no row: a unit with no row is skipped whole"
                ));
            };
            cover.seen.sort_unstable();
            // Each of 0..lines once, compared without building that list: `lines` is the sender's word.
            let whole = cover.seen.len() == lines as usize
                && cover.seen.iter().enumerate().all(|(index, line)| *line == index as i32);
            if !whole {
                return Err(format!(
                    "the lines of [{from}, {to}) sent and skipped are {:?}, not each of 0 to {} once",
                    cover.seen,
                    lines - 1
                ));
            }
        }
        at = *to;
    }
    if at != end {
        return Err(format!("the places end at byte {at}, not at the batch's end {end}"));
    }
    Ok(())
}

/// Whether `[start, end)` lies inside one of `ranges` (sorted, joined `[start, end)` ranges, as a ledger holds a
/// source's receipts).
pub fn inside(ranges: &[[i64; 2]], start: i64, end: i64) -> bool {
    let at = ranges.partition_point(|range| range[0] <= start);
    at > 0 && ranges[at - 1][1] >= end
}

/// Whether `text` is a `source_id` as the proof requires one: 64 lowercase hex digits (the SHA-256 of the source's
/// first unit).
pub fn is_source_id(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// `hash` as 64 lowercase hex digits, as `hashlib.sha256(data).hexdigest()` writes it.
pub fn hex(hash: &[u8; 32]) -> String {
    ::hex::encode(hash)
}

/// SHA-256 of `bytes`, by aws-lc-rs's digest (as `object_store`'s `client/crypto.rs` calls it).
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, bytes).as_ref());
    out
}

/// What a comparison of two rows found ([`compare_rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compared {
    Same,
    Differs,
    /// A column of one name with two types, or a value in a column only one side has: the rows cannot be compared.
    Incomparable,
}

/// Compares row `stored_row` of `stored` with row `sent_row` of `sent` (contract point 5), both taken through
/// one Parquet round trip first ([`round_trip`]) so that a row read from a part and one received are of one
/// type: with a column of one name and two types they cannot be compared; otherwise every column but the five of
/// the proof, by name: a column only one side has is the same where that side's value is null, and where it holds a
/// value the rows are two mappings of a line (a sender that gained a typed column for a key the other keeps in
/// `extra_json`) and cannot be compared (since lane S3, Dec 5, 2026; until then
/// they differed); values by Arrow's equality, floats by their bits, so a NaN equals itself and -0.0 is not 0.0, and
/// JSON text as text. The types are all looked at before any value (since lane S3, Dec 5, 2026: until then a
/// value that differed in a column before the one of two types made the rows differ), so rows that cannot be compared
/// are never told to differ. [`compare_pairs`] gives the same answers for many rows at once.
pub fn compare_rows(stored: &RecordBatch, stored_row: usize, sent: &RecordBatch, sent_row: usize) -> Compared {
    let Some(columns) = Columns::of(stored, sent) else {
        return Compared::Incomparable;
    };
    if columns.one_sided(stored_row, sent_row) {
        return Compared::Incomparable;
    }
    for (held, these) in &columns.shared {
        if held.slice(stored_row, 1).to_data() != these.slice(sent_row, 1).to_data() {
            return Compared::Differs;
        }
    }
    Compared::Same
}

/// Each pair `(stored row, sent row)` of `pairs` compared as [`compare_rows`] compares it, the work shared: the
/// columns are matched once, and the rows of the pairs are taken out and put in Arrow's row format
/// (`arrow::row::RowConverter`, whose bytes of two rows are equal exactly when the rows are by Arrow's equality, floats
/// by their bits) once, then compared as bytes. About 5 times less work a row than [`compare_rows`] on rows of
/// protocol 5's layout with twelve layers (measured in release on an Apple M1 Pro, Dec 5, 2026: 18.3 µs a row for
/// `compare_rows`, against 185 µs for 50 rows, 3.7 µs a row). Where the row format cannot hold a column's type, each pair is
/// compared by [`compare_rows`].
pub fn compare_pairs(stored: &RecordBatch, sent: &RecordBatch, pairs: &[(usize, usize)]) -> Vec<Compared> {
    use arrow::row::{RowConverter, SortField};
    let Some(columns) = Columns::of(stored, sent) else {
        return vec![Compared::Incomparable; pairs.len()];
    };
    let one_by_one = || {
        pairs
            .iter()
            .map(|(held, these)| compare_rows(stored, *held, sent, *these))
            .collect()
    };
    let fields: Vec<SortField> = columns
        .shared
        .iter()
        .map(|(held, _)| SortField::new(held.data_type().clone()))
        .collect();
    let Ok(converter) = RowConverter::new(fields) else {
        return one_by_one();
    };
    let take = |side: &[ArrayRef], rows: Vec<u32>| -> Option<Vec<ArrayRef>> {
        let indices = arrow::array::UInt32Array::from(rows);
        side.iter()
            .map(|column| arrow::compute::take(column.as_ref(), &indices, None).ok())
            .collect()
    };
    let held: Vec<ArrayRef> = columns.shared.iter().map(|(held, _)| held.clone()).collect();
    let these: Vec<ArrayRef> = columns.shared.iter().map(|(_, these)| these.clone()).collect();
    let taken = take(&held, pairs.iter().map(|(row, _)| *row as u32).collect())
        .zip(take(&these, pairs.iter().map(|(_, row)| *row as u32).collect()));
    let Some((held, these)) = taken else {
        return one_by_one();
    };
    let converted = converter
        .convert_columns(&held)
        .ok()
        .zip(converter.convert_columns(&these).ok());
    let Some((held, these)) = converted else {
        return one_by_one();
    };
    pairs
        .iter()
        .enumerate()
        .map(|(at, (stored_row, sent_row))| {
            if columns.one_sided(*stored_row, *sent_row) {
                Compared::Incomparable
            } else if held.row(at) != these.row(at) {
                Compared::Differs
            } else {
                Compared::Same
            }
        })
        .collect()
}

/// The first repeated field name in `schema`, if any: `Some((column, None))` when two top-level columns share a name,
/// or `Some((column, Some(field)))` when a nested struct under `column` names a sibling field more than once. Sibling
/// fields are checked per struct so separate `Map` columns may share `entries`, `key` and `value`.
pub(crate) fn duplicate_field_name(schema: &Schema) -> Option<(&str, Option<&str>)> {
    let fields = schema.fields();
    let mut seen = HashSet::with_capacity(fields.len());
    for field in fields.iter() {
        if !seen.insert(field.name().as_str()) {
            return Some((field.name().as_str(), None));
        }
    }
    drop(seen);
    for field in fields.iter() {
        if let Some(nested) = duplicate_in_type(field.data_type()) {
            return Some((field.name().as_str(), Some(nested)));
        }
    }
    None
}

fn duplicate_in_fields(fields: &Fields) -> Option<&str> {
    let mut seen = HashSet::with_capacity(fields.len());
    for field in fields.iter() {
        if !seen.insert(field.name().as_str()) {
            return Some(field.name().as_str());
        }
    }
    drop(seen);
    for field in fields.iter() {
        if let Some(nested) = duplicate_in_type(field.data_type()) {
            return Some(nested);
        }
    }
    None
}

fn duplicate_in_type(data_type: &DataType) -> Option<&str> {
    match data_type {
        DataType::Struct(fields) => duplicate_in_fields(fields),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::Map(field, _) => duplicate_in_type(field.data_type()),
        DataType::Dictionary(_, value) => duplicate_in_type(value),
        DataType::RunEndEncoded(_, value) => duplicate_in_type(value.data_type()),
        _ => None,
    }
}

/// The columns of two batches matched by name for a comparison, the five of the proof left out: those both have
/// (of one type each), and those only one side has.
struct Columns {
    shared: Vec<(ArrayRef, ArrayRef)>,
    only_stored: Vec<ArrayRef>,
    only_sent: Vec<ArrayRef>,
}

impl Columns {
    /// None when the rows cannot be compared: a column of one name with two types, or either side naming a field more
    /// than once (where `column_by_name` would see only the first). (Until Dec 6, 2026 also rows of two layouts,
    /// protocol 4's JSON-text columns against protocol 5's typed ones, which the server no longer takes. Such a pair
    /// is told by [`Columns::one_sided`] where a column only one side has holds a value, as protocol 4's `layers_json`
    /// or protocol 5's `record_version` does on rows a sender wrote; a pair with both of those null is compared on the
    /// columns the two share, a case not run.)
    fn of(stored: &RecordBatch, sent: &RecordBatch) -> Option<Columns> {
        if duplicate_field_name(&stored.schema()).is_some() || duplicate_field_name(&sent.schema()).is_some() {
            return None;
        }
        let mut columns = Columns {
            shared: Vec::new(),
            only_stored: Vec::new(),
            only_sent: Vec::new(),
        };
        let kept = |name: &str| !PROOF_COLUMNS.contains(&name);
        for (at, field) in stored.schema().fields().iter().enumerate() {
            if !kept(field.name()) {
                continue;
            }
            match sent.column_by_name(field.name()) {
                Some(these) if these.data_type() != field.data_type() => return None,
                Some(these) => columns.shared.push((stored.column(at).clone(), these.clone())),
                None => columns.only_stored.push(stored.column(at).clone()),
            }
        }
        for (at, field) in sent.schema().fields().iter().enumerate() {
            if kept(field.name()) && stored.column_by_name(field.name()).is_none() {
                columns.only_sent.push(sent.column(at).clone());
            }
        }
        Some(columns)
    }

    /// Whether a column only one side has holds a value (not null) in the row of that side.
    fn one_sided(&self, stored_row: usize, sent_row: usize) -> bool {
        self.only_stored.iter().any(|column| column.is_valid(stored_row))
            || self.only_sent.iter().any(|column| column.is_valid(sent_row))
    }
}

/// `batch` written as Parquet and read back, as a part's rows are: the types a stored row reads as.
pub fn round_trip(batch: &RecordBatch) -> Result<RecordBatch, String> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::ArrowWriter;
    let said = |error: &dyn std::fmt::Display| format!("rows cannot be taken through Parquet: {error}");
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), None).map_err(|error| said(&error))?;
    writer.write(batch).map_err(|error| said(&error))?;
    writer.close().map_err(|error| said(&error))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes)).map_err(|error| said(&error))?;
    let schema = builder.schema().clone();
    let batches: Vec<RecordBatch> = builder
        .build()
        .map_err(|error| said(&error))?
        .collect::<Result<_, _>>()
        .map_err(|error| said(&error))?;
    arrow::compute::concat_batches(&schema, &batches).map_err(|error| said(&error))
}

/// The rows of `batch` at `rows`, in that order, as one batch.
pub fn take_rows(batch: &RecordBatch, rows: &[usize]) -> Result<RecordBatch, String> {
    let indices = arrow::array::UInt32Array::from(rows.iter().map(|row| *row as u32).collect::<Vec<u32>>());
    let columns: Result<Vec<ArrayRef>, _> = batch
        .columns()
        .iter()
        .map(|column| arrow::compute::take(column.as_ref(), &indices, None))
        .collect();
    let columns = columns.map_err(|error| error.to_string())?;
    RecordBatch::try_new(Arc::clone(&batch.schema()), columns).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(start: i64, end: i64) -> Option<Place> {
        Some(Place {
            start,
            end,
            line: 0,
            lines: 1,
        })
    }

    fn member(start: i64, end: i64, line: i32, lines: i32) -> Option<Place> {
        Some(Place {
            start,
            end,
            line,
            lines,
        })
    }

    /// A place or a skipped unit at a negative byte is no unit, even where it would tile a batch whose start is as
    /// negative (`batch_proof` refuses such a start first; from the review of Dec 6, 2026).
    #[test]
    fn a_place_or_a_unit_at_a_negative_byte_does_not_tile() {
        let row = check_tiling([plain(-10, 0)], &[], -10, 0).unwrap_err();
        assert!(row.contains("which no unit can be"), "{row}");
        let unit = check_tiling([], &[Skipped::Unit { start: -10, end: 0 }], -10, 0).unwrap_err();
        assert!(unit.contains("negative"), "{unit}");
        let line = Skipped::Line {
            start: -10,
            end: 0,
            line: 0,
        };
        assert!(check_tiling([], &[line], -10, 0)
            .unwrap_err()
            .contains("which no line can be"));
    }

    #[test]
    fn plain_lines_and_skipped_lines_tile_the_batch() {
        let skipped = [Skipped::Unit { start: 10, end: 11 }];
        assert_eq!(check_tiling([plain(0, 10), plain(11, 20)], &skipped, 0, 20), Ok(()));
        // Rows out of order still tile: the units are put in order first.
        assert_eq!(check_tiling([plain(11, 20), plain(0, 10)], &skipped, 0, 20), Ok(()));
    }

    #[test]
    fn a_hole_an_overlap_a_short_end_and_a_unit_sent_twice_do_not_tile() {
        let hole = check_tiling([plain(0, 10), plain(11, 20)], &[], 0, 20).unwrap_err();
        assert!(hole.contains("bytes 10 to 11 are neither"), "{hole}");
        let overlap = check_tiling([plain(0, 10), plain(5, 20)], &[], 0, 20).unwrap_err();
        assert!(overlap.contains("overlaps"), "{overlap}");
        let short = check_tiling([plain(0, 10)], &[], 0, 20).unwrap_err();
        assert!(short.contains("not at the batch's end 20"), "{short}");
        let twice = check_tiling([plain(0, 10), plain(0, 10)], &[], 0, 10).unwrap_err();
        assert!(twice.contains("not each of 0 to 0 once"), "{twice}");
        let late_start = check_tiling([plain(5, 10)], &[], 0, 10).unwrap_err();
        assert!(late_start.contains("bytes 0 to 5"), "{late_start}");
        assert!(check_tiling([None], &[], 0, 10).unwrap_err().contains("has no place"));
    }

    #[test]
    fn a_gzip_member_tiles_when_each_of_its_lines_is_a_row_or_skipped_once() {
        let skipped = [Skipped::Line {
            start: 0,
            end: 50,
            line: 1,
        }];
        assert_eq!(
            check_tiling(
                [member(0, 50, 0, 3), member(0, 50, 2, 3), member(50, 60, 0, 1)],
                &skipped,
                0,
                60
            ),
            Ok(())
        );
        let missing = check_tiling([member(0, 50, 0, 3), member(0, 50, 2, 3)], &[], 0, 50).unwrap_err();
        assert!(missing.contains("[0, 2]"), "{missing}");
        let lines = check_tiling([member(0, 50, 0, 3), member(0, 50, 1, 2)], &[], 0, 50).unwrap_err();
        assert!(lines.contains("3 and 2 lines"), "{lines}");
        let only_skipped = check_tiling([], &skipped, 0, 50).unwrap_err();
        assert!(only_skipped.contains("skipped whole"), "{only_skipped}");
        assert_eq!(check_tiling([], &[Skipped::Unit { start: 0, end: 50 }], 0, 50), Ok(()));
        assert_eq!(check_tiling(Vec::<Option<Place>>::new(), &[], 7, 7), Ok(()));
    }

    #[test]
    fn a_unit_that_claims_more_lines_than_it_has_is_refused_without_holding_them() {
        let refused = check_tiling([member(0, 50, 0, i32::MAX)], &[], 0, 50).unwrap_err();
        assert!(refused.contains("not each of 0 to 2147483646 once"), "{refused}");
    }

    #[test]
    fn skipped_reads_pairs_and_triples_and_refuses_anything_else() {
        let value = serde_json::json!([[0, 5], [5, 9, 2]]);
        assert_eq!(
            parse_skipped(Some(&value)).unwrap(),
            vec![
                Skipped::Unit { start: 0, end: 5 },
                Skipped::Line {
                    start: 5,
                    end: 9,
                    line: 2
                }
            ]
        );
        assert_eq!(parse_skipped(None).unwrap(), vec![]);
        assert_eq!(parse_skipped(Some(&serde_json::Value::Null)).unwrap(), vec![]);
        for bad in [
            serde_json::json!({}),
            serde_json::json!([[1]]),
            serde_json::json!([["a", 2]]),
        ] {
            assert!(parse_skipped(Some(&bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_place_is_inside_a_receipt_only_whole() {
        let receipts = [[0, 100], [200, 300]];
        assert!(inside(&receipts, 0, 100));
        assert!(inside(&receipts, 210, 220));
        assert!(!inside(&receipts, 90, 110));
        assert!(!inside(&receipts, 100, 101));
        assert!(!inside(&[], 0, 1));
    }

    /// The standard's examples (FIPS 180-4's companion, NIST's "SHA-256" example document) and the empty message.
    #[test]
    fn the_hash_is_fips_180_4_s() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            hex(&sha256(&vec![b'a'; 1_000_000])),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn duplicate_field_name_accepts_protocol_5_schema_and_catches_top_level_and_nested_duplicates() {
        use arrow::datatypes::Field;

        assert_eq!(duplicate_field_name(&crate::convert::schema()), None);

        let top = Schema::new(vec![
            Field::new("step", DataType::Int64, false),
            Field::new("ts", DataType::Float64, true),
            Field::new("ts", DataType::Float64, true),
        ]);
        assert_eq!(duplicate_field_name(&top), Some(("ts", None)));

        let nested = Schema::new(vec![Field::new(
            "items",
            DataType::List(Arc::new(Field::new_list_field(
                DataType::Struct(Fields::from(vec![
                    Field::new("x", DataType::Int64, true),
                    Field::new("x", DataType::Int64, true),
                ])),
                true,
            ))),
            true,
        )]);
        assert_eq!(duplicate_field_name(&nested), Some(("items", Some("x"))));
    }

    #[test]
    fn compare_rows_and_compare_pairs_refuse_batches_with_a_repeated_field_name() {
        use arrow::array::Float64Array;
        use arrow::datatypes::Field;

        let stored = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("step", DataType::Int64, false),
                Field::new("loss", DataType::Float64, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![1.0])),
            ],
        )
        .unwrap();
        let sent = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("step", DataType::Int64, false),
                Field::new("loss", DataType::Float64, true),
                Field::new("loss", DataType::Float64, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![1.0])),
                Arc::new(Float64Array::from(vec![999.0])),
            ],
        )
        .unwrap();
        assert_eq!(compare_rows(&stored, 0, &sent, 0), Compared::Incomparable);
        assert_eq!(compare_rows(&sent, 0, &stored, 0), Compared::Incomparable);
        assert_eq!(compare_pairs(&stored, &sent, &[(0, 0)]), vec![Compared::Incomparable]);
    }
}
