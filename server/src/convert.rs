//! The line-to-row converter of the folder route (`WAVE_AS_CONTRACT.md` section 2): what today's sender
//! makes of each line of a records file, made in Rust, with no I/O beyond the bytes it is given.
//!
//! The reference is the sender's path at the base (Q1 (a)): `flight.read_lines`, then `flight.parse_lines`,
//! then `flight.rows_to_send` against `flight.flight_schema()`. That is what the server stores today when a
//! file is sent with `flight.send_file`, so a folder read and a file sent give one store.
//!
//! - **Lines** (`read_lines`): the bytes before a newline; a last line with no newline is not read, and the
//!   offset stops before it; one line longer than the byte cap is read alone, whole.
//! - **Passed over, not counted**: a blank line (`bytes.strip()` leaves nothing).
//! - **Skipped and counted** (`Converted::lines_skipped`): a line that is not text (`json.loads` cannot
//!   decode it), not JSON, not an object, or an object whose `run_id` is not the file's.
//! - **Left out and counted** (`Converted::lines_left_out`): a record whose `rank`, `attempt` or `step` the
//!   identity check refuses, a record of version 2 that is not a whole scalar-only record, and one whose
//!   `schema_version` no Int32 holds or is not an integer; and a row too large for one column of a batch
//!   (Arrow's 32-bit offsets; see `convert_lines`).
//! - **Sent for the server to count**: a `schema_version` the package does not read keeps it as the row's,
//!   and the server drops and counts it under `unsupported_schema_version` (RS10).
//! - **Moved** (`Converted::moved`): the keys whose value travels in `extra_json` because its column
//!   refuses it by its size or by Arrow, as the sender's `moved` count names them.
//!
//! Every row is protocol 5's layout (`schema`), row `schema_version` 2 for a record version 0, 1 or 2; a batch
//! carries metadata version `BATCH_SCHEMA_VERSION` (`ingest::SCHEMA_VERSIONS`). The JSON reader's rules are in
//! `json`; the mapping is `row`'s; the text columns equal Python's as JSON values, each object's key
//! order kept (section 2.4, Q2 (a)).

mod columns;
pub mod json;
mod row;

use arrow::datatypes::SchemaRef;
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;

pub use json::{same_values, MAX_DEPTH, MAX_INT_DIGITS};

/// The batch metadata version of every batch this converter makes: protocol 5's layout.
pub const BATCH_SCHEMA_VERSION: i64 = 2;
/// The sender's caps on one batch (`flight.BATCH_STEPS`, `flight.BATCH_BYTES`).
pub const SENDER_MAX_LINES: usize = 50;
pub const SENDER_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Protocol 5's layout, the schema of every batch made here: `flight.flight_schema()` field by field.
pub fn schema() -> SchemaRef {
    columns::schema()
}

/// The complete lines at the start of `data`, as `flight.read_lines(path, offset, max_lines, max_bytes)`
/// reads them from a file whose bytes from `offset` are `data`: at most `max_lines` lines, each without its
/// newline, all within the first `max_bytes` bytes, and how many bytes of `data` they take, newlines
/// included (the offset after them is the offset before plus this).
///
/// When the first `max_bytes` bytes hold no newline, one line longer than the cap is read alone, whole, if
/// its newline is in `data`; else nothing is read. A last line with no newline is never read: the writer
/// may be in the middle of it.
pub fn read_lines(data: &[u8], max_lines: usize, max_bytes: usize) -> (Vec<&[u8]>, usize) {
    let window = &data[..data.len().min(max_bytes)];
    let mut lines: Vec<&[u8]> = if window.contains(&b'\n') {
        let mut pieces: Vec<&[u8]> = window.split(|byte| *byte == b'\n').collect();
        pieces.pop(); // the piece after the last newline is not a complete line
        pieces
    } else if window.len() < max_bytes {
        Vec::new()
    } else {
        // One line longer than the cap: read through its newline, if it has come.
        match data[window.len()..].iter().position(|byte| *byte == b'\n') {
            Some(at) => vec![&data[..window.len() + at]],
            None => Vec::new(),
        }
    };
    lines.truncate(max_lines);
    let taken = lines.iter().map(|line| line.len() + 1).sum();
    (lines, taken)
}

/// A line the sender leaves out: its place among the lines given, and the identity field that leaves it
/// out, as the sender names it (`rank`, `attempt`, `step`, `schema_version` or `seq`, or `a key column` for
/// a row too large for Arrow's offsets, as `flight._unheld_key` names a row whose key columns all fit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeftOut {
    pub line: usize,
    pub field: &'static str,
}

/// What the sender makes of some lines: one record batch, and what it counts.
#[derive(Debug)]
pub struct Converted {
    /// The rows, one a record sent, in the lines' order, of `schema`: what ingest takes from a batch of
    /// metadata version `BATCH_SCHEMA_VERSION`. A batch of no row when every line was passed over, skipped
    /// or left out.
    pub batch: RecordBatch,
    /// The step of each training row (a row whose `seq` is null), in row order: the batch's `min_step` and
    /// `max_step` are these, as `rows_to_send` returns them. A scalar-only row's step is not one.
    pub training_steps: Vec<i64>,
    /// Lines skipped (`parse_lines`' count), `lines_skipped` of the rank's entry (Q13).
    pub lines_skipped: u64,
    /// Lines left out (`rows_to_send`' count), `lines_left_out` of the rank's entry (Q13).
    pub lines_left_out: u64,
    /// The lines left out, with the field that left each out.
    pub left_out: Vec<LeftOut>,
    /// `(step, key)` for each key of a row sent whose value travels in `extra_json` because its column
    /// refuses it by its size or by Arrow, in row order and the record's key order (the sender's `moved`).
    pub moved: Vec<(i64, &'static str)>,
    /// The line each row was made from, by its place among the lines given, in row order (lane S2: the folder route
    /// gives each row its line's place and hash, and every other line is skipped).
    pub row_lines: Vec<usize>,
}

/// The lines of a records file of run `run_id`, converted as the sender converts them (see the module).
/// The lines are without their newlines, as `read_lines` gives them.
///
/// **Arrow's 32-bit offsets.** One column of a batch holds at most about 2 GiB of text, and a list or map
/// column about 2^31 items, in all its rows (`columns::ARROW_LIMIT`). Each row's sizes are checked before
/// it is built, so no line panics:
/// - **A row too large alone** (a line read whole past the cap, say) is left out and counted, named
///   `a key column`. The sender does the same (reasoned from pyarrow, not run at 2 GiB): its
///   `from_pylist` refuses the row, alone and again on the strict path (pyarrow 26.0.1's `pa.array` returns
///   a `ChunkedArray` past the limit, which `RecordBatch.from_arrays` refuses with a `TypeError`, measured
///   on a small `ChunkedArray`; one value past it is an `ArrowCapacityError`; both are `Exception`s), so
///   `rows_to_send` leaves the line out and `_unheld_key` names `a key column`.
/// - **Rows that fit alone but not together** give `ArrowError::OffsetOverflowError`, where the sender's
///   `rows_to_send` raises out of its last `from_pylist` and its stream fails at that batch. No batch
///   `convert_chunk` reads with a `max_bytes` of 256 MiB or less can do that: a row's text is at most
///   about five times its line (`ensure_ascii` writes a code point of two or four bytes in six or twelve,
///   and `1e15` is `1000000000000000.0`), and a list item takes at least two bytes of its line.
///
/// Any other error is Arrow's refusal of the batch built, which no line gives (the rows are checked as
/// they are made).
pub fn convert_lines<'l>(lines: impl IntoIterator<Item = &'l [u8]>, run_id: &str) -> Result<Converted, ArrowError> {
    convert_lines_within(lines, run_id, columns::ARROW_LIMIT)
}

/// `convert_lines` with `limit` in place of Arrow's: the most bytes of text, and the most items of a list
/// or a map, one column of the batch may hold. Tests give a small one.
fn convert_lines_within<'l>(
    lines: impl IntoIterator<Item = &'l [u8]>,
    run_id: &str,
    limit: usize,
) -> Result<Converted, ArrowError> {
    let mut columns = columns::Columns::new();
    let mut converted = Converted {
        batch: RecordBatch::new_empty(schema()),
        training_steps: Vec::new(),
        lines_skipped: 0,
        lines_left_out: 0,
        left_out: Vec::new(),
        moved: Vec::new(),
        row_lines: Vec::new(),
    };
    for (index, line) in lines.into_iter().enumerate() {
        if json::blank(line) {
            continue;
        }
        let Some((text, surrogates)) = json::decode(line) else {
            converted.lines_skipped += 1;
            continue;
        };
        let record = match json::parse(&text, surrogates) {
            Some(json::Value::Object(entries)) => entries,
            _ => {
                converted.lines_skipped += 1;
                continue;
            }
        };
        let of_this_run = record
            .iter()
            .find(|(key, _)| key.is("run_id"))
            .is_some_and(|(_, value)| value.is_str(run_id));
        if !of_this_run {
            converted.lines_skipped += 1;
            continue;
        }
        match row::make(&record) {
            row::Made::LeftOut(field) => {
                converted.lines_left_out += 1;
                converted.left_out.push(LeftOut { line: index, field });
            }
            row::Made::Row(row, moved) => {
                let sizes = columns::sizes(&row, run_id);
                if sizes.iter().any(|size| *size > limit) {
                    converted.lines_left_out += 1;
                    converted.left_out.push(LeftOut {
                        line: index,
                        field: "a key column",
                    });
                    continue;
                }
                if !columns.has_room(&sizes, limit) {
                    let most = sizes.iter().max().copied().unwrap_or(0);
                    return Err(ArrowError::OffsetOverflowError(most));
                }
                if row.seq.is_none() {
                    converted.training_steps.push(row.step);
                }
                converted.moved.extend(moved.into_iter().map(|key| (row.step, key)));
                columns.push(&row, run_id, &sizes);
                converted.row_lines.push(index);
            }
        }
    }
    if columns.len() > 0 {
        converted.batch = columns.finish()?;
    }
    Ok(converted)
}

/// One read of a records file: the complete lines at the start of `data` (`read_lines`) converted
/// (`convert_lines`), and how many bytes of `data` they took. The bytes are taken whatever their lines
/// held, so a part of lines all skipped still moves the offset.
#[derive(Debug)]
pub struct Chunk {
    pub converted: Converted,
    /// The bytes of `data` the lines took, newlines included: the file's offset moves by this once the
    /// batch's rows are stored (section 1.4). 0 when `data` holds no complete line.
    pub consumed: usize,
    /// How many lines were read, blank ones included.
    pub lines: usize,
}

/// `read_lines(data, max_lines, max_bytes)`, then `convert_lines` on those lines (see both).
pub fn convert_chunk(data: &[u8], run_id: &str, max_lines: usize, max_bytes: usize) -> Result<Chunk, ArrowError> {
    let (lines, consumed) = read_lines(data, max_lines, max_bytes);
    let count = lines.len();
    Ok(Chunk {
        converted: convert_lines(lines, run_id)?,
        consumed,
        lines: count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(rest: &str) -> String {
        format!("{{\"run_id\":\"r\",\"step\":0,{rest}}}")
    }

    #[test]
    fn a_line_too_large_for_one_column_is_left_out_and_the_next_is_read() {
        // A text column, a list's items and a map's names past the limit: each line is left out, named as
        // the sender's `_unheld_key` names a row no key column refuses.
        let long = record(&format!("\"note\":\"{}\"", "a".repeat(80)));
        let list = record(&format!("\"lr\":[{}]", vec!["1"; 70].join(",")));
        let names = record(&format!("\"scalars\":{{\"{}\":1}}", "n".repeat(70)));
        let small = "{\"run_id\":\"r\",\"step\":1}".to_string();
        let lines = [long.as_bytes(), list.as_bytes(), names.as_bytes(), small.as_bytes()];
        let converted = convert_lines_within(lines, "r", 64).unwrap();
        assert_eq!(converted.lines_left_out, 3);
        let named: Vec<(usize, &str)> = converted.left_out.iter().map(|left| (left.line, left.field)).collect();
        assert_eq!(
            named,
            vec![(0, "a key column"), (1, "a key column"), (2, "a key column")]
        );
        assert_eq!(
            (converted.batch.num_rows(), converted.training_steps.clone()),
            (1, vec![1])
        );
        assert!(converted.moved.is_empty());
    }

    #[test]
    fn lines_that_fit_alone_but_not_together_are_an_error_and_no_panic() {
        // Each row's extra_json is 40 bytes; two are 80, past a limit of 64. The sender's rows_to_send raises
        // there (its last from_pylist); this returns Arrow's offset overflow error.
        let line = record(&format!("\"note\":\"{}\"", "a".repeat(29)));
        let error = convert_lines_within([line.as_bytes(), line.as_bytes()], "r", 64).unwrap_err();
        assert!(matches!(error, ArrowError::OffsetOverflowError(_)), "{error}");
        assert_eq!(
            convert_lines_within([line.as_bytes()], "r", 64)
                .unwrap()
                .batch
                .num_rows(),
            1
        );
    }
}
