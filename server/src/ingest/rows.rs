//! A batch's rows taken apart before they are kept: the scalar-only rows split from the step rows and checked for a
//! `seq` ([`split_scalar_rows`], `drop_scalar_records_without_seq`), the attempts in the order their rows name them
//! ([`attempts_in_row_order`], [`split_by_attempt`]), a negative step or `seq` refusing the batch whole, and the rows
//! newer than an attempt's watermarks ([`keep_new_rows`], [`keep_new_seqs`]); and a refused batch, counted in the rank's
//! status and named to its sender ([`Ingest::batch_refused`], [`Ingest::confirm_refusal`], [`rows_refused`]). What a row
//! must hold to be stored at all, the versions read and the drop and count of the rows that cannot be
//! (`SUPPORTED_ROW_VERSIONS`, `drop_unstorable_rows`, `Ingest::rows_dropped`), stays in the parent, where the SDK's tests
//! read it by text; this module may use it and the parent's types and methods.

use std::sync::atomic::Ordering;
use std::time::Instant;

use arrow::array::{Array, BooleanBuilder, Int32Array, Int64Array, StringArray};
use arrow::compute::filter_record_batch;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use arrow_flight::PutResult;
use tonic::Status;

use super::{
    drop_unstorable_rows, AckSender, BatchMetadata, Comeback, DecodedRows, Dropped, DroppedRows, Ingest, Key, Refused,
    ROWS_REFUSED_COLUMN_KEY, ROWS_REFUSED_KEY,
};
use crate::lock::locked;

impl Ingest {
    /// A batch of `key` that no row of can be read, for its key `column`, was refused (RS10): counted
    /// in the rank's status (`refused_batches`, `refused_batch_keys`). Its stream ends with the
    /// status that names the column, and its sender, which keeps the rows, sends them again from its
    /// offset; a refused batch that begins (`refused_at`: its source and the lowest place of its rows) at or before the
    /// furthest one the rank refused for the same column of that source is those bytes sent again and is not counted again
    /// (`Watchdog::refused`, which remembers at most `REFUSALS_KEPT` places and counts every refusal past them), so the
    /// count is of batches, not of retries. A refusal past those places is counted each time it comes, over and never
    /// under, and for a run let go of it is news like any other: the run comes back, its status is written with the new
    /// count, and it is let go of again once settled (decided Dec 7, 2026: a count kept without bringing the run back
    /// would not reach its status on the store, and one not kept could be under). So a sender that refuses batches of
    /// more sources than are remembered brings its run back at each resend while the run is let go of.
    pub(super) async fn batch_refused(&self, key: &Key, column: &'static str, (source, at): (String, [i64; 2])) {
        // Refused before, of a run let go of: the same bytes sent again (a reader that started again from an offset
        // before them), which is nothing new, and brings nothing back (round 7 of lane FR-4). What the batch made
        // (the rank's buffer) is let go of at the next pass.
        if self.refusal_remembered(key, column, &source, at) {
            locked(&self.residue).insert(key.0.clone());
            return;
        }
        self.told(key, Comeback::Same, || {
            self.watchdog.refused(key, column, &source, at, Instant::now())
        });
    }

    /// Tells the sender, before the status that ends its stream, which bytes were refused for good
    /// (RS10, `DETECTOR_RULES_CONTRACT.md` part 8): one message on the acknowledgement channel,
    /// `{"end_byte_offset": S, "refused": {"start_byte_offset": S, "end_byte_offset": E, "column"},
    /// "store_id"}`, E being the end the refused batch claimed. First everything the rank holds is stored and
    /// acknowledged, so every row the stream sent before the refused batch is stored and told: nothing is
    /// acknowledged past the refused batch, and a sender that takes E as its offset loses no row the server could
    /// have stored.
    ///
    /// S, where the refused bytes begin, is the refused stream's own position (lane S2, round 5, Dec 5, 2026): the last
    /// offset this stream was told (`StreamTally::told`), else the start its first data batch claimed
    /// (`StreamTally::claimed`, the offset its sender saved) when that is below E, else 0. The message's own
    /// `end_byte_offset`, which every sender reads as an acknowledgement, is what this stream was told, else 0: the
    /// server vouches for no byte on a sender's word, and for none it told another stream. Until round 5 a stream that
    /// had been told nothing was named from the offset last told to any stream of the rank, which may be another file's
    /// (a live sender and a `send` of a copy, a sender's old stream): the review met a stream refused from 343, another
    /// stream's offset in another file's bytes, which the SDK's `refusal_outcome` would confirm as an offset of its own
    /// file. Taking the stream's own claim covers what wave AG's rule did (a sender that read a refusal saved its end,
    /// and its next stream's first batch claims to begin there) and RS10's restart rule; a claim is not checked against
    /// what other streams were told. A claim that is not below E is not taken (S is 0).
    ///
    /// One exception reads what other streams of the rank were told, and it holds a sender back and never moves it: when
    /// another stream sending the same source (`source_id`) was
    ///   told an offset at or past E, S is E, an empty range, which confirms nothing (`flight.refusal_outcome`): a
    ///   sender with no offset file that sends the file again from byte 0 is not told that bytes the server holds were
    ///   refused (wave AD's trial). A plain file and its `.jsonl.gz` copy do not share a `source_id` (the SDK hashes
    ///   the first line of the one and the first gzip member of the other), so `told_by_source` covers streams of one
    ///   file in one form: a sender's old stream and its reconnect, or a live sender and a `send` of the same file or
    ///   of a byte-identical copy, whose offsets are offsets of the same bytes.
    ///
    /// Until Dec 6, 2026 a batch of metadata version 1 or 2 could claim no start, and on a stream told nothing it was
    /// named from the last offset told any stream of the rank; version 3, the only one taken now, names its start (an
    /// empty batch that does not is refused unless its stream sent one before).
    ///
    /// A sender confirms the refusal only when S and E are the bytes it sent, so a wrong claim moves nothing. When the
    /// store cannot be written nothing is said, and the sender keeps its offset. `store_id` is there because a sender
    /// reads every message on the channel as an acknowledgement, and the first one names the store it binds to (L3).
    pub(super) async fn confirm_refusal(
        &self,
        key: &Key,
        column: &'static str,
        end_byte_offset: i64,
        source: Option<&str>,
        ack: &AckSender,
    ) {
        let Ok(store_id) = self.store_id().await else {
            return;
        };
        let buffer = self.buffer(key);
        let mut buffer = self.hold(&buffer).await;
        if self.flush(key, &mut buffer).await.is_err() {
            return;
        }
        let told = ack.tally.told.load(Ordering::SeqCst);
        let claimed = ack.tally.claimed.load(Ordering::SeqCst);
        // What the server vouches for is what it told this stream; where the refused bytes begin is that, else the
        // stream's own claim. Only a stream that claims no start, told nothing, is named from what the rank was told.
        let (held, start) = if told >= 0 {
            (told, told)
        } else if (0..end_byte_offset).contains(&claimed) {
            // Held back, never moved on: the server holds this file (its source) past the batch's end, told to another
            // stream of it (a sender with no offset file sending from byte 0), so nothing of the batch is newly refused
            // here: an empty range at its end, which confirms nothing (`flight.refusal_outcome`).
            let held_past = source
                .and_then(|source| buffer.told_by_source.get(source))
                .is_some_and(|told| *told >= end_byte_offset);
            (0, if held_past { end_byte_offset } else { claimed })
        } else {
            (0, 0)
        };
        drop(buffer);
        let reply = serde_json::json!({
            "end_byte_offset": held,
            "refused": {"start_byte_offset": start, "end_byte_offset": end_byte_offset, "column": column},
            "store_id": store_id,
        });
        ack.acknowledge(
            held,
            PutResult {
                app_metadata: reply.to_string().into(),
            },
        );
    }
}

/// The places (start, line) of a batch's rows that have one, in row order: none for a batch without proof columns. The
/// line tells apart the folder reader's lines of one gzip member put alone, whose batches all claim the member's bytes
/// (`members_line_by_line`).
fn places(batch: &RecordBatch) -> Vec<[i64; 2]> {
    crate::proof::proof_columns(batch)
        .ok()
        .flatten()
        .map(|columns| {
            (0..columns.len())
                .filter_map(|row| columns.place(row))
                .map(|place| [place.start, i64::from(place.line)])
                .collect()
        })
        .unwrap_or_default()
}

/// Where a batch begins in its source: the lowest place of its rows (`places`), whatever their order, else the start
/// it claims (or its end).
pub(super) fn begins_at(batch: &RecordBatch, metadata: &BatchMetadata) -> [i64; 2] {
    let lowest = places(batch).into_iter().min();
    lowest.unwrap_or([metadata.start_byte_offset.unwrap_or(metadata.end_byte_offset), 0])
}

/// Where a refused batch begins, as the rank's count of refused batches reads it (`Watchdog::refused`): its
/// `source_id` when valid (64 lowercase hex digits), the empty key when absent/empty, or `"~" + sha256(source_id)`
/// for a non-empty invalid `source_id` (fixed 65 ASCII bytes: never stores sender-chosen raw text, cannot collide with
/// valid 64-hex IDs or `""`, and keeps distinct invalid sources from collapsing into one key), paired with
/// `begins_at`.
pub(super) fn refused_at(batch: &RecordBatch, metadata: &BatchMetadata) -> (String, [i64; 2]) {
    let source = match metadata.source_id.as_deref() {
        None | Some("") => String::new(),
        Some(source) if crate::proof::is_source_id(source) => source.to_string(),
        Some(source) => format!("~{}", crate::proof::hex(&crate::proof::sha256(source.as_bytes()))),
    };
    (source, begins_at(batch, metadata))
}

/// The status of a batch refused for its rows' own content (`decoded_rows`'s `INVALID_ARGUMENT`: a key column
/// missing or of another type, a negative step, seq or attempt), which the same rows sent again unchanged meet again,
/// marked so that a folder's reader can leave them out: `tensorquill-refused: rows`, and the column in
/// `tensorquill-refused-column` when there is one (lane FR-2, round 5). A fault of the server's own is not marked.
pub(super) fn rows_refused(refused: Refused) -> Status {
    let mut status = refused.status;
    if status.code() == tonic::Code::InvalidArgument {
        status
            .metadata_mut()
            .insert(ROWS_REFUSED_KEY, tonic::metadata::MetadataValue::from_static("rows"));
        if let Some(column) = refused.column.and_then(|column| column.parse().ok()) {
            status.metadata_mut().insert(ROWS_REFUSED_COLUMN_KEY, column);
        }
    }
    status
}

/// The column whose non-null value marks a scalar-only row (`WAVE_AL_CONTRACT.md` sections 4.2 to
/// 4.5): a record's `seq`, counted per session from 0. Null on a step row.
pub const SEQ_COLUMN: &str = "seq";

/// The column of protocol 5's layout that holds the record's own version (section 3, Q1 a), and the
/// version of a scalar-only record (section 4.2), whose row carries a `seq`.
const RECORD_VERSION_COLUMN: &str = "record_version";
const SCALAR_RECORD_VERSION: i32 = 2;

/// Marks as not kept the rows whose record is version 2, the scalar-only record, and that carry no
/// `seq` (BUG-02, wave AO): no row of a scalar-only record lacks one, so such a row is a version 2
/// record that is not one (a line with no `"record": "scalars"`). Stored, it would be a training
/// step in a part, of a version every Python reader refuses, so the part could not be read; it is
/// dropped and counted under `seq`, the key it lacks, as a row with a null key is (RS10), and the
/// rest of the batch is stored. Returns how many rows it marked. A batch without a `record_version`
/// column has nothing to mark, and one whose `record_version` is of another
/// type than Int32 is left as it was: nothing of it says a row is a version 2 record. A `seq` of
/// another type than Int64 refuses the batch later (`split_scalar_rows`).
pub(super) fn drop_scalar_records_without_seq(batch: &RecordBatch, keep: &mut [bool]) -> u64 {
    let Some(versions) = batch
        .column_by_name(RECORD_VERSION_COLUMN)
        .and_then(|column| column.as_any().downcast_ref::<Int32Array>())
    else {
        return 0;
    };
    let seqs = batch.column_by_name(SEQ_COLUMN);
    if seqs.is_some_and(|seqs| seqs.data_type() != &DataType::Int64) {
        return 0;
    }
    let mut rows = 0;
    for (row, kept) in keep.iter_mut().enumerate() {
        let scalar_record = versions.is_valid(row) && versions.value(row) == SCALAR_RECORD_VERSION;
        if *kept && scalar_record && seqs.is_none_or(|seqs| seqs.is_null(row)) {
            *kept = false;
            rows += 1;
        }
    }
    rows
}

/// The rows of a batch that can be stored (`drop_unstorable_rows`), and the rows dropped, with the
/// scalar-only rows taken out of them (`split_scalar_rows`): the step rows, the rows dropped, the
/// scalar-only rows if there are any, and the attempts of the rows kept, of both kinds, in the order
/// they first appear in the batch (`attempts_in_row_order`).
type ReadableRows = (RecordBatch, Dropped, Option<RecordBatch>, Vec<i64>, DroppedRows);

fn readable_rows(batch: RecordBatch) -> Result<ReadableRows, Refused> {
    let (batch, dropped, dropped_rows) = drop_unstorable_rows(batch)?;
    let attempts = attempts_in_row_order(&batch);
    let (batch, scalars) = split_scalar_rows(batch)?;
    Ok((batch, dropped, scalars, attempts, dropped_rows))
}

/// The attempts of a batch's rows, each once, in the order they first appear (BUG-07, wave AO): the
/// order the sender's file holds them, which is how the local reader orders a file's attempts. A
/// batch without an `attempt` column (a sender from before attempts) is attempt 0, as
/// `split_by_attempt` takes it. The column is Int64 without nulls here (`drop_unstorable_rows`); a
/// negative attempt is refused by `split_by_attempt` before anything is placed.
fn attempts_in_row_order(batch: &RecordBatch) -> Vec<i64> {
    if batch.num_rows() == 0 {
        return Vec::new();
    }
    let Some(attempts) = batch
        .column_by_name("attempt")
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
    else {
        return vec![0];
    };
    let mut order: Vec<i64> = Vec::new();
    for attempt in attempts.iter().flatten() {
        if order.last() != Some(&attempt) && !order.contains(&attempt) {
            order.push(attempt);
        }
    }
    order
}

/// Takes the scalar-only rows, those whose `seq` is not null, out of a batch (section 4.5): the step
/// rows and, when there are any, the scalar-only rows, each in the batch's own order and schema. A
/// batch without a `seq` column (step 1's sender, a protocol 4 sender), or whose `seq` is null on
/// every row, is all step rows and is returned as it came. A `seq` column of another type than Int64
/// has no row that can be read as either kind: the batch is refused, naming the column, as for a key
/// column (RS10).
fn split_scalar_rows(batch: RecordBatch) -> Result<(RecordBatch, Option<RecordBatch>), Refused> {
    let Some(column) = batch.column_by_name(SEQ_COLUMN) else {
        return Ok((batch, None));
    };
    if column.data_type() != &DataType::Int64 {
        return Err(Refused {
            column: Some(SEQ_COLUMN),
            status: Status::invalid_argument(format!(
                "column `{SEQ_COLUMN}` is {}, not {}; the batch is refused",
                column.data_type(),
                DataType::Int64
            )),
        });
    }
    if column.null_count() == column.len() {
        return Ok((batch, None));
    }
    let internal = |error: arrow::error::ArrowError| Refused {
        column: None,
        status: Status::internal(error.to_string()),
    };
    let scalar = arrow::compute::is_not_null(column).map_err(internal)?;
    let step = arrow::compute::not(&scalar).map_err(internal)?;
    let scalars = filter_record_batch(&batch, &scalar).map_err(internal)?;
    let steps = filter_record_batch(&batch, &step).map_err(internal)?;
    Ok((steps, Some(scalars)))
}

/// Refuses a batch whose scalar-only rows hold a negative `seq`, whole, as `refuse_negative_steps`
/// refuses a negative step: `seq` counts from 0 (section 4.2), so such a row was never written by a
/// session and nothing of the batch is stored, acknowledged or counted.
fn refuse_negative_seqs(scalars: &RecordBatch) -> Result<(), Status> {
    let seqs = scalars
        .column_by_name(SEQ_COLUMN)
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| Status::invalid_argument("column `seq` is missing or of the wrong type"))?;
    match seqs.iter().flatten().find(|seq| *seq < 0) {
        Some(seq) => Err(Status::invalid_argument(format!(
            "column `seq` holds a negative value ({seq}); the batch is refused"
        ))),
        None => Ok(()),
    }
}

/// Refuses a batch that holds a negative `step`, whole, with `invalid_argument`, as `split_by_attempt`
/// refuses one that holds a negative `attempt` (wave AG, section 10 of `WAVE_AF_CONTRACT.md`): nothing
/// of it is stored, acknowledged or counted, and its stream ends. Until then such rows were stored and
/// judged, and the store then held parts that the readers refuse by name (section 1). The column is
/// int64 without nulls here: `drop_unstorable_rows` refused or dropped anything else.
fn refuse_negative_steps(batch: &RecordBatch) -> Result<(), Status> {
    let steps = batch
        .column_by_name("step")
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| Status::invalid_argument("column `step` is missing or of the wrong type"))?;
    match steps.values().iter().find(|step| **step < 0) {
        Some(step) => Err(Status::invalid_argument(format!(
            "column `step` holds a negative value ({step}); the batch is refused"
        ))),
        None => Ok(()),
    }
}

/// Splits a batch into runs of consecutive rows with the same `attempt`. A batch from a
/// sender that predates attempts has no such column and is attempt 0.
fn split_by_attempt(batch: RecordBatch) -> Result<Vec<(i64, RecordBatch)>, Status> {
    let Some(column) = batch.column_by_name("attempt") else {
        return Ok(vec![(0, batch)]);
    };
    let attempts = column
        .as_any()
        .downcast_ref::<Int64Array>()
        .filter(|attempts| attempts.null_count() == 0)
        .ok_or_else(|| Status::invalid_argument("column `attempt` is null or of the wrong type"))?
        .values();
    if attempts.iter().any(|attempt| *attempt < 0) {
        return Err(Status::invalid_argument("column `attempt` holds a negative value"));
    }
    let mut runs = Vec::new();
    let mut start = 0;
    for row in 1..=attempts.len() {
        if row == attempts.len() || attempts[row] != attempts[start] {
            runs.push((attempts[start], batch.slice(start, row - start)));
            start = row;
        }
    }
    Ok(runs)
}

/// Takes a data batch apart (`accept`). Rows that cannot be
/// stored are dropped, and a batch none of whose rows can be read is refused naming its column
/// (RS10). Then the scalar-only rows, those whose `seq` is not null, are taken out before the step
/// watermark is looked at (`WAVE_AL_CONTRACT.md` section 4.5). A negative step, `seq` or attempt
/// refuses the batch whole, with no column named.
pub(super) fn decoded_rows(batch: RecordBatch) -> Result<DecodedRows, Refused> {
    let plain = |status: Status| Refused { column: None, status };
    let (batch, dropped, scalars, attempts, dropped_rows) = readable_rows(batch)?;
    refuse_negative_steps(&batch).map_err(plain)?;
    let scalar_pieces = match scalars {
        Some(scalars) => {
            refuse_negative_steps(&scalars).map_err(plain)?;
            refuse_negative_seqs(&scalars).map_err(plain)?;
            split_by_attempt(scalars).map_err(plain)?
        }
        None => Vec::new(),
    };
    // A batch that held scalar rows only has no step rows left to look at. A batch without them is
    // split as before, whatever it holds.
    let pieces = if !scalar_pieces.is_empty() && batch.num_rows() == 0 {
        Vec::new()
    } else {
        split_by_attempt(batch).map_err(plain)?
    };
    Ok(DecodedRows {
        pieces,
        scalar_pieces,
        dropped,
        attempts,
        dropped_rows,
    })
}

/// The kept rows of a batch, their first and last step, the steps of the rows not kept, and those rows' places in
/// the batch as given (for the proof, `ingest/proving.rs`).
type NewRows = (RecordBatch, i64, i64, Vec<i64>, Vec<usize>);

/// Drops rows whose step is not above `watermark` or above the rows before them. Returns
/// the kept rows with their first and last step, and the step of every row dropped, in order.
pub(super) fn keep_new_rows(key: &Key, batch: RecordBatch, watermark: Option<i64>) -> Result<NewRows, Status> {
    fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T, Status> {
        batch
            .column_by_name(name)
            .filter(|column| column.null_count() == 0)
            .and_then(|column| column.as_any().downcast_ref::<T>())
            .ok_or_else(|| Status::invalid_argument(format!("column `{name}` is missing, null or of the wrong type")))
    }
    let steps: &Int64Array = column(&batch, "step")?;
    let run_ids: &StringArray = column(&batch, "run_id")?;
    let ranks: &Int32Array = column(&batch, "rank")?;
    column::<Int32Array>(&batch, "schema_version")?;
    if run_ids.iter().any(|run_id| run_id != Some(key.0.as_str())) || ranks.values().iter().any(|rank| *rank != key.1) {
        return Err(Status::invalid_argument(
            "a row belongs to another run or rank than the descriptor",
        ));
    }
    let mut mark = watermark;
    let mut first = None;
    let mut discarded = Vec::new();
    let mut discarded_rows = Vec::new();
    let mut keep = BooleanBuilder::with_capacity(steps.len());
    for (row, step) in steps.values().iter().enumerate() {
        let new = mark.is_none_or(|mark| *step > mark);
        if new {
            mark = Some(*step);
            first.get_or_insert(*step);
        } else {
            discarded.push(*step);
            discarded_rows.push(row);
        }
        keep.append_value(new);
    }
    let keep = keep.finish();
    let batch = if keep.true_count() == batch.num_rows() {
        batch
    } else {
        filter_record_batch(&batch, &keep).map_err(|error| Status::internal(error.to_string()))?
    };
    Ok((batch, first.unwrap_or(0), mark.unwrap_or(0), discarded, discarded_rows))
}

/// The kept scalar-only rows of a batch, their first and last `seq`, how many were not kept, and their places in the
/// batch as given.
type NewSeqs = (RecordBatch, i64, i64, u64, Vec<usize>);

/// Drops scalar-only rows whose `seq` is not above `watermark` or above the rows before them
/// (`WAVE_AL_CONTRACT.md` section 4.5), as `keep_new_rows` drops step rows by their step. Returns the
/// kept rows with their first and last `seq`, and how many were dropped. The rows' run and rank must
/// be the descriptor's, as for step rows.
pub(super) fn keep_new_seqs(key: &Key, batch: RecordBatch, watermark: Option<i64>) -> Result<NewSeqs, Status> {
    let run_ids = batch
        .column_by_name("run_id")
        .and_then(|column| column.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| Status::invalid_argument("column `run_id` is missing or of the wrong type"))?;
    let ranks = batch
        .column_by_name("rank")
        .and_then(|column| column.as_any().downcast_ref::<Int32Array>())
        .ok_or_else(|| Status::invalid_argument("column `rank` is missing or of the wrong type"))?;
    if run_ids.iter().any(|run_id| run_id != Some(key.0.as_str())) || ranks.values().iter().any(|rank| *rank != key.1) {
        return Err(Status::invalid_argument(
            "a row belongs to another run or rank than the descriptor",
        ));
    }
    let seqs = batch
        .column_by_name(SEQ_COLUMN)
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
        .filter(|seqs| seqs.null_count() == 0)
        .ok_or_else(|| Status::invalid_argument("column `seq` is missing, null or of the wrong type"))?;
    let mut mark = watermark;
    let mut first = None;
    let mut discarded = 0;
    let mut discarded_rows = Vec::new();
    let mut keep = BooleanBuilder::with_capacity(seqs.len());
    for (row, seq) in seqs.values().iter().enumerate() {
        let new = mark.is_none_or(|mark| *seq > mark);
        if new {
            mark = Some(*seq);
            first.get_or_insert(*seq);
        } else {
            discarded += 1;
            discarded_rows.push(row);
        }
        keep.append_value(new);
    }
    let keep = keep.finish();
    let batch = if keep.true_count() == batch.num_rows() {
        batch
    } else {
        filter_record_batch(&batch, &keep).map_err(|error| Status::internal(error.to_string()))?
    };
    Ok((batch, first.unwrap_or(0), mark.unwrap_or(0), discarded, discarded_rows))
}
