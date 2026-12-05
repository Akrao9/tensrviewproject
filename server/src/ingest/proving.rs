//! The proof on ingest's drop path (lane S2 of wave 1, Dec 2026; the pure rules are `proof.rs`'s, the ledger
//! `ledger.rs`'s): what a rank's buffer keeps of it, the verdict on every row at or below its watermark, and the
//! ledger's append before an acknowledgement.
//!
//! - **Kept rows** (above the watermark) are counted `stored` as they are taken. Their places, joined, wait with them
//!   in the buffer as receipts ([`Buffered`]); they become the attempt's pending receipts only once their part or
//!   scalars object is created (`New`, or `Same`: an earlier put of the same rows), and a part refused as
//!   `Differs` turns them into conflicts instead. A batch of metadata version 1 or 2 has no places: its
//!   `[start, end)` is kept as unplaced.
//! - **Rows at or below the watermark** are judged on their key: first against the buffer (rows not stored yet),
//!   then against the attempt's stored objects, found by the ranges their names give (the attempt's folder is
//!   listed once, at the first need, and the objects this server creates are added to that list), each read for
//!   its key, hash and place columns alone (`Storage::part_proofs`), the last two read kept in memory. A row whose
//!   stored twin or itself has no hash is compared row by row (`proof::compare_rows`), the stored rows of one object
//!   read once for the whole batch; rows of two layouts are `unproven`.
//! - **The ledger** of each attempt is opened at the attempt's first use (`Ledger::open`, and `orphans`, whose
//!   files the next entry lists). A flush appends, per attempt, the files it created (`New` only), the receipts,
//!   the unplaced ranges and the findings, and only then acknowledges. Nothing new to record (rows replayed inside
//!   the receipts, findings already held) writes no entry.
//!
//! Cost: a batch of new rows above the watermark reads nothing more from the store than before; it costs the
//! tiling check (one sort of its units) and one walk of its kept rows' places to join them into receipts. Only a row
//! at or below the watermark makes a lookup, and only one not in the buffer or the two objects held makes a read.
//! Limit: an object held in memory is not read again, so a part deleted from under a running server is still taken
//! as stored until a restart, or until two other objects have been read since.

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
/// their types where there are rows, `source_id` as 64 hex digits, `start_byte_offset`, `skipped` readable, and the
/// rows' places with the skipped units tiling `[start_byte_offset, end_byte_offset)` exactly; else a refusal naming
/// the column or key. A batch of version 1 or 2 is not checked: its proof columns, if it has some, are read where they
/// can be and passed over where they cannot.
pub(super) fn batch_proof(batch: &RecordBatch, metadata: &BatchMetadata) -> Result<BatchProof, ProofRefused> {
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
    if rows == 0 && skipped.is_empty() {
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
    let Some(start) = metadata.start_byte_offset else {
        return Err(refuse(
            "start_byte_offset",
            "a batch of metadata version 3 with rows or skipped units names its start_byte_offset; this one does \
             not; the batch is refused"
                .to_string(),
            false,
        ));
    };
    let places = (0..rows).map(|row| columns.as_ref().and_then(|columns| columns.place(row)));
    let base = metadata.source_base.unwrap_or(0);
    proof::check_tiling(places, &skipped, start - base, metadata.end_byte_offset - base).map_err(|reason| {
        refuse(
            proof::PLACE_COLUMNS[0],
            format!(
                "the rows' places and the skipped units do not tile bytes {start} to {} of the source: {reason}; \
                 the batch is refused whole and nothing of it is stored",
                metadata.end_byte_offset
            ),
            false,
        )
    })?;
    Ok(checked)
}

/// What a part or scalars object waiting in the buffer will record once it is created: its rows' receipts (joined
/// places by source), its unplaced ranges, and the source of each of its batches.
#[derive(Default)]
pub(super) struct Buffered {
    receipts: Vec<(Arc<str>, [i64; 2])>,
    unplaced: Vec<[i64; 2]>,
    sources: Vec<Option<Arc<str>>>,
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

/// One attempt's proof state: its ledger, what it knows of its stored objects, and what the next entry records.
pub(super) struct AttemptProof {
    ledger: Ledger,
    listed: Option<Vec<Listed>>,
    recent: VecDeque<Arc<Held>>,
    /// The rows of the last object read whole for a row comparison.
    rows_read: Option<(Path, RecordBatch)>,
    pending: Additions,
    known: HashSet<Finding>,
}

/// A rank's proof state, in its buffer: per attempt, and the verdicts since the last acknowledgement with the
/// attempts they touched.
#[derive(Default)]
pub(super) struct Proofs {
    attempts: HashMap<i64, AttemptProof>,
    pub(super) verdicts: Verdicts,
    touched: Vec<i64>,
    /// The lost race was said on stderr.
    lost_said: bool,
}

impl Proofs {
    /// Forgets the verdicts held for an acknowledgement that will not be sent (its stream ended or another took it).
    pub(super) fn forget_verdicts(&mut self) {
        self.verdicts = Verdicts::default();
        self.touched.clear();
    }

    fn touch(&mut self, attempt: i64) {
        if self.touched.last() != Some(&attempt) {
            self.touched.retain(|held| *held != attempt);
            self.touched.push(attempt);
        }
    }

    /// The keys an acknowledgement gains (contract point 7): `verdicts` (all six counts since the last
    /// acknowledgement) and `ledger`, the newest entry of the last attempt touched (null when it has none), with
    /// `ledgers` by attempt when more than one was touched. Then the counts start again.
    pub(super) fn acknowledged(&mut self, reply: &mut serde_json::Value) {
        reply["verdicts"] = self.verdicts.to_json();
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
        && additions.unplaced.is_empty()
        && additions.findings.is_empty()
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

/// Where a row's stored twin is.
#[derive(Clone)]
enum StoredAt {
    /// In the buffer: batch and row.
    Buffer(usize, usize),
    /// In a stored object: its proofs and row.
    Object(Arc<Held>, usize),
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
        {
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
                recent: VecDeque::new(),
                rows_read: None,
                pending: Additions {
                    files: orphans,
                    ..Additions::default()
                },
                known,
            }))
        }
    }

    /// The stored twin of `(attempt, key)` among the attempt's stored objects of `family`, if any: its object's proofs
    /// and row. An object listed and gone (deleted from under the server) is dropped from the list.
    async fn find_stored(
        &self,
        run: &Key,
        attempt: i64,
        family: ObjectFamily,
        key: i64,
        held: &mut AttemptProof,
    ) -> Result<Option<(Arc<Held>, usize)>, Status> {
        for recent in &held.recent {
            if recent.proofs.family == family {
                if let Some(row) = recent.by_key.get(&(attempt, key)) {
                    return Ok(Some((recent.clone(), *row)));
                }
            }
        }
        if held.listed.is_none() {
            let folder = self.storage.attempt_dir(&run.0, run.1, attempt);
            let objects = self.storage.list_folder(&folder).await.map_err(status)?;
            let listed = objects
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
                .collect();
            held.listed = Some(listed);
        }
        let candidates: Vec<Path> = held
            .listed
            .iter()
            .flatten()
            .filter(|listed| listed.family == family)
            .filter(|listed| listed.range.is_none_or(|(first, last)| (first..=last).contains(&key)))
            .filter(|listed| {
                !held
                    .recent
                    .iter()
                    .any(|recent| recent.proofs.location == listed.location)
            })
            .map(|listed| listed.location.clone())
            .collect();
        for location in candidates {
            let proofs = match self.storage.part_proofs(&location).await {
                Ok(proofs) => proofs,
                Err(error) if is_missing(&error) => {
                    if let Some(listed) = held.listed.as_mut() {
                        listed.retain(|listed| listed.location != location);
                    }
                    continue;
                }
                Err(error) => return Err(status(error)),
            };
            let by_key = proofs
                .rows
                .iter()
                .enumerate()
                .filter_map(|(row, proof)| Some(((proof.attempt, proof.key?), row)))
                .collect();
            let read = Arc::new(Held {
                name: location.filename().unwrap_or_default().to_string(),
                proofs,
                by_key,
            });
            if held.recent.len() >= 2 {
                held.recent.pop_front();
            }
            held.recent.push_back(read.clone());
            if let Some(row) = read.by_key.get(&(attempt, key)) {
                return Ok(Some((read.clone(), *row)));
            }
        }
        Ok(None)
    }

    /// The rows of the stored object `location`, read whole once and kept for the next comparison.
    async fn object_rows(&self, location: &Path, held: &mut AttemptProof) -> Result<RecordBatch, Status> {
        if let Some((read, rows)) = &held.rows_read {
            if read == location {
                return Ok(rows.clone());
            }
        }
        let batches = self.storage.read_part(location).await.map_err(status)?;
        let schema = batches
            .first()
            .map(|batch| batch.schema())
            .ok_or_else(|| Status::unavailable(format!("{location} holds no rows to compare")))?;
        let rows =
            arrow::compute::concat_batches(&schema, &batches).map_err(|error| Status::internal(error.to_string()))?;
        held.rows_read = Some((location.clone(), rows.clone()));
        Ok(rows)
    }

    /// Takes the kept rows `batch` of one attempt into the verdicts (`stored`) and their receipts (or the batch's
    /// unplaced range) into `buffered`, to be recorded once their object is created.
    pub(super) fn note_kept(
        proofs: &mut Proofs,
        buffered: &mut Buffered,
        attempt: i64,
        batch: &RecordBatch,
        checked: &BatchProof,
    ) {
        proofs.verdicts.add(Verdict::Stored, batch.num_rows() as u64);
        proofs.touch(attempt);
        buffered.sources.push(checked.source_id.clone());
        match (&checked.source_id, proof::proof_columns(batch).ok().flatten()) {
            (Some(source), Some(columns)) if checked.proved => {
                // The kept rows' places, joined as they come: one walk of two columns.
                let mut run: Option<[i64; 2]> = None;
                for row in 0..columns.len() {
                    let Some(place) = columns.place(row) else { continue };
                    run = match run {
                        Some(mut range) if place.start <= range[1] && place.end >= range[0] => {
                            range[0] = range[0].min(place.start);
                            range[1] = range[1].max(place.end);
                            Some(range)
                        }
                        Some(range) => {
                            buffered.receipts.push((source.clone(), range));
                            Some([place.start, place.end])
                        }
                        None => Some([place.start, place.end]),
                    };
                }
                if let Some(range) = run {
                    buffered.receipts.push((source.clone(), range));
                }
            }
            _ => {
                if let Some(start) = checked.start.filter(|start| *start < checked.end) {
                    buffered.unplaced.push([start, checked.end]);
                }
            }
        }
    }

    /// Judges the rows `rows` of `sent` (one attempt's rows of `family`, at or below its watermark, by their index
    /// in `sent`) on their key (contract point 4), counts the verdicts, and keeps the findings and widened receipts for
    /// the attempt's next entry.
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
            ..
        } = buffer;
        let held_batches: &[RecordBatch] = match family {
            ObjectFamily::Part if *buffered_attempt == attempt => batches,
            ObjectFamily::Scalars if scalars.attempt == attempt => &scalars.batches,
            _ => &[],
        };
        let held = self.attempt_proof(key, attempt, proofs).await?;
        let mut judged: Vec<Judged> = Vec::with_capacity(rows.len());
        let mut compare: Vec<(usize, StoredAt)> = Vec::new();
        for &row in rows {
            let value = sent_keys.value(row);
            let sent_hash = columns.as_ref().and_then(|columns| columns.hash(row));
            let place = columns.as_ref().and_then(|columns| columns.place(row));
            let at = match find_held(held_batches, family, value) {
                Some((index, at)) => Some(StoredAt::Buffer(index, at)),
                None => self
                    .find_stored(key, attempt, family, value, held)
                    .await?
                    .map(|(object, at)| StoredAt::Object(object, at)),
            };
            let Some(at) = at else {
                // Not stored: a gap where a receipt says the place was taken, else late.
                let inside = match (&checked.source_id, place) {
                    (Some(source), Some(place)) => [
                        held.ledger.state().receipts.get(source.as_ref()),
                        held.pending.receipts.get(source.as_ref()),
                    ]
                    .into_iter()
                    .flatten()
                    .any(|ranges| proof::inside(ranges, place.start, place.end)),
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
            let (stored_hash, stored_place, file) = match &at {
                StoredAt::Buffer(index, at) => {
                    let columns = proof::proof_columns(&held_batches[*index]).ok().flatten();
                    (
                        columns.as_ref().and_then(|columns| columns.hash(*at)),
                        columns.as_ref().and_then(|columns| columns.place(*at)),
                        None,
                    )
                }
                StoredAt::Object(object, at) => {
                    let proof = &object.proofs.rows[*at];
                    (proof.sha256, proof.place.map(Place::from), Some(object.name.clone()))
                }
            };
            match (sent_hash, stored_hash) {
                (Some(sent_hash), Some(stored_hash)) => judged.push(Judged {
                    row,
                    verdict: if sent_hash == stored_hash && place == stored_place {
                        Verdict::Replayed
                    } else {
                        Verdict::Conflict
                    },
                    key: value,
                    sent: Some(sent_hash),
                    stored: Some(stored_hash),
                    place,
                    file,
                }),
                _ => {
                    judged.push(Judged {
                        row,
                        verdict: Verdict::Unproven,
                        key: value,
                        sent: sent_hash,
                        stored: stored_hash,
                        place,
                        file,
                    });
                    compare.push((judged.len() - 1, at));
                }
            }
        }
        if !compare.is_empty() {
            // Row by row, where a side has no hash: the sent rows through one Parquet round trip, the stored ones
            // read from the buffer (the same) or from their object (read once).
            let picked: Vec<usize> = compare.iter().map(|(index, _)| judged[*index].row).collect();
            let internal = |error: String| Status::internal(error);
            let sent_rows = proof::round_trip(&proof::take_rows(sent, &picked).map_err(internal)?).map_err(internal)?;
            for (position, (index, at)) in compare.iter().enumerate() {
                let (stored, stored_row) = match at {
                    StoredAt::Buffer(batch, row) => (
                        proof::round_trip(&proof::take_rows(&held_batches[*batch], &[*row]).map_err(internal)?)
                            .map_err(internal)?,
                        0,
                    ),
                    StoredAt::Object(object, at) => {
                        let rows = self.object_rows(&object.proofs.location, held).await?;
                        let wanted = &object.proofs.rows[*at];
                        let row = (0..rows.num_rows()).find(|row| {
                            keys(&rows, family).is_some_and(|keys| {
                                keys.is_valid(*row) && keys.value(*row) == wanted.key.unwrap_or(i64::MIN)
                            }) && rows
                                .column_by_name("attempt")
                                .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
                                .is_none_or(|attempts| attempts.is_null(*row) || attempts.value(*row) == wanted.attempt)
                        });
                        match row {
                            Some(row) => (rows, row),
                            None => continue,
                        }
                    }
                };
                judged[*index].verdict = match proof::compare_rows(&stored, stored_row, &sent_rows, position) {
                    Compared::Same => Verdict::Replayed,
                    Compared::Differs => Verdict::Conflict,
                    Compared::Incomparable => Verdict::Unproven,
                };
            }
        }
        proofs.touch(attempt);
        let held = proofs.attempts.get_mut(&attempt).expect("opened above");
        for judged in judged {
            proofs.verdicts.add(judged.verdict, 1);
            let kind = match judged.verdict {
                Verdict::Replayed => {
                    match (&checked.source_id, judged.place) {
                        (Some(source), Some(place)) if checked.proved => {
                            let inside = [
                                held.ledger.state().receipts.get(source.as_ref()),
                                held.pending.receipts.get(source.as_ref()),
                            ]
                            .into_iter()
                            .flatten()
                            .any(|ranges| proof::inside(ranges, place.start, place.end));
                            if !inside {
                                add_range(
                                    held.pending.receipts.entry(source.to_string()).or_default(),
                                    [place.start, place.end],
                                );
                            }
                        }
                        _ => {
                            if let Some(start) = checked.start.filter(|start| *start < checked.end) {
                                let range = [start, checked.end];
                                let inside = proof::inside(&held.ledger.state().unplaced, start, checked.end)
                                    || proof::inside(&held.pending.unplaced, start, checked.end);
                                if !inside {
                                    add_range(&mut held.pending.unplaced, range);
                                }
                            }
                        }
                    }
                    continue;
                }
                Verdict::Conflict => FindingKind::Conflict,
                Verdict::Gap => FindingKind::Gap,
                Verdict::Late => FindingKind::Late,
                Verdict::Stored | Verdict::Unproven => continue,
            };
            let finding = Finding {
                kind,
                source_id: checked.source_id.as_ref().map(|source| source.to_string()),
                place: judged.place.map(|place| place.triple()),
                attempt,
                step: (family == ObjectFamily::Part).then_some(judged.key),
                seq: (family == ObjectFamily::Scalars).then_some(judged.key),
                sent_sha256: judged.sent.as_ref().map(proof::hex),
                stored_sha256: judged.stored.as_ref().map(proof::hex),
                file: judged.file,
                reason: None,
            };
            if held.known.insert(finding.clone()) {
                held.pending.findings.push(finding);
            }
        }
        Ok(())
    }

    /// What the create of the buffer's part or scalars object found, for the proof: `New` lists the object in the
    /// attempt's next entry; `New` and `Same` make the rows' receipts the attempt's; `Differs` (an object of the
    /// name holds other rows) makes every row a conflict, recorded for the next entry, and moves the rows from
    /// `stored` to `conflict` in the verdicts. Returns whether the rows are stored (not `Differs`).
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
        let held = self.attempt_proof(key, attempt, proofs).await?;
        let buffered = std::mem::take(buffered);
        let name = created.location.filename().unwrap_or_default().to_string();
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
                "tensorquill-server: {} rank {}: {refused}; its rows are recorded as conflicts in the ledger and \
                 acknowledged as such",
                key.0,
                key.1
            );
            // The stored object's hashes, where it has them, for the findings.
            let stored = self.storage.part_proofs(&created.location).await.ok();
            let stored_hash = |value: i64| {
                stored.as_ref().and_then(|stored| {
                    stored
                        .rows
                        .iter()
                        .find(|row| row.key == Some(value) && row.attempt == attempt)
                        .and_then(|row| row.sha256)
                })
            };
            let mut rows = 0u64;
            for (index, batch) in batches.iter().enumerate() {
                let columns = proof::proof_columns(batch).ok().flatten();
                let Some(values) = keys(batch, family) else { continue };
                let source = buffered.sources.get(index).cloned().flatten();
                for row in 0..batch.num_rows() {
                    rows += 1;
                    let value = values.value(row);
                    let finding = Finding {
                        kind: FindingKind::Conflict,
                        source_id: source.as_ref().map(|source| source.to_string()),
                        place: columns
                            .as_ref()
                            .and_then(|columns| columns.place(row))
                            .map(|place| place.triple()),
                        attempt,
                        step: (family == ObjectFamily::Part).then_some(value),
                        seq: (family == ObjectFamily::Scalars).then_some(value),
                        sent_sha256: columns
                            .as_ref()
                            .and_then(|columns| columns.hash(row))
                            .as_ref()
                            .map(proof::hex),
                        stored_sha256: stored_hash(value).as_ref().map(proof::hex),
                        file: Some(name.clone()),
                        reason: None,
                    };
                    if held.known.insert(finding.clone()) {
                        held.pending.findings.push(finding);
                    }
                }
            }
            proofs.verdicts.stored = proofs.verdicts.stored.saturating_sub(rows);
            proofs.verdicts.conflict += rows;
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
        if created.outcome == Outcome::New {
            held.pending.files.push(FileEntry {
                key: name,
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
        for (source, range) in buffered.receipts {
            add_range(held.pending.receipts.entry(source.to_string()).or_default(), range);
        }
        for range in buffered.unplaced {
            add_range(&mut held.pending.unplaced, range);
        }
        Ok(true)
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
                Ok(Appended::Written { .. }) => {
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

/// The receipts of a source in a ledger state and pending additions, for a test of this module.
#[cfg(test)]
pub(super) fn joined(ranges: &[[i64; 2]]) -> Vec<[i64; 2]> {
    let mut out = Vec::new();
    for range in ranges {
        add_range(&mut out, *range);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_joined_where_they_meet_or_overlap() {
        assert_eq!(
            joined(&[[10, 20], [0, 5], [5, 10], [30, 40], [35, 50]]),
            vec![[0, 20], [30, 50]]
        );
    }

    #[test]
    fn nothing_is_appended_for_additions_with_nothing_in_them() {
        let mut additions = Additions::default();
        additions.receipts.insert("a".into(), Vec::new());
        assert!(nothing(&additions));
        additions.unplaced.push([0, 1]);
        assert!(!nothing(&additions));
    }
}
