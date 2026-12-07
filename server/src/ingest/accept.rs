//! Taking one batch's rows into the rank's buffer (`Ingest::accept`): its rows taken apart
//! ([`rows`](super::rows)), each attempt placed in the rank's order (`Ingest::load_order`, `Ingest::place`), the rows
//! above the attempt's step and `seq` watermarks kept with their proof (`Ingest::step_watermark`,
//! `Ingest::accept_attempt`, `Ingest::accept_scalars`, `Ingest::take_pieces`), the watchdog told what the batch was
//! (`Ingest::tell`), and what is owed acknowledged (`Ingest::acknowledgement`). It may use the parent's types and
//! methods, the proof's and the store's; the stream and the folder's rows call it.

use std::sync::atomic::Ordering;
use std::time::Instant;

use arrow::array::{Array, Int64Array};
use arrow::record_batch::RecordBatch;
use tonic::Status;

#[cfg(test)]
use super::injected;
use super::{
    after_a_fault, batch_bytes, decoded_rows, keep_new_rows, keep_new_seqs, places, proving, put_result, refused_at,
    rows_refused, AckSender, BatchMetadata, BatchNews, Comeback, DecodedRows, Ingest, Key, Owed, RankBuffer, Taken,
    Unacknowledged,
};
use crate::lock::locked;
use crate::storage::{AttemptOrder, ObjectFamily};

impl Ingest {
    pub(super) async fn accept(
        &self,
        key: &Key,
        batch: RecordBatch,
        metadata: &BatchMetadata,
        ack: &AckSender,
    ) -> Result<(), Status> {
        let (end_byte_offset, claimed_start) = (metadata.end_byte_offset, metadata.start_byte_offset);
        let (world_size, sender) = (metadata.world_size, metadata.sender_attempt);
        // No batch is taken before the store's ID is known, so every acknowledgement can carry it (L3).
        self.store_id()
            .await
            .map_err(|error| Status::unavailable(format!("cannot read the store's ID: {error}")))?;
        // The store query (no rows and an end offset of 0: the first batch of a sender that returns
        // with a saved offset) holds nothing to store, so no column of it is looked at. It is
        // answered as it always was, with the offset held and the store's ID, after the stream's
        // identity and the store's ID were checked above. Until wave AD's trial its columns were
        // checked like a data batch's: a sender whose rows the server refuses had its query refused
        // too, counted as a refused batch though it held no row, and the refusal named no bytes of
        // the sender's, so the sender kept its offset and its rows never left (RS10).
        let question = batch.num_rows() == 0 && end_byte_offset == 0;
        // Where the stream's first data batch claims to begin: what a refusal names when the stream has been told
        // nothing (`confirm_refusal`, round 5).
        if let Some(claimed) = claimed_start.filter(|claimed| !question && *claimed >= 0) {
            let _ = ack
                .tally
                .claimed
                .compare_exchange(-1, claimed, Ordering::SeqCst, Ordering::SeqCst);
        }
        // A folder's rows (never a stream's): the run is pinned in memory for the whole batch, so what is
        // remembered of it, or recalled from the store, is what the batch is judged against and what brings
        // the run back (round 6 of lane FR-4: until then another folder's recall could push it out between).
        // A run neither held nor remembered whose settled status is on the store is read first (`recall`), so
        // the cap on what is remembered bounds memory, not what a replay does (round 5). Never for a stream's
        // batch, and only for a run this server knows has a status there; before the buffer is held.
        let _pinned = ack.idle_release.then(|| self.pinned(&key.0));
        if ack.idle_release {
            self.recall(key).await?;
        }
        // The proof (lane S2): a version 3 batch's columns, source and tiling are checked before anything of it is
        // taken apart, placed or kept; a batch that does not tile its bytes is refused whole.
        let checked = if question {
            proving::BatchProof::default()
        } else {
            let accepted = ack.tally.accepted.load(Ordering::SeqCst);
            match proving::batch_proof(&batch, metadata, (accepted >= 0).then_some(accepted)) {
                Ok(checked) => checked,
                Err(proving::ProofRefused { refused, rows }) => {
                    // A batch whose proof columns cannot be read has no place or hash to record (`record_refused`).
                    if let Some(column) = refused.column {
                        self.batch_refused(key, column, refused_at(&batch, metadata)).await;
                        self.confirm_refusal(key, column, end_byte_offset, metadata.source_id.as_deref(), ack)
                            .await;
                    }
                    return Err(if rows { rows_refused(refused) } else { refused.status });
                }
            }
        };
        // The batch as sent, for the rows dropped from it (an Arc's clone: no row is copied).
        let sent_batch = batch.clone();
        let DecodedRows {
            pieces,
            scalar_pieces,
            dropped,
            attempts,
            dropped_rows,
        } = if question {
            DecodedRows::default()
        } else {
            match decoded_rows(batch) {
                Ok(rows) => rows,
                Err(refused) => {
                    let source = metadata.source_id.as_deref();
                    self.record_refused(key, &sent_batch, source, sender, &refused.status, ack.idle_release)
                        .await;
                    if let Some(column) = refused.column {
                        self.batch_refused(key, column, refused_at(&sent_batch, metadata)).await;
                        self.confirm_refusal(key, column, end_byte_offset, metadata.source_id.as_deref(), ack)
                            .await;
                    } else if refused.status.code() == tonic::Code::InvalidArgument {
                        // A refusal naming no column (a negative step, `seq` or attempt) is not confirmed, but its rows'
                        // findings are written now, as `confirm_refusal`'s flush writes them: until Dec 7, 2026 they
                        // waited for the attempt's next entry, and with none they were lost at a restart. A flush that
                        // fails is said by the next one; the refusal stands.
                        let buffer = self.buffer(key);
                        let mut buffer = self.hold(&buffer).await;
                        let _ = self.flush(key, &mut buffer).await;
                    }
                    return Err(rows_refused(refused));
                }
            }
        };
        // Every attempt of the batch has its place in the store's order before any row of it is
        // taken (contract 1): a batch that cannot have it is refused, and its sender sends it again.
        // A scalar row's attempt is placed as a step row's is, and the attempts are placed in the
        // order they first appear in the rows as sent (`attempts_in_row_order`), so the order does
        // not depend on how the sender cut its batches. Until wave AO (BUG-07) the step rows'
        // attempts were placed before the scalar rows': a file whose first line was an earlier
        // attempt's scalar-only record placed that attempt after the next one when the lines came in
        // one batch, and a point the next attempt rolled back came back in its series.
        self.place(key, sender, &attempts).await?;
        let buffer = self.buffer(key);
        let mut buffer = self.hold(&buffer).await;
        if self.closed.load(Ordering::SeqCst) {
            return Err(Status::unavailable("the server is shutting down"));
        }
        after_a_fault(&buffer, &ack.tally)?;
        // A folder's rows (`FolderRows`, never a stream's) for a rank of a settled run this server let go
        // of (round 4 of lane FR-4): rows that store nothing new about it (all not newer: a reader that
        // starts again behind what is stored) are acknowledged as before and tell the watchdog nothing, as a
        // look with nothing new does; rows that are new bring the run back (`come_back`, then the watchdog
        // is told), under the lock, before anything can fail. Asked under the rank buffer lock, of memory
        // alone (no read of the store): a lookup in the watchdog's ranks and in `let_go`, never for a
        // stream's batch.
        let let_go = ack.idle_release && self.remembered_let_go(key);
        // The batch counts under its own number, and its stream's, until it is taken whole (`proving::Proofs`); the
        // counts of another stream's batches stay that stream's. First its rows dropped.
        if !question {
            buffer.proofs.begin(ack.id);
            // The attempt a version 3 batch's dropped rows are recorded under (decided Dec 5, 2026): the one its
            // sender names, else its rows', else the one the rank's rows are stored under; with none known, a batch
            // that has a row to record is refused rather than filed under a made-up one.
            let known = sender
                .or(attempts.first().copied())
                .or_else(|| self.watchdog.owner(key));
            if known.is_none() && !dropped_rows.is_empty() {
                let released = proving::abandon(&mut buffer);
                self.used.fetch_sub(released, Ordering::SeqCst);
                return Err(Status::invalid_argument(
                    "a row of this batch cannot be stored and no attempt is known to record it under: the batch \
                     names no sender_attempt, none of its rows names one, and the rank has none yet; the batch is \
                     refused",
                ));
            }
            let attempt = known.unwrap_or(0);
            if let Err(status) = self
                .record_dropped(key, &sent_batch, &dropped_rows, attempt, &checked, &mut buffer.proofs)
                .await
            {
                let released = proving::abandon(&mut buffer);
                self.used.fetch_sub(released, Ordering::SeqCst);
                return Err(status);
            }
            // A gzip member named with another line count than the first batch that named it gave refuses the batch
            // whole (decided Dec 5, 2026), as a batch that does not tile its bytes is.
            match self
                .check_members(key, &sent_batch, &checked, attempt, &mut buffer.proofs)
                .await
            {
                Ok(Ok(())) => {}
                Ok(Err(said)) => {
                    let released = proving::abandon(&mut buffer);
                    self.used.fetch_sub(released, Ordering::SeqCst);
                    drop(buffer);
                    self.batch_refused(key, "source_lines", refused_at(&sent_batch, metadata))
                        .await;
                    self.confirm_refusal(key, "source_lines", end_byte_offset, metadata.source_id.as_deref(), ack)
                        .await;
                    return Err(Status::invalid_argument(said));
                }
                Err(status) => {
                    let released = proving::abandon(&mut buffer);
                    self.used.fetch_sub(released, Ordering::SeqCst);
                    return Err(status);
                }
            }
        }
        // The owner attempt's highest step kept is its progress. Rows of any other attempt are
        // stored and counted, never progress (RS05; until Nov 19, 2026 the last attempt of the batch
        // to keep rows was taken as the rank's).
        let owner = self.watchdog.owner(key);
        let mut taken = Taken::default();
        if let Err(status) = self
            .take_pieces(key, owner, pieces, scalar_pieces, &mut buffer, &mut taken, &checked)
            .await
        {
            // A piece of the batch could not be taken (the quota, a write or a read of the store that
            // failed) after others were: their rows are in the buffer, or stored by the flush that
            // tried to make room, and the step watermark is past them, so the batch sent
            // again finds them not newer and never makes them progress. The watchdog is told of them
            // now, as it would have been had the batch been taken at once (AO-02, wave AP; until then
            // the error returned first, and a rank whose rows were stored read `last_step`
            // null, its new attempt without steps, and the run unknown). The counts of rows not
            // newer and of rows dropped are left to the batch sent again, which counts them as it
            // would have. (A folder's rows of a run let go of tell it only when they kept something, and
            // bring the run back first, every rank with it, as every other news does.)
            //
            // The rows the pieces kept are kept among what the batches told and not acknowledged kept, as a
            // batch taken whole keeps them (below), so the batch sent again does not count them as rows not
            // newer (until Dec 3, 2026 it counted every row the pieces before the error had kept).
            if !question && sent_batch.num_rows() > 0 {
                let told = told_of(
                    &mut buffer.unacknowledged,
                    metadata.source_id.as_deref().unwrap_or_default(),
                );
                told.through = told.through.max(end_byte_offset);
                told.highest = told.highest.max(places(&sent_batch).into_iter().max());
                told.kept_rows += taken.kept_rows;
                told.kept_scalars += taken.kept_scalars;
            }
            // Its counts go: the batch sent again counts what it finds (lane S2), and its held rows' charge.
            let released = proving::abandon(&mut buffer);
            self.used.fetch_sub(released, Ordering::SeqCst);
            if !let_go || taken.kept {
                let attempt = taken.attempt(owner, buffer.attempt);
                self.told(key, Comeback::Attempt(attempt), || {
                    let now = Instant::now();
                    self.watchdog.superseded(key, taken.superseded, now);
                    if let Some((attempt, step)) = taken.progressed {
                        self.watchdog.batch(key, attempt, Some(step), world_size, now);
                    }
                });
            }
            return Err(status);
        }
        buffer.proofs.commit();
        let attempt = taken.attempt(owner, buffer.attempt);
        let Taken {
            progressed,
            superseded,
            mut not_newer,
            mut scalars_not_newer,
            kept,
            kept_rows,
            kept_scalars,
            ..
        } = taken;
        let mut dropped = dropped;
        // Counted once, as a refused batch is: batches whose counts were told and whose rows were not acknowledged
        // (the flush that would store them failed, or their stream ended first) come again from the offset last
        // acknowledged, and the rows they kept the first time are not newer now. A batch's rows at or below the
        // highest place (`places`: start, line) of the rows its source told and did not have acknowledged are sent
        // again: as many of its rows not newer, and of its rows dropped for their keys, as it has such rows are taken
        // out of what those batches kept and dropped before, and only the rest is counted. That is a bound, not a
        // match row by row: an honest sender reads again from the offset last acknowledged, so every row it sends at
        // or below that place was told before, and the count is exact; a batch that begins inside what was told and
        // reaches past it counts its rows above it. Its progress is told as before. Until Dec 2, 2026 the batches sent
        // again counted every row they had kept as not newer; until Dec 6, 2026 a batch was sent again when it ended
        // at or before the highest end told, and the folder reader's lines of one gzip member put alone, which all end
        // at the member's end, were each taken as the line before sent again; until Dec 7, 2026 when it began at or
        // before where the furthest batch told began, so a replay cut otherwise than the first sending (0..1 and 1..6
        // told, 0..4 and 4..6 sent again) had its second batch taken as new and its rows counted. A batch of no row (a
        // stream's end batch, a keep-alive never comes here) moves nothing.
        if !question && sent_batch.num_rows() > 0 {
            let places = places(&sent_batch);
            let told = told_of(
                &mut buffer.unacknowledged,
                metadata.source_id.as_deref().unwrap_or_default(),
            );
            let again_rows = told.highest.map_or(0, |highest| {
                places.iter().filter(|place| **place <= highest).count() as u64
            });
            let again = not_newer.min(told.kept_rows).min(again_rows);
            (not_newer, told.kept_rows) = (not_newer - again, told.kept_rows - again);
            let again = scalars_not_newer.min(told.kept_scalars).min(again_rows);
            (scalars_not_newer, told.kept_scalars) = (scalars_not_newer - again, told.kept_scalars - again);
            for (column, rows) in &mut dropped {
                if let Some((_, before)) = told.dropped.iter_mut().find(|(held, _)| held == column) {
                    let again = (*rows).min(*before).min(again_rows);
                    (*rows, *before) = (*rows - again, *before - again);
                }
            }
            dropped.retain(|(_, rows)| *rows > 0);
            told.through = told.through.max(end_byte_offset);
            told.highest = told.highest.max(places.iter().max().copied());
            told.kept_rows += kept_rows;
            told.kept_scalars += kept_scalars;
            for (column, rows) in &dropped {
                match told.dropped.iter_mut().find(|(held, _)| held == column) {
                    Some((_, before)) => *before += rows,
                    None => told.dropped.push((column, *rows)),
                }
            }
        }
        // Counted once the rest of the batch is taken: a batch refused before (the store could not
        // be read) is sent again, and its rows would be counted twice.
        if !dropped.is_empty() {
            self.rows_dropped(key, &dropped);
        }
        let news = BatchNews {
            dropped,
            superseded,
            not_newer,
            scalars_not_newer,
            attempt,
            step: progressed.map(|(_, step)| step),
            world_size,
        };
        match (let_go, kept) {
            // A run let go of comes back, every rank it named with it, and only then is the watchdog told, in
            // one step (`told`), before the flush below, so a flush that fails cannot lose the news (round 5 of
            // lane FR-4).
            (false, _) | (true, true) => self.told(key, Comeback::Attempt(news.attempt), || self.tell(key, &news)),
            (true, false) => {
                // What the batch made (the rank's buffer, its order lock) is let go of at the next pass.
                locked(&self.residue).insert(key.0.clone());
            }
        }
        // The query is answered at once, on its own stream, with offset 0 and the store's ID: it covers no
        // bytes, so it waits for no row to be stored, and it changes nothing of the rank's acknowledgements.
        // What the server last acknowledged for the rank stays as it was: a refusal that follows the query
        // names it as where the refused bytes began, which is the offset the returning sender saved (RS10,
        // wave AD's trial), and a server that has acknowledged nothing for the rank (one that started again
        // since) still holds nothing after the query (wave AE). Nor does it take the rank's acknowledgements
        // from another stream. (Until Dec 3, 2026 the query's 0 was held as the rank's pending offset: with
        // rows of a stream that had ended in an error still buffered, its answer waited for the timed flush,
        // and that flush kept 0 as the rank's last acknowledged offset, so a refusal that followed named its
        // bytes from byte 0 and the sender could not confirm it.)
        if question {
            let mut reply = self.acknowledgement(0);
            proving::Proofs::default().acknowledged(ack.id, &mut reply);
            ack.acknowledge(0, put_result(&reply));
            return Ok(());
        }
        // An offset is acknowledged only on the stream that sent it (L4; until Nov 19, 2026 the highest of both was
        // sent here), and each open stream of the rank is owed its own (decided Dec 5, 2026: until then a batch of
        // another stream dropped the offset owed to the first, whose sender learnt of its rows only by sending them
        // again). A stream that ended is owed nothing (`detach`).
        let at = buffer.owed.iter().position(|owed| owed.ack.same_channel(ack));
        let mut owed = match at {
            Some(at) => buffer.owed.remove(at),
            None => Owed {
                ack: ack.clone(),
                offset: None,
                source: None,
            },
        };
        if let Some(source) = &metadata.source_id {
            owed.source = Some(source.clone());
        }
        owed.offset = Some(end_byte_offset.max(owed.offset.unwrap_or(0)));
        buffer.owed.push(owed);
        // Rows held against the buffer count toward the flush by size (decided Dec 5, 2026).
        if buffer.batches.is_empty() || buffer.rows + proving::held_rows(&buffer) >= self.config.flush_steps {
            self.flush(key, &mut buffer).await?;
        }
        Ok(())
    }

    /// The acknowledgement of `offset`: `{"end_byte_offset": N, "store_id": "..."}` (L3). The ID is known:
    /// `accept` read it before it took anything the offset covers. The proof's keys (`verdicts`, `ledger`) are
    /// added by the caller (`proving::Proofs::acknowledged`).
    pub(super) fn acknowledgement(&self, offset: i64) -> serde_json::Value {
        let mut reply = serde_json::json!({"end_byte_offset": offset});
        if let Some(id) = self.store_id.get() {
            reply["store_id"] = serde_json::json!(id);
        }
        reply
    }

    /// Tells the watchdog what a batch of the rank was (`accept`): rows dropped, rows of an attempt that
    /// does not own the rank, rows not newer of each kind, and the batch itself with its progress.
    fn tell(&self, key: &Key, news: &BatchNews) {
        let now = Instant::now();
        if !news.dropped.is_empty() {
            self.watchdog.dropped(key, &news.dropped, now);
        }
        self.watchdog.superseded(key, news.superseded, now);
        // L30: every row not stored for a step that was not newer, on arrival. A row sent again after it was
        // acknowledged is counted again, a row kept by a batch not acknowledged yet is not (`accept`); which of
        // them arrived late is counted apart, when their part is stored.
        self.watchdog.not_newer(key, news.not_newer, now);
        // Section 4.5: every scalar row not stored for a `seq` that was not newer, on arrival.
        self.watchdog.scalars_not_newer(key, news.scalars_not_newer, now);
        self.watchdog.batch(key, news.attempt, news.step, news.world_size, now);
    }

    /// Takes a batch's pieces into the rank's buffer, its step rows' pieces and then its scalar-only
    /// rows' (`accept`), and keeps in `taken` what each piece taken was, so that a piece that cannot
    /// be taken leaves the caller knowing what the pieces before it were.
    #[allow(clippy::too_many_arguments)]
    async fn take_pieces(
        &self,
        key: &Key,
        owner: Option<i64>,
        pieces: Vec<(i64, RecordBatch)>,
        scalar_pieces: Vec<(i64, RecordBatch)>,
        buffer: &mut RankBuffer,
        taken: &mut Taken,
        checked: &proving::BatchProof,
    ) -> Result<(), Status> {
        for (attempt, batch) in pieces {
            let (kept, discarded) = self.accept_attempt(key, attempt, batch, buffer, checked).await?;
            taken.not_newer += discarded;
            taken.kept |= kept.is_some();
            taken.kept_rows += kept.map_or(0, |(_, rows)| rows as u64);
            if let Some((last, rows)) = kept {
                taken.kept_attempt = Some(attempt);
                if owner.is_none_or(|owner| owner == attempt) {
                    taken.progressed = Some((attempt, last));
                } else {
                    taken.superseded += rows as u64;
                }
            }
        }
        // The scalar-only rows never meet the step watermark and are never progress: not the rank's
        // `last_step`, not the step given to the watchdog, never in a part.
        for (attempt, batch) in scalar_pieces {
            let rows = batch.num_rows() as u64;
            let (discarded, kept) = self.accept_scalars(key, attempt, batch, buffer, checked).await?;
            taken.scalars_not_newer += discarded;
            taken.kept |= kept;
            if kept {
                taken.kept_attempt = Some(attempt);
            }
            taken.kept_scalars += rows.saturating_sub(discarded);
        }
        Ok(())
    }

    /// The attempt's step watermark: the highest step kept for it, read from the store the first time and kept in
    /// the buffer after. The first read tells the watchdog the step stored (`Watchdog::stored_step`), so that a rank
    /// watched afresh (a restart, a run let go of and brought back) shows it as its `last_step` though its stream
    /// brings no newer step.
    async fn step_watermark(&self, key: &Key, attempt: i64, buffer: &mut RankBuffer) -> Result<Option<i64>, Status> {
        if let Some(watermark) = buffer.watermarks.get(&attempt) {
            return Ok(*watermark);
        }
        // A part fetched and not readable stops nothing (decided Dec 5, 2026): `max_step` takes its name's last step.
        // Any other failure, a listing's above all, is the store's: UNAVAILABLE, and nothing is kept, so the next
        // batch reads it again (round 5: a listing refused for permission was read as an unreadable part, and the
        // watermark kept as none).
        let stored = self
            .storage
            .max_step(&key.0, key.1, attempt)
            .await
            .map_err(|error| Status::unavailable(format!("cannot read the store: {error}")))?;
        // The files the ledger names are the truth about what is stored (round 6 of lane S2, Dec 5, 2026): the
        // watermark is never below the last step their names give (no I/O: the ledger's totals, adopted files and
        // files waiting for its next entry), so a listing that leaves out a part the ledger names (LocalFileSystem's
        // walk passes over what it cannot stat) never lowers it, and rows that part holds are not stored again.
        let stored = stored.max(proving::named_last(&buffer.proofs, attempt, ObjectFamily::Part));
        buffer.watermarks.insert(attempt, stored);
        if let Some(step) = stored {
            self.watchdog.stored_step(key, attempt, step);
        }
        Ok(stored)
    }

    /// Buffers the new rows of a batch whose rows all belong to one attempt. Returns the last step
    /// and the rows kept, if any, and how many rows were not kept because their step was not newer.
    ///
    /// Of those, the steps confirmed to have arrived out of order inside the buffered part (L30,
    /// contract section 6) are taken into `RankBuffer::late_steps`, to be counted when the part is
    /// stored: a step above the highest step kept when the part began (`part_base`, or the
    /// attempt's watermark when this batch begins a part), not kept by the part or by this batch,
    /// and not confirmed before in the part. Such a step is in no part stored before, so it is not
    /// a replay of stored rows; it is not one this part counted, so a batch sent again while the
    /// part is open adds nothing; and one sent again after the part is stored is at or below the
    /// next part's base. They are taken only where the batch's rows are, after every flush that can
    /// fail, so a batch refused and sent again is not counted twice.
    async fn accept_attempt(
        &self,
        key: &Key,
        attempt: i64,
        batch: RecordBatch,
        buffer: &mut RankBuffer,
        checked: &proving::BatchProof,
    ) -> Result<(Option<(i64, usize)>, u64), Status> {
        // The attempt's ledger is opened at its first use, before any row of it is taken and before its watermark is
        // read (round 6 of lane S2, Dec 5, 2026): a watermark read while the ledger cannot be opened (an attempt folder
        // of mode 644, whose walk passes every object over) was kept, as none, before the open failed, and the rows
        // sent again once the folder was 755 were stored a second time; and the watermark is floored at what the
        // ledger names (`step_watermark`).
        self.attempt_proof(key, attempt, &mut buffer.proofs).await?;
        let watermark = self.step_watermark(key, attempt, buffer).await?;
        let sent = batch.clone();
        let (batch, first, last, discarded, discarded_rows) = keep_new_rows(key, batch, watermark)?;
        // Where the part these rows go into began: the buffered part, when it is of this attempt, or
        // a part this batch begins.
        let open = buffer.attempt == attempt && !buffer.batches.is_empty();
        let base = if open { buffer.part_base } else { watermark };
        let mut late = std::collections::BTreeSet::new();
        if !discarded.is_empty() {
            let kept = batch
                .column_by_name("step")
                .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
                .map(|steps| steps.values().to_vec())
                .unwrap_or_default();
            for &step in &discarded {
                if base.is_none_or(|base| step > base)
                    && kept.binary_search(&step).is_err()
                    && !(open && (buffer.holds(attempt, step) || buffer.late_steps.contains(&step)))
                {
                    late.insert(step);
                }
            }
        }
        let not_newer = discarded.len() as u64;
        if batch.num_rows() > 0 {
            if buffer.sealed {
                self.flush(key, buffer).await?;
            }
            if buffer
                .batches
                .first()
                .is_some_and(|held| held.schema() != batch.schema() || buffer.attempt != attempt)
            {
                self.flush(key, buffer).await?; // a part file has one schema and one attempt
            }
            let bytes = batch_bytes(&batch)?;
            if !self.reserve(bytes) {
                // Writing this rank's own buffer may make the room; otherwise refuse.
                self.flush(key, buffer).await?;
                if !self.reserve(bytes) {
                    return Err(Status::resource_exhausted("ingest buffer full"));
                }
            }
            if buffer.batches.is_empty() {
                buffer.min_step = first;
                buffer.since = Some(Instant::now());
                buffer.part_base = watermark;
            }
            buffer.late_steps.append(&mut late);
            buffer.attempt = attempt;
            buffer.max_step = last;
            buffer.watermarks.insert(attempt, Some(last));
            let rows = batch.num_rows();
            buffer.rows += rows;
            buffer.bytes += bytes;
            #[cfg(test)]
            injected::here(&key.0, injected::Point::Accept);
            Self::note_kept(&mut buffer.proofs, &mut buffer.buffered, attempt, &batch, checked);
            buffer.batches.push(batch);
            buffer.note_held();
            // The rows not kept are judged once the kept ones are held, so that a row sent twice in one batch is
            // found among them.
            let holding = self
                .judge(
                    key,
                    attempt,
                    ObjectFamily::Part,
                    &sent,
                    &discarded_rows,
                    buffer,
                    checked,
                )
                .await?;
            self.hold_judgements(key, ObjectFamily::Part, holding, buffer).await?;
            return Ok((Some((last, rows)), not_newer));
        }
        // No row kept: a step is confirmed late only behind a row of the open part (`open`).
        buffer.late_steps.append(&mut late);
        let holding = self
            .judge(
                key,
                attempt,
                ObjectFamily::Part,
                &sent,
                &discarded_rows,
                buffer,
                checked,
            )
            .await?;
        self.hold_judgements(key, ObjectFamily::Part, holding, buffer).await?;
        Ok((None, not_newer))
    }

    /// Buffers the new scalar-only rows of a batch whose rows all belong to one attempt
    /// (`WAVE_AL_CONTRACT.md` section 4.5), and returns how many were not kept because their `seq` was
    /// not newer. They are kept apart from the step rows, so they never raise the step watermark (D8)
    /// and are never progress. A row is deduplicated by `(run_id, rank, attempt, seq)`: one at or
    /// below the attempt's `seq` watermark, or not above the rows before it, is dropped, so a replay
    /// stores nothing twice.
    async fn accept_scalars(
        &self,
        key: &Key,
        attempt: i64,
        batch: RecordBatch,
        buffer: &mut RankBuffer,
        checked: &proving::BatchProof,
    ) -> Result<(u64, bool), Status> {
        // The attempt's ledger first, as for step rows (`accept_attempt`, round 6): no watermark is kept before it opens.
        self.attempt_proof(key, attempt, &mut buffer.proofs).await?;
        let watermark = match buffer.seq_watermarks.get(&attempt) {
            Some(watermark) => *watermark,
            None => {
                // The attempt's first scalar rows since this server took the rank up: its watermark
                // is read from the names of its `scalars-*` objects (footers only for a name that
                // does not parse), so a replay after a restart stores nothing twice. Its step watermark
                // is read with it, for the rank's `last_step` (`step_watermark`): scalar-only rows bring
                // no step of their own.
                self.step_watermark(key, attempt, buffer).await?;
                let stored = self
                    .storage
                    .max_seq(&key.0, key.1, attempt)
                    .await
                    .map_err(|error| Status::unavailable(format!("cannot read the store: {error}")))?;
                // Never below the last `seq` the ledger's scalars objects name (their names carry their `seq`
                // range, and so do the ledger's entries of them), as the step watermark (`step_watermark`).
                let stored = stored.max(proving::named_last(&buffer.proofs, attempt, ObjectFamily::Scalars));
                buffer.seq_watermarks.insert(attempt, stored);
                stored
            }
        };
        let sent = batch.clone();
        let (batch, first, last, discarded, discarded_rows) = keep_new_seqs(key, batch, watermark)?;
        if batch.num_rows() == 0 {
            let holding = self
                .judge(
                    key,
                    attempt,
                    ObjectFamily::Scalars,
                    &sent,
                    &discarded_rows,
                    buffer,
                    checked,
                )
                .await?;
            self.hold_judgements(key, ObjectFamily::Scalars, holding, buffer)
                .await?;
            return Ok((discarded, false));
        }
        // A write of the buffered rows that failed may have stored their object (a timeout after the
        // store committed it): no row is added until it is stored, so the retry is the same object
        // under the same name, which meets the stored one, and no second object over the same `seq`
        // is made.
        if buffer.scalars.sealed {
            self.flush(key, buffer).await?;
        }
        // An object holds one attempt and has one schema.
        if buffer
            .scalars
            .batches
            .first()
            .is_some_and(|held| held.schema() != batch.schema() || buffer.scalars.attempt != attempt)
        {
            self.flush(key, buffer).await?;
        }
        let bytes = batch_bytes(&batch)?;
        if !self.reserve(bytes) {
            // Writing this rank's own buffer may make the room; otherwise refuse.
            self.flush(key, buffer).await?;
            if !self.reserve(bytes) {
                return Err(Status::resource_exhausted("ingest buffer full"));
            }
        }
        buffer.seq_watermarks.insert(attempt, Some(last));
        if buffer.scalars.batches.is_empty() {
            buffer.scalars.first_seq = first;
            // The timed flush writes the rank once its oldest row has waited, of either kind.
            buffer.since.get_or_insert_with(Instant::now);
        }
        Self::note_kept(
            &mut buffer.proofs,
            &mut buffer.scalars.buffered,
            attempt,
            &batch,
            checked,
        );
        let scalars = &mut buffer.scalars;
        scalars.attempt = attempt;
        scalars.last_seq = last;
        scalars.rows += batch.num_rows();
        scalars.bytes += bytes;
        scalars.batches.push(batch);
        let holding = self
            .judge(
                key,
                attempt,
                ObjectFamily::Scalars,
                &sent,
                &discarded_rows,
                buffer,
                checked,
            )
            .await?;
        self.hold_judgements(key, ObjectFamily::Scalars, holding, buffer)
            .await?;
        Ok((discarded, true))
    }

    /// Reads the rank's order from the store once since this server took it up: its
    /// `attempts.json`, or, for a store written before contract 1, the attempts it holds rows of
    /// (parts or `scalars-*` objects) in numeric order with the attempt the watchdog shows for the
    /// rank last.
    async fn load_order(&self, key: &Key) -> Result<(), Status> {
        if self.watchdog.order_loaded(key) {
            return Ok(());
        }
        let unreadable = |error: crate::storage::Error| Status::unavailable(format!("cannot read the store: {error}"));
        let order = match self.storage.read_attempts(&key.0, key.1).await.map_err(unreadable)? {
            Some(order) => order,
            None => {
                let stored = self
                    .storage
                    .attempts_with_rows(&key.0, key.1)
                    .await
                    .map_err(unreadable)?;
                AttemptOrder::legacy(&stored, self.watchdog.shown_attempt(key))
            }
        };
        self.watchdog.load_order(key, order, Instant::now());
        Ok(())
    }

    /// Gives every attempt not known yet its place in the rank's order (contract 1): `claim`, the
    /// attempt a process names as its own, after every attempt known; `rows`, attempts seen only in
    /// rows that `claim`'s process sent, just before it. A new place is written to `attempts.json`
    /// before anything of it is taken: when the write fails, nothing is placed and the caller is
    /// refused with `UNAVAILABLE`, which its sender retries (decided Nov 19, 2026). The order the
    /// server acknowledged is then always the one a restarted server reads.
    pub(super) async fn place(&self, key: &Key, claim: Option<i64>, rows: &[i64]) -> Result<(), Status> {
        let lock = locked(&self.order_locks).entry(key.clone()).or_default().clone();
        let _held = lock.lock().await;
        self.load_order(key).await?;
        let mut order = self.watchdog.order(key);
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as i64);
        let mut changed = claim.is_some_and(|attempt| order.place_claim(attempt, now_ms));
        for attempt in rows {
            changed |= order.place_rows(*attempt, claim, now_ms);
        }
        if !changed {
            return Ok(());
        }
        if let Err(error) = self.storage.write_attempts(&key.0, key.1, &order).await {
            return Err(Status::unavailable(format!(
                "cannot write the attempt order of {} rank {}: {error}",
                key.0, key.1
            )));
        }
        order.on_disk = true;
        self.watchdog.set_order(key, order, Instant::now());
        Ok(())
    }
}

/// What the rank's batches of `source` told and did not have acknowledged (`RankBuffer::unacknowledged`): kept for one
/// source at a time, started afresh when what is kept is of another.
fn told_of<'a>(unacknowledged: &'a mut Option<Unacknowledged>, source: &str) -> &'a mut Unacknowledged {
    if unacknowledged.as_ref().is_some_and(|told| told.source != source) {
        *unacknowledged = None;
    }
    unacknowledged.get_or_insert_with(|| Unacknowledged {
        source: source.to_string(),
        ..Unacknowledged::default()
    })
}
