//! Taking one batch's rows into the rank's buffer (`Ingest::accept`): its rows taken apart
//! ([`rows`](super::rows)), each attempt placed in the rank's order (`Ingest::load_order`, `Ingest::place`), the rows
//! above the attempt's step and `seq` watermarks kept with their proof (`Ingest::watermark`,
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
    after_a_fault, batch_bytes, decoded_rows, keep_new_rows, keep_new_seqs, proving, put_result, refused_at,
    rows_refused, AckSender, BatchMetadata, BatchNews, Comeback, DecodedRows, Ingest, Key, Owed, RankBuffer, Taken,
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
        self.store_id()
            .await
            .map_err(|error| Status::unavailable(format!("cannot read the store's ID: {error}")))?;
        let question = batch.num_rows() == 0 && end_byte_offset == 0;
        if let Some(claimed) = claimed_start.filter(|claimed| !question && *claimed >= 0) {
            let _ = ack
                .tally
                .claimed
                .compare_exchange(-1, claimed, Ordering::SeqCst, Ordering::SeqCst);
        }
        let _pinned = ack.idle_release.then(|| self.pinned(&key.0));
        if ack.idle_release {
            self.recall(key).await?;
        }
        let checked = if question {
            proving::BatchProof::default()
        } else {
            let accepted = ack.tally.accepted.load(Ordering::SeqCst);
            match proving::batch_proof(&batch, metadata, (accepted >= 0).then_some(accepted)) {
                Ok(checked) => checked,
                Err(proving::ProofRefused { refused, rows }) => {
                    if let Some(column) = refused.column {
                        self.batch_refused(key, column, refused_at(&batch, metadata)).await;
                        self.confirm_refusal(key, column, end_byte_offset, metadata.source_id.as_deref(), ack)
                            .await;
                    }
                    return Err(if rows { rows_refused(refused) } else { refused.status });
                }
            }
        };
        let sent_batch = batch.clone();
        let DecodedRows {
            pieces,
            scalar_pieces,
            mut dropped,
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
                        let buffer = self.buffer(key);
                        let mut buffer = self.hold(&buffer).await;
                        let _ = self.flush(key, &mut buffer).await;
                    }
                    return Err(rows_refused(refused));
                }
            }
        };
        self.place(key, sender, &attempts).await?;
        let buffer = self.buffer(key);
        let mut buffer = self.hold(&buffer).await;
        if self.closed.load(Ordering::SeqCst) {
            return Err(Status::unavailable("the server is shutting down"));
        }
        after_a_fault(&buffer, &ack.tally)?;
        let let_go = ack.idle_release && self.remembered_let_go(key);
        if !question {
            buffer.proofs.begin(ack.id);
            let known = sender
                .or(attempts.first().copied())
                .or_else(|| self.watchdog.owner(key));
            if known.is_none() && !dropped_rows.is_empty() {
                proving::abandon(&mut buffer);
                return Err(Status::invalid_argument(
                    "a row of this batch cannot be stored and no attempt is known to record it under: the batch \
                     names no sender_attempt, none of its rows names one, and the rank has none yet; the batch is \
                     refused",
                ));
            }
            let attempt = known.unwrap_or(0);
            match self
                .record_dropped(key, &sent_batch, &dropped_rows, attempt, &checked, &mut buffer.proofs)
                .await
            {
                Ok(again) => {
                    for reason in again {
                        if let Some((_, rows)) = dropped.iter_mut().find(|(column, _)| *column == reason) {
                            *rows -= 1;
                        }
                    }
                    dropped.retain(|(_, rows)| *rows > 0);
                }
                Err(status) => {
                    proving::abandon(&mut buffer);
                    return Err(status);
                }
            }
            match self
                .check_members(key, &sent_batch, &checked, attempt, &mut buffer.proofs)
                .await
            {
                Ok(Ok(())) => {}
                Ok(Err(said)) => {
                    proving::abandon(&mut buffer);
                    drop(buffer);
                    self.batch_refused(key, "source_lines", refused_at(&sent_batch, metadata))
                        .await;
                    self.confirm_refusal(key, "source_lines", end_byte_offset, metadata.source_id.as_deref(), ack)
                        .await;
                    return Err(Status::invalid_argument(said));
                }
                Err(status) => {
                    proving::abandon(&mut buffer);
                    return Err(status);
                }
            }
        }
        let owner = self.watchdog.owner(key);
        let mut taken = Taken::default();
        if let Err(status) = self
            .take_pieces(key, owner, pieces, scalar_pieces, &mut buffer, &mut taken, &checked)
            .await
        {
            proving::abandon(&mut buffer);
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
        buffer.proofs.commit_with_limit(proving::unacknowledged_limit(
            self.config.flush_steps,
            self.config.quota_bytes,
        ));
        buffer.proofs.reconcile_unacknowledged(&self.used);
        let attempt = taken.attempt(owner, buffer.attempt);
        let Taken {
            progressed,
            superseded,
            not_newer,
            scalars_not_newer,
            kept,
            ..
        } = taken;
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
            (false, _) | (true, true) => self.told(key, Comeback::Attempt(news.attempt), || self.tell(key, &news)),
            (true, false) => {
                locked(&self.residue).insert(key.0.clone());
            }
        }
        if question {
            let mut reply = self.acknowledgement(0);
            proving::Proofs::default().acknowledged(ack.id, &mut reply);
            ack.acknowledge(0, put_result(&reply));
            return Ok(());
        }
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
        self.watchdog.not_newer(key, news.not_newer, now);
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
            let (kept, not_newer) = self.accept_attempt(key, attempt, batch, buffer, checked).await?;
            taken.not_newer += not_newer;
            taken.kept |= kept.is_some();
            if let Some((last, rows)) = kept {
                taken.kept_attempt = Some(attempt);
                if owner.is_none_or(|owner| owner == attempt) {
                    taken.progressed = Some((attempt, last));
                } else {
                    taken.superseded += rows as u64;
                }
            }
        }
        for (attempt, batch) in scalar_pieces {
            let (not_newer, kept) = self.accept_scalars(key, attempt, batch, buffer, checked).await?;
            taken.scalars_not_newer += not_newer;
            taken.kept |= kept;
            if kept {
                taken.kept_attempt = Some(attempt);
            }
        }
        Ok(())
    }

    /// Reads and caches the attempt's watermark for `family`, opening its ledger first and flooring at the last key
    /// the ledger names (`AttemptProof::named_last`). For `Part`, the first read also tells the watchdog the step
    /// stored (`Watchdog::stored_step`), so that a rank watched afresh (a restart, a run let go of and brought back)
    /// shows it as its `last_step` though its stream brings no newer step.
    async fn load_watermark(
        &self,
        key: &Key,
        attempt: i64,
        family: ObjectFamily,
        buffer: &mut RankBuffer,
    ) -> Result<Option<i64>, Status> {
        let cached = match family {
            ObjectFamily::Part => buffer.watermarks.get(&attempt).copied(),
            ObjectFamily::Scalars => buffer.seq_watermarks.get(&attempt).copied(),
        };
        if let Some(watermark) = cached {
            debug_assert!(buffer.proofs.has_attempt(attempt));
            return Ok(watermark);
        }
        let floor = self
            .attempt_proof(key, attempt, &mut buffer.proofs)
            .await?
            .named_last(family);
        let stored = match family {
            ObjectFamily::Part => self.storage.max_step(&key.0, key.1, attempt).await,
            ObjectFamily::Scalars => self.storage.max_seq(&key.0, key.1, attempt).await,
        }
        .map_err(|error| Status::unavailable(format!("cannot read the store: {error}")))?;
        let stored = stored.max(floor);
        match family {
            ObjectFamily::Part => {
                buffer.watermarks.insert(attempt, stored);
                if let Some(step) = stored {
                    self.watchdog.stored_step(key, attempt, step);
                }
            }
            ObjectFamily::Scalars => {
                buffer.seq_watermarks.insert(attempt, stored);
            }
        }
        Ok(stored)
    }

    /// The attempt's watermark for `family` (step for `Part`, `seq` for `Scalars`), floored at what its ledger names.
    /// For `Scalars`, also primes the attempt's step watermark on first use so a rank watched afresh that receives only
    /// scalar rows still populates its stored `last_step`.
    async fn watermark(
        &self,
        key: &Key,
        attempt: i64,
        family: ObjectFamily,
        buffer: &mut RankBuffer,
    ) -> Result<Option<i64>, Status> {
        if family == ObjectFamily::Scalars && !buffer.seq_watermarks.contains_key(&attempt) {
            self.load_watermark(key, attempt, ObjectFamily::Part, buffer).await?;
        }
        self.load_watermark(key, attempt, family, buffer).await
    }

    /// Buffers the new rows of a batch whose rows all belong to one attempt. Returns the last step
    /// and the rows kept, if any, and how many rows were not kept because their step was not newer,
    /// less those sent again (`Ingest::judge`).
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
        let watermark = self.watermark(key, attempt, ObjectFamily::Part, buffer).await?;
        let sent = batch.clone();
        let (batch, first, last, discarded, discarded_rows) = keep_new_rows(key, batch, watermark)?;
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
        if batch.num_rows() > 0 {
            if buffer.sealed {
                self.flush(key, buffer).await?;
            }
            if buffer
                .batches
                .first()
                .is_some_and(|held| held.schema() != batch.schema() || buffer.attempt != attempt)
            {
                self.flush(key, buffer).await?;
            }
            let bytes = batch_bytes(&batch)?;
            let reserved = match self.reserve(bytes) {
                Some(reserved) => reserved,
                None => {
                    self.flush(key, buffer).await?;
                    self.reserve(bytes)
                        .ok_or_else(|| Status::resource_exhausted("ingest buffer full"))?
                }
            };
            #[cfg(test)]
            injected::here(&key.0, injected::Point::Reserved);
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
            buffer.bytes.absorb(reserved);
            #[cfg(test)]
            injected::here(&key.0, injected::Point::Accept);
            self.note_kept(&mut buffer.proofs, &mut buffer.buffered, attempt, &batch, checked);
            buffer.proofs.reconcile_unacknowledged(&self.used);
            buffer.batches.push(batch);
            buffer.note_held();
            let (holding, not_newer) = self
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
        buffer.late_steps.append(&mut late);
        let (holding, not_newer) = self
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
    /// not newer, less those sent again (`Ingest::judge`). They are kept apart from the step rows, so they never raise the step watermark (D8)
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
        let watermark = self.watermark(key, attempt, ObjectFamily::Scalars, buffer).await?;
        let sent = batch.clone();
        let (batch, first, last, _, discarded_rows) = keep_new_seqs(key, batch, watermark)?;
        if batch.num_rows() == 0 {
            let (holding, not_newer) = self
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
            return Ok((not_newer, false));
        }
        if buffer.scalars.sealed {
            self.flush(key, buffer).await?;
        }
        if buffer
            .scalars
            .batches
            .first()
            .is_some_and(|held| held.schema() != batch.schema() || buffer.scalars.attempt != attempt)
        {
            self.flush(key, buffer).await?;
        }
        let bytes = batch_bytes(&batch)?;
        let reserved = match self.reserve(bytes) {
            Some(reserved) => reserved,
            None => {
                self.flush(key, buffer).await?;
                self.reserve(bytes)
                    .ok_or_else(|| Status::resource_exhausted("ingest buffer full"))?
            }
        };
        #[cfg(test)]
        injected::here(&key.0, injected::Point::Reserved);
        buffer.seq_watermarks.insert(attempt, Some(last));
        if buffer.scalars.batches.is_empty() {
            buffer.scalars.first_seq = first;
            buffer.since.get_or_insert_with(Instant::now);
        }
        self.note_kept(
            &mut buffer.proofs,
            &mut buffer.scalars.buffered,
            attempt,
            &batch,
            checked,
        );
        buffer.proofs.reconcile_unacknowledged(&self.used);
        let scalars = &mut buffer.scalars;
        scalars.attempt = attempt;
        scalars.last_seq = last;
        scalars.rows += batch.num_rows();
        scalars.bytes.absorb(reserved);
        scalars.batches.push(batch);
        let (holding, not_newer) = self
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
        Ok((not_newer, true))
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
