//! Storing what a rank's buffer holds and acknowledging it: a rank's rows as one part, then its scalar-only rows as one
//! `scalars-*` object, then the ledger's entry, and only then the acknowledgement ([`Ingest::flush`],
//! `Ingest::flush_scalars`); the timed flush of every buffer that has waited `flush_interval` ([`Ingest::flush_due`],
//! [`Ingest::spawn_flusher`]); and the end of serving, which refuses new batches and stores everything held
//! ([`Ingest::shutdown`], [`Ingest::stop`]). It may use the parent's types and methods (the proof's
//! among them: `append_ledgers`) and the store's.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use tonic::Status;

use super::{behind, put_result, reported, Ingest, Key, RankBuffer, ScalarBuffer, Stored, FLUSH_CONCURRENCY};
use crate::lock::locked;
use crate::storage::ObjectFamily;

impl Ingest {
    /// Stores what the buffer holds as one part, then acknowledges the offset it covers.
    /// On a store error the rows stay buffered and a later flush tries again.
    pub(super) async fn flush(&self, key: &Key, buffer: &mut RankBuffer) -> Result<(), Status> {
        if !buffer.batches.is_empty() {
            let created = self
                .storage
                .create_part(
                    &key.0,
                    key.1,
                    buffer.attempt,
                    &buffer.batches,
                    buffer.min_step,
                    buffer.max_step,
                )
                .await;
            let created = match created {
                Ok(created) => created,
                Err(error) => {
                    buffer.sealed = true;
                    return Err(Status::unavailable(format!("cannot write to the store: {error}")));
                }
            };
            buffer.sealed = false;
            // The proof (lane S2): a part created lists in the attempt's next entry with its rows' receipts; one whose
            // name holds other rows (`Differs`; until lane S2 a sealed buffer tried it again for ever) makes its rows
            // conflicts, recorded and acknowledged as such, and the buffer is let go.
            let kept = self
                .object_created(
                    key,
                    buffer.attempt,
                    ObjectFamily::Part,
                    &created,
                    (buffer.min_step, buffer.max_step),
                    &buffer.batches,
                    &mut buffer.buffered,
                    &mut buffer.proofs,
                )
                .await;
            let kept = match kept {
                Ok(kept) => kept,
                Err(status) => {
                    buffer.sealed = true;
                    return Err(status);
                }
            };
            if kept {
                let part = (buffer.attempt, buffer.max_step);
                let owner = self.watchdog.owner(key);
                let report = locked(&self.reports).get(key).map(reported);
                let mut stored = locked(&self.stored);
                let entry = stored.entry(key.clone()).or_insert(Stored {
                    newest: part,
                    behind_since: None,
                });
                // The newest part of the owner attempt: a part of another attempt (a backlog, a
                // late row of an earlier one) does not make the owner's report behind (RS05).
                if entry.newest.0 == part.0 {
                    entry.newest.1 = entry.newest.1.max(part.1);
                } else if owner == Some(part.0) {
                    entry.newest = part;
                }
                if entry.behind_since.is_none() && report.is_none_or(|report| behind(report, entry.newest)) {
                    entry.behind_since = Some(Instant::now());
                }
            }
            // L30: the steps confirmed late inside the part are counted now that it is stored.
            let late = std::mem::take(&mut buffer.late_steps).len() as u64;
            self.watchdog.late_confirmed(key, late, Instant::now());
            self.used.fetch_sub(buffer.bytes, Ordering::SeqCst);
            buffer.batches = Vec::new();
            buffer.rows = 0;
            buffer.bytes = 0;
            buffer.since = None;
            buffer.note_held();
        }
        // Then the scalar-only rows, in an object of their own (`WAVE_AL_CONTRACT.md` section 4.5),
        // and only then the acknowledgement: an offset is acknowledged once every row before it is
        // stored, of both kinds; it waits for the next flush that stores the scalar rows.
        self.flush_scalars(key, buffer).await?;
        // Then the ledger of each attempt (contract point 8), and only then the acknowledgement.
        self.append_ledgers(key, &mut buffer.proofs).await?;
        // Each stream owed an offset is told it, with its own batches' counts, the stream that sent last told last.
        let mut owed = std::mem::take(&mut buffer.owed);
        let mut told = false;
        for stream in &mut owed {
            let Some(offset) = stream.offset.take() else { continue };
            told = true;
            let mut reply = self.acknowledgement(offset);
            buffer.proofs.acknowledged(stream.ack.id, &mut reply);
            // The rows received that the offset covers are acknowledged only when the answer was sent: a stream whose
            // sender is gone has them sent again, and they are not counted again.
            if stream.ack.acknowledge(offset, put_result(&reply)) {
                stream.ack.tally.told.fetch_max(offset, Ordering::SeqCst);
                buffer
                    .proofs
                    .acknowledged_up_to(stream.ack.id, stream.source.as_deref(), offset);
                buffer.proofs.reconcile_unacknowledged(&self.used);
            }
            if let Some(source) = &stream.source {
                let told = buffer.told_by_source.entry(source.clone()).or_insert(offset);
                *told = (*told).max(offset);
            }
        }
        // The attempts touched are let go only once an acknowledgement named them, as before: a flush that tells no
        // stream anything (one that makes room in the middle of a batch) keeps them for the batch's own.
        if told {
            buffer.proofs.acknowledgements_sent();
        }
        // An idle folder's rows let go of the buffer once nothing they sent waits (round 3 of lane FR-4):
        // a field cleared under the lock already held, so the acknowledgement path holds it no longer.
        let idle = buffer.batches.is_empty() && buffer.scalars.batches.is_empty();
        owed.retain(|stream| !(stream.ack.idle_release && stream.offset.is_none() && idle));
        buffer.owed = owed;
        Ok(())
    }

    pub(super) async fn flush_key(&self, key: &Key) -> Result<(), Status> {
        let buffer = self.buffer(key);
        let mut buffer = self.hold(&buffer).await;
        self.flush(key, &mut buffer).await
    }

    /// Stores the rank's buffered scalar-only rows as one `scalars-*` object (section 4.5), after its
    /// step part. On a store error the rows stay buffered and the buffer takes no new scalar row
    /// until a write of them succeeds (`ScalarBuffer::sealed`); the timed flush tries again after
    /// `flush_interval`.
    async fn flush_scalars(&self, key: &Key, buffer: &mut RankBuffer) -> Result<(), Status> {
        if buffer.scalars.batches.is_empty() {
            return Ok(());
        }
        let scalars = &buffer.scalars;
        let created = self
            .storage
            .create_scalars(
                &key.0,
                key.1,
                scalars.attempt,
                &scalars.batches,
                scalars.first_seq,
                scalars.last_seq,
            )
            .await;
        let created = match created {
            Ok(created) => created,
            Err(error) => {
                buffer.scalars.sealed = true;
                buffer.since.get_or_insert_with(Instant::now);
                let message = format!("cannot write the scalar rows to the store: {error}");
                crate::say_err!("tensorquill-server: {} rank {}: {message}", key.0, key.1);
                return Err(Status::unavailable(message));
            }
        };
        // As for a part (`flush`): `Differs` makes the rows conflicts, recorded, and lets them go.
        let range = (buffer.scalars.first_seq, buffer.scalars.last_seq);
        let attempt = buffer.scalars.attempt;
        let RankBuffer { scalars, proofs, .. } = &mut *buffer;
        if let Err(status) = self
            .object_created(
                key,
                attempt,
                ObjectFamily::Scalars,
                &created,
                range,
                &scalars.batches,
                &mut scalars.buffered,
                proofs,
            )
            .await
        {
            buffer.scalars.sealed = true;
            buffer.since.get_or_insert_with(Instant::now);
            return Err(status);
        }
        self.used.fetch_sub(buffer.scalars.bytes, Ordering::SeqCst);
        let attempt = buffer.scalars.attempt;
        buffer.scalars = ScalarBuffer {
            attempt,
            ..ScalarBuffer::default()
        };
        // The step part, if any, was stored before: nothing of either kind waits now.
        buffer.since = None;
        Ok(())
    }

    /// Writes every buffer whose oldest row has waited `flush_interval`. Ranks are written
    /// concurrently (up to `FLUSH_CONCURRENCY`): on an object store each write is a round
    /// trip, and 64 of them one after another would take longer than the interval.
    pub async fn flush_due(&self) {
        futures::stream::iter(self.all_buffers())
            .for_each_concurrent(FLUSH_CONCURRENCY, |(key, buffer)| async move {
                let mut buffer = self.hold(&buffer).await;
                if *self.stopping.borrow() {
                    // After `stop`, a rank this round has not started on is left to `shutdown`,
                    // so a stop waits for the writes in progress, not for a whole round.
                    return;
                }
                if buffer
                    .since
                    .is_some_and(|since| since.elapsed() >= self.config.flush_interval)
                {
                    if let Err(status) = self.flush(&key, &mut buffer).await {
                        crate::say_err!("tensorquill-server: {}", status.message());
                    }
                }
            })
            .await;
    }

    /// Runs `flush_due` until `stop`, which lets a round in progress finish.
    pub fn spawn_flusher(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let ingest = self.clone();
        let mut stopping = self.stopping.subscribe();
        let period = (self.config.flush_interval / 10).clamp(Duration::from_millis(10), Duration::from_secs(1));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(period);
            loop {
                // The stop is looked for between rounds only, never during one.
                tokio::select! {
                    biased;
                    _ = stopping.wait_for(|stop| *stop) => return,
                    _ = ticker.tick() => {}
                }
                ingest.flush_due().await;
            }
        })
    }

    /// Refuses new batches and writes everything buffered. Called on `SIGTERM`, by `stop`. Ranks are
    /// written concurrently, so the time taken does not grow with the number of ranks; with
    /// a failing store it is bounded by the store's retry time, not multiplied by the ranks.
    pub async fn shutdown(&self) -> Result<(), Status> {
        self.closed.store(true, Ordering::SeqCst);
        let results: Vec<Result<(), Status>> = futures::stream::iter(self.all_buffers())
            .map(|(key, buffer)| async move {
                let mut buffer = self.hold(&buffer).await;
                self.flush(&key, &mut buffer).await
            })
            .buffer_unordered(FLUSH_CONCURRENCY)
            .collect()
            .await;
        results.into_iter().collect::<Result<Vec<_>, _>>().map(|_| ())
    }

    /// The end of serving, on `SIGTERM`, in the order that leaves the store consistent. No batch
    /// is taken from here on. A judge's call in progress ends first, and those after it are refused.
    /// The timed flush and the status writer (`tasks`, from `spawn_flusher` and `spawn_watchdog`)
    /// finish the round they are in and end. Then every buffer is written (`shutdown`), and only then
    /// is each run's status written to say the server stopped, so the last `watchdog.json` comes after
    /// the last part. The status is written even when a buffer could not be, and that error is returned
    /// after it; with the file off (`watchdog_interval` zero) none is written.
    pub async fn stop(&self, tasks: impl IntoIterator<Item = tokio::task::JoinHandle<()>>) -> Result<(), Status> {
        self.closed.store(true, Ordering::SeqCst);
        self.stopping.send_replace(true);
        // A judge's call in progress ends before the last statuses; those after it are refused.
        drop(self.intake_lock.lock().await);
        for task in tasks {
            let _ = task.await;
        }
        let flushed = self.shutdown().await;
        // A zero interval turns the status file off, at shutdown too (RS14).
        if !self.config.watchdog_interval.is_zero() {
            self.write_watchdog_stopped().await;
        }
        flushed
    }
}
