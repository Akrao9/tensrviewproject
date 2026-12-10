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
                if entry.newest.0 == part.0 {
                    entry.newest.1 = entry.newest.1.max(part.1);
                } else if owner == Some(part.0) {
                    entry.newest = part;
                }
                if entry.behind_since.is_none() && report.is_none_or(|report| behind(report, entry.newest)) {
                    entry.behind_since = Some(Instant::now());
                }
            }
            let late = std::mem::take(&mut buffer.late_steps).len() as u64;
            self.watchdog.late_confirmed(key, late, Instant::now());
            buffer.bytes.release();
            #[cfg(test)]
            super::injected::here(&key.0, super::injected::Point::Released);
            buffer.batches = Vec::new();
            buffer.rows = 0;
            buffer.since = None;
            buffer.note_held();
        }
        self.flush_scalars(key, buffer).await?;
        self.append_ledgers(key, &mut buffer.proofs, &mut buffer.since).await?;
        let mut owed = std::mem::take(&mut buffer.owed);
        let mut told = false;
        for stream in &mut owed {
            let Some(offset) = stream.offset.take() else { continue };
            told = true;
            let mut reply = self.acknowledgement(offset);
            buffer.proofs.acknowledged(stream.ack.id, &mut reply);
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
        if told {
            buffer.proofs.acknowledgements_sent();
        }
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
        buffer.scalars.bytes.release();
        let attempt = buffer.scalars.attempt;
        buffer.scalars = ScalarBuffer {
            attempt,
            ..ScalarBuffer::default()
        };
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
        drop(self.intake_lock.lock().await);
        for task in tasks {
            let _ = task.await;
        }
        let flushed = self.shutdown().await;
        if !self.config.watchdog_interval.is_zero() {
            self.write_watchdog_stopped().await;
        }
        flushed
    }
}
