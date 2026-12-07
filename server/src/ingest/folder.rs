//! The entries the folder route's reader (`--records`, `crate::folder`) hands a records folder through, each doing what a
//! stream's do: a rank's rows taken as one `DoPut` stream of the rank takes them ([`FolderRows`],
//! [`Ingest::folder_rows`]), its beat file ([`read_beat_file`], [`Ingest::folder_beat`]), its end marker or stop notice
//! ([`Ingest::folder_end`]), whether its liveness can be judged ([`Ingest::folder_liveness`]) and the lines its reader
//! skipped and left out ([`Ingest::folder_lines`]). It may use the parent's types and methods and the watchdog's; the
//! folder reader calls it.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use arrow::record_batch::RecordBatch;
use arrow_flight::PutResult;
use tokio::sync::mpsc;
use tonic::Status;

use super::{folder_key, AckSender, Comeback, Heartbeat, Ingest, Key, StreamTally, NEXT_ACK};
use crate::watchdog::{FolderBeat, RankEnd};

impl Ingest {
    /// One look at a folder's rank's beat file (lane FR-2's folder reader; the folder route's page,
    /// sections 5.3 and 6), the entry that does for a folder what the `heartbeat` action does for a
    /// stream. Its attempt is placed in the rank's order first, as a heartbeat's is (refused with
    /// `UNAVAILABLE` when that cannot be stored, as a heartbeat is); then [`Watchdog::folder_beat`] takes
    /// it. It may be called at every look, changed or not (a look with the same `(attempt, beat)` is no
    /// beat, and costs a lookup; one that shows nothing new about a rank of a run this server let go of
    /// changes nothing, `nothing_new`), and at least once a beat interval, so the rank's freshness is
    /// judged as the file is seen; never with a time from the file. Returns whether the look was a beat.
    /// A run ID or rank a stream could not name is refused with `INVALID_ARGUMENT`, as a stream's
    /// descriptor is.
    pub async fn folder_beat(&self, run_id: &str, rank: i32, beat: &FolderBeat) -> Result<bool, Status> {
        let key = folder_key(run_id, rank)?;
        let how = beat.attempt.map_or(Comeback::Unknown, Comeback::Attempt);
        let _pinned = self.pinned(&key.0);
        if let Some(attempt) = beat.attempt {
            if self.older_than_settled(&key, attempt).await? {
                return Ok(false);
            }
        }
        if self.nothing_new(&key, how, |rank| rank.beat_unchanged(beat)).await? {
            return Ok(false);
        }
        if let Some(attempt) = beat.attempt {
            self.place(&key, Some(attempt), &[]).await?;
        }
        let taken = self.told(&key, how, || self.watchdog.folder_beat(&key, beat, Instant::now()));
        if beat.attempt.is_some() {
            self.reconcile_streams(&key);
        }
        Ok(taken)
    }

    /// A folder's rank's end (lane FR-2; sections 5.1 and 9 of the folder route's page): `Some` for an
    /// end marker (`RankEnd::closed` with its `outcome` and `exception`) or a stop notice
    /// (`RankEnd::capture_stopped` with its `reason` and `step`) that matches the records file's size,
    /// the notice when there are both; `None` when the reader no longer finds one it gave (see
    /// [`Watchdog::folder_end`]). The same `ended` a stream's end batch gives. May be given at every look.
    ///
    /// `attempt` is the attempt the marker or notice names: placed in the rank's order as a beat's is
    /// (refused with `UNAVAILABLE` when that cannot be stored), then a claim, so an end of an attempt placed
    /// before the owner is not taken (`false`). `false` too for a look that shows nothing new about a rank
    /// of a run this server let go of (`nothing_new`), which changes nothing.
    pub async fn folder_end(
        &self,
        run_id: &str,
        rank: i32,
        end: Option<RankEnd>,
        attempt: Option<i64>,
    ) -> Result<bool, Status> {
        let key = folder_key(run_id, rank)?;
        let how = end.as_ref().and(attempt).map_or(Comeback::Unknown, Comeback::Attempt);
        let _pinned = self.pinned(&key.0);
        if self
            .nothing_new(&key, how, |rank| rank.end_unchanged(end.as_ref(), attempt))
            .await?
        {
            return Ok(false);
        }
        if let (Some(_), Some(attempt)) = (&end, attempt) {
            self.place(&key, Some(attempt), &[]).await?;
        }
        let taken = self.told(&key, how, || {
            self.watchdog.folder_end(&key, end, attempt, Instant::now())
        });
        if attempt.is_some() {
            self.reconcile_streams(&key);
        }
        Ok(taken)
    }

    /// Whether a folder's rank's liveness can be judged (lane FR-2; section 5.4 of the folder route's
    /// page): `Some(reason)` for a rank with no beat file, and for every rank of a records folder on a
    /// network filesystem; `None` once it can be, by its beat file. See [`Watchdog::folder_liveness`]. A
    /// look that shows nothing new about a rank of a run this server let go of changes nothing.
    pub async fn folder_liveness(&self, run_id: &str, rank: i32, not_checked: Option<&str>) -> Result<(), Status> {
        let key = folder_key(run_id, rank)?;
        let _pinned = self.pinned(&key.0);
        if self
            .nothing_new(&key, Comeback::Same, |rank| rank.liveness_unchanged(not_checked))
            .await?
        {
            return Ok(());
        }
        self.told(&key, Comeback::Same, || {
            self.watchdog.folder_liveness(&key, not_checked, Instant::now())
        });
        Ok(())
    }

    /// The lines of a folder's rank's records file its reader skipped and left out (lane FR-2; section
    /// 2.2 of the folder route's page): the totals it keeps in its offset object, written in the rank's
    /// entry as `lines_skipped` and `lines_left_out` when not zero. A look that shows nothing new about a
    /// rank of a run this server let go of changes nothing.
    pub async fn folder_lines(
        &self,
        run_id: &str,
        rank: i32,
        lines_skipped: u64,
        lines_left_out: u64,
    ) -> Result<(), Status> {
        let key = folder_key(run_id, rank)?;
        let _pinned = self.pinned(&key.0);
        if self
            .nothing_new(&key, Comeback::Same, |rank| {
                rank.lines_unchanged(lines_skipped, lines_left_out)
            })
            .await?
        {
            return Ok(());
        }
        self.told(&key, Comeback::Same, || {
            self.watchdog
                .folder_lines(&key, lines_skipped, lines_left_out, Instant::now())
        });
        Ok(())
    }

    /// The rows of a folder's rank (lane FR-2; the folder route's page, sections 1 and 10), taken as one
    /// `DoPut` stream of the rank takes them: [`FolderRows`]. A run ID or rank a stream could not name is
    /// refused with `INVALID_ARGUMENT`, as a stream's descriptor is.
    pub fn folder_rows(self: &Arc<Self>, run_id: &str, rank: i32) -> Result<FolderRows, Status> {
        let key = folder_key(run_id, rank)?;
        let (responses, acks) = mpsc::unbounded_channel();
        Ok(FolderRows {
            ingest: self.clone(),
            key,
            ack: AckSender {
                id: NEXT_ACK.fetch_add(1, Ordering::SeqCst),
                responses,
                keepalive: Arc::default(),
                tally: Arc::new(StreamTally {
                    acknowledged: std::sync::atomic::AtomicI64::new(-1),
                    told: std::sync::atomic::AtomicI64::new(-1),
                    claimed: std::sync::atomic::AtomicI64::new(-1),
                    accepted: std::sync::atomic::AtomicI64::new(-1),
                    ..StreamTally::default()
                }),
                idle_release: true,
            },
            acks,
            named: false,
        })
    }
}

/// The rows of one rank of a records folder (lane FR-2's folder reader), taken as one `DoPut` stream of
/// the rank takes them: each batch (one the converter makes, `convert`, with the metadata the sender
/// would give it, version 3 with each row's hash and place) read and checked as a stream's batch is (`batch_metadata`: the version, the
/// run and rank, the world size), its attempts placed, its rows past the step and `seq` watermarks kept
/// and dropped and counted as a stream's are (`accept`), stored in a part every `flush_steps` steps or
/// `flush_interval` (the timed flush), and only then acknowledged. The rank's liveness and end are not
/// this one's: they are its beat file's and its end marker's ([`Ingest::folder_beat`],
/// [`Ingest::folder_end`]), so nothing here opens or ends a stream of the rank for the watchdog.
///
/// The reader moves a records file's offset only to an offset acknowledged here ([`FolderRows::acknowledged`]),
/// so a step is never lost and the watermarks, read again from the store, store none twice (section 10,
/// F4). After an error, as after a stream's, the reader makes another one and reads again from the
/// offset last acknowledged. One a rank at a time; [`FolderRows::close`] at the end, which stores what is
/// held and lets the rank go once nothing more is to be acknowledged.
pub struct FolderRows {
    ingest: Arc<Ingest>,
    key: Key,
    ack: AckSender,
    acks: mpsc::UnboundedReceiver<Result<PutResult, Status>>,
    named: bool,
}

impl FolderRows {
    /// One batch, as a stream's batch is taken: `Ok` once its rows are held (stored and acknowledged
    /// when a part is written, not before), or the status a stream would have ended with (nothing of the
    /// batch kept but what a stream would have kept).
    pub async fn put(&mut self, batch: RecordBatch, app_metadata: &[u8]) -> Result<(), Status> {
        let tally = &self.ack.tally;
        tally.batches.fetch_add(1, Ordering::SeqCst);
        tally.rows.fetch_add(batch.num_rows() as u64, Ordering::SeqCst);
        tally.bytes.fetch_add(app_metadata.len() as u64, Ordering::SeqCst);
        self.ingest
            .take_batch(&self.key, None, &mut self.named, batch, app_metadata, &self.ack)
            .await
            .map(|_| ())
    }

    /// The highest offset acknowledged so far (every row before it stored), none before the first. The
    /// timed flush acknowledges too, between calls.
    pub fn acknowledged(&mut self) -> Option<i64> {
        while self.acks.try_recv().is_ok() {}
        Some(self.ack.tally.acknowledged.load(Ordering::SeqCst)).filter(|offset| *offset >= 0)
    }

    /// Stores what the rank holds now, as a stream's end does, and returns the offset acknowledged.
    pub async fn flush(&mut self) -> Result<Option<i64>, Status> {
        self.ingest.flush_key(&self.key).await?;
        Ok(self.acknowledged())
    }

    /// [`FolderRows::flush`], then lets the rank's buffer go of this one (as a stream that ends), so the
    /// run can be let go of once it is settled.
    pub async fn close(mut self) -> Result<Option<i64>, Status> {
        let flushed = self.flush().await;
        self.ingest.detach(&self.key, &self.ack).await;
        flushed
    }
}

/// A rank's beat file read (the folder route's page, section 5.2): `{"marker": "tensorquill_beat",
/// "version": 1, "run_id", "rank", "attempt", "phase", "work", "beat", "interval_seconds"}`, with
/// `capture_stopped` and `capture_stopped_step` once capture has stopped. None for bytes that are not
/// such a file of `run_id` and `rank` (not JSON, another marker or version, another run or rank, no whole
/// `beat` counter). The other fields are read as a heartbeat's are: the phase (40 characters, `train`
/// when absent), the interval, the work counter, the attempt, and the capture stop's reason and step.
/// Any other key (a time written in it among them) is not read. It reads the bytes it is given whole, with
/// no limit of its own: the caller bounds the read (the SDK writes a beat file of a few hundred bytes).
pub fn read_beat_file(bytes: &[u8], run_id: &str, rank: i32) -> Option<FolderBeat> {
    let value: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    if value.get("marker")? != "tensorquill_beat" || value.get("version")? != 1 {
        return None;
    }
    let beat = value.get("beat")?.as_i64()?;
    let read: Heartbeat = serde_json::from_value(value).ok()?;
    if read.run_id != run_id || read.rank != rank {
        return None;
    }
    let stop = read.stop();
    Some(FolderBeat {
        attempt: read.attempt,
        beat,
        phase: read.phase.chars().take(40).collect(),
        interval_seconds: read
            .interval_seconds
            .filter(|seconds| seconds.is_finite())
            .unwrap_or(0.0),
        work: read.work,
        capture_stopped_step: stop.as_ref().and_then(|(_, step)| *step),
        capture_stopped: stop.map(|(reason, _)| reason),
    })
}
