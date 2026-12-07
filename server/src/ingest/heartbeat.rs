//! The `heartbeat` action: what its body says (the helpers of [`Heartbeat`], which stays in the parent because the
//! service and the folder's beat file read its fields: the stack kept within [`MAX_HEARTBEAT_STACK_BYTES`], the capture
//! stop and its step), and what a beat does ([`Ingest::attempt_seen`], [`Ingest::heartbeat`], `Ingest::beat`): its
//! attempt placed, then taken by the watchdog unless its attempt does not own the rank. It may use the parent's types
//! and methods and the watchdog's; the service calls it.

use std::time::Instant;

use serde::Deserialize;
use tonic::Status;

use super::{Comeback, Heartbeat, Ingest};

/// A heartbeat larger than this keeps its phase and work and loses its stack.
pub(super) const MAX_HEARTBEAT_STACK_BYTES: usize = 64 * 1024;

pub(super) fn kept_stack(stack: Option<serde_json::Value>, heartbeat_bytes: usize) -> Option<serde_json::Value> {
    stack.filter(|stack| stack.is_object() && heartbeat_bytes <= MAX_HEARTBEAT_STACK_BYTES)
}

/// A key that is present, whatever its value, null included: `Option<Value>` alone reads null as
/// absent.
pub(super) fn present<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<serde_json::Value>, D::Error> {
    serde_json::Value::deserialize(deserializer).map(Some)
}

/// The step a heartbeat says capture stopped at ([`crate::watchdog::StoppedAt`]): None when the
/// beat has no `capture_stopped_step` (a sender older than the key), a step for a whole number of
/// at least 0, and null for null or any other value, as the SDK's sender sends anything that is not
/// a step (a bool, a negative number, a float, a string): the key says the sender knows it, and the
/// value names no step.
fn stopped_at(value: Option<&serde_json::Value>) -> crate::watchdog::StoppedAt {
    let value = value?;
    Some(value.as_i64().filter(|step| *step >= 0))
}

impl Heartbeat {
    /// The capture stop this beat says, as the server keeps it: the reason and the step it
    /// stopped at. None when it says nothing stopped.
    pub(super) fn stop(&self) -> Option<(String, crate::watchdog::StoppedAt)> {
        let reason = capture_reason(self.capture_stopped.as_ref())?;
        Some((reason, stopped_at(self.capture_stopped_step.as_ref())))
    }
}

/// The capture stop a heartbeat's body says ([`Heartbeat::stop`]), read as the `heartbeat` action
/// reads it: for tests of the status, which take it from there.
#[cfg(test)]
pub(crate) fn heartbeat_stop(body: &[u8]) -> Option<(String, crate::watchdog::StoppedAt)> {
    serde_json::from_slice::<Heartbeat>(body).ok()?.stop()
}

/// The reason a heartbeat's `capture_stopped` gives, none when it says nothing stopped.
fn capture_reason(value: Option<&serde_json::Value>) -> Option<String> {
    match value? {
        serde_json::Value::Null => None,
        serde_json::Value::String(word) if !word.is_empty() => Some(word.chars().take(40).collect()),
        _ => Some("unknown".to_string()),
    }
}

pub(super) fn default_phase() -> String {
    crate::watchdog::TRAIN.to_string()
}

impl Ingest {
    /// The attempt a heartbeat names (see `Watchdog::attempt_seen`): false for a process of an
    /// earlier attempt still beating, whose beat is then not taken.
    pub fn attempt_seen(&self, run_id: &str, rank: i32, attempt: i64) -> bool {
        self.watchdog
            .attempt_seen(&(run_id.to_string(), rank), attempt, Instant::now())
    }

    /// A heartbeat from a rank's own process.
    pub fn heartbeat(
        &self,
        run_id: &str,
        rank: i32,
        phase: &str,
        interval_seconds: f64,
        work: Option<i64>,
        stack: Option<serde_json::Value>,
    ) {
        self.watchdog.heartbeat(
            &(run_id.to_string(), rank),
            phase,
            interval_seconds,
            work,
            stack,
            Instant::now(),
        );
    }

    /// A heartbeat: its attempt placed (and the beat refused when that cannot be stored), then
    /// taken unless its attempt does not own the rank, with its capture stop if it says one.
    pub(super) async fn beat(&self, beat: Heartbeat, stack: Option<serde_json::Value>) -> Result<(), Status> {
        let key = (beat.run_id.clone(), beat.rank);
        let how = beat.attempt.map_or(Comeback::Unknown, Comeback::Attempt);
        // A rank of a run this server let go of: the run comes back first, every rank it named with it; and
        // again, from what is remembered of it (pinned meanwhile), if a pass let it go while its attempt was
        // placed (`told`; round 6 of lane FR-4).
        let _pinned = self.pinned(&key.0);
        self.told(&key, how, || ());
        if let Some(attempt) = beat.attempt {
            self.place(&key, Some(attempt), &[]).await?;
        }
        let taken = self.told(&key, how, || {
            beat.attempt
                .is_none_or(|attempt| self.attempt_seen(&beat.run_id, beat.rank, attempt))
        });
        if beat.attempt.is_some() {
            self.reconcile_streams(&key);
        }
        if !taken {
            return Ok(());
        }
        let phase: String = beat.phase.chars().take(40).collect();
        self.told(&key, how, || {
            if let Some((reason, step)) = beat.stop() {
                self.watchdog.capture_stopped_at(&key, &reason, step, Instant::now());
            }
            self.heartbeat(
                &beat.run_id,
                beat.rank,
                &phase,
                beat.interval_seconds.unwrap_or(0.0),
                beat.work,
                stack,
            );
        });
        Ok(())
    }
}
