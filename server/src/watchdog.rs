//! A watchdog that does not depend on the training process: it notices that a rank stopped
//! making progress from what the server itself receives.
//!
//! Progress is a batch that carries a step above the last one kept for the rank. A resend
//! of old rows is not progress, so a sender stuck resending looks silent. Each rank is in
//! one of five states:
//!
//! - `active`: progress within its threshold. The threshold is the larger of a floor and a
//!   multiple of the rank's own recent time between batches, because a batch holds `every`
//!   steps and slow steps make batches far apart.
//! - `silent`: the stream is open but no progress for longer than the threshold. A hung
//!   process keeps its connection open, so this is what a hang looks like.
//! - `reconnecting`: the stream dropped without ending (a crash, or a network failure) a
//!   short while ago; the sender reconnects within seconds when its process is alive. It says
//!   what the connection is doing, not that the rank is well: see "A stopped rank whose stream
//!   drops" below.
//! - `lost`: it dropped and did not come back for longer than the floor.
//! - `finished`: the stream ended cleanly, as `close()` does.
//!
//! Before a rank's first batch is stored there is no step to count from, and the capture holds
//! `every` steps before it writes any, so a job can hang with nothing stored. Such a rank is
//! `starting`, and that is bounded two ways. Once its heartbeats' work counter has risen while
//! it said `train`, it has taken a training step and the counter is its progress: it is
//! `silent` when the counter has stood still for longer than its threshold. Until then (it is
//! compiling, loading data, in its first collective, or it sends no heartbeat) it is `starting`
//! for `--start-seconds` since its last sign of work, then `silent`, and critical
//! `--critical-seconds` after that. A slow first batch is therefore never a stop while its
//! steps are seen, and a slow first step gets a warning first.
//!
//! The run's summary is `stalled` when no rank is active and some are silent or lost,
//! `degraded` when some are silent, lost or never connected while another is active,
//! `finished` when every rank finished and every rank expected has been seen (inside the grace a
//! rank not seen yet is not called missing, and the run is `active` while it waits for it), and
//! `active` otherwise. The server writes it to
//! `runs/<run_id>/watchdog.json` every few seconds, using its own clock, so a reader sees
//! the verdict as of `written_at_ms` whenever it reads. It can only see ranks that
//! connected since the server started (or, after a restart, were in the status of a run that was
//! not finished or abandoned: see below), plus the missing ranks implied by `world_size`
//! (sent by the SDK) or by gaps below the highest rank seen. The thresholds are not
//! calibrated: set `--silent-seconds` above the longest evaluation or checkpoint pause.
//!
//! # The limit of ranks a run
//!
//! A run has at most [`MAX_RANKS`] (100,000) ranks, numbered 0 to 99,999: the one limit of the
//! server, and the SDK's `MAX_EXPECTED_RANKS`. `ingest` refuses a stream or a heartbeat of a rank at
//! or over it and a batch that names a world size over it, with `INVALID_ARGUMENT` (lane AR-4; until
//! Nov 27, 2026 they were taken, and a world size of 2,147,483,647 made every status of its run walk
//! two thousand million ranks and build a list of about 8 GB). The watchdog holds to the same limit
//! whatever it is given, for a status a store already holds and for any caller: a world size over it
//! is not taken (the status writes none, as for a rank that sent none), and a rank at or over it
//! names no rank below it as expected. A status lists at most [`LISTED_RANKS`] (1,000) missing
//! ranks, the lowest, and counts the others in `missing_ranks_omitted`, a key written only when some
//! are left out; the verdict counts them all. The run state's `ranks_unknown` is listed and counted
//! the same way (`ranks_omitted`).
//!
//! # A stopped rank whose stream drops
//!
//! A rank that reads `silent` or `unresponsive` when its stream drops was already stopped, and a
//! hung process that is then killed is the usual way such a stall ends (wave AH, P1-1, decided
//! Nov 22, 2026; until then it read `reconnecting` with no severity for the whole floor, and a
//! run whose one critical rank had just been killed read `active` with no incident). The stall is
//! kept with the rank (`held`): what it read at the drop, and the start of its quiet clock.
//!
//! - While its stream is dropped the rank reads `reconnecting`, and after the floor `lost`, as any
//!   dropped stream does. Its entry carries `stopped_as` (`silent` or `unresponsive`), and its
//!   `severity` is counted on the clock it had: it does not start again at the drop, so a warning
//!   becomes critical on time and a critical rank is never back at warning.
//! - A `reconnecting` rank with a severity is a stopped rank to every reader ([`is_stopped`]): it
//!   is not counted active in the summary, and the run's `rank_silent` or `job_stalled` incident
//!   goes on listing it. The assessment stays what it was until the rank reads `lost`.
//! - A rank that was not stopped at the drop is `reconnecting` with no severity for the floor, as
//!   before. It is judged as it read at the drop, never by how old its last batch is later.
//! - A stream that opens again changes nothing by itself: the rank is judged by its own clocks,
//!   which only a new step moves (or, before its first batch, its work counter), so it reads
//!   `silent` again at once. A new step recovers it as it recovers any silent rank.
//! - A newer attempt that takes the rank clears it ([`Progress::take_attempt`]).
//! - A server restart does not carry it: every rank that was not finished gets a fresh window
//!   (below), as decided Nov 17, 2026.
//!
//! # A restart does not forget what the server saw
//!
//! Every status also carries `restart`, the clocks a restarted server needs for each rank
//! that the rank list itself leaves out (the recent gaps between batches, which give a slow
//! rank its threshold; the work counter; when the stream last changed; the pauses measured).
//! All times in the file are seconds before `written_at_ms`, so the file says how long
//! something had lasted and not when, and a restart on another host or after a long outage
//! needs no wall clock. At startup [`Watchdog::restore`] reads the file of every run that
//! was not finished or abandoned and takes its ranks up under these rules:
//!
//! - Time the server was not running does not count against a rank. It could not have
//!   delivered anything, and a rank that was active when the server stopped must not look
//!   stalled for the few seconds its sender takes to reconnect. Each clock carries on from
//!   what it read when the file was written (after a SIGKILL that is at most `status_refresh`
//!   before the death, which is forgotten; after SIGTERM it is the moment of the stop).
//! - A rank's stream is gone with the process: every rank that was not finished is restored
//!   as `dropped`, and `reconnecting` for the usual time while its sender comes back.
//! - Every rank that was not finished gets a fresh window from the restart (decided Nov 17,
//!   2026; until then a stopped rank kept the quiet time it had, and the warning's clock with
//!   it, so it could come back `critical` in the first file and fire a trigger before its
//!   sender had a chance to reconnect). No verdict clock starts before the restart: a rank that
//!   has shown no training step has `--start-seconds`, as a new rank has, and one that has
//!   stepped has its own silence threshold (`--silent-seconds`, or its slower cadence), since
//!   its process went on and has only to reconnect and send its next batch. Inside the window
//!   a rank whose sender has not come back is `reconnecting`. After it, it is `lost`, or
//!   `unresponsive` if it was that (its heartbeats had stopped: a frozen process cannot
//!   reconnect, and is not a lost connection); a rank that never stepped is critical
//!   `--critical-seconds` after the window, as one called silent before its first step is. A
//!   sender that comes back is judged from the restart: `active` or `starting` until its window
//!   has passed with no progress, then `silent`, and critical as any rank is. The clocks the
//!   status shows (`seconds_since_progress`, `phase_seconds`, the pauses measured) are kept.
//!   The cost: a hang or a killed job that spans a restart is called later by the time it had
//!   already been quiet, and a stalled run reads healthy for the window.
//! - A run is abandoned when it has no open stream and every rank has been disconnected or
//!   finished for `abandon`: it is not restored and its status is no longer refreshed.
//!
//! A status without `restart` (an older server's) is not restored, and the run is watched
//! afresh when a rank connects.
//!
//! # A job started again: which attempt owns a rank
//!
//! Each heartbeat names the session's attempt (from Nov 17, 2026; `attempt_seen`), and each
//! stream's batches name the attempt of the process that sends them (`sender_attempt`, from
//! Nov 19, 2026). Both are claims. A rank's attempts have one order, oldest first, kept in the
//! store's `runs/<run_id>/rank=<rank>/attempts.json` and read back at a restart (contract 1,
//! decided Nov 19, 2026; until then attempts were ordered by number, and a late row of an earlier
//! process took the rank back: RS05). An attempt first met in a claim goes after every attempt
//! known; one first met only in rows goes just before the attempt that sent them. The newest owns
//! the rank. Attempt numbers order nothing: a replacement given a lower number by a host whose
//! clock is behind owns the rank because it was claimed later.
//!
//! A new owner is the job started again, seen before the new attempt stores a step: the status
//! shows the attempt at once with `last_step` null and `attempt_without_steps`, its
//! `seconds_since_progress` counted from that beat, and the rank is
//! judged as one before its first step, from that beat (`starting` for `--start-seconds`, then
//! `silent`, critical `--critical-seconds` later; `reconnecting` for that window while its stream
//! is not open), not from the earlier attempt's last batch. The attempt's first batch ends that,
//! and its first gap is measured from the beat; from then on `last_step` is its own, also below
//! the steps the earlier attempt reached. A beat of the owner (a reconnect) changes nothing. A
//! beat of an earlier attempt (a process still alive) is not taken, and its rows are stored,
//! counted as `superseded_rows`, and never progress. A beat that names no attempt (an older
//! sender) is taken as before, and that sender's attempts are known from their rows, in the order
//! they arrive.
//!
//! A new owner on a rank whose stream had finished is the job started again after a clean end:
//! the rank is no longer finished, but a stream not open yet, `reconnecting` for the start window
//! from that beat and then `lost`, until the new attempt opens its stream (decided Nov 19, 2026).
//! A stream counts for the rank until its first batch names an attempt that does not own it, or
//! until a newer attempt is claimed while it is open; from then its end, clean or not, changes
//! nothing (`stream_superseded`). A stream that ends before sending any batch names no attempt,
//! and its clean end finishes the rank, as before: the server cannot tell it from the new
//! attempt's own (a sender that waited longer than its hold opens its stream before its first beat).
//!
//! # Capture stopped
//!
//! A heartbeat of the owner attempt that carries `capture_stopped` (contract 3, decided Nov 19,
//! 2026) says the session stopped capturing while training may go on: its work counter stands
//! still from then on. The rank reads `capture_stopped`, with no severity and no progress
//! incident, while its beats are fresh or after its stream closed cleanly; it is never `finished`.
//! Beats that stop with the stream open are `unresponsive`, and a dropped stream with no beat since
//! is `reconnecting`, then `lost`, as for any rank. The stop and its reason are in the rank's entry
//! in every state, survive a restart, and go only when a newer attempt owns the rank. A run whose
//! ranks are all stopped or finished reads `capture_stopped`; with another rank active, `degraded`.
//!
//! The beat also says the last step the session committed before it stopped
//! (`capture_stopped_step`, `DETECTOR_RULES_CONTRACT.md` part 7): the entry's `capture_stopped`
//! holds it as `step`, beside `reason`, kept with the reason and over a restart. Step 0 and null
//! (none committed) are different values, and a beat from a sender older than the key gives no
//! `step` key at all.
//!
//! # Dropped rows
//!
//! Rows the ingest drops because a key of theirs is null (RS10) are counted per rank in the rank's
//! entry of its own run's status, once there is one: `dropped_rows`, the total, and
//! `dropped_row_keys`, by the first null key of each row, with the rows whose `schema_version` is
//! not one the server reads under `unsupported_schema_version` (from Nov 20, 2026), and the rows of
//! a version 2 record (`record_version` 2) with no `seq` under `seq` (from wave AO). Batches refused
//! whole, because a key column was missing or of another type, are counted beside them:
//! `refused_batches`, the total, and `refused_batch_keys`, by the column; a refused batch that begins (the lowest
//! place of its rows) at or before the furthest one refused for the same column of its source is the same bytes sent again
//! and is not counted again, also after a restart or once its run was let go of and remembered (by column and source,
//! that place is
//! carried in `restart` as `refused_at`, since Dec 6, 2026; until then only the rank's last refusal, its column and
//! claimed end, was, and two different refused batches sent again in turn after a restart were each counted again:
//! 2, 4, 6 after three restarts, in the review of Nov 29). At most `REFUSALS_KEPT` places a rank: a refusal past them
//! is counted and not remembered, so the count can be over, never under. A rank that dropped or refused none has none
//! of these keys, so its entry is as before. The counts survive a restart (in `restart`). They are a count only:
//! no state, severity, incident or run state comes of them. A batch whose acknowledgement was lost
//! and that is sent again is counted again, so a count is at most the rows dropped (decided
//! Nov 20, 2026; until then the count reached only stderr).
//!
//! # Rows not stored because their step was not newer (L30, wave AE)
//!
//! A row whose step is not above the highest step kept for its attempt is not stored (the rule
//! that drops a replayed row). Two counts say so, each on the rank's entry and in `restart` only
//! when above zero, so a status that counted none is byte for byte as before (contract section 6):
//! `rows_not_newer`, every such row, counted on arrival, a row sent again counted again, with no
//! telling a replay from a step that arrived late; and `late_steps_confirmed`, the distinct steps
//! among them that the server can prove arrived out of order inside one part: above the highest
//! step kept when that part began, not kept, and not counted before in the part, each counted
//! once, when the part is stored. It is a lower bound: a late step that crosses a part's edge is
//! not in it. The rest of `rows_not_newer` is not classified. No such row is stored.
//!
//! # Scalar-only rows not stored because their `seq` was not newer (wave AL, section 4.5)
//!
//! A scalar-only row (one whose `seq` is not null) is deduplicated by `(run_id, rank, attempt, seq)`:
//! one at or below the highest `seq` kept for its attempt is not stored. `scalars_not_newer` counts
//! them, on the rank's entry and in `restart` only when above zero, as `rows_not_newer` is counted:
//! on arrival, a row sent again counted again. Such a row is never progress and never in
//! `rows_not_newer`, which counts step rows only.
//!
//! # A rank's end on its stream (the folder route's page, section 9)
//!
//! A sender of the end message says `end_version` on every batch of its stream and, at its own close,
//! sends the rank's end as `rank_end` on the metadata of an empty last batch ([`RankEnd`]): closed, closed
//! by an exception (with the exception's type), or capture stopped (with the reason and the last step
//! committed, or null). The end counts only once the stream's input has ended without error and what it
//! held is stored; it is written in the rank's entry as `ended`. A closed end reads `finished`; a
//! capture stopped reads `capture_stopped` with its reason and step, as a stop beat says it, also when
//! every beat that said so was lost. A stream that declared the version and closed cleanly with no end
//! (or with one that cannot be read) is a dropped stream, `reconnecting` and then `lost`, with `ended`
//! `{"state": "without_notice", "seen": "clean_close_without_end"}`. A clean close from a sender older
//! than the end message (no `end_version`) reads `finished` with no `ended`, as before, and a stream that
//! ends in an error is no end, as before. An end that came on a stream whose input ended without error is
//! the rank's at once, even while an older connection of the rank is still counted, and that connection's
//! later end, in an error or not, does not unsay it. `ended` is cleared when a stream of the rank opens
//! again or a newer attempt owns the rank, and is kept over a restart. A rank that never had one has no
//! key.
//!
//! Every way a newer attempt comes to own a rank (its claim in a beat or a stream's first batch, a folder's end
//! or the store's order at a restart, or its rows arriving first) goes through one place,
//! `Progress::leave_earlier_attempt`: the earlier attempt's capture stop, stall and end go, and a rank that had
//! finished is open again.
//!
//! # A rank read from a records folder (the folder route's page, sections 2.2, 5.3, 5.4 and 6)
//!
//! A rank whose rows come from a folder (`--records`) has no stream: its liveness is its beat file. The
//! folder reader hands the watchdog each look at it ([`Watchdog::folder_beat`]). A beat is a change of
//! the file's `(attempt, beat)` seen at a look, timed by this server's own monotonic clock; the first
//! look at a rank the server holds nothing of counts as one (a rank taken up from a status, at a restart
//! or when its let-go run comes back, has the pair it last saw, timed from then), and no time inside the
//! file or of the file is ever read. A beat is
//! a heartbeat (its phase, work counter, attempt as a claim and capture stop are taken as a heartbeat's
//! are), and the rank is judged as a rank with an open stream. Once no beat has been seen for the
//! heartbeat's window (three of the file's intervals, and at least 30 s, or half the floor if that is
//! shorter: `stale_after`), the beat is stale: the rank is a stream that dropped at that moment,
//! `reconnecting` and, after the floor, `lost` (a killed job reads `lost` within the floor plus that
//! window after its last beat, never `finished`). A beat seen again opens it again. The folder's end
//! (an end marker, a stop notice) is given as the stream's is ([`Watchdog::folder_end`]), and withdrawn
//! when the reader finds it no longer matches the file, which starts every clock of the rank at the
//! withdrawal, as a restart does; a beat of the same attempt seen after it leaves the rank ended. A rank whose liveness cannot be judged (no beat file, or a records folder on a network
//! filesystem: [`Watchdog::folder_liveness`]) reads `finished` or `capture_stopped` when the folder says
//! so and `active` otherwise, never `silent`, `reconnecting` or `lost`, its stream shown `open` and its
//! reason kept in `restart` over a restart; until the folder says it ended,
//! its entry says `liveness: "not_checked"` with `liveness_reason`, and the run state has a `degraded` reason,
//! `liveness_not_checked`, naming `rank_silent` and `job_stalled`. The lines the reader skipped and
//! left out are on the entry as `lines_skipped` and `lines_left_out`, totals as the reader keeps them,
//! only when not zero. None of these keys is written for a rank whose rows come over a stream.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::lock::locked;
use crate::storage::AttemptOrder;

/// The most ranks a run has that this server takes: ranks 0 to 99,999, and a world size of at most
/// 100,000 (see the module notes). The SDK's `MAX_EXPECTED_RANKS` is the same number.
pub const MAX_RANKS: i32 = 100_000;
/// The most rank numbers a status lists in `missing_ranks`, and the run state in `ranks_unknown`:
/// the lowest; the others are counted (`missing_ranks_omitted`, `ranks_omitted`).
pub const LISTED_RANKS: usize = 1_000;

/// A world size this server takes from a sender: at most [`MAX_RANKS`]. A batch that names a larger one is
/// refused; one that names a world size below 1 is stored, and the watchdog uses that world size for nothing
/// ([`world_size_used`]).
pub fn world_size_taken(world_size: i64) -> bool {
    world_size <= i64::from(MAX_RANKS)
}

/// A world size the watchdog counts ranks by and writes in a status: 1 to [`MAX_RANKS`]. Any other (over the
/// limit, zero or negative, from a sender or from a status a store already holds) is read as none: the status
/// writes none, as for a rank that sent none.
pub fn world_size_used(world_size: i64) -> bool {
    (1..=i64::from(MAX_RANKS)).contains(&world_size)
}

/// A rank this server takes: 0 to [`MAX_RANKS`] - 1.
pub fn rank_taken(rank: i64) -> bool {
    (0..i64::from(MAX_RANKS)).contains(&rank)
}

pub const DEFAULT_SILENT_FLOOR: Duration = Duration::from_secs(300);
pub const DEFAULT_SILENT_FACTOR: f64 = 5.0;
pub const DEFAULT_CRITICAL: Duration = Duration::from_secs(900);
pub const DEFAULT_PAUSE_LIMIT: Duration = Duration::from_secs(1800);
/// How long a rank that has shown no training step may stay `starting` (see `WatchdogConfig::start_limit`).
pub const DEFAULT_START_LIMIT: Duration = Duration::from_secs(1800);
/// A run with no stream open and nothing heard for this long is given up (see `WatchdogConfig::abandon`).
pub const DEFAULT_ABANDON: Duration = Duration::from_secs(72 * 3600);
/// A rank is critical after this many times its own silence threshold, if that is longer than
/// the configured critical time, so a slow rank still gets a warning first.
const CRITICAL_THRESHOLDS: f64 = 3.0;
pub const DEFAULT_WATCHDOG_INTERVAL: Duration = Duration::from_secs(10);
/// The phase a rank is in until it says otherwise.
pub const TRAIN: &str = "train";
/// A heartbeat is stale after this many of its own intervals, and never sooner than `HEARTBEAT_MIN_STALE`.
const HEARTBEAT_STALE_INTERVALS: f64 = 3.0;
const HEARTBEAT_MIN_STALE: f64 = 30.0;
const GAPS_KEPT: usize = 8;

/// The most places a rank remembers of the batches it refused, by column and source (`Progress::refused_at`).
pub const REFUSALS_KEPT: usize = 16;

/// The most phases a rank's pauses, and the run's, are kept under their own names: a sender names its phase, and
/// a sender that names a new one at every beat would otherwise grow the status without bound. The pauses of any
/// further phase are added under [`OTHER_PHASES`].
pub const PHASES_KEPT: usize = 16;

/// The name the pauses of the phases past [`PHASES_KEPT`] are added under, counted, summed and the longest kept
/// as for any phase. A phase a sender names so is added to them.
pub const OTHER_PHASES: &str = "(other phases)";
/// The longest reason a capture-stopped heartbeat keeps, as `phase`.
const CAPTURE_REASON_CHARS: usize = 40;

/// This host's clock in Unix milliseconds, for `first_seen_ms` (read by people, never ordered by).
fn epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as i64)
}
/// The most a restored phase age and a restored counter age can differ by when they were one
/// instant: half a tenth (the phase's rounding) and half a thousandth (the counter's).
const PHASE_ROUNDING: f64 = 0.051;

/// A silence factor the watchdog can use (`--silent-factor`): 0, which leaves the floor alone, or a
/// finite number above 1. At 1 or below, a rank whose floor is shorter than its own usual time
/// between batches is called silent before its usual next batch, at every batch; a negative
/// number or NaN leaves the floor alone, as 0 does, without saying so; and `inf` makes every rank
/// with a cadence never silent and never critical. Until Nov 19, 2026 any number was taken (RS15's
/// open part).
pub fn check_silent_factor(factor: f64) -> Result<f64, String> {
    if factor == 0.0 || (factor.is_finite() && factor > 1.0) {
        return Ok(factor);
    }
    Err(format!(
        "{factor} cannot be used: give 0 (the silence floor alone) or a finite number above 1 \
         (at 1 or below, a rank would be called silent before its own usual time between batches)"
    ))
}

#[derive(Clone, Copy, Debug)]
pub struct WatchdogConfig {
    pub silent_floor: Duration,
    /// 0, or a finite number above 1: see [`check_silent_factor`], which the binary applies.
    pub silent_factor: f64,
    /// A rank quiet for longer than this is `critical`; between the threshold and this it is a `warning`.
    pub critical: Duration,
    /// A pause (a phase other than training) with no sign of work counts as a suspected hang
    /// after this long. A pause whose work counter moves is not limited.
    pub pause_limit: Duration,
    /// Before its first stored batch, a rank whose work counter has shown no training step (it
    /// is compiling, loading data, in its first collective, or sends no heartbeat) is `starting`
    /// for at most this long since its last sign of work, then `silent`: a warning, and
    /// critical `critical` later. A rank whose counter shows steps is judged by the counter.
    pub start_limit: Duration,
    /// A run with no stream open, whose ranks have all been disconnected or finished for this
    /// long, is abandoned. Zero never gives a run up.
    pub abandon: Duration,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            silent_floor: DEFAULT_SILENT_FLOOR,
            silent_factor: DEFAULT_SILENT_FACTOR,
            critical: DEFAULT_CRITICAL,
            pause_limit: DEFAULT_PAUSE_LIMIT,
            start_limit: DEFAULT_START_LIMIT,
            abandon: DEFAULT_ABANDON,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    Open,
    Finished,
    Dropped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankState {
    Active,
    /// The stream is open but no batch has arrived yet: the first one carries `every` steps,
    /// so a slow job takes a long time to send it. Not a stop, while the rank's work counter
    /// moves or, before its first training step, for `start_limit`.
    Starting,
    /// No new step, but the rank declared a phase other than training (evaluation, a
    /// checkpoint), its heartbeats continue, and its work counter moves or the pause is
    /// still within `pause_limit`.
    Paused,
    Silent,
    /// No new step and no heartbeat either: the whole process is frozen, or gone with its
    /// connection still open.
    Unresponsive,
    Reconnecting,
    Lost,
    Finished,
    /// The owner attempt's capture stopped (contract 3) and its process is alive (fresh heartbeats)
    /// or closed its stream cleanly: training may go on, and nothing is watched. Not a hang, not
    /// finished.
    CaptureStopped,
}

impl RankState {
    pub fn as_str(self) -> &'static str {
        match self {
            RankState::Active => "active",
            RankState::Starting => "starting",
            RankState::Paused => "paused",
            RankState::Silent => "silent",
            RankState::Unresponsive => "unresponsive",
            RankState::Reconnecting => "reconnecting",
            RankState::Lost => "lost",
            RankState::Finished => "finished",
            RankState::CaptureStopped => "capture_stopped",
        }
    }
}

/// How long a rank spent in a phase other than training, as it reported them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pauses {
    pub count: u64,
    pub total: f64,
    pub max: f64,
    pub last: f64,
    /// When the last one ended, so the run's `last_seconds` is the pause that ended last of any
    /// rank (RUST-13). Carried in the status's `restart` as an age (`ended_seconds`), so the order
    /// survives a restart; a rank restored from a status written before that (Nov 19, 2026) has
    /// none, and its pauses count as older than any this server saw end.
    pub ended: Option<Instant>,
}

impl Pauses {
    /// Adds `other`'s pauses: counts and totals added, the longest kept, and the last the one that ended last.
    fn add(&mut self, other: &Pauses) {
        self.count += other.count;
        self.total += other.total;
        self.max = self.max.max(other.max);
        if other.ended >= self.ended {
            self.last = other.last;
            self.ended = other.ended;
        }
    }
}

/// The entry of `pauses` that `phase`'s pauses are added to: its own, while fewer than [`PHASES_KEPT`] phases
/// have one or it already has one, and [`OTHER_PHASES`] otherwise.
fn pauses_of<'a>(pauses: &'a mut BTreeMap<String, Pauses>, phase: &str) -> &'a mut Pauses {
    let named = pauses.len() - usize::from(pauses.contains_key(OTHER_PHASES));
    let phase = if phase == OTHER_PHASES || pauses.contains_key(phase) || named < PHASES_KEPT {
        phase
    } else {
        OTHER_PHASES
    };
    pauses.entry(phase.to_string()).or_default()
}

#[derive(Clone, Debug)]
pub struct Progress {
    phase: String,
    phase_since: Instant,
    last_heartbeat: Option<Instant>,
    heartbeat_interval: f64,
    /// The work counter the rank last reported (steps committed plus evaluation batches), and
    /// when it last moved.
    work: Option<i64>,
    work_moved: Instant,
    /// The counter rose while the rank said it was training: it has taken a training step.
    /// Until its first batch is stored, the counter is then its progress.
    stepped: bool,
    /// Seconds per unit of work at the counter's last few rises in training, before the first
    /// stored batch: the time since the counter last moved (the first time, since the rank was
    /// first seen) over how far it rose. All there is to judge a slow job by until a batch arrives.
    step_seconds: VecDeque<f64>,
    /// Where the process's threads were at its last heartbeat, when its work had stood still
    /// long enough for it to say (see `Heartbeat` in the SDK). Kept after the heartbeats stop.
    stack: Option<Value>,
    pauses: BTreeMap<String, Pauses>,
    created: Instant,
    attempt: i64,
    last_step: Option<i64>,
    /// `last_step` was read from the store (`Watchdog::stored_step`), not taken from a batch this server
    /// stored: the rank has made no progress here yet, and is judged as a rank with no batch (`no_batch`)
    /// until a batch of its own brings a new step.
    stored_only: bool,
    last_progress: Instant,
    last_change: Instant,
    gaps: VecDeque<f64>,
    open_streams: usize,
    stream: Stream,
    world_size: Option<i32>,
    /// After a restart, when the server took the rank up. No verdict clock starts before it (see
    /// `from`): the rank has a fresh window, as a rank seen for the first time has. The clocks the
    /// status shows (`seconds_since_progress`, `phase_seconds`, ...) are kept as they were.
    restarted: Option<Instant>,
    /// After a restart, until the rank's stream opens again: when its fresh window ends, and the
    /// verdict it had then. Inside the window a rank with no stream is `reconnecting`; after it,
    /// one that was `unresponsive` stays so (a frozen process cannot reconnect, and is not a lost
    /// connection), and any other is judged as a dropped stream is.
    fresh: Option<(Instant, RankState)>,
    /// A new attempt of the job, seen in the process's heartbeats, that has stored no batch yet:
    /// since when. Until its first batch the rank is judged as one before its first step (the
    /// start window), not from the earlier attempt's last batch.
    attempt_since: Option<Instant>,
    /// The order of the rank's attempts, oldest first (contract 1): the newest owns the rank. Set
    /// by `Ingest` from the store's `attempts.json` (`load_order`, `set_order`) before it hands
    /// the watchdog a beat or batch that places a new attempt; an attempt the watchdog meets
    /// without it is placed by the same rule.
    order: AttemptOrder,
    /// `order` has been read from the store since this server took the rank up.
    order_loaded: bool,
    /// Rows of an attempt that does not own the rank, received since the server took it up.
    superseded_rows: u64,
    /// Rows dropped for a null key (RS10), by the first null key of each row, and for a version
    /// not read (`unsupported_schema_version`).
    dropped_rows: BTreeMap<String, u64>,
    /// Batches refused because a key column was missing or of another type (RS10), by the column.
    refused_batches: BTreeMap<String, u64>,
    /// By the column refused, then per source (`source_id`, or the empty key for a batch that names none the proof can
    /// read: absent, or not 64 lowercase hex digits), where the furthest batch of the rank refused for that column
    /// begins: the lowest place (start, line) of its rows. At most [`REFUSALS_KEPT`] places, over every column and
    /// source (since Dec 6, 2026: a sender that named a new made-up source in each refused batch grew this, the
    /// status's carry and the let-go copy without bound); a refusal of a column and source not among them is counted
    /// and not remembered, so past the bound the count can be over, never under. Two batches with unreadable sources
    /// share the empty key: the later one at or before the furthest place of the earlier is not counted. A refused
    /// batch that begins at or before it, of the same column and source, is those bytes sent
    /// again (a sender, or a folder's reader, that starts again from an offset before it; the folder reader's put of
    /// a line alone after its batch was refused, from the same first line) and is not counted again, also after a
    /// restart or a letting go, which read it back from the status's `restart` carry (round 7 of lane FR-4;
    /// DETECTOR_RULES part 8, "a batch refused for good is counted once"). Until Dec 6, 2026 only the rank's last
    /// refusal was kept, by its column and end offset: a reader that sent two refused batches again in turn counted
    /// both again, and the folder reader's lines put alone each claimed the end of their gzip member.
    refused_at: BTreeMap<String, BTreeMap<String, [i64; 2]>>,
    /// Rows received with their keys readable and not stored because their step was not above the
    /// highest step kept for their attempt (L30, wave AE): replays and late steps alike, a row sent
    /// again counted again.
    rows_not_newer: u64,
    /// Distinct steps confirmed to have arrived out of order inside one stored part and not stored
    /// (L30, wave AE): a lower bound on the late steps, counted when their part is stored.
    late_steps_confirmed: u64,
    /// Scalar-only rows received with their keys readable and not stored because their `seq` was not
    /// above the highest `seq` kept for their attempt (`WAVE_AL_CONTRACT.md` section 4.5): a replay,
    /// a row sent again counted again.
    scalars_not_newer: u64,
    /// The owner attempt's capture stopped (contract 3), its reason, since when the server saw
    /// it, and the last step committed before it stopped as the beat said it ([`StoppedAt`]).
    /// Kept whatever state the rank reads, until a newer attempt owns the rank.
    capture_stopped: Option<(String, Instant, StoppedAt)>,
    /// The stall the rank was in when its stream dropped (wave AH, P1-1): the state it read then
    /// (`Silent` or `Unresponsive`) and the start of its quiet clock. Kept while the stream is
    /// dropped, so the rank's severity and the run's incident outlast the drop; gone when the
    /// stream opens again (the rank's own clocks say the same), at a new step, and when a newer
    /// attempt takes the rank. Not carried over a server restart.
    held: Option<(RankState, Instant)>,
    /// The rank's end (section 9 of the folder route's page), from its stream's end batch or the
    /// folder's end marker or stop notice, or a declared end that did not come. Cleared when a stream
    /// of the rank opens again and when a newer attempt owns it; kept over a restart, from the entry.
    ended: Option<RankEnd>,
    /// A rank read from a records folder: the last beat seen in its beat file (sections 5.3 and 6).
    /// None for a rank whose rows come over a stream, and for a folder's rank before its first look.
    beat_file: Option<BeatClock>,
    /// A rank read from a records folder whose liveness cannot be judged (section 5.4): why.
    liveness_not_checked: Option<String>,
    /// The lines of the rank's records file the folder reader skipped and left out (section 2.2), as
    /// totals.
    lines_skipped: u64,
    lines_left_out: u64,
    /// A stream of the rank was opened on this server (`Watchdog::open_with_no_stream`). Not carried.
    stream_seen: bool,
}

/// The last step a session committed before its capture stopped, as its heartbeat said it
/// (`capture_stopped_step`, part 7): None from a sender older than the key, which says nothing,
/// `Some(None)` when it committed none, `Some(Some(step))` otherwise. Step 0 is a step.
pub type StoppedAt = Option<Option<i64>>;

/// The longest exception type name an end keeps (`RankEnd::Closed`): Python's `type(error).__name__`.
const EXCEPTION_CHARS: usize = 100;
/// The longest reason a folder reader may give for a rank whose liveness is not judged.
const LIVENESS_REASON_CHARS: usize = 200;

/// A reason a rank's liveness is not judged, as the entry keeps it: bounded, `unknown` when empty.
pub fn liveness_reason(why: &str) -> String {
    let why = if why.is_empty() { "unknown" } else { why };
    why.chars().take(LIVENESS_REASON_CHARS).collect()
}

/// A rank's end (the folder route's page, section 9), as a stream's end batch says it (`rank_end`) or
/// the folder's end marker and stop notice do, and as the rank's entry writes it (`ended`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RankEnd {
    /// `close()` with capture running: `outcome` `closed`, or `raised` with the exception's type name.
    Closed { outcome: String, exception: Option<String> },
    /// Capture had stopped, then `close()`: the stop's reason, and the last step committed ([`StoppedAt`]).
    CaptureStopped { reason: String, step: StoppedAt },
    /// A stream that declared the end message and closed cleanly without one. Never read from a sender.
    WithoutNotice,
}

impl RankEnd {
    /// A closed end, the words bounded as the entry keeps them.
    pub fn closed(outcome: &str, exception: Option<&str>) -> Self {
        RankEnd::Closed {
            outcome: outcome.chars().take(CAPTURE_REASON_CHARS).collect(),
            exception: exception.map(|name| name.chars().take(EXCEPTION_CHARS).collect()),
        }
    }

    /// A stopped capture's end, with the last step committed, or none (null).
    pub fn capture_stopped(reason: &str, step: Option<i64>) -> Self {
        let reason = if reason.is_empty() { "unknown" } else { reason };
        RankEnd::CaptureStopped {
            reason: reason.chars().take(CAPTURE_REASON_CHARS).collect(),
            step: Some(step.filter(|step| *step >= 0)),
        }
    }

    /// The end a sender sent as `rank_end`: `{"state": "closed", "outcome", "exception"?}` or
    /// `{"state": "capture_stopped", "reason", "step"}`. None for anything else (not an object, no state,
    /// a state not known here), which is then no end. Every word is bounded and no other key is kept: the
    /// reason as a heartbeat's (40 characters, `unknown` for one that is not a word), the outcome to 40
    /// characters (`unknown` for one that is not a word), the exception's name to 100 and only with a
    /// word, and the step as a heartbeat's `capture_stopped_step` ([`StoppedAt`]: a whole number of at
    /// least 0, null for any other value, none when the key is absent).
    pub fn from_end_message(value: &Value) -> Option<Self> {
        Self::read(value, false)
    }

    fn read(value: &Value, ours: bool) -> Option<Self> {
        let word = |value: Option<&Value>| match value {
            Some(Value::String(word)) if !word.is_empty() => word.chars().take(CAPTURE_REASON_CHARS).collect(),
            _ => "unknown".to_string(),
        };
        match value.get("state")?.as_str()? {
            "closed" => Some(RankEnd::Closed {
                outcome: word(value.get("outcome")),
                exception: value
                    .get("exception")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .map(|name| name.chars().take(EXCEPTION_CHARS).collect()),
            }),
            "capture_stopped" => Some(RankEnd::CaptureStopped {
                reason: word(value.get("reason")),
                step: value.get("step").map(|step| step.as_i64().filter(|step| *step >= 0)),
            }),
            // Written by this server only: read back from a status it wrote, never from a sender.
            "without_notice" if ours => Some(RankEnd::WithoutNotice),
            _ => None,
        }
    }

    /// The rank's `ended` as the entry writes it.
    pub fn to_json(&self) -> Value {
        match self {
            RankEnd::Closed { outcome, exception } => {
                let mut end = json!({"state": "closed", "outcome": outcome});
                if let Some(exception) = exception {
                    end["exception"] = json!(exception);
                }
                end
            }
            RankEnd::CaptureStopped { reason, step } => {
                let mut end = json!({"state": "capture_stopped", "reason": reason});
                if let Some(step) = step {
                    end["step"] = json!(step);
                }
                end
            }
            RankEnd::WithoutNotice => json!({"state": "without_notice", "seen": "clean_close_without_end"}),
        }
    }
}

/// How a counted stream of a rank ended (`Watchdog::stream_closed`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamClose {
    /// The request ended without error and what the stream held was stored: with its end when it sent
    /// one, with none from a sender older than the end message.
    Clean(Option<RankEnd>),
    /// It ended in an error, or was dropped: no end, as before.
    Dropped,
    /// It ended without error, but it declared the end message and sent none that could be read: as a
    /// dropped stream, with `ended` `without_notice`.
    DeclaredWithoutEnd,
}

/// One look at a rank's beat file (the folder route's page, section 5.2), as the folder reader read it:
/// `{"marker": "tensorquill_beat", "version": 1, "run_id", "rank", "attempt", "phase", "work", "beat",
/// "interval_seconds"}`, with `capture_stopped` and `capture_stopped_step` once capture has stopped.
#[derive(Clone, Debug, PartialEq)]
pub struct FolderBeat {
    /// The session's attempt: a claim, as a heartbeat's (contract 1). None from a file that names none.
    pub attempt: Option<i64>,
    /// The write counter: one more at every write, from 1 for each session (so read with `attempt`).
    pub beat: i64,
    pub phase: String,
    pub interval_seconds: f64,
    pub work: Option<i64>,
    /// The stop's reason once capture has stopped, as a heartbeat's `capture_stopped` reads.
    pub capture_stopped: Option<String>,
    /// The last step committed before the stop, as a heartbeat's `capture_stopped_step` reads.
    pub capture_stopped_step: StoppedAt,
}

/// The last beat seen in a rank's beat file, and when, by this server's clock.
#[derive(Clone, Copy, Debug)]
struct BeatClock {
    /// `(attempt, beat)` of the last look: a look with another pair is a beat.
    last: (i64, i64),
    seen_at: Instant,
}

impl Progress {
    fn new(now: Instant) -> Self {
        Self {
            phase: TRAIN.to_string(),
            phase_since: now,
            last_heartbeat: None,
            heartbeat_interval: 0.0,
            work: None,
            work_moved: now,
            stepped: false,
            step_seconds: VecDeque::new(),
            stack: None,
            pauses: BTreeMap::new(),
            created: now,
            attempt: 0,
            last_step: None,
            stored_only: false,
            last_progress: now,
            last_change: now,
            gaps: VecDeque::new(),
            open_streams: 0,
            stream: Stream::Open,
            world_size: None,
            restarted: None,
            fresh: None,
            attempt_since: None,
            order: AttemptOrder::default(),
            order_loaded: false,
            superseded_rows: 0,
            dropped_rows: BTreeMap::new(),
            refused_batches: BTreeMap::new(),
            refused_at: BTreeMap::new(),
            rows_not_newer: 0,
            late_steps_confirmed: 0,
            scalars_not_newer: 0,
            capture_stopped: None,
            held: None,
            ended: None,
            beat_file: None,
            liveness_not_checked: None,
            lines_skipped: 0,
            lines_left_out: 0,
            stream_seen: false,
        }
    }

    /// The attempt that owns the rank: the newest in its order (`attempt` while none is known).
    fn owner(&self) -> i64 {
        self.order.newest().unwrap_or(self.attempt)
    }

    /// `attempt` owns the rank from `now`: the job was started again. The status shows it at once
    /// with no step (`last_step` null and `attempt_without_steps`, decided Nov 19, 2026; until then
    /// the earlier attempt's last step stayed and its late rows raised it), and the rank is judged
    /// as one before its first step, from now, until the attempt stores a batch. A rank the server
    /// knew nothing of yet just takes the attempt.
    fn take_attempt(&mut self, attempt: i64, now: Instant, window: Duration) {
        let known = self.attempt != 0 || self.last_step.is_some() || self.attempt_since.is_some();
        self.attempt = attempt;
        let reopened = self.leave_earlier_attempt(now, window);
        if known || reopened {
            self.attempt_since = Some(now);
            self.last_step = None;
            self.stored_only = false;
            // Its time since progress is its own, from now, as its verdicts are: the earlier
            // attempt's last batch is not its progress (RS08's open part; until Nov 19, 2026 the
            // status counted from that batch, over the whole downtime). Only the status shows it
            // while the attempt has no batch: its first gap is measured from `attempt_since`.
            self.last_progress = now;
            self.restarted = Some(now);
            // Only a stream that is not open yet waits for this window; one already open is
            // judged by the rules for an open stream, and a later drop by those for a drop.
            self.fresh = (self.stream == Stream::Dropped).then(|| (later(now, window), RankState::Lost));
            self.stepped = false;
            self.step_seconds.clear();
            self.work = None;
            self.work_moved = now;
            self.stack = None;
            // The earlier attempt's phase ended with its process: the new one is training from
            // this beat until it says otherwise, and the time between is not a pause of either
            // (RS06; until Nov 19, 2026 its first beat closed a dead attempt's evaluation over
            // the whole downtime, and `recommended_silent_seconds` was twice that).
            self.phase = TRAIN.to_string();
            self.phase_since = now;
        }
    }

    /// A newer attempt owns the rank from `now`: the one place where what the earlier attempt left goes
    /// (`take_attempt` for a claim: a beat, a folder's end, the store's order at a restart; `Watchdog::batch`
    /// for rows of the newer attempt that arrive first). Its capture stop, its stall (wave AH, P1-1) and its
    /// end (section 9 of the folder route's page) are not the newer attempt's. A rank whose stream had
    /// finished, by a stream's clean close or by the folder's end, is open again: the job was started
    /// again (decided Nov 19, 2026; until then it read finished for good, with the new attempt shown
    /// beside it). A stream's rank is a stream not open yet from now, under `window` and then `lost`, until
    /// the new process opens its stream; a folder's rank judged by its beat file is open, its freshness
    /// counted from now (the newer attempt's beat or rows were just seen) and `lost` the floor after it
    /// goes stale (F7); one whose liveness is not judged is open. The time it had been finished is not time
    /// disconnected, which would give the run up at once after a long gap. True when it was reopened.
    fn leave_earlier_attempt(&mut self, now: Instant, window: Duration) -> bool {
        self.capture_stopped = None;
        self.held = None;
        self.ended = None;
        let reopened = self.stream == Stream::Finished;
        if reopened {
            self.last_change = now;
            if let Some(clock) = &mut self.beat_file {
                clock.seen_at = now;
                self.stream = Stream::Open;
                self.fresh = None;
            } else if self.liveness_not_checked.is_some() {
                self.stream = Stream::Open;
                self.fresh = None;
            } else {
                self.stream = Stream::Dropped;
                self.fresh = Some((later(now, window), RankState::Lost));
            }
        }
        reopened
    }

    /// No batch stored to judge the rank by: none at all, none of its current attempt, or none this server took
    /// (a `last_step` read from the store).
    fn no_batch(&self) -> bool {
        self.last_step.is_none() || self.attempt_since.is_some() || self.stored_only
    }

    /// `at`, or the restart if that is later: the start of every verdict clock.
    fn from(&self, at: Instant) -> Instant {
        self.restarted.map_or(at, |restart| at.max(restart))
    }

    /// The fresh window a rank gets at a restart: `start_limit` for a rank that has shown no
    /// training step, as a new rank gets; its own silence threshold for one that has. A rank that
    /// stepped is not starting again: its process went on through the restart, and all it has to
    /// do is reconnect (the sender's backoff is capped at 30 s) and send its next batch, which its
    /// threshold already allows for.
    fn window(&self, config: &WatchdogConfig) -> f64 {
        if self.before_its_first_step() {
            config.start_limit.as_secs_f64()
        } else {
            self.threshold(config)
        }
    }

    /// The typical time between progress events: the median of the last few gaps.
    fn cadence(&self) -> Option<f64> {
        median(&self.gaps)
    }

    /// The quiet time after which a rank that has been stepping is called silent: the floor, or
    /// a multiple of the rank's own time between batches if that is longer. Before the first
    /// stored batch the time between batches is not known: the multiple is then of the rank's
    /// time per step as its work counter showed it, and never under three heartbeat intervals,
    /// because the server sees the counter once a beat.
    pub fn threshold(&self, config: &WatchdogConfig) -> f64 {
        let floor = config.silent_floor.as_secs_f64();
        if self.no_batch() {
            let step = median(&self.step_seconds).unwrap_or(0.0);
            return floor
                .max(step * config.silent_factor)
                .max(self.heartbeat_interval * HEARTBEAT_STALE_INTERVALS);
        }
        floor.max(self.cadence().map_or(0.0, |gap| gap * config.silent_factor))
    }

    /// No stored batch and a counter that has shown no training step: while its stream is open
    /// the rank is under `start_limit`, not under its threshold.
    fn before_its_first_step(&self) -> bool {
        self.no_batch() && !self.stepped
    }

    /// When the rank last showed a sign of work: its counter moved or it changed its phase
    /// (at first, when it was first seen).
    fn last_sign(&self) -> Instant {
        self.work_moved.max(self.phase_since)
    }

    pub fn state(&self, now: Instant, config: &WatchdogConfig) -> RankState {
        if self.liveness_not_checked.is_some() {
            // A folder's rank whose liveness cannot be judged (section 5.4): what the folder says of its
            // end, and otherwise `active`, never a stall nor a dropped stream.
            return if self.capture_stopped.is_some() {
                RankState::CaptureStopped
            } else if self.stream == Stream::Finished {
                RankState::Finished
            } else {
                RankState::Active
            };
        }
        if self.capture_stopped.is_some() {
            // The work counter stands still once capture stops, whatever training does, so a
            // stopped capture is never read as a hang. What the stream and the beats say of the
            // process still holds: beats that stop with the stream open are a frozen process, and a
            // stream that dropped with no beat since is a lost connection.
            let beating = self
                .heartbeat_age(now)
                .is_some_and(|age| age <= self.stale_after(config));
            match self.stream {
                Stream::Finished => return RankState::CaptureStopped,
                _ if beating => return RankState::CaptureStopped,
                Stream::Open => return RankState::Unresponsive,
                Stream::Dropped => {}
            }
        }
        match self.stream {
            Stream::Finished => RankState::Finished,
            Stream::Dropped => {
                if let Some((until, was)) = self.fresh {
                    if now <= until {
                        return RankState::Reconnecting;
                    }
                    if was == RankState::Unresponsive {
                        return RankState::Unresponsive;
                    }
                }
                if now.saturating_duration_since(self.from(self.last_change)) > config.silent_floor {
                    RankState::Lost
                } else {
                    RankState::Reconnecting
                }
            }
            Stream::Open => {
                let heartbeat = self.heartbeat_age(now);
                let frozen = self.last_heartbeat.is_some_and(|at| {
                    now.saturating_duration_since(self.from(at)).as_secs_f64() > self.stale_after(config)
                });
                if self.no_batch() {
                    // Before the first batch there is no cadence of batches to judge by.
                    if frozen {
                        return RankState::Unresponsive;
                    }
                    if !self.stepped {
                        // No training step yet (or no counter): bounded, as a pause with no sign of work is.
                        let idle = now.saturating_duration_since(self.from(self.last_sign()));
                        return if idle <= config.start_limit {
                            RankState::Starting
                        } else {
                            RankState::Silent
                        };
                    }
                    // It has stepped: the counter is its progress until a batch is stored.
                    let still = now.saturating_duration_since(self.from(self.work_moved)).as_secs_f64();
                    return if still <= self.threshold(config) {
                        RankState::Starting
                    } else if self.phase != TRAIN && self.pause_is_alive(now, config) {
                        RankState::Paused
                    } else {
                        RankState::Silent
                    };
                }
                if now
                    .saturating_duration_since(self.from(self.last_progress))
                    .as_secs_f64()
                    <= self.threshold(config)
                {
                    return RankState::Active;
                }
                match heartbeat {
                    // No heartbeat was ever sent: the phase is unknown, so a quiet rank is only suspect.
                    None => RankState::Silent,
                    Some(_) if frozen => RankState::Unresponsive,
                    Some(_) if self.phase != TRAIN && self.pause_is_alive(now, config) => RankState::Paused,
                    Some(_) => RankState::Silent,
                }
            }
        }
    }

    /// A pause is alive while its work counter keeps moving, or, if it never reports one, until
    /// `pause_limit`. A counter that has stopped for a whole threshold is a stuck pause.
    fn pause_is_alive(&self, now: Instant, config: &WatchdogConfig) -> bool {
        let still = now.saturating_duration_since(self.from(self.work_moved)).as_secs_f64();
        let age = now.saturating_duration_since(self.from(self.phase_since)).as_secs_f64();
        if still <= self.threshold(config) {
            return true; // work moved recently
        }
        age <= config.pause_limit.as_secs_f64() && self.work_moved <= self.phase_since
    }

    fn heartbeat_age(&self, now: Instant) -> Option<f64> {
        self.last_heartbeat
            .map(|at| now.saturating_duration_since(at).as_secs_f64())
    }

    /// Three heartbeat intervals, and at least 30 seconds (or half the silence floor, if that is
    /// shorter, so a short floor is not held up by a long grace).
    fn stale_after(&self, config: &WatchdogConfig) -> f64 {
        let minimum = HEARTBEAT_MIN_STALE.min(config.silent_floor.as_secs_f64() / 2.0);
        (self.heartbeat_interval * HEARTBEAT_STALE_INTERVALS).max(minimum)
    }

    /// Seconds the rank has gone without what makes it `state`: for a stopped rank, the time
    /// since it last made progress (or, if its stream dropped, since it dropped). A rank called
    /// silent or unresponsive before its first stored batch has made none: the time since its
    /// counter last moved, or since its last sign of work if it has not taken a training step.
    /// (Until Nov 19, 2026 an unresponsive one counted from when the rank was first seen, and
    /// went from `starting` to `critical` with no warning: RS08.)
    fn quiet_seconds(&self, state: RankState, now: Instant) -> f64 {
        let since = match self.stream {
            // A rank that was stopped when its stream dropped keeps the clock it had (wave AH).
            Stream::Dropped => self.held.map_or(self.last_change, |(_, since)| since),
            Stream::Open if matches!(state, RankState::Silent | RankState::Unresponsive) && self.no_batch() => {
                if self.stepped {
                    self.work_moved
                } else {
                    self.last_sign()
                }
            }
            _ => self.last_progress,
        };
        now.saturating_duration_since(self.from(since)).as_secs_f64()
    }

    /// The quiet time after which a stopped rank is critical: the configured time, or three
    /// silence thresholds of this rank if that is longer, so a rank that is slow by nature still
    /// gets a warning first. A rank called silent or unresponsive before its first training step
    /// was given `start_limit` first, and is critical the configured time after that; so is one
    /// that had shown no step when a restart dropped its stream and that has not come back since.
    fn critical_after(&self, state: RankState, config: &WatchdogConfig) -> f64 {
        let critical = config.critical.as_secs_f64();
        let dropped_by_the_restart =
            self.stream == Stream::Dropped && self.restarted.is_some_and(|restart| self.last_change <= restart);
        let stopped = matches!(state, RankState::Silent | RankState::Unresponsive);
        if self.before_its_first_step() && (stopped || dropped_by_the_restart) {
            return config.start_limit.as_secs_f64() + critical;
        }
        critical.max(CRITICAL_THRESHOLDS * self.threshold(config))
    }
    /// Seconds since the stream dropped or finished, none while a stream is open.
    /// The stall the rank was in when its stream dropped, while `state` is what a dropped stream
    /// reads (wave AH, P1-1): the state it had then.
    fn held_as(&self, state: RankState) -> Option<RankState> {
        self.held
            .filter(|_| matches!(state, RankState::Reconnecting | RankState::Lost))
            .map(|(was, _)| was)
    }

    fn disconnected_seconds(&self, now: Instant) -> Option<f64> {
        match self.stream {
            Stream::Open => None,
            _ => Some(now.saturating_duration_since(self.last_change).as_secs_f64()),
        }
    }

    /// A heartbeat from the rank's own process, or a beat seen in its beat file: it is alive, in `phase`.
    /// Leaving a phase other than training records how long it lasted.
    fn heartbeat(&mut self, phase: &str, interval_seconds: f64, work: Option<i64>, stack: Option<Value>, now: Instant) {
        // The first report is the counter's value, not a movement, unless it is already above zero.
        let moved = work.is_some() && work != self.work && (self.work.is_some() || work > Some(0));
        if let (true, Some(count)) = (moved, work) {
            // A rise while the rank said `train` is a training step (a tick in another phase is
            // work, and not a step). The phase is the one it was in as the counter rose.
            let rise = count.saturating_sub(self.work.unwrap_or(0));
            let training = self.phase == TRAIN && (self.work.is_some() || phase == TRAIN);
            if rise > 0 && training {
                if self.no_batch() {
                    let elapsed = now.saturating_duration_since(self.work_moved).as_secs_f64();
                    self.step_seconds.push_back(elapsed / rise as f64);
                    if self.step_seconds.len() > GAPS_KEPT {
                        self.step_seconds.pop_front();
                    }
                }
                self.stepped = true;
            }
            self.work_moved = now;
        }
        // The newest word wins: a beat with no stack says the rank is working again. None is kept
        // once capture stopped (contract 3).
        self.stack = if self.capture_stopped.is_some() { None } else { stack };
        if work.is_some() {
            self.work = work;
        }
        self.last_heartbeat = Some(now);
        self.heartbeat_interval = interval_seconds.clamp(0.0, 3600.0);
        if self.phase != phase {
            if self.phase != TRAIN {
                let seconds = now.saturating_duration_since(self.phase_since).as_secs_f64();
                pauses_of(&mut self.pauses, &self.phase).add(&Pauses {
                    count: 1,
                    total: seconds,
                    max: seconds,
                    last: seconds,
                    ended: Some(now),
                });
            }
            self.phase = phase.to_string();
            self.phase_since = now;
        }
    }

    /// The owner attempt's capture stopped, for `reason`, at `step`: the first stop seen is kept.
    fn stop_capture(&mut self, reason: &str, step: StoppedAt, now: Instant) {
        if self.capture_stopped.is_none() {
            self.capture_stopped = Some((reason.chars().take(CAPTURE_REASON_CHARS).collect(), now, step));
        }
        self.stack = None;
    }

    /// A folder's rank whose beat file has had no beat for the heartbeat's window (section 5.3): from
    /// the moment it went stale, a stream that dropped then, as `Watchdog::stream_closed` drops one,
    /// the stall it was in kept (wave AH). Nothing for any other rank, nor for one whose liveness is not
    /// judged or whose stream is not open (dropped already, or ended by the folder). Run at each look
    /// and before each status, so the state follows the server's clock between looks too.
    fn settle(&mut self, now: Instant, config: &WatchdogConfig) {
        let Some(clock) = self.beat_file else {
            return;
        };
        if self.liveness_not_checked.is_some() || self.stream != Stream::Open {
            return;
        }
        let window = Duration::try_from_secs_f64(self.stale_after(config)).unwrap_or(Duration::MAX);
        let Some(stale_at) = clock.seen_at.checked_add(window) else {
            return;
        };
        if now < stale_at {
            return;
        }
        let before = self.state(stale_at, config);
        self.held = matches!(before, RankState::Silent | RankState::Unresponsive)
            .then(|| (before, ago(stale_at, self.quiet_seconds(before, stale_at))));
        self.stream = Stream::Dropped;
        self.last_change = stale_at;
    }

    /// What a restarted server needs of this rank beyond what its entry in `ranks` says (see
    /// the module notes). Seconds are before `now`, which is the status's `written_at_ms`.
    fn carry(&self, rank: i32, now: Instant) -> Value {
        let before = |at: Instant| round3(now.saturating_duration_since(at).as_secs_f64());
        let mut carry = json!({
            "rank": rank,
            "age_seconds": before(self.created),
            "since_change_seconds": before(self.last_change),
            "heartbeat_interval_seconds": self.heartbeat_interval,
            "work": self.work,
            "work_still_seconds": before(self.work_moved),
            "stepped": self.stepped,
            "attempt_without_steps": self.attempt_since.is_some(),
            "superseded_rows": self.superseded_rows,
            "dropped_rows": self.dropped_rows,
            "refused_batches": self.refused_batches,
            "step_seconds": self.step_seconds.iter().copied().map(round3).collect::<Vec<_>>(),
            "gaps_seconds": self.gaps.iter().copied().map(round3).collect::<Vec<_>>(),
            "pauses": self.pauses.iter().map(|(phase, stats)| (phase.clone(), json!({
                "count": stats.count,
                "total_seconds": round3(stats.total),
                "max_seconds": round3(stats.max),
                "last_seconds": round3(stats.last),
                // How long ago the last one ended, so the order in which the ranks' pauses ended
                // survives a restart (RUST-13). Null when none has ended on this server or the one
                // it took the rank up from.
                "ended_seconds": stats.ended.map(before),
            }))).collect::<serde_json::Map<String, Value>>(),
        });
        // L30 (wave AE): only when above zero, so a status that counted none is as it was.
        if self.rows_not_newer > 0 {
            carry["rows_not_newer"] = json!(self.rows_not_newer);
        }
        if self.late_steps_confirmed > 0 {
            carry["late_steps_confirmed"] = json!(self.late_steps_confirmed);
        }
        // Wave AL, section 4.5: likewise only when above zero.
        if self.scalars_not_newer > 0 {
            carry["scalars_not_newer"] = json!(self.scalars_not_newer);
        }
        // A folder's rank (sections 5.3 and 5.4 of the folder route's page), so a status a stream's rank
        // writes is as before: why its liveness is not judged, kept whatever the entry shows (an ended
        // rank's entry has no `liveness`), and the last `(attempt, beat)` seen in its beat file, which a
        // server that let the run go, or started again, compares a look against (`Ingest`'s folder entries).
        if let Some(why) = &self.liveness_not_checked {
            carry["liveness_not_checked"] = json!(why);
        }
        if let Some(clock) = &self.beat_file {
            carry["beat"] = json!([clock.last.0, clock.last.1]);
        }
        if !self.refused_at.is_empty() {
            carry["refused_at"] = json!(self.refused_at);
        }
        carry
    }

    /// A rank as a restarted server takes it up, from its entry in a status (`entry`) and its
    /// `carry`. See the module notes for the rules. `None` when a field is missing or not a
    /// plausible number.
    fn restored(
        run_id: &str,
        entry: &Value,
        carry: &Value,
        world_size: Option<i32>,
        now: Instant,
        config: &WatchdogConfig,
    ) -> Option<Self> {
        let seconds = |value: &Value| value.as_f64().filter(|seconds| seconds.is_finite() && *seconds >= 0.0);
        let stream = entry["stream"].as_str()?;
        let state = entry["state"].as_str()?;
        let since_progress = seconds(&entry["seconds_since_progress"])?;
        let since_change = seconds(&carry["since_change_seconds"])?;
        // Absent from a status written before it was kept: no step seen.
        let stepped = carry["stepped"].as_bool().unwrap_or(false);
        let work_still = seconds(&carry["work_still_seconds"])?;
        let phase_seconds = seconds(&entry["phase_seconds"])?;
        // When the stream's state last changed, as an age. A stream that had finished or dropped
        // keeps its age; one that was open is dropped now, by the restart. The age is shown and
        // gives up a run (`abandon`); the verdicts are counted from the restart (`from`).
        let change_age = if stream == "finished" || stream == "dropped" {
            since_change
        } else {
            0.0
        };
        let phase_since = ago(now, phase_seconds);
        // A beat that opens a phase and brings a rise of the counter sets both clocks to one
        // instant, and `pause_is_alive` asks which came first. The status keeps the phase's age to
        // the tenth and the counter's to the thousandth, so an age that rounded up made the counter
        // look as if it moved inside the pause, and a pause read `silent` after a restart that
        // read `paused` without one (RS07). A counter younger than the phase by no more than that
        // rounding moved with it: two beats are seconds apart, never 51 ms.
        let work_moved = if (0.0..=PHASE_ROUNDING).contains(&(phase_seconds - work_still)) {
            phase_since
        } else {
            ago(now, work_still)
        };
        // A status written before the phases were bounded may name more than `PHASES_KEPT`: the others are
        // added under `OTHER_PHASES`, as a sender's are now.
        let mut pauses = BTreeMap::new();
        for (phase, stats) in carry["pauses"].as_object()? {
            pauses_of(&mut pauses, phase).add(&Pauses {
                count: stats["count"].as_u64()?,
                total: seconds(&stats["total_seconds"])?,
                max: seconds(&stats["max_seconds"])?,
                last: seconds(&stats["last_seconds"])?,
                // Absent or null from a status written before it was carried: the pause ended
                // before any this server sees end, as it did then.
                ended: seconds(&stats["ended_seconds"]).map(|age| ago(now, age)),
            });
        }
        let mut gaps = VecDeque::new();
        for gap in carry["gaps_seconds"].as_array()? {
            gaps.push_back(seconds(gap)?);
        }
        while gaps.len() > GAPS_KEPT {
            gaps.pop_front();
        }
        Some(Self {
            phase: entry["phase"].as_str()?.chars().take(40).collect(),
            phase_since,
            last_heartbeat: match &entry["heartbeat_age_seconds"] {
                Value::Null => None,
                age => Some(ago(now, seconds(age)?)),
            },
            heartbeat_interval: seconds(&carry["heartbeat_interval_seconds"])?.clamp(0.0, 3600.0),
            work: carry["work"].as_i64(),
            work_moved,
            stepped,
            step_seconds: carry["step_seconds"]
                .as_array()
                .map_or(&[][..], Vec::as_slice)
                .iter()
                .filter_map(seconds)
                .take(GAPS_KEPT)
                .collect(),
            stack: entry.get("stack").filter(|stack| stack.is_object()).cloned(),
            pauses,
            created: ago(now, seconds(&carry["age_seconds"])?),
            attempt: entry["attempt"].as_i64()?,
            last_step: entry["last_step"].as_i64(),
            stored_only: false,
            last_progress: ago(now, since_progress),
            last_change: ago(now, change_age),
            gaps,
            open_streams: 0,
            stream: if stream == "finished" {
                Stream::Finished
            } else {
                Stream::Dropped
            },
            world_size,
            restarted: None,
            fresh: None,
            // Absent from a status written before it was kept: the attempt has stored steps.
            attempt_since: carry["attempt_without_steps"].as_bool().unwrap_or(false).then_some(now),
            // The order is the store's (`attempts.json`), read by `Ingest` for every rank it takes up.
            order: AttemptOrder::default(),
            order_loaded: false,
            superseded_rows: carry["superseded_rows"].as_u64().unwrap_or(0),
            // Absent from a status written before it was kept: none dropped.
            dropped_rows: counts(&carry["dropped_rows"]),
            // Absent from a status written before Nov 20, 2026: none refused.
            refused_batches: counts(&carry["refused_batches"]),
            // Absent from a status written before Dec 6, 2026: no refusal known.
            refused_at: refusals(carry, run_id),
            // Absent from a status written before wave AE, or that counted none: none.
            rows_not_newer: carry["rows_not_newer"].as_u64().unwrap_or(0),
            late_steps_confirmed: carry["late_steps_confirmed"].as_u64().unwrap_or(0),
            // Absent from a status written before wave AL's step 2, or that counted none: none.
            scalars_not_newer: carry["scalars_not_newer"].as_u64().unwrap_or(0),
            // Kept in the entry in every state once seen (contract 3), so a restart keeps it.
            capture_stopped: entry["capture_stopped"].as_object().map(|stopped| {
                let reason = stopped
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .chars()
                    .take(CAPTURE_REASON_CHARS)
                    .collect();
                let since = stopped.get("seconds").and_then(seconds).unwrap_or(0.0);
                // The three states of the step as the status held them: no key, null, a step.
                let step = stopped.get("step").map(Value::as_i64);
                (reason, ago(now, since), step)
            }),
            // Not carried: every rank that was not finished gets a fresh window at a restart.
            held: None,
            // Written in the entry once there is one (section 9): a finished rank of a run that is not
            // finished keeps its end. Absent from a status written before it, or of a rank with none.
            ended: entry.get("ended").and_then(|end| RankEnd::read(end, true)),
            // The last `(attempt, beat)` seen, from `restart`, timed from now as every clock of a restored
            // rank is: the first look after a restart with the same pair is no beat, and the rank's
            // freshness counts from the restart, as a beat seen then would make it.
            beat_file: carry["beat"].as_array().and_then(|pair| {
                Some(BeatClock {
                    last: (pair.first()?.as_i64()?, pair.get(1)?.as_i64()?),
                    seen_at: now,
                })
            }),
            // Kept in `restart` (a folder's rank whose liveness is not judged is never judged by a dropped
            // stream's rules, a restart's included).
            liveness_not_checked: carry["liveness_not_checked"].as_str().map(liveness_reason),
            // Totals the folder reader keeps in its offset object and gives again; until it does, the
            // entry's.
            lines_skipped: entry["lines_skipped"].as_u64().unwrap_or(0),
            lines_left_out: entry["lines_left_out"].as_u64().unwrap_or(0),
            stream_seen: false,
        })
        .map(|mut progress| {
            // A fresh window from the restart for every rank that was not finished (decided Nov 17,
            // 2026): its clocks start again at the restart, so it is not called stopped, nor
            // critical, before its sender has had the time a new rank gets.
            if progress.liveness_not_checked.is_some() {
                // Not judged: open, as it reads, unless the folder ended it.
                if progress.stream != Stream::Finished {
                    progress.stream = Stream::Open;
                }
            } else if progress.stream != Stream::Finished {
                let window = Duration::try_from_secs_f64(progress.window(config)).unwrap_or(Duration::MAX);
                let was = if state == "unresponsive" {
                    RankState::Unresponsive
                } else {
                    RankState::Lost
                };
                progress.restarted = Some(now);
                progress.fresh = Some((later(now, window), was));
            }
            progress
        })
    }
}

/// `window` after `now`, or ten years after it when the clock cannot hold that: a window too long for the clock is one
/// that has not passed. Until Dec 2, 2026 three of the four places that set a rank's fresh window fell back to `now`,
/// so a `--start-seconds` too long for the clock read a rank `lost` where it was to wait.
fn later(now: Instant, window: Duration) -> Instant {
    const TEN_YEARS: Duration = Duration::from_secs(10 * 365 * 24 * 3600);
    now.checked_add(window)
        .or_else(|| now.checked_add(TEN_YEARS))
        .unwrap_or(now)
}

/// The middle of a few times (the upper of two), none of none.
fn median(times: &VecDeque<f64>) -> Option<f64> {
    if times.is_empty() {
        return None;
    }
    let mut times: Vec<f64> = times.iter().copied().collect();
    times.sort_by(|a, b| a.total_cmp(b));
    Some(times[times.len() / 2])
}

/// A carried map of key to count, the counts above zero (absent: none).
fn counts(carried: &Value) -> BTreeMap<String, u64> {
    carried
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(key, count)| Some((key.clone(), count.as_u64().filter(|count| *count > 0)?)))
        .collect()
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

/// `seconds` before `now`. A restored age can be longer than this host has been up (a run
/// restarted on a new node), and an `Instant` that far back does not exist on every platform:
/// then the oldest age the clock can show is used, never zero, so a clock is never restarted.
fn ago(now: Instant, seconds: f64) -> Instant {
    const LONGEST: Duration = Duration::from_secs(10 * 365 * 24 * 3600);
    let seconds = if seconds.is_nan() || seconds < 0.0 {
        0.0
    } else {
        seconds
    };
    let mut age = Duration::try_from_secs_f64(seconds).unwrap_or(LONGEST).min(LONGEST);
    loop {
        if let Some(at) = now.checked_sub(age) {
            return at;
        }
        age /= 2;
        if age.is_zero() {
            return now;
        }
    }
}

type Key = (String, i32);

/// Progress of every rank that has connected, shared by the stream tasks and the writer.
pub struct Watchdog {
    config: WatchdogConfig,
    ranks: Mutex<HashMap<Key, Progress>>,
    /// Orders read from the store for ranks not held yet: taken up when the rank is (a beat that
    /// was refused, or a read before the rank's first event, leaves no rank behind). Locked after
    /// `ranks`, never before.
    ///
    /// Both are taken whether a panic poisoned them or not (lane AR-4): a stream's clean-up after a
    /// panic tells the watchdog the stream ended, and a poisoned lock would end every status pass of
    /// every run. A panic inside an event leaves at most that rank's record half changed, until its
    /// next event changes it again; the status is written from it again at every pass.
    pending_orders: Mutex<HashMap<Key, AttemptOrder>>,
}

impl Watchdog {
    pub fn new(config: WatchdogConfig) -> Self {
        Self {
            config,
            ranks: Mutex::new(HashMap::new()),
            pending_orders: Mutex::new(HashMap::new()),
        }
    }

    /// Takes up the ranks of `run_id` from a status this server (or an earlier one) wrote, as
    /// described in the module notes. `Ok(true)` when the run was taken up, `Ok(false)` when
    /// there was nothing to take: a finished or abandoned run, a status without `restart`, or one
    /// whose every rank is over the limit. All of a run's ranks within the limit are taken up or
    /// none; a rank at or over it is one this server refuses (module notes), and is left out. A
    /// world size over the limit is not taken. A rank that has already connected is left alone.
    pub fn restore(&self, run_id: &str, status: &Value, now: Instant) -> Result<bool, String> {
        if status["run_id"] != run_id || status["schema_version"] != 1 {
            return Err("not a version 1 status of this run".to_string());
        }
        if status["summary"] == "finished" || status["abandoned"] == true {
            return Ok(false);
        }
        let (Some(entries), Some(carried)) = (status["ranks"].as_array(), status["restart"].as_array()) else {
            return Ok(false);
        };
        if entries.is_empty() {
            return Ok(false);
        }
        // Within the limit (module notes): a store written before it may hold a world size or a rank
        // over it, which this server takes as it would from a sender now: not at all.
        let world_size = status["world_size"]
            .as_i64()
            .filter(|size| world_size_used(*size))
            .and_then(|size| i32::try_from(size).ok());
        // Each rank's first carry, found once: a search per entry is quadratic in the world size.
        let mut carries: HashMap<i64, &Value> = HashMap::new();
        for carry in carried {
            if let Some(rank) = carry["rank"].as_i64() {
                carries.entry(rank).or_insert(carry);
            }
        }
        let mut restored = Vec::new();
        for entry in entries {
            let bad = || format!("the entry of rank {} cannot be read", entry["rank"]);
            let rank = entry["rank"].as_i64().ok_or_else(bad)?;
            if rank >= i64::from(MAX_RANKS) {
                // A rank whose stream and heartbeats this server refuses: not taken up.
                continue;
            }
            let rank = i32::try_from(rank).ok().filter(|rank| *rank >= 0).ok_or_else(bad)?;
            let carry = carries.get(&i64::from(rank)).copied();
            let progress = carry
                .and_then(|carry| Progress::restored(run_id, entry, carry, world_size, now, &self.config))
                .ok_or_else(bad)?;
            restored.push(((run_id.to_string(), rank), progress));
        }
        if restored.is_empty() {
            return Ok(false);
        }
        let mut ranks = locked(&self.ranks);
        for (key, progress) in restored {
            ranks.entry(key).or_insert(progress);
        }
        Ok(true)
    }

    fn with<R>(&self, key: &Key, now: Instant, f: impl FnOnce(&mut Progress) -> R) -> R {
        let mut ranks = locked(&self.ranks);
        f(ranks.entry(key.clone()).or_insert_with(|| {
            let mut progress = Progress::new(now);
            if let Some(order) = locked(&self.pending_orders).remove(key) {
                progress.attempt = order.newest().unwrap_or(0);
                progress.order = order;
                progress.order_loaded = true;
            }
            progress
        }))
    }

    pub fn stream_opened(&self, key: &Key, now: Instant) {
        self.with(key, now, |p| {
            p.open_streams += 1;
            p.stream_seen = true;
            p.stream = Stream::Open;
            p.last_change = now;
            p.fresh = None;
            // Judged by its own clocks from here, which the reopening did not move: a rank that
            // was stopped reads stopped again at once (wave AH, P1-1).
            p.held = None;
            // Its end was the stream's before (section 9): a stream that opens again has its own.
            p.ended = None;
        });
    }

    /// `clean` is true when the sender ended the stream itself, as `close()` does: a stream from a sender
    /// older than the end message ([`StreamClose::Clean`] with no end), or one that ended in an error
    /// ([`StreamClose::Dropped`]).
    pub fn stream_ended(&self, key: &Key, clean: bool, now: Instant) {
        self.stream_closed(
            key,
            if clean {
                StreamClose::Clean(None)
            } else {
                StreamClose::Dropped
            },
            now,
        );
    }

    /// A counted stream of the rank ended, as `close` says (section 9 of the folder route's page). A stream
    /// that closed cleanly with its end gives the rank that end at once (`ended`, the stream `finished`; a
    /// stopped capture's end is the owner attempt's stop, as a stop beat's is, the first reason seen kept),
    /// whether or not another connection of the rank is still counted; such an end stays until a stream of
    /// the rank opens again or a newer attempt owns it, and the later end of an older connection, in an error
    /// or not, changes nothing. Otherwise, when it was the rank's last open stream, the rank's stream is
    /// finished (a clean close from a sender older than the end message) or dropped (an error, or a declared
    /// end that did not come, `ended` `without_notice`). All in one change of the rank, so no status reads
    /// the stream finished without its end.
    pub fn stream_closed(&self, key: &Key, close: StreamClose, now: Instant) {
        let config = &self.config;
        self.with(key, now, |p| {
            let clean = matches!(close, StreamClose::Clean(_));
            // What the rank read with its stream still open: a rank already stopped keeps that
            // through the drop (wave AH, P1-1). Judged here, as of the drop, and never later: a
            // healthy rank that was killed has an old last batch and stale beats within seconds.
            let before = p.state(now, config);
            let was_open = p.stream == Stream::Open;
            if let StreamClose::Clean(Some(end)) = &close {
                // The rank's end for its attempt (section 9: it counts once the stream's input has ended
                // without error), whatever other connection of the rank is still counted: the rank reads
                // its end from now, and a later error of an older connection does not unsay it.
                if let RankEnd::CaptureStopped { reason, step } = end {
                    p.stop_capture(reason, *step, now);
                }
                p.ended = Some(end.clone());
                p.stream = Stream::Finished;
                p.last_change = now;
                p.held = None;
                p.fresh = None;
            }
            p.open_streams = p.open_streams.saturating_sub(1);
            let ended = matches!(p.ended, Some(RankEnd::Closed { .. } | RankEnd::CaptureStopped { .. }));
            if p.open_streams == 0 && !ended {
                if clean {
                    p.held = None;
                } else if was_open {
                    p.held = matches!(before, RankState::Silent | RankState::Unresponsive)
                        .then(|| (before, ago(now, p.quiet_seconds(before, now))));
                }
                p.stream = if clean { Stream::Finished } else { Stream::Dropped };
                p.last_change = now;
                match close {
                    StreamClose::Clean(end) => p.ended = end,
                    StreamClose::DeclaredWithoutEnd => p.ended = Some(RankEnd::WithoutNotice),
                    StreamClose::Dropped => {}
                }
            }
        });
    }

    /// The attempt a heartbeat names (a sender from before Nov 17, 2026 names none), or a stream's first
    /// batch (`sender_attempt`): a claim, under contract 1 (decided Nov 19, 2026). An attempt not known yet is placed after every attempt
    /// known and owns the rank from now (`take_attempt`): the status shows it at once with no step,
    /// and the rank gets the start window of a new rank (`start_limit`, then a warning, critical
    /// `critical` later) until the attempt stores a batch, instead of reading silent and critical
    /// from the earlier attempt's last batch. The owner's own attempt is a beat as any other,
    /// whatever the stream did (a reconnect is not a new attempt). An attempt placed before the
    /// owner is a process of an earlier attempt still alive: false, and the beat is not taken,
    /// whatever its number (until Nov 19, 2026 a lower number was ignored only until the new
    /// attempt's first batch, and a higher one always took the rank: RS05).
    pub fn attempt_seen(&self, key: &Key, attempt: i64, now: Instant) -> bool {
        let window = self.config.start_limit;
        self.with(key, now, |p| {
            p.order.place_claim(attempt, epoch_ms());
            if attempt != p.owner() {
                return false;
            }
            if attempt != p.attempt {
                p.take_attempt(attempt, now, window);
            }
            true
        })
    }

    /// Whether the rank's order has been read from the store since this server took it up.
    pub fn order_loaded(&self, key: &Key) -> bool {
        let ranks = locked(&self.ranks);
        match ranks.get(key) {
            Some(p) => p.order_loaded,
            None => locked(&self.pending_orders).contains_key(key),
        }
    }

    /// The rank's order of attempts, as the watchdog holds it (empty for a rank it does not hold).
    pub fn order(&self, key: &Key) -> AttemptOrder {
        let ranks = locked(&self.ranks);
        match ranks.get(key) {
            Some(p) => p.order.clone(),
            None => locked(&self.pending_orders).get(key).cloned().unwrap_or_default(),
        }
    }

    /// The attempt a held rank shows, when it has shown one (to read a store kept before contract 1).
    pub fn shown_attempt(&self, key: &Key) -> Option<i64> {
        locked(&self.ranks)
            .get(key)
            .filter(|p| p.attempt != 0 || p.last_step.is_some() || p.attempt_since.is_some())
            .map(|p| p.attempt)
    }

    /// The attempt that owns the rank, none for a rank not held or with no attempt known.
    pub fn owner(&self, key: &Key) -> Option<i64> {
        locked(&self.ranks).get(key).and_then(|p| {
            p.order
                .newest()
                .or((p.attempt != 0 || p.last_step.is_some()).then_some(p.attempt))
        })
    }

    /// The order the store holds for the rank, read since this server took it up (at a restart, or
    /// at the rank's first heartbeat or batch). Its newest attempt owns the rank, whatever the
    /// status this server restored said: a claim the store kept, and a status written before it,
    /// is the new attempt's (the store is written before the claim is acknowledged; the status
    /// every few seconds).
    pub fn load_order(&self, key: &Key, order: AttemptOrder, now: Instant) {
        let window = self.config.start_limit;
        let mut ranks = locked(&self.ranks);
        let Some(p) = ranks.get_mut(key) else {
            locked(&self.pending_orders).insert(key.clone(), order);
            return;
        };
        {
            p.order = order;
            p.order_loaded = true;
            if let Some(newest) = p.order.newest() {
                if newest != p.attempt && (p.order.on_disk || p.attempt == 0) {
                    p.take_attempt(newest, now, window);
                }
            }
        }
    }

    /// The rank's order after `Ingest` stored it with a new attempt placed. Who owns the rank
    /// changes at the claim (`attempt_seen`) or the owner's rows (`batch`), not here.
    pub fn set_order(&self, key: &Key, order: AttemptOrder, _now: Instant) {
        let mut ranks = locked(&self.ranks);
        match ranks.get_mut(key) {
            Some(p) => {
                p.order = order;
                p.order_loaded = true;
            }
            None => {
                locked(&self.pending_orders).insert(key.clone(), order);
            }
        }
    }

    /// `rows` rows of an attempt that does not own the rank were kept: stored, and counted.
    pub fn superseded(&self, key: &Key, rows: u64, now: Instant) {
        if rows > 0 {
            self.with(key, now, |p| p.superseded_rows = p.superseded_rows.saturating_add(rows));
        }
    }

    /// Rows of a batch of the rank were dropped for a null key (RS10): `(key, rows)`, counted.
    pub fn dropped(&self, key: &Key, rows: &[(&str, u64)], now: Instant) {
        if rows.iter().all(|(_, rows)| *rows == 0) {
            return;
        }
        self.with(key, now, |p| {
            for (column, rows) in rows {
                let held = p.dropped_rows.entry(column.to_string()).or_default();
                *held = held.saturating_add(*rows);
            }
        });
    }

    /// Rows of the rank were not stored because their step was not above the highest step kept for
    /// their attempt (L30): counted in `rows_not_newer`, whatever they were.
    pub fn not_newer(&self, key: &Key, rows: u64, now: Instant) {
        if rows > 0 {
            self.with(key, now, |p| p.rows_not_newer = p.rows_not_newer.saturating_add(rows));
        }
    }

    /// Scalar-only rows of the rank were not stored because their `seq` was not above the highest
    /// `seq` kept for their attempt (section 4.5): counted in `scalars_not_newer`.
    pub fn scalars_not_newer(&self, key: &Key, rows: u64, now: Instant) {
        if rows > 0 {
            self.with(key, now, |p| {
                p.scalars_not_newer = p.scalars_not_newer.saturating_add(rows)
            });
        }
    }

    /// A part of the rank was stored, with `steps` distinct steps confirmed to have arrived out of
    /// order inside it and not stored (L30): counted in `late_steps_confirmed`.
    pub fn late_confirmed(&self, key: &Key, steps: u64, now: Instant) {
        if steps > 0 {
            self.with(key, now, |p| {
                p.late_steps_confirmed = p.late_steps_confirmed.saturating_add(steps)
            });
        }
    }

    /// A batch of the rank none of whose rows could be read was refused (RS10), for its key `column`.
    ///
    /// `at` is where the batch begins in its `source`, the lowest place (start, line) of its rows: a batch that begins
    /// at or before the furthest one refused for `column` of that source is the same bytes sent again, and is not
    /// counted (`Progress::refused_at`, at most [`REFUSALS_KEPT`] places; past them a refusal is counted and not
    /// remembered). Returns whether it was.
    pub fn refused(&self, key: &Key, column: &str, source: &str, at: [i64; 2], now: Instant) -> bool {
        self.with(key, now, |p| {
            let kept: usize = p.refused_at.values().map(BTreeMap::len).sum();
            match p.refused_at.get_mut(column).and_then(|sources| sources.get_mut(source)) {
                Some(furthest) if at <= *furthest => return false,
                Some(furthest) => *furthest = at,
                // Past the bound a refusal is counted and not remembered: the same bytes again are counted again.
                None if kept >= REFUSALS_KEPT => {}
                None => {
                    p.refused_at
                        .entry(column.to_string())
                        .or_default()
                        .insert(source.to_string(), at);
                }
            }
            let held = p.refused_batches.entry(column.to_string()).or_default();
            *held = held.saturating_add(1);
            true
        })
    }

    /// A stream counted as the rank's turned out to belong to an attempt that does not own the rank
    /// (its first batch named it, or a newer attempt was claimed while it was open): it no longer
    /// counts. Its open is undone, and when no other stream of the rank is open, the rank is a
    /// stream not open yet: `reconnecting` and then `lost` as a drop is, and while the owner has
    /// stored nothing, under the start window from now (RS01's open case; until Nov 19, 2026 the
    /// earlier attempt's clean close finished the rank).
    pub fn stream_superseded(&self, key: &Key, now: Instant) {
        let window = self.config.start_limit;
        self.with(key, now, |p| {
            p.open_streams = p.open_streams.saturating_sub(1);
            if p.open_streams == 0 && p.stream == Stream::Open {
                p.stream = Stream::Dropped;
                p.last_change = now;
                if p.attempt_since.is_some() {
                    p.fresh = Some((later(now, window), RankState::Lost));
                }
            }
        });
    }

    /// A heartbeat of the owner attempt says its capture stopped (contract 3), for `reason`. The
    /// first reason seen is kept, and the stop stays with the attempt: a session never resumes
    /// capture. The stack it kept is dropped: once capture stops, a work counter that stands still
    /// says nothing of where training is.
    pub fn capture_stopped(&self, key: &Key, reason: &str, now: Instant) {
        self.capture_stopped_at(key, reason, None, now);
    }

    /// [`capture_stopped`](Self::capture_stopped) with the step the beat said capture stopped at
    /// ([`StoppedAt`]), kept with the first reason: the step a session committed last does not
    /// change once it has stopped.
    pub fn capture_stopped_at(&self, key: &Key, reason: &str, step: StoppedAt, now: Instant) {
        self.with(key, now, |p| p.stop_capture(reason, step, now));
    }

    /// One look at a folder's rank's beat file (sections 5.3 and 6 of the folder route's page). Its
    /// attempt is a claim, as a heartbeat's ([`Watchdog::attempt_seen`]): a beat of an attempt placed
    /// before the owner (a process of an earlier attempt still alive) is not taken. Otherwise, a look
    /// whose `(attempt, beat)` differs from the last look's, or the first look since this server took
    /// the rank up, is a beat, timed by this server's clock at `now`: it is the rank's heartbeat (phase,
    /// interval, work counter, capture stop, no stack), and a rank whose beat had gone stale opens again,
    /// as a stream that opens again does. A look with the same pair changes nothing: its freshness is
    /// judged from the last beat seen, by `stale_after`, at every look and every status. Returns whether
    /// the look was a beat. The rank's end, given by the folder, is left as it is: the last beat a
    /// session writes at its close is seen after its end marker as often as before it.
    pub fn folder_beat(&self, key: &Key, beat: &FolderBeat, now: Instant) -> bool {
        if let Some(attempt) = beat.attempt {
            if !self.attempt_seen(key, attempt, now) {
                return false;
            }
        }
        let config = &self.config;
        self.with(key, now, |p| {
            p.settle(now, config);
            // A beat naming no attempt is never taken for a rank that ended (closed by its end marker, ended by a
            // stop notice or a stream dropped after declaring its end): it cannot say which session it is, and
            // nothing of a settled rank moves back for it (round 7 of lane FR-4, the coordinator's decision).
            if beat.attempt.is_none() && p.ended.is_some() {
                return false;
            }
            let seen = (beat.attempt.unwrap_or(0), beat.beat);
            if p.beat_file.is_some_and(|clock| clock.last == seen) {
                return false;
            }
            p.beat_file = Some(BeatClock {
                last: seen,
                seen_at: now,
            });
            if let Some(reason) = &beat.capture_stopped {
                p.stop_capture(reason, beat.capture_stopped_step, now);
            }
            let phase: String = beat.phase.chars().take(40).collect();
            p.heartbeat(&phase, beat.interval_seconds, beat.work, None, now);
            if p.stream == Stream::Dropped {
                // Fresh again: as a stream that opens again, judged by its own clocks from here.
                p.stream = Stream::Open;
                p.last_change = now;
                p.fresh = None;
                p.held = None;
            }
            true
        })
    }

    /// The folder's end of a rank (sections 5.1 and 9 of the folder route's page): `Some` from an end
    /// marker or a stop notice that matches the records file's size, as a stream's end batch is read
    /// (a closed end reads `finished`, a stopped capture `capture_stopped` with its reason and step, the
    /// stop taken as the owner attempt's, its first reason kept); `None` when the reader no longer finds
    /// one (a marker removed by a session that opened the file again, or one the file has grown past),
    /// which withdraws an end it gave: the rank is judged as an open stream again, by its beat file, every
    /// clock of it started at the withdrawal (a fresh window, as at a restart).
    ///
    /// `attempt` is the attempt the marker or notice names, a claim as a beat's is: the rank takes it
    /// first ([`Watchdog::attempt_seen`]), so a beat or rows of the same session seen after the end leave
    /// it ended, in whichever order the reader found them; an end of an attempt placed before the owner
    /// is not taken. Returns whether the end was taken.
    pub fn folder_end(&self, key: &Key, end: Option<RankEnd>, attempt: Option<i64>, now: Instant) -> bool {
        if let (Some(_), Some(attempt)) = (&end, attempt) {
            if !self.attempt_seen(key, attempt, now) {
                return false;
            }
        }
        self.with(key, now, |p| match end {
            Some(end) => {
                if let RankEnd::CaptureStopped { reason, step } = &end {
                    p.stop_capture(reason, *step, now);
                }
                if p.stream != Stream::Finished {
                    p.stream = Stream::Finished;
                    p.last_change = now;
                }
                p.held = None;
                p.fresh = None;
                p.ended = Some(end);
            }
            None => {
                if p.ended.take().is_some() && p.stream == Stream::Finished {
                    // A session opened the file again (it removed the marker, or wrote past it): the rank
                    // is judged afresh from the withdrawal, as at a restart, never by the clocks of the
                    // time it read finished. Its beat counts from now until the new session's first beat.
                    p.stream = Stream::Open;
                    p.last_change = now;
                    p.restarted = Some(now);
                    p.held = None;
                    p.fresh = None;
                    if let Some(clock) = &mut p.beat_file {
                        clock.seen_at = now;
                    }
                }
            }
        });
        true
    }

    /// Whether a folder's rank's liveness can be judged (section 5.4 of the folder route's page):
    /// `Some(reason)` when it cannot (no beat file, or a records folder on a network filesystem), `None`
    /// when it can, by its beat file. Bounded to 200 characters.
    pub fn folder_liveness(&self, key: &Key, not_checked: Option<&str>, now: Instant) {
        self.with(key, now, |p| {
            p.liveness_not_checked = not_checked.map(liveness_reason);
            if p.liveness_not_checked.is_some() && p.stream == Stream::Dropped {
                // Never a dropped stream: shown open, as it reads (`active`), unless the folder ends it.
                p.stream = Stream::Open;
                p.last_change = now;
                p.fresh = None;
                p.held = None;
            }
        });
    }

    /// The lines of a folder's rank's records file its reader skipped and left out (section 2.2 of the
    /// folder route's page): the totals it keeps, which replace the ones held.
    pub fn folder_lines(&self, key: &Key, lines_skipped: u64, lines_left_out: u64, now: Instant) {
        self.with(key, now, |p| {
            p.lines_skipped = lines_skipped;
            p.lines_left_out = lines_left_out;
        });
    }

    /// The ranks of `run_id` held.
    pub fn rank_keys(&self, run_id: &str) -> Vec<Key> {
        locked(&self.ranks)
            .keys()
            .filter(|(run, _)| run == run_id)
            .cloned()
            .collect()
    }

    /// A heartbeat from the rank's own process: it is alive, in `phase`. Leaving a phase other
    /// than training records how long it lasted.
    pub fn heartbeat(
        &self,
        key: &Key,
        phase: &str,
        interval_seconds: f64,
        work: Option<i64>,
        stack: Option<Value>,
        now: Instant,
    ) {
        self.with(key, now, |p| p.heartbeat(phase, interval_seconds, work, stack, now));
    }

    /// A batch arrived. `new_last` is the highest step among the rows of `attempt` kept, `None`
    /// when every row was one the server already had. A batch that holds the end of one attempt
    /// and the start of the next is one call, for the later attempt: one gap, as any batch.
    pub fn batch(&self, key: &Key, attempt: i64, new_last: Option<i64>, world_size: Option<i32>, now: Instant) {
        let window = self.config.start_limit;
        self.with(key, now, |p| {
            // A world size the watchdog does not use does not replace one it does.
            if world_size.is_some_and(|size| world_size_used(i64::from(size))) {
                p.world_size = world_size;
            }
            if new_last.is_some() {
                p.order.place_rows(attempt, None, epoch_ms());
            }
            if attempt != p.owner() {
                // Rows of an attempt that does not own the rank (contract 1): a backlog, or a
                // process of an earlier attempt still alive. Stored, counted by the caller, and
                // never progress: `last_step` and the clocks stay the owner's (RS05).
                return;
            }
            if let Some(step) = new_last {
                // The first gap is the time to the first batch: all there is to judge a slow job by
                // until a second batch arrives (it holds the same number of steps). For a new attempt,
                // the time from its first heartbeat.
                let from = if let Some(since) = p.attempt_since {
                    since
                } else if p.last_step.is_some() {
                    p.last_progress
                } else {
                    p.created
                };
                // A new attempt's first stored rows (one that resumed from an earlier checkpoint
                // stores steps below the earlier attempt's): its step is the rank's from here on.
                // Decided before `attempt` is taken, which a heartbeat may already have raised.
                let new_attempt = attempt != p.attempt || p.attempt_since.is_some();
                if attempt != p.attempt {
                    if p.attempt != 0 || p.last_step.is_some() {
                        // A newer attempt's rows before any claim of it: what the earlier one left goes.
                        p.leave_earlier_attempt(now, window);
                    } else {
                        p.capture_stopped = None;
                    }
                }
                p.attempt_since = None;
                let gap = now.saturating_duration_since(from).as_secs_f64();
                p.gaps.push_back(gap);
                if p.gaps.len() > GAPS_KEPT {
                    p.gaps.pop_front();
                }
                p.attempt = attempt;
                p.last_step = Some(match p.last_step {
                    Some(last) if !new_attempt => last.max(step),
                    _ => step,
                });
                p.stored_only = false;
                p.last_progress = now;
                p.held = None;
            }
        });
    }

    /// The highest step the store holds for `attempt`, read when the rank's step watermark is first read from the
    /// store (at a restart, or when a run the server let go of comes back). For the owner attempt it is the rank's
    /// `last_step` where that is null or lower, so a stream that only sends rows the store holds (a replay after a
    /// lost acknowledgement) or scalar-only rows shows the step stored, not none. No clock moves and nothing counts
    /// as progress: a `last_step` filled here is judged as no batch (`no_batch`) until a batch brings a new step.
    /// A rank this watchdog does not hold is left alone (a folder's rows of a run let go of tell it nothing), and so
    /// is a newer attempt that has stored no batch (`attempt_without_steps`).
    pub fn stored_step(&self, key: &Key, attempt: i64, step: i64) {
        let mut ranks = locked(&self.ranks);
        let Some(p) = ranks.get_mut(key) else {
            return;
        };
        if attempt != p.owner() || p.attempt_since.is_some() {
            return;
        }
        if p.attempt != attempt {
            if p.attempt != 0 || p.last_step.is_some() {
                return;
            }
            p.attempt = attempt;
        }
        match p.last_step {
            None => {
                p.last_step = Some(step);
                p.stored_only = true;
            }
            Some(last) if last < step => p.last_step = Some(step),
            Some(_) => {}
        }
    }

    /// Lets go of every rank of `run_id` if the run is settled as of `now`: no stream of it open,
    /// and its status reads finished or abandoned (see `Ingest::evict_settled`). Decided under the
    /// lock a stream takes to open, so a rank that comes back meanwhile keeps the run. True when
    /// it was let go of, or nothing of it was held.
    pub fn evict(&self, run_id: &str, now: Instant) -> bool {
        let runs = std::collections::HashSet::from([run_id.to_string()]);
        self.evict_many(&runs, now, None).contains_key(run_id)
    }

    /// [`Watchdog::evict`] for a set of runs in one sweep over the ranks (round 5 of lane FR-4: one call a
    /// run walked every rank, so letting go of thousands of runs in one pass was quadratic): the runs let
    /// go of, each with the status it was let go of with, none when nothing of it was held. Holds the ranks
    /// lock for the sweep: every beat, batch and stream's opening or end waits for it.
    ///
    /// `as_written`, when given, is what of each run's status was last written (its [`status_key`]): a run
    /// held is then let go of only when its status as of `now` has that key, decided under the ranks lock, so
    /// news told after the status was made (while it was being written) keeps the run for the next pass, which
    /// writes it (round 6 of lane FR-4). A run it does not name is kept. `None` with no status file written.
    pub fn evict_many(
        &self,
        runs: &std::collections::HashSet<String>,
        now: Instant,
        as_written: Option<&HashMap<String, String>>,
    ) -> HashMap<String, Option<Value>> {
        let mut ranks = locked(&self.ranks);
        for ((run, _), progress) in ranks.iter_mut() {
            if runs.contains(run) {
                progress.settle(now, &self.config);
            }
        }
        let mut members: HashMap<&str, Vec<(i32, &Progress)>> = HashMap::new();
        for ((run, rank), progress) in ranks.iter() {
            if runs.contains(run) {
                members.entry(run.as_str()).or_default().push((*rank, progress));
            }
        }
        let mut evicted: HashMap<String, Option<Value>> = HashMap::new();
        for run_id in runs {
            match members.get_mut(run_id.as_str()) {
                None => {
                    evicted.insert(run_id.clone(), None);
                }
                Some(held) => {
                    if !held.iter().all(|(_, progress)| progress.open_streams == 0) {
                        continue;
                    }
                    held.sort_by_key(|(rank, _)| *rank);
                    let status = run_status(run_id, held, now, 0, &self.config, true);
                    let written = as_written.is_none_or(|keys| keys.get(run_id) == Some(&status_key(&status)));
                    if written && (status["summary"] == "finished" || status["abandoned"] == true) {
                        evicted.insert(run_id.clone(), Some(status));
                    }
                }
            }
        }
        drop(members);
        if !evicted.is_empty() {
            ranks.retain(|(run, _), _| !evicted.contains_key(run));
            locked(&self.pending_orders).retain(|(run, _), _| !evicted.contains_key(run));
        }
        evicted
    }

    /// Takes up again a run this server let go of (settled, and its status written), from that status
    /// (`status`, the store's `watchdog.json`), so that its status goes on naming every rank it named and,
    /// when it settles again, it is let go of remembering them all: every rank the status names that the
    /// watchdog does not hold, read from its entry and its `restart` carry as a restart of the server reads
    /// it ([`Progress::restored`]), and given the order of attempts the store gave the watchdog for it, if
    /// any, as [`Watchdog::load_order`] gives it. Called before the news that brings the run back is applied
    /// to its rank.
    ///
    /// `resume`: the news is of a newer attempt than the one the rank last showed (or of none known, as a
    /// stream that opens): the job was started again, and every rank that had not finished gets what a rank
    /// gets at a restart of the server, a fresh window from now (its start window when it had shown no
    /// training step), not the `lost` it last read. Otherwise the news is of the same attempt, and every
    /// rank keeps its settled state: no fresh window and no clock started again, the server having run all
    /// along. A finished rank reads `finished` either way, with its end. A rank whose entry cannot be read
    /// is left out, as a restart leaves out what it cannot read. `except`, on a resume, is the rank whose news
    /// brings the run back: it is watched afresh from that news, as on the base, its fresh record made in the
    /// same change of the ranks as the others' (round 5 of lane FR-4), so no status pass sees the run
    /// without it. Nothing here is awaited: `Ingest::come_back` calls it under its memory's lock.
    pub fn take_up(&self, run_id: &str, status: &Value, resume: bool, except: Option<i32>, now: Instant) {
        let world_size = status["world_size"]
            .as_i64()
            .filter(|size| world_size_used(*size))
            .and_then(|size| i32::try_from(size).ok());
        let mut carries: HashMap<i64, &Value> = HashMap::new();
        for carry in status["restart"].as_array().map_or(&[][..], Vec::as_slice) {
            if let Some(rank) = carry["rank"].as_i64() {
                carries.entry(rank).or_insert(carry);
            }
        }
        let window = self.config.start_limit;
        let mut held = locked(&self.ranks);
        for entry in status["ranks"].as_array().map_or(&[][..], Vec::as_slice) {
            let Some(rank) = entry["rank"].as_i64().and_then(|rank| i32::try_from(rank).ok()) else {
                continue;
            };
            let key = (run_id.to_string(), rank);
            if held.contains_key(&key) {
                continue;
            }
            if except == Some(rank) {
                // Watched afresh, as a rank first seen is, and in the same change as the others, so no
                // status pass sees the run without it.
                let mut fresh = Progress::new(now);
                if let Some(order) = locked(&self.pending_orders).remove(&key) {
                    fresh.attempt = order.newest().unwrap_or(0);
                    fresh.order = order;
                    fresh.order_loaded = true;
                }
                held.insert(key, fresh);
                continue;
            }
            let Some(carry) = carries.get(&i64::from(rank)) else {
                continue;
            };
            let Some(mut progress) = Progress::restored(&key.0, entry, carry, world_size, now, &self.config) else {
                continue;
            };
            if !resume {
                progress.restarted = None;
                progress.fresh = None;
            }
            if let Some(order) = locked(&self.pending_orders).remove(&key) {
                progress.order = order;
                progress.order_loaded = true;
                if let Some(newest) = progress.order.newest() {
                    if newest != progress.attempt && progress.order.on_disk {
                        progress.take_attempt(newest, now, window);
                    }
                }
            }
            held.insert(key, progress);
        }
    }

    /// The ranks that read an open stream with no stream of theirs open and no folder's claim on their
    /// liveness (no beat file seen, liveness not marked not judged), though a stream of theirs was opened on
    /// this server: none, ever (an invariant of the end message's handling, round 4 of lane FR-4). A rank a
    /// heartbeat made before its first stream opened is not one: it has had no stream yet. For tests and
    /// diagnosis.
    pub fn open_with_no_stream(&self) -> Vec<Key> {
        locked(&self.ranks)
            .iter()
            .filter(|(_, p)| {
                p.stream_seen
                    && p.stream == Stream::Open
                    && p.open_streams == 0
                    && p.beat_file.is_none()
                    && p.liveness_not_checked.is_none()
            })
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// Whether the watchdog holds the rank: false for one it never saw since it started and for one of
    /// a run it let go of.
    pub fn holds(&self, key: &Key) -> bool {
        locked(&self.ranks).contains_key(key)
    }

    /// The runs any rank is held for.
    pub fn run_ids(&self) -> std::collections::BTreeSet<String> {
        locked(&self.ranks).keys().map(|(run_id, _)| run_id.clone()).collect()
    }

    /// One status document per run, as of `now`. `running` is false for the last write at
    /// shutdown, which says the server stopped: the verdicts it holds would otherwise stay on
    /// disk as if they were current.
    pub fn statuses(&self, now: Instant, running: bool) -> BTreeMap<String, Value> {
        let written_at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as i64);
        // The ranks are copied out under the lock and the documents built after it is let go, so a
        // stream or a beat waits only for the copy (lane AD2; until Nov 21, 2026 the lock was held
        // while every run's status was built, 21 ms at 4,096 ranks in a release build). A document is
        // of the ranks as they were at one moment, as before.
        let held = self.snapshot(now);
        self.statuses_of(&held, now, written_at_ms, running)
    }

    /// The live statuses and the stopped ones (`running` false) of the same look at the ranks, for the last
    /// write before the server stops (round 7 of lane FR-4): every run is in both, so none taken between two
    /// looks is in the one and not the other (until then two looks were taken, and the live view, indexed by the
    /// stopped one's keys, panicked the stop for a run whose first rank came between them).
    pub fn statuses_live_and_stopped(&self, now: Instant) -> (BTreeMap<String, Value>, BTreeMap<String, Value>) {
        let written_at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as i64);
        let held = self.snapshot(now);
        (
            self.statuses_of(&held, now, written_at_ms, true),
            self.statuses_of(&held, now, written_at_ms, false),
        )
    }

    /// One status document per run of `held`, as of `now`.
    fn statuses_of(
        &self,
        held: &[(Key, Progress)],
        now: Instant,
        written_at_ms: i64,
        running: bool,
    ) -> BTreeMap<String, Value> {
        let mut runs: BTreeMap<&str, Vec<(i32, &Progress)>> = BTreeMap::new();
        for ((run_id, rank), progress) in held {
            runs.entry(run_id.as_str()).or_default().push((*rank, progress));
        }
        runs.into_iter()
            .map(|(run_id, mut members)| {
                members.sort_by_key(|(rank, _)| *rank);
                (
                    run_id.to_string(),
                    run_status(run_id, &members, now, written_at_ms, &self.config, running),
                )
            })
            .collect()
    }

    /// Every rank held, copied under the progress lock: all a status pass does while it holds it, with
    /// a folder's rank whose beat went stale by `now` dropped first (`Progress::settle`).
    fn snapshot(&self, now: Instant) -> Vec<(Key, Progress)> {
        locked(&self.ranks)
            .iter_mut()
            .map(|(key, progress)| {
                progress.settle(now, &self.config);
                (key.clone(), progress.clone())
            })
            .collect()
    }
}

/// What a folder's look at a rank of a run this server settled and let go of (its status finished or
/// abandoned) is compared against, so that a look showing nothing new about it changes nothing and writes
/// nothing (`Ingest`'s folder entries): from the rank's entry and its `restart` carry in that status, the
/// one it was let go of with or, after a restart, the store's `watchdog.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct LetGo {
    attempt: i64,
    /// By column and source, where the rank's furthest batch refused for that column begins (`Progress::refused_at`).
    refused: BTreeMap<String, BTreeMap<String, [i64; 2]>>,
    ended: Option<RankEnd>,
    beat: Option<(i64, i64)>,
    liveness_not_checked: Option<String>,
    lines: (u64, u64),
}

impl LetGo {
    /// The attempt the rank's entry named.
    pub fn attempt(&self) -> i64 {
        self.attempt
    }

    /// Whether a beat looked at after the run settled is nothing new about this rank, which never moves a settled
    /// rank's state backwards (round 7 of lane FR-4, the coordinator's decision): a beat that names no attempt
    /// is never news (it cannot say which session it is, and taking it as one brought a finished rank back as a
    /// resume, `starting` with no last step and no end); one that names an attempt is nothing new when its
    /// `(attempt, beat)` is the last one seen, or, for a rank that ended (closed by its end marker, ended by a
    /// stop notice, or a stream dropped after declaring its end) whose status holds no beat (the run settled
    /// before its first beat was looked at, or it finished over a stream), when it names the attempt that
    /// ended: the SDK's beat thread stops at `close()`, before the end marker or the stop notice is written,
    /// so a beat of that session first seen now is nothing new. A beat naming an attempt older than the
    /// rank's is nothing new too, by the store's order (`Ingest::folder_beat`).
    pub fn beat_unchanged(&self, beat: &FolderBeat) -> bool {
        let Some(attempt) = beat.attempt else {
            return true;
        };
        match self.beat {
            Some(seen) => seen == (attempt, beat.beat),
            None => self.ended.is_some() && attempt == self.attempt,
        }
    }

    /// A batch of `source` refused for `column` that begins at `at`, at or before the furthest one the rank had
    /// refused for it: sent again, nothing new.
    pub fn refused_before(&self, column: &str, source: &str, at: [i64; 2]) -> bool {
        self.refused
            .get(column)
            .and_then(|sources| sources.get(source))
            .is_some_and(|furthest| at <= *furthest)
    }

    /// The same end of the same attempt (`Some`), or no end where it had none (`None`).
    pub fn end_unchanged(&self, end: Option<&RankEnd>, attempt: Option<i64>) -> bool {
        match end {
            Some(end) => self.ended.as_ref() == Some(end) && attempt.is_none_or(|attempt| attempt == self.attempt),
            None => self.ended.is_none(),
        }
    }

    pub fn liveness_unchanged(&self, not_checked: Option<&str>) -> bool {
        self.liveness_not_checked == not_checked.map(liveness_reason)
    }

    pub fn lines_unchanged(&self, lines_skipped: u64, lines_left_out: u64) -> bool {
        self.lines == (lines_skipped, lines_left_out)
    }
}

/// By column and source, where the rank's furthest batch refused for that column begins, from its `restart` carry
/// (`Progress::refused_at`). At most [`REFUSALS_KEPT`] places, the first in the carry's order: a carry written before
/// the bound may hold more, and the rest are counted again if refused again. A place that cannot be read (a column
/// that is not an object of sources, a place that is not two integers) is passed over and the rest kept, with one line
/// on standard error for the rank naming what was passed over (since Dec 6, 2026: until then one such value dropped
/// every place, and the rank counted again, silently, the refusals it had remembered). `run_id` names the run in it.
fn refusals(carry: &Value, run_id: &str) -> BTreeMap<String, BTreeMap<String, [i64; 2]>> {
    let mut read: BTreeMap<String, BTreeMap<String, [i64; 2]>> = BTreeMap::new();
    let mut unread: Vec<String> = Vec::new();
    let short = |text: &str| text.chars().take(64).collect::<String>();
    let mut kept = 0;
    match &carry["refused_at"] {
        Value::Null => {}
        Value::Object(columns) => {
            for (column, sources) in columns {
                let Some(sources) = sources.as_object() else {
                    unread.push(short(column));
                    continue;
                };
                for (source, at) in sources {
                    match serde_json::from_value::<[i64; 2]>(at.clone()) {
                        Ok(_) if kept >= REFUSALS_KEPT => {}
                        Ok(at) => {
                            kept += 1;
                            read.entry(column.clone()).or_default().insert(source.clone(), at);
                        }
                        Err(_) => unread.push(format!("{} of {:?}", short(column), short(source))),
                    }
                }
            }
        }
        _ => unread.push("the whole of it".to_string()),
    }
    if !unread.is_empty() {
        crate::say_err!(
            "tensorquill-server: the restart carry of {run_id} rank {} holds refused_at places that cannot be read, \
             passed over: {}; a batch refused there again is counted again",
            carry["rank"],
            unread.join(", ")
        );
    }
    read
}

/// Each rank's [`LetGo`] in `status`, by rank; none when the status is not of a settled run (finished or
/// abandoned): such a run is taken up again by a restarted server, and every look at it is news.
pub fn let_go_ranks(status: &Value) -> Option<HashMap<i32, LetGo>> {
    if !(status["summary"] == "finished" || status["abandoned"] == true) {
        return None;
    }
    let mut carries: HashMap<i64, &Value> = HashMap::new();
    for carry in status["restart"].as_array().map_or(&[][..], Vec::as_slice) {
        if let Some(rank) = carry["rank"].as_i64() {
            carries.entry(rank).or_insert(carry);
        }
    }
    let mut ranks = HashMap::new();
    for entry in status["ranks"].as_array().map_or(&[][..], Vec::as_slice) {
        let Some(rank) = entry["rank"].as_i64().and_then(|rank| i32::try_from(rank).ok()) else {
            continue;
        };
        let carry = carries.get(&i64::from(rank)).copied().unwrap_or(&Value::Null);
        let beat = carry["beat"]
            .as_array()
            .and_then(|pair| Some((pair.first()?.as_i64()?, pair.get(1)?.as_i64()?)));
        ranks.entry(rank).or_insert(LetGo {
            attempt: entry["attempt"].as_i64().unwrap_or(0),
            refused: refusals(carry, status["run_id"].as_str().unwrap_or_default()),
            ended: entry.get("ended").and_then(|end| RankEnd::read(end, true)),
            beat,
            liveness_not_checked: carry["liveness_not_checked"].as_str().map(liveness_reason),
            lines: (
                entry["lines_skipped"].as_u64().unwrap_or(0),
                entry["lines_left_out"].as_u64().unwrap_or(0),
            ),
        });
    }
    Some(ranks)
}

/// What of a run's status the watchdog makes that a status pass compares with what it wrote last (the clock
/// fields, which change at every pass, are not in it): the summary, the missing ranks, the pauses, whether it
/// was abandoned, and each rank's state, stream, last step, phase, severity, stack, attempt, counts, end,
/// liveness and lines. Part of `Ingest`'s signature of a written status; a run is let go of only when its
/// status has the key of the one last written ([`Watchdog::evict_many`]).
pub fn status_key(status: &Value) -> String {
    json!({
        "summary": status["summary"],
        "running": status["server_running"],
        "missing": status["missing_ranks"],
        "missing_omitted": status["missing_ranks_omitted"],
        "pauses": status["pauses"],
        "abandoned": status["abandoned"],
        "ranks": status["ranks"].as_array().map(|ranks| {
            ranks.iter().map(|r| (r["rank"].clone(), r["state"].clone(), r["stream"].clone(), r["last_step"].clone(), r["phase"].clone(), r["severity"].clone(), r["stack"].is_object(), (r["attempt"].clone(), r["attempt_without_steps"].clone(), r["superseded_rows"].clone(), r["capture_stopped"]["reason"].clone()), r["dropped_row_keys"].clone(), (r["refused_batch_keys"].clone(), r["rows_not_newer"].clone(), r["late_steps_confirmed"].clone(), r["scalars_not_newer"].clone()), (r["ended"].clone(), r["liveness"].clone(), r["lines_skipped"].clone(), r["lines_left_out"].clone()))).collect::<Vec<_>>()
        }),
    })
    .to_string()
}

/// The status document of one run. Pure, so tests can give it any clock.
pub fn run_status(
    run_id: &str,
    members: &[(i32, &Progress)],
    now: Instant,
    written_at_ms: i64,
    config: &WatchdogConfig,
    running: bool,
) -> Value {
    // Within the limit (module notes): a world size over it is not taken, and a rank at or over it
    // names no rank below it as expected, so `expected` is at most `MAX_RANKS` and never overflows.
    let world_size = members
        .iter()
        .filter_map(|(_, p)| p.world_size)
        .filter(|size| world_size_used(i64::from(*size)))
        .max();
    let highest = members
        .iter()
        .map(|(rank, _)| *rank)
        .filter(|rank| rank_taken(i64::from(*rank)))
        .max()
        .unwrap_or(-1);
    let expected = world_size.map_or(highest + 1, |size| size.max(highest + 1));
    // A set: a search of the ranks seen for every expected rank is quadratic in the world size.
    let seen: std::collections::HashSet<i32> = members.iter().map(|(rank, _)| *rank).collect();
    // Ranks start a moment apart, so a rank is missing only once the run has been seen for
    // longer than the silence floor.
    let first_seen = members.iter().map(|(_, p)| p.created).min();
    let settled = first_seen.is_some_and(|first| now.saturating_duration_since(first) > config.silent_floor);
    // Every expected rank not seen. Inside the grace none is called missing, and no alarm is
    // raised for it, but a run is not finished while one has not been seen (decided Nov 19, 2026;
    // until then a rank that finished inside the grace finished a run whose other ranks had not
    // connected yet, and a restarted server did not take it up).
    // Counted, and the lowest `LISTED_RANKS` of them listed: the walk stops there, so it takes at most
    // as many steps as the list's length and the ranks seen.
    let unseen_count = usize::try_from(expected.max(0)).unwrap_or(0)
        - seen.iter().filter(|rank| (0..expected).contains(*rank)).count();
    let missing: Vec<i32> = if settled {
        (0..expected)
            .filter(|rank| !seen.contains(rank))
            .take(LISTED_RANKS)
            .collect()
    } else {
        Vec::new()
    };
    let missing_count = if settled { unseen_count } else { 0 };
    let states: Vec<RankState> = members.iter().map(|(_, p)| p.state(now, config)).collect();
    let count = |wanted: &[RankState]| states.iter().filter(|state| wanted.contains(state)).count();
    // A rank that was stopped when its stream dropped is stopped while it reconnects, not active
    // (wave AH, P1-1; until Nov 22, 2026 every reconnecting rank was counted active).
    let held = members
        .iter()
        .zip(&states)
        .filter(|((_, p), state)| **state == RankState::Reconnecting && p.held_as(**state).is_some())
        .count();
    let active = count(&[
        RankState::Active,
        RankState::Reconnecting,
        RankState::Paused,
        RankState::Starting,
    ]) - held;
    let stopped = count(&[RankState::Silent, RankState::Lost, RankState::Unresponsive]) + held;
    let all_finished = !members.is_empty() && count(&[RankState::Finished]) == members.len();
    let capture_stopped = count(&[RankState::CaptureStopped]);
    let summary = if !running {
        "server_stopped"
    } else if all_finished && unseen_count == 0 {
        "finished"
    } else if all_finished && missing_count > 0 {
        "degraded"
    } else if all_finished {
        "active" // inside the grace, waiting for the ranks not seen yet
    } else if active == 0 && stopped > 0 {
        "stalled"
    } else if stopped > 0 || missing_count > 0 || (capture_stopped > 0 && active > 0) {
        "degraded"
    } else if active == 0 && capture_stopped > 0 {
        // Every rank's capture stopped or finished, and one at least stopped (contract 3): the
        // run is not finished, and nothing in it is watched. Until Nov 19, 2026 such a run read a
        // suspected hang, or `finished` once its sessions closed.
        "capture_stopped"
    } else {
        "active"
    };
    let ranks: Vec<Value> = members
        .iter()
        .zip(&states)
        .map(|((rank, p), state)| {
            // A rank that was stopped when its stream dropped is judged as what it was then, on
            // the clock it had (wave AH, P1-1).
            let held = p.held_as(*state);
            let quiet = p.quiet_seconds(*state, now);
            let critical = p.critical_after(held.unwrap_or(*state), config);
            let severity = match state {
                RankState::Silent | RankState::Lost | RankState::Unresponsive => {
                    Some(if quiet > critical { "critical" } else { "warning" })
                }
                RankState::Reconnecting if held.is_some() => Some(if quiet > critical { "critical" } else { "warning" }),
                _ => None,
            };
            let mut entry = json!({
                "rank": rank,
                "phase": p.phase,
                "phase_seconds": (now.saturating_duration_since(p.phase_since).as_secs_f64() * 10.0).round() / 10.0,
                "heartbeat_age_seconds": p.heartbeat_age(now).map(|age| (age * 10.0).round() / 10.0),
                "severity": severity,
                "attempt": p.attempt,
                "last_step": p.last_step,
                "work": p.work,
                "seconds_since_progress": (now.saturating_duration_since(p.last_progress).as_secs_f64() * 10.0).round() / 10.0,
                "stream": match p.stream {
                    Stream::Open => "open",
                    Stream::Finished => "finished",
                    Stream::Dropped => "dropped",
                },
                "state": state.as_str(),
            });
            if let Some(was) = held {
                entry["stopped_as"] = json!(was.as_str());
            }
            if p.attempt_since.is_some() {
                // `attempt` is a new one, seen in its heartbeats, that has stored no step: `last_step`
                // is null (the earlier attempt's steps are not its own), and the time since progress
                // counts from when it took the rank.
                entry["attempt_without_steps"] = json!(true);
            }
            if p.superseded_rows > 0 {
                entry["superseded_rows"] = json!(p.superseded_rows);
            }
            if !p.dropped_rows.is_empty() {
                entry["dropped_rows"] = json!(p.dropped_rows.values().fold(0u64, |sum, rows| sum.saturating_add(*rows)));
                entry["dropped_row_keys"] = json!(p.dropped_rows);
            }
            if !p.refused_batches.is_empty() {
                entry["refused_batches"] =
                    json!(p.refused_batches.values().fold(0u64, |sum, batches| sum.saturating_add(*batches)));
                entry["refused_batch_keys"] = json!(p.refused_batches);
            }
            if p.rows_not_newer > 0 {
                entry["rows_not_newer"] = json!(p.rows_not_newer);
            }
            if p.late_steps_confirmed > 0 {
                entry["late_steps_confirmed"] = json!(p.late_steps_confirmed);
            }
            if p.scalars_not_newer > 0 {
                entry["scalars_not_newer"] = json!(p.scalars_not_newer);
            }
            if let Some((reason, since, step)) = &p.capture_stopped {
                entry["capture_stopped"] = json!({
                    "reason": reason,
                    "seconds": (now.saturating_duration_since(*since).as_secs_f64() * 10.0).round() / 10.0,
                });
                if let Some(step) = step {
                    entry["capture_stopped"]["step"] = json!(step);
                }
            }
            if let Some(stack) = &p.stack {
                entry["stack"] = stack.clone();
            }
            // Section 9 of the folder route's page: only for a rank with an end, so every other entry is
            // as before.
            if let Some(end) = &p.ended {
                entry["ended"] = end.to_json();
            }
            // Sections 5.4 and 2.2: only for a folder's rank, so a stream's entry is as before. A rank the
            // folder says ended has no liveness left to judge: the key goes with the stall kinds' reason.
            if let (Some(why), None) = (&p.liveness_not_checked, &p.ended) {
                entry["liveness"] = json!("not_checked");
                entry["liveness_reason"] = json!(why);
            }
            if p.lines_skipped > 0 {
                entry["lines_skipped"] = json!(p.lines_skipped);
            }
            if p.lines_left_out > 0 {
                entry["lines_left_out"] = json!(p.lines_left_out);
            }
            entry
        })
        .collect();
    // Pauses the ranks reported, merged: the longest of each phase, for sizing the threshold; the last, the pause
    // that ended last of any rank (until Nov 19, 2026, the highest rank's). At most `PHASES_KEPT` phases by name, the
    // first met in rank order and, within a rank, in the order of their names, so every pass keeps the same ones.
    let mut pauses: BTreeMap<String, Pauses> = BTreeMap::new();
    for (_, p) in members {
        for (phase, stats) in &p.pauses {
            pauses_of(&mut pauses, phase).add(stats);
        }
    }
    let longest = pauses.values().map(|stats| stats.max).fold(0.0_f64, f64::max);
    // Twice the longest pause seen, never below the floor: a measurement, not a guarantee.
    let recommended = (longest > 0.0).then(|| (longest * 2.0).ceil().max(config.silent_floor.as_secs_f64()));
    let mut status = json!({
        "schema_version": 1,
        "run_id": run_id,
        "written_at_ms": written_at_ms,
        "server_running": running,
        "silent_floor_seconds": config.silent_floor.as_secs_f64(),
        "silent_factor": config.silent_factor,
        "critical_seconds": config.critical.as_secs_f64(),
        "start_seconds": config.start_limit.as_secs_f64(),
        "pauses": pauses.iter().map(|(phase, stats)| (phase.to_string(), json!({
            "count": stats.count,
            "total_seconds": (stats.total * 10.0).round() / 10.0,
            "max_seconds": (stats.max * 10.0).round() / 10.0,
            "last_seconds": (stats.last * 10.0).round() / 10.0,
        }))).collect::<serde_json::Map<String, Value>>(),
        "recommended_silent_seconds": recommended,
        "world_size": world_size,
        "missing_ranks": missing,
        "summary": summary,
        "ranks": ranks,
    });
    // Only when some are left out, so the status of a run with at most `LISTED_RANKS` missing is
    // written as before.
    if missing_count > missing.len() {
        status["missing_ranks_omitted"] = json!(missing_count - missing.len());
    }
    status["incidents"] = json!(incidents(&status));
    status["abandoned"] = json!(
        !config.abandon.is_zero()
            && !members.is_empty()
            && members.iter().all(|(_, p)| p
                .disconnected_seconds(now)
                .is_some_and(|idle| idle >= config.abandon.as_secs_f64()))
    );
    status["restart"] = json!(members.iter().map(|(rank, p)| p.carry(*rank, now)).collect::<Vec<_>>());
    status
}

/// What the judge last reported for one rank (`ingest/judge_intake.rs`), or a report stored before that a start
/// took up: the incident kinds in order and the checks it could not make (Flight Recorder and TrainCheck left
/// out: they are never expected here), and the attempt and last step it had read, the report's own `attempt`
/// and `last_step`. [`run_state`] lists its incidents whatever rows it read, and judges the rank by it only
/// while it is current: of the attempt the status shows for the rank, and not `behind`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RankReport {
    pub kinds: Vec<String>,
    pub not_checked: Vec<String>,
    pub attempt: i64,
    pub last_step: Option<i64>,
    /// Set by the caller: the report stops before the newest part stored for the rank, and has
    /// for longer than a moment (see `Ingest::write_statuses`).
    pub behind: bool,
}

impl RankReport {
    /// What the run state keeps of a report (`incidents.json`, the judge's or one stored before), from the names
    /// `judge::read_report` read: the incidents' kinds and the `not_checked` checks, `flight_recorder` and
    /// `traincheck` left out (sources the server never has), at `attempt` and `last_step`. Not behind; the caller
    /// says when it is. (Until Nov 30, 2026 `of_document` read them from a parsed report, for the server's own
    /// detectors' reports.)
    pub fn of_names(attempt: i64, last_step: Option<i64>, kinds: Vec<String>, checks: Vec<String>) -> Self {
        RankReport {
            attempt,
            last_step,
            behind: false,
            kinds,
            not_checked: checks
                .into_iter()
                .filter(|check| !matches!(check.as_str(), "flight_recorder" | "traincheck"))
                .collect(),
        }
    }
}

/// What each incident kind claims, as `INCIDENT_CLASSES` in `evidence.py` (the reference, and
/// `test_incident_classes.py` holds the two identical; it reads this file as text): `invariant` (should never happen, by a
/// fixed rule), `anomaly` (judged against the run's own baseline) or `observation` (context that
/// claims no failure). Every kind either language reports, the server's or not, is here.
/// Here since Nov 30, 2026 (one-engine contract I9): the run state and the status's incidents read it, and the
/// Python judge's reports are classed by it; until then it was in `detect.rs`, with the server's own detectors.
pub const INCIDENT_CLASSES: [(&str, &str); 35] = [
    ("moe_imbalance", "anomaly"),
    ("starved_experts", "anomaly"),
    ("grad_spike", "anomaly"),
    ("update_spike", "anomaly"),
    ("stalled_weights", "invariant"),
    ("repeated_steps", "invariant"),
    ("loss_scale_trouble", "invariant"),
    ("resume_lr_change", "observation"),
    ("resume_data_mismatch", "observation"),
    ("resume_incomplete", "observation"),
    ("data_stalled", "invariant"),
    ("epoch_order_repeated", "invariant"),
    ("duplicate_batches", "invariant"),
    ("activation_spike", "anomaly"),
    ("activation_drift", "anomaly"),
    ("dead_activations", "anomaly"),
    ("attention_collapse", "anomaly"),
    ("attention_uniform", "anomaly"),
    ("attention_logit_growth", "anomaly"),
    ("non_finite", "invariant"),
    ("replica_drift", "invariant"),
    ("memory_growth", "anomaly"),
    ("memory_pressure", "observation"),
    ("allocator_retries", "observation"),
    ("hardware_errors", "invariant"),
    ("gpu_throttled", "observation"),
    ("input_starvation", "anomaly"),
    ("memory_imbalance", "observation"),
    ("job_stalled", "observation"),
    ("rank_silent", "observation"),
    ("collective_hang", "invariant"),
    ("collective_desync", "invariant"),
    ("traincheck_violation", "invariant"),
    ("routing_entropy_collapse", "anomaly"),
    ("replica_activation_mismatch", "invariant"),
];

/// The class of an incident kind, or None for a kind this version does not know.
pub fn incident_class(kind: &str) -> Option<&'static str> {
    INCIDENT_CLASSES
        .iter()
        .find(|(known, _)| *known == kind)
        .map(|(_, class)| *class)
}

/// Puts `class` on each incident of a known kind.
pub fn with_classes(incidents: &mut [Value]) {
    for incident in incidents {
        if let Some(class) = incident["kind"].as_str().and_then(incident_class) {
            incident["class"] = json!(class);
        }
    }
}

const RUN_STATES: [&str; 4] = ["healthy", "degraded", "unknown", "unhealthy"];

/// Why a rank has no current report, in the detail of the run state's `ranks_unknown` reason, on a server without the
/// judge's intake (no `TENSORQUILL_JUDGE_TOKEN`): no judge can report to it, so the words name the command that runs
/// one (since Nov 30, 2026, when the server's own detectors were taken out). The detectors
/// run in the Python judge, which `python -m tensorquill serve` starts beside this server, and a rank is judged only
/// by the report the judge gives for it. The words hold no `--no-detect`, which Python's `_status_says_no_detect`
/// looks for (and which changes nothing since that date); Python's readers know the sentence by "the judge", which
/// both this and [`JUDGE_PENDING`] hold.
pub const NO_JUDGE: &str = " (its reports come from the judge, and no judge has reported a current one for them: \
python -m tensorquill serve starts this server with its judge)";

/// [`NO_JUDGE`]'s counterpart on a server with the judge's intake on (a judge is attached, as under
/// `python -m tensorquill serve`): the judge has simply not reported a current one for the rank yet, so the words do
/// not send the user to start one (Nov 30, 2026).
pub const JUDGE_PENDING: &str = " (its reports come from the judge, which has not yet reported a current one for them)";

/// The run state of `run_state` in `evidence.py` (the reference), from this server's own view:
/// the status, and the reports it holds per rank (the judge's, through the intake, or ones stored before that a
/// start took up). `{"state", "reasons"}`, where each reason has `state`, `code`, `detail` and, by code,
/// `kinds`, `ranks`, `summary` or `checks`.
/// A rank this server holds no current report for (no judge has reported for it, or the server has no judge's
/// intake) is unknown; so is a rank whose report is of another attempt than
/// the status shows for it, or that the status marks `attempt_without_steps` (the job was started
/// again and the new attempt has stored nothing), or that is `behind` the store (decided Nov 19,
/// 2026; until then any report the rank had judged it). Such a report's incidents are still
/// listed: they were found in stored rows. So is a missing rank, a stopped server and any summary
/// other than `active` or `finished` (a stall among them: the stream cannot tell a hang from a
/// pause). A reader of a `watchdog.json` that is no longer being rewritten must not trust it:
/// Python calls such a status old, and the run state unknown. Each incident's class comes from
/// its kind ([`incident_class`]): observations are listed under `observations`,
/// a reason whose state is `healthy`, and every other kind, an unknown one among them, makes the
/// run unhealthy.
///
/// The ranks without a current report are named in one reason, `ranks_unknown`, whose detail ends with
/// [`NO_JUDGE`] (this function: a server without the judge's intake) or [`JUDGE_PENDING`]
/// ([`run_state_with_intake`] with the intake on). Until Nov 30, 2026 the server ran detectors of its own, and the
/// words said whether it did, whether it ran with `--no-detect` or whether its reports came from the judge.
pub fn run_state(status: &Value, reports: &BTreeMap<i32, RankReport>) -> Value {
    run_state_with_intake(status, reports, false)
}

/// [`run_state`] for a server whose judge's intake is on (`intake`) or off: the two differ only in the words for
/// the ranks without a current report ([`JUDGE_PENDING`] or [`NO_JUDGE`]).
pub fn run_state_with_intake(status: &Value, reports: &BTreeMap<i32, RankReport>, intake: bool) -> Value {
    let mut reasons: Vec<Value> = Vec::new();
    let ranks: Vec<i32> = status["ranks"]
        .as_array()
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .filter_map(|rank| rank["rank"].as_i64().and_then(|rank| i32::try_from(rank).ok()))
        .collect();
    // The reports that judge their rank: not behind the store, of the attempt the status names for
    // the rank (a status entry without one is attempt 0, as a sender that names none), and not of a
    // rank whose new attempt has stored nothing yet.
    let entries = status["ranks"].as_array().map_or(&[][..], Vec::as_slice);
    // Each rank's first entry, found once (lane AD2: a search per rank was quadratic in the world
    // size, 77 to 143 ms at 4,096 ranks in a release build).
    let mut entry_of: HashMap<i64, &Value> = HashMap::new();
    for entry in entries {
        if let Some(rank) = entry["rank"].as_i64() {
            entry_of.entry(rank).or_insert(entry);
        }
    }
    let current = |rank: &i32| -> bool {
        let Some(report) = reports.get(rank).filter(|report| !report.behind) else {
            return false;
        };
        entry_of.get(&i64::from(*rank)).is_some_and(|entry| {
            entry["attempt"].as_i64().unwrap_or(0) == report.attempt
                && entry["attempt_without_steps"] != true
                && entry.get("capture_stopped").is_none_or(Value::is_null)
        })
    };
    let stream = status["incidents"].as_array().map_or(&[][..], Vec::as_slice);
    let mut listed: Vec<String> = Vec::new();
    for rank in &ranks {
        if let Some(report) = reports.get(rank) {
            listed.extend(report.kinds.iter().cloned());
        }
    }
    listed.extend(
        stream
            .iter()
            .map(|incident| incident["kind"].as_str().unwrap_or_default().to_string()),
    );
    // A `replica_drift` the server raised from the ranks' observations (contract 5) is a finding
    // about the run, carried in the status's `replica` object, not in any rank's report. One raised
    // from a gathered spread (`source: "replica_spread"`) is not counted here: the per-rank rule
    // raises it in that rank's report, which is counted above.
    listed.extend(
        status["replica"]["replica_drift"]
            .as_array()
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .filter(|incident| incident["source"] == "replica")
            .map(|_| "replica_drift".to_string()),
    );
    // A `replica_activation_mismatch` the judge raised from the ranks' probe records (the cross-rank activation
    // compare, `activation_compare.py`) is a finding about the run too, carried in `replica.probe.incidents`. What the
    // compare kept as evidence only (a difference on a GPU, or with a probe batch that was not read) is in its step
    // entries, and what it withheld for a row it could not read is under `not_raised`: neither is an incident.
    listed.extend(
        status["replica"]["probe"]["incidents"]
            .as_array()
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .filter(|incident| incident["kind"] == "replica_activation_mismatch")
            .map(|_| "replica_activation_mismatch".to_string()),
    );
    let (observed, counted): (Vec<String>, Vec<String>) = listed
        .into_iter()
        .partition(|kind| incident_class(kind) == Some("observation"));
    let distinct = |all: &[String]| {
        let mut seen = std::collections::HashSet::new();
        all.iter()
            .filter(|kind| seen.insert(kind.as_str()))
            .cloned()
            .collect::<Vec<String>>()
    };
    if !counted.is_empty() {
        let (count, kinds) = (counted.len(), distinct(&counted));
        reasons.push(json!({
            "state": "unhealthy", "code": "incidents", "kinds": kinds,
            "detail": format!("{count} incident{} listed: {}", if count == 1 { "" } else { "s" }, kinds.join(", ")),
        }));
    }
    let judged: Vec<i32> = ranks.iter().copied().filter(|rank| current(rank)).collect();
    if judged.is_empty() {
        reasons.push(json!({"state": "unknown", "code": "no_steps", "detail": "no step has been judged yet"}));
    }
    let judged_set: std::collections::HashSet<i32> = judged.iter().copied().collect();
    let mut unknown: Vec<i32> = ranks
        .iter()
        .copied()
        .filter(|rank| !judged_set.contains(rank))
        .collect();
    unknown.extend(
        status["missing_ranks"]
            .as_array()
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .filter_map(|rank| rank.as_i64().and_then(|rank| i32::try_from(rank).ok())),
    );
    // A rank below `world_size` that has not connected: the status calls it missing only after
    // the silence floor, and until then one connected rank of four must not read healthy. And the
    // missing ranks a status counts and does not list (`missing_ranks_omitted`): every rank not seen
    // below the larger of the world size and the highest rank plus one, as `run_status` found them.
    // Both within the limit, so this walks at most `MAX_RANKS` ranks.
    let listed: std::collections::HashSet<i32> = ranks.iter().copied().collect();
    let mut below = status["world_size"]
        .as_i64()
        .filter(|size| world_size_used(*size))
        .unwrap_or(0);
    if status.get("missing_ranks_omitted").is_some() {
        let after_highest = ranks
            .iter()
            .map(|rank| i64::from(*rank))
            .filter(|rank| rank_taken(*rank))
            .max()
            .map_or(0, |rank| rank + 1);
        below = below.max(after_highest);
    }
    unknown.extend((0..below as i32).filter(|rank| !listed.contains(rank)));
    unknown.sort_unstable();
    unknown.dedup();
    if !unknown.is_empty() {
        let why = if intake { JUDGE_PENDING } else { NO_JUDGE };
        // The lowest `LISTED_RANKS` listed, the others counted, and the detail gives them all.
        let count = unknown.len();
        unknown.truncate(LISTED_RANKS);
        let mut reason = json!({
            "state": "unknown", "code": "ranks_unknown", "ranks": unknown,
            "detail": format!("{count} rank{} without a current report from this server{why}: nothing is said about incidents on them",
                if count == 1 { "" } else { "s" }),
        });
        if count > LISTED_RANKS {
            reason["ranks_omitted"] = json!(count - LISTED_RANKS);
        }
        reasons.push(reason);
    }
    if let Some(reason) = capture_stopped_reason(entries) {
        reasons.push(reason);
    }
    let summary = status["summary"].as_str().unwrap_or_default();
    if summary == "server_stopped" {
        reasons.push(json!({"state": "unknown", "code": "server_stopped",
            "detail": "the server has stopped: no new steps are stored and nothing watches the run for stalls"}));
    } else if !matches!(summary, "active" | "finished") {
        reasons.push(
            json!({"state": "unknown", "code": "status_summary", "summary": status["summary"],
            "detail": format!("the server's status says {summary:?}")}),
        );
    }
    // Folder ranks whose liveness cannot be judged (section 5.4 of the folder route's page): the stall
    // kinds cannot be checked on them, so the run is `degraded`, and the reason says which kinds and why.
    let mut not_live: Vec<i32> = Vec::new();
    let mut why: Vec<&str> = Vec::new();
    for entry in entries.iter().filter(|entry| entry["liveness"] == "not_checked") {
        if let Some(rank) = entry["rank"].as_i64().and_then(|rank| i32::try_from(rank).ok()) {
            not_live.push(rank);
        }
        let reason = entry["liveness_reason"].as_str().unwrap_or("unknown");
        if !why.contains(&reason) {
            why.push(reason);
        }
    }
    if !not_live.is_empty() {
        let count = not_live.len();
        not_live.truncate(LISTED_RANKS);
        let mut reason = json!({
            "state": "degraded", "code": "liveness_not_checked", "ranks": not_live,
            "kinds": ["rank_silent", "job_stalled"],
            "detail": format!("rank_silent and job_stalled not checked on {count} rank{}: {}",
                if count == 1 { "" } else { "s" }, why.join("; ")),
        });
        if count > LISTED_RANKS {
            reason["ranks_omitted"] = json!(count - LISTED_RANKS);
        }
        reasons.push(reason);
    }
    let mut checks: Vec<String> = Vec::new();
    for rank in &judged {
        for check in reports
            .get(rank)
            .map_or(&[][..], |report| report.not_checked.as_slice())
        {
            if !checks.contains(check) {
                checks.push(check.clone());
            }
        }
    }
    // The judge's activation compare, where its check could not be made (a GPU run, a probe batch that was not read,
    // ranks whose buffers differ): its `not_checked` entry under `replica.probe`, counted as a rank's is, so the
    // server's run state reads `degraded` where Python's does.
    if let Some(check) = status["replica"]["probe"]["not_checked"]["check"].as_str() {
        if !checks.iter().any(|held| held == check) {
            checks.push(check.to_string());
        }
    }
    if !checks.is_empty() {
        reasons.push(json!({"state": "degraded", "code": "not_checked", "checks": checks,
            "detail": format!("not checked: {}", checks.join(", "))}));
    }
    if !observed.is_empty() {
        let (count, kinds) = (observed.len(), distinct(&observed));
        reasons.push(json!({
            "state": "healthy", "code": "observations", "kinds": kinds,
            "detail": format!("{count} observation{} listed, not counted as failures: {}",
                if count == 1 { "" } else { "s" }, kinds.join(", ")),
        }));
    }
    let state = reasons
        .iter()
        .filter_map(|reason| RUN_STATES.iter().position(|state| reason["state"] == *state))
        .max()
        .map_or("healthy", |at| RUN_STATES[at]);
    json!({"state": state, "reasons": reasons})
}

/// The run state's `capture_stopped` reason (contract 3): the ranks whose owner attempt stopped capturing, never
/// judged whatever state they read, each with its reason and the step its capture stopped at where the status says
/// it. Placed after `ranks_unknown` and worded as Python's `run_state` places and words it (`evidence.py`), the
/// ranks in its order (by their text), from Dec 2, 2026; until then the server put it first and said only how many
/// ranks. Its keys are as before (`ranks` and `detail`): Python's `reasons` and `steps` are not added here.
fn capture_stopped_reason(entries: &[Value]) -> Option<Value> {
    let mut stopped: Vec<(i64, &Value)> = Vec::new();
    for entry in entries {
        let (Some(rank), Some(stop)) = (
            entry["rank"].as_i64(),
            entry.get("capture_stopped").filter(|stop| !stop.is_null()),
        ) else {
            continue;
        };
        if !stopped.iter().any(|(held, _)| *held == rank) {
            stopped.push((rank, stop));
        }
    }
    if stopped.is_empty() {
        return None;
    }
    stopped.sort_by_key(|(rank, _)| rank.to_string());
    let said: Vec<String> = stopped
        .iter()
        .map(|(rank, stop)| {
            let why = stop["reason"]
                .as_str()
                .filter(|reason| !reason.is_empty())
                .unwrap_or("unknown");
            // `capture_stopped_step_words`: a step the status names, or none before any step; nothing for a status
            // without the key.
            let at = match stop.get("step") {
                Some(Value::Null) => Some("before committing any step".to_string()),
                Some(step) => step.as_i64().map(|step| format!("after committing step {step}")),
                None => None,
            };
            match at {
                Some(at) => format!("rank {rank}: {why}, {at}"),
                None => format!("rank {rank}: {why}"),
            }
        })
        .collect();
    let count = stopped.len();
    Some(json!({
        "state": "unknown", "code": "capture_stopped",
        "ranks": stopped.iter().map(|(rank, _)| *rank).collect::<Vec<_>>(),
        "detail": format!("capture stopped on {count} rank{} while training went on ({}): nothing is judged there since",
            if count == 1 { "" } else { "s" }, said.join(", ")),
    }))
}

/// A status as incidents: Python's `detect_watchdog_incidents`. `job_stalled` when no rank
/// is making progress, `rank_silent` when some are silent, lost or never connected while
/// others go on. These are observations of the stream the server receives; the cause is
/// not known, and a hang is only ever suspected from the stream alone.
/// Where a stopped rank's main thread was, from the stack its process sent: `stuck_at` in
/// `sdk/src/tensorquill/evidence.py`, which is the reference.
fn stuck_at(rank: &Value) -> Option<Value> {
    let stack = rank["stack"].as_object()?;
    let main = stack
        .get("threads")?
        .as_array()?
        .iter()
        .find(|thread| thread["main"] == true)?;
    let frames: Vec<&Value> = main["frames"]
        .as_array()?
        .iter()
        .filter(|frame| frame.is_object() && frame["file"].is_string())
        .collect();
    let brief = |frame: &Value| {
        json!({
            "function": frame["function"].as_str().unwrap_or("?"),
            "file": frame["file"],
            "line": frame["line"],
        })
    };
    let own = |frame: &Value| frame["own"] == true;
    let library = |frame: &Value| {
        let file = frame["file"].as_str().unwrap_or_default();
        file.contains("site-packages")
            || file.contains("dist-packages")
            || file.contains("/lib/python")
            || file.starts_with('<')
    };
    let mut place = brief(frames.first()?);
    place["rank"] = rank["rank"].clone();
    if let Some(caller) = frames.iter().skip(1).find(|frame| !library(frame) && !own(frame)) {
        place["caller"] = brief(caller);
    }
    if let Some(frame) = frames.iter().find(|frame| own(frame)) {
        place["in_tensorquill"] = brief(frame);
    }
    for key in ["unchanged_seconds", "still_seconds"] {
        if stack.get(key).is_some_and(Value::is_number) {
            place[key] = stack[key].clone();
        }
    }
    Some(place)
}

/// The incidents a run's status shows: `job_stalled` or `rank_silent` from its summary, and
/// `duplicate_batches` when the judge's cross-rank object holds one (`ingest/judge_intake.rs`),
/// whatever the summary. The same as Python's `detect_watchdog_incidents`.
pub fn incidents(status: &Value) -> Vec<Value> {
    let mut found = progress_incidents(status);
    if let Some(duplicates) = status["duplicate_batches"].as_object() {
        let mut incident = serde_json::Map::new();
        incident.insert("kind".into(), json!("duplicate_batches"));
        incident.extend(duplicates.clone());
        found.push(Value::Object(incident));
    }
    with_classes(&mut found);
    found
}

/// Whether a rank's entry in a status is a stopped rank: the one rule of every reader here, and of
/// Python's `evidence.rank_is_stopped` (shared cases: `sdk/tests/fixtures/wave_ah/cases.json`).
///
/// `silent`, `lost` and `unresponsive` are stopped. So is a `reconnecting` rank with a severity:
/// the server gives one only to a rank that was already stopped when its stream dropped (wave AH,
/// P1-1). A reconnecting rank with none was healthy at the drop and is not stopped.
pub fn is_stopped(rank: &Value) -> bool {
    match rank["state"].as_str() {
        Some("silent" | "lost" | "unresponsive") => true,
        Some("reconnecting") => matches!(rank["severity"].as_str(), Some("warning" | "critical")),
        _ => false,
    }
}

fn progress_incidents(status: &Value) -> Vec<Value> {
    let summary = status["summary"].as_str().unwrap_or_default();
    if summary != "stalled" && summary != "degraded" {
        return Vec::new();
    }
    let full: &[Value] = status["ranks"].as_array().map_or(&[], Vec::as_slice);
    let places: Vec<Value> = full
        .iter()
        .filter(|rank| is_stopped(rank))
        .filter_map(stuck_at)
        .collect();
    // The stacks stay in the status's `ranks`; an incident carries `stuck_at` instead.
    let without: Vec<Value> = full
        .iter()
        .map(|rank| {
            let mut rank = rank.clone();
            if let Some(fields) = rank.as_object_mut() {
                fields.remove("stack");
            }
            rank
        })
        .collect();
    let ranks: &[Value] = &without;
    let state = |rank: &Value| rank["state"].as_str().unwrap_or_default().to_owned();
    let stopped: Vec<&Value> = ranks.iter().filter(|rank| is_stopped(rank)).collect();
    // A lost rank (its stream dropped and did not come back: a killed or crashed process, or the
    // network) labels the stall when it explains it: every stopped rank is lost, or the whole job
    // stopped, whose connected ranks then wait for the one that is gone. As Python's `_progress_incidents`.
    let lost: Vec<Value> = stopped
        .iter()
        .filter(|rank| state(rank) == "lost")
        .map(|rank| rank["rank"].clone())
        .collect();
    let missing = status["missing_ranks"]
        .as_array()
        .is_some_and(|missing| !missing.is_empty());
    if stopped.is_empty() && !missing {
        // Degraded by a rank whose capture stopped (contract 3): not a progress incident.
        return Vec::new();
    }
    let assessment =
        if !stopped.is_empty() && (lost.len() == stopped.len() || (!lost.is_empty() && summary == "stalled")) {
            "lost_connection"
        } else if !stopped.is_empty() {
            "suspected_hang"
        } else {
            "ranks_never_connected"
        };
    let severity = if stopped.iter().any(|rank| rank["severity"] == "critical") {
        "critical"
    } else {
        "warning"
    };
    let last_steps = |ranks: &mut dyn Iterator<Item = &Value>| -> Vec<i64> {
        ranks.filter_map(|rank| rank["last_step"].as_i64()).collect()
    };
    let newest = last_steps(&mut ranks.iter()).into_iter().max().unwrap_or(0);
    let mut incident = json!({
        "severity": severity,
        "assessment": assessment,
        "written_at_ms": status["written_at_ms"],
        "silent_floor_seconds": status["silent_floor_seconds"],
        "critical_seconds": status["critical_seconds"],
        "world_size": status["world_size"],
        "missing_ranks": status["missing_ranks"],
    });
    if let Some(omitted) = status.get("missing_ranks_omitted") {
        incident["missing_ranks_omitted"] = omitted.clone();
    }
    if !lost.is_empty() {
        incident["lost_ranks"] = json!(lost);
    }
    if !places.is_empty() {
        incident["stuck_at"] = json!(places);
    }
    // A stopped rank whose capture had stopped before it went silent (`STEP_AND_EVIDENCE_CONTRACT.md`,
    // section 3): its entry gains `capture_last_step`, the last step the rank's current attempt
    // stored, or null when it stored none (the entry's `last_step`, which a new attempt clears: a
    // step an earlier attempt stored is not this one's), and the incident keeps its kind and
    // carries the first such rank's (by rank) `capture_stopped`, the status entry's value
    // unchanged, and `capture_last_step`. Python's `_capture_stopped_keys`.
    let capture_last_step = |rank: &Value| {
        if rank["attempt_without_steps"] == true {
            Value::Null
        } else {
            rank["last_step"].clone()
        }
    };
    let capture_stopped = |rank: &Value| is_stopped(rank) && rank.get("capture_stopped").is_some_and(Value::is_object);
    if let Some(rank) = stopped.iter().find(|rank| capture_stopped(rank)) {
        incident["capture_stopped"] = rank["capture_stopped"].clone();
        incident["capture_last_step"] = capture_last_step(rank);
    }
    let with_last_step = |rank: &Value| {
        let mut rank = rank.clone();
        if capture_stopped(&rank) {
            rank["capture_last_step"] = capture_last_step(&rank);
        }
        rank
    };
    if summary == "stalled" {
        incident["kind"] = json!("job_stalled");
        incident["step"] = json!(newest);
        incident["ranks"] = ranks
            .iter()
            .filter(|rank| state(rank) != "finished")
            .map(with_last_step)
            .collect();
    } else {
        incident["kind"] = json!("rank_silent");
        incident["step"] = json!(last_steps(&mut stopped.iter().copied())
            .into_iter()
            .min()
            .unwrap_or(newest));
        incident["ranks"] = stopped.iter().copied().map(with_last_step).collect();
        // The ranks that are not stopped, briefly, as Python's `_progress_incidents` lists them.
        incident["other_ranks"] = ranks
            .iter()
            .filter(|rank| !is_stopped(rank))
            .map(|rank| {
                json!({"rank": rank["rank"], "state": rank["state"], "last_step": rank["last_step"], "attempt": rank["attempt"]})
            })
            .collect::<Vec<_>>()
            .into();
        incident["newest_step"] = json!(newest);
    }
    vec![incident]
}

#[cfg(test)]
mod capture_stopped_tests;
#[cfg(test)]
mod far_window_tests;
#[cfg(test)]
mod missing_rank_lookup_tests;
#[cfg(test)]
mod ranks_unknown_tests;
#[cfg(test)]
mod reconnecting_tests;
#[cfg(test)]
mod test_support;

/// Lane AN-T (SV10 a, the lock rule of `WAVE_AN_CONTRACT.md` section 11): a panic while either of
/// the watchdog's mutexes is held poisons it, and every call after it is still answered. The mutex is
/// poisoned by the test (a thread that holds it panics); no input reaches a panic under it. On the
/// base (`ddcb0a0`), `order` of a rank not held took `pending_orders` with `.lock().unwrap()`, and
/// the `pending_orders` test failed there; the `ranks` test passed and is held so that it stays so.
#[cfg(test)]
mod lane_an_t_tests {
    use super::*;
    use crate::storage::AttemptOrder;

    fn poison<T: Send>(mutex: &Mutex<T>) {
        std::thread::scope(|scope| {
            let holder = scope.spawn(|| {
                let _held = mutex.lock();
                panic!("a panic while the lock was held, from a lane AN-T test");
            });
            assert!(holder.join().is_err(), "the holding thread did not panic");
        });
        assert!(mutex.is_poisoned(), "the mutex was not poisoned");
    }

    /// The calls that take `ranks` and `pending_orders`, for a rank held and a rank not held.
    fn serves(watchdog: &Watchdog) {
        let now = Instant::now();
        let held: Key = ("an_t".to_string(), 0);
        let waiting: Key = ("an_t".to_string(), 1);
        watchdog.load_order(&waiting, AttemptOrder::default(), now);
        assert!(watchdog.order_loaded(&waiting));
        assert_eq!(watchdog.order(&waiting), AttemptOrder::default());
        watchdog.set_order(&waiting, AttemptOrder::default(), now);
        watchdog.stream_opened(&held, now);
        assert!(watchdog.attempt_seen(&held, 1, now));
        watchdog.batch(&held, 1, Some(4), Some(1), now);
        watchdog.stream_ended(&held, true, now);
        assert_eq!(watchdog.shown_attempt(&held), Some(1));
        assert_eq!(watchdog.owner(&held), Some(1));
        assert_eq!(watchdog.rank_keys("an_t"), std::slice::from_ref(&held));
        assert!(watchdog.run_ids().contains("an_t"));
        assert!(watchdog.statuses(now, true).contains_key("an_t"));
        let _ = watchdog.evict("an_t", now);
    }

    #[test]
    fn served_after_a_panic_under_ranks() {
        let watchdog = Watchdog::new(WatchdogConfig::default());
        poison(&watchdog.ranks);
        serves(&watchdog);
    }

    #[test]
    fn served_after_a_panic_under_pending_orders() {
        let watchdog = Watchdog::new(WatchdogConfig::default());
        poison(&watchdog.pending_orders);
        serves(&watchdog);
    }

    #[test]
    fn served_with_nothing_poisoned() {
        serves(&Watchdog::new(WatchdogConfig::default()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::AttemptOrder;

    #[test]
    fn a_stopped_ranks_stack_becomes_stuck_at_the_way_python_reads_it() {
        // The same cases as `test_watchdog.py`: Python's `stuck_at` is the reference.
        let site = "/venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py";
        let frame = |function: &str, file: &str, line: i64| json!({"function": function, "file": file, "line": line});
        let stack = |frames: Vec<Value>| {
            json!({"still_seconds": 140.0, "unchanged_seconds": 95.0, "threads": [
                {"name": "loader", "main": false, "frames": [frame("get", "/job/data.py", 3)]},
                {"name": "MainThread", "main": true, "frames": frames},
            ]})
        };
        let rank = |rank: i64, state: &str, stack: Value| json!({"rank": rank, "state": state, "severity": "warning", "last_step": 9, "stack": stack});
        let status =
            |ranks: Vec<Value>| json!({"summary": "stalled", "ranks": ranks, "missing_ranks": [], "written_at_ms": 7});
        let mut own = frame(
            "replica_spread",
            "/venv/lib/python3.12/site-packages/tensorquill/distributed.py",
            150,
        );
        own["own"] = json!(true);
        let hit = &incidents(&status(vec![
            rank(
                0,
                "silent",
                stack(vec![
                    frame("all_reduce", site, 2940),
                    frame("train_step", "/job/train.py", 88),
                ]),
            ),
            rank(1, "unresponsive", Value::Null),
            rank(
                2,
                "silent",
                stack(vec![
                    frame("all_gather", site, 3100),
                    own,
                    frame("loop", "/job/tensorquill/run.py", 7),
                ]),
            ),
            rank(3, "active", stack(vec![frame("step", "/job/train.py", 1)])),
        ]))[0];
        assert_eq!(
            hit["stuck_at"],
            json!([
                {"rank": 0, "function": "all_reduce", "file": site, "line": 2940, "still_seconds": 140.0, "unchanged_seconds": 95.0,
                 "caller": {"function": "train_step", "file": "/job/train.py", "line": 88}},
                {"rank": 2, "function": "all_gather", "file": site, "line": 3100, "still_seconds": 140.0, "unchanged_seconds": 95.0,
                 "caller": {"function": "loop", "file": "/job/tensorquill/run.py", "line": 7},
                 "in_tensorquill": {"function": "replica_spread", "file": "/venv/lib/python3.12/site-packages/tensorquill/distributed.py", "line": 150}},
            ])
        );
        assert!(hit["ranks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|rank| rank.get("stack").is_none()));
        // A stack that is not one gives no `stuck_at`, and nothing else changes.
        for bad in [
            json!("frames"),
            json!([]),
            json!({}),
            json!({"threads": "x"}),
            json!({"threads": [{"main": true}]}),
            json!({"threads": [{"main": true, "frames": []}]}),
            json!({"threads": [{"main": true, "frames": [{"line": 3}, 7]}]}),
            json!({"threads": [{"main": false, "frames": [{"file": "a.py"}]}]}),
            json!({"threads": [{"main": 1, "frames": [{"file": "a.py"}]}]}),
        ] {
            let hit = &incidents(&status(vec![rank(0, "silent", bad)]))[0];
            assert!(hit.get("stuck_at").is_none(), "{hit}");
        }
        // Names and numbers that are not: `?` for the function, the seconds left out.
        let odd = json!({"still_seconds": true, "unchanged_seconds": "9", "threads": [{"main": true, "frames": [{"file": "a.py", "function": 7}]}]});
        assert_eq!(
            incidents(&status(vec![rank(0, "silent", odd)]))[0]["stuck_at"],
            json!([{"rank": 0, "function": "?", "file": "a.py", "line": null}])
        );
    }

    #[test]
    fn a_lost_rank_labels_the_stall_when_it_explains_it() {
        // The same cases as `test_watchdog.py`'s `test_a_lost_rank_labels_the_stall_when_it_explains_it`.
        let rank = |rank: i64, state: &str, last_step: i64| json!({"rank": rank, "state": state, "severity": "critical", "last_step": last_step});
        let status = |summary: &str, ranks: Vec<Value>| json!({"summary": summary, "ranks": ranks, "missing_ranks": [], "written_at_ms": 7});
        let read = |found: Vec<Value>| {
            (
                found[0]["kind"].clone(),
                found[0]["assessment"].clone(),
                found[0].get("lost_ranks").cloned(),
            )
        };
        // One rank killed and the others blocked in a collective waiting for it: the job stopped,
        // and the lost rank explains it.
        assert_eq!(
            read(incidents(&status(
                "stalled",
                vec![rank(0, "silent", 40), rank(1, "lost", 40), rank(2, "unresponsive", 40)]
            ))),
            (json!("job_stalled"), json!("lost_connection"), Some(json!([1])))
        );
        // Every stopped rank lost, the rest stepping: a lost connection too.
        assert_eq!(
            read(incidents(&status(
                "degraded",
                vec![rank(0, "active", 90), rank(1, "lost", 40)]
            ))),
            (json!("rank_silent"), json!("lost_connection"), Some(json!([1])))
        );
        // A lost rank beside a silent one while another steps: the silent rank does not wait for
        // the lost one, so it is a suspected hang, and the lost rank is still named.
        assert_eq!(
            read(incidents(&status(
                "degraded",
                vec![rank(0, "active", 90), rank(1, "lost", 40), rank(2, "silent", 60)]
            ))),
            (json!("rank_silent"), json!("suspected_hang"), Some(json!([1])))
        );
        // `rank_silent` lists the ranks that are not stopped, briefly, as Python does.
        let silent = incidents(&status("degraded", vec![rank(0, "active", 90), rank(2, "silent", 60)]));
        assert_eq!(
            silent[0]["other_ranks"],
            json!([{"rank": 0, "state": "active", "last_step": 90, "attempt": null}])
        );
        // No lost rank: a suspected hang, with no `lost_ranks`.
        assert_eq!(
            read(incidents(&status("stalled", vec![rank(0, "silent", 40)]))),
            (json!("job_stalled"), json!("suspected_hang"), None)
        );
    }

    #[test]
    fn a_status_is_read_as_incidents_the_way_python_reads_it() {
        let rank = |rank: i64, state: &str, severity: Value, last_step: Value| json!({"rank": rank, "state": state, "severity": severity, "last_step": last_step});
        let status = |summary: &str, ranks: Vec<Value>, missing: Value| {
            json!({"summary": summary, "ranks": ranks, "missing_ranks": missing, "written_at_ms": 7,
                   "silent_floor_seconds": 300.0, "critical_seconds": 900.0, "world_size": 3})
        };
        // Nothing to report while the run is active, finished or the server stopped.
        for summary in ["active", "finished", "server_stopped"] {
            assert!(incidents(&status(
                summary,
                vec![rank(0, "silent", json!("warning"), json!(5))],
                json!([])
            ))
            .is_empty());
        }
        // One rank lost and one silent while a third goes on: the oldest of the stopped steps.
        let found = incidents(&status(
            "degraded",
            vec![
                rank(0, "active", Value::Null, json!(90)),
                rank(1, "lost", json!("critical"), json!(40)),
                rank(2, "silent", json!("warning"), json!(60)),
            ],
            json!([]),
        ));
        assert_eq!(found.len(), 1);
        assert_eq!(
            (
                &found[0]["kind"],
                &found[0]["step"],
                &found[0]["newest_step"],
                &found[0]["assessment"],
                &found[0]["severity"]
            ),
            (
                &json!("rank_silent"),
                &json!(40),
                &json!(90),
                &json!("suspected_hang"),
                &json!("critical")
            )
        );
        assert_eq!(found[0]["ranks"].as_array().unwrap().len(), 2);
        // Every rank stopped: the newest step, and the finished ranks are left out.
        let found = incidents(&status(
            "stalled",
            vec![
                rank(0, "finished", Value::Null, json!(99)),
                rank(1, "lost", json!("warning"), json!(40)),
            ],
            json!([2]),
        ));
        assert_eq!(
            (
                &found[0]["kind"],
                &found[0]["step"],
                &found[0]["assessment"],
                &found[0]["missing_ranks"]
            ),
            (
                &json!("job_stalled"),
                &json!(99),
                &json!("lost_connection"),
                &json!([2])
            )
        );
        assert_eq!(found[0]["ranks"].as_array().unwrap().len(), 1);
        assert!(found[0].get("newest_step").is_none());
        // A rank that never connected and has no step yet.
        let found = incidents(&status(
            "degraded",
            vec![rank(0, "starting", Value::Null, Value::Null)],
            json!([1, 2]),
        ));
        assert_eq!(
            (&found[0]["step"], &found[0]["assessment"], &found[0]["severity"]),
            (&json!(0), &json!("ranks_never_connected"), &json!("warning"))
        );
    }

    fn key(rank: i32) -> Key {
        ("run".to_string(), rank)
    }

    fn at(base: Instant, seconds: u64) -> Instant {
        base + Duration::from_secs(seconds)
    }

    fn summary(dog: &Watchdog, now: Instant) -> String {
        dog.statuses(now, true)["run"]["summary"].as_str().unwrap().to_string()
    }

    fn states(dog: &Watchdog, now: Instant) -> Vec<String> {
        dog.statuses(now, true)["run"]["ranks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["state"].as_str().unwrap().to_string())
            .collect()
    }

    fn config(floor: u64) -> WatchdogConfig {
        WatchdogConfig {
            silent_floor: Duration::from_secs(floor),
            silent_factor: 5.0,
            critical: Duration::from_secs(floor * 3),
            pause_limit: Duration::from_secs(floor * 10),
            start_limit: Duration::from_secs(floor * 10),
            abandon: Duration::from_secs(floor * 100),
        }
    }

    #[test]
    fn a_hung_rank_keeps_its_stream_open_and_goes_silent() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in 0..2 {
            dog.stream_opened(&key(rank), t0);
        }
        for second in [10, 20, 30] {
            for rank in 0..2 {
                dog.batch(&key(rank), 1, Some(second as i64 * 5), Some(2), at(t0, second));
            }
        }
        assert_eq!(summary(&dog, at(t0, 40)), "active");
        // Rank 1 stops; rank 0 goes on.
        for second in [40, 50, 60, 70, 80, 90, 100, 110] {
            dog.batch(&key(0), 1, Some(second as i64 * 5), Some(2), at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 110)), ["active", "silent"]);
        assert_eq!(summary(&dog, at(t0, 110)), "degraded");
    }

    #[test]
    fn when_every_rank_goes_quiet_the_job_is_stalled() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in 0..2 {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 5));
        }
        assert_eq!(summary(&dog, at(t0, 30)), "active");
        assert_eq!(summary(&dog, at(t0, 90)), "stalled");
        let status = &dog.statuses(at(t0, 90), true)["run"];
        assert_eq!(status["ranks"][0]["last_step"], 9);
        assert_eq!(status["ranks"][0]["stream"], "open");
    }

    #[test]
    fn the_threshold_follows_the_rank_s_own_cadence() {
        // Batches 400 s apart (slow steps): 5 x 400 s is the threshold, not the 60 s floor.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for n in 1..=4u64 {
            dog.batch(&key(0), 1, Some(n as i64 * 50), Some(1), at(t0, n * 400));
        }
        assert_eq!(summary(&dog, at(t0, 1600 + 1500)), "active");
        assert_eq!(summary(&dog, at(t0, 1600 + 2100)), "stalled");
    }

    #[test]
    fn resent_rows_are_not_progress() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
        dog.batch(&key(0), 1, None, Some(1), at(t0, 100)); // every row already stored
        assert_eq!(summary(&dog, at(t0, 100)), "stalled");
    }

    #[test]
    fn a_clean_end_is_finished_and_a_dropped_stream_becomes_lost() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in 0..2 {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 1));
        }
        dog.stream_ended(&key(0), true, at(t0, 2));
        dog.stream_ended(&key(1), false, at(t0, 2));
        assert_eq!(states(&dog, at(t0, 10)), ["finished", "reconnecting"]);
        assert_eq!(summary(&dog, at(t0, 10)), "active");
        assert_eq!(states(&dog, at(t0, 100)), ["finished", "lost"]);
        assert_eq!(summary(&dog, at(t0, 100)), "stalled");
        // The sender comes back: the rank is active again.
        dog.stream_opened(&key(1), at(t0, 101));
        dog.batch(&key(1), 1, Some(19), Some(2), at(t0, 102));
        assert_eq!(states(&dog, at(t0, 103)), ["finished", "active"]);
    }

    #[test]
    fn ranks_that_never_connected_are_missing_by_world_size_or_by_gap_after_the_grace_period() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in [0, 1, 3] {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), Some(6), at(t0, 1));
        }
        // Ranks start a moment apart: inside the floor nothing is missing yet.
        let status = &dog.statuses(at(t0, 5), true)["run"];
        assert_eq!(status["missing_ranks"], json!([]));
        assert_eq!(status["summary"], "active");
        for rank in [0, 1, 3] {
            dog.batch(&key(rank), 1, Some(19), Some(6), at(t0, 70));
        }
        let status = &dog.statuses(at(t0, 71), true)["run"];
        assert_eq!(status["missing_ranks"], json!([2, 4, 5])); // world_size 6 names 4 and 5 too
        assert_eq!(status["summary"], "degraded");
        // Without a world size only gaps below the highest rank can be seen.
        let dog = Watchdog::new(config(60));
        for rank in [0, 3] {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), None, at(t0, 1));
            dog.batch(&key(rank), 1, Some(19), None, at(t0, 70));
        }
        assert_eq!(dog.statuses(at(t0, 71), true)["run"]["missing_ranks"], json!([1, 2]));
    }

    #[test]
    fn a_stopped_server_says_so_instead_of_leaving_its_last_verdict() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
        assert_eq!(dog.statuses(at(t0, 2), true)["run"]["summary"], "active");
        let stopped = &dog.statuses(at(t0, 2), false)["run"];
        assert_eq!(stopped["summary"], "server_stopped");
        assert_eq!(stopped["server_running"], false);
    }

    #[test]
    fn a_run_is_finished_only_when_every_rank_and_the_whole_world_finished() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in 0..2 {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), Some(3), at(t0, 1));
            dog.stream_ended(&key(rank), true, at(t0, 2));
        }
        // Rank 2 is not missing yet (inside the grace), and the run has not finished without it
        // (until Nov 19, 2026 this read "finished": RS02).
        let early = dog.statuses(at(t0, 3), true)["run"].clone();
        assert_eq!(
            (&early["summary"], &early["missing_ranks"]),
            (&json!("active"), &json!([]))
        );
        for rank in 0..2 {
            dog.stream_opened(&key(rank), at(t0, 4));
            dog.stream_ended(&key(rank), true, at(t0, 70));
        }
        assert_eq!(summary(&dog, at(t0, 71)), "degraded"); // rank 2 never connected
        let dog = Watchdog::new(config(60));
        for rank in 0..2 {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 1));
            dog.stream_ended(&key(rank), true, at(t0, 2));
        }
        assert_eq!(summary(&dog, at(t0, 3)), "finished");
    }

    fn rank_field(dog: &Watchdog, now: Instant, field: &str) -> Value {
        dog.statuses(now, true)["run"]["ranks"][0][field].clone()
    }

    #[test]
    fn a_declared_pause_with_heartbeats_is_paused_and_is_measured() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
        dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, 2));
        // Evaluation starts; nothing steps for four minutes but the heartbeats go on.
        dog.heartbeat(&key(0), "eval", 15.0, None, None, at(t0, 10));
        for second in (25..250).step_by(15) {
            dog.heartbeat(&key(0), "eval", 15.0, None, None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 250)), ["paused"]);
        assert_eq!(summary(&dog, at(t0, 250)), "active");
        assert_eq!(rank_field(&dog, at(t0, 250), "phase"), "eval");
        assert_eq!(rank_field(&dog, at(t0, 250), "severity"), Value::Null);
        // Training resumes: the pause is on record and sizes a threshold.
        dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, 250));
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 251));
        let status = &dog.statuses(at(t0, 252), true)["run"];
        assert_eq!(status["pauses"]["eval"]["count"], 1);
        assert_eq!(status["pauses"]["eval"]["max_seconds"], 240.0);
        assert_eq!(status["recommended_silent_seconds"], 480.0); // twice the longest pause
        assert_eq!(status["summary"], "active");
    }

    #[test]
    fn a_rank_in_training_with_live_heartbeats_that_stops_stepping_is_silent_then_critical() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60)); // critical after 180 s
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
        for second in (5..400).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, second));
        }
        // The process is alive and says it is training, yet no step: a suspected hang.
        assert_eq!(states(&dog, at(t0, 100)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 100), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 200), "severity"), "critical");
        assert_eq!(summary(&dog, at(t0, 200)), "stalled");
    }

    #[test]
    fn without_a_heartbeat_the_phase_is_unknown_and_a_quiet_rank_is_only_suspect() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
        assert_eq!(states(&dog, at(t0, 100)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 100), "heartbeat_age_seconds"), Value::Null);
    }

    #[test]
    fn heartbeats_that_stop_make_a_quiet_rank_unresponsive() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
        dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, 5));
        // A frozen process: no step and, past three intervals, no heartbeat either.
        assert_eq!(states(&dog, at(t0, 70)), ["unresponsive"]);
        assert_eq!(summary(&dog, at(t0, 70)), "stalled");
        // A heartbeat missing while steps continue is not a problem for the job.
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 71));
        assert_eq!(states(&dog, at(t0, 72)), ["active"]);
    }

    #[test]
    fn before_its_first_step_a_rank_is_starting_for_the_start_limit_then_silent() {
        // No training step yet (compiling, loading data, its first collective): starting for the
        // start limit (600 s here), then a suspected hang, critical 180 s after that.
        let t0 = Instant::now();
        let new = |beats_until: u64| {
            let dog = Watchdog::new(config(60));
            dog.stream_opened(&key(0), t0);
            for second in (5..beats_until).step_by(15) {
                dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
            }
            dog
        };
        let dog = new(2000);
        assert_eq!(states(&dog, at(t0, 590)), ["starting"]);
        assert_eq!(summary(&dog, at(t0, 590)), "active");
        assert_eq!(rank_field(&dog, at(t0, 590), "severity"), Value::Null);
        assert_eq!(states(&dog, at(t0, 610)), ["silent"]);
        assert_eq!(summary(&dog, at(t0, 610)), "stalled");
        assert_eq!(rank_field(&dog, at(t0, 610), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 770), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 790), "severity"), "critical");
        let status = &dog.statuses(at(t0, 790), true)["run"];
        assert_eq!(
            (&status["ranks"][0]["last_step"], &status["ranks"][0]["work"]),
            (&Value::Null, &json!(0))
        );
        assert_eq!(status["start_seconds"], 600.0);
        let stall = &status["incidents"][0];
        assert_eq!(
            (&stall["kind"], &stall["step"], &stall["severity"], &stall["assessment"]),
            (
                &json!("job_stalled"),
                &json!(0),
                &json!("critical"),
                &json!("suspected_hang")
            )
        );
        // The first stored batch ends it, however late.
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 800));
        assert_eq!(states(&dog, at(t0, 801)), ["active"]);
        assert_eq!(rank_field(&dog, at(t0, 801), "severity"), Value::Null);
        // A process that froze during startup is still caught by its heartbeats stopping.
        let dog = new(100);
        assert_eq!(states(&dog, at(t0, 200)), ["unresponsive"]);
        // A rank that sends no heartbeat has no counter: the same limit.
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        assert_eq!(states(&dog, at(t0, 590)), ["starting"]);
        assert_eq!(states(&dog, at(t0, 610)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 610), "heartbeat_age_seconds"), Value::Null);
    }

    #[test]
    fn a_rank_that_steps_and_then_stops_before_its_first_batch_is_silent_then_critical() {
        // 40 steps, then nothing, with `every` at 50: no batch was ever stored. The heartbeats go
        // on and their counter stands at 40.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60)); // critical after 180 s
        dog.stream_opened(&key(0), t0);
        for second in (5..1000).step_by(15) {
            let work = if second < 35 { 0 } else { 40 };
            dog.heartbeat(&key(0), "train", 15.0, Some(work), None, at(t0, second));
        }
        // The counter last moved at 35 s; the threshold is the 60 s floor.
        assert_eq!(states(&dog, at(t0, 90)), ["starting"]);
        assert_eq!(rank_field(&dog, at(t0, 90), "severity"), Value::Null);
        assert_eq!(states(&dog, at(t0, 100)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 100), "severity"), "warning");
        assert_eq!(summary(&dog, at(t0, 100)), "stalled");
        assert_eq!(rank_field(&dog, at(t0, 210), "severity"), "warning"); // 175 s still
        assert_eq!(rank_field(&dog, at(t0, 220), "severity"), "critical"); // 185 s
        let status = &dog.statuses(at(t0, 220), true)["run"];
        assert_eq!(
            (&status["ranks"][0]["last_step"], &status["ranks"][0]["work"]),
            (&Value::Null, &json!(40))
        );
        assert_eq!(status["incidents"][0]["kind"], "job_stalled");
        // It was not the start limit that caught it (600 s here).
        assert!(dog.statuses(at(t0, 220), true)["run"]["restart"][0]["stepped"] == true);
    }

    #[test]
    fn a_first_report_above_zero_is_a_rank_that_has_stepped() {
        // The steps were taken before the first heartbeat arrived.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for second in (5..400).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(40), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 60)), ["starting"]);
        assert_eq!(states(&dog, at(t0, 70)), ["silent"]);
    }

    #[test]
    fn a_floor_shorter_than_the_heartbeats_does_not_call_a_stepping_rank_silent_between_them() {
        // The server sees the counter once a beat (15 s here): with a floor of 2 s the threshold
        // is three beats, or a healthy rank would be silent between any two.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(2));
        dog.stream_opened(&key(0), t0);
        for second in (1..200).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(second as i64 / 2), None, at(t0, second));
            assert_eq!(states(&dog, at(t0, second + 14)), ["starting"], "at {second} s");
        }
        assert_eq!(states(&dog, at(t0, 196 + 44)), ["starting"]);
    }

    #[test]
    fn a_slow_first_batch_is_not_a_stop_while_the_counter_moves() {
        let t0 = Instant::now();
        // A step every 30 s: 50 of them take 1,500 s, far past the start limit (600 s) and the
        // critical time (180 s), and nothing is said.
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for second in (5..1500).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(second as i64 / 30), None, at(t0, second));
            assert_eq!(states(&dog, at(t0, second + 14)), ["starting"], "at {second} s");
        }
        assert_eq!(summary(&dog, at(t0, 1500)), "active");
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1500));
        assert_eq!(states(&dog, at(t0, 1501)), ["active"]);
        // A step every 400 s, slower than the floor: the time to the first step sets the threshold
        // (5 x 410 s as the server saw it), so the waits between steps are not stops.
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for second in (5..3000).step_by(15) {
            dog.heartbeat(
                &key(0),
                "train",
                15.0,
                Some((second as i64 / 400).min(3)),
                None,
                at(t0, second),
            );
            assert_eq!(states(&dog, at(t0, second + 14)), ["starting"], "at {second} s");
        }
        // It stopped at step 3, seen at 1,205 s: silent 5 x 400 s later, critical after three of those.
        for second in (3005..9000).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(3), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 1205 + 1900)), ["starting"]);
        assert_eq!(states(&dog, at(t0, 1205 + 2100)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 1205 + 5900), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 1205 + 6100), "severity"), "critical");
    }

    #[test]
    fn a_slow_first_step_is_warned_of_and_not_called_critical_early() {
        // 700 s to the first step (a long compilation), with a start limit of 600 s: a warning from
        // 600 s that the first step ends. Critical would have come at 780 s.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        let mut said = Vec::new();
        for second in (5..1000).step_by(15) {
            let work = if second < 700 {
                0
            } else {
                (second as i64 - 700) / 15 + 1
            };
            dog.heartbeat(&key(0), "train", 15.0, Some(work), None, at(t0, second));
            let severity = rank_field(&dog, at(t0, second + 10), "severity");
            if said.last() != Some(&severity) {
                said.push(severity);
            }
        }
        assert_eq!(said, [Value::Null, json!("warning"), Value::Null]);
        assert_eq!(states(&dog, at(t0, 999)), ["starting"]);
    }

    #[test]
    fn work_in_another_phase_before_the_first_step_is_a_sign_of_work_and_not_a_step() {
        // Lightning's sanity validation: ticks in `eval` for 1,000 s, then `train` and a first step
        // that takes long. The ticks keep it starting; the limit counts from the last of them.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60)); // start limit 600 s
        dog.stream_opened(&key(0), t0);
        for second in (5..1000).step_by(15) {
            dog.heartbeat(&key(0), "eval", 15.0, Some(second as i64), None, at(t0, second));
            assert_eq!(states(&dog, at(t0, second + 14)), ["starting"]);
        }
        for second in (1000..2000).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(990), None, at(t0, second));
        }
        assert_eq!(dog.statuses(at(t0, 1500), true)["run"]["restart"][0]["stepped"], false);
        assert_eq!(states(&dog, at(t0, 1590)), ["starting"]); // 600 s from the change of phase at 1,000 s
        assert_eq!(states(&dog, at(t0, 1610)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 1610), "severity"), "warning");
    }

    #[test]
    fn a_declared_pause_before_the_first_batch_is_a_pause() {
        // 30 steps, then an evaluation that does not tick: paused up to the pause limit, as later on.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60)); // pause limit 600 s
        dog.stream_opened(&key(0), t0);
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 5));
        dog.heartbeat(&key(0), "train", 15.0, Some(30), None, at(t0, 20));
        for second in (30..900).step_by(15) {
            dog.heartbeat(&key(0), "eval", 15.0, Some(30), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 60)), ["starting"]);
        assert_eq!(states(&dog, at(t0, 300)), ["paused"]);
        assert_eq!(rank_field(&dog, at(t0, 300), "severity"), Value::Null);
        assert_eq!(states(&dog, at(t0, 700)), ["silent"]);
    }

    #[test]
    fn a_rank_that_had_not_stored_a_batch_gets_a_fresh_window_at_a_restart() {
        // config(60): floor 60 s, critical 180 s, start limit 600 s.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for second in (5..200).step_by(15) {
            let work = if second < 35 { 0 } else { 40 };
            dog.heartbeat(&key(0), "train", 15.0, Some(work), None, at(t0, second));
        }
        let before = dog.statuses(at(t0, 80), true)["run"].clone();
        assert_eq!(before["ranks"][0]["state"], "starting");
        assert_eq!(before["restart"][0]["step_seconds"], json!([0.875])); // 35 s over 40 steps
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        fresh.stream_opened(&key(0), now);
        for second in (1..400).step_by(15) {
            fresh.heartbeat(&key(0), "train", 15.0, Some(40), None, at(now, second));
        }
        // It has stepped (the counter rose in training), so its window is its own threshold (60 s)
        // from the restart, not what was left of it when the server stopped (15 s).
        assert_eq!(states(&fresh, at(now, 10)), ["starting"]);
        assert_eq!(states(&fresh, at(now, 55)), ["starting"]);
        assert_eq!(states(&fresh, at(now, 65)), ["silent"]);
        assert_eq!(rank_field(&fresh, at(now, 170), "severity"), "warning");
        assert_eq!(rank_field(&fresh, at(now, 190), "severity"), "critical");
        // A status written before these were kept is still taken up, as a rank that has not
        // stepped: the start limit from the restart.
        let mut older = before.clone();
        for field in ["stepped", "step_seconds"] {
            older["restart"][0].as_object_mut().unwrap().remove(field);
        }
        let fresh = restarted(&older, 60, now);
        fresh.stream_opened(&key(0), now);
        for second in (1..700).step_by(15) {
            fresh.heartbeat(&key(0), "train", 15.0, Some(40), None, at(now, second));
        }
        assert_eq!(states(&fresh, at(now, 20)), ["starting"]);
        assert_eq!(states(&fresh, at(now, 590)), ["starting"]);
        assert_eq!(states(&fresh, at(now, 610)), ["silent"]);
        // Silent at warning when the server stopped, 85 s after the counter last moved (critical
        // was due at 180 s, 95 s later). The first file of the new server has no stopped rank, and
        // the warning's clock starts again: silent 60 s after the restart, critical 180 s after.
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for second in (5..180).step_by(15) {
            let work = if second < 95 { 0 } else { 40 };
            dog.heartbeat(&key(0), "train", 15.0, Some(work), None, at(t0, second));
        }
        let before = dog.statuses(at(t0, 180), true)["run"].clone();
        assert_eq!(
            (&before["ranks"][0]["state"], &before["ranks"][0]["severity"]),
            (&json!("silent"), &json!("warning"))
        );
        let fresh = restarted(&before, 60, now);
        assert_eq!(states(&fresh, at(now, 1)), ["reconnecting"]);
        assert_eq!(rank_field(&fresh, at(now, 1), "severity"), Value::Null);
        assert!(fresh.statuses(at(now, 1), true)["run"]["incidents"]
            .as_array()
            .unwrap()
            .is_empty());
        fresh.stream_opened(&key(0), at(now, 55));
        for second in (56..400).step_by(15) {
            fresh.heartbeat(&key(0), "train", 15.0, Some(40), None, at(now, second));
        }
        assert_eq!(states(&fresh, at(now, 58)), ["starting"]);
        assert_eq!(states(&fresh, at(now, 65)), ["silent"]);
        assert_eq!(rank_field(&fresh, at(now, 170), "severity"), "warning");
        assert_eq!(rank_field(&fresh, at(now, 190), "severity"), "critical");
        // A rank that never stepped: a warning from the start limit (600 s), critical at 780 s,
        // and a restart at 650 s. It gets the start limit again from the restart, whether its
        // sender comes back (silent at 600 s) or not (lost at 600 s), and is critical 180 s later.
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for second in (5..650).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
        }
        let before = dog.statuses(at(t0, 650), true)["run"].clone();
        assert_eq!(
            (&before["ranks"][0]["state"], &before["ranks"][0]["severity"]),
            (&json!("silent"), &json!("warning"))
        );
        let away = restarted(&before, 60, now);
        let back = restarted(&before, 60, now);
        back.stream_opened(&key(0), at(now, 55));
        for second in (56..900).step_by(15) {
            back.heartbeat(&key(0), "train", 15.0, Some(0), None, at(now, second));
        }
        for (dog, after) in [(&away, "lost"), (&back, "silent")] {
            assert_eq!(rank_field(dog, at(now, 1), "severity"), Value::Null);
            assert_eq!(
                states(dog, at(now, 590)),
                [if after == "lost" { "reconnecting" } else { "starting" }]
            );
            assert_eq!(states(dog, at(now, 610)), [after]);
            assert_eq!(rank_field(dog, at(now, 610), "severity"), "warning");
            assert_eq!(rank_field(dog, at(now, 770), "severity"), "warning");
            assert_eq!(rank_field(dog, at(now, 790), "severity"), "critical");
        }
    }

    #[test]
    fn the_cost_of_the_fresh_window_with_the_default_timings() {
        // The defaults: floor 300 s, critical 900 s, start limit 1,800 s. A rank hung for 800 s
        // (a warning, 100 s short of critical) when the server restarts: its sender comes back at
        // once and nothing more arrives. Critical 900 s after the restart instead of 100 s: called
        // 800 s later, the time it had already been quiet.
        let defaults = WatchdogConfig::default();
        let t0 = Instant::now();
        let dog = Watchdog::new(defaults);
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 10));
        for second in (15..810).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(50), None, at(t0, second));
        }
        let before = dog.statuses(at(t0, 810), true)["run"].clone();
        assert_eq!(
            (&before["ranks"][0]["state"], &before["ranks"][0]["severity"]),
            (&json!("silent"), &json!("warning"))
        );
        let now = Instant::now();
        let fresh = Watchdog::new(defaults);
        assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
        fresh.stream_opened(&key(0), at(now, 1));
        for second in (2..1000).step_by(15) {
            fresh.heartbeat(&key(0), "train", 15.0, Some(50), None, at(now, second));
        }
        assert_eq!(states(&fresh, at(now, 100)), ["active"]); // critical here before the change
        assert_eq!(states(&fresh, at(now, 299)), ["active"]);
        assert_eq!(states(&fresh, at(now, 301)), ["silent"]);
        assert_eq!(rank_field(&fresh, at(now, 899), "severity"), "warning");
        assert_eq!(rank_field(&fresh, at(now, 901), "severity"), "critical");
        // What the status shows is kept: 800 s since its last progress at the restart.
        assert_eq!(
            fresh.statuses(now, true)["run"]["ranks"][0]["seconds_since_progress"],
            800.0
        );
        // A job killed 800 s before the restart (lost, a warning): lost again 300 s after it and
        // critical 900 s after, where it was due 100 s after; 800 s later too.
        let dog = Watchdog::new(defaults);
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 10));
        dog.stream_ended(&key(0), false, at(t0, 10));
        let before = dog.statuses(at(t0, 810), true)["run"].clone();
        assert_eq!(
            (&before["ranks"][0]["state"], &before["ranks"][0]["severity"]),
            (&json!("lost"), &json!("warning"))
        );
        let fresh = Watchdog::new(defaults);
        assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
        assert_eq!(states(&fresh, at(now, 299)), ["reconnecting"]);
        assert_eq!(states(&fresh, at(now, 301)), ["lost"]);
        assert_eq!(rank_field(&fresh, at(now, 899), "severity"), "warning");
        assert_eq!(rank_field(&fresh, at(now, 901), "severity"), "critical");
        // A rank that never stepped: 1,800 s from the restart, then critical 900 s after that.
        let dog = Watchdog::new(defaults);
        dog.stream_opened(&key(0), t0);
        let before = dog.statuses(at(t0, 100), true)["run"].clone();
        let fresh = Watchdog::new(defaults);
        assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
        assert_eq!(states(&fresh, at(now, 1799)), ["reconnecting"]);
        assert_eq!(states(&fresh, at(now, 1801)), ["lost"]);
        assert_eq!(rank_field(&fresh, at(now, 2699), "severity"), "warning");
        assert_eq!(rank_field(&fresh, at(now, 2701), "severity"), "critical");
    }

    /// What a rank remembers of its refusals is bounded (from the review of Dec 6, 2026: 50 batches each naming another
    /// source left 50 entries in memory, in watchdog.json's restart carry and in the let-go copy): at most
    /// `REFUSALS_KEPT` places by column and source. A refusal of a column and source not among them, past the bound, is
    /// counted and not remembered, so the same bytes refused again are counted again: past the bound the count can be
    /// over, never under. The carry stays small at the bound, and a restart and a letting go keep the same places.
    #[test]
    fn a_rank_remembers_at_most_refusals_kept_places_and_counts_every_refusal_past_them() {
        let t0 = Instant::now();
        let dog = Watchdog::new(WatchdogConfig::default());
        dog.stream_opened(&key(0), t0);
        let source = |n: usize| format!("{n:064x}");
        for n in 0..50 {
            assert!(dog.refused(&key(0), "step", &source(n), [i64::MAX, i64::from(i32::MAX)], t0));
        }
        // Remembered: the same bytes again are not counted. Past the bound: counted again.
        assert!(!dog.refused(&key(0), "step", &source(0), [0, 0], t0));
        assert!(dog.refused(&key(0), "step", &source(49), [0, 0], t0));
        // Another column of a remembered source is a new place, past the bound: counted, not remembered.
        assert!(dog.refused(&key(0), "attempt", &source(0), [0, 0], t0));
        assert!(dog.refused(&key(0), "attempt", &source(0), [0, 0], t0));
        let status = dog.statuses(t0, true)["run"].clone();
        assert_eq!(status["ranks"][0]["refused_batches"], 53);
        let carried = &status["restart"][0]["refused_at"];
        let kept: usize = carried
            .as_object()
            .unwrap()
            .values()
            .map(|sources| sources.as_object().unwrap().len())
            .sum();
        assert_eq!(kept, REFUSALS_KEPT, "{carried}");
        let bytes = carried.to_string().len();
        assert!(bytes <= REFUSALS_KEPT * 110, "the carry's refused_at is {bytes} bytes");
        let fresh = Watchdog::new(WatchdogConfig::default());
        assert_eq!(fresh.restore("run", &as_file(&status), t0), Ok(true));
        assert!(!fresh.refused(&key(0), "step", &source(0), [0, 0], t0));
        assert!(fresh.refused(&key(0), "step", &source(49), [0, 0], t0));
        let mut settled = status;
        settled["summary"] = json!("finished");
        let ranks = let_go_ranks(&settled).unwrap();
        assert!(ranks[&0].refused_before("step", &source(0), [0, 0]));
        assert!(!ranks[&0].refused_before("step", &source(49), [0, 0]));
    }

    /// A refused batch is counted by where it begins in its source (Dec 6, 2026): one that begins at or before the
    /// furthest one the rank refused of that source is those bytes sent again and is not counted, also after a
    /// restart, and a rank of a settled run let go of remembers it (`LetGo::refused_before`). Until then only the
    /// rank's last refusal was kept, by its column and end: two refused batches sent again in turn were both counted.
    #[test]
    fn a_refused_batch_is_counted_by_where_it_begins_also_after_a_restart() {
        let t0 = Instant::now();
        let dog = Watchdog::new(WatchdogConfig::default());
        dog.stream_opened(&key(0), t0);
        let refused = |dog: &Watchdog, source: &str, at: [i64; 2]| dog.refused(&key(0), "step", source, at, t0);
        assert!(refused(&dog, "a", [100, 0])); // a gzip span's batch, from its first member's first line
        assert!(refused(&dog, "a", [200, 3])); // a line of a later member, put alone
        assert!(!refused(&dog, "a", [100, 0])); // the span's batch read again
        assert!(!refused(&dog, "a", [200, 3])); // and its line
        assert!(!refused(&dog, "a", [200, 1]));
        assert!(refused(&dog, "a", [200, 4]));
        assert!(refused(&dog, "b", [0, 0])); // another source
        assert!(dog.refused(&key(0), "attempt", "a", [100, 0], t0)); // another column at a place counted for step
        let before = dog.statuses(t0, true)["run"].clone();
        assert_eq!(before["ranks"][0]["refused_batches"], 5);
        let fresh = Watchdog::new(WatchdogConfig::default());
        assert_eq!(fresh.restore("run", &as_file(&before), t0), Ok(true));
        assert!(!refused(&fresh, "a", [200, 4]));
        assert!(!refused(&fresh, "b", [0, 0]));
        assert!(refused(&fresh, "a", [300, 0]));
        let mut settled = before;
        settled["summary"] = json!("finished");
        let ranks = let_go_ranks(&settled).unwrap();
        assert!(ranks[&0].refused_before("step", "a", [200, 4]));
        assert!(!ranks[&0].refused_before("step", "a", [200, 5]));
        assert!(!ranks[&0].refused_before("step", "c", [0, 0]));
        assert!(ranks[&0].refused_before("attempt", "a", [100, 0]));
        assert!(!ranks[&0].refused_before("source_lines", "a", [0, 0]));
    }

    #[test]
    fn a_job_started_again_by_a_sender_without_attempts_reads_stalled_until_it_stores_a_batch() {
        // A sender from before Nov 17, 2026 names no attempt in its heartbeats: the server learns a
        // new attempt only from its first stored batch. Until then a rank whose new process has
        // connected is judged from the old attempt's last batch, so it reads silent and critical at
        // once. The trigger does not fire for it: the status's `attempt` and `last_step` are still
        // the old attempt's, the stall episode that already fired.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60)); // critical after 180 s
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
        dog.stream_ended(&key(0), false, at(t0, 6)); // killed
        assert_eq!(rank_field(&dog, at(t0, 300), "severity"), "critical");
        // Started again: a new process connects and beats, and has stored nothing yet.
        dog.stream_opened(&key(0), at(t0, 400));
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 401));
        assert_eq!(states(&dog, at(t0, 402)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 402), "severity"), "critical");
        assert_eq!(rank_field(&dog, at(t0, 402), "attempt"), 1);
        // Its first batch, of attempt 2 and below the old highest step: active, attempt 2, and its
        // step (until Nov 18, 2026 the status kept the old attempt's 99).
        dog.batch(&key(0), 2, Some(29), Some(1), at(t0, 450));
        assert_eq!(states(&dog, at(t0, 451)), ["active"]);
        assert_eq!(rank_field(&dog, at(t0, 451), "attempt"), 2);
        assert_eq!(rank_field(&dog, at(t0, 451), "last_step"), 29);
    }

    #[test]
    fn a_new_attempt_seen_in_its_heartbeats_gets_a_start_window_of_its_own() {
        // config(60): floor 60 s, critical 180 s, start limit 600 s.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 1));
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
        dog.stream_ended(&key(0), false, at(t0, 6)); // killed
        assert_eq!(rank_field(&dog, at(t0, 300), "severity"), "critical");
        // Started again: the new process's first beat comes before its stream is open.
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 400)));
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 400));
        let status = &dog.statuses(at(t0, 401), true)["run"];
        assert_eq!(
            (
                &status["ranks"][0]["attempt"],
                &status["ranks"][0]["attempt_without_steps"]
            ),
            (&json!(2), &json!(true))
        );
        assert_eq!(status["ranks"][0]["state"], "reconnecting");
        // No step of its own yet: the earlier attempt's 99 is not shown as this one's (contract 1,
        // decided Nov 19, 2026; until then `last_step` stayed 99).
        assert_eq!(status["ranks"][0]["last_step"], json!(null));
        assert!(status["incidents"].as_array().unwrap().is_empty());
        // Its stream opens; it beats and takes no step: starting for the start limit from its first
        // beat, a warning after it, critical 180 s later.
        dog.stream_opened(&key(0), at(t0, 402));
        for second in (415..1500).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 403)), ["starting"]);
        assert_eq!(states(&dog, at(t0, 999)), ["starting"]);
        assert_eq!(states(&dog, at(t0, 1001)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 1001), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 1179), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 1181), "severity"), "critical");
        // A reconnect of the same attempt, and a beat of the earlier attempt's process still alive,
        // change nothing; the earlier attempt's rows sent late are kept and are not its progress.
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 1182)));
        assert!(!dog.attempt_seen(&key(0), 1, at(t0, 1183)));
        dog.batch(&key(0), 1, Some(120), Some(1), at(t0, 1184));
        let status = &dog.statuses(at(t0, 1185), true)["run"];
        assert_eq!(
            (
                &status["ranks"][0]["attempt"],
                &status["ranks"][0]["attempt_without_steps"],
                &status["ranks"][0]["last_step"]
            ),
            // The late rows do not raise `last_step` either (contract 1; until Nov 19, 2026 it read 120).
            (&json!(2), &json!(true), &json!(null))
        );
        assert_eq!(status["ranks"][0]["severity"], "critical");
        // Its first batch, below the old highest step: active, and judged by its batches from now;
        // its step is the rank's from here on, below the late rows' 120.
        dog.batch(&key(0), 2, Some(29), Some(1), at(t0, 1200));
        let status = &dog.statuses(at(t0, 1201), true)["run"];
        assert_eq!(status["ranks"][0]["state"], "active");
        assert!(status["ranks"][0].get("attempt_without_steps").is_none());
        assert_eq!(status["ranks"][0]["last_step"], 29);
        // Its first gap is from its first beat (800 s), not from the earlier attempt's last batch.
        assert_eq!(status["restart"][0]["gaps_seconds"], json!([5.0, 800.0]));
        dog.batch(&key(0), 2, Some(59), Some(1), at(t0, 1230));
        assert_eq!(rank_field(&dog, at(t0, 1231), "last_step"), 59);
    }

    /// RS08's open part. Before a new attempt's first row, `seconds_since_progress` counts from when
    /// the attempt took the rank (its first beat), as its verdicts do, not from the earlier attempt's
    /// last batch: the earlier attempt's progress is not the owner's (contract 1). It is kept over a
    /// restart, as the other clocks the status shows are, and the first batch ends it. Until
    /// Nov 19, 2026 it read 396 s one second after the claim here, and a silent new attempt's
    /// incident said none of its ranks had sent a step for the whole downtime.
    #[test]
    fn a_new_attempts_time_since_progress_counts_from_when_it_took_the_rank() {
        // config(60): floor 60 s, critical 180 s, start limit 600 s.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 1));
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
        dog.stream_ended(&key(0), false, at(t0, 6)); // killed
        assert_eq!(rank_field(&dog, at(t0, 300), "seconds_since_progress"), json!(295.0));
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 400)));
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 400));
        assert_eq!(rank_field(&dog, at(t0, 401), "seconds_since_progress"), json!(1.0));
        dog.stream_opened(&key(0), at(t0, 402));
        for second in (415..1100).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
        }
        // Silent after its start limit: quiet for as long as its time since progress says.
        let entry = &dog.statuses(at(t0, 1001), true)["run"]["ranks"][0];
        assert_eq!(
            (&entry["state"], &entry["seconds_since_progress"]),
            (&json!("silent"), &json!(601.0))
        );
        // Kept over a restart.
        let before = as_file(&dog.statuses(at(t0, 1001), true)["run"]);
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        assert_eq!(rank_field(&fresh, at(now, 10), "seconds_since_progress"), json!(611.0));
        // Its first batch ends it.
        dog.batch(&key(0), 2, Some(29), Some(1), at(t0, 1200));
        assert_eq!(rank_field(&dog, at(t0, 1203), "seconds_since_progress"), json!(3.0));
    }

    #[test]
    fn last_step_is_the_newest_attempts_once_it_stores_rows_and_stall_timing_is_unchanged() {
        // config(60): floor 60 s, critical 180 s. Attempt 1 reaches step 119; attempt 2 resumes
        // from the checkpoint at step 100, with no attempt in its heartbeats (an older sender).
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for (second, step) in [(10, 39), (20, 79), (30, 119)] {
            dog.batch(&key(0), 1, Some(step), Some(1), at(t0, second));
        }
        dog.batch(&key(0), 2, Some(109), Some(1), at(t0, 40));
        let status = &dog.statuses(at(t0, 41), true)["run"];
        assert_eq!(
            (&status["ranks"][0]["attempt"], &status["ranks"][0]["last_step"]),
            (&json!(2), &json!(109))
        );
        // The same gaps, states and severities as before last_step followed the attempt: a batch
        // is progress whatever its step, and the clocks are those of the batches.
        assert_eq!(status["restart"][0]["gaps_seconds"], json!([10.0, 10.0, 10.0, 10.0]));
        assert_eq!(states(&dog, at(t0, 99)), ["active"]);
        assert_eq!(states(&dog, at(t0, 101)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 219), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 221), "severity"), "critical");
        // A resend of rows already stored (no step kept) changes nothing.
        dog.batch(&key(0), 2, None, Some(1), at(t0, 230));
        assert_eq!(rank_field(&dog, at(t0, 231), "last_step"), 109);
        // A late row of the earlier attempt, once the newer one owns the rank, is not progress,
        // whatever its number (contract 1, decided Nov 19, 2026; until then a lower attempt with
        // rows stored after the newer one's took the rank back: RS05).
        dog.batch(&key(0), 1, Some(5), Some(1), at(t0, 240));
        assert_eq!(
            (
                rank_field(&dog, at(t0, 241), "attempt"),
                rank_field(&dog, at(t0, 241), "last_step")
            ),
            (json!(2), json!(109))
        );
        assert_eq!(states(&dog, at(t0, 241)), ["silent"]);
    }

    #[test]
    fn a_new_attempt_seen_while_its_stream_is_open_and_then_killed_is_lost_after_the_floor() {
        // The stream opened before the beat that names the attempt; the new process is killed 30 s
        // later, before its first batch. It is lost after the floor from the drop, not held as
        // reconnecting for the start window.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
        dog.stream_ended(&key(0), false, at(t0, 6));
        dog.stream_opened(&key(0), at(t0, 400));
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 401)));
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 401));
        assert_eq!(states(&dog, at(t0, 402)), ["starting"]);
        dog.stream_ended(&key(0), false, at(t0, 431));
        assert_eq!(states(&dog, at(t0, 431 + 59)), ["reconnecting"]);
        assert_eq!(states(&dog, at(t0, 431 + 61)), ["lost"]);
        assert_eq!(rank_field(&dog, at(t0, 431 + 61), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 431 + 181), "severity"), "critical");
    }

    #[test]
    fn a_restart_with_a_lower_attempt_number_is_watched_as_before() {
        // A job restarted on a host whose clock is behind: its attempt sorts below the stored one.
        // It is not seen as a new attempt before it stores a step, and its beats and batches are
        // taken as those of a sender that names no attempt: it is active as it steps.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1_000, Some(99), Some(1), at(t0, 5));
        dog.stream_ended(&key(0), false, at(t0, 6));
        dog.stream_opened(&key(0), at(t0, 400));
        for (n, second) in (400..700).step_by(15).enumerate() {
            assert!(dog.attempt_seen(&key(0), 900, at(t0, second)));
            dog.heartbeat(&key(0), "train", 15.0, Some(n as i64 * 10), None, at(t0, second));
            dog.batch(&key(0), 900, Some(n as i64 * 10), Some(1), at(t0, second));
        }
        let status = &dog.statuses(at(t0, 700), true)["run"];
        assert_eq!(status["ranks"][0]["state"], "active");
        assert_eq!(status["ranks"][0]["attempt"], 900);
        assert!(status["incidents"].as_array().unwrap().is_empty());
    }

    #[test]
    fn a_new_attempt_without_steps_keeps_its_window_over_a_server_restart() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 100)));
        for second in (100..400).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
        }
        let before = dog.statuses(at(t0, 400), true)["run"].clone();
        assert_eq!(before["restart"][0]["attempt_without_steps"], true);
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        assert_eq!(rank_field(&fresh, now, "attempt_without_steps"), true);
        // The same process reconnects: not a new attempt, and the start limit from the restart.
        fresh.stream_opened(&key(0), now);
        assert!(fresh.attempt_seen(&key(0), 2, at(now, 1)));
        for second in (1..700).step_by(15) {
            fresh.heartbeat(&key(0), "train", 15.0, Some(0), None, at(now, second));
        }
        assert_eq!(states(&fresh, at(now, 590)), ["starting"]);
        assert_eq!(states(&fresh, at(now, 610)), ["silent"]);
        // A status written before the field was kept restores as an attempt that has stored steps.
        let mut older = before.clone();
        older["restart"][0]
            .as_object_mut()
            .unwrap()
            .remove("attempt_without_steps");
        let fresh = restarted(&older, 60, now);
        assert_eq!(rank_field(&fresh, now, "attempt_without_steps"), Value::Null);
    }

    #[test]
    fn a_new_attempt_that_hangs_before_its_first_step_is_critical_2700_s_after_its_first_beat_by_default() {
        let defaults = WatchdogConfig::default();
        let t0 = Instant::now();
        let dog = Watchdog::new(defaults);
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
        dog.stream_ended(&key(0), false, at(t0, 6));
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 4000)));
        dog.stream_opened(&key(0), at(t0, 4001));
        for second in (4000..7000).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 4000 + 1799)), ["starting"]);
        assert_eq!(rank_field(&dog, at(t0, 4000 + 1801), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 4000 + 2699), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 4000 + 2701), "severity"), "critical");
    }

    #[test]
    fn a_rank_whose_heartbeats_had_stopped_stays_unresponsive_after_its_window() {
        // A frozen process cannot reconnect: after its window it is not called a lost connection.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
        dog.heartbeat(&key(0), "train", 15.0, Some(10), None, at(t0, 5));
        assert_eq!(states(&dog, at(t0, 200)), ["unresponsive"]);
        let before = dog.statuses(at(t0, 200), true)["run"].clone();
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        assert_eq!(states(&fresh, at(now, 59)), ["reconnecting"]);
        assert_eq!(states(&fresh, at(now, 61)), ["unresponsive"]);
        let status = &fresh.statuses(at(now, 200), true)["run"];
        assert_eq!(status["incidents"][0]["assessment"], "suspected_hang");
        assert_eq!(status["ranks"][0]["severity"], "critical"); // 180 s after the restart
    }

    #[test]
    fn the_time_to_the_first_batch_sets_the_cadence_and_the_critical_point_scales() {
        // 400 s to the first batch: the rank is slow, so its threshold is 5 x 400 = 2000 s and its
        // critical point 3 x that, not the configured 180 s.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 400));
        assert_eq!(states(&dog, at(t0, 400 + 1500)), ["active"]);
        assert_eq!(states(&dog, at(t0, 400 + 2100)), ["silent"]);
        assert_eq!(rank_field(&dog, at(t0, 400 + 2100), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 400 + 6100), "severity"), "critical");
    }

    #[test]
    fn a_pause_is_bounded_unless_its_work_counter_moves() {
        let t0 = Instant::now();
        let new = || {
            let dog = Watchdog::new(config(60)); // pause limit 600 s
            dog.stream_opened(&key(0), t0);
            dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
            dog
        };
        // No work reported, or no sign of it: paused up to the limit, then a suspected hang.
        let dog = new();
        for second in (10..900).step_by(15) {
            dog.heartbeat(&key(0), "eval", 15.0, Some(7), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 300)), ["paused"]);
        assert_eq!(states(&dog, at(t0, 500)), ["paused"]);
        assert_eq!(states(&dog, at(t0, 800)), ["silent"]);
        // Work that keeps moving (an evaluation batch per beat) is not limited.
        let dog = new();
        for (n, second) in (10..5000).step_by(15).enumerate() {
            dog.heartbeat(&key(0), "eval", 15.0, Some(7 + n as i64), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 4900)), ["paused"]);
        // Work that moved and then stopped is a stuck evaluation, whatever the limit.
        let dog = new();
        for (n, second) in (10..400).step_by(15).enumerate() {
            let work = if second < 100 { 7 + n as i64 } else { 12 };
            dog.heartbeat(&key(0), "eval", 15.0, Some(work), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 399)), ["silent"]);
    }

    /// The status as a file holds it: written as JSON and read back.
    fn as_file(status: &Value) -> Value {
        serde_json::from_slice(&serde_json::to_vec_pretty(status).unwrap()).unwrap()
    }

    #[test]
    fn a_stalled_ranks_stack_is_kept_until_it_works_again_and_over_a_restart() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
        dog.heartbeat(&key(0), "train", 15.0, Some(10), None, at(t0, 5));
        assert_eq!(rank_field(&dog, at(t0, 6), "stack"), Value::Null);
        let stack = json!({"still_seconds": 61.0, "unchanged_seconds": 0.0, "threads": [
            {"name": "MainThread", "main": true, "frames": [{"file": "train.py", "line": 7, "function": "step"}]},
        ]});
        dog.heartbeat(&key(0), "train", 15.0, Some(10), Some(stack.clone()), at(t0, 70));
        // The heartbeats stop: the rank is unresponsive and still says where it was.
        assert_eq!(states(&dog, at(t0, 200)), ["unresponsive"]);
        assert_eq!(rank_field(&dog, at(t0, 200), "stack"), stack);
        let before = dog.statuses(at(t0, 200), true)["run"].clone();
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        assert_eq!(rank_field(&fresh, now, "stack"), stack);
        // A beat with no stack is the rank at work again.
        dog.heartbeat(&key(0), "train", 15.0, Some(11), None, at(t0, 210));
        assert_eq!(rank_field(&dog, at(t0, 211), "stack"), Value::Null);
    }

    /// A new server, started `now`, takes up `status` (a file the old server wrote).
    fn restarted(status: &Value, floor: u64, now: Instant) -> Watchdog {
        let dog = Watchdog::new(config(floor));
        assert_eq!(dog.restore("run", &as_file(status), now), Ok(true));
        dog
    }

    #[test]
    fn a_stalled_run_gets_a_fresh_window_at_a_restart_and_keeps_the_quiet_time_it_shows() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60)); // critical after 180 s
        for rank in 0..2 {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 5));
        }
        // Both ranks have been quiet for 200 s: silent, critical, the job stalled.
        for running in [true, false] {
            // `false` is the file a clean stop leaves (`server_stopped`, no incidents); `true` the
            // last file of a server that was killed.
            let before = dog.statuses(at(t0, 205), running)["run"].clone();
            assert_eq!(before["summary"], if running { "stalled" } else { "server_stopped" });
            let now = Instant::now();
            let fresh = restarted(&before, 60, now);
            // The first status after the restart, before any sender has reconnected: no stall and
            // no incident, while the senders have their window (the threshold, 60 s); the quiet
            // time it shows is the one it had.
            let status = &fresh.statuses(now, true)["run"];
            assert_eq!(status["summary"], "active");
            assert_eq!(states(&fresh, now), ["reconnecting", "reconnecting"]);
            assert!(status["incidents"].as_array().unwrap().is_empty());
            assert_eq!(status["ranks"][0]["seconds_since_progress"], 200.0);
            assert_eq!(status["ranks"][0]["last_step"], 9);
            // A sender that comes back with nothing new is judged from the restart: active for its
            // threshold, then silent. A new batch keeps the other active.
            fresh.stream_opened(&key(0), now);
            fresh.stream_opened(&key(1), now);
            fresh.batch(&key(1), 1, Some(19), Some(2), at(now, 2));
            assert_eq!(states(&fresh, at(now, 59)), ["active", "active"]);
            assert_eq!(states(&fresh, at(now, 61)), ["silent", "active"]);
            assert_eq!(fresh.statuses(at(now, 61), true)["run"]["summary"], "degraded");
            assert_eq!(rank_field(&fresh, at(now, 179), "severity"), "warning");
            assert_eq!(rank_field(&fresh, at(now, 181), "severity"), "critical");
            // A rank whose sender never returns is reconnecting for the window, then lost.
            let away = restarted(&before, 60, now);
            assert_eq!(states(&away, at(now, 59)), ["reconnecting", "reconnecting"]);
            assert_eq!(states(&away, at(now, 61)), ["lost", "lost"]);
            let status = &away.statuses(at(now, 61), true)["run"];
            assert_eq!(
                (
                    &status["summary"],
                    &status["incidents"][0]["assessment"],
                    &status["incidents"][0]["severity"]
                ),
                (&json!("stalled"), &json!("lost_connection"), &json!("warning"))
            );
        }
    }

    #[test]
    fn time_the_server_was_not_running_is_not_held_against_a_rank() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 5));
        let before = dog.statuses(at(t0, 8), true)["run"].clone(); // active, 3 s since progress
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        // However long the outage was, the file says only how long things had lasted.
        let status = &fresh.statuses(now, true)["run"];
        assert_eq!(status["ranks"][0]["seconds_since_progress"], 3.0);
        assert_eq!(
            (status["summary"].as_str(), states(&fresh, now)),
            (Some("active"), vec!["reconnecting".to_string()])
        );
        // Its sender comes back: active at once. If nobody does, it is lost after the floor.
        assert_eq!(states(&fresh, at(now, 59)), ["reconnecting"]);
        assert_eq!(states(&fresh, at(now, 61)), ["lost"]);
        fresh.stream_opened(&key(0), at(now, 10));
        assert_eq!(states(&fresh, at(now, 11)), ["active"]);
    }

    #[test]
    fn a_slow_ranks_cadence_survives_a_restart() {
        // Batches 400 s apart: the threshold is 5 x 400 s, not the 60 s floor.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for n in 1..=4u64 {
            dog.batch(&key(0), 1, Some(n as i64 * 50), Some(1), at(t0, n * 400));
        }
        let before = dog.statuses(at(t0, 1600 + 1500), true)["run"].clone();
        assert_eq!(before["summary"], "active");
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        fresh.stream_opened(&key(0), now);
        // Its threshold (5 x 400 s) is kept, and is its window from the restart: 1,600 s quiet
        // when the server stopped, active until 2,000 s after the restart, silent after that.
        assert_eq!(states(&fresh, at(now, 600)), ["active"]);
        assert_eq!(states(&fresh, at(now, 1999)), ["active"]);
        assert_eq!(states(&fresh, at(now, 2001)), ["silent"]);
    }

    #[test]
    fn a_pause_in_progress_and_the_pauses_measured_survive_a_restart() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60)); // pause limit 600 s
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
        dog.heartbeat(&key(0), "checkpoint", 15.0, None, None, at(t0, 2));
        dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, 62)); // a 60 s checkpoint, on record
        dog.heartbeat(&key(0), "eval", 15.0, None, None, at(t0, 100));
        for second in (115..250).step_by(15) {
            dog.heartbeat(&key(0), "eval", 15.0, None, None, at(t0, second));
        }
        let before = dog.statuses(at(t0, 250), true)["run"].clone();
        assert_eq!(states(&dog, at(t0, 250)), ["paused"]);
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        let status = &fresh.statuses(now, true)["run"];
        assert_eq!(status["pauses"]["checkpoint"]["max_seconds"], 60.0);
        assert_eq!(status["recommended_silent_seconds"], 120.0);
        assert_eq!(status["ranks"][0]["phase"], "eval");
        assert_eq!(status["ranks"][0]["phase_seconds"], 150.0);
        // Its sender and heartbeats come back: active for its window (60 s from the restart),
        // then paused, not silent. Training resumes and the pause is measured without the outage.
        fresh.stream_opened(&key(0), now);
        fresh.heartbeat(&key(0), "eval", 15.0, None, None, at(now, 15));
        assert_eq!(states(&fresh, at(now, 16)), ["active"]);
        assert_eq!(states(&fresh, at(now, 25)), ["active"]);
        let longer = restarted(&before, 60, now);
        longer.stream_opened(&key(0), now);
        for second in (15..200).step_by(15) {
            longer.heartbeat(&key(0), "eval", 15.0, None, None, at(now, second));
        }
        assert_eq!(states(&longer, at(now, 70)), ["paused"]);
        fresh.heartbeat(&key(0), "train", 15.0, None, None, at(now, 30));
        let status = &fresh.statuses(at(now, 31), true)["run"];
        assert_eq!(status["pauses"]["eval"]["count"], 1);
        assert_eq!(status["pauses"]["eval"]["max_seconds"], 180.0);
        assert_eq!(status["pauses"]["checkpoint"]["count"], 1);
    }

    #[test]
    fn missing_ranks_and_the_world_size_survive_a_restart() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in [0, 1] {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), Some(4), at(t0, 1));
            dog.batch(&key(rank), 1, Some(19), Some(4), at(t0, 70));
        }
        let before = dog.statuses(at(t0, 71), true)["run"].clone();
        assert_eq!(before["missing_ranks"], json!([2, 3]));
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        // The run was seen for longer than the floor: the missing ranks are still named at once.
        let status = &fresh.statuses(now, true)["run"];
        assert_eq!(
            (&status["world_size"], &status["missing_ranks"]),
            (&json!(4), &json!([2, 3]))
        );
    }

    #[test]
    fn finished_abandoned_and_unusable_runs_are_not_taken_up() {
        let t0 = Instant::now();
        let fresh = || Watchdog::new(config(60)); // abandoned after 6,000 s
        let new_run = || {
            let dog = fresh();
            for rank in 0..2 {
                dog.stream_opened(&key(rank), t0);
                dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 1));
            }
            dog
        };
        let restore = |status: &Value| {
            let dog = fresh();
            let result = dog.restore("run", &as_file(status), t0);
            (result, dog.statuses(t0, true).len())
        };
        // Finished: nothing to watch.
        let dog = new_run();
        for rank in 0..2 {
            dog.stream_ended(&key(rank), true, at(t0, 2));
        }
        let status = dog.statuses(at(t0, 3), true)["run"].clone();
        assert_eq!(status["summary"], "finished");
        assert_eq!(restore(&status), (Ok(false), 0));
        // Both streams dropped long ago: abandoned. With one stream open and hung, never.
        let dog = new_run();
        for rank in 0..2 {
            dog.stream_ended(&key(rank), false, at(t0, 2));
        }
        let status = dog.statuses(at(t0, 2 + 6000), true)["run"].clone();
        assert_eq!(
            (&status["abandoned"], &status["summary"]),
            (&json!(true), &json!("stalled"))
        );
        assert_eq!(restore(&status), (Ok(false), 0));
        assert_eq!(dog.statuses(at(t0, 2 + 5999), true)["run"]["abandoned"], false);
        let dog = new_run();
        dog.stream_ended(&key(0), false, at(t0, 2));
        let status = dog.statuses(at(t0, 100_000), true)["run"].clone();
        assert_eq!(status["abandoned"], false); // rank 1 is hung with its stream open
        assert_eq!(restore(&status).0, Ok(true));
        // A status an older server wrote has no `restart`.
        let mut old = status.clone();
        old.as_object_mut().unwrap().remove("restart");
        assert_eq!(restore(&old), (Ok(false), 0));
        // A status that cannot be read takes up none of the run's ranks.
        let mut bad = status.clone();
        bad["restart"][1]["gaps_seconds"] = json!("x");
        let (result, ranks) = restore(&bad);
        assert!(result.is_err() && ranks == 0, "{result:?} {ranks}");
        for (field, value) in [("run_id", json!("other")), ("schema_version", json!(2))] {
            let mut wrong = status.clone();
            wrong[field] = value;
            assert!(restore(&wrong).0.is_err());
        }
        let mut negative = status.clone();
        negative["ranks"][0]["seconds_since_progress"] = json!(-1.0);
        assert!(restore(&negative).0.is_err());
    }

    #[test]
    fn a_rank_that_connected_before_the_restore_is_left_alone() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
        let before = dog.statuses(at(t0, 5), true)["run"].clone();
        let fresh = Watchdog::new(config(60));
        let now = Instant::now();
        fresh.stream_opened(&key(0), now);
        assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
        let status = &fresh.statuses(now, true)["run"];
        assert_eq!(status["ranks"][0]["last_step"], Value::Null);
        assert_eq!(status["ranks"][0]["stream"], "open");
    }

    #[test]
    fn an_age_longer_than_the_host_has_been_up_is_never_taken_for_zero() {
        let now = Instant::now();
        // Whatever the platform's clock reaches back to, the age is positive, never above what was
        // asked, and nothing panics for absurd values.
        for seconds in [
            1.0,
            86_400.0 * 5.0,
            86_400.0 * 365.0 * 40.0,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            -3.0,
        ] {
            let age = now.saturating_duration_since(ago(now, seconds));
            let asked = Duration::try_from_secs_f64(seconds).unwrap_or(Duration::from_secs(10 * 365 * 86_400));
            assert!(
                age <= asked.min(Duration::from_secs(10 * 365 * 86_400)),
                "{seconds}: {age:?}"
            );
            if seconds >= 1.0 {
                assert!(age > Duration::ZERO, "{seconds}");
            }
        }
        assert_eq!(
            now.saturating_duration_since(ago(now, 1.5)),
            Duration::from_millis(1500)
        );
    }

    fn state_of(status: &Value, reports: &[(i32, &[&str], &[&str])]) -> (String, Vec<String>) {
        let reports: BTreeMap<i32, RankReport> = reports
            .iter()
            .map(|(rank, kinds, checks)| {
                (
                    *rank,
                    RankReport {
                        kinds: kinds.iter().map(|k| k.to_string()).collect(),
                        not_checked: checks.iter().map(|k| k.to_string()).collect(),
                        ..Default::default()
                    },
                )
            })
            .collect();
        let found = run_state(status, &reports);
        let codes = found["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["code"].as_str().unwrap().to_string())
            .collect();
        (found["state"].as_str().unwrap().to_string(), codes)
    }

    fn two_ranks(summary: &str) -> Value {
        json!({"summary": summary, "ranks": [{"rank": 0}, {"rank": 1}], "missing_ranks": [], "incidents": [], "world_size": 2})
    }

    #[test]
    fn the_run_state_is_healthy_only_when_every_rank_is_judged_and_clean() {
        let none: &[&str] = &[];
        let clean = [(0, none, none), (1, none, none)];
        assert_eq!(state_of(&two_ranks("active"), &clean), ("healthy".into(), vec![]));
        assert_eq!(state_of(&two_ranks("finished"), &clean), ("healthy".into(), vec![]));
        // Rank 1 not judged: no current report from the judge for it.
        assert_eq!(
            state_of(&two_ranks("active"), &clean[..1]),
            ("unknown".into(), vec!["ranks_unknown".into()])
        );
        // No report at all (a bare server, or no judge has reported yet): no rank is judged, and the reason says
        // why in one sentence that names the judge's command and no `--no-detect` (since
        // Nov 30, 2026; until then a server with `--no-detect` said so here).
        assert_eq!(
            state_of(&two_ranks("active"), &[]),
            ("unknown".into(), vec!["no_steps".into(), "ranks_unknown".into()])
        );
        let detail = run_state(&two_ranks("active"), &BTreeMap::new())["reasons"][1]["detail"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(
            detail,
            format!(
                "2 ranks without a current report from this server{NO_JUDGE}: nothing is said about incidents on them"
            )
        );
        assert!(
            detail.contains("python -m tensorquill serve") && !detail.contains("--no-detect"),
            "{detail}"
        );
        // With the judge's intake on, a judge is attached and has not reported yet: the words say so and do not
        // send the user to start one; both sentences hold "the judge", which Python's readers look for.
        let pending = run_state_with_intake(&two_ranks("active"), &BTreeMap::new(), true)["reasons"][1]["detail"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(
            pending,
            format!("2 ranks without a current report from this server{JUDGE_PENDING}: nothing is said about incidents on them")
        );
        assert!(
            !pending.contains("python -m tensorquill serve") && pending.contains("the judge"),
            "{pending}"
        );
        assert!(detail.contains("the judge"), "{detail}");
        // A rank below world_size that never connected, before the status calls it missing.
        let mut early = two_ranks("active");
        early["world_size"] = json!(3);
        assert_eq!(state_of(&early, &clean).1, vec!["ranks_unknown".to_string()]);
        // A rank the status calls missing, with no world_size to expect it by.
        let mut missing = two_ranks("active");
        missing["world_size"] = Value::Null;
        missing["missing_ranks"] = json!([5]);
        let found = run_state(
            &missing,
            &clean
                .iter()
                .map(|(rank, _, _)| (*rank, RankReport::default()))
                .collect(),
        );
        assert_eq!(
            (found["state"].as_str(), &found["reasons"][0]["ranks"]),
            (Some("unknown"), &json!([5]))
        );
        assert_eq!(
            state_of(&two_ranks("server_stopped"), &clean),
            ("unknown".into(), vec!["server_stopped".into()])
        );
        assert_eq!(state_of(&two_ranks("whatever comes next"), &clean).0, "unknown");
        assert_eq!(
            state_of(&two_ranks("stalled"), &clean),
            ("unknown".into(), vec!["status_summary".into()])
        );
        let checks: &[&str] = &["resume_lr"];
        assert_eq!(
            state_of(&two_ranks("active"), &[(0, none, checks), (1, none, none)]),
            ("degraded".into(), vec!["not_checked".into()])
        );
    }

    #[test]
    fn an_incident_on_a_rank_or_in_the_stream_is_unhealthy() {
        let none: &[&str] = &[];
        let spike: &[&str] = &["grad_spike"];
        let (state, codes) = state_of(&two_ranks("active"), &[(0, none, none), (1, spike, none)]);
        assert_eq!((state.as_str(), codes), ("unhealthy", vec!["incidents".to_string()]));
        // A stall is an observation of the stream (a hang, a long pause and a dead sender look
        // the same), so the stalled summary decides: unknown, never healthy.
        let mut stalled = two_ranks("stalled");
        stalled["incidents"] = json!([{"kind": "job_stalled", "step": 4}]);
        assert_eq!(
            state_of(&stalled, &[(0, none, none), (1, none, none)]),
            ("unknown".into(), vec!["status_summary".into(), "observations".into()])
        );
        let mut silent = two_ranks("degraded");
        silent["incidents"] = json!([{"kind": "rank_silent", "step": 4}]);
        assert_eq!(state_of(&silent, &[(0, none, none), (1, none, none)]).0, "unknown");
        // Unhealthy wins over unknown, which wins over degraded; every reason is kept.
        let checks: &[&str] = &["probe"];
        let (state, codes) = state_of(&two_ranks("server_stopped"), &[(0, spike, checks)]);
        assert_eq!(state, "unhealthy");
        assert_eq!(codes, ["incidents", "ranks_unknown", "server_stopped", "not_checked"]);
    }

    #[test]
    fn observations_are_listed_and_never_make_a_run_worse() {
        let none: &[&str] = &[];
        let observed: &[&str] = &["gpu_throttled", "resume_lr_change", "gpu_throttled"];
        let reports: &[(i32, &[&str], &[&str])] = &[(0, observed, none), (1, none, none)];
        assert_eq!(
            state_of(&two_ranks("active"), reports),
            ("healthy".into(), vec!["observations".into()])
        );
        let found = run_state(
            &two_ranks("active"),
            &[(
                0,
                RankReport {
                    kinds: observed.iter().map(|k| k.to_string()).collect(),
                    ..Default::default()
                },
            )]
            .into_iter()
            .chain([(1, RankReport::default())])
            .collect(),
        );
        assert_eq!(found["reasons"][0]["state"], "healthy");
        assert_eq!(
            found["reasons"][0]["kinds"],
            json!(["gpu_throttled", "resume_lr_change"])
        );
        assert_eq!(
            found["reasons"][0]["detail"],
            "3 observations listed, not counted as failures: gpu_throttled, resume_lr_change"
        );
        // Beside an anomaly: unhealthy, and the observations are still listed after the rest.
        let both: &[&str] = &["gpu_throttled", "grad_spike"];
        assert_eq!(
            state_of(&two_ranks("active"), &[(0, both, none), (1, none, none)]),
            ("unhealthy".into(), vec!["incidents".into(), "observations".into()])
        );
        // Nor lifted: a rank without a report is still unknown.
        assert_eq!(
            state_of(&two_ranks("active"), &[(0, observed, none)]),
            ("unknown".into(), vec!["ranks_unknown".into(), "observations".into()])
        );
        // A kind this version does not know is not assumed harmless.
        let new: &[&str] = &["something_new"];
        assert_eq!(
            state_of(&two_ranks("active"), &[(0, new, none), (1, none, none)]),
            ("unhealthy".into(), vec!["incidents".into()])
        );
    }

    #[test]
    fn the_status_incidents_carry_their_class() {
        let mut status = two_ranks("stalled");
        status["ranks"] = json!([{"rank": 0, "state": "silent", "last_step": 3}]);
        status["duplicate_batches"] = json!({"step": 2, "ranks": [0, 1]});
        let classes: Vec<(String, String)> = incidents(&status)
            .iter()
            .map(|i| (i["kind"].as_str().unwrap().into(), i["class"].as_str().unwrap().into()))
            .collect();
        assert_eq!(
            classes,
            [
                ("job_stalled".into(), "observation".into()),
                ("duplicate_batches".into(), "invariant".into())
            ]
        );
    }

    /// The judge's cross-rank activation compare raises `replica_activation_mismatch` under `replica.probe.incidents`:
    /// the run state counts each as it counts a `replica_drift` from observations, an invariant. A difference kept as
    /// evidence (a GPU step entry) or withheld (`not_raised`) is no incident and leaves the run healthy.
    #[test]
    fn an_activation_mismatch_in_the_cross_rank_object_is_counted_and_evidence_is_not() {
        let ranks0 = || {
            [(0, RankReport::default()), (1, RankReport::default())]
                .into_iter()
                .collect()
        };
        let mut gpu = two_ranks("active");
        gpu["replica"] = json!({"v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": [], "probe": {"v": 2,
            "incidents": [], "not_checked": {"check": "replica_probe", "kinds": ["replica_activation_mismatch"],
            "reason": "3 probe steps compared on cuda"}}});
        let found = run_state(&gpu, &ranks0());
        assert_eq!(found["state"], "degraded", "{found}");
        assert_eq!(found["reasons"][0]["checks"], json!(["replica_probe"]), "{found}");
        let none: &[&str] = &[];
        let ranks = || {
            [(0, RankReport::default()), (1, RankReport::default())]
                .into_iter()
                .collect()
        };
        let mut status = two_ranks("active");
        status["replica"] = json!({"v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": [], "probe": {"v": 1,
            "steps": [{"step": 999, "result": "differ", "device": "cuda", "can_raise": false,
                       "evidence_only": "bitwise_not_measured_on_gpu"}],
            "incidents": [],
            "not_raised": [{"kind": "replica_activation_mismatch", "step": 1999, "group": [0, 1],
                            "not_read": [{"rank": 1, "column": "extra_json", "step": 1999}]}]}});
        let found = run_state(&status, &ranks());
        assert_eq!(found["state"], "healthy", "{found}");
        assert_eq!(
            state_of(&status, &[(0, none, none), (1, none, none)]),
            ("healthy".into(), Vec::<String>::new())
        );
        status["replica"]["probe"]["incidents"] = json!([{"kind": "replica_activation_mismatch", "step": 999,
            "group": [0, 1, 2], "blocks": ["blocks.1"], "source": "replica_probe"}]);
        let found = run_state(&status, &ranks());
        assert_eq!(found["state"], "unhealthy", "{found}");
        assert_eq!(found["reasons"][0]["code"], "incidents", "{found}");
        assert_eq!(
            found["reasons"][0]["kinds"],
            json!(["replica_activation_mismatch"]),
            "{found}"
        );
        // Beside a drift from observations, both are counted.
        status["replica"]["replica_drift"] = json!([{"step": 99, "parameters": ["w"], "source": "replica"}]);
        let found = run_state(&status, &ranks());
        assert_eq!(
            found["reasons"][0]["kinds"],
            json!(["replica_drift", "replica_activation_mismatch"]),
            "{found}"
        );
    }

    /// The two kinds of protocol 7 (Nov 30, 2026) are in the class table with the classes `evidence.py` gives them.
    /// What the table changes for the server is two things only: the class `with_classes` writes on an incident of
    /// the kind (here overriding a wrong one), and whether a kind a report or the cross-rank object lists is an
    /// observation, which the run state lists apart and does not count as a failure. Neither new kind is an
    /// observation, so the run state with either is the one an unknown kind gives (a kind this version does not know
    /// is counted as a failure): the run-state assertions below hold that equality, and the class assertions are
    /// what fails without the table's entry. The judge's reports carry no class of their own for the server to
    /// read, so a protocol-6 binary given the same reports gives the same run state.
    #[test]
    fn the_kinds_of_protocol_7_are_classed() {
        assert_eq!(INCIDENT_CLASSES.len(), 35);
        assert_eq!(incident_class("routing_entropy_collapse"), Some("anomaly"));
        assert_eq!(incident_class("replica_activation_mismatch"), Some("invariant"));
        let mut found = vec![
            json!({"kind": "routing_entropy_collapse", "step": 3}),
            json!({"kind": "replica_activation_mismatch", "step": 4, "class": "observation"}),
        ];
        with_classes(&mut found);
        assert_eq!(
            (found[0]["class"].as_str(), found[1]["class"].as_str()),
            (Some("anomaly"), Some("invariant"))
        );
        let none: &[&str] = &[];
        for kind in ["routing_entropy_collapse", "replica_activation_mismatch"] {
            let held: &[&str] = &[kind];
            let found = run_state(
                &two_ranks("active"),
                &[(
                    0,
                    RankReport {
                        kinds: held.iter().map(|k| k.to_string()).collect(),
                        ..Default::default()
                    },
                )]
                .into_iter()
                .chain([(1, RankReport::default())])
                .collect(),
            );
            assert_eq!(found["state"], "unhealthy", "{kind}");
            assert_eq!(found["reasons"][0]["kinds"], json!([kind]), "{kind}");
            assert_eq!(
                state_of(&two_ranks("active"), &[(0, held, none), (1, none, none)]).0,
                "unhealthy"
            );
            // The same as an unknown kind gives, and counted because the table says it is no observation.
            let unknown: &[&str] = &["something_new"];
            assert_eq!(
                state_of(&two_ranks("active"), &[(0, held, none), (1, none, none)]),
                state_of(&two_ranks("active"), &[(0, unknown, none), (1, none, none)])
            );
            assert!(
                incident_class(kind).is_some_and(|class| class != "observation"),
                "{kind}"
            );
        }
    }

    // --- Lane U6 (Nov 19, 2026): a run read as finished or healthy when it is not ---------------

    #[test]
    fn a_finished_rank_whose_job_starts_again_and_only_beats_is_not_finished() {
        // RS01. config(60): floor 60 s, critical 180 s, start limit 600 s. Attempt 1 stores a
        // batch and closes its stream cleanly: the run is finished.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        assert!(dog.attempt_seen(&key(0), 1, t0));
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
        dog.stream_ended(&key(0), true, at(t0, 6));
        assert_eq!(summary(&dog, at(t0, 7)), "finished");
        // A beat of the same attempt after the close (its process's last one) changes nothing.
        assert!(dog.attempt_seen(&key(0), 1, at(t0, 8)));
        assert_eq!(summary(&dog, at(t0, 9)), "finished");
        // The job is started again; the new process beats and never opens its stream.
        for second in (100..1200).step_by(15) {
            assert!(dog.attempt_seen(&key(0), 2, at(t0, second)));
            dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
        }
        let status = &dog.statuses(at(t0, 101), true)["run"];
        let rank = &status["ranks"][0];
        assert_eq!(
            (
                &rank["attempt"],
                &rank["attempt_without_steps"],
                &rank["state"],
                &status["summary"]
            ),
            (&json!(2), &json!(true), &json!("reconnecting"), &json!("active"))
        );
        // Not given up: the time it had been finished is not counted as time disconnected.
        assert_eq!(status["abandoned"], false);
        // It has the start window from its first beat, then it is a stream that did not come
        // back, critical the configured time after the window, as a new attempt dropped is.
        assert_eq!(states(&dog, at(t0, 699)), ["reconnecting"]);
        assert_eq!(states(&dog, at(t0, 701)), ["lost"]);
        assert_eq!(summary(&dog, at(t0, 701)), "stalled");
        assert_eq!(rank_field(&dog, at(t0, 701), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 100 + 781), "severity"), "critical");
        // A restarted server takes the run up: it is not finished.
        let before = dog.statuses(at(t0, 701), true)["run"].clone();
        let now = Instant::now();
        let fresh = Watchdog::new(config(60));
        assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
        let status = &fresh.statuses(now, true)["run"];
        assert_eq!(
            (
                &status["ranks"][0]["state"],
                &status["ranks"][0]["attempt_without_steps"]
            ),
            (&json!("reconnecting"), &json!(true))
        );
        // Its stream opens at last and it stores a batch: active.
        dog.stream_opened(&key(0), at(t0, 1200));
        dog.batch(&key(0), 2, Some(9), Some(1), at(t0, 1210));
        assert_eq!(states(&dog, at(t0, 1211)), ["active"]);
    }

    #[test]
    fn a_new_attempt_that_opens_its_own_stream_and_closes_it_cleanly_is_finished() {
        // RS01's reopening does not keep a rank from finishing: the new attempt opens its stream,
        // stores nothing and closes it cleanly.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
        dog.stream_ended(&key(0), true, at(t0, 6));
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 100)));
        assert_eq!(summary(&dog, at(t0, 100)), "active");
        dog.stream_opened(&key(0), at(t0, 101));
        dog.stream_ended(&key(0), true, at(t0, 102));
        assert_eq!(summary(&dog, at(t0, 103)), "finished");
        assert_eq!(summary(&dog, at(t0, 5000)), "finished");
    }

    #[test]
    fn a_run_is_not_finished_while_an_expected_rank_has_not_been_seen() {
        // RS02. A world of two: rank 0 runs and closes cleanly inside the grace; rank 1 has not
        // connected. Inside the grace nothing is missing yet and no alarm is raised, but the run
        // has not finished.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(9), Some(2), at(t0, 1));
        dog.stream_ended(&key(0), true, at(t0, 2));
        let status = dog.statuses(at(t0, 3), true)["run"].clone();
        assert_eq!(
            (&status["summary"], &status["missing_ranks"]),
            (&json!("active"), &json!([]))
        );
        assert!(status["incidents"].as_array().unwrap().is_empty());
        // After the grace rank 1 is missing.
        let late = dog.statuses(at(t0, 61), true)["run"].clone();
        assert_eq!(
            (&late["summary"], &late["missing_ranks"]),
            (&json!("degraded"), &json!([1]))
        );
        // A restart inside the grace takes the run up; rank 1 is missing once the grace that began
        // when the run was first seen has passed, and the run finishes when it has finished too.
        let now = Instant::now();
        let fresh = Watchdog::new(config(60));
        assert_eq!(fresh.restore("run", &as_file(&status), now), Ok(true));
        assert_eq!(fresh.statuses(now, true)["run"]["summary"], "active");
        let later = now + Duration::from_secs(60);
        assert_eq!(fresh.statuses(later, true)["run"]["missing_ranks"], json!([1]));
        fresh.stream_opened(&key(1), later);
        fresh.batch(&key(1), 1, Some(9), Some(2), later + Duration::from_secs(1));
        fresh.stream_ended(&key(1), true, later + Duration::from_secs(2));
        assert_eq!(
            fresh.statuses(later + Duration::from_secs(3), true)["run"]["summary"],
            "finished"
        );
        // A restart after the grace takes it up too, with rank 1 missing at once.
        let now = Instant::now();
        let fresh = Watchdog::new(config(60));
        assert_eq!(fresh.restore("run", &as_file(&late), now), Ok(true));
        let status = &fresh.statuses(now, true)["run"];
        assert_eq!(
            (&status["summary"], &status["missing_ranks"]),
            (&json!("degraded"), &json!([1]))
        );
    }

    #[test]
    fn a_report_of_an_earlier_attempt_does_not_make_the_rank_judged() {
        // RS04. The rank's report is of attempt 1; attempt 2 has been seen in the beats
        // and has stored nothing. The cached report is not about what the status shows.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        assert!(dog.attempt_seen(&key(0), 1, t0));
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
        let status = dog.statuses(at(t0, 2), true)["run"].clone();
        let ours = BTreeMap::from([(0, RankReport::default())]);
        // Default reports are of attempt 0, as are status entries without one; here the status
        // names attempt 1, so the report is current only once it names attempt 1 too.
        let mut current = status.clone();
        current["ranks"][0]["attempt"] = json!(0);
        assert_eq!(run_state(&current, &ours)["state"], "healthy");
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 3)));
        let status = dog.statuses(at(t0, 4), true)["run"].clone();
        assert_eq!(status["ranks"][0]["attempt_without_steps"], true);
        let mut stale = status.clone();
        stale["ranks"][0]["attempt"] = json!(0); // the report's attempt, and still without steps
        let found = run_state(&stale, &ours);
        assert_eq!(found["state"], "unknown", "{found}");
        assert_eq!(found["reasons"][1]["ranks"], json!([0]), "{found}");
        let found = run_state(&status, &ours);
        assert_eq!(found["state"], "unknown", "{found}");
        // The incidents it found are still listed: they were found in stored rows.
        let found_one = BTreeMap::from([(
            0,
            RankReport {
                kinds: vec!["non_finite".into()],
                attempt: 1,
                ..Default::default()
            },
        )]);
        let found = run_state(&status, &found_one);
        assert_eq!(found["state"], "unhealthy", "{found}");
        let codes: Vec<&str> = found["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .map(|reason| reason["code"].as_str().unwrap())
            .collect();
        assert_eq!(codes, ["incidents", "no_steps", "ranks_unknown"]);
        // A report behind the store judges nothing either, and its incidents are listed.
        let mut behind = found_one.clone();
        behind.get_mut(&0).unwrap().behind = true;
        let mut same = status.clone();
        same["ranks"][0]["attempt"] = json!(1);
        same["ranks"][0]
            .as_object_mut()
            .unwrap()
            .remove("attempt_without_steps");
        assert_eq!(run_state(&same, &found_one)["reasons"].as_array().unwrap().len(), 1);
        let found = run_state(&same, &behind);
        assert_eq!(
            (&found["state"], &found["reasons"][2]["ranks"]),
            (&json!("unhealthy"), &json!([0])),
            "{found}"
        );
    }

    /// RS06 (RUST-07). An attempt that died in an evaluation, and the job started again three
    /// hours later: the new attempt's first beat in `train` does not close the dead attempt's
    /// pause over the whole downtime, which made `recommended_silent_seconds` 21,600.
    #[test]
    fn a_new_attempt_does_not_measure_the_downtime_as_the_dead_attempts_pause() {
        let t0 = Instant::now();
        let dog = Watchdog::new(WatchdogConfig::default());
        dog.stream_opened(&key(0), t0);
        assert!(dog.attempt_seen(&key(0), 1, t0));
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
        dog.heartbeat(&key(0), "eval", 15.0, Some(50), None, at(t0, 2)); // an evaluation starts
        dog.stream_ended(&key(0), false, at(t0, 60)); // and the process dies in it
        let t1 = at(t0, 3 * 3600);
        dog.stream_opened(&key(0), t1);
        assert!(dog.attempt_seen(&key(0), 2, t1));
        // The new attempt is in training from its first beat, until it says otherwise.
        assert_eq!(rank_field(&dog, at(t1, 1), "phase"), "train");
        assert_eq!(rank_field(&dog, at(t1, 1), "phase_seconds"), 1.0);
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, t1);
        dog.batch(&key(0), 2, Some(9), Some(1), at(t1, 5));
        let status = &dog.statuses(at(t1, 6), true)["run"];
        assert_eq!(status["pauses"], json!({}), "{status}");
        assert_eq!(status["recommended_silent_seconds"], Value::Null);
        // The new attempt's own pauses are measured as before.
        dog.heartbeat(&key(0), "eval", 15.0, Some(10), None, at(t1, 10));
        dog.heartbeat(&key(0), "train", 15.0, Some(10), None, at(t1, 70));
        let status = &dog.statuses(at(t1, 71), true)["run"];
        assert_eq!(
            (
                &status["pauses"]["eval"]["count"],
                &status["pauses"]["eval"]["max_seconds"]
            ),
            (&json!(1), &json!(60.0))
        );
        assert_eq!(status["recommended_silent_seconds"], 300.0); // the floor
    }

    /// A rank that trains, then enters `eval` with a beat that also carries the counter's last
    /// rise (or, with `moved_after`, whose counter rises that many seconds into the pause), and
    /// beats on in `eval` with no more work. The status is written `age` seconds into the pause;
    /// the same pause then goes on for 360 s more, once on this server and once on a server
    /// restarted from that status at the moment it was written. Their rank entries, in that order.
    fn a_pause_over_a_restart(age: f64, moved_after: Option<u64>) -> (Value, Value) {
        let t0 = Instant::now();
        let config = WatchdogConfig::default();
        let dog = Watchdog::new(config);
        dog.stream_opened(&key(0), t0);
        assert!(dog.attempt_seen(&key(0), 1, t0));
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, t0);
        for i in 1..=10u64 {
            dog.batch(&key(0), 1, Some(i as i64 * 10 - 1), Some(1), at(t0, i));
            dog.heartbeat(&key(0), "train", 15.0, Some(i as i64 * 10), None, at(t0, i));
        }
        let pause = at(t0, 11);
        let work = |second: f64| {
            if moved_after.is_some_and(|after| second >= after as f64) {
                106
            } else {
                105
            }
        };
        dog.heartbeat(&key(0), "eval", 15.0, Some(105), None, pause);
        let mut beats: Vec<f64> = (1..)
            .map(|n| n as f64 * 15.0)
            .take_while(|second| *second < age)
            .collect();
        beats.extend(moved_after.map(|after| after as f64));
        beats.sort_by(f64::total_cmp);
        for second in beats {
            dog.heartbeat(
                &key(0),
                "eval",
                15.0,
                Some(work(second)),
                None,
                pause + Duration::from_secs_f64(second),
            );
        }
        let written = pause + Duration::from_secs_f64(age);
        let status = dog.statuses(written, true)["run"].clone();
        let fresh = Watchdog::new(config);
        assert!(fresh.restore("run", &status, written).unwrap());
        fresh.stream_opened(&key(0), at(written, 1));
        for second in (15..=360).step_by(15) {
            for server in [&dog, &fresh] {
                server.heartbeat(
                    &key(0),
                    "eval",
                    15.0,
                    Some(work(age + 360.0)),
                    None,
                    at(written, second),
                );
            }
        }
        let later = at(written, 361);
        (
            dog.statuses(later, true)["run"]["ranks"][0].clone(),
            fresh.statuses(later, true)["run"]["ranks"][0].clone(),
        )
    }

    /// RS07 (RUST-08). The time since the counter moved is kept to the millisecond and the
    /// phase's age to the tenth, so a pause that began with the counter's last rise, written when
    /// its age rounds up, read after a restart as if the counter had moved inside it: `silent`,
    /// although without the restart it is `paused`. Both rounding directions, and a counter that
    /// did move inside the pause, which is a stuck pause on either side of a restart.
    #[test]
    fn a_pause_that_began_with_the_counters_last_rise_is_still_a_pause_after_a_restart() {
        for age in [400.04, 400.06, 0.24, 0.266, 0.05, 12.35] {
            let (kept, restarted) = a_pause_over_a_restart(age, None);
            assert_eq!(
                (kept["state"].as_str(), restarted["state"].as_str()),
                (Some("paused"), Some("paused")),
                "written {age} s into the pause: {kept} / {restarted}"
            );
        }
        let (kept, restarted) = a_pause_over_a_restart(400.06, Some(20));
        assert_eq!(
            (kept["state"].as_str(), restarted["state"].as_str()),
            (Some("silent"), Some("silent")),
            "{kept} / {restarted}"
        );
    }

    /// RS08 (RUST-09). Before its first stored batch an unresponsive rank's quiet time was counted
    /// from the rank's creation, so a rank whose heartbeats stopped after a long compile went from
    /// `starting` to `critical` with no warning. It is counted as a silent rank's is: from the
    /// counter's last rise once it has stepped, and otherwise from its last sign of work with the
    /// start limit before it is critical.
    #[test]
    fn an_unresponsive_rank_before_its_first_batch_is_warned_of_first() {
        let defaults = WatchdogConfig::default(); // start 1,800 s, critical 900 s
        let t0 = Instant::now();
        // A compile of 1,000 s (heartbeats every 15 s, the counter at 0), then the beats stop.
        let dog = Watchdog::new(defaults);
        dog.stream_opened(&key(0), t0);
        for second in (0..=1000).step_by(10) {
            dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 1030)), ["starting"]);
        assert_eq!(states(&dog, at(t0, 1060)), ["unresponsive"]);
        assert_eq!(rank_field(&dog, at(t0, 1060), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 2699), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 2701), "severity"), "critical");

        // The same compile, then four training steps on the counter, then the beats stop.
        let dog = Watchdog::new(defaults);
        dog.stream_opened(&key(0), t0);
        for second in (0..=990).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
        }
        for (step, second) in [1000, 1015, 1030, 1045].into_iter().enumerate() {
            dog.heartbeat(&key(0), "train", 15.0, Some(step as i64 + 1), None, at(t0, second));
        }
        assert_eq!(states(&dog, at(t0, 1100)), ["unresponsive"]);
        assert_eq!(rank_field(&dog, at(t0, 1100), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 1045 + 899), "severity"), "warning");
        assert_eq!(rank_field(&dog, at(t0, 1045 + 901), "severity"), "critical");
    }

    /// RS13. A run is let go of only when it is settled: every rank finished (and the whole world
    /// seen), or the run abandoned; never with a stream open.
    #[test]
    fn a_run_is_let_go_of_only_once_it_is_finished_or_abandoned() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60)); // abandoned after 6,000 s
        for rank in 0..2 {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 1));
        }
        dog.stream_ended(&key(0), true, at(t0, 2));
        assert!(!dog.evict("run", at(t0, 3)), "rank 1's stream is open");
        dog.stream_ended(&key(1), false, at(t0, 3));
        assert!(!dog.evict("run", at(t0, 100)), "lost, not abandoned");
        assert_eq!(dog.run_ids().len(), 1);
        assert!(dog.evict("run", at(t0, 6004)), "abandoned");
        assert!(dog.run_ids().is_empty());
        assert!(dog.evict("run", at(t0, 6005)), "nothing held");
        for rank in 0..2 {
            dog.stream_opened(&key(rank), at(t0, 7000));
            dog.batch(&key(rank), 1, Some(19), Some(2), at(t0, 7001));
            dog.stream_ended(&key(rank), true, at(t0, 7002));
        }
        assert!(dog.evict("run", at(t0, 7003)), "finished");
        assert!(dog.run_ids().is_empty());
    }

    /// RUST-13. The merged pauses' `last_seconds` is the pause that ended last, of any rank; it was
    /// the highest rank's.
    #[test]
    fn the_merged_pauses_last_is_the_one_that_ended_last() {
        for (earlier, newer) in [(1, 0), (0, 1)] {
            let t0 = Instant::now();
            let dog = Watchdog::new(config(60));
            for rank in [0, 1] {
                dog.stream_opened(&key(rank), t0);
                dog.heartbeat(&key(rank), "train", 15.0, None, None, t0);
            }
            dog.heartbeat(&key(earlier), "eval", 15.0, None, None, at(t0, 10));
            dog.heartbeat(&key(earlier), "train", 15.0, None, None, at(t0, 70)); // 60 s, ended at 70 s
            dog.heartbeat(&key(newer), "eval", 15.0, None, None, at(t0, 100));
            dog.heartbeat(&key(newer), "train", 15.0, None, None, at(t0, 120)); // 20 s, ended at 120 s
            let eval = &dog.statuses(at(t0, 130), true)["run"]["pauses"]["eval"];
            assert_eq!(
                (&eval["count"], &eval["max_seconds"], &eval["last_seconds"]),
                (&json!(2), &json!(60.0), &json!(20.0)),
                "rank {newer}'s pause ended last"
            );
        }
    }

    /// RUST-13's open part. The order in which the ranks' pauses ended survives a restart: the run's
    /// `last_seconds` is still the pause that ended last of any rank, whichever rank it was. Until
    /// Nov 19, 2026 the restart carried no end, every restored pause counted as ended at once, and
    /// the highest rank's won (60 s here where the newest was 20 s). A status written before the end
    /// was carried still restores, as before; a pause that ends after the restart is the newest.
    #[test]
    fn the_merged_pauses_last_is_the_one_that_ended_last_after_a_restart() {
        for (earlier, newer) in [(1, 0), (0, 1)] {
            let t0 = Instant::now();
            let dog = Watchdog::new(config(60));
            for rank in [0, 1] {
                dog.stream_opened(&key(rank), t0);
                dog.heartbeat(&key(rank), "train", 15.0, None, None, t0);
            }
            dog.heartbeat(&key(earlier), "eval", 15.0, None, None, at(t0, 10));
            dog.heartbeat(&key(earlier), "train", 15.0, None, None, at(t0, 70)); // 60 s, ended at 70 s
            dog.heartbeat(&key(newer), "eval", 15.0, None, None, at(t0, 100));
            dog.heartbeat(&key(newer), "train", 15.0, None, None, at(t0, 120)); // 20 s, ended at 120 s
            let before = as_file(&dog.statuses(at(t0, 130), true)["run"]);
            let now = Instant::now();
            let fresh = restarted(&before, 60, now);
            let eval = &fresh.statuses(now, true)["run"]["pauses"]["eval"];
            assert_eq!(
                (&eval["count"], &eval["max_seconds"], &eval["last_seconds"]),
                (&json!(2), &json!(60.0), &json!(20.0)),
                "rank {newer}'s pause ended last, before the restart"
            );
            // A pause that ends after the restart is newer than both.
            fresh.stream_opened(&key(earlier), now);
            fresh.heartbeat(&key(earlier), "eval", 15.0, None, None, at(now, 1));
            fresh.heartbeat(&key(earlier), "train", 15.0, None, None, at(now, 6));
            let eval = &fresh.statuses(at(now, 7), true)["run"]["pauses"]["eval"];
            assert_eq!(
                eval["last_seconds"],
                json!(5.0),
                "the pause after the restart ended last"
            );
            // A status written before the end was carried restores as before.
            let mut older = before.clone();
            for carry in older["restart"].as_array_mut().unwrap() {
                for stats in carry["pauses"].as_object_mut().unwrap().values_mut() {
                    stats.as_object_mut().unwrap().remove("ended_seconds");
                }
            }
            let fresh = restarted(&older, 60, now);
            assert_eq!(fresh.statuses(now, true)["run"]["pauses"]["eval"]["count"], json!(2));
        }
    }

    /// A sender that names a new phase at every pause keeps at most `PHASES_KEPT` phases by name, in its rank's carry
    /// and in the run's pauses; the pauses of the others are added under `OTHER_PHASES`, every one counted, and the
    /// longest still sizes `recommended_silent_seconds`. A status that names more, written before the bound, is
    /// restored within it. Until Dec 3, 2026 every phase named was kept, and the status grew with each.
    #[test]
    fn the_phases_a_rank_names_are_bounded_and_the_rest_counted_under_one_name() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in [0, 1] {
            dog.stream_opened(&key(rank), t0);
            dog.heartbeat(&key(rank), "train", 15.0, None, None, t0);
            for i in 0..40u64 {
                let start = 10 + i * 3;
                // Every pause lasts 1 s but the last, of 50 s, in a phase past the bound.
                let end = if i == 39 { start + 50 } else { start + 1 };
                dog.heartbeat(&key(rank), &format!("r{rank}p{i:02}"), 15.0, None, None, at(t0, start));
                dog.heartbeat(&key(rank), "train", 15.0, None, None, at(t0, end));
            }
        }
        let status = dog.statuses(at(t0, 300), true).remove("run").unwrap();
        let counted = |pauses: &Value| -> u64 {
            pauses
                .as_object()
                .unwrap()
                .values()
                .map(|stats| stats["count"].as_u64().unwrap())
                .sum()
        };
        let run = &status["pauses"];
        assert_eq!(run.as_object().unwrap().len(), PHASES_KEPT + 1, "{run}");
        assert_eq!(counted(run), 80, "{run}");
        assert_eq!(run[OTHER_PHASES]["max_seconds"], json!(50.0), "{run}");
        // Rank 0's first phases by name, in rank order, then none of rank 1's.
        assert_eq!(run["r0p00"]["count"], json!(1), "{run}");
        assert!(run.get("r1p00").is_none(), "{run}");
        assert_eq!(status["recommended_silent_seconds"], json!(100.0));
        for carry in status["restart"].as_array().unwrap() {
            assert_eq!(carry["pauses"].as_object().unwrap().len(), PHASES_KEPT + 1, "{carry}");
            assert_eq!(counted(&carry["pauses"]), 40, "{carry}");
        }
        // A status written before the bound, naming 40 phases for rank 0: restored within it, every pause counted.
        let mut before = as_file(&status);
        for carry in before["restart"].as_array_mut().unwrap() {
            if carry["rank"] == 0 {
                let stats = carry["pauses"]["r0p00"].clone();
                carry["pauses"] = Value::Object((0..40).map(|i| (format!("old{i:02}"), stats.clone())).collect());
            }
        }
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        let status = fresh.statuses(now, true).remove("run").unwrap();
        let rank0 = status["restart"]
            .as_array()
            .unwrap()
            .iter()
            .find(|carry| carry["rank"] == 0)
            .unwrap()
            .clone();
        assert_eq!(rank0["pauses"].as_object().unwrap().len(), PHASES_KEPT + 1, "{rank0}");
        assert_eq!(counted(&rank0["pauses"]), 40, "{rank0}");
        assert_eq!(status["pauses"].as_object().unwrap().len(), PHASES_KEPT + 1);
    }

    // Contract 3 (C03, decided Nov 19, 2026): capture stopped, on a streaming run.

    #[test]
    fn w2_a_stopped_capture_is_its_own_state_in_every_stream_state_and_over_a_restart() {
        // config(60): floor 60 s; beats every 5 s are stale after 30 s.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        assert!(dog.attempt_seen(&key(0), 1, t0));
        dog.heartbeat(&key(0), "train", 5.0, Some(0), None, t0);
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
        dog.capture_stopped(&key(0), "sink_error", at(t0, 2));
        // The work counter stands still while training goes on; a stack sent now is not kept.
        for second in (2..=400).step_by(5) {
            dog.heartbeat(
                &key(0),
                "train",
                5.0,
                Some(10),
                Some(json!({"threads": []})),
                at(t0, second),
            );
        }
        let status = &dog.statuses(at(t0, 400), true)["run"];
        let entry = &status["ranks"][0];
        assert_eq!(
            (entry["state"].as_str(), &entry["severity"]),
            (Some("capture_stopped"), &json!(null))
        );
        assert_eq!(entry["capture_stopped"]["reason"], "sink_error");
        assert_eq!(entry["capture_stopped"]["seconds"], 398.0);
        assert!(entry.get("stack").is_none());
        assert_eq!(status["summary"], "capture_stopped");
        assert!(status["incidents"].as_array().unwrap().is_empty(), "{status}");
        let state = run_state(status, &BTreeMap::new());
        assert_eq!(state["state"], "unknown");
        assert!(state["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["code"] == "capture_stopped" && r["ranks"] == json!([0])));
        // Beats stop with the stream open: a frozen process, and the stop is still on record.
        let entry = &dog.statuses(at(t0, 431), true)["run"]["ranks"][0];
        assert_eq!(entry["state"], "unresponsive");
        assert_eq!(entry["capture_stopped"]["reason"], "sink_error");
        // A restart then keeps the reason; the rank reads capture_stopped again once it beats.
        let status = dog.statuses(at(t0, 431), true)["run"].clone();
        let now = Instant::now();
        let again = restarted(&status, 60, now);
        let entry = &again.statuses(now, true)["run"]["ranks"][0];
        assert_eq!(entry["capture_stopped"]["reason"], "sink_error");
        assert_ne!(again.statuses(now, true)["run"]["summary"], "finished");
        again.heartbeat(&key(0), "train", 5.0, Some(10), None, now);
        assert_eq!(states(&again, now), ["capture_stopped"]);
        // A clean close: still not finished.
        dog.heartbeat(&key(0), "train", 5.0, Some(10), None, at(t0, 440));
        dog.stream_ended(&key(0), true, at(t0, 441));
        let status = &dog.statuses(at(t0, 5000), true)["run"];
        assert_eq!(
            (
                status["ranks"][0]["stream"].as_str(),
                status["ranks"][0]["state"].as_str(),
                status["summary"].as_str()
            ),
            (Some("finished"), Some("capture_stopped"), Some("capture_stopped"))
        );
        // A new attempt takes the rank and is watched again.
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 5001)));
        dog.stream_opened(&key(0), at(t0, 5002));
        dog.batch(&key(0), 2, Some(0), Some(1), at(t0, 5003));
        let entry = &dog.statuses(at(t0, 5004), true)["run"]["ranks"][0];
        assert_eq!(entry["state"], "active");
        assert!(entry.get("capture_stopped").is_none());
    }

    #[test]
    fn w2_a_stopped_capture_beside_an_active_rank_is_degraded_with_no_progress_incident() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in [0, 1] {
            dog.stream_opened(&key(rank), t0);
            dog.heartbeat(&key(rank), "train", 5.0, Some(0), None, t0);
            dog.batch(&key(rank), 0, Some(9), Some(2), at(t0, 1));
        }
        dog.capture_stopped(&key(1), "writer_behind", at(t0, 2));
        dog.heartbeat(&key(1), "train", 5.0, Some(10), None, at(t0, 20));
        dog.batch(&key(0), 0, Some(19), Some(2), at(t0, 20));
        let status = &dog.statuses(at(t0, 21), true)["run"];
        assert_eq!(status["summary"], "degraded");
        assert!(status["incidents"].as_array().unwrap().is_empty(), "{status}");
    }

    // Contract 1 (RS05): ownership by the order, not by number.

    #[test]
    fn w2_the_stores_order_owns_the_rank_over_a_restored_status_and_late_rows_are_counted() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        assert!(dog.attempt_seen(&key(0), 900, t0));
        dog.batch(&key(0), 900, Some(100), Some(1), at(t0, 10));
        let before_b = dog.statuses(at(t0, 11), true)["run"].clone();
        // A restart from a status written before B's claim, with the store's order [900, 2].
        let now = Instant::now();
        let again = restarted(&before_b, 60, now);
        let mut order = AttemptOrder::default();
        order.place_claim(900, 0);
        order.place_claim(2, 0);
        order.on_disk = true;
        again.load_order(&key(0), order, now);
        let entry = &again.statuses(now, true)["run"]["ranks"][0];
        assert_eq!(
            (&entry["attempt"], &entry["last_step"], &entry["attempt_without_steps"]),
            (&json!(2), &json!(null), &json!(true))
        );
        assert_eq!(entry["severity"], json!(null));
        // A's late step: stored, counted, not progress; A's beat is not taken.
        assert!(!again.attempt_seen(&key(0), 900, now));
        again.superseded(&key(0), 1, now);
        again.batch(&key(0), 900, Some(101), Some(1), now);
        let entry = &again.statuses(now, true)["run"]["ranks"][0];
        assert_eq!(
            (&entry["attempt"], &entry["last_step"], &entry["superseded_rows"]),
            (&json!(2), &json!(null), &json!(1))
        );
        // B's first row.
        again.stream_opened(&key(0), now);
        again.batch(&key(0), 2, Some(30), Some(1), now);
        let entry = &again.statuses(now, true)["run"]["ranks"][0];
        assert_eq!(
            (&entry["attempt"], &entry["last_step"], entry["state"].as_str()),
            (&json!(2), &json!(30), Some("active"))
        );
        assert_eq!(again.statuses(now, true)["run"]["restart"][0]["superseded_rows"], 1);
    }

    #[test]
    fn w2_a_stream_of_an_earlier_attempt_that_closes_cleanly_does_not_finish_the_rank() {
        // RS01's open case: B's first beat while A's stream is still open, then A's clean close.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        assert!(dog.attempt_seen(&key(0), 1, t0));
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 10)));
        // `Ingest` finds the open stream named attempt 1, which no longer owns the rank.
        dog.stream_superseded(&key(0), at(t0, 10));
        assert_eq!(states(&dog, at(t0, 11)), ["reconnecting"]);
        // The start window (600 s with config(60)) from the beat at 10 s, then lost.
        assert_eq!(states(&dog, at(t0, 609)), ["reconnecting"], "under the start window");
        assert_eq!(states(&dog, at(t0, 611)), ["lost"]);
    }

    #[test]
    fn w2_a_new_attempt_whose_rows_come_before_its_first_beat_still_owns_the_rank() {
        // A sender that names no `sender_attempt` (every SDK before Nov 19, 2026): attempt 1 is
        // claimed and steps; the job starts again as attempt 2, and its rows reach the server before
        // any beat naming it (its first beat was lost in an outage the stream outlived). On
        // `66b52d7` attempt 2 owned the rank; it must still.
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        assert!(dog.attempt_seen(&key(0), 1, t0));
        dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 10));
        dog.batch(&key(0), 2, Some(30), Some(1), at(t0, 20));
        assert!(dog.attempt_seen(&key(0), 2, at(t0, 21)));
        let entry = &dog.statuses(at(t0, 22), true)["run"]["ranks"][0];
        assert_eq!(
            (&entry["attempt"], &entry["last_step"], entry["state"].as_str()),
            (&json!(2), &json!(30), Some("active"))
        );
    }

    // L30 (wave AE, contract section 6): rows not stored because their step was not newer.

    #[test]
    fn the_counts_of_rows_not_newer_are_on_the_entry_and_in_restart_only_above_zero_and_survive_a_restart() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
        dog.not_newer(&key(0), 0, at(t0, 1));
        dog.late_confirmed(&key(0), 0, at(t0, 1));
        let status = dog.statuses(at(t0, 2), true)["run"].clone();
        for (place, value) in [("entry", &status["ranks"][0]), ("restart", &status["restart"][0])] {
            assert!(
                value.get("rows_not_newer").is_none() && value.get("late_steps_confirmed").is_none(),
                "{place}: {value}"
            );
        }
        dog.not_newer(&key(0), 3, at(t0, 3));
        dog.not_newer(&key(0), 2, at(t0, 3));
        dog.late_confirmed(&key(0), 1, at(t0, 3));
        let status = dog.statuses(at(t0, 4), true)["run"].clone();
        for value in [&status["ranks"][0], &status["restart"][0]] {
            assert_eq!(
                (&value["rows_not_newer"], &value["late_steps_confirmed"]),
                (&json!(5), &json!(1)),
                "{value}"
            );
        }
        let now = Instant::now();
        let again = restarted(&status, 60, now);
        again.not_newer(&key(0), 1, now);
        let entry = &again.statuses(now, true)["run"]["ranks"][0];
        assert_eq!(
            (&entry["rows_not_newer"], &entry["late_steps_confirmed"]),
            (&json!(6), &json!(1)),
            "{entry}"
        );
    }

    // Wave AL, section 4.5 (lane AL-2′): scalar-only rows not stored because their `seq` was not newer.

    #[test]
    fn scalars_not_newer_is_on_the_entry_and_in_restart_only_above_zero_survives_a_restart_and_is_no_progress() {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
        dog.scalars_not_newer(&key(0), 0, at(t0, 1));
        let status = dog.statuses(at(t0, 2), true)["run"].clone();
        for (place, value) in [("entry", &status["ranks"][0]), ("restart", &status["restart"][0])] {
            assert!(value.get("scalars_not_newer").is_none(), "{place}: {value}");
        }
        dog.scalars_not_newer(&key(0), 2, at(t0, 30));
        let status = dog.statuses(at(t0, 31), true)["run"].clone();
        for value in [&status["ranks"][0], &status["restart"][0]] {
            assert_eq!(value["scalars_not_newer"], json!(2), "{value}");
            assert!(value.get("rows_not_newer").is_none(), "{value}");
        }
        let entry = &status["ranks"][0];
        assert_eq!(entry["last_step"], json!(9), "{entry}");
        assert_eq!(
            entry["seconds_since_progress"],
            json!(30.0),
            "a scalar row is no progress: {entry}"
        );
        let now = Instant::now();
        let again = restarted(&status, 60, now);
        again.scalars_not_newer(&key(0), 1, now);
        let entry = &again.statuses(now, true)["run"]["ranks"][0];
        assert_eq!(entry["scalars_not_newer"], json!(3), "{entry}");
    }
}
