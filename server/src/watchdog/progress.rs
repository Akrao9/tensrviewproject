//! How one rank's progress is judged ([`Progress`]'s methods: its state, thresholds, heartbeats, pauses, carry across a
//! restart) and the words for it: the stream's state ([`Stream`]), the rank's state ([`RankState`]), its pauses
//! ([`Pauses`]), its end ([`RankEnd`], [`StreamClose`]), a folder's look at its beat file ([`FolderBeat`]), and the clock
//! helpers its rules share. [`Progress`] and the beat clock it holds stay in the parent, whose table of every rank
//! ([`Watchdog`]) reads and writes their fields. This module may use the parent's limits, defaults and configuration
//! ([`WatchdogConfig`]) and the places of refused batches read from a carry ([`let_go`](super::let_go)); nothing here
//! calls into the table.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::let_go::refusals;
use super::{
    BeatClock, Progress, WatchdogConfig, CAPTURE_REASON_CHARS, CRITICAL_THRESHOLDS, GAPS_KEPT, HEARTBEAT_MIN_STALE,
    HEARTBEAT_STALE_INTERVALS, OTHER_PHASES, PHASES_KEPT, PHASE_ROUNDING, TRAIN,
};
use crate::storage::AttemptOrder;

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
    pub(super) fn add(&mut self, other: &Pauses) {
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
pub(super) fn pauses_of<'a>(pauses: &'a mut BTreeMap<String, Pauses>, phase: &str) -> &'a mut Pauses {
    let named = pauses.len() - usize::from(pauses.contains_key(OTHER_PHASES));
    let phase = if phase == OTHER_PHASES || pauses.contains_key(phase) || named < PHASES_KEPT {
        phase
    } else {
        OTHER_PHASES
    };
    pauses.entry(phase.to_string()).or_default()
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

    pub(super) fn read(value: &Value, ours: bool) -> Option<Self> {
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

impl Progress {
    pub(super) fn new(now: Instant) -> Self {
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
    pub(super) fn owner(&self) -> i64 {
        self.order.newest().unwrap_or(self.attempt)
    }

    /// `attempt` owns the rank from `now`: the job was started again. The status shows it at once
    /// with no step (`last_step` null and `attempt_without_steps`, decided Nov 19, 2026; until then
    /// the earlier attempt's last step stayed and its late rows raised it), and the rank is judged
    /// as one before its first step, from now, until the attempt stores a batch. A rank the server
    /// knew nothing of yet just takes the attempt.
    pub(super) fn take_attempt(&mut self, attempt: i64, now: Instant, window: Duration) {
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
    pub(super) fn leave_earlier_attempt(&mut self, now: Instant, window: Duration) -> bool {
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

    pub(super) fn heartbeat_age(&self, now: Instant) -> Option<f64> {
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
    pub(super) fn quiet_seconds(&self, state: RankState, now: Instant) -> f64 {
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
    pub(super) fn critical_after(&self, state: RankState, config: &WatchdogConfig) -> f64 {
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
    pub(super) fn held_as(&self, state: RankState) -> Option<RankState> {
        self.held
            .filter(|_| matches!(state, RankState::Reconnecting | RankState::Lost))
            .map(|(was, _)| was)
    }

    pub(super) fn disconnected_seconds(&self, now: Instant) -> Option<f64> {
        match self.stream {
            Stream::Open => None,
            _ => Some(now.saturating_duration_since(self.last_change).as_secs_f64()),
        }
    }

    /// A heartbeat from the rank's own process, or a beat seen in its beat file: it is alive, in `phase`.
    /// Leaving a phase other than training records how long it lasted.
    pub(super) fn heartbeat(
        &mut self,
        phase: &str,
        interval_seconds: f64,
        work: Option<i64>,
        stack: Option<Value>,
        now: Instant,
    ) {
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
    pub(super) fn stop_capture(&mut self, reason: &str, step: StoppedAt, now: Instant) {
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
    pub(super) fn settle(&mut self, now: Instant, config: &WatchdogConfig) {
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
    pub(super) fn carry(&self, rank: i32, now: Instant) -> Value {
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
    pub(super) fn restored(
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
pub(super) fn later(now: Instant, window: Duration) -> Instant {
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
pub(super) fn ago(now: Instant, seconds: f64) -> Instant {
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
