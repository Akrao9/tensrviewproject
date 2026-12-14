"""The rules over each step's outcome: a step the optimizer skipped, and who skipped it (`skipped_by`,
`skipped_updates`), a partial step, loss-scale trouble, repeated step numbers, a learning rate changed at a resume
(`resume_lr_change`), and non-finite values (`non_finite`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`. It must not
import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Iterable, Mapping

from .evidence_system import _number as _finite
from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead
from .evidence_common import SCALE_FLOOR, SCALE_SKIP_RUN, _is_non_finite, _lr_list, _object, layer_entries


SKIPPED_BY = ("caller", "scaler", "both")


def skipped_by(record: Mapping[str, Any]) -> str | None:
    """Who reported that a record's update was skipped (STEP_AND_EVIDENCE_CONTRACT.md, section 1):
    `caller` (`session.step(skipped=True)`), `scaler` (the loss scaler given to `init`) or
    `both`; None when the update was not skipped. A skipped record without `step_skipped_by`
    was written before the key, when only a scaler could write it, and is read as `scaler`; so
    is a value that is not one of the three."""
    if not record.get("step_skipped"):
        return None
    by = record.get("step_skipped_by")
    return by if by in SKIPPED_BY else "scaler"


def partial_step(record: Mapping[str, Any]) -> bool:
    """Whether a record is a step on which the scaler skipped some optimizers and applied others
    (WAVE_AE_CONTRACT.md, section 4): a skip the scaler confirmed (`skipped_by` `scaler` or
    `both`) whose `step_skipped_part` is `{"skipped": n, "of": m}`, two whole numbers with
    0 < n < m. The key is the scaler's verdict, so on a skip only the caller reported, and on an
    applied step, it says nothing; a key that states no mixed outcome (every optimizer skipped,
    none, or not two counts) leaves the record a full skip."""
    if skipped_by(record) not in ("scaler", "both"):
        return False
    part = record.get("step_skipped_part")
    if not isinstance(part, Mapping):
        return False
    skipped, of = part.get("skipped"), part.get("of")
    return type(skipped) is int and type(of) is int and 0 < skipped < of


PARTIAL_STEP_WORDS = "{n} step(s) on which the scaler skipped some optimizers and applied others"


def _loss_scale_judged(records: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """The `loss_scale_trouble` rule over `records` in step order: its incident, and the rule's own counters
    after the last record: `{"recorded_steps", "skipped_steps", "streak"}`, as the behaviour cases'
    `counters_at_end` states them whether or not anything was raised, and `partial_steps` after them only
    when it is above zero (WAVE_AE_CONTRACT.md, section 4). `RankJudge` feeds `_LossScale` itself.

    The incident is the first step where mixed-precision loss scaling is in trouble:
    SCALE_SKIP_RUN or more consecutive scaler-confirmed skips among observations judged by this rule,
    a nonpositive loss scale, or a positive scale below SCALE_FLOOR after a higher recorded scale in
    any attempt. Needs `step_skipped` and `grad_scale`, recorded with `init(..., scaler=)`.

    A scale of zero or below raises at its own record and needs no higher scale before it: a tiny positive
    `init_scale` (1e-50) is recorded as 0 on the first step, and that first update left the weights NaN in a
    CPU loop (the recheck of Dec 14, 2026).

    A positive scale below SCALE_FLOOR that never fell (constant, or rising from the first scale recorded) is the
    user's setting, not trouble, and raises nothing (since Dec 13, 2026): PyTorch's `GradScaler` takes any
    positive `init_scale`, and one started at 0.5 that applies every update read unhealthy at step 0 before
    (the audit of Dec 13, 2026). Such a scale shows in the `grad_scale` series every reader gives. A scale
    that fell below SCALE_FLOOR from a higher one recorded earlier, a resume's included, raises as before,
    with reason `scale`; so does a fall while already below it (0.5 to 0.25).

    Only a skip the scaler confirmed counts (`step_skipped_by` `scaler` or `both`, or no such
    key: STEP_AND_EVIDENCE_CONTRACT.md, section 1, as the author amended it). A skip only the
    caller reported never adds a skip. With the scaler's outcome unknown (no `scaler_applied`)
    it is passed over: it neither adds to the streak nor ends it, and is in neither
    `skipped_steps` nor `recorded_steps`, so a streak can span more training steps than it
    counts. Where the SDK observed the scaler apply that update (`scaler_applied: true`) it ends
    the streak, as a recorded applied update does, and counts in `recorded_steps`. The same scale checks
    apply on a caller's skip, with reason `scale` and the skip counts unchanged.

    A step on which the scaler skipped some optimizers and applied others (`partial_step`,
    WAVE_AE_CONTRACT.md, section 4, amending section 1 of STEP_AND_EVIDENCE_CONTRACT.md on the
    author's word) is counted once in `recorded_steps`, not in `skipped_steps`, and apart as
    `partial_steps`; an update occurred, so it ends the streak of fully skipped updates. The
    incident carries `partial_steps` only when it is above zero."""
    return _LossScale().feed(sorted(records, key=lambda r: r["step"])).result()


class _LossScale:
    """`_loss_scale_judged`'s state, fed records in step order: the streak and counts so far and
    the first incident."""

    __slots__ = ("streak", "skipped", "total", "partial", "first", "high")

    def __init__(self) -> None:
        self.streak, self.skipped, self.total, self.partial = 0, 0, 0, 0
        self.first: dict[str, Any] | None = None
        self.high: float | None = None

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_LossScale":
        run, floor = SCALE_SKIP_RUN, SCALE_FLOOR
        for record in records:
            if "step_skipped" not in record:
                continue
            by = skipped_by(record)
            if by == "caller" and record.get("scaler_applied") is True:
                self.total += 1
                self.streak = 0
            elif partial_step(record):
                self.total += 1
                self.partial += 1
                self.streak = 0
            elif by != "caller":
                self.total += 1
                self.skipped += by is not None
                self.streak = self.streak + 1 if by is not None else 0
            scale = _finite(record.get("grad_scale"))
            streak = self.streak
            bad_scale = scale is not None and (
                scale <= 0 or (scale < floor and self.high is not None and scale < self.high)
            )
            if scale is not None and (self.high is None or scale > self.high):
                self.high = scale
            if self.first is None and (streak >= run or bad_scale):
                self.first = {
                    "kind": "loss_scale_trouble",
                    "step": int(record["step"]),
                    "consecutive_skips": streak,
                    "grad_scale": scale,
                    "reason": "skips" if streak >= run else "scale",
                }
        return self

    def result(self) -> tuple[dict[str, Any] | None, dict[str, int]]:
        partial_count = {"partial_steps": self.partial} if self.partial else {}
        first = None
        if self.first is not None:
            first = {**self.first, "skipped_steps": self.skipped, "recorded_steps": self.total, **partial_count}
        return first, {"recorded_steps": self.total, "skipped_steps": self.skipped, "streak": self.streak,
                       **partial_count}

class _RepeatedSteps:
    """`repeated_steps`: step numbers recorded more than once, as after a resume without `start_step`.

    Every attempt is read. A later attempt that starts after the run's first step resumed from a
    checkpoint, and the steps it writes again are expected. One that starts at the run's first step
    again restarted the numbering, and the steps it shares with earlier attempts are reported. So is
    a step written twice within one attempt.

    The state, fed every attempt's records in the order they were written.

    Kept per step: how often each (rank, attempt, step) was written, and each attempt's steps. The
    steps a restarted numbering repeats are kept up to date as rows come; when an attempt appears or
    the first step of an attempt moves earlier (which can change which attempts restarted the
    numbering), they are worked out again from the steps kept at the next `result`."""

    __slots__ = ("seen", "twice", "attempts", "lowest", "shared", "stale")

    def __init__(self) -> None:
        self.seen: dict[tuple[Any, Any, int], int] = {}
        self.twice: set[int] = set()
        self.attempts: dict[Any, dict[Any, set[int]]] = {}
        self.lowest: dict[tuple[Any, Any], int] = {}
        self.shared: set[int] = set()
        self.stale = False

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_RepeatedSteps":
        seen, attempts, lowest = self.seen, self.attempts, self.lowest
        for record in records:
            rank, attempt, step = record.get("rank", 0), record.get("attempt", 0), int(record["step"])
            key = (rank, attempt, step)
            count = seen.get(key, 0) + 1
            seen[key] = count
            if count > 1:
                self.twice.add(step)
                continue
            steps = attempts.setdefault(rank, {})
            if attempt not in steps:
                steps[attempt] = set()
                self.stale = True
            if step < lowest.get((rank, attempt), step + 1):
                if (rank, attempt) in lowest:
                    self.stale = True
                lowest[(rank, attempt)] = step
            steps[attempt].add(step)
            if self.stale:
                continue
            order = list(steps)
            start = lowest[(rank, order[0])]
            place = order.index(attempt)
            restarted = [a for a in order[1:] if lowest[(rank, a)] <= start]
            if attempt in restarted and any(step in steps[a] for a in order[:place]):
                self.shared.add(step)
            if any(step in steps[a] for a in restarted if order.index(a) > place):
                self.shared.add(step)
        return self

    def _work_out(self) -> None:
        shared: set[int] = set()
        for steps in self.attempts.values():
            order = list(steps)
            start = min(steps[order[0]])
            earlier = set(steps[order[0]])
            for attempt in order[1:]:
                if min(steps[attempt]) <= start:
                    shared |= steps[attempt] & earlier
                earlier |= steps[attempt]
        self.shared, self.stale = shared, False

    def result(self) -> dict[str, Any] | None:
        if self.stale:
            self._work_out()
        repeated = sorted(self.twice | self.shared)
        if not repeated:
            return None
        return {"kind": "repeated_steps", "step": repeated[0], "repeated": len(repeated),
                "steps": repeated[:20]}

RESUME_LR_TOLERANCE = 1e-6


def _lr_values(record: Mapping[str, Any]) -> list[float] | None:
    """A record's learning rates, `_lr_list`'s: an `lr` that is not a list (`0.001`) is none (BUG-12)."""
    return _lr_list(record)


_NO_ATTEMPT = object()


class _ResumeLr:
    """`resume_lr_change`: where a resumed attempt's learning rate differs from the run's history.

    Every attempt is read. At the first step S of each later attempt that resumed from a
    checkpoint (it starts after the run's first step, so a restart of the numbering is left to `repeated_steps`), the learning rate is
    compared with the run's history as it stood before that attempt, which is every earlier
    attempt with each rollback applied:

    - `same_step`: the history has step S, because an earlier attempt ran past the
      checkpoint. The two values come from the same step, so any difference is reported.
    - `extrapolated`: it does not, as after a hard kill that lost the last steps. The
      history's last values are continued along their recent slope. A scheduler that
      legitimately changes at S looks the same as a reset, so this basis reports only the
      distinctive case, a resumed value equal to the run's first learning rate while the
      history is elsewhere (warmup starting over). Any other difference goes into
      `not_checked` with its numbers.

    A difference is an observation, not a verdict: some restarts change the schedule on
    purpose, and a record cannot show the intent. A resume with no learning rate recorded
    on either side is added to `not_checked`.

    A skipped update before the resume (Dec 14, 2026): frameworks disagree on whether the scheduler moves on a step
    whose update was skipped. The Hugging Face Trainer (`if not self.accelerator.optimizer_step_was_skipped` before
    `lr_scheduler.step()` in `_inner_training_loop`), Accelerate's `AcceleratedScheduler.step` (it returns when any
    of its optimizers' `step_was_skipped`) and DeepSpeed's `_take_model_step` (the scheduler steps only when the
    optimizer did not overflow) hold it; Lightning's `_update_learning_rates` steps it after every batch whatever the
    AMP plugin's `scaler.step` did, and a hand-written loop that calls `scheduler.step()` after `scaler.step()` moves
    it too (PyTorch warns only when the very first update was skipped). Where the step reading lists an extrapolated
    resume under `not_checked`, the history is read again as a function of the updates applied
    (`_continues_by_updates`), and the resume continues the run when that reading fits the records before it and the
    resumed rate lies on it. It fits only when the records show it: a skipped step whose next step kept its rate
    while the rate moved, the same way in each group, on each of the two applied steps before the skip and the two
    after it, all six steps of the skip's attempt (`_held_kinds`), for every kind of skip (`caller`, `scaler`,
    `both`) that lies between the extrapolation's first step and the resume; every applied step among the steps read
    moved the rate; and no skipped step before the resume was followed by a rate that moved. A schedule flat for two
    steps or more (a stair, a constant) or turning at the skip cannot show that, so a rate held across a skip there
    leaves the entry, as do a partial step, a caller's skip the scaler was seen to apply, a skip whose `extra_json`
    was not read, or a step not recorded between the extrapolation's first step and the resume, which leave the
    update count unknown. A reading chosen this way never raises and never takes back a change: a rate reset to the run's first, or one that differs at the same step, is raised as before, and a
    resume the update reading cannot judge is listed as before.

    A checkpoint loaded inside an attempt is compared too, at the step it resumes at, where that step is known exactly
    (`data_checks.ResumeState.placed`: a save of this run the load is, or the checkpoint's `global_step`; lane H1).

    The state for one rank, fed its rows attempt by attempt in the order the attempts first appear,
    each attempt's steps in order and each once (`row`). Kept per step: the learning rate of the run's history as it stands (every earlier attempt with each rollback
    applied, and the attempt being read). `skipped` holds the rank's `not_checked` entries. A row of a later attempt
    is a resume; a row inside an attempt given `placed` is a checkpoint load there (lane H1)."""

    def __init__(self, rank: Any) -> None:
        self.rank = rank
        self.attempt: Any = _NO_ATTEMPT
        self.run_start = 0
        self.first_lr: list[float] | None = None
        self.history: dict[int, tuple[list[float], Any]] = {}
        self.outcomes: dict[int, tuple[str, Any]] = {}
        self.changes: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []

    def row(self, attempt: Any, step: int, lr: list[float] | None, placed: Mapping[str, Any] | None = None,
            outcome: str = "applied") -> None:
        """`placed`: `{"step", "from"}`, the step a checkpoint loaded on this row inside the attempt resumes at
        (`ResumeState.placed`, lane H1: a recorded save it repeats, or its `global_step`), where the rate is compared
        with the history's as at a resume. `outcome`: the row's update, `update_outcome`'s."""
        if self.attempt is _NO_ATTEMPT:
            self.attempt, self.run_start, self.first_lr = attempt, step, lr
        elif attempt == self.attempt and placed is not None:
            before = {k: v for k, v in self.history.items() if k < step}
            at = int(placed["step"])
            result = _compare_resume(before, lr, at, self.first_lr)
            if isinstance(result, str):
                self._skip(step, result)
            elif result is not None and result["basis"] == "extrapolated" and not result["equals_first_lr"]:
                if not _continues_by_updates(before, {k: v for k, v in self.outcomes.items() if k < step}, lr, at):
                    self._skip(step, "the history recorded no learning rate at the step the load resumes at, so it"
                               " cannot be compared there", expected_lr=result["expected_lr"],
                               resumed_lr=result["resumed_lr"])
            elif result is not None:
                self.changes.append({"step": step, "rank": self.rank, "attempt": attempt, "inside": True,
                                     "position": dict(placed), **result})
        elif attempt != self.attempt:
            self.attempt, resumed_at = attempt, step
            if resumed_at > self.run_start:
                result = _compare_resume(self.history, lr, resumed_at, self.first_lr)
                if isinstance(result, str):
                    self._skip(resumed_at, result)
                elif result is not None and result["basis"] == "extrapolated" and not result["equals_first_lr"]:
                    if not _continues_by_updates(self.history, self.outcomes, lr, resumed_at):
                        self._skip(
                            resumed_at,
                            "the earlier attempts ended before the resume step, so the learning rate cannot be"
                            " compared at the same step; a schedule that changes there looks the same",
                            expected_lr=result["expected_lr"], resumed_lr=result["resumed_lr"],
                        )
                elif result is not None:
                    self.changes.append({"step": resumed_at, "rank": self.rank, "attempt": attempt, **result})
            self.history = {k: v for k, v in self.history.items() if k < resumed_at}
            self.outcomes = {k: v for k, v in self.outcomes.items() if k < resumed_at}
        if lr is not None:
            self.history[step] = (lr, attempt)
        self.outcomes[step] = (outcome, attempt)

    def _skip(self, step: int, reason: str, **numbers: Any) -> None:
        self.skipped.append({"check": "resume_lr", "step": step, "rank": self.rank, "reason": reason, **numbers})


def resume_lr_incident(changes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """`resume_lr_change`'s incident from every rank's changes (`_ResumeLr`)."""
    if not changes:
        return None
    changes = sorted(changes, key=lambda c: c["step"])
    return {
        "kind": "resume_lr_change",
        "step": changes[0]["step"],
        "resumes": len(changes),
        "changes": copy.deepcopy(changes[:5]),
        "note": "an observation: some restarts change the schedule on purpose",
    }

def _compare_resume(
    history: dict[int, tuple[list[float], int]],
    new: list[float] | None,
    resumed_at: int,
    first_lr: list[float] | None,
) -> dict[str, Any] | str | None:
    """A change to report, a reason the resume cannot be checked, or None when it continues."""
    if new is None:
        return "no learning rate recorded in the resumed attempt"
    if not history:
        return "no learning rate recorded in the earlier attempts"
    if resumed_at in history:
        basis, (expected, source) = "same_step", history[resumed_at]
        slope_tolerance = 0.0
    else:
        recent = sorted(k for k in history if k < resumed_at)[-10:]
        if not recent:
            return "the earlier attempts recorded no learning rate before the resume step"
        last = recent[-1]
        expected, source = history[last]
        slope = [0.0] * len(expected)
        if len(recent) > 1 and len(history[recent[0]][0]) == len(expected):
            span = last - recent[0]
            slope = [(a - b) / span for a, b in zip(expected, history[recent[0]][0])]
            expected = [a + m * (resumed_at - last) for a, m in zip(expected, slope)]
        basis = "extrapolated"
        slope_tolerance = 0.5 * max((abs(m) for m in slope), default=0.0) * (resumed_at - last)
    differs = len(new) != len(expected) or any(
        abs(n - e) > max(RESUME_LR_TOLERANCE * abs(e), slope_tolerance) for n, e in zip(new, expected)
    )
    if not differs:
        return None
    resets = (
        first_lr is not None
        and len(first_lr) == len(new)
        and all(abs(n - f) <= RESUME_LR_TOLERANCE * abs(f) for n, f in zip(new, first_lr))
        and any(abs(e - f) > RESUME_LR_TOLERANCE * abs(f) for e, f in zip(expected, first_lr))
    )
    return {
        "previous_attempt": source,
        "basis": basis,
        "expected_lr": expected,
        "resumed_lr": new,
        "first_lr": first_lr,
        "equals_first_lr": resets,
    }


def update_outcome(record: Mapping[str, Any]) -> str:
    """What a record says of its step's update, as `_ResumeLr` reads the schedule by updates applied: `applied`, the
    kind of a whole skip (`skipped_by`'s `caller`, `scaler` or `both`), or `unknown` for a partial step (some
    optimizers applied, and a scheduler tied to them may have moved), for a caller's skip the scaler was seen to
    apply (`scaler_applied`), where whether an update happened is in doubt, and for a skip whose `extra_json` the
    store's reader could not read (`flight.ColumnsNotRead`), since who skipped and `step_skipped_part` travel there."""
    by = skipped_by(record)
    if by is None:
        return "applied"
    mark = record.get(COLUMNS_NOT_READ)
    if isinstance(mark, ColumnsNotRead) and "extra_json" in mark:
        return "unknown"
    if partial_step(record) or (by == "caller" and record.get("scaler_applied") is True):
        return "unknown"
    return by


def _lr_moved(before: list[float], after: list[float]) -> bool:
    """Whether a learning rate changed between two records: another number of groups, or a group that differs by more
    than `RESUME_LR_TOLERANCE` relative to the earlier value."""
    return len(before) != len(after) or any(
        abs(a - b) > RESUME_LR_TOLERANCE * abs(b) for b, a in zip(before, after))


def _held_kinds(
    history: Mapping[int, tuple[list[float], Any]], outcomes: Mapping[int, tuple[str, Any]], resumed_at: int,
) -> set[str] | None:
    """The kinds of skip the records before `resumed_at` show holding the schedule, or None when a skip moved it.

    A skipped step A whose next step B = A + 1 has a rate recorded on both, both before `resumed_at`, is a pair: B's
    rate equal to A's says the scheduler did not move on the skip, a different one that it did, and one that moved
    refutes the reading by updates for the whole run (also where B is a resumed attempt's first rate: refusing more is
    never reading healthier). A rate equal across the skip is also what a schedule flat there gives, so a held pair
    shows its kind only where the schedule is seen moving steadily on the updates around it:

    - all six steps from A - 2 to B + 2 are of A's attempt with their rates recorded, so a resumed attempt's first rate,
      which its resume is judged on, is never part of the proof;
    - A - 2, A - 1, B and B + 1 are applied and the rate moved on each of those four updates;
    - on those four updates each parameter group that moved moved the same way, every rise or every fall.

    A schedule in stairs of two steps or more cannot meet the second: it is flat on at least every other change, so at
    least two of the five changes from A - 2 to B + 2 are flat, and only A's is on a skip. A schedule that turns
    (a one-cycle or a triangle, flat for a step at its peak or trough) cannot meet the third: the flat step at a turn
    lies between a change one way and a change the other, so a group rises on one side of the skip and falls on the
    other. What can still meet all three is a schedule flat for exactly one step, on the skip, inside a stretch where
    it moves the same way on every other step; no common scheduler is shaped so."""
    def applied_change(k: int) -> list[float] | None:
        if outcomes.get(k, (None,))[0] != "applied" or not _lr_moved(history[k][0], history[k + 1][0]):
            return None
        return [after - before for before, after in zip(history[k][0], history[k + 1][0])]

    shown: set[str] = set()
    for a, (kind, attempt) in outcomes.items():
        b = a + 1
        if kind not in SKIPPED_BY or b >= resumed_at or a not in history or b not in history:
            continue
        if _lr_moved(history[a][0], history[b][0]):
            return None
        if any(k not in history or history[k][1] != attempt for k in range(a - 2, b + 3)):
            continue
        changes = [applied_change(k) for k in (a - 2, a - 1, b, b + 1)]
        if any(change is None for change in changes):
            continue
        if all(_one_way(group, history[a][0][g]) for g, group in enumerate(zip(*changes))):
            shown.add(kind)
    return shown


def _one_way(changes: Iterable[float], level: float) -> bool:
    """Whether a group's changes on the updates around a skip go one way: those larger than `RESUME_LR_TOLERANCE`
    relative to the group's rate at the skip are all rises or all falls."""
    signs = {change > 0 for change in changes if abs(change) > RESUME_LR_TOLERANCE * abs(level)}
    return len(signs) <= 1


def _moves_on_every_update(
    history: Mapping[int, tuple[list[float], Any]], outcomes: Mapping[int, tuple[str, Any]], span: range,
) -> bool:
    """Whether, among the steps read (`span`), every applied step whose next step of the same attempt has a rate
    recorded moved the rate. The reading by updates says the schedule moves on each update; an applied step that kept
    the rate is a flat in the schedule itself, and beside such a flat a rate held across a skip says nothing."""
    for k in span:
        if outcomes[k][0] != "applied" or k + 1 not in span or k not in history or k + 1 not in history:
            continue
        if history[k][1] == history[k + 1][1] and not _lr_moved(history[k][0], history[k + 1][0]):
            return False
    return True


def _continues_by_updates(
    history: Mapping[int, tuple[list[float], Any]],
    outcomes: Mapping[int, tuple[str, Any]],
    new: list[float] | None,
    resumed_at: int,
) -> bool:
    """Whether a resume the step reading could not judge continues the schedule read as a function of the updates
    applied (`_ResumeLr`'s docstring says when that reading fits).

    The steps are the extrapolation's own: the last ten with a rate recorded before `resumed_at`. Each is placed by
    the updates applied from the first of them, so every step from there to the resume must be recorded with an
    outcome that is `applied` or a whole skip, and at least one a skip, since with none the two readings are the
    same; every applied step among them must have moved the rate (`_moves_on_every_update`). The rate is continued
    along the slope from the first to the last of them, per update, to the updates applied before the resume, with the step reading's tolerance (`RESUME_LR_TOLERANCE` relative, or half the slope
    times the updates between); after a last step that was skipped no update comes between, so the resumed rate must
    equal the last one recorded."""
    recent = sorted(k for k in history if k < resumed_at)[-10:]
    if new is None or not recent:
        return False
    span = range(recent[0], resumed_at)
    if any(k not in outcomes or outcomes[k][0] not in ("applied", *SKIPPED_BY) for k in span):
        return False
    kinds = {outcomes[k][0] for k in span} - {"applied"}
    if not kinds:
        return False
    if not _moves_on_every_update(history, outcomes, span):
        return False
    shown = _held_kinds(history, outcomes, resumed_at)
    if shown is None or not kinds <= shown:
        return False
    updates, count = {}, 0
    for k in span:
        updates[k] = count
        count += outcomes[k][0] == "applied"
    first, last = recent[0], recent[-1]
    expected = list(history[last][0])
    slope = [0.0] * len(expected)
    if updates[last] > updates[first] and len(history[first][0]) == len(expected):
        slope = [(a - b) / (updates[last] - updates[first]) for a, b in zip(expected, history[first][0])]
    between = count - updates[last]
    expected = [a + m * between for a, m in zip(expected, slope)]
    tolerance = 0.5 * max((abs(m) for m in slope), default=0.0) * between
    return len(new) == len(expected) and all(
        abs(n - e) <= max(RESUME_LR_TOLERANCE * abs(e), tolerance) for n, e in zip(new, expected))


def _non_finite_gradients(record: Mapping[str, Any]) -> list[str]:
    """What is not finite among a record's gradient norms, as a `non_finite` incident names it:
    each parameter, else `<total>`, and `<total before clipping>`."""
    bad = [name for name, norm in _object(record, "grad_norms").items() if _is_non_finite(norm)]
    if _is_non_finite(record.get("grad_norm")) and not bad:
        bad.append("<total>")
    if _is_non_finite(record.get("clip_grad_norm")):
        bad.append("<total before clipping>")
    return bad


def skipped_updates(records: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """One rank's skipped updates by who reported them (STEP_AND_EVIDENCE_CONTRACT.md, section 1),
    the evidence's `skipped_updates`: `{"caller", "scaler", "both"}` counts, then `partial`, the
    steps on which the scaler skipped some optimizers and applied others (`partial_step`,
    WAVE_AE_CONTRACT.md, section 4), counted there and under no other name and only when above
    zero, with
    `non_finite_gradients` (`steps`, `first_step`, and `gradients` named at the first, as
    `non_finite` names them) only when a skip the caller reported, alone or with the scaler, had
    a gradient norm that was not finite. None unless a record carries `step_skipped_by`, so the
    evidence of a capture written before the key is what it was; there, a skip without the key
    counts as the scaler's (`skipped_by`). It raises nothing and changes no kind's verdict."""
    listed = sorted((r for r in records if isinstance(r, Mapping)), key=lambda r: r["step"])
    return _SkippedUpdates().feed(listed).result()


class _SkippedUpdates:
    """`skipped_updates`'s state, fed records in step order."""

    __slots__ = ("keyed", "counts", "partial", "kept")

    def __init__(self) -> None:
        self.keyed = False
        self.counts = dict.fromkeys(SKIPPED_BY, 0)
        self.partial = 0
        self.kept: dict[str, Any] | None = None

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_SkippedUpdates":
        counts = self.counts
        for record in records:
            self.keyed = self.keyed or "step_skipped_by" in record
            by = skipped_by(record)
            if by is None:
                continue
            if partial_step(record):
                self.partial += 1
            else:
                counts[by] += 1
            bad = _non_finite_gradients(record) if by in ("caller", "both") else []
            if bad:
                if self.kept is None:
                    self.kept = {"steps": 0, "first_step": int(record["step"]), "gradients": bad}
                self.kept["steps"] += 1
        return self

    def result(self) -> dict[str, Any] | None:
        if not self.keyed:
            return None
        kept = copy.deepcopy(self.kept)
        return {**self.counts, **({"partial": self.partial} if self.partial else {}),
                **({"non_finite_gradients": kept} if kept is not None else {})}


SUMMED_STATS = ("mean", "std")
LAYER_OVERFLOW_CHECK = "layer_overflow"
FLOAT32_MAX = 3.4028234663852886e38
OVERFLOW_PEAK = {"mean": FLOAT32_MAX / 2.0**63, "std": 0.5 * math.sqrt(FLOAT32_MAX / 2.0**63)}


def overflowed_stats(stats: Mapping[str, Any]) -> list[str]:
    """The statistics of one layer's record that overflowed on finite values: `mean` and `std` (SUMMED_STATS, summed
    in float32 by `torch.std_mean` on CUDA and Apple MPS) when not finite while `abs_max`, the largest magnitude of the
    same output, is a finite number at least OVERFLOW_PEAK for that statistic (FIX-overflow, Dec 13, 2026).

    A NaN or an infinity in the output makes `abs_max` NaN or infinite, so a finite one proves every value was finite.
    The peak bound is the arithmetic of a float32 sum over at most 2**63 values: a mean's sum reaches float32's largest
    value only if `abs_max` is at least 3.4e38 / 2**63 (3.7e19), and a spread's sum of squared deviations, each at
    most (2 * abs_max)**2, only if `abs_max` is at least half of sqrt(3.4e38 / 2**63) (3.0e9). Below it a statistic
    that is not finite cannot be an overflow and is raised. Measured on an Apple M1 Pro (PyTorch 2.15.0): 4,096 values
    of 1e35 give a std of 0 and a mean of inf on MPS, and 4,096 values of +-1e18 a mean of 0 and a std of inf."""
    peak = stats.get("abs_max")
    if isinstance(peak, bool) or not isinstance(peak, (int, float)) or _is_non_finite(peak):
        return []
    return [name for name in SUMMED_STATS if _is_non_finite(stats.get(name)) and abs(peak) >= OVERFLOW_PEAK[name]]


def _non_finite_layers(record: Mapping[str, Any]) -> list[str]:
    """The layers of a record that held a NaN or an infinity: a statistic not finite that is not one
    `overflowed_stats` excuses."""
    bad = []
    for name, stats in layer_entries(record):
        excused = overflowed_stats(stats)
        if any(_is_non_finite(v) for key, v in stats.items() if key not in excused):
            bad.append(name)
    return bad


class _LayerOverflow:
    """The `layer_overflow` entry of `not_checked`: the layers whose `mean` or `std` overflowed on finite values
    (`overflowed_stats`), each with the first step, the statistics and the `abs_max` (the finite peak) at that step,
    and how many records held one and the last step that did. The statistic is not judged there by the activation
    rules (they read only finite values) and is no `non_finite` value. The state: one entry per layer and two
    numbers, fed in step order like `_NonFinite`."""

    __slots__ = ("first", "steps", "last")

    def __init__(self) -> None:
        self.first: dict[str, dict[str, Any]] = {}
        self.steps = 0
        self.last: Any = None

    def feed(self, records: Iterable[Mapping[str, Any]]) -> None:
        for record in records:
            hit = False
            for name, stats in layer_entries(record):
                names = overflowed_stats(stats)
                if not names:
                    continue
                hit = True
                if name not in self.first:
                    self.first[name] = {"step": record["step"], "stats": names, "abs_max": stats["abs_max"]}
            if hit:
                self.steps += 1
                self.last = record["step"]

    def entry(self) -> dict[str, Any] | None:
        if not self.first:
            return None
        names = sorted(self.first)
        said = "; ".join(f"{name}: {' and '.join(self.first[name]['stats'])} at step {self.first[name]['step']}"
                         f" (abs_max {self.first[name]['abs_max']:.4g})" for name in names)
        return {
            "check": LAYER_OVERFLOW_CHECK,
            "coverage": "partial",
            "modules": names,
            "step": min(self.first[name]["step"] for name in names),
            "steps": self.steps,
            "last_step": self.last,
            "overflowed": copy.deepcopy(self.first),
            "reason": "a statistic summed in float32 overflowed on finite values (its abs_max, the largest magnitude"
                      " of the output, was finite), so it reads inf or nan, is not judged there and is no non_finite"
                      " value: " + said,
        }


class _NonFinite:
    """The `non_finite` rule: the first step where a value of a layer's output or a gradient norm is NaN or Inf. A
    layer's `mean` or `std` that overflowed on finite values (`overflowed_stats`) is not one; `_LayerOverflow`
    names it.

    A known false incident remains, on every device: a gradient norm is summed in float32 from its squares, so a
    finite gradient whose squares sum past 3.4e38 (a norm above about 1.8e19, such as 4,096 values of 1e18) is
    recorded as inf and raises this rule though no value is NaN or infinite. Such an incident names the parameter
    under `gradients` and no layer, with the loss and every `abs_max` finite. A float64 sum on CUDA cost +0.75%
    [+0.56%, +0.90%] of step time (SmolLM2-360M, RTX PRO 6000 Blackwell, Dec 13, 2026) and was not taken.

    On a skipped update (`step_skipped`, whoever reported it), Inf or NaN gradients are what
    the skip is for, so only activations are checked there: a layer statistic that is not
    finite is raised with no gradient named. A gradient that is not finite on a skip the caller
    reported is kept in the evidence's `skipped_updates` instead (STEP_AND_EVIDENCE_CONTRACT.md,
    section 1); the scaler's skips are counted in `_LossScale`.

    The state: the first record found, fed records in their order (lane AD11), which `RankJudge`
    gives in step order, records of one step in the order given (wave AJ, A6). Once one is found
    the records after it are not read."""

    __slots__ = ("found",)

    def __init__(self) -> None:
        self.found: dict[str, Any] | None = None

    def feed(self, records: Iterable[Mapping[str, Any]]) -> None:
        if self.found is not None:
            return
        for record in records:
            bad_layers = _non_finite_layers(record)
            bad_grads = [] if record.get("step_skipped") else _non_finite_gradients(record)
            if bad_layers or bad_grads:
                self.found = {
                    "kind": "non_finite",
                    "step": record["step"],
                    "layers": bad_layers,
                    "gradients": bad_grads,
                }
                return

    def result(self) -> dict[str, Any] | None:
        return copy.deepcopy(self.found)
