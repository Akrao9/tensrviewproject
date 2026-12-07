"""The rules over each step's outcome: a step the optimizer skipped, and who skipped it (`skipped_by`,
`skipped_updates`), a partial step, loss-scale trouble, repeated step numbers, a learning rate changed at a resume
(`resume_lr_change`), and non-finite values (`non_finite`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`. It must not
import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

from .evidence_system import _number as _finite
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
    or the loss scale below SCALE_FLOOR. Needs `step_skipped` and `grad_scale`, recorded with
    `init(..., scaler=)`.

    Only a skip the scaler confirmed counts (`step_skipped_by` `scaler` or `both`, or no such
    key: STEP_AND_EVIDENCE_CONTRACT.md, section 1, as the author amended it). A skip only the
    caller reported never adds a skip. With the scaler's outcome unknown (no `scaler_applied`)
    it is passed over: it neither adds to the streak nor ends it, and is in neither
    `skipped_steps` nor `recorded_steps`, so a streak can span more training steps than it
    counts. Where the SDK observed the scaler apply that update (`scaler_applied: true`) it ends
    the streak, as a recorded applied update does, and counts in `recorded_steps`. A loss scale recorded on a caller's skip is still read against SCALE_FLOOR,
    and raises with reason `scale` and the skip counts unchanged.

    A step on which the scaler skipped some optimizers and applied others (`partial_step`,
    WAVE_AE_CONTRACT.md, section 4, amending section 1 of STEP_AND_EVIDENCE_CONTRACT.md on the
    author's word) is counted once in `recorded_steps`, not in `skipped_steps`, and apart as
    `partial_steps`; an update occurred, so it ends the streak of fully skipped updates. The
    incident carries `partial_steps` only when it is above zero."""
    return _LossScale().feed(sorted(records, key=lambda r: r["step"])).result()


class _LossScale:
    """`_loss_scale_judged`'s state, fed records in step order: the streak and counts so far and
    the first incident."""

    __slots__ = ("streak", "skipped", "total", "partial", "first")

    def __init__(self) -> None:
        self.streak, self.skipped, self.total, self.partial = 0, 0, 0, 0
        self.first: dict[str, Any] | None = None

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_LossScale":
        run, floor = SCALE_SKIP_RUN, SCALE_FLOOR
        for record in records:
            if "step_skipped" not in record:
                continue
            by = skipped_by(record)
            if by == "caller" and record.get("scaler_applied") is True:
                self.total += 1  # the scaler applied this update: observed, and the streak ends
                self.streak = 0
            elif partial_step(record):
                self.total += 1  # some optimizers' updates were applied: counted apart, and the streak ends
                self.partial += 1
                self.streak = 0
            elif by != "caller":
                self.total += 1
                self.skipped += by is not None
                self.streak = self.streak + 1 if by is not None else 0
            scale = _finite(record.get("grad_scale"))
            streak = self.streak
            if self.first is None and (streak >= run or (scale is not None and scale < floor)):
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
        self.twice: set[int] = set()  # steps written more than once by one attempt
        self.attempts: dict[Any, dict[Any, set[int]]] = {}  # rank -> attempt -> steps, attempts as they appear
        self.lowest: dict[tuple[Any, Any], int] = {}  # (rank, attempt) -> its first step
        self.shared: set[int] = set()  # steps a restarted numbering wrote again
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
            order = list(steps)  # in the order they first appear (contract 1)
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

RESUME_LR_TOLERANCE = 1e-6  # relative; the same scheduler restored gives the same value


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
        self.history: dict[int, tuple[list[float], Any]] = {}  # step -> (learning rate, attempt)
        self.changes: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []

    def row(self, attempt: Any, step: int, lr: list[float] | None, placed: Mapping[str, Any] | None = None) -> None:
        """`placed`: `{"step", "from"}`, the step a checkpoint loaded on this row inside the attempt resumes at
        (`ResumeState.placed`, lane H1: a recorded save it repeats, or its `global_step`), where the rate is compared
        with the history's as at a resume."""
        if self.attempt is _NO_ATTEMPT:
            self.attempt, self.run_start, self.first_lr = attempt, step, lr
        elif attempt == self.attempt and placed is not None:
            before = {k: v for k, v in self.history.items() if k < step}
            result = _compare_resume(before, lr, int(placed["step"]), self.first_lr)
            if isinstance(result, str):
                self._skip(step, result)
            elif result is not None and result["basis"] == "extrapolated" and not result["equals_first_lr"]:
                self._skip(step, "the history recorded no learning rate at the step the load resumes at, so it"
                           " cannot be compared there", expected_lr=result["expected_lr"], resumed_lr=result["resumed_lr"])
            elif result is not None:
                self.changes.append({"step": step, "rank": self.rank, "attempt": attempt, "inside": True,
                                     "position": dict(placed), **result})
        elif attempt != self.attempt:
            # A later attempt: this row is its first step.
            self.attempt, resumed_at = attempt, step
            if resumed_at > self.run_start:
                result = _compare_resume(self.history, lr, resumed_at, self.first_lr)
                if isinstance(result, str):
                    self._skip(resumed_at, result)
                elif result is not None and result["basis"] == "extrapolated" and not result["equals_first_lr"]:
                    self._skip(
                        resumed_at,
                        "the earlier attempts ended before the resume step, so the learning rate cannot be"
                        " compared at the same step; a schedule that changes there looks the same",
                        expected_lr=result["expected_lr"], resumed_lr=result["resumed_lr"],
                    )
                elif result is not None:
                    self.changes.append({"step": resumed_at, "rank": self.rank, "attempt": attempt, **result})
            # This attempt rolls back whatever earlier attempts recorded from its first step on.
            self.history = {k: v for k, v in self.history.items() if k < resumed_at}
        if lr is not None:
            self.history[step] = (lr, attempt)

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
        self.keyed = False  # whether a record carried `step_skipped_by`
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


class _NonFinite:
    """The `non_finite` rule: the first step where a layer statistic or gradient norm is NaN or Inf.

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
            bad_layers = [
                name
                for name, stats in layer_entries(record)  # every field of each layer that is an object
                if any(_is_non_finite(v) for v in stats.values())
            ]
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
