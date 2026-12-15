"""The stalled-weights rule (`detect_stalled_weights`): weights the optimizer left unchanged, with the
optimizer's ownership of them (`_optimizer_evidence`) and a stall of a weight held as a 16-bit float
(`below_precision`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_steps`. It must not import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Iterable, Mapping

from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead
from . import evidence_system as _ev_system
from . import evidence_common as _ev_common
from . import evidence_steps as _ev_steps


def _optimizer_evidence(ownership: Mapping[str, Any] | None, stalled: list[str]) -> dict[str, Any]:
    if not ownership:
        return {"state": "unknown", "reason": "not recorded by this capture"}
    if not isinstance(ownership, Mapping):
        return {"state": "unknown", "reason": "not readable"}
    if ownership.get("state") != "known":
        return {"state": "unknown", "reason": ownership.get("reason", "not established")}
    unheld = ownership.get("unheld", [])
    if not isinstance(unheld, list):
        return {"state": "unknown", "reason": "not readable"}
    unheld = {name for name in unheld if isinstance(name, str)}
    not_held = [name for name in stalled if name in unheld]
    return {"state": "known", "not_held": not_held[:20], "not_held_count": len(not_held),
            "held_count": len(stalled) - len(not_held)}


SIXTEEN_BIT_DTYPES = frozenset({"bfloat16", "float16"})
BELOW_PRECISION_SHOWN = "shown"
BELOW_PRECISION_INCIDENT = "incident"
BELOW_PRECISION_VALUES = (BELOW_PRECISION_SHOWN, BELOW_PRECISION_INCIDENT)
BELOW_PRECISION_REASON = "an update below the weight's 16-bit precision rounds away"


def _class_not_read(record: Mapping[str, Any]) -> bool:
    """Whether the record's `extra_json` could not be read from the store (`flight.ColumnsNotRead`): its
    `weight_dtypes` and `weights_unchanged_16bit` travel there, so whether its stalled parameters are held as 16-bit
    floats is not known."""
    mark = record.get(COLUMNS_NOT_READ)
    return isinstance(mark, ColumnsNotRead) and "extra_json" in mark


def _held_as_16bit(record: Mapping[str, Any]) -> bool | frozenset[str]:
    """Which of the record's stalled parameters are held as 16-bit floats (BF16 or float16): True when its
    `weight_dtypes` names only those dtypes (every trainable parameter is one), else the names its
    `weights_unchanged_16bit` lists (the capture writes it beside `weights_unchanged` when the dtypes are
    mixed). A record with neither, or with a value of another shape, names none: its stalls are judged as before."""
    dtypes = record.get("weight_dtypes")
    if isinstance(dtypes, Mapping) and dtypes and all(str(name) in SIXTEEN_BIT_DTYPES for name in dtypes):
        return True
    named = record.get("weights_unchanged_16bit")
    if isinstance(named, list):
        return frozenset(name for name in named if isinstance(name, str))
    return frozenset()


def detect_stalled_weights(
    records: list[dict[str, Any]], *, steps: int = _ev_common.STALL_STEPS, below_precision: str = BELOW_PRECISION_SHOWN,
) -> dict[str, Any] | None:
    """Return the parameters with a gradient that stopped changing, and when each did, or None.

    Uses `weights_unchanged`, which the capture sets when a parameter's float64 norm is
    exactly what it was at the previous weight check. Equal norms are strong evidence
    but not proof that the weights are equal, so this is a warning: a parameter is reported
    once that holds on `steps` checks in a row while its gradient is finite and non-zero
    (contract 2, signed off Nov 19, 2026). At a weight check (a row with the list):

    - listed, with a finite gradient above zero: the streak grows;
    - listed, with no gradient entry: the streak holds (it was not asked to move then);
    - listed, with a zero or non-finite gradient: the streak starts again;
    - not listed, a parameter seen before with a gradient: the streak starts again, with or
      without a gradient there. The list leaves out a parameter the check found changed and
      one it could not compare, and either breaks the streak; neither ends the parameter's
      history, so a later streak can still fire.

    A row whose total gradient norm is not finite adds nothing to a streak (mixed-precision
    loss scaling skips those optimizer steps on purpose) but its resets apply. A `grad_norm` the
    float64 column refuses (a bool, other text, a list, an integer too large for a float) is read
    as left out, as Rust reads it (AQ5-D3): it does not stop the streak. A skipped
    update (`step_skipped`), whoever reported it, is read the same way: the weights were not
    meant to move (STEP_AND_EVIDENCE_CONTRACT.md, section 1): a streak carries across it. So is
    a step on which the scaler skipped some optimizers and applied others (`step_skipped_part`,
    WAVE_AE_CONTRACT.md, section 4): the record does not say whose update was applied. Within
    one attempt a row without the list is no weight check, and every streak holds across it.

    **A learning rate of 0** (since Dec 13, 2026). A weight check is not judged when every record since the
    weight check before, this one included, carries `lr` (one rate a parameter group of the optimizer whose step
    ends the step) with every rate 0, in consecutive steps: the weights were not expected to move. Every streak
    starts again there, so a stall is counted from the first check whose interval had a positive rate. The records
    do not say which group holds a parameter, so only an interval where every recorded group's rate is 0 is passed
    over: a group at 0 beside a group above 0 is judged as before, and so is an interval with a record without
    `lr`, a gap in its steps, or one positive rate anywhere in it. `lr` holds the rates of one optimizer, so with
    several, a parameter of another optimizer is passed over with the lead's. The checks passed over are said, not
    silent: `not_checked` gets a `zero_lr` entry (`zero_lr_entry`) and the run reads `degraded`, as for any
    check not made; `stalled_weights` stays `checked` while some check was judged and reads `unavailable` when
    none was. A scheduler stuck at 0 for the whole run reads that way, not `healthy`. Before, SGD at a learning
    rate of 0 for 210 steps raised the kind at step 199 and the run read unhealthy (the audit of Dec 13, 2026).

    A resume starts every streak again (WAVE_AE_CONTRACT.md, section 2, amending contract 2 on
    the author's word): over the records in step order, when a record's attempt differs from the
    attempt of the record before it (a record without `attempt` is of attempt 0), every
    parameter's streak is set to zero before that record is read, whether or not it carries the
    list. A process's first weight check compares nothing and carries no list: it is the new
    attempt's baseline, in the author's words, and the checks after it count. Only the streaks start
    again: which parameters were seen changing and which were already reported are kept, so a
    stall raised before the resume stands with its step. A parameter stalled right through a
    resume is reported up to three checks later.

    There is one incident, dated at the first step any parameter stalled; `step`,
    `parameters`, `stalled` and `optimizer` describe that first onset. Every parameter is
    judged on its own history, so one that stalls later is named too: `onsets` lists each
    step at which parameters first stalled, with the parameters (those not shown unchanged at
    an earlier check first), how many were (`trained_before`), and the optimizer evidence for
    them; `stalled_total` counts every parameter that stalled at any step. `trained_before`
    counts a parameter that was missing from the list at an earlier check: it changed there,
    or the check could not compare it, and the record does not say which. A parameter never
    seen changing and one seen changing or not compared are different findings: with bf16 or
    fp16 weights and no float32 master copy, an update smaller than the weight's spacing
    rounds away from the first step (norm weights near 1.0 at a small learning rate), while a
    parameter that trained and then stopped was frozen during the run. `weight_dtypes` (how
    many trainable parameters have each dtype, when the capture recorded it) says which
    precision that is.

    `optimizer` says whether an optimizer that stepped holds the parameters: `known` with
    the stalled parameters no optimizer holds, or `unknown` with the reason, for DeepSpeed,
    Megatron, FSDP1, `auto_step=False` or captures that did not record it. A stalled
    parameter that no optimizer holds is the likely cause. Captures without
    `weights_unchanged` (older files, or Apple MPS) are not checked: a float32 norm stays the
    same while bf16 weights change by a few elements.

    **Weights held as 16-bit floats** (since Dec 1, 2026). A stall is below precision when its onset
    record's `weight_dtypes` names only BF16 and float16, or the parameter's name is in that record's
    `weights_unchanged_16bit` (`_held_as_16bit`), and the record's `optimizer_ownership` does not say
    that no optimizer that stepped holds it (a weight that gets no update has none to round away). It is
    classed once, at its own onset. With `below_precision="shown"`, the default, such a stall is not an
    incident: the incident is made from the other parameters alone, as if only they had stalled, with
    `below_precision_count` beside it, and `build_evidence` lists the 16-bit ones under
    `kind_checks.stalled_weights.below_precision` with the reason (`BELOW_PRECISION_REASON`) and
    whether an optimizer that stepped holds them. With `"incident"` every stall is judged as before the
    option. Every other stall, and every stall of a record with neither key, is judged as before either
    way. An onset record whose stored `extra_json` could not be read (where both keys travel,
    `_class_not_read`) cannot say: the stall is judged as before the 16-bit rule, an incident from its onset
    named under `dtype_not_read`, until the first later weight check of the same stall whose row can say
    classes it: a 16-bit one held by an optimizer that stepped (or with ownership not recorded) then leaves
    the incident for `below_precision`, any other stays, and either takes that row's optimizer evidence and
    dtypes and names it under `classed_at`. A stall that ends unclassed (a check that breaks its streak, or a
    new attempt) stays the incident. Beside ownership the class goes by dtype alone: a 16-bit weight held by an optimizer that trained
    and then stopped (frozen during the run) is shown too, counted under `trained_before`.
    """
    if below_precision not in BELOW_PRECISION_VALUES:
        raise ValueError(f"below_precision must be one of {', '.join(BELOW_PRECISION_VALUES)}, got {below_precision!r}")
    return _StalledWeights(steps).feed(sorted(records, key=lambda r: r["step"])).result(below_precision)


ZERO_LR_CHECK = "zero_lr"
ZERO_LR_REASON = (
    "every learning rate recorded since the weight check before was 0, so weights were not expected to move and"
    " {n} weight check(s) of stalled_weights were not judged (steps {first} to {last})"
)
ZERO_LR_NONE_REASON = (
    "every learning rate recorded since the weight check before was 0, so weights were not expected to move and"
    " {n} weight check(s) of stalled_weights were not judged (steps {first} to {last}); none of the weight checks of"
    " stalled_weights was judged, so nothing was judged"
)


class _StallTrack:
    """One reading of the stalls (`_StalledWeights`), kept forward: every stalled parameter (`every`), or those classed
    `other` or `unread` (`other`). `onset_at` holds the step of every onset counted, listed or not."""

    def __init__(self) -> None:
        self.first: dict[str, Any] | None = None
        self.onsets: list[dict[str, Any]] = []
        self.onset_at: set[int] = set()
        self.stalled_steps = 0
        self.onset_steps = 0
        self.total = 0

    def take(self, step: int, mine: list[str], fresh: list[str], changed: set[str], with_gradients: int,
             ownership: Any, dtypes: Any, consecutive: int) -> None:
        """A weight check on which `mine` are stalled, `fresh` of them for the first time."""
        self.stalled_steps += 1
        if fresh:
            self.total += len(fresh)
            self.onset_steps += 1
            self.onset_at.add(step)
            trained = [name for name in fresh if name in changed]
            listed = trained + [name for name in fresh if name not in changed]
            if len(self.onsets) < _ev_common.STALL_ONSETS:
                self.onsets.append({"step": step, "parameters": listed[:20], "stalled": len(fresh),
                                    "trained_before": len(trained), "optimizer": _optimizer_evidence(ownership, fresh)})
        if self.first is None:
            self.first = {"kind": "stalled_weights", "step": step, "parameters": mine[:20], "stalled": len(mine),
                          "with_gradients": with_gradients, "consecutive": consecutive,
                          "optimizer": _optimizer_evidence(ownership, mine)}
            if isinstance(dtypes, dict) and dtypes:
                self.first["weight_dtypes"] = copy.deepcopy(dtypes)

    def add_late(self, name: str, info: Mapping[str, Any], counted: int, order: Mapping[str, int],
                 consecutive: int) -> None:
        """A parameter whose onset row could not say its dtype, added to this reading: once it is classed `other`, or
        raised `unread` (its stall ended unclassed), and, while it is unclassed, at each look on a copy. Its onset
        (`info`: the step, whether it changed before, the count with gradients there, and the ownership and dtypes of
        the row that classed it, with that row's step as `classed_at`, or the onset row's when none did) joins the
        onsets and, when it is the earliest, the first; `counted` more weight checks had it stalled with no other
        parameter of this reading stalled. The same as `take` would have made had the class been known at the onset:
        within an onset the names are in the order a check lists them (those changed before first), and in the first
        in that order too."""
        step, trained = info["step"], info["trained"]
        found = _optimizer_evidence(info["ownership"], [name])
        classed = {"classed_at": {name: info["classed_at"]}} if info.get("classed_at") is not None else {}
        self.stalled_steps += counted
        self.total += 1
        entry = next((e for e in self.onsets if e["step"] == step), None)
        if entry is not None:
            held = entry["parameters"]
            part = sorted([*held[:entry["trained_before"]], *([name] if trained else [])], key=lambda n: order.get(n, 0))
            rest = sorted([*held[entry["trained_before"]:], *([] if trained else [name])], key=lambda n: order.get(n, 0))
            entry["parameters"] = (part + rest)[:20]
            entry["stalled"] += 1
            entry["trained_before"] += int(trained)
            entry["optimizer"] = _joined_evidence(entry["optimizer"], found)
            if classed:
                entry["classed_at"] = {**entry.get("classed_at", {}), **classed["classed_at"]}
        elif step not in self.onset_at:
            self.onset_steps += 1
            self.onset_at.add(step)
            entry = {"step": step, "parameters": [name], "stalled": 1, "trained_before": int(trained),
                     "optimizer": found, **classed}
            self.onsets.append(entry)
            self.onsets.sort(key=lambda e: e["step"])
            del self.onsets[_ev_common.STALL_ONSETS:]
        first = self.first
        if first is None or step < first["step"]:
            self.first = {"kind": "stalled_weights", "step": step, "parameters": [name], "stalled": 1,
                          "with_gradients": info["with_gradients"], "consecutive": consecutive, "optimizer": found,
                          **({"weight_dtypes": copy.deepcopy(info["dtypes"])}
                             if isinstance(info["dtypes"], dict) and info["dtypes"] else {}), **classed}
        elif step == first["step"]:
            names = sorted([*first["parameters"], name], key=lambda n: order.get(n, 0))
            first["parameters"] = names[:20]
            first["stalled"] += 1
            first["optimizer"] = _joined_evidence(first["optimizer"], found)
            if classed:
                first["classed_at"] = {**first.get("classed_at", {}), **classed["classed_at"]}


def _joined_evidence(one: Mapping[str, Any], two: Mapping[str, Any]) -> dict[str, Any]:
    """Two parameters' optimizer evidence as one: known while both are, else the first unknown."""
    if one.get("state") == "known" and two.get("state") == "known":
        return {"state": "known", "not_held": (list(one["not_held"]) + list(two["not_held"]))[:20],
                "not_held_count": one["not_held_count"] + two["not_held_count"],
                "held_count": one["held_count"] + two["held_count"]}
    return dict(one if one.get("state") != "known" else two)


class _StalledWeights:
    """`detect_stalled_weights`'s state, fed records in step order: each parameter's streak, the parameters seen
    changing and those reported, and two readings kept forward (`_StallTrack`): `every` stalled parameter, and those
    classed `other` or `unread`.

    Each parameter reported is classed once (`_class`): at its onset record, or, when that record's `extra_json`
    could not be read (`_class_not_read`), at the first later weight check of the same stall that can say. Until
    then (`pending`) it is judged as before the 16-bit rule: an incident from its onset, named under
    `dtype_not_read`. The class: `sixteen` (held as a 16-bit float, and held by an optimizer that stepped or with
    ownership not recorded: shown under `below_precision`, and out of the incident once a later row says so),
    `other` (raised, with the facts of the row that classed it), or `unread` (its stall ended with no row able to
    say: raised, named under `dtype_not_read`, for good). Nothing waits on the rank's end: the evidence is a
    function of the records so far. With `below_precision="incident"` every stall is raised as before the option.

    What is kept does not grow with the checks: a few facts a parameter (its place in the streak order, and for a
    16-bit one or an unclassed one, its onset), and while a stall is unclassed, for each set of unclassed parameters
    that were the only ones stalled on a check, how many such checks there were (`waiting`), from which the readings
    take it in, at each look on a copy, and for good once it is classed `other` or `unread`."""

    def __init__(self, steps: int = _ev_common.STALL_STEPS) -> None:
        self.steps = steps
        self.streak: dict[str, int] = {}
        self.order: dict[str, int] = {}
        self.changed: set[str] = set()
        self.reported: set[str] = set()
        self.klass: dict[str, str] = {}
        self.info: dict[str, dict[str, Any]] = {}
        self.waiting: dict[frozenset[str], int] = {}
        self.waits: set[str] = set()
        self.unread: list[str] = []
        self.every = _StallTrack()
        self.other = _StallTrack()
        self.attempt_before: Any = None
        self.index = 0
        self.made: dict[str, Any] = {}
        self.rate_zero: bool | None = None
        self.rate_step: int | None = None
        self.zero_checks = 0
        self.judged_checks = 0
        self.zero_steps: list[int] = []

    def _settle(self, name: str, value: str, record: Mapping[str, Any] | None) -> None:
        """A waiting parameter classed: `sixteen` or `other` from `record`, or `unread` (no record said)."""
        self.klass[name] = value
        self.waits.discard(name)
        info = self.info[name]
        if record is not None:
            info.update(ownership=copy.deepcopy(record.get("optimizer_ownership")),
                        dtypes=copy.deepcopy(record.get("weight_dtypes")), classed_at=int(record["step"]))
        counted = 0
        for held in [held for held in self.waiting if name in held]:
            count = self.waiting.pop(held)
            if value == "sixteen":
                rest = held - {name}
                if rest:
                    self.waiting[rest] = self.waiting.get(rest, 0) + count
            else:
                counted += count
        if value != "sixteen":
            self.other.add_late(name, info, counted, self.order, self.steps)
            if value == "unread":
                self.unread.append(name)

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_StalledWeights":
        steps, streak, changed, reported, klass = self.steps, self.streak, self.changed, self.reported, self.klass
        attempt_before = self.attempt_before
        records = list(records)
        if records:
            self.made = {}
        for index, record in enumerate(records, self.index):
            attempt = record.get("attempt", 0)
            if index and attempt != attempt_before:
                self.rate_zero, self.rate_step = None, None
                for name in streak:
                    streak[name] = 0
                for name in self._pending() if self.waits else ():
                    self._settle(name, "unread", None)
            attempt_before = attempt
            at, rates = int(record["step"]), _ev_common._lr_list(record)
            zero = rates is not None and not any(rates) and (self.rate_step is None or at == self.rate_step + 1)
            self.rate_zero, self.rate_step = zero and self.rate_zero is not False, at
            unchanged = _ev_common._unchanged_names(record)
            if unchanged is None:
                continue
            total = _ev_common._wire_float(record.get("grad_norm"))
            evidence = (total is None or total is _ev_common._UNCARRIED or math.isfinite(total)) and _ev_steps.skipped_by(record) is None
            grads = _ev_common._object(record, "grad_norms")
            unchanged_set = set(unchanged)
            for name in streak:
                if name not in unchanged_set:
                    streak[name] = 0
            for name, value in grads.items():
                grad = _ev_system._number(value)
                if grad is None or grad <= 0 or name not in unchanged_set:
                    streak[name] = 0
                elif evidence:
                    streak[name] = streak.get(name, 0) + 1
                else:
                    streak.setdefault(name, 0)
                if name in streak and name not in self.order:
                    self.order[name] = len(self.order)
            changed.update(name for name in streak if name not in unchanged_set)
            exempt, self.rate_zero = self.rate_zero is True, None
            if exempt:
                for name in streak:
                    streak[name] = 0
                self.zero_checks += 1
                self.zero_steps[1:] = [at]
                if len(self.zero_steps) == 1:
                    self.zero_steps.insert(0, at)
            else:
                self.judged_checks += 1
            readable = not _class_not_read(record)
            for name in self._pending() if self.waits else ():
                if streak.get(name, 0) < steps:
                    self._settle(name, "unread", None)
                elif readable:
                    self._settle(name, self._class(name, record), record)
            if not evidence:
                continue
            stalled = [name for name, count in streak.items() if count >= steps]
            if not stalled:
                continue
            new = [name for name in stalled if name not in reported]
            reported.update(new)
            step = int(record["step"])
            with_gradients = sum(1 for v in grads.values() if (_ev_system._number(v) or 0) > 0)
            ownership, dtypes = record.get("optimizer_ownership"), record.get("weight_dtypes")
            for name in new:
                if readable:
                    klass[name] = self._class(name, record)
                    if klass[name] == "sixteen":
                        self.info[name] = {"step": step, "trained": name in changed,
                                           "ownership": copy.deepcopy(ownership), "dtypes": copy.deepcopy(dtypes)}
                else:
                    klass[name] = "pending"
                    self.waits.add(name)
                    self.info[name] = {"step": step, "trained": name in changed, "with_gradients": with_gradients,
                                       "ownership": copy.deepcopy(ownership), "dtypes": copy.deepcopy(dtypes)}
            self.every.take(step, stalled, new, changed, with_gradients, ownership, dtypes, steps)
            mine = [name for name in stalled if klass[name] in ("other", "unread")]
            if mine:
                self.other.take(step, mine, [name for name in new if klass[name] == "other"], changed,
                                with_gradients, ownership, dtypes, steps)
            else:
                held = frozenset(name for name in stalled if klass[name] == "pending")
                if held:
                    self.waiting[held] = self.waiting.get(held, 0) + 1
        self.index += len(records)
        self.attempt_before = attempt_before
        return self

    def zero_lr_entry(self) -> dict[str, Any] | None:
        """The `zero_lr` entry of `not_checked`: the weight checks passed over because every learning rate the records
        gave since the check before was 0 (`detect_stalled_weights`), with how many were judged, the first and last
        such check's step and the reason; None when none was passed over. While `judged` is above zero
        `stalled_weights` stays `checked` (`_PARTIAL_CHECKS`); at zero it reads `unavailable`."""
        if not self.zero_checks:
            return None
        first, last = self.zero_steps[0], self.zero_steps[-1]
        reason = (ZERO_LR_REASON if self.judged_checks else ZERO_LR_NONE_REASON).format(
            n=self.zero_checks, first=first, last=last)
        return {"check": ZERO_LR_CHECK, "kinds": ["stalled_weights"], "weight_checks": self.zero_checks,
                "judged": self.judged_checks, "first_step": first, "last_step": last, "reason": reason}

    def _pending(self) -> list[str]:
        """The parameters whose stall waits for a row that can say their dtype, by onset and place in the order."""
        return sorted(self.waits, key=lambda name: (self.info[name]["step"], self.order.get(name, 0)))

    def _class(self, name: str, record: Mapping[str, Any]) -> str:
        """`sixteen` or `other` from a row that can say (`_held_as_16bit`, `optimizer_ownership`): a 16-bit weight
        that the row says no optimizer that stepped holds gets no update to round away, so it is `other`."""
        held = _held_as_16bit(record)
        if not (held is True or (held and name in held)):
            return "other"
        ownership = record.get("optimizer_ownership")
        unheld = ownership.get("unheld") if isinstance(ownership, Mapping) and ownership.get("state") == "known" else None
        if isinstance(unheld, list) and name in unheld:
            return "other"
        return "sixteen"

    def result(self, below_precision: str = BELOW_PRECISION_SHOWN) -> dict[str, Any] | None:
        """The incident: of every stalled parameter with `"incident"`, else of the parameters classed `other`,
        `unread` or not yet classed, with `below_precision_count` beside them when 16-bit ones stalled too and
        `dtype_not_read` naming those raised for want of a row that could say their dtype."""
        if below_precision not in self.made:
            self.made[below_precision] = self._result(below_precision)
        return copy.deepcopy(self.made[below_precision])

    def _result(self, below_precision: str) -> dict[str, Any] | None:
        if below_precision == BELOW_PRECISION_INCIDENT:
            track, unread = self.every, []
        else:
            track, unread = self.other, list(self.unread)
            waiting = self._pending() if self.waits else []
            if waiting:
                track, held = copy.deepcopy(self.other), dict(self.waiting)
                for name in waiting:
                    counted = 0
                    for key in [key for key in held if name in key]:
                        counted += held.pop(key)
                    track.add_late(name, self.info[name], counted, self.order, self.steps)
                unread += waiting
        if track.first is None:
            return None
        found = {**track.first, "stalled_steps": track.stalled_steps, "stalled_total": track.total,
                 "onsets": track.onsets, "onsets_omitted": track.onset_steps - len(track.onsets)}
        if below_precision != BELOW_PRECISION_INCIDENT:
            sixteen = sum(1 for value in self.klass.values() if value == "sixteen")
            if sixteen:
                found["below_precision_count"] = sixteen
            if unread:
                found["dtype_not_read"] = sorted(unread, key=lambda name: (self.info[name]["step"],
                                                                           self.order.get(name, 0)))[:20]
        return copy.deepcopy(found)

    def below_precision(self, below_precision: str = BELOW_PRECISION_SHOWN) -> dict[str, Any] | None:
        """The stalls of parameters classed `sixteen`, shown and not raised (`"shown"`): the first onset's `step`, the
        `parameters` in onset order (those changed before first within an onset, the first 20), `count`,
        `trained_before`, `optimizer` (`known` with how many an optimizer that stepped holds while every row that
        classed them says, else the first `unknown`), the `weight_dtypes` of the first row that classed one, and the
        reason. None with `"incident"`, where they are in the incident, or when there are none."""
        if below_precision == BELOW_PRECISION_INCIDENT:
            return None
        sixteen = sorted((name for name, value in self.klass.items() if value == "sixteen"),
                         key=lambda name: (self.info[name]["step"], not self.info[name]["trained"],
                                           self.order.get(name, 0)))
        if not sixteen:
            return None
        optimizer: dict[str, Any] | None = None
        for name in sixteen:
            found = _optimizer_evidence(self.info[name]["ownership"], [name])
            if found["state"] != "known":
                optimizer = found
                break
            optimizer = optimizer or {"state": "known", "not_held": [], "not_held_count": 0, "held_count": 0}
            optimizer["held_count"] += found["held_count"]
        dtypes = self.info[sixteen[0]]["dtypes"]
        late = {name: self.info[name]["classed_at"] for name in sixteen if self.info[name].get("classed_at") is not None}
        return {"step": self.info[sixteen[0]]["step"], "parameters": sixteen[:20], "count": len(sixteen),
                "trained_before": sum(1 for name in sixteen if self.info[name]["trained"]), "optimizer": optimizer,
                **({"weight_dtypes": copy.deepcopy(dtypes)} if isinstance(dtypes, dict) and dtypes else {}),
                **({"classed_at": dict(list(late.items())[:20])} if late else {}),
                "reason": BELOW_PRECISION_REASON}
