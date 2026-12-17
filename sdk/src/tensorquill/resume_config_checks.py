"""`resume_config_mismatch`: the training settings a checkpoint was saved with differ from the ones in force after it
was loaded (`resume_config.py` makes the snapshots and the sidecar; this module judges what a load recorded).

A load recorded with `resume_config=` carries the checkpoint's saved snapshot (from its sidecar) and the current one,
or why the saved one could not be read. Each such load is judged on its own row, by `resume_config.compare`: a field
both sides hold whose values differ is a difference, unless the load declared it allowed. A load whose checkpoint holds
neither an optimizer nor a scheduler (by its manifest's components) is a weights-only initialization, not a resume: its
differences are kept in the evidence and raise nothing. Everything else that differs raises the incident at the step
the load resumes at (the load's row), an observation: a change made on purpose looks the same. The incident lists at
most `CHANGES_LISTED` loads, each with its checkpoint (ID, the save's last step, attempt and rank), rank, attempt, the
differences (`resume_config.DIFFERENCES_LISTED` at most, with their count), the fields only one side holds, the
declared changes and whether the effective (global) batch changed. Where another resume kind reported a change at
the same step and rank, the change names it (`also_reported`): this rule compares the configured settings, never the
scheduled learning rate, the scheduler's position or the data position, which those kinds judge.

Not checked (`not_checked`, check `resume_config`, which makes the kind `unavailable`): a load whose saved snapshot
could not be read (no sidecar, unreadable, too large, corrupt, another version, no path given, an error), a recorded
snapshot that is not of the fields' types, and an attempt that resumed (started after the run's first step) with no
load carrying a snapshot in a run whose saves recorded one. The evidence's `resume_config` block counts the saves
and loads with a snapshot and lists the last `LOADS_LISTED` judged loads with their state (`matched`, `differs`,
`allowed`, `weights_only`, `unavailable`), so a run that saved and never resumed (`saves` only) reads apart from
one with no snapshot at all (no block). Each load is judged on its own row, so any prefix of the records gives what
the whole gives up to there.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any

from .data_checks import record_saves
from .resume_config import CONFIG_VERSION, checked_fields, compare

KIND = "resume_config_mismatch"
CHECK = "resume_config"
CHANGES_LISTED = 5
LOADS_LISTED = 16
RELATED_KINDS = ("resume_lr_change", "resume_incomplete", "resume_data_mismatch")
NOTE = ("an observation: a configuration changed on purpose looks the same; declare it with resume_allowed= at the"
        " load to keep it visible and out of the incident")
WHY: dict[str, str] = {
    "no_sidecar": "no TensorQuill configuration sidecar beside the checkpoint (saved without resume_config=, or by"
                  " another tool)",
    "too_large": "the checkpoint's configuration sidecar is larger than TensorQuill reads",
    "unreadable": "the checkpoint's configuration sidecar could not be read",
    "corrupt": "the checkpoint's configuration sidecar is not a configuration TensorQuill wrote",
    "version": "the checkpoint's configuration sidecar is of another version",
    "no_path": "the load gave resume_config= without the checkpoint's path=, so no sidecar was read",
    "error": "reading the checkpoint's configuration failed",
}
_TRAINING_STATE = ("optimizer", "scheduler")


def _entry(record: Mapping[str, Any], event: str) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    checkpoint = record.get("checkpoint")
    found = checkpoint.get(event) if isinstance(checkpoint, Mapping) else None
    entry = found.get("resume_config") if isinstance(found, Mapping) else None
    return (found, entry) if isinstance(entry, Mapping) else None


def has_resume_config_load(record: Mapping[str, Any]) -> bool:
    """Whether the record carries a checkpoint load whose saved and current snapshots were both recorded: the input
    `resume_config_mismatch` is judged from (`kind_checks` counts these)."""
    found = _entry(record, "load")
    return found is not None and found[1].get("state") == "read"


class ResumeConfig:
    """The rule's state for one rank, fed each row once, attempt by attempt in the order they first appear
    (`RankJudge._resume_row`)."""

    def __init__(self, rank: Any) -> None:
        self.rank = rank
        self.attempt: Any = None
        self.started = False
        self.run_start = 0
        self.saves = 0
        self.compared = 0
        self.unavailable = 0
        self.loads: list[dict[str, Any]] = []
        self.changes: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []

    def row(self, attempt: Any, step: int, record: Mapping[str, Any]) -> None:
        load = _entry(record, "load")
        if not self.started:
            self.started, self.attempt, self.run_start = True, attempt, step
        elif attempt != self.attempt:
            self.attempt = attempt
            if step > self.run_start and self.saves and load is None:
                self._skip(step, f"attempt {attempt} resumed at step {step} with no checkpoint load recorded with"
                                 " resume_config=, while this run's saves recorded a configuration")
        if load is not None:
            self._judge(attempt, step, *load)
        self.saves += sum(isinstance(save.get("resume_config"), Mapping) for save in record_saves(record))

    def _skip(self, step: int, reason: str) -> None:
        self.skipped.append({"check": CHECK, "step": step, "rank": self.rank, "reason": reason})

    def _keep(self, item: dict[str, Any]) -> None:
        self.loads = [*self.loads, item][-LOADS_LISTED:]

    def _judge(self, attempt: Any, step: int, load: Mapping[str, Any], entry: Mapping[str, Any]) -> None:
        base = {"step": step, "rank": self.rank, "attempt": attempt}
        state = entry.get("state")
        if entry.get("v") != CONFIG_VERSION or state not in ("read", "unavailable"):
            return self._unavailable(base, "the recorded configuration is of another version")
        if state == "unavailable":
            why = entry.get("why")
            return self._unavailable(base, WHY.get(why, WHY["error"]) if isinstance(why, str) else WHY["error"],
                                     why if isinstance(why, str) and why in WHY else "error")
        saved, current = checked_fields(entry.get("saved")), checked_fields(entry.get("current"))
        if saved is None or current is None:
            return self._unavailable(base, "the recorded configuration could not be read")
        allowed = entry.get("allowed") if isinstance(entry.get("allowed"), list) else []
        result = compare(saved, current, allowed)
        components = load.get("components")
        held = set(components) if isinstance(components, Mapping) else set()
        weights_only = not held & set(_TRAINING_STATE)
        checkpoint = entry.get("checkpoint")
        item: dict[str, Any] = {**base, **({"checkpoint": copy.deepcopy(dict(checkpoint))}
                                           if isinstance(checkpoint, Mapping) else {}), **result}
        overridden = entry.get("overridden")
        if isinstance(overridden, list) and overridden:
            item["overridden"] = copy.deepcopy(overridden[:16])
        self.compared += 1
        if weights_only:
            item["state"] = "weights_only"
        elif result["differences"]:
            item["state"] = "differs"
            self.changes.append(copy.deepcopy(item))
        else:
            item["state"] = "allowed" if result["allowed"] else "matched"
        self._keep(item)

    def _unavailable(self, base: dict[str, Any], reason: str, why: str = "error") -> None:
        self.unavailable += 1
        self._keep({**base, "state": "unavailable", "why": why})
        self._skip(base["step"], f"the configuration of the checkpoint loaded at step {base['step']} (attempt"
                                 f" {base['attempt']}) not compared: {reason}")

    def block(self) -> dict[str, Any] | None:
        """The evidence's `resume_config` block, or None for a run that recorded no snapshot."""
        if not (self.saves or self.loads):
            return None
        return {"saves": self.saves, "loads_compared": self.compared, "loads_unavailable": self.unavailable,
                "loads": copy.deepcopy(self.loads)}


def resume_config_incident(states: Iterable[ResumeConfig]) -> dict[str, Any] | None:
    """The incident from every rank's changes, dated at the earliest."""
    changes = sorted((c for state in states for c in state.changes), key=lambda c: c["step"])
    if not changes:
        return None
    return {"kind": KIND, "step": changes[0]["step"], "resumes": len(changes),
            "changes": copy.deepcopy(changes[:CHANGES_LISTED]), "note": NOTE}


def mark_related(incident: dict[str, Any] | None, incidents: Iterable[Mapping[str, Any]]) -> None:
    """Name, on each of the incident's changes, the other resume kinds that reported a change at the same step and
    rank (`also_reported`), in place."""
    if incident is None:
        return
    seen: dict[tuple[Any, Any], set[str]] = {}
    for other in incidents:
        kind = other.get("kind")
        if kind not in RELATED_KINDS:
            continue
        for change in other.get("changes") or ():
            if isinstance(change, Mapping):
                seen.setdefault((change.get("step"), change.get("rank")), set()).add(kind)
    for change in incident["changes"]:
        kinds = seen.get((change["step"], change["rank"]))
        if kinds:
            change["also_reported"] = [k for k in RELATED_KINDS if k in kinds]


def _shown(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_shown(v) for v in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    return f"{value:g}" if isinstance(value, float) else str(value)


def describe(incident: Mapping[str, Any]) -> str:
    """The summary's sentence for the incident: its first change's fields with both values."""
    change = incident["changes"][0]
    checkpoint = change.get("checkpoint") if isinstance(change.get("checkpoint"), Mapping) else {}
    saved = checkpoint.get("after_step")
    which = f"the checkpoint saved after step {saved}" if saved is not None else "a checkpoint"
    fields = ", ".join(f"{d['field']} {_shown(d['saved'])} -> {_shown(d['current'])}" for d in change["differences"][:6])
    more = change.get("differences_count", 0) - min(len(change["differences"]), 6)
    batch = {"unchanged": "; the effective batch is unchanged", "changed": "; the effective batch changed"}.get(
        change.get("effective_batch"), "")
    also = f"; also reported as {', '.join(change['also_reported'])}" if change.get("also_reported") else ""
    return (f"Resume at step {change['step']} loaded {which} with another configuration: {fields}"
            + (f" and {more} more" if more > 0 else "") + batch + also
            + ". Expected only if changed on purpose (resume_allowed= declares it)"
            + (f"; {incident['resumes']} resumes affected" if incident.get("resumes", 1) > 1 else ""))
