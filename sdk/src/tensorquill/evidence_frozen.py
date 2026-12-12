"""`frozen_weights_changed`: a parameter expected to stay frozen whose value changed (`frozen_check=`,
`capture_frozen.py`), judged from each weight check's `frozen_weights` object, record by record in step order.

Each such record says what was compared and how: the tensors watched, compared and baselined, the positions compared
and the elements they stand for, the method and its limits, and for each tensor seen changed (up to eight a check, the
rest counted) the step it was last compared at (`since`), the sampled positions that differ, the first of them, the
largest absolute difference there and whether the norm moved. A change is fixed to its window: it happened after
`since_step` and was first seen at `step`; the exact step and what made it are not known and never said.

One incident a rank, dated at the first check that saw a change; a tensor first seen changed at a later check is
listed under `later` (up to `FROZEN_LATER` entries) and counted in `parameters_total`, and the first step never
moves, so the judgment of a prefix of the records is the judgment of those records (the prefix rule). A record whose
check could not run (`unavailable`) gives a `not_checked` entry, so the kind reads `unavailable` and the run
`degraded`; records without the object (the check off, or written before it) count nothing, so the kind reads
`not_configured`. The coverage (`coverage_block`) goes under the kind's entry of `kind_checks`.

Imports the standard library only.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

FROZEN_KIND = "frozen_weights_changed"
FROZEN_CHECK = "frozen_weights"
FROZEN_LATER = 8
FROZEN_SHOWN = 8
FROZEN_RECORDS_NEEDED = 2


def _whole(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _entry(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    entry = record.get(FROZEN_CHECK)
    return entry if isinstance(entry, Mapping) and entry.get("v") == 1 else None


def frozen_input(record: Mapping[str, Any]) -> bool:
    """Whether a record carries a frozen-parameter check that ran: a baseline or a comparison, not `unavailable`."""
    entry = _entry(record)
    return entry is not None and "unavailable" not in entry and _whole(entry.get("watched")) is not None


class FrozenWeightsChanged:
    """The rule's state, fed records in step order (`RankJudge._feed_rules`)."""

    __slots__ = ("found", "seen", "unavailable", "coverage")

    def __init__(self) -> None:
        self.found: dict[str, Any] | None = None
        self.seen: set[str] = set()
        self.unavailable: dict[str, Any] | None = None
        self.coverage: dict[str, Any] = {}

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "FrozenWeightsChanged":
        for record in records:
            entry = _entry(record)
            if entry is None:
                continue
            step = record.get("step")
            if not isinstance(step, int) or isinstance(step, bool):
                continue
            if "unavailable" in entry:
                if self.unavailable is None:
                    self.unavailable = {"step": step, "reason": str(entry.get("unavailable"))}
                self._refused(entry)
                continue
            if not frozen_input(record):
                continue
            self._cover(entry)
            self._judge(record, entry, step)
        return self

    def _refused(self, entry: Mapping[str, Any]) -> None:
        refused = entry.get("refused")
        if isinstance(refused, Mapping) and refused:
            shown = self.coverage.setdefault("refused", {})
            for name, why in refused.items():
                if len(shown) < FROZEN_SHOWN:
                    shown.setdefault(str(name), str(why))
            count = _whole(entry.get("refused_count"))
            self.coverage["refused_count"] = max(self.coverage.get("refused_count", 0), count or len(refused))

    def _cover(self, entry: Mapping[str, Any]) -> None:
        cover = self.coverage
        cover["method"] = entry.get("method")
        cover["samples"] = entry.get("samples")
        for key in ("watched", "positions", "elements"):
            value = _whole(entry.get(key))
            if value is not None and (_whole(entry.get("compared")) or key == "watched"):
                cover[key] = value
        cover["checks"] = cover.get("checks", 0) + 1
        cover["compared_checks"] = cover.get("compared_checks", 0) + bool(_whole(entry.get("compared")))
        cover["declared_checks"] = cover.get("declared_checks", 0) + ("declared" in entry)
        cover["baselines"] = cover.get("baselines", 0) + (_whole(entry.get("baselined")) or 0)
        if isinstance(entry.get("limits"), str):
            cover["limits"] = entry["limits"]
        self._refused(entry)

    def _judge(self, record: Mapping[str, Any], entry: Mapping[str, Any], step: int) -> None:
        changed = _whole(entry.get("changed")) or 0
        named = entry.get("parameters")
        if not changed or not isinstance(named, Mapping):
            return
        fresh = {str(name): dict(shown) for name, shown in named.items()
                 if isinstance(shown, Mapping) and str(name) not in self.seen}
        if not fresh:
            return
        self.seen.update(fresh)
        sinces = [s for s in (_whole(v.get("since")) for v in fresh.values()) if s is not None]
        since = min(sinces) if sinces else None
        if self.found is None:
            incident: dict[str, Any] = {
                "kind": FROZEN_KIND, "step": step, "since_step": since,
                "parameters": list(fresh), "changed": changed, "evidence": fresh,
                "method": entry.get("method"), "samples": entry.get("samples"),
                "positions_compared": entry.get("positions"), "elements_watched": entry.get("elements"),
            }
            rank, attempt = _whole(record.get("rank")), record.get("attempt")
            if rank is not None:
                incident["rank"] = rank
            if isinstance(attempt, int) and not isinstance(attempt, bool):
                incident["attempt"] = attempt
            if changed > len(named):
                incident["unnamed"] = changed - len(named)
            if isinstance(entry.get("limits"), str):
                incident["limits"] = entry["limits"]
            incident["parameters_total"] = len(self.seen)
            self.found = incident
            return
        self.found["parameters_total"] = len(self.seen)
        later = self.found.setdefault("later", [])
        if len(later) < FROZEN_LATER:
            later.append({"step": step, "since_step": since, "parameters": list(fresh)})

    def result(self) -> dict[str, Any] | None:
        return copy.deepcopy(self.found) if self.found is not None else None

    def not_checked_entry(self) -> dict[str, Any] | None:
        """The entry that makes the kind `unavailable`: a check that could not run, at the first step it said so."""
        if self.unavailable is None:
            return None
        step = self.unavailable["step"]
        return {"check": FROZEN_CHECK, "kinds": [FROZEN_KIND], "step": step,
                "reason": f"the frozen-parameter check (frozen_check=) could not run from step {step}: "
                          f"{self.unavailable['reason']}"}

    def coverage_block(self) -> dict[str, Any] | None:
        """What the checks covered, for the kind's entry of `kind_checks`; None when no check ran."""
        return copy.deepcopy(self.coverage) if self.coverage else None


def describe(incident: Mapping[str, Any]) -> str:
    """The incident's sentence for the summary."""
    names = [str(n) for n in incident.get("parameters") or ()]
    shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
    since = incident.get("since_step")
    window = (f"after step {since} and by step {incident.get('step')}" if since is not None
              else f"by step {incident.get('step')}")
    how = []
    for name in names[:1]:
        shown_one = (incident.get("evidence") or {}).get(name) or {}
        diff = shown_one.get("max_abs_diff")
        if shown_one.get("positions_changed"):
            how.append(f"{shown_one['positions_changed']} of {shown_one.get('positions_compared')} sampled positions "
                       "differ" + (f", the largest by {diff:.3g}" if isinstance(diff, (int, float)) else ""))
        elif shown_one.get("norm_changed"):
            how.append("its norm moved, at no sampled position")
    total = incident.get("parameters_total")
    more = f"; {total} frozen tensors seen changed in all" if isinstance(total, int) and total > len(names) else ""
    return (f"Frozen parameter{'s' if len(names) != 1 else ''} {shown} changed value {window}"
            + (f" ({how[0]})" if how else "") + more)
