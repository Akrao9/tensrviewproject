"""The all-ranks view: every rank's look at its report (`_rank_look`), incidents grouped across ranks,
what was checked for the whole run (`run_kind_checks`), ranks' evidence combined (`combine_rank_evidence`), the
cross-rank activation compare, and the view itself (`all_ranks_evidence`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_kinds`, `evidence_records`, `evidence_gradients`, `evidence_activations`, `evidence_trends`,
`evidence_weights`, `evidence_liveness`, `evidence_thresholds`, `evidence_checks`, `evidence_status`,
`evidence_replica`. It must not import `evidence`, nor a module after it in the order `evidence.py`'s docstring
gives.
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import manifest as _manifest
from .data_checks import empty_step_fields
from .identity import MAX_EXPECTED_RANKS
from .evidence_system import detect_memory_imbalance
from .evidence_common import ALL_RANKS_VIEW, ATTN_KINDS, DRIFT_TOLERANCE, NO_PEER_WORDS, _rank_key, _rank_ranges
from .evidence_kinds import (
    INCIDENT_CLASSES, INPUT_NEEDS, KIND_CHECK_VALUES, KIND_INPUTS, SERVER_KINDS, _class_key, with_classes,
)
from .evidence_records import (
    _newest_part, _newest_stamp, _own_rank, _read_part, _whole_attempt, in_attempt_order, rank_number,
)
from .evidence_gradients import GRADS_NOT_READ_NAMED
from .evidence_activations import LAYERS_NOT_READ_KINDS
from .evidence_trends import MEASUREMENT_BLOCKS
from .evidence_weights import BELOW_PRECISION_REASON
from .evidence_liveness import (
    _check_other_sources, _missing_counted, _missing_listed, detect_watchdog_incidents, group_stopped_stacks,
)
from .evidence_thresholds import (
    _count, _given_thresholds, _judged_thresholds, _off_default, _thresholds_by_rank, _thresholds_moved,
    applied_thresholds, check_thresholds, thresholds_assumed,
)
from .evidence_checks import (
    COLUMNS_NOT_READ_CHECK, _NO_STATUS, _checkpoint_tensors_by_rank, _cross_unread, _cross_unread_check,
    _cross_unread_not_checked, _finite_number, _kinds_not_checked, _unavailable, checked_counts, checked_where_reported,
    kinds_by_value, other_kind_checks,
)
from .evidence_status import (
    CAPTURE_STOPPED_LOOK, EARLIER_ATTEMPT, REPORT_GRACE_SECONDS, _clock_said, _detection, _dropped_rows_said,
    _ended_stop, _kinds_judged, _not_current_by_status, _report_freshness, _status_age, _status_clock, _watchdog_beside,
    capture_stopped_in, capture_stopped_words, freshness_block, read_server_report, read_status_once, run_state,
)
from .evidence_replica import _fold_replica, _observation, _replica_from_status, _replica_judged, _replica_object


# --- The all-ranks view ------------------------------------------------------------------
#
# `watch(run_folder, rank="all")`: one evidence file for every `rank=<n>` folder of a run in a
# server's store. It reads what a single-rank watcher reads, for every rank: the rank's
# `incidents.json` and the name of its newest part (`read_server_report`), and the run's
# `watchdog.json`. It reads no part and runs no detector in any state: a rank whose report is
# not current is listed as unknown, with its state and the reason, and is never counted among
# the ranks that have no incidents. (The one exception is shared with the single-rank watcher:
# when `flight_recorder` finds a stuck collective in complete dumps, the newest stored part is
# opened once to date the dump against the last recorded step.)
ALL_RANKS_VIEW_VERSION = 1
# `world_size` names the ranks a job should have; a bogus huge value is not taken as a list to expand.
# The number is `identity.MAX_EXPECTED_RANKS`, the server's `watchdog::MAX_RANKS` (imported above).


def _discover_rank_folders(source: Path) -> dict[int, Path]:
    """The `rank=<n>` folders directly under a run folder, by rank number."""
    found: dict[int, Path] = {}
    try:
        with os.scandir(source) as entries:
            for entry in entries:
                number = rank_number(entry.name)
                if number is not None and entry.is_dir():
                    found[number] = Path(entry.path)
    except OSError:
        return {}
    return found


def _ranks_without_folder(folders: Mapping[int, Path], status: Mapping[str, Any] | None) -> dict[int, str]:
    """Ranks the server's status knows of or expects that have no folder in the store, with why.

    The status only covers ranks connected since the server started (and `world_size`, when a
    rank sent it), so after a restart it knows less than the store does: the folders are the
    ranks that have stored anything, and the status adds only those that have not.
    """
    reasons: dict[int, str] = {}
    if not status:
        return reasons
    world_size = status.get("world_size")
    if isinstance(world_size, int) and not isinstance(world_size, bool) and 0 < world_size <= MAX_EXPECTED_RANKS:
        for number in range(world_size):
            if number not in folders:
                reasons[number] = f"the job's world_size is {world_size} and nothing is stored for this rank"
    for item in status.get("ranks") or ():
        number = item.get("rank") if isinstance(item, dict) else None
        if isinstance(number, int) and number not in folders:
            reasons[number] = "the server saw this rank connect, and nothing is stored for it (no rank folder)"
    for number in _missing_listed(status):
        if number not in folders:
            reasons[number] = "the server's status lists this rank as never connected, and nothing is stored for it"
    for number in _missing_counted(status):
        if number not in folders:
            reasons.setdefault(number, "the server's status counts this rank as never connected (beyond the ranks it "
                                       "lists), and nothing is stored for it")
    return reasons


class _RankMemory:
    """What the all-ranks watcher keeps about one rank between looks, as the single-rank
    watcher keeps it for its one rank: whether the rank's report was ever seen current, since
    when it has been behind, and its look the last time it was current."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.was_current = False
        self.waiting_since: float | None = None
        self.last_current_look: dict[str, Any] | None = None


def _rank_look(
    folder: Path | None,
    absent: str | None,
    memory: _RankMemory,
    thresholds: Mapping[str, Any],
    report_grace: float,
    now: float,
    status: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """One rank's `read_server_report`, with the single-rank watcher's wait applied to it.

    A report that is `behind`, `missing` or `unreadable` after having been current gets
    `report_grace` seconds from that moment, since a part is stored first and reported on a
    moment later; `behind` for longer is `stale`. A rank never seen current does not wait.
    Returns the look and whether the rank is inside its wait.
    """
    if folder is None:
        memory.reset()
        return {"state": "nothing_stored", "reason": absent, "stored": None, "report": None}, False
    look = read_server_report(folder, **thresholds, status=status)
    state = look["state"]
    in_grace = False
    if state == "current":
        memory.was_current, memory.waiting_since = True, None
    elif state == "nothing_stored":
        memory.reset()
    elif state in ("missing", "behind", "unreadable") and memory.was_current:
        if memory.waiting_since is None:
            memory.waiting_since = now
        if now - memory.waiting_since < report_grace:
            in_grace = True
        elif state == "behind":
            look["state"] = "stale"
    return look, in_grace


def _incident_identity(incident: Mapping[str, Any]) -> str:
    """What makes two ranks' incidents "the same": the kind, the step and what it names (the
    layer, router, experts, parameters or modules), never the measured numbers or the logged
    scalars, which differ from rank to rank for the same fault. A kind this function does not
    know is the same only when it is equal, but for its `scalars`."""
    kind, step = incident.get("kind"), incident.get("step")
    if kind == "moe_imbalance":
        parts: Any = [incident.get("layer"), incident.get("router"), sorted(incident.get("overloaded") or ()),
                      sorted(incident.get("dead") or ())]
        if incident.get("since_start"):  # when it became reportable is a step, not a measurement
            parts.append(incident.get("reportable_step"))
    elif kind == "starved_experts":
        parts = sorted(([e.get("layer"), e.get("router"), e.get("expert")] for e in incident.get("experts") or ()), key=repr)
    elif kind in ("grad_spike", "update_spike"):
        parts = sorted(str(p.get("name")) for p in incident.get("parameters") or ())
    elif kind == "stalled_weights":
        parts = sorted(str(name) for name in incident.get("parameters") or ())
    elif kind in ("activation_spike", "activation_drift", "dead_activations"):
        # In the model's order: the first block named is where it started.
        parts = [[m.get("module"), m.get("stat")] for m in incident.get("modules") or ()]
    elif kind in ATTN_KINDS:
        parts = [incident.get("confirmed_step"), [m.get("module") for m in incident.get("modules") or ()]]
    elif kind == "routing_entropy_collapse":
        parts = [incident.get("confirmed_step"), [r.get("router") for r in incident.get("routers") or ()]]
    elif kind == "non_finite":
        parts = [list(incident.get("layers") or ()), list(incident.get("gradients") or ())]
    elif kind == "loss_scale_trouble":
        parts = [incident.get("reason")]
    elif kind == "replica_drift":
        parts = sorted(incident.get("parameters") or ())
        if incident.get("source") is not None:  # from the ranks' observations: what was compared, too
            parts = [parts, incident.get("source"), incident.get("launch"), incident.get("group")]
    elif kind in (
        "repeated_steps", "resume_lr_change", "resume_data_mismatch", "resume_incomplete",
        "memory_growth", "memory_pressure", "allocator_retries",
    ):
        parts = []
    elif kind == "data_stalled":
        parts = [incident.get("reason")]
    elif kind == "epoch_order_repeated":
        parts = [incident.get("epoch")]
    elif kind == "loss_mask_empty":
        parts = [incident.get("scope"), incident.get("label_convention")]
    elif kind == "hardware_errors":
        parts = sorted(incident.get("xid") or ())
    elif kind == "gpu_throttled":
        parts = sorted(str(r) for r in incident.get("reasons") or ())
    elif kind == "input_starvation":
        parts = [incident.get("rule")]
    else:
        parts = {k: v for k, v in incident.items() if k != "scalars"}
    return json.dumps([kind, step, parts], sort_keys=True, default=str)


def _without_scalars(incident: Mapping[str, Any]) -> dict[str, Any]:
    """The logged values around an incident are each rank's own data and differ by construction."""
    return {k: v for k, v in incident.items() if k != "scalars"}


def _empty_step_ranges(incident: Mapping[str, Any]) -> Iterable[tuple[int, int]]:
    ranges = incident.get("all_empty_step_ranges")
    if isinstance(ranges, list):
        for pair in ranges:
            if (isinstance(pair, list) and len(pair) == 2
                    and all(type(n) is int for n in pair) and pair[0] <= pair[1]):
                yield pair[0], pair[1]
    # Older reports have individual IDs and may also retain the first
    # completely empty step after it has fallen out of their recent list.
    steps = incident.get("all_empty_steps")
    if isinstance(steps, list):
        for step in steps:
            if type(step) is int:
                yield step, step
    first = incident.get("first_all_empty_step")
    if type(first) is int:
        yield first, first
    step = incident.get("step")
    if type(step) is int and incident.get("all_microbatches_empty") is True and incident.get("coverage_complete") is True:
        yield step, step


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _intersect_ranges(left: list[tuple[int, int]], right: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Intersect two sorted, disjoint range lists without expanding their step IDs."""
    common = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start <= end:
            common.append((start, end))
        if left[i][1] == end:
            i += 1
        if right[j][1] == end:
            j += 1
    return common


def _group_incidents(
    looks: Mapping[int, Mapping[str, Any]],
    judged: list[int],
    *,
    unknown_count: int = 0,
    status: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The incidents of the ranks whose reports are current, grouped across ranks.

    Incidents with the same identity are one group with the ranks that show it; those that
    differ in kind, step or what they name are separate groups, so an incident on one rank is
    listed with that rank alone. A group holds one incident, the first rank's, and says whether
    the other ranks' incidents differ from it in their numbers (not counting `scalars`: the
    incident's logged context is the first rank's).
    """
    groups: dict[str, dict[str, Any]] = {}
    for number in judged:
        counted: set[str] = set()
        # Stamped from this version's table first, so a report without `class` groups the same.
        with_classes(i for i in looks[number]["report"]["incidents"] if isinstance(i, dict) and "kind" in i)
        for incident in looks[number]["report"]["incidents"]:
            if not isinstance(incident, dict) or "kind" not in incident:
                continue
            identity = _incident_identity(incident)
            if identity in counted:
                continue
            counted.add(identity)
            group = groups.get(identity)
            if group is None:
                groups[identity] = {"kind": incident["kind"], "step": incident.get("step"), "ranks": [number],
                                    "incident_rank": number, "numbers_differ": False, "incident": incident,
                                    "members": [incident]}
            else:
                group["ranks"].append(number)
                group["members"].append(incident)
                if not group["numbers_differ"] and _without_scalars(incident) != _without_scalars(group["incident"]):
                    group["numbers_differ"] = True
    order = {kind: i for i, kind in enumerate(SERVER_KINDS)}
    found = sorted(
        groups.values(),
        key=lambda g: (order.get(g["kind"], len(order)), g["step"] if isinstance(g["step"], int) else -1, g["ranks"][0]),
    )
    status_ws = (status.get("world_size") if isinstance(status, Mapping) else None)
    status_ws = status_ws if isinstance(status_ws, int) and not isinstance(status_ws, bool) and status_ws > 0 else None

    rank_empty_ranges: dict[int, list[tuple[int, int]]] = {}
    rank_lm_inc: dict[int, dict[str, Any]] = {}
    all_lm_ws: set[int] = set()
    for number in judged:
        for incident in looks[number]["report"]["incidents"]:
            if not isinstance(incident, dict) or incident.get("kind") != "loss_mask_empty":
                continue
            rank_lm_inc.setdefault(number, incident)
            ws = incident.get("world_size")
            if isinstance(ws, int) and not isinstance(ws, bool) and ws > 0:
                all_lm_ws.add(ws)
            rank_empty_ranges.setdefault(number, []).extend(_empty_step_ranges(incident))

    expected_lm = status_ws if status_ws is not None else (next(iter(all_lm_ws)) if len(all_lm_ws) == 1 else None)
    common: list[tuple[int, int]] = []
    if (
        unknown_count == 0
        and expected_lm is not None
        and len(judged) == expected_lm
        and len(rank_empty_ranges) == expected_lm
    ):
        common = _merge_ranges(rank_empty_ranges[judged[0]])
        for rank in judged[1:]:
            if not common:
                break
            common = _intersect_ranges(common, _merge_ranges(rank_empty_ranges[rank]))

    if common:
        first_full = common[0][0]
        history = empty_step_fields(common)
        history["through_step"] = common[-1][1]
        history["steps_affected"] = sum(end - start + 1 for start, end in common)
        all_ranks_sorted = sorted(judged)
        matched_group: dict[str, Any] | None = None
        for g in found:
            if (
                g["kind"] == "loss_mask_empty"
                and g["step"] == first_full
                and all(
                    m.get("all_microbatches_empty") is True and m.get("coverage_complete") is True
                    for m in g["members"]
                )
            ):
                matched_group = g
                break
        if matched_group is not None:
            if len(matched_group["ranks"]) < len(all_ranks_sorted):
                matched_group["numbers_differ"] = True
            matched_group["ranks"] = all_ranks_sorted
            matched_group["incident"] = {
                **{k: v for k, v in matched_group["incident"].items() if k != "all_empty_step_ranges"},
                "entire_update_empty": True,
                "scope": "update",
                "ranks_covered": expected_lm,
                "all_microbatches_empty": True,
                "coverage_complete": True,
                **history,
            }
        else:
            first_rank = all_ranks_sorted[0]
            base_inc = rank_lm_inc[first_rank]
            convs = {
                rank_lm_inc[r].get("label_convention")
                for r in all_ranks_sorted
                if isinstance(rank_lm_inc[r].get("label_convention"), str) and rank_lm_inc[r].get("label_convention")
            }
            synth: dict[str, Any] = {
                "kind": "loss_mask_empty",
                **_class_key("loss_mask_empty"),
                "step": first_full,
                **history,
                "scope": "update",
                "coverage_complete": True,
                "all_microbatches_empty": True,
                "entire_update_empty": True,
                "ranks_covered": expected_lm,
                "world_size": expected_lm,
            }
            if len(convs) == 1:
                synth["label_convention"] = next(iter(convs))
            if base_inc.get("first_all_empty_step") == first_full and isinstance(base_inc.get("first_all_empty_microbatches"), list):
                synth["microbatches"] = base_inc["first_all_empty_microbatches"]
            found.append({
                "kind": "loss_mask_empty",
                "step": first_full,
                "ranks": all_ranks_sorted,
                "incident_rank": first_rank,
                "numbers_differ": True,
                "incident": synth,
                "members": [rank_lm_inc[r] for r in all_ranks_sorted],
            })
            found.sort(
                key=lambda g: (order.get(g["kind"], len(order)), g["step"] if isinstance(g["step"], int) else -1, g["ranks"][0])
            )

    out = []
    for index, group in enumerate(found):
        inc = group["incident"]
        out.append({
            "id": index, "kind": group["kind"], **_class_key(group["kind"]), "step": group["step"],
            "ranks": group["ranks"], "rank_ranges": _rank_ranges(group["ranks"]),
            "on_all_judged_ranks": len(group["ranks"]) == len(judged),
            "numbers_differ": group["numbers_differ"], "incident_rank": group["incident_rank"],
            "incident": inc,
        })
    return out


# --- What was checked, for the whole run --------------------------------------------------
#
# The all-ranks view carries `kind_checks` too: one entry for each of the 35 kinds, with the
# same three values and the same `enough_history` as one rank's evidence, so `checked_counts`,
# `kinds_by_value` and `kind_history` read it as they read a rank's. The rule (`run_kind_checks`):
#
#   1. Only judged ranks count (those whose report is current). A rank that is not judged is
#      named beside the count (`unknown_ranks`) and is in no value: it is never "checked".
#   2. For a kind read from one rank's step records (the server's 27), the worst judged rank
#      gives the run's value: `unavailable` if any judged rank is, else `not_configured` if
#      any is, else `checked`. So `checked` means checked on every judged rank, and "nothing
#      found" for it is said of every judged rank. When the judged ranks differ, the entry
#      lists them by value under `ranks`; a kind that is `not_configured` or `unavailable`
#      for the run can so be checked, and even reported, on the ranks named there.
#   3. History the same way: `enough_history` is false when any judged rank is short of it
#      (`not_enough_history_ranks`), is left out when none is short and some rank's report
#      does not say (`history_not_stated_ranks`; `kind_history` reads that as `not_stated`,
#      never as enough), and is true only when every judged rank has enough. `records` is
#      the fewest any judged rank has and `records_needed` the most any needs.
#   4. `job_stalled`, `rank_silent` and the three file kinds belong to the run, not to a
#      rank: they are `other_kind_checks` of the run's status (expected, since the source is
#      a store) and of the files given.
#   5. The two cross-rank kinds are judged for the run, by rule 2 over what each judged rank
#      brings to the comparison, and need two ranks: `memory_imbalance` is `checked` when
#      every judged rank's report has a peak memory reading and there are at least two;
#      `duplicate_batches`, which the judge compares and the server puts in its status, when the
#      status's `ranks_compared` lists every judged rank and at least two ranks
#      (`unavailable` without a status). A judged rank it does not list is `not_configured`
#      for the comparison, unless its own report says its data could not be read, and is
#      named under `not_compared_ranks` when it recorded `data`: the judge compares the
#      ranks whose parts it has read since it started, and only hashed batches. A status
#      from a server before `ranks_compared` (Nov 18, 2026) does not say which ranks it
#      compared, so then the ranks that recorded `data` count, with a `note` that says so.
#   6. When no rank is judged, or a judged rank's report has no usable `kind_checks` (a
#      server older than the key wrote it), there is no run-level object and no count:
#      `kind_checks_not_stated` says why and names the ranks. A count over the ranks that do
#      say would read as the run's.
#   7. `degraded` is as before and agrees with it: a judged rank's `not_checked` entry makes
#      a kind `unavailable` on that rank, so for the run, and already degrades the run state.
_CROSS_RANK_NEEDS = {
    "duplicate_batches": "data (session.watch_loader) on every judged rank, at least two ranks, and the server's"
                         " progress status (watchdog.json)",
    "memory_imbalance": "system.cuda (system=True) on every judged rank, and at least two ranks",
    "replica_activation_mismatch": "replica_probe (replica_probe=True, with probe= and replica_group=) on every judged"
                                   " rank, and at least two ranks",
}
_DATA_KIND = "data_stalled"  # a server kind judged from `data`: its `records` count the steps that carried it
_MEMORY_KIND = "memory_pressure"  # a server kind judged from `system.cuda`
# Kinds named in one part of the count line before the rest are counted.
CHECKED_LINE_KINDS = 6


def stated_kind_checks(report: Any) -> Mapping[str, Any] | None:
    """A server report's `kind_checks` when it gives every one of the server's kinds one of
    the three values, else None (a server older than the key wrote the report). The test
    `_report_evidence` applies before it takes them. A kind among the report's incidents is
    never `not_configured` (`checked_where_reported`)."""
    checks = report.get("kind_checks") if isinstance(report, Mapping) else None
    if isinstance(checks, Mapping) and all(
        isinstance(checks.get(kind), Mapping) and checks[kind].get("value") in KIND_CHECK_VALUES for kind in SERVER_KINDS
    ):
        incidents = report.get("incidents")
        return checked_where_reported(checks, incidents if isinstance(incidents, (list, tuple)) else ())
    return None


def _worst_value(by_rank: Mapping[int, Mapping[str, Any]]) -> str:
    """The worst judged rank's value: `KIND_CHECK_VALUES` is in that order, best first."""
    return max((check["value"] for check in by_rank.values()), key=KIND_CHECK_VALUES.index)


def _ranks_by_value(by_rank: Mapping[int, Mapping[str, Any]]) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for value in KIND_CHECK_VALUES:
        ranks = sorted(rank for rank, check in by_rank.items() if check["value"] == value)
        if ranks:
            found[value] = ranks
    return found


def _run_check(by_rank: Mapping[int, Mapping[str, Any]], needs: str) -> dict[str, Any]:
    """One kind for the run from its entry on each judged rank (rules 2 and 3 above)."""
    value = _worst_value(by_rank)
    ranks = _ranks_by_value(by_rank)
    stated = {rank: check.get("enough_history") for rank, check in by_rank.items()}
    short = sorted(rank for rank, enough in stated.items() if enough is False)
    silent = sorted(rank for rank, enough in stated.items() if not isinstance(enough, bool))
    # Only what a checked rank says of its history is listed: the others have no rule running.
    warming = [rank for rank in short if by_rank[rank]["value"] == "checked"]
    not_stated = [rank for rank in silent if by_rank[rank]["value"] == "checked"]
    seen = [check["records"] for check in by_rank.values() if isinstance(check.get("records"), int)]
    needed = [check["records_needed"] for check in by_rank.values() if isinstance(check.get("records_needed"), int)]
    first_unavailable = next((by_rank[rank] for rank in ranks.get("unavailable", ())), None)
    return {
        "value": value,
        **({"enough_history": not short} if short or not silent else {}),
        **({"records": min(seen)} if len(seen) == len(by_rank) else {}),
        **({"records_needed": max(needed)} if len(needed) == len(by_rank) else {}),
        "needs": needs,
        **({"note": noted} if (noted := next((c["note"] for c in by_rank.values() if isinstance(c.get("note"), str)), None))
           and value == "checked" else {}),
        **({key: first_unavailable.get(key) for key in ("check", "reason")} if first_unavailable is not None else {}),
        **({"ranks": ranks} if len(ranks) > 1 else {}),
        **({"not_enough_history_ranks": warming} if warming else {}),
        **({"history_not_stated_ranks": not_stated} if not_stated else {}),
    }


def _run_parameters_not_judged(check: dict[str, Any], by_rank: Mapping[int, Mapping[str, Any]]) -> None:
    """The run's `stalled_weights` entry names the parameters some rank did not judge (rules
    contract, part 5): the sorted union of the ranks' `parameters_not_judged`, and
    `parameters_not_judged_by_rank` (rank, as a string, to its list) when the judged ranks' lists
    differ. A judged rank without the key judged every parameter it read: its list is empty, and
    it is in the map only through that difference, by its absence."""
    _run_names_not_judged(check, by_rank, "parameters_not_judged")


def _run_below_precision(check: dict[str, Any], by_rank: Mapping[int, Mapping[str, Any]]) -> None:
    """The run's `stalled_weights` entry shows the stalls some rank's entry shows under `below_precision` (the stalls of
    weights held as 16-bit floats, not incidents): `below_precision` with the `ranks` that show one, the earliest
    `step`, the `parameters` the ranks name (sorted, the first 20), the largest `count` of one rank, whether an
    optimizer that stepped holds them (`optimizer`), and the reason; and `below_precision_by_rank` (rank, as a string, to its own entry), so no rank's is lost."""
    held = {rank: dict(found["below_precision"]) for rank, found in sorted(by_rank.items())
            if isinstance(found, Mapping) and isinstance(found.get("below_precision"), Mapping)}
    if not held:
        return
    steps = [entry["step"] for entry in held.values() if isinstance(entry.get("step"), int)]
    counts = [entry["count"] for entry in held.values() if isinstance(entry.get("count"), int)]
    names = sorted({str(name) for entry in held.values() for name in entry.get("parameters") or ()})
    # Whether an optimizer that stepped holds them: `known` while every rank's entry says so, else the first rank's
    # reason with the ranks it is not known on.
    unknown = [rank for rank, entry in held.items()
               if not (isinstance(entry.get("optimizer"), Mapping) and entry["optimizer"].get("state") == "known")]
    optimizer = ({"state": "known"} if not unknown else
                 {"state": "unknown", "ranks": unknown,
                  "reason": (held[unknown[0]].get("optimizer") or {}).get("reason", "not recorded by this capture")})
    classed: dict[str, Any] = {}
    for entry in held.values():  # the rows that classed a stall later than its onset, the first rank's for a name
        for name, step in (entry.get("classed_at") or {}).items() if isinstance(entry.get("classed_at"), Mapping) else ():
            classed.setdefault(str(name), step)
    check["below_precision"] = {
        "ranks": list(held), **({"step": min(steps)} if steps else {}), "parameters": names[:20],
        **({"count": max(counts)} if counts else {}), "optimizer": optimizer,
        **({"classed_at": dict(list(classed.items())[:20])} if classed else {}),
        "reason": next((entry["reason"] for entry in held.values() if isinstance(entry.get("reason"), str)),
                       BELOW_PRECISION_REASON),
    }
    check["below_precision_by_rank"] = {str(rank): entry for rank, entry in held.items()}


def _run_names_not_judged(check: dict[str, Any], by_rank: Mapping[int, Mapping[str, Any]], key: str) -> None:
    """The run's entry names what some rank's entry names under `key` (`parameters_not_judged`, or
    an activation kind's `modules_not_judged`, EV-03): the sorted union, and `<key>_by_rank` (rank,
    as a string, to its list) when the judged ranks' lists differ, a rank without the key counting
    as an empty list."""
    lists = {rank: sorted({str(name) for name in found.get(key) or ()})
             for rank, found in by_rank.items() if isinstance(found, Mapping)}
    union = sorted({name for names in lists.values() for name in names})
    if not union:
        return
    check[key] = union
    if len({tuple(names) for names in lists.values()}) > 1:
        check[f"{key}_by_rank"] = {str(rank): names for rank, names in sorted(lists.items()) if names}


def _run_starting_state(check: dict[str, Any], by_rank: Mapping[int, Mapping[str, Any]]) -> None:
    """The run's `moe_imbalance` entry names the routers some rank's entry lists as still in their
    starting state (EV-03; rules contract, part 3): `starting_state`, one `{"router", "samples"}`
    for each router named, with the fewest samples any rank gives it, in the order the ranks name
    them, and `starting_state_by_rank` (rank, as a string, to its list) when the judged ranks'
    lists differ. `enough_history` is then false for the run, as it is for the rank. Not on an
    entry that is `unavailable`, as a rank's is not."""
    lists = {rank: [dict(item) for item in found.get("starting_state") or () if isinstance(item, Mapping)]
             for rank, found in by_rank.items() if isinstance(found, Mapping)}
    if not any(lists.values()) or check.get("value") == "unavailable":
        return
    merged: dict[str, dict[str, Any]] = {}
    for rank in sorted(lists):
        for item in lists[rank]:
            name = str(item.get("router"))
            held = merged.get(name)
            fewer = held is not None and _count(item.get("samples")) and (
                not _count(held.get("samples")) or item["samples"] < held["samples"])
            if held is None or fewer:
                merged[name] = {"router": item.get("router"), "samples": item.get("samples")}
    check["starting_state"] = list(merged.values())
    check["enough_history"] = False
    if len({json.dumps(items, sort_keys=True, default=str) for items in lists.values()}) > 1:
        check["starting_state_by_rank"] = {str(rank): items for rank, items in sorted(lists.items()) if items}


def _cross_rank_check(kind: str, brings: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """A kind that compares ranks, from what each judged rank brings to the comparison
    (rule 5): the worst rank gives the value, and one rank alone compares with nothing."""
    check = {key: value for key, value in _run_check(brings, _CROSS_RANK_NEEDS[kind]).items()
             if key not in ("records", "records_needed", "not_enough_history_ranks", "history_not_stated_ranks")}
    if check["value"] == "checked" and len(brings) < 2:
        check["value"] = "not_configured"
    check["enough_history"] = check["value"] == "checked"
    return {"value": check["value"], "enough_history": check["enough_history"],
            **{key: value for key, value in check.items() if key not in ("value", "enough_history")}}


def run_kind_checks(
    rank_checks: Mapping[int, Mapping[str, Any]],
    others: Mapping[str, Mapping[str, Any]],
    *,
    memory: Mapping[int, Any],
    status: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """`kind_checks` for a whole run (the rule is in the comment above).

    `rank_checks` is each judged rank's `kind_checks` from its server's report
    (`stated_kind_checks`; at least one rank), `others` the run's `other_kind_checks`,
    `memory` each judged rank's latest memory reading (`memory` in its report) and `status`
    the server's status or None.
    """
    checks: dict[str, dict[str, Any]] = {
        kind: _run_check({rank: found[kind] for rank, found in rank_checks.items()}, INPUT_NEEDS[KIND_INPUTS[kind]])
        for kind in SERVER_KINDS
    }
    _run_parameters_not_judged(checks[GRADS_NOT_READ_NAMED], {rank: found[GRADS_NOT_READ_NAMED] for rank, found in rank_checks.items()})
    _run_below_precision(checks["stalled_weights"], {rank: found["stalled_weights"] for rank, found in rank_checks.items()})
    # What `_run_check` leaves out of a rank's entry and the run's must say, with its ranks (EV-03).
    for kind in LAYERS_NOT_READ_KINDS:
        _run_names_not_judged(checks[kind], {rank: found[kind] for rank, found in rank_checks.items()}, "modules_not_judged")
    _run_starting_state(checks["moe_imbalance"], {rank: found["moe_imbalance"] for rank, found in rank_checks.items()})
    checks.update({kind: dict(check) for kind, check in others.items()})

    def brings(has: Any, kind: str) -> dict[int, dict[str, Any]]:
        # A rank without the input is not configured for the comparison, unless its own
        # report says the input could not be read.
        found: dict[int, dict[str, Any]] = {}
        for rank, own in rank_checks.items():
            if has(rank):
                found[rank] = {"value": "checked", "enough_history": True}
            elif own[kind].get("value") == "unavailable":
                found[rank] = {"value": "unavailable", "enough_history": False,
                               "check": own[kind].get("check"), "reason": own[kind].get("reason")}
            else:
                found[rank] = {"value": "not_configured", "enough_history": False}
        return found

    def peak(rank: int) -> bool:
        reading = memory.get(rank)
        return isinstance(reading, Mapping) and _finite_number(reading.get("peak_allocated")) is not None

    checks["memory_imbalance"] = _cross_rank_check("memory_imbalance", brings(peak, _MEMORY_KIND))
    recorded = [rank for rank in rank_checks if rank_checks[rank][_DATA_KIND].get("records")]
    compared = _ranks_compared(status)
    if compared is None:
        duplicates = _cross_rank_check("duplicate_batches", brings(lambda rank: rank in recorded, _DATA_KIND))
        if duplicates["value"] == "checked":
            if status is None:
                duplicates = {**_unavailable({"check": "status", "reason": _NO_STATUS}, enough_history=False,
                                             needs=duplicates["needs"])}
            else:
                # A server before `ranks_compared` names the ranks it compared only in a finding, so this
                # is what the ranks recorded, not proof that the server held every rank's batches.
                duplicates["note"] = ("the server compares the ranks whose stores it has read since it started, and"
                                      " its status names them only when it finds a duplicate")
    else:
        # What the judge compared: one rank alone compared with nothing.
        listed = set(compared) if len(set(compared)) >= 2 else set()
        duplicates = _cross_rank_check("duplicate_batches", brings(lambda rank: rank in listed, _DATA_KIND))
        missed = sorted(rank for rank in recorded if rank not in compared)
        if len(recorded) == 1 and not listed:
            # One rank observed: it has no rank to be compared with (contract, section 2).
            duplicates["value"], duplicates["enough_history"] = "not_configured", False
            duplicates["note"] = NO_PEER_WORDS
        elif missed:
            duplicates["not_compared_ranks"] = missed
            many = len(missed) != 1
            duplicates["note"] = (
                f"rank{'s' if many else ''} {_rank_ranges(missed, 8)} recorded data and {'are' if many else 'is'} not"
                " in the server's `ranks_compared`: the judge compares the ranks whose parts it has read since it started"
                " (none right after a restart), and only batches with a batch hash")
    # A rank whose batches could not be read on some steps (its data_json, `CROSS_RANK_COLUMNS`) was not compared there.
    # Only from the judge's count (`_cross_unread`), which counts the rows the comparison reads: a rank's own data
    # kinds also count the rows a later attempt replaced, which the resume rules read and this comparison does not.
    unread = _cross_unread(status, "data_json")
    if unread:
        # Whatever the comparison of the batches read says: a rank none of whose batches could be read reads as
        # having none, which would leave one rank "with no peer" (not_configured) though two recorded batches.
        duplicates = _cross_unread_check("duplicate_batches", "data_json", duplicates, unread)
    checks["duplicate_batches"] = duplicates
    # Not compared by this version: `not_configured` for the run, or `unavailable` where a rank's own column was
    # not read (`other_kind_checks`), with what the comparison needs.
    probe = checks["replica_activation_mismatch"]
    checks["replica_activation_mismatch"] = {**probe, "needs": _CROSS_RANK_NEEDS["replica_activation_mismatch"]}
    return {kind: checks[kind] for kind in INCIDENT_CLASSES}


def _ranks_compared(status: Mapping[str, Any] | None) -> list[int] | None:
    """The ranks whose batch hashes the judge compared, from the server's status (`ranks_compared`,
    written whether or not a duplicate is found); None when the status does not say: none was
    read, or a server before the key wrote it."""
    found = status.get("ranks_compared") if isinstance(status, Mapping) else None
    if isinstance(found, list) and all(isinstance(rank, int) and not isinstance(rank, bool) for rank in found):
        return found
    return None


def _all_ranks_kind_checks(
    evidence: dict[str, Any],
    looks: Mapping[int, Mapping[str, Any]],
    status: Mapping[str, Any] | None,
    *,
    flight_recorder: bool,
    traincheck: bool,
) -> None:
    """Put what was checked into the all-ranks evidence: `kind_checks` for the run, or
    `kind_checks_not_stated` with why there is none, and on each judged rank's entry
    `kind_counts`, the count of its own report's kinds (the server's 27). With no rank judged and ranks judged up to
    their capture's stop (`judged_to_stop_ranks`), what those checked on the steps they stored (Dec 4, 2026)."""
    judged = evidence["judged_ranks"] or list(evidence.get("judged_to_stop_ranks") or ())
    stated = {n: found for n in judged if (found := stated_kind_checks(looks[n]["report"])) is not None}
    for entry in evidence["ranks"]:
        if entry["rank"] in stated:
            entry["kind_counts"] = {**(checked_counts({"kind_checks": stated[entry["rank"]]}) or {}), "kinds": len(SERVER_KINDS)}
    silent = [n for n in judged if n not in stated]
    if not judged:
        evidence["kind_checks_not_stated"] = {
            "code": "no_judged_rank", "ranks": [],
            "detail": "no rank is judged, so nothing is said about what was checked",
        }
        return
    if silent:
        evidence["kind_checks_not_stated"] = {
            "code": "report_without_kind_checks", "ranks": silent,
            "detail": f"the report of rank{'s' if len(silent) != 1 else ''} {_rank_ranges(silent, 8)} does not say what was"
                      " checked (`kind_checks`: an older tensorquill-server wrote it), so the kinds are not counted for"
                      " the run",
        }
        return
    others = other_kind_checks(
        status=status, status_expected=True, not_checked=evidence.get("not_checked", ()),
        flight_recorder=flight_recorder, traincheck=traincheck,
    )
    evidence["kind_checks"] = run_kind_checks(
        stated, others, memory={n: looks[n]["report"].get("memory") for n in judged}, status=status)


_STATUS_INCIDENT_KINDS = ("job_stalled", "rank_silent", "duplicate_batches")  # from the server's status


def combine_rank_evidence(
    per_rank: Mapping[int, Mapping[str, Any]],
    *,
    status: Mapping[str, Any] | None = None,
    status_expected: bool = False,
    unknown_ranks: Mapping[int, str] | None = None,
    memory: Mapping[int, Any] | None = None,
    replica_records: Iterable[Mapping[str, Any]] | None = None,
    drift_tolerance: float = DRIFT_TOLERANCE,
    attempt_order: Mapping[tuple[str, Any], list[Any]] | None = None,
) -> dict[str, Any]:
    """The run-level part of the all-ranks view, built from one evidence per judged rank.

    The ranks' replica observations (SDK-22) are compared across ranks here. For local files,
    `replica_records` are every rank's records as written (all of them, not one rank's resolved
    ones), compared by `compare_replicas` with `drift_tolerance` and `attempt_order` (each rank's
    attempts oldest first, for a rank in several files). For a store, the server's result is
    taken from `status` (`replica` in `watchdog.json`), and `replica_not_stated` says when the
    status has none. Either way the result is under `replica`, its first incident from
    observations is a run incident, and `kind_checks`' `replica_drift` entry says what was
    compared (`replica_kind_check`). Records without an observation give no `replica` key.

    For the ranks `all_ranks_evidence` cannot read as a whole: a run of local `.jsonl` files
    (each rank judged by `build_evidence`, or read from its evidence file), and a store whose
    ranks are not all current (some judged from their reports, some from their parts). It
    applies the view's rules and no other: incidents grouped across ranks by
    `_incident_identity` (`incident_groups`), the run's own incidents apart (`run_incidents`:
    the server's status, read once, and `memory_imbalance` across ranks), what was checked by
    `run_kind_checks` (`kind_checks`, or `kind_checks_not_stated`), and `run_state` over all of
    it. `unknown_ranks` are the ranks with no evidence, with why: they are in no value.

    `status` is the server's status for a store (`status_expected=True`); a local run has none,
    and then `duplicate_batches`, which only the judge beside a server compares, is `not_configured`.
    `memory` is each rank's latest memory reading where its evidence does not carry it (a
    server report's `memory`). An evidence may carry `last_step`, which the caller knows from
    the records or the report; the run's is `{"min", "max"}` over the judged ranks.

    A rank that the status shows to be judged by an earlier attempt (`_not_current_by_status`:
    marked `attempt_without_steps`, or shown at another attempt than its evidence's report) is
    moved to the unknown ranks, as `earlier_attempt` with why, and is in no value (L6).
    """
    unknown = dict(unknown_ranks or {})
    # The ranks whose capture stopped while training went on (`capture_stopped_in`, Dec 4, 2026), by the server's status
    # or a local file's stop notice (`run_end`): each is named with its stop, whatever else leaves it unknown.
    named = capture_stopped_in(status, [*per_rank, *unknown],
                               {n: found.get("run_end") for n, found in per_rank.items()})
    if status is not None:
        earlier = _not_current_by_status(status, {
            n: _whole_attempt((per_rank[n].get("detection") or {}).get("report_attempt")) for n in per_rank})
        for number, why in earlier.items():
            unknown[number] = f"{EARLIER_ATTEMPT}: {why}"
        per_rank = {n: found for n, found in per_rank.items() if n not in earlier}
    # Its incidents on the steps it stored count as any rank's, and it is unknown from the stop on, never judged,
    # current or clean.
    stopped = {n: stop for n, stop in named.items() if n in per_rank}
    for number in stopped:
        unknown[number] = f"{CAPTURE_STOPPED_LOOK}: {capture_stopped_words({number: stopped[number]})}"
    counted = sorted(per_rank)  # the ranks whose incidents count
    judged = [n for n in counted if n not in stopped]
    # The ranks whose stored steps give the last step and what was checked: the judged ones, else those judged up to
    # their stop (every rank stopped: its stored steps were judged all the same).
    basis = judged or sorted(stopped)
    stream = ((list(status["incidents"]) if isinstance(status.get("incidents"), list) else detect_watchdog_incidents(status))
              if status is not None else [])
    looks = {n: {"report": {"incidents": [dict(i) for i in per_rank[n].get("incidents") or ()
                                          if isinstance(i, Mapping) and not (status is not None and i.get("kind") in _STATUS_INCIDENT_KINDS)]}}
             for n in counted}
    groups = _group_incidents(looks, counted, unknown_count=len(unknown), status=status)
    readings = {n: (memory or {}).get(n, per_rank[n].get("memory")) for n in judged}
    run_incidents = [dict(i) for i in stream]
    imbalance = detect_memory_imbalance(readings)
    if imbalance is not None:
        run_incidents.append(imbalance)
    with_classes(run_incidents)
    not_checked = [dict(item) for n in basis for item in per_rank[n].get("not_checked") or () if isinstance(item, Mapping)]
    steps = [s for n in basis if isinstance(s := per_rank[n].get("last_step"), int) and not isinstance(s, bool)]
    # What the judged ranks were judged with (lane AD1): some by their server's report, some by the
    # detectors here, each with its own six. As the all-ranks view lists them, and only when one of
    # them is not the default or the ranks differ, as `build_evidence` lists its own: a run judged
    # at the defaults throughout is what it was.
    by_thresholds = _thresholds_by_rank({n: _judged_thresholds(per_rank[n]) for n in basis})
    differing = len(by_thresholds) > 1
    combined: dict[str, Any] = {
        "rank_count": len(set(judged) | set(unknown)),
        "judged_ranks": judged,
        "unknown_ranks": sorted(unknown),
        **({"capture_stopped_ranks": sorted(named),
            "capture_stopped": {str(n): dict(stop) for n, stop in named.items()}} if named else {}),
        # Of those, the ranks judged up to their stop, whose incidents count, with the last step judged and how many
        # incidents (Dec 4, 2026).
        **({"judged_to_stop_ranks": sorted(stopped),
            "judged_to_stop": {str(n): {"through_step": per_rank[n].get("last_step"),
                                        "incidents": sum(1 for group in groups if n in group["ranks"]),
                                        **_kinds_judged(stated_kind_checks(per_rank[n]))}
                               for n in sorted(stopped)}} if stopped else {}),
        "ranks_with_incidents": sorted({n for group in groups for n in group["ranks"]}),
        "last_step": {"min": min(steps), "max": max(steps)} if steps else None,
        **({"thresholds": by_thresholds[0]["thresholds"]}
           if by_thresholds and (differing or _off_default(by_thresholds[0]["thresholds"])) else {}),
        **({"thresholds_by_rank": by_thresholds} if differing else {}),
        "incident_groups": groups,
        "run_incidents": run_incidents,
        **({"stopped_stacks": stacks} if (stacks := group_stopped_stacks(status)) else {}),
        # Each judged rank's probe head numbers, from its evidence (L20).
        **({"head_trends_by_rank": heads} if (heads := _head_trends_by_rank(
            {n: per_rank[n].get("head_trends") for n in judged})) else {}),
        **({"skipped_updates_by_rank": skips} if (skips := _skipped_updates_by_rank(
            {n: per_rank[n].get("skipped_updates") for n in judged})) else {}),
        **({"checkpoint_tensors_by_rank": blocks} if (blocks := _checkpoint_tensors_by_rank(
            {n: per_rank[n].get("checkpoint_tensors") for n in judged})) else {}),
        # How each rank's observations were made and what it measured, with its rank (EV-04), and
        # what each rank did not check (EV-02): only where a rank has them.
        **_rank_blocks({n: per_rank[n] for n in judged}),
        **({"not_checked_by_rank": unchecked} if (unchecked := _not_checked_by_rank(
            {n: per_rank[n].get("not_checked") for n in judged})) else {}),
        # The rows the server dropped and the batches it refused, as the all-ranks view's `watchdog`
        # block gives them (L22, lane AD1): only when the status holds such counts, so the
        # evidence of a run that dropped and refused none is what it was.
        **({"watchdog": {**{k: status[k] for k in (
            "summary", "written_at_ms", "world_size", "pauses", "recommended_silent_seconds",
            "silent_floor_seconds", "critical_seconds",
        ) if k in status}, **said}} if (said := _dropped_rows_said(status)) else {}),
    }
    stated = {n: found for n in basis if (found := stated_kind_checks(per_rank[n])) is not None}
    silent = [n for n in basis if n not in stated]
    if not basis:
        combined["kind_checks_not_stated"] = {"code": "no_judged_rank", "ranks": [],
                                              "detail": "no rank is judged, so nothing is said about what was checked"}
    elif silent:
        combined["kind_checks_not_stated"] = {
            "code": "report_without_kind_checks", "ranks": silent,
            "detail": f"the evidence of rank{'s' if len(silent) != 1 else ''} {_rank_ranges(silent, 8)} does not say what"
                      " was checked (`kind_checks`: an older version wrote it), so the kinds are not counted for the run",
        }
    else:
        others = other_kind_checks(status=status, status_expected=status_expected, not_checked=not_checked,
                                   flight_recorder=False, traincheck=False)
        checks = run_kind_checks(stated, others, memory=readings, status=status)
        if status is None and not status_expected:
            # No judge compared the ranks' batches: not looked for, which is not "unavailable".
            checks["duplicate_batches"] = {"value": "not_configured", "enough_history": False,
                                           "needs": _CROSS_RANK_NEEDS["duplicate_batches"]}
        combined["kind_checks"] = checks
        _cross_unread_not_checked({"duplicate_batches": checks["duplicate_batches"]}, not_checked)
    replica_records = None if replica_records is None else list(replica_records)  # read twice: below and the activations
    if replica_records is not None:
        listed = [dict(r) for r in replica_records]
        if any(_observation(r) is not None for r in listed):
            result, details = _replica_judged(listed, drift_tolerance, attempt_order)
            _fold_replica(combined, _replica_object(result, drift_tolerance), None, run_incidents, not_checked, details)
    else:
        _fold_replica(combined, *_replica_from_status(status), run_incidents, not_checked)
    _cross_unread_not_checked({"replica_drift": (combined.get("kind_checks") or {}).get("replica_drift")}, not_checked)
    if replica_records is not None:
        _fold_activation(combined, activation_across_ranks(replica_records, attempt_order=attempt_order), run_incidents,
                         not_checked)
    else:
        found = status.get("replica") if isinstance(status, Mapping) else None
        _fold_activation(combined, found.get("probe") if isinstance(found, Mapping) else None, run_incidents, not_checked,
                         replica=found)
    with_classes(run_incidents)
    incidents = [group["incident"] for group in groups] + run_incidents
    combined["run_state"] = run_state(
        incidents=incidents, steps_judged=bool(steps) or bool(stopped),
        status=status, status_age=_status_age(status), not_checked=not_checked, unknown_ranks=unknown,
        judged_ranks=judged, status_expected=status_expected,
        # The attempt a rank's evidence was judged from, when it says (a server report's).
        judged_attempts={n: _whole_attempt((per_rank[n].get("detection") or {}).get("report_attempt")) for n in judged},
        # A rank's local file with a stop notice beside it (`run_end`, WAVE_AS_CONTRACT.md 5.1).
        stopped_here={n: stop for n in counted if (stop := _ended_stop(n, per_rank[n].get("run_end"))) is not None},
        judged_to_stop=combined.get("judged_to_stop"),
    )
    return combined


# --- the cross-rank activation compare in an all-ranks view (`activation_compare`) ---------------------------------


def activation_across_ranks(
    records: Iterable[Mapping[str, Any]], *, attempt_order: Mapping[tuple[str, Any], list[Any]] | None = None,
) -> dict[str, Any] | None:
    """The ranks' activations compared (`activation_compare.compare_probes`) from a run's local rank files, as the
    judge puts it under the status's `replica.probe`; None when no record holds a `replica_probe`. `records` are every
    rank's records as written, in the order `compare_replicas` takes (`attempt_order` as there)."""
    from . import activation_compare as _ac

    listed = [dict(r) for r in records]
    if not any(isinstance(r.get("replica_probe"), Mapping) for r in listed):
        return None
    if attempt_order:
        listed = in_attempt_order(listed, attempt_order)
    return _ac.bounded(_ac.compare_probes(listed))


def _fold_activation(
    evidence: dict[str, Any], found: Any, run_incidents: list[dict[str, Any]], not_checked: list[dict[str, Any]],
    *, replica: Any = None,
) -> None:
    """Put the ranks' activations compared into an all-ranks evidence: the result under `activation_across_ranks`
    (taken out of `replica`, where the status carries it), its first incident among `run_incidents`, and the run's
    `replica_activation_mismatch` entry of `kind_checks` (`activation_compare.kind_check`) with its `not_checked`
    entry when it is unavailable. `replica` is the status's `replica` object: where some rank's extra_json could
    not be read (`columns_not_read`) the kind is unavailable with that reason, and the differences the judge withheld
    for it (`not_raised`) are said, bounded (`activation_compare.not_raised_words`), in the reason, the
    `not_checked` entry and `activation_not_raised`. A rank's own report that names the kind not checked (its
    extra_json not read) leaves it unavailable, as it is."""
    from . import activation_compare as _ac

    kind = _ac.KIND
    if isinstance(evidence.get("replica"), dict):
        evidence["replica"].pop("probe", None)
    if isinstance(found, Mapping):
        evidence["activation_across_ranks"] = dict(found)
        first = _ac.first_incident(found)
        if first is not None:
            run_incidents.append(first)
    checks = evidence.get("kind_checks")
    if not isinstance(checks, dict) or not isinstance(checks.get(kind), Mapping):
        return
    needs = _CROSS_RANK_NEEDS[kind]
    # A judged rank's own `not_checked` that names the kind (its extra_json, where the key travels, not read): the
    # store's view holds those on each rank's entry, where `combine_rank_evidence` has already read them, so the kind
    # reads unavailable with that entry's check and reason in every view, as it does in one rank's evidence.
    named = _kinds_not_checked([item for entry in evidence.get("ranks") or () if isinstance(entry, Mapping)
                                for item in entry.get("not_checked") or () if isinstance(item, Mapping)])
    if kind in named and checks[kind].get("value") != "unavailable":
        checks[kind] = {"value": "unavailable", "enough_history": False, "needs": needs,
                        "check": named[kind].get("check"), "reason": named[kind].get("reason")}
    own = checks[kind].get("value") == "unavailable"  # a rank's own report named it not checked
    check, gap = (dict(checks[kind]), None) if own else _ac.kind_check(found, needs)
    unread = _cross_unread({"replica": replica}, "extra_json") if isinstance(replica, Mapping) else {}
    if unread and isinstance(found, Mapping):
        check = _cross_unread_check(kind, "extra_json", check, unread)
        withheld = _ac.not_raised_words(found)
        if withheld:
            check["not_raised"] = [dict(e) for e in found["not_raised"] if isinstance(e, Mapping)]
            if isinstance(found.get("not_raised_steps"), Mapping):
                check["not_raised_steps"] = dict(found["not_raised_steps"])
            check["reason"] += "; " + withheld
            evidence["activation_not_raised"] = withheld
        gap = {"check": COLUMNS_NOT_READ_CHECK, "column": "extra_json", "kinds": [kind],
               "ranks": list(check["not_read_ranks"]), "reason": check.get("reason")}
    checks[kind] = check
    if gap is not None:
        not_checked.append(gap)


def _activation_line(evidence: Mapping[str, Any]) -> str | None:
    from . import activation_compare as _ac

    return _ac.line(evidence.get("activation_across_ranks"), (evidence.get("kind_checks") or {}).get(_ac.KIND))


def _head_trends_by_rank(found: Mapping[int, Any]) -> list[dict[str, Any]]:
    """The probe's head numbers of each judged rank (`head_logit_trends`, with
    `overflow_positions`), for the all-ranks view's `head_trends_by_rank` (L20): one entry per
    rank whose evidence or report has them, `{"rank", "head_trends"}`, by rank. Each rank's are
    its own: a run's ranks probe their own batches, so they are not added up or compared. Not
    under `head_trends`, which one rank's evidence has and a reader of it takes as one rank's."""
    return [{"rank": number, "head_trends": dict(trends)} for number, trends in sorted(found.items())
            if isinstance(trends, Mapping) and trends]


def _skipped_updates_by_rank(found: Mapping[int, Any]) -> list[dict[str, Any]]:
    """Each judged rank's `skipped_updates` (STEP_AND_EVIDENCE_CONTRACT.md, section 1), for the
    all-ranks view's `skipped_updates_by_rank`: `{"rank", "skipped_updates"}` for each rank whose
    evidence or report has the key, by rank, unchanged. Not added up: each rank's skips are its
    own, and a rank without the key has a capture written before it."""
    return [{"rank": number, "skipped_updates": dict(skips)} for number, skips in sorted(found.items())
            if isinstance(skips, Mapping)]


#: The blocks of one rank's evidence or report that say how its observations were made, or what
#: they measured, carried into the all-ranks view as `<block>_by_rank` (WAVE_AF_CONTRACT.md,
#: section 2, EV-04): each rank's are its own, so they are not added up or merged.
RANK_BLOCKS = ("moe_source", *MEASUREMENT_BLOCKS)


def _rank_blocks(found: Mapping[int, Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """`{"<block>_by_rank": [{"rank", "<block>"}, ...]}` for each of `RANK_BLOCKS` that some judged
    rank's evidence or report in `found` has, by rank, each block copied unchanged, as
    `skipped_updates_by_rank` carries its key (EV-04). No key for a block no rank has, so a view
    whose ranks have none is what it was."""
    blocks: dict[str, list[dict[str, Any]]] = {}
    for key in RANK_BLOCKS:
        entries = [{"rank": number, key: copy.deepcopy(dict(block))} for number, own in sorted(found.items())
                   if isinstance(own, Mapping) and isinstance(block := own.get(key), Mapping) and block]
        if entries:
            blocks[f"{key}_by_rank"] = entries
    return blocks


def _not_checked_by_rank(found: Mapping[int, Any]) -> list[dict[str, Any]]:
    """Each judged rank's own `not_checked` entries, for the all-ranks view built from one evidence
    per rank (`combine_rank_evidence`), which has no `ranks` list to put them on (EV-02):
    `{"rank", "not_checked"}` for each rank that lists any, by rank, its entries unchanged. The
    view a store's reports give keeps them on each rank's entry of `ranks`, as before."""
    return [{"rank": number, "not_checked": [dict(item) for item in items if isinstance(item, Mapping)]}
            for number, items in sorted(found.items())
            if isinstance(items, (list, tuple)) and any(isinstance(item, Mapping) for item in items)]


def _all_ranks_reported(evidence: Mapping[str, Any]) -> dict[Any, set[int]]:
    """The ranks that show an incident of each kind, from the incident groups."""
    found: dict[Any, set[int]] = {}
    for group in evidence.get("incident_groups") or ():
        if isinstance(group, Mapping):
            found.setdefault(group.get("kind"), set()).update(group.get("ranks") or ())
    return found


def _some(parts: list[str]) -> str:
    """The first `CHECKED_LINE_KINDS` of them, and a count of the rest."""
    rest = len(parts) - CHECKED_LINE_KINDS
    return ", ".join(parts[:CHECKED_LINE_KINDS]) + (f", and {rest} more" if rest > 0 else "")


def _on_ranks(ranks: Iterable[int]) -> str:
    ranks = list(ranks)
    return f"on rank{'s' if len(ranks) != 1 else ''} {_rank_ranges(ranks, 4)}"


def all_ranks_checked_line(evidence: Mapping[str, Any]) -> str | None:
    """The all-ranks summary's count line, or the line that says why there is no count; None
    for evidence that says neither (an older version wrote it).

    `6 of 36 kinds checked on the 3 judged ranks of 4 (rank 3 not judged, so not counted), 1 of
    them without enough history yet (grad_spike 5 of 13 records on rank 2), 30 not configured,
    1 of them checked on some ranks only (stalled_weights on rank 0)`. A kind is counted as checked only when every judged rank
    checked it; ranks are named wherever the judged ranks differ, and the ranks that are not
    judged are named as not counted. A kind checked on some ranks only says so when those
    ranks are still short of history."""
    counts = checked_counts(evidence)
    if counts is None:
        missing = evidence.get("kind_checks_not_stated")
        if isinstance(missing, Mapping) and missing.get("code") != "no_judged_rank":  # then the first line says it
            return f"What was checked is not stated: {missing.get('detail')}."
        return None
    checks, reported = evidence["kind_checks"], _all_ranks_reported(evidence)
    judged, unknown = list(evidence.get("judged_ranks") or ()), list(evidence.get("unknown_ranks") or ())
    stopped = evidence.get("capture_stopped") if isinstance(evidence.get("capture_stopped"), Mapping) else {}
    if unknown:
        others = [n for n in unknown if str(n) not in stopped]
        why = [*([f"rank{'s' if len(others) != 1 else ''} {_rank_ranges(others, 4)} not judged"] if others else []),
               # A rank whose capture stopped (`capture_stopped_in`): unknown since its stop, so its kinds are not counted.
               *([f"rank{'s' if len(stopped) != 1 else ''} {_rank_ranges(sorted(int(n) for n in stopped), 4)} unknown since"
                  f" {'its capture' if len(stopped) == 1 else 'their capture'} stopped"] if stopped else [])]
        to_stop = list(evidence.get("judged_to_stop_ranks") or ())
        if not judged and to_stop:  # every rank stopped: what they checked on the steps they stored
            where = (f"on the steps stored before the capture stopped, on rank{'s' if len(to_stop) != 1 else ''}"
                     f" {_rank_ranges(to_stop, 4)} of {len(unknown)}")
        else:
            where = (f"on the {len(judged)} judged rank{'s' if len(judged) != 1 else ''} of {len(judged) + len(unknown)}"
                     f" ({'; '.join(why)}, so not counted)")
    else:
        where = "on the only rank" if len(judged) == 1 else "on both ranks" if len(judged) == 2 else f"on all {len(judged)} ranks"
    line = f"{counts['checked']} of {counts['kinds']} kinds checked {where}"

    def differing(kind: str, value: str) -> str:
        ranks = (checks[kind].get("ranks") or {}).get(value)
        return f"{kind} {_on_ranks(ranks)}" if ranks else kind

    if counts["not_enough_history"]:
        each = []
        for at, kind in enumerate(counts["not_enough_history_kinds"]):
            seen, needed = checks[kind].get("records"), checks[kind].get("records_needed")
            said = f"{kind} {seen} of {needed}" if seen is not None and needed is not None else kind
            if at == 0 and " of " in said:
                said += " records"
            short = checks[kind].get("not_enough_history_ranks") or ()
            if short and len(short) < len(judged):
                said += f" {_on_ranks(short)}"
            # Only an incident on a rank that is short of history is a faster rule's.
            each.append(said + (" but reported by a faster rule" if reported.get(kind, set()) & set(short) else ""))
        line += f", {counts['not_enough_history']} of them without enough history yet ({_some(each)})"
    if counts["history_not_stated"]:
        line += (f", {counts['history_not_stated']} of them with no word on their history on some rank (an older"
                 " tensorquill-server wrote its report)")
    line += f", {counts['not_configured']} not configured"
    partly = [kind for kind in INCIDENT_CLASSES if isinstance(checks.get(kind), Mapping)
              and checks[kind].get("value") == "not_configured" and (checks[kind].get("ranks") or {}).get("checked")]
    if partly:
        each = []
        for kind in partly:
            # "Checked" there is not yet a verdict there either, when the rank is still warming up.
            there = checks[kind]["ranks"]["checked"]
            short = checks[kind].get("not_enough_history_ranks") or ()
            silent = checks[kind].get("history_not_stated_ranks") or ()
            said = differing(kind, "checked")
            if short:
                said += " without enough history yet" + ("" if len(short) == len(there) else f" {_on_ranks(short)}")
            if silent:
                said += " with no word on its history" + ("" if len(silent) == len(there) else f" {_on_ranks(silent)}")
            each.append(said + (", where it is reported" if reported.get(kind) else ""))
        line += f", {len(partly)} of them checked on some ranks only ({_some(each)})"
    if counts["unavailable"]:
        line += f", {counts['unavailable']} unavailable ({_some([differing(k, 'unavailable') for k in counts['unavailable_kinds']])})"
    return line


def all_ranks_kinds(evidence: Mapping[str, Any]) -> dict[str, Any] | None:
    """The all-ranks evidence's `kind_checks` by value, as `kinds_by_value` gives one rank's,
    with the ranks named as ranges wherever the judged ranks differ. None for evidence
    without the key (see `kind_checks_not_stated` there).

    - `checked`: checked on every judged rank with enough history. "Nothing found" is a
      verdict for these only, and only for the judged ranks.
    - `not_enough_history`: checked on every judged rank, still warming up on those under
      `ranks` (all of them when there is no `ranks`).
    - `not_configured` and `unavailable` are the worst judged rank's value, so a kind listed
      there may be checked on other ranks: `differs_by_rank` gives each such kind's ranks by
      value, and under `not_enough_history` (or `history_not_stated`) those of its checked
      ranks whose rule is still warming up. An incident of such a kind stands for the ranks
      that show it.
    - `judged_ranks` and `ranks_not_counted`: who the values are about, and who they are not.
    """
    found = kinds_by_value(evidence)
    if found is None:
        return None
    checks, reported = evidence["kind_checks"], _all_ranks_reported(evidence)
    judged = list(evidence.get("judged_ranks") or ())
    for kind, entry in found["not_enough_history"].items():
        short = checks[kind].get("not_enough_history_ranks") or ()
        if short and len(short) < len(judged):
            entry["ranks"] = _rank_ranges(short)
        if reported.get(kind, set()) & set(short):
            entry["reported"] = True
    differs = {
        kind: {**{value: _rank_ranges(ranks) for value, ranks in check["ranks"].items()},
               # Of the ranks that checked it: those whose rule could not have fired yet.
               **({"not_enough_history": _rank_ranges(check["not_enough_history_ranks"])}
                  if check.get("not_enough_history_ranks") else {}),
               **({"history_not_stated": _rank_ranges(check["history_not_stated_ranks"])}
                  if check.get("history_not_stated_ranks") else {})}
        for kind, check in checks.items() if isinstance(check, Mapping) and isinstance(check.get("ranks"), Mapping)
    }
    return {
        **found,
        **({"differs_by_rank": differs} if differs else {}),
        "judged_ranks": _rank_ranges(judged),
        "ranks_not_counted": _rank_ranges(evidence.get("unknown_ranks") or ()),
    }


def _all_ranks_evidence(
    source: Path,
    folders: Mapping[int, Path],
    looks: Mapping[int, Mapping[str, Any]],
    status: Mapping[str, Any] | None,
    *,
    traincheck: str | Path | None,
    flight_recorder: str | Path | None,
    flight_recorder_prefix: str | None,
) -> dict[str, Any]:
    """The evidence for the whole run (see `watch_all_ranks`)."""
    # A rank whose capture stopped while training went on (`capture_stopped_in`, look state `capture_stopped`): its
    # incidents on the steps it stored count as any rank's, and it is unknown from the stop on (Dec 4, 2026).
    judged = sorted(n for n, look in looks.items() if look["state"] == "current")
    named = capture_stopped_in(status, looks)  # every rank the status says stopped, named whatever its look says
    stopped = {n: stop for n, stop in named.items() if looks[n]["state"] == CAPTURE_STOPPED_LOOK}
    counted = sorted([*judged, *stopped])  # the ranks whose incidents count
    basis = judged or sorted(stopped)  # whose stored steps give the last step and what was checked
    groups = _group_incidents(looks, counted, unknown_count=len(looks) - len(judged), status=status)
    by_rank: dict[int, list[dict[str, Any]]] = {n: [] for n in counted}
    for group in groups:
        for number in group["ranks"]:
            by_rank[number].append({"kind": group["kind"], **_class_key(group["kind"]), "step": group["step"],
                                    "group": group["id"]})
    streams: dict[int, dict[str, Any]] = {}
    for item in (status or {}).get("ranks") or ():
        if isinstance(item, dict) and isinstance(item.get("rank"), int):
            streams[item["rank"]] = {k: item[k] for k in (
                "state", "last_step", "phase", "severity", "seconds_since_progress", "heartbeat_age_seconds",
                "stopped_as",  # a rank that was stopped when its stream dropped (wave AH): what it was
            ) if k in item}
    entries = []
    for number in sorted(looks):
        look = looks[number]
        report = look.get("report") or {}
        detection = {k: v for k, v in _detection(look, "server", number).items() if k not in ("source", "rank")}
        detection["judged"] = number in judged
        if number in named:  # nothing is judged there since its stop; its incidents before it count where judged
            detection["capture_stopped"] = dict(named[number])
        entry: dict[str, Any] = {"rank": number, "detection": detection}
        if number in by_rank:
            if report.get("moe_flagged") is not None:
                detection["moe_flagged"] = report["moe_flagged"]
            if assumed := thresholds_assumed(report):
                # Not listed by the rank's server: given in `thresholds` as this version's defaults.
                detection["thresholds_assumed"] = assumed
            entry["incidents"] = by_rank[number]
            unchecked = [dict(i) for i in report.get("not_checked") or ()
                         if isinstance(i, dict) and i.get("check") not in ("flight_recorder", "traincheck")]
            if unchecked:
                entry["not_checked"] = unchecked
        elif look["state"] in ("behind", "stale", EARLIER_ATTEMPT) and report:
            # True when it was written and says nothing of what came after: shown as that, apart from the
            # ranks that are current, and never as the rank's incidents.
            entry["last_report"] = {
                "attempt": report.get("attempt"), "last_step": report.get("last_step"), "steps": report.get("steps"),
                "incidents": [dict(i) for i in report.get("incidents") or () if isinstance(i, dict)],
            }
            with_classes(entry["last_report"]["incidents"])
        if number in streams:
            entry["stream"] = streams[number]
        if isinstance(look.get("freshness"), Mapping):
            entry["freshness"] = dict(look["freshness"])  # a rank inside its wait (lane AD1)
        entries.append(entry)

    if status is not None and isinstance(status.get("incidents"), list):
        stream_incidents = [dict(i) for i in status["incidents"]]
    else:  # a status from a server that did not write the list yet
        stream_incidents = detect_watchdog_incidents(status)
    run_incidents = list(stream_incidents)
    # Cross-rank, so only here: each rank's report carries its latest memory reading.
    imbalance = detect_memory_imbalance({n: looks[n]["report"].get("memory") for n in judged})
    if imbalance is not None:
        run_incidents.append(imbalance)
    not_checked: list[dict[str, Any]] = []

    def newest_ts() -> float | None:
        newest = max(((look["stored"], n) for n, look in looks.items() if look.get("stored")), default=None)
        if newest is None or newest[1] not in folders:
            return None
        _, part, _ = _newest_part(folders[newest[1]])
        return _newest_stamp(_read_part(part) if part else ())

    last_step = max((look["stored"][1] for look in looks.values() if look.get("stored")), default=0)
    traincheck_summary, recorder_summary = _check_other_sources(
        run_incidents, stream_incidents, not_checked, last_step=last_step, newest_ts=newest_ts,
        traincheck=traincheck, flight_recorder=flight_recorder, flight_recorder_prefix=flight_recorder_prefix,
    )
    with_classes(run_incidents)
    states: dict[str, list[int]] = {}
    for number in sorted(looks):
        states.setdefault(looks[number]["state"], []).append(number)
    steps = [looks[n]["report"].get("last_step") for n in basis if isinstance(looks[n]["report"].get("last_step"), int)]
    run_ids = [str(r["run_id"]) for n in judged if (r := looks[n]["report"]).get("run_id") is not None]
    # The thresholds each judged rank's report applied. One judge judges a run, so they agree,
    # unless it was restarted with others and some ranks have not been judged again since.
    by_thresholds = _thresholds_by_rank({number: applied_thresholds(looks[number]["report"]) for number in basis})
    evidence = {
        "view": ALL_RANKS_VIEW,
        "view_version": ALL_RANKS_VIEW_VERSION,
        "run_id": run_ids[0] if run_ids else source.name,
        "run": _manifest.run_block(run_ids[0] if run_ids else source.name, _manifest.find_manifest(source)),
        "run_folder": str(source.resolve()),
        "written_at_ms": int(time.time() * 1000),
        "rank_count": len(looks),
        "world_size": (status or {}).get("world_size"),
        "judged_ranks": judged,
        "unknown_ranks": [n for n in sorted(looks) if n not in judged],
        "clean_ranks": [n for n in judged if not by_rank[n]],
        **({"capture_stopped_ranks": sorted(named),
            "capture_stopped": {str(n): dict(stop) for n, stop in named.items()}} if named else {}),
        # Of those, the ranks judged up to their stop, whose incidents count, with the last step judged and how many
        # incidents (Dec 4, 2026).
        **({"judged_to_stop_ranks": sorted(stopped),
            "judged_to_stop": {str(n): {"through_step": looks[n]["report"].get("last_step"), "incidents": len(by_rank[n]),
                                        **_kinds_judged(stated_kind_checks(looks[n]["report"]))}
                               for n in sorted(stopped)}} if stopped else {}),
        "ranks_with_incidents": [n for n in counted if by_rank[n]],
        "never_reporting_ranks": states.get("nothing_stored", []),
        "ranks_by_state": states,
        "last_step": {"min": min(steps), "max": max(steps)} if steps else None,
        # What the judged ranks were judged by: the first judged rank's five when they differ,
        # with every set and its ranks in `thresholds_by_rank`.
        "thresholds": by_thresholds[0]["thresholds"] if by_thresholds else None,
        **({"thresholds_by_rank": by_thresholds} if len(by_thresholds) > 1 else {}),
        "incident_groups": groups,
        "run_incidents": run_incidents,
        # The stopped ranks' stacks from the status, grouped: present only while a rank is stopped.
        **({"stopped_stacks": stacks} if (stacks := group_stopped_stacks(status)) else {}),
        # Each judged rank's probe head numbers, from its current report (L20): no part is read.
        **({"head_trends_by_rank": heads} if (heads := _head_trends_by_rank(
            {n: looks[n]["report"].get("head_trends") for n in judged})) else {}),
        **({"skipped_updates_by_rank": skips} if (skips := _skipped_updates_by_rank(
            {n: looks[n]["report"].get("skipped_updates") for n in judged})) else {}),
        **({"checkpoint_tensors_by_rank": blocks} if (blocks := _checkpoint_tensors_by_rank(
            {n: looks[n]["report"].get("checkpoint_tensors") for n in judged})) else {}),
        # Each judged rank's `moe_source` and four measurements from its current report (EV-04).
        **_rank_blocks({n: looks[n]["report"] for n in judged}),
        "ranks": entries,
        **({"not_checked": not_checked} if not_checked else {}),
        **({"flight_recorder": recorder_summary} if recorder_summary else {}),
        **({"traincheck": traincheck_summary} if traincheck_summary else {}),
        **({"watchdog": {**{k: status[k] for k in (
            "summary", "written_at_ms", "world_size", "pauses", "recommended_silent_seconds",
            "silent_floor_seconds", "critical_seconds",
        ) if k in status}, **_dropped_rows_said(status), **_clock_said(status)}} if status else {}),
    }
    _all_ranks_kind_checks(evidence, looks, status, flight_recorder=flight_recorder is not None,
                           traincheck=traincheck is not None)
    # The ranks' replica observations, compared by the server: its result is read from the status,
    # as everything here is (contract 8), and no part is opened for it.
    _fold_replica(evidence, *_replica_from_status(status), run_incidents, not_checked)
    _cross_unread_not_checked(evidence.get("kind_checks"), not_checked)
    # The ranks' activations compared by the judge, under the status's `replica` as `probe` (`_fold_activation`).
    found = status.get("replica") if isinstance(status, Mapping) else None
    _fold_activation(evidence, found.get("probe") if isinstance(found, Mapping) else None, run_incidents, not_checked,
                     replica=found)
    with_classes(run_incidents)
    if not_checked:
        evidence["not_checked"] = not_checked
    return evidence


def _all_ranks_run_state(evidence: Mapping[str, Any], looks: Mapping[int, Mapping[str, Any]],
                         status: Mapping[str, Any] | None, status_age: float | None) -> dict[str, Any]:
    """The run state of the all-ranks view: every judged rank's incidents and the run's, the
    ranks that are not judged (with their states), and what was not checked on any rank."""
    judged = set(evidence.get("judged_ranks", ()))
    incidents = [group["incident"] for group in evidence.get("incident_groups", ())]
    incidents += list(evidence.get("run_incidents", ()))
    not_checked = [*evidence.get("not_checked", ()), *(item for entry in evidence.get("ranks", ())
                                                        for item in entry.get("not_checked", ()))]
    unknown = {n: f"{look['state']}: {look['reason']}" for n, look in looks.items() if n not in judged}
    # The stored steps of a rank judged up to its capture's stop were judged too (Dec 4, 2026).
    steps = any((looks[n].get("report") or {}).get("steps")
                for n in [*judged, *(evidence.get("judged_to_stop_ranks") or ())])
    attempts = {n: _whole_attempt((looks[n].get("report") or {}).get("attempt")) for n in judged}
    return run_state(incidents=incidents, steps_judged=steps, status=status, status_age=status_age,
                     not_checked=not_checked, unknown_ranks=unknown, judged_ranks=judged, judged_attempts=attempts,
                     judged_to_stop=evidence.get("judged_to_stop"))


def _all_ranks_source(source: str | Path) -> Path:
    """The run folder the all-ranks view looks at; `ValueError` for a file or one rank's folder."""
    source = Path(source)
    if source.exists() and not source.is_dir():
        raise ValueError(f"rank='all' needs a run folder in a server's store (runs/<run_id>), not the file {source}")
    if _own_rank(source) is not None:
        raise ValueError(f"{source} is one rank's folder; rank='all' needs the run folder that holds the rank=<n> folders")
    return source


def _all_ranks_status_file(source: Path, watchdog: Any) -> Path:
    return Path(watchdog) if isinstance(watchdog, (str, Path)) else _watchdog_beside(source) or source / "watchdog.json"


def _look_at_ranks(
    source: Path,
    status: Mapping[str, Any] | None,
    memory: dict[int, _RankMemory],
    thresholds: Mapping[str, Any],
    report_grace: float,
) -> tuple[dict[int, Path], dict[int, dict[str, Any]], tuple[Any, ...]]:
    """One look at every rank of a run folder: its `rank=<n>` folders, each rank's look
    (`_rank_look`), and the key the watcher compares with what it last wrote, every rank's.
    A rank inside its wait is given as its look when it was last current, in the looks and in
    the key. `memory` is what the watcher keeps about each rank between looks, updated here;
    an empty one is a first look."""
    folders = _discover_rank_folders(source)
    absent = _ranks_without_folder(folders, status)
    numbers = sorted({*folders, *absent})
    for gone in set(memory) - set(numbers):
        del memory[gone]
    now = time.monotonic()
    looks: dict[int, dict[str, Any]] = {}
    keys: list[tuple[int, Any]] = []
    for number in numbers:
        held = memory.setdefault(number, _RankMemory())
        look, in_grace = _rank_look(folders.get(number), absent.get(number), held, thresholds, report_grace, now,
                                    status)
        if look["state"] == "current":
            held.last_current_look = look
        elif in_grace and held.last_current_look is not None:
            last = held.last_current_look
            if _thresholds_moved(look, last.get("report")):
                # Its server judges by other thresholds since its last current report (lane AD1):
                # that result is not carried over, and the rank is not judged until it is current.
                look = {**look, "freshness": freshness_block(
                    (last.get("report") or {}).get("last_step"), (look.get("stored") or (None, None))[1],
                    "thresholds_changed")}
            else:
                # A rank inside its wait is a moment between a part and its report, as the
                # single-rank watcher treats it: it alone does not cause a write, and in a write
                # that another rank or the status causes it reads as its last current report, as
                # the single-rank watcher writes from its last current report. Before Nov 18, 2026
                # it was written as not judged for that moment. Since lane AD1 the steps stored
                # since are said beside it (`freshness`), and the key compared is the same.
                block = _report_freshness({**last, "state": look["state"], "stored": look.get("stored")}, True)
                look = {**last, **({"freshness": block} if block else {})}
        looks[number] = look
        keys.append((number, _rank_key(look)))
    return folders, looks, tuple(keys)


def _earlier_attempt_looks(looks: Mapping[int, Mapping[str, Any]],
                           status: Mapping[str, Any] | None) -> dict[int, Mapping[str, Any]]:
    """`looks` with each current rank that the server's status says was judged by an earlier
    attempt (`_not_current_by_status`: marked `attempt_without_steps`, or shown at another
    attempt than its report's) read as `earlier_attempt`, with why. Such a rank is not judged:
    it is in none of the view's values, as `run_state` calls it unknown, and its report is
    shown as its `last_report`. Only the view's copy changes, never the watcher's memory or the
    key it compares looks by (the status's stamp carries the flag, so it changing is news)."""
    if status is None:
        return dict(looks)
    attempts = {n: _whole_attempt((look.get("report") or {}).get("attempt"))
                for n, look in looks.items() if look["state"] == "current"}
    found = {n: (EARLIER_ATTEMPT, why) for n, why in _not_current_by_status(status, attempts).items()}
    for n, stop in capture_stopped_in(status, found).items():  # a later attempt's stop, said with it
        found[n] = (EARLIER_ATTEMPT, f"{found[n][1]}; {capture_stopped_words({n: stop})}")
    # A rank whose capture stopped while training went on (`capture_stopped_in`), as `run_state` and the server count it.
    for n, stop in capture_stopped_in(status, attempts).items():
        found.setdefault(n, (CAPTURE_STOPPED_LOOK, capture_stopped_words({n: stop})))
    return {n: ({**look, "state": found[n][0], "reason": found[n][1]} if n in found else look)
            for n, look in looks.items()}


def _all_ranks_whole(
    source: Path,
    folders: Mapping[int, Path],
    looks: Mapping[int, Mapping[str, Any]],
    status: Mapping[str, Any] | None,
    status_age: float | None,
    other_sources: Mapping[str, Any],
) -> dict[str, Any]:
    """The whole all-ranks evidence of one look: `_all_ranks_evidence`, how old the status is
    when that is too old, and the run state. A rank whose current report the status shows to be
    an earlier attempt's is `earlier_attempt` here (`_earlier_attempt_looks`)."""
    looks = _earlier_attempt_looks(looks, status)
    # A rank whose report was made under other thresholds than the reader gives (`other_thresholds`)
    # was judged, under thresholds not in force: `thresholds_changed` beside the state's own name.
    looks = {n: ({**look, "freshness": freshness_block(
                 (look.get("report") or {}).get("last_step"), (look.get("stored") or (None, None))[1],
                 "thresholds_changed")}
                 if look.get("state") == "other_thresholds" and not look.get("freshness") else look)
             for n, look in looks.items()}
    evidence = _all_ranks_evidence(source, folders, looks, status, **other_sources)
    if status_age is not None and "watchdog" in evidence:
        evidence["watchdog"]["not_written_for_seconds"] = round(status_age, 1)
    if (clock := _status_clock(status)) is not None and "watchdog" in evidence:
        evidence["watchdog"]["status_clock"] = dict(clock)  # a single look's (`read_status_once`)
    if (block := _all_ranks_freshness(evidence, looks)) is not None:
        evidence["freshness"] = block
    evidence["run_state"] = _all_ranks_run_state(evidence, looks, status, status_age)
    return evidence


def _all_ranks_freshness(evidence: Mapping[str, Any], looks: Mapping[int, Mapping[str, Any]]) -> dict[str, Any] | None:
    """The all-ranks view's `freshness` block (CLI-10, lane AD1), or None when every judged rank's
    report covers its newest stored step: `thresholds_changed` when a rank's server judges by other
    thresholds since its last current report or the rank is `other_thresholds`, `nothing_judged` when no rank is judged and steps are
    stored, `records_newer` when a judged rank is inside its wait with steps stored since. The steps
    are the lowest judged and the highest stored over the ranks with a block of their own, on their
    entries in `ranks` (a rank inside its wait, or judged under thresholds not in force). Other
    unjudged ranks beside judged ones give no block: they are unknown by their state."""
    blocks = [look["freshness"] for look in looks.values() if isinstance(look.get("freshness"), Mapping)]
    judged = [b["judged_to_step"] for b in blocks if type(b.get("judged_to_step")) is int]
    stored = [b["records_to_step"] for b in blocks if type(b.get("records_to_step")) is int]
    if any(b.get("why") == "thresholds_changed" for b in blocks):
        return freshness_block(min(judged, default=None), max(stored, default=None), "thresholds_changed")
    if not evidence.get("judged_ranks") and not evidence.get("judged_to_stop_ranks"):
        steps = [look["stored"][1] for look in looks.values() if look.get("stored")]
        return freshness_block(None, max(steps), "nothing_judged") if steps else None
    if blocks:
        return freshness_block(min(judged, default=None), max(stored, default=None), "records_newer")
    return None


def all_ranks_evidence(
    source: str | Path,
    *,
    watchdog: str | Path | None = None,
    traincheck: str | Path | None = None,
    flight_recorder: str | Path | None = None,
    flight_recorder_prefix: str | None = None,
    overload_threshold: float | None = None,
    drift_tolerance: float | None = None,
    starve_window: int | None = None,
    starve_ratio: float | None = None,
    update_window: int | None = None,
    below_precision: str | None = None,
) -> dict[str, Any]:
    """One look at every rank of a run: the evidence `watch(source, rank="all")` writes on its
    first look, returned and not written.

    `source` is a run folder in a server's store (`runs/<run_id>`, holding `rank=<n>` folders);
    a file or one rank's folder raises `ValueError`. The look reads each rank's
    `incidents.json`, the name of its newest part and the run's `watchdog.json` (`watchdog`
    names another status file). No detector runs, so the server binary is not needed, and no
    part is opened but for one case shared with the watcher: when `flight_recorder` finds a
    stuck collective in complete dumps, the newest stored part is read to date the dump (that
    needs `pyarrow`). A rank counts for or against incidents only while its report is current;
    with nothing stored and no status the evidence has `rank_count` 0.

    The five thresholds are the reader's (`read_server_report`): left at None, each rank's
    report is taken with what its server applied, which the evidence lists under `thresholds`.
    A first look has no memory of earlier ones, so a rank whose report is behind its store is
    `behind` here where a running watcher would wait `report_grace` for it.
    A threshold given here that no server can apply (`check_thresholds`: not finite, negative, a window below 1, not a number, a bool) raises
    `ValueError` before anything is read; None is "not given".
    The evidence is `{"view": "all_ranks", ...}`: see `_all_ranks_evidence` and the README.
    """
    given = {
        "overload_threshold": overload_threshold, "drift_tolerance": drift_tolerance,
        "starve_window": starve_window, "starve_ratio": starve_ratio,
        "update_window": update_window, "below_precision": below_precision,
    }
    check_thresholds(**given)
    source = _all_ranks_source(source)
    # One look: a status whose time disagrees with this reader's clock is watched a moment (`read_status_once`).
    status = read_status_once(_all_ranks_status_file(source, watchdog))
    thresholds = _given_thresholds(given)
    folders, looks, _ = _look_at_ranks(source, status, {}, thresholds, REPORT_GRACE_SECONDS)
    other_sources = {"traincheck": traincheck, "flight_recorder": flight_recorder,
                     "flight_recorder_prefix": flight_recorder_prefix}
    return _all_ranks_whole(source, folders, looks, status, _status_age(status), other_sources)
