"""How the MCP server's tools show a run's evidence: an incident in brief and where it is (`_brief`, `_where`), the
kinds checked and not checked, the counts by rank, what the server's status says it did not store, the blocks of
the evidence carried beside the incidents (`EVIDENCE_BLOCKS`, `INCIDENT_BLOCKS`, `_carry_blocks`), a score and a
router's routing source in words, and a recorded number made fit for strict JSON (`_strict_number`, `_finite`).
Shared by the incident tools, the all-ranks status and the tools over other runs.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `evidence`, `kind_support`, `runs` and `mcp_source`. It must not
import `mcp_server` or a module of tools (`mcp_incidents`, `mcp_series`, `mcp_status`, `mcp_other_runs`), which
import it.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import runs as _runs
from .kind_support import PROVEN_WORDS, proven
from .evidence import (
    NO_PEER_WORDS,
    capture_stopped_words,  # the one sentence for ranks whose capture stopped
    _stop_reason,  # a stop's reason, capped
    judged_to_stop_words,  # what was judged of their stored steps
    all_ranks_kinds,
    incident_class,
    incident_summary,
    kinds_by_value,
    read_watchdog,
)
from .mcp_source import ToolError, _ranges


WHERE_NAMES = 12  # names listed in an incident's `where`; the incident itself has them all


PER_RANK_ROWS = 64


def _class_of(incident: Mapping[str, Any]) -> str:
    """The class from the kind, as `run_state` takes it; an unknown kind keeps the one it carries."""
    own = incident.get("class")
    return incident_class(incident.get("kind")) or (own if isinstance(own, str) else "unclassified")


def _name(item: Any) -> Any:
    if not isinstance(item, Mapping):
        return item
    for key in ("name", "module", "rank"):
        if key in item:
            return item[key]
    if "expert" in item:
        return {key: item[key] for key in ("layer", "router", "expert") if key in item}
    if "router" in item:  # a router of a routing entropy collapse: its name, not its numbers
        return item["router"]
    return dict(item)


def _where(incident: Mapping[str, Any]) -> dict[str, Any]:
    """What an incident names, in one shape for every kind: the MoE layer and router with its
    expert numbers (from 1), and the parameters, modules, layers, gradients, experts or ranks; for an
    activation mismatch the group of ranks compared and the blocks whose outputs differ, and for a
    routing entropy collapse of more than one router every router besides the first.
    At most `WHERE_NAMES` of each, with the count when there are more."""
    where: dict[str, Any] = {}
    for key in ("layer", "router"):
        if incident.get(key) is not None:
            where[key] = incident[key]
    if incident.get("kind") == "replica_activation_mismatch" and isinstance(incident.get("group"), list):
        where["group"] = list(incident["group"])
    if incident.get("kind") == "loss_mask_empty":
        if incident.get("dataset_revision") is not None:
            where["dataset_revision"] = incident["dataset_revision"]
        elif isinstance(incident.get("dataset_revisions"), list) and incident["dataset_revisions"]:
            where["dataset_revisions"] = list(incident["dataset_revisions"][:WHERE_NAMES])
        if isinstance(incident.get("microbatches"), list):
            where["microbatches"] = [m.get("mb") for m in incident["microbatches"][:WHERE_NAMES] if isinstance(m, Mapping) and "mb" in m]
    for key in ("overloaded", "dead", "parameters", "modules", "layers", "gradients", "experts", "ranks", "blocks",
                "routers"):
        if key == "routers" and not (isinstance(incident.get(key), list) and len(incident[key]) > 1):
            continue  # one router is `router` above
        value = incident.get(key)
        if isinstance(value, Mapping):
            names = list(value)
        elif isinstance(value, list):
            names = [_name(item) for item in value]
        else:
            continue
        if names or key in ("overloaded", "dead"):
            where[key] = names[:WHERE_NAMES]
            if len(names) > WHERE_NAMES:
                where[f"{key}_count"] = len(names)
    return where


def _entries(opened: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every incident of the evidence with its id: `<kind>@<step>`, and `#2` onwards when the
    same kind is listed at the same step more than once. In the all-ranks view an entry is a
    group of ranks showing the same incident, or an incident of the run as a whole."""
    evidence = opened["evidence"]
    found: list[dict[str, Any]] = []
    if opened["shape"] == "rank":
        found += [{"incident": i} for i in evidence.get("incidents") or () if isinstance(i, dict)]
    else:
        for group in evidence.get("incident_groups") or ():
            if isinstance(group, dict) and isinstance(group.get("incident"), dict):
                found.append({"incident": group["incident"], "group": group})
        found += [{"incident": i, "run_level": True} for i in evidence.get("run_incidents") or () if isinstance(i, dict)]
    seen: dict[str, int] = {}
    for entry in found:
        incident = entry["incident"]
        step = incident.get("step")
        base = f"{incident.get('kind')}@{step}" if isinstance(step, int) and not isinstance(step, bool) else str(incident.get("kind"))
        seen[base] = seen.get(base, 0) + 1
        entry["id"] = base if seen[base] == 1 else f"{base}#{seen[base]}"
    return found


def _proven(incident: Mapping[str, Any], meaning: bool = False) -> dict[str, Any]:
    """How the incident's kind's rule has been proven (`kind_support`: "gpu", "cpu" or "untested"), with its words when
    `meaning`; nothing for a kind the table does not hold. Taken from the kind, as `class` is."""
    value = proven(incident.get("kind"))
    if value is None:
        return {}
    return {"proven": value, **({"proven_meaning": PROVEN_WORDS[value]} if meaning else {})}


def _brief(entry: Mapping[str, Any]) -> dict[str, Any]:
    incident = entry["incident"]
    out: dict[str, Any] = {
        "id": entry["id"], "kind": incident.get("kind"), "class": _class_of(incident), **_proven(incident),
        "step": incident.get("step"),
        **_since_start(incident),
        "where": _where(incident),
    }
    group = entry.get("group")
    if group is not None:
        ranks = group.get("ranks") or []
        out.update({
            "on_ranks": _ranges(ranks), "rank_count": len(ranks),
            "on_all_judged_ranks": group.get("on_all_judged_ranks"), "numbers_differ": group.get("numbers_differ"),
        })
    elif entry.get("run_level"):
        out["on_ranks"] = "the run as a whole"
    return out


def _not_checked(opened: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What was not checked, as the evidence lists it; in the all-ranks view each rank's own
    entries are gathered, with the ranks that list them."""
    evidence = opened["evidence"]
    listed = [dict(item) for item in evidence.get("not_checked") or () if isinstance(item, dict)]
    if opened["shape"] == "rank":
        return listed
    by_text: dict[str, dict[str, Any]] = {}
    # A rank's entries are on its entry of `ranks` (a store's reports) or in `not_checked_by_rank`
    # (the view `combine_rank_evidence` builds, EV-02): both are `{"rank", "not_checked"}`.
    for entry in [*(evidence.get("ranks") or ()), *(evidence.get("not_checked_by_rank") or ())]:
        for item in entry.get("not_checked") or () if isinstance(entry, dict) else ():
            if isinstance(item, dict):
                held = by_text.setdefault(json.dumps(item, sort_keys=True, default=str), {**item, "ranks": []})
                held["ranks"].append(entry.get("rank"))
    return listed + [{**item, "ranks": _ranges(item["ranks"])} for item in by_text.values()]


def _kinds(opened: Mapping[str, Any], answer: dict[str, Any]) -> None:
    """Put what "no incidents" covers into an answer, under `kinds`: the kinds that were looked
    for with enough history, those still warming up, and those that could not be looked for.
    For a run folder they are the run's (`all_ranks_kinds`), and when the view cannot say,
    `kinds_not_stated` gives the reason in place of `kinds`."""
    evidence = opened["evidence"]
    kinds = all_ranks_kinds(evidence) if opened["shape"] == "all_ranks" else kinds_by_value(evidence)
    if kinds is not None:
        answer["kinds"] = kinds
    elif isinstance(evidence.get("kind_checks_not_stated"), dict):
        answer["kinds_not_stated"] = evidence["kind_checks_not_stated"]


def _summary(evidence: Mapping[str, Any]) -> str | None:
    try:
        return incident_summary(evidence)
    except Exception:  # an evidence file from another version: the incidents are still listed
        return None


def _rank_counts(evidence: Mapping[str, Any]) -> dict[str, Any]:
    def group(key: str) -> dict[str, Any]:
        ranks = evidence.get(key) or []
        return {"count": len(ranks), "ranks": _ranges(ranks)}

    return {
        "count": evidence.get("rank_count"), "world_size": evidence.get("world_size"),
        "judged": group("judged_ranks"), "unknown": group("unknown_ranks"), "clean": group("clean_ranks"),
        "with_incidents": group("ranks_with_incidents"),
        # Ranks whose capture stopped (`evidence.capture_stopped_in`): among the unknown ones, their incidents counted.
        **({"capture_stopped": {**group("capture_stopped_ranks"), "stops": dict(evidence["capture_stopped"]),
                                "said": capture_stopped_words(evidence["capture_stopped"]),
                                **({"judged": judged_to_stop_words(evidence["judged_to_stop"])}
                                   if evidence.get("judged_to_stop") else {})}}
           if isinstance(evidence.get("capture_stopped"), Mapping) and evidence["capture_stopped"] else {}),
        "note": "an unknown rank's report is not current: it is not counted as having no incidents",
    }


def _rank_entry(evidence: Mapping[str, Any], rank: int) -> dict[str, Any]:
    for entry in evidence.get("ranks") or ():
        if isinstance(entry, dict) and entry.get("rank") == rank:
            return entry
    known = _ranges(e.get("rank") for e in evidence.get("ranks") or () if isinstance(e, dict))
    raise ToolError(f"rank {rank} is not in this run. Its ranks are: {known or 'none yet'}.")


def _dropped(opened: Mapping[str, Any]) -> dict[str, Any] | None:
    """The rows the server dropped, for a null key or for a `schema_version` it does not support
    (`unsupported_schema_version`, since wave AA), from the run folder's `watchdog.json` (L22,
    lane Z5, Nov 20, 2026; `runs.dropped_rows`): None for any other source, and when no rank
    dropped a row, so every answer of such a run is as before. Batches refused whole are not
    rows and are not here (`_refused`). An upper bound: a batch sent again after a lost
    acknowledgement is counted again."""
    if opened["source"].get("kind") != "store":
        return None
    return _runs.dropped_rows(read_watchdog(Path(opened["source"]["path"]) / "watchdog.json"))


def _refused(opened: Mapping[str, Any]) -> dict[str, Any] | None:
    """The batches the server refused whole because a key column was missing or of another type
    (RS10, wave AA; `runs.refused_batches`), from the run folder's `watchdog.json`: None for any
    other source, and when no rank refused one, so every answer of such a run is as before. A
    count of batches, never added to `_dropped`'s rows (lane AB5, Nov 20, 2026)."""
    if opened["source"].get("kind") != "store":
        return None
    return _runs.refused_batches(read_watchdog(Path(opened["source"]["path"]) / "watchdog.json"))


def _not_newer(opened: Mapping[str, Any]) -> dict[str, Any] | None:
    """The rows the server received and did not store because their step was not above one it had
    kept for their attempt, and the distinct steps among them confirmed late inside one stored part
    (L30, WAVE_AE_CONTRACT.md, section 6; `runs.rows_not_newer`), from the run folder's
    `watchdog.json`: None for any other source, and when no rank has `rows_not_newer`, so every
    answer of such a run is as before. Never added to `_dropped`'s rows."""
    if opened["source"].get("kind") != "store":
        return None
    return _runs.rows_not_newer(read_watchdog(Path(opened["source"]["path"]) / "watchdog.json"))


def _rank_not_newer(found: Mapping[str, Any] | None, rank: int) -> dict[str, Any] | None:
    """One rank's part of `_not_newer`, `{"rows", "late_steps_confirmed"?, "note"}` with the
    page's sentence of that rank's counts, or None when the rank has none."""
    mine = _rank_dropped(found, rank)
    if mine is None:
        return None
    return {**mine, "note": _runs.rows_not_newer_note(mine["rows"], mine.get("late_steps_confirmed", 0))}


def _capture_stopped(opened: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """Each rank's `capture_stopped` from the run folder's `watchdog.json`, copied as written, by
    rank: empty for any other source and for a rank whose capture did not stop."""
    if opened["source"].get("kind") != "store":
        return {}
    status = read_watchdog(Path(opened["source"]["path"]) / "watchdog.json")
    found: dict[int, dict[str, Any]] = {}
    for entry in (status or {}).get("ranks") or ():
        if isinstance(entry, Mapping) and isinstance(entry.get("capture_stopped"), Mapping):
            rank = entry.get("rank")
            if isinstance(rank, int) and not isinstance(rank, bool):
                found[rank] = copy.deepcopy(dict(entry["capture_stopped"]))
                if "reason" in found[rank]:  # capped as every reader caps a stop's reason (`evidence._stop_reason`)
                    found[rank]["reason"] = _stop_reason(found[rank]["reason"])
    return found


def _dropped_shown(dropped: Any) -> Any:
    """`dropped_rows` or `refused_batches` as an answer shows it: the total and the keys whole,
    and the ranks up to `PER_RANK_ROWS` (`ranks_omitted` counts the rest; `rank=` gives one
    rank's). A missing key or an old sender usually hits every rank, so the list would otherwise
    grow with the run."""
    if not isinstance(dropped, dict) or len(dropped.get("ranks") or ()) <= PER_RANK_ROWS:
        return dropped
    return {**dropped, "ranks": dropped["ranks"][:PER_RANK_ROWS], "ranks_omitted": len(dropped["ranks"]) - PER_RANK_ROWS}


def _rank_dropped(dropped: Mapping[str, Any] | None, rank: int) -> dict[str, Any] | None:
    """One rank's part of `_dropped` (`{"rows", "by_key"}`) or of `_refused` (`{"batches",
    "by_key"}`), or None when it dropped or refused none."""
    for item in (dropped or {}).get("ranks") or ():
        if item.get("rank") == rank:
            return {key: value for key, value in item.items() if key != "rank"}
    return None


# What the evidence says beside its incidents that an agent with only these tools could not see
# (L29, lane AD5, Nov 21, 2026): each under the evidence's own key and in its shape, only where the
# evidence has it, and as the evidence caps it. One rank's evidence has `skipped_updates` and
# `checkpoint_tensors`; the all-ranks view has `skipped_updates_by_rank` and
# `checkpoint_tensors_by_rank` (STEP_AND_EVIDENCE_CONTRACT.md, section 1;
# CHECKPOINT_TENSOR_CONTRACT.md, section 4).
# The four measurements of DETECTOR_RULES_CONTRACT.md, part 6: numbers with no threshold, which no rule
# reads; and the routing source of part 7 (`moe_source`, a router's `form` and `point`).
MEASUREMENT_BLOCKS = ("gradient_trend", "attention_trends", "update_trends", "weight_jumps")
EVIDENCE_BLOCKS = ("skipped_updates", "skipped_updates_by_rank", "checkpoint_tensors", "checkpoint_tensors_by_rank",
                   *MEASUREMENT_BLOCKS,
                   # The all-ranks view's: each judged rank's measurements and routing source, with its
                   # rank (WAVE_AF_CONTRACT.md, section 2, EV-04).
                   *(f"{name}_by_rank" for name in MEASUREMENT_BLOCKS), "moe_source_by_rank")
# Of a kind's entry in `kind_checks`, what `kinds` (names by value) leaves out: the parameters a
# stall did not judge for want of their gradient, and the replica observations' coverage. And the
# entry's `note` when it is the words for a rank with no peer (contract, section 2); a kind's other
# notes are not carried.
# Since the detector rules contract (wave AD): a router still in the state it started in
# (`moe_imbalance.starting_state`, part 3), the ranks' lists of parameters not judged
# (`stalled_weights.parameters_not_judged_by_rank`, part 5) and the modules an activation kind did
# not judge (`modules_not_judged`, part 7).
KIND_CHECK_KEYS = ("parameters_not_judged", "parameters_not_judged_by_rank", "modules_not_judged", "coverage",
                   "starting_state",
                   # A run's entry, where its ranks differ in them (EV-03).
                   "modules_not_judged_by_rank", "starting_state_by_rank")
# The blocks an incident's own answer carries, by its kind: what bears on reading that incident.
_SKIPS = ("skipped_updates", "skipped_updates_by_rank")
INCIDENT_BLOCKS = {
    "resume_incomplete": ("checkpoint_tensors", "checkpoint_tensors_by_rank"),
    **{kind: _SKIPS for kind in ("non_finite", "update_spike", "stalled_weights", "loss_scale_trouble")},
    "grad_spike": (*_SKIPS, "gradient_trend", "gradient_trend_by_rank"),
    "update_spike": (*_SKIPS, "update_trends", "weight_jumps", "update_trends_by_rank", "weight_jumps_by_rank"),
    **{kind: ("attention_trends", "attention_trends_by_rank")
       for kind in ("attention_collapse", "attention_uniform", "attention_logit_growth")},
    # A router's incident in the all-ranks view: the ranks' routing sources (one rank's is `moe_source`).
    **{kind: ("moe_source_by_rank",) for kind in ("moe_imbalance", "starved_experts", "routing_entropy_collapse")},
}

# What a reader shows for a score (DETECTOR_RULES_CONTRACT.md, part 1): the number to one decimal place,
# or why there is none. A null score is never shown as 0, and the line is never left out.
SCORE_WORDS = {
    "short_history": "no score: fewer than 10 earlier values",
    "no_dispersion": "no score: the earlier values had zero median absolute deviation",
}
# How a reader names a router's assignments by where they were taken (part 7): "dispatched" only
# when the capture says `point` is "dispatched".
ROUTING_WORDS = {
    "dispatched": "the dispatched assignments",
    "requested": "the assignments the router asked for",
    "unknown": "the assignments the model gave; whether a capacity limit was applied before this point is not known",
}


def score_display(entry: Mapping[str, Any]) -> str | None:
    """The words for an entry's `score` (`score 31.2`, or why there is none); None for an entry
    that has neither `score` nor `score_note`, as one written before the score."""
    if "score" not in entry and "score_note" not in entry:
        return None
    score = entry.get("score")
    if _finite(score) is not None:
        return f"score {score:.1f}"
    return SCORE_WORDS.get(str(entry.get("score_note")), "no score")


def _scores(incident: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each `ratio` of an incident that has a score beside it, with the words: the incident's own,
    then those of its `parameters` and `modules`, in their order."""
    found: list[dict[str, Any]] = []

    def add(at: str, entry: Mapping[str, Any]) -> None:
        said = score_display(entry)
        if said is not None and "ratio" in entry:
            found.append({"at": at, "ratio": entry.get("ratio"), "score": entry.get("score"),
                          **({"score_note": entry["score_note"]} if "score_note" in entry else {}), "display": said})

    add("incident", incident)
    for key in ("parameters", "modules", "routers"):
        listed = incident.get(key)
        for item in listed if isinstance(listed, list) else ():
            if isinstance(item, Mapping):
                name = item.get("name", item.get("module", item.get("router")))
                add(f"{key}: {name}" + (f" ({item['stat']})" if isinstance(item.get("stat"), str) else ""), item)
    return found


def _since_start(incident: Mapping[str, Any]) -> dict[str, Any]:
    """For a `moe_imbalance` incident of a router flagged since its first sample (part 3): when it
    began (`step`) and when it became reportable, kept apart, with the words. Empty otherwise."""
    if incident.get("since_start") is not True:
        return {}
    return {"since_start": True, "reportable_step": incident.get("reportable_step"),
            "when": f"collapsed since step {incident.get('step')}, reportable at step {incident.get('reportable_step')}"}


def routing_words(source: Any) -> str | None:
    """The words for one router's `moe_source` entry (`{"form", "point"}`); None without one."""
    return ROUTING_WORDS.get(source.get("point")) if isinstance(source, Mapping) else None


def _routing(sources: Any, routers: Iterable[Any] | None = None) -> dict[str, Any]:
    """`moe_source` (of `routers`, when given) and `moe_source_words` beside it; empty when the
    evidence or records have no `moe_source`, so a reader makes no claim."""
    if not isinstance(sources, Mapping):
        return {}
    wanted = set(routers) if routers is not None else None
    kept = {router: copy.deepcopy(dict(entry)) for router, entry in sources.items()
            if isinstance(entry, Mapping) and (wanted is None or router in wanted)}
    if not kept:
        return {}
    words = {router: said for router, entry in kept.items() if (said := routing_words(entry)) is not None}
    return {"moe_source": kept, **({"moe_source_words": words} if words else {})}


def _kind_check_keys(evidence: Mapping[str, Any], kinds: Iterable[Any] | None = None) -> dict[str, Any] | None:
    """`{kind: {...}}`: of each kind's entry in the evidence's `kind_checks` (of `kinds`, when
    given), the keys of `KIND_CHECK_KEYS` it has and its `note` when it is `NO_PEER_WORDS`, as the
    entry has them; None when no entry has any, so the answer has no such key."""
    checks = evidence.get("kind_checks")
    if not isinstance(checks, Mapping):
        return None
    wanted = set(kinds) if kinds is not None else None
    found: dict[str, Any] = {}
    for kind, check in checks.items():
        if not isinstance(check, Mapping) or (wanted is not None and kind not in wanted):
            continue
        kept = {key: copy.deepcopy(check[key]) for key in KIND_CHECK_KEYS if key in check}
        if check.get("note") == NO_PEER_WORDS:
            kept["note"] = NO_PEER_WORDS
        if kept:
            found[kind] = kept
    return found or None


def _carry_blocks(evidence: Mapping[str, Any], answer: dict[str, Any], keys: Iterable[str] = EVIDENCE_BLOCKS,
                  ranks: Iterable[Any] | None = None) -> None:
    """Put the evidence's blocks of `keys` into `answer`, copied, each only where the evidence has
    it. `ranks` keeps an all-ranks list's entries of those ranks only, with no key when none is
    left. An all-ranks list has one entry a judged rank, so it is listed up to `PER_RANK_ROWS`
    entries, with `<key>_omitted` counting the rest (`rank=` gives any rank's), as the dropped
    rows' ranks are. The evidence is the kept one, so nothing of it is changed."""
    wanted = set(ranks) if ranks is not None else None
    for key in keys:
        value = evidence.get(key)
        if isinstance(value, Mapping) and value:
            answer[key] = copy.deepcopy(dict(value))
        elif isinstance(value, list) and value:
            kept = [e for e in value if isinstance(e, Mapping) and (wanted is None or e.get("rank") in wanted)]
            if kept:
                answer[key] = copy.deepcopy(kept[:PER_RANK_ROWS])
            if len(kept) > PER_RANK_ROWS:
                answer[f"{key}_omitted"] = len(kept) - PER_RANK_ROWS


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _strict_number(value: Any) -> Any:
    """A recorded value for a reply: six significant digits, and a NaN or Inf as the string the
    capture writes for it, because strict JSON has neither."""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return float(f"{value:.6g}")
    if isinstance(value, str) and value not in ("nan", "inf", "-inf"):
        return None  # text logged as a value is the run's, not a number: never handed on (B-2)
    return value


def _too_large(value: Any) -> bool:
    """An integer no float holds (10**400: `Session.log` takes it and the capture writes it)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    try:
        float(value)
    except OverflowError:
        return True
    return False


def _finite(value: Any) -> int | float | None:
    """A finite number as recorded, else None: a bool, anything not a number, NaN, an Inf and an
    integer too large for a float (`_too_large`, BUG-25, wave AO: `math.isfinite` raised on it)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or _too_large(value) or not math.isfinite(value):
        return None
    return value
