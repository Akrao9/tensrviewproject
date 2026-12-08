"""The MCP server's incident tools: `list_incidents` (what the detectors found, with the run state and what was not
checked) and `get_incident` (one incident in full, by its list id or its lookup id, with the context of its samples
and where to look next).

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `compact`, `evidence`, `mcp_source`, `mcp_render` and
`mcp_lookup`. It must not import `mcp_server`, `mcp_tools` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

from typing import Any, Mapping

from . import compact as _compact
from .evidence import (
    ATTN_KINDS,
    _router_total,  # the detectors' rule for a router's counts on a record (wave AP, AO-05)
    capture_stopped_words,  # the one sentence for ranks whose capture stopped
)
from .mcp_source import ToolError, _ranges, Source, _integer
from .mcp_render import (
    _class_of,
    _name,
    _where,
    _entries,
    _proven,
    _brief,
    _not_checked,
    _kinds,
    _summary,
    _rank_counts,
    _rank_entry,
    _dropped,
    _refused,
    _not_newer,
    _rank_not_newer,
    _rank_dropped,
    INCIDENT_BLOCKS,
    _scores,
    _since_start,
    _routing,
    _kind_check_keys,
    _carry_blocks,
    _strict_number,
)
from .mcp_lookup import _parse_lookup, _looked_up, _NotIdentifiable, _delivery_id_hint


DEFAULT_INCIDENTS = 50
MAX_INCIDENTS = 200


TOP_EXPERTS = 8


CLASS_MEANINGS = {
    "invariant": "something that should never happen in a healthy run, by a fixed rule",
    "anomaly": "a statistical judgement against a baseline, the run's own history",
    "observation": "context that claims no failure, such as an intended change at a resume",
    "unclassified": "a kind this version does not know: the run state counts it as a failure",
}


# --- Incidents ----------------------------------------------------------------------------


def list_incidents(source: Source, arguments: Mapping[str, Any]) -> dict[str, Any]:
    rank = _integer(arguments, "rank", minimum=0)
    limit = _integer(arguments, "limit", minimum=1, maximum=MAX_INCIDENTS) or DEFAULT_INCIDENTS
    opened = source.open(rank)
    evidence = opened["evidence"]
    entries = _entries(opened)
    answer: dict[str, Any] = {"source": opened["source"]}
    if opened["shape"] == "all_ranks":
        rank = rank if rank is not None else opened["default_rank"]  # the server was started on a rank=<n> folder
        answer["ranks"] = _rank_counts(evidence)
        if rank is not None:
            entry = _rank_entry(evidence, rank)
            detection = entry.get("detection") or {}
            entries = [e for e in entries if "group" in e and rank in (e["group"].get("ranks") or ())]
            answer["rank"] = {
                "rank": rank, "judged": detection.get("judged"), "report": detection.get("state"),
                "reason": detection.get("reason"),
                "note": "only this rank's incidents are listed; incidents of the run as a whole are left out",
            }
            if isinstance(detection.get("capture_stopped"), Mapping):  # `evidence.capture_stopped_in`
                answer["rank"]["note"] = (capture_stopped_words({rank: detection["capture_stopped"]})
                                          + "; only this rank's incidents are listed")
            elif not detection.get("judged"):
                answer["rank"]["note"] = (
                    "this rank's report is not current, so nothing is said about incidents on it; an empty list"
                    " here does not mean it has none (get_all_ranks_status with rank= gives its last report)"
                )
            mine = _rank_dropped(_dropped(opened), rank)
            if mine is not None:  # L22: no key when the rank dropped none
                answer["rank"]["dropped_rows"] = mine
            refused = _rank_dropped(_refused(opened), rank)
            if refused is not None:  # RS10: no key when the rank refused none
                answer["rank"]["refused_batches"] = refused
            not_newer = _rank_not_newer(_not_newer(opened), rank)
            if not_newer is not None:  # L30: no key when the rank has none
                answer["rank"]["rows_not_newer"] = not_newer
    state = evidence.get("run_state")
    answer["run_state"] = state if isinstance(state, dict) else None
    if not isinstance(state, dict):
        answer["run_state_note"] = "this evidence file carries no run_state (it was written by an older version)"
    by_class: dict[str, list[Any]] = {}
    for entry in entries:
        kinds = by_class.setdefault(_class_of(entry["incident"]), [])
        if entry["incident"].get("kind") not in kinds:
            kinds.append(entry["incident"].get("kind"))
    answer["incident_count"] = len(entries)
    answer["by_class"] = by_class
    answer["incidents"] = [_brief(entry) for entry in entries[:limit]]
    if len(entries) > limit:
        answer["incidents_omitted"] = len(entries) - limit
    answer["not_checked"] = _not_checked(opened)
    _kinds(opened, answer)
    if isinstance(evidence.get("detection"), dict):
        answer["detection"] = evidence["detection"]
    if isinstance(evidence.get("run_end"), dict):
        answer["run_end"] = evidence["run_end"]  # a local file: whether its session closed it
    if isinstance(evidence.get("writers"), dict):
        answer["writers"] = evidence["writers"]  # a local file of a rank another process wrote too
    if isinstance(evidence.get("head_trends"), dict):
        # The probe's head numbers over the run (`evidence.head_logit_trends`, with the positions
        # whose sums overflow), wherever the evidence has them (L15, lane Y3): one rank's evidence
        # built from its records. No key where it has none, so other answers stay as they were.
        answer["head_trends"] = evidence["head_trends"]
    # L29 (lane AD5): skipped updates, the checkpoint's tensors, and what `kinds` leaves out of a
    # kind's entry. With `rank` on a run folder, that rank's entries of the all-ranks lists.
    _carry_blocks(evidence, answer, ranks=[rank] if opened["shape"] == "all_ranks" and rank is not None else None)
    answer.update(_routing(evidence.get("moe_source")))
    kind_keys = _kind_check_keys(evidence)
    if kind_keys is not None:
        answer["kind_checks"] = kind_keys
    summary = _summary(evidence)
    if summary:
        answer["summary"] = summary
    return answer


def _sample_context(evidence: Mapping[str, Any], incident: Mapping[str, Any]) -> dict[str, Any] | None:
    """The MoE sample an incident points at: the largest shares, and the sample before it.

    In compact evidence that left steps out, the last earlier sample it keeps is the sample
    before only when both are in one window of steps kept one after another. Otherwise it is
    `previous_kept_sample`, with a note: the steps between were left out, and it may be another
    incident's window (CLI-22, lane V5, Nov 19, 2026)."""
    step, layer = incident.get("step"), incident.get("layer")
    own = [s for s in evidence.get("samples") or ()
           if isinstance(s, dict) and s.get("layer") == layer and _router_total(s.get("counts") or []) is not None]
    sample = next((s for s in own if s.get("step") == step), None)
    if sample is None or not sample.get("routed_tokens"):
        return None
    tokens, counts = sample["routed_tokens"], sample.get("counts") or []
    top = sorted(range(len(counts)), key=lambda i: -counts[i])[:TOP_EXPERTS]
    out: dict[str, Any] = {
        "step": step, "layer": layer, "router": sample.get("router"), "routed_tokens": tokens,
        "experts": len(counts), "diversity": sample.get("diversity"),
        "largest_shares": [{"expert": i + 1, "share": _strict_number(counts[i] / tokens)} for i in top],
        "experts_with_no_tokens": sum(1 for c in counts if c == 0),
    }
    if sample.get("overload_rule"):
        out["overload_rule"] = sample["overload_rule"]
    before = [s for s in own if isinstance(s.get("step"), int) and s["step"] < step and s.get("routed_tokens")]
    if before:
        previous = max(before, key=lambda s: s["step"])
        found = {
            "step": previous["step"], "diversity": previous.get("diversity"),
            "largest_share": _strict_number(max(previous.get("counts") or [0]) / previous["routed_tokens"]),
        }
        marker = _compact._omits(evidence)
        windows = marker.get("kept_steps") if marker is not None else None
        same = marker is None or any(
            isinstance(w, list) and len(w) == 2 and w[0] <= previous["step"] and step <= w[1] for w in windows or ()
        )
        if same:
            out["previous_sample"] = found
        else:
            found["note"] = (
                f"the last sample before step {step} that this compact evidence keeps: the steps between were left out,"
                " so it is not known to be the sample before (start the server on the .jsonl capture or the run folder"
                " for every step)"
            )
            out["previous_kept_sample"] = found
    return out


def _look_next(incident: Mapping[str, Any], rank: int | None = None) -> list[dict[str, Any]]:
    """The `get_series` calls that show the data behind an incident, on `rank` when it is known:
    without it, a run of several ranks answers with the default rank's series (CLI-15, lane V5,
    Nov 19, 2026)."""
    calls: list[dict[str, Any]] = []

    def add(**arguments: Any) -> None:
        if rank is not None:
            arguments["rank"] = rank
        if len(calls) < 4 and arguments not in [c["arguments"] for c in calls]:
            calls.append({"tool": "get_series", "arguments": arguments})

    if isinstance(incident.get("router"), str):
        if incident.get("kind") == "routing_entropy_collapse":
            add(name=incident["router"], kind="router", stat="token_entropy_share")
        add(name=incident["router"], kind="router")
        for expert in (incident.get("overloaded") or incident.get("dead") or [])[:1]:
            add(name=incident["router"], kind="router", expert=expert)
    parameters = incident.get("parameters")
    for item in list(parameters)[:2] if isinstance(parameters, (list, Mapping)) else ():
        name = _name(item)
        if isinstance(name, str):
            add(name=name, kind="parameter")
    for item in (incident.get("modules") or [])[:2] if isinstance(incident.get("modules"), list) else ():
        if isinstance(item, Mapping) and isinstance(item.get("module"), str):
            if incident.get("kind") in ATTN_KINDS:  # the probe's attention module, not a layer (CLI-14)
                stat = "max_logit" if incident["kind"] == "attention_logit_growth" else "entropy_share"
                add(name=item["module"], kind="attention", stat=stat)
                continue
            stat = item.get("stat")
            add(name=item["module"], kind="layer", **({"stat": stat} if isinstance(stat, str) else {}))
    for name in (incident.get("layers") or [])[:2] if isinstance(incident.get("layers"), list) else ():
        if isinstance(name, str):
            add(name=name, kind="layer")
    if incident.get("kind") == "loss_mask_empty":
        add(name="loss_tokens", kind="scalar")
        add(name="min_loss_tokens", kind="scalar")
        add(name="zero_loss_batches", kind="scalar")
    for name in sorted(incident.get("scalars") or ())[:1] if isinstance(incident.get("scalars"), Mapping) else ():
        add(name=name, kind="scalar")
    return calls


def get_incident(source: Source, arguments: Mapping[str, Any]) -> dict[str, Any]:
    wanted = arguments.get("id")
    if not isinstance(wanted, str) or not wanted:
        raise ToolError("`id` is required: the id of an incident, as list_incidents gives it (for example grad_spike@310),"
                        " or the `mcp_id` the trigger handed over (for example my-run/rank0/grad_spike@310).")
    rank = _integer(arguments, "rank", minimum=0)
    lookup = _parse_lookup(wanted)
    if lookup is not None:
        # The trigger's lookup id: it names the run and the ranks itself (wave AH, P5-1).
        try:
            opened, entry, rank = _looked_up(source, wanted, lookup, rank)
        except _NotIdentifiable as unknown:
            # A stall's id whose episode cannot be shown to be the listed stall's: said outright,
            # and never answered with another stall's numbers.
            current = unknown.current
            return {
                "source": source.open(rank)["source"], "id": wanted, "identified": False,
                "result": "original_incident_no_longer_identifiable", "reason": unknown.reason,
                "current_stall": None if current is None else {
                    "id": current["id"], "kind": current["incident"].get("kind"), "step": current["incident"].get("step"),
                    "note": "a stall the run lists now, not established to be the one this id fired for; call"
                            " get_incident with this id to read it as a separate incident",
                },
            }
    else:
        opened = source.open(rank)
        entries = _entries(opened)
        entry = next((e for e in entries if e["id"] == wanted), None)
        if entry is None:
            known = ", ".join(e["id"] for e in entries[:20]) or "none"
            more = f" and {len(entries) - 20} more" if len(entries) > 20 else ""
            raise ToolError(
                f"no incident has the id {wanted!r}. The incidents here are: {known}{more}."
                " Call list_incidents for the current list." + _delivery_id_hint(wanted)
            )
    if opened["shape"] == "all_ranks" and rank is None:
        rank = opened["default_rank"]  # the server was started on a rank=<n> folder, as list_incidents reads it
    incident = entry["incident"]
    found = _class_of(incident)
    answer: dict[str, Any] = {
        "source": opened["source"], "id": entry["id"],
        # A stall looked up by what it was when the trigger fired (see `_looked_up`).
        **({"looked_up_as": entry["looked_up_as"],
            "note": "the stall this id named has changed its kind or step since the trigger fired; this is the run's"
                    " stall as it reads now"} if "looked_up_as" in entry else {}),
        "kind": incident.get("kind"), "class": found,
        "class_meaning": CLASS_MEANINGS.get(found, CLASS_MEANINGS["unclassified"]), **_proven(incident, meaning=True),
        "step": incident.get("step"),
        **_since_start(incident),
        "where": _where(incident),
    }
    group = entry.get("group")
    # The rank whose series show the data: the one asked for where it shows the incident, else
    # the one the numbers are from; one rank's evidence is of its own rank. None for an incident
    # of the run as a whole, or a file that does not say its rank.
    series_rank: int | None = opened["source"].get("rank") if opened["shape"] == "rank" else None
    if group is not None:
        ranks = group.get("ranks") or []
        numbers_from = group.get("incident_rank")
        series_rank = rank if rank is not None and rank in ranks else (
            numbers_from if isinstance(numbers_from, int) and not isinstance(numbers_from, bool) else None)
        answer["ranks"] = {
            "on_ranks": _ranges(ranks), "rank_count": len(ranks), "on_all_judged_ranks": group.get("on_all_judged_ranks"),
            "numbers_differ": group.get("numbers_differ"), "numbers_are_from_rank": group.get("incident_rank"),
        }
        if rank is not None and rank not in ranks:
            answer["ranks"]["note"] = f"rank {rank} is not among the ranks that show this incident"
        elif rank is not None and rank != group.get("incident_rank"):
            answer["ranks"]["note"] = (
                f"the numbers below are rank {group.get('incident_rank')}'s, not rank {rank}'s: one rank's incident is"
                " kept for each group of ranks (get_series with rank= reads any rank's own values)"
            )
    elif entry.get("run_level"):
        answer["ranks"] = {"on_ranks": "the run as a whole"}
    answer["incident"] = incident
    # L29 (lane AD5): what the evidence says beside this incident that bears on it, by its kind: the
    # skipped updates, the checkpoint's tensors, and its own kind's entry's keys `kinds` leaves out.
    # An all-ranks list keeps the ranks that show the incident.
    _carry_blocks(opened["evidence"], answer, INCIDENT_BLOCKS.get(str(incident.get("kind")), ()),
                  ranks=(group.get("ranks") or []) if group is not None else None)
    kind_keys = _kind_check_keys(opened["evidence"], [incident.get("kind")])
    if kind_keys is not None:
        answer["kind_checks"] = kind_keys
    # The score beside each ratio, in the words a reader shows (DETECTOR_RULES_CONTRACT.md, part 1),
    # and how the router's assignments were taken (part 7).
    scores = _scores(incident)
    if scores:
        answer["scores"] = scores
    if isinstance(incident.get("router"), str):
        answer.update(_routing(opened["evidence"].get("moe_source"), [incident["router"]]))
    if incident.get("kind") == "moe_imbalance":
        sample = _sample_context(opened["evidence"], incident)
        if sample is not None:
            answer["sample"] = sample
    calls = _look_next(incident, series_rank)
    if calls:
        answer["look_next"] = calls
    return answer
