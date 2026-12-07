"""The MCP server's all-ranks status tool, `get_all_ranks_status`: every rank of a run folder, judged, unknown, clean
or with incidents, from one look at the run (`all_ranks_look`). An unknown rank is never shown as a clean one.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `evidence`, `mcp_source`, `mcp_render` and `mcp_incidents`. It
must not import `mcp_server`, `mcp_tools` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

from typing import Any, Mapping

from .evidence import ALL_RANKS_VIEW
from .mcp_source import ToolError, _ranges, Source, _integer
from .mcp_render import (
    PER_RANK_ROWS,
    _entries,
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
    _capture_stopped,
    _dropped_shown,
    _rank_dropped,
    _kind_check_keys,
    _carry_blocks,
    _is_number,
)
from .mcp_incidents import DEFAULT_INCIDENTS


# --- The all-ranks status -----------------------------------------------------------------


def get_all_ranks_status(source: Source, arguments: Mapping[str, Any]) -> dict[str, Any]:
    rank = _integer(arguments, "rank", minimum=0)
    kind, where, _ = source.locate()
    if kind == "capture" or (kind == "evidence" and source.document(where).get("view") != ALL_RANKS_VIEW):
        raise ToolError(
            f"{source.path} is one rank's {'capture' if kind == 'capture' else 'evidence file'}, so it has no all-ranks"
            " status: nothing is known here about the job's other ranks. list_incidents gives this rank's run state."
            " For every rank, start the server on the run folder in the server's store (runs/<run_id>)."
        )
    opened = source.open(None)
    evidence = opened["evidence"]
    entries = _entries(opened)
    answer: dict[str, Any] = {"source": opened["source"]}
    state = evidence.get("run_state")
    answer["run_state"] = state if isinstance(state, dict) else None
    answer["ranks"] = _rank_counts(evidence)
    by_state = evidence.get("ranks_by_state") if isinstance(evidence.get("ranks_by_state"), dict) else {}
    rows = {e.get("rank"): e for e in evidence.get("ranks") or () if isinstance(e, dict) and _is_number(e.get("rank"))}
    answer["reports"] = [
        {"state": name, "count": len(ranks), "ranks": _ranges(ranks),
         "reason": ((rows.get(ranks[0]) or {}).get("detection") or {}).get("reason") if ranks else None}
        for name, ranks in by_state.items() if isinstance(ranks, list)
    ]
    answer["last_step"] = evidence.get("last_step")
    answer["incidents"] = [_brief(entry) for entry in entries[:DEFAULT_INCIDENTS]]
    if len(entries) > DEFAULT_INCIDENTS:
        answer["incidents_omitted"] = len(entries) - DEFAULT_INCIDENTS
    answer["not_checked"] = _not_checked(opened)
    _kinds(opened, answer)
    if isinstance(evidence.get("watchdog"), dict):
        answer["watchdog"] = evidence["watchdog"]
    if isinstance(evidence.get("stopped_stacks"), dict):
        answer["stopped_stacks"] = evidence["stopped_stacks"]
    dropped = _dropped(opened)
    if dropped is not None:  # L22: no key when no rank dropped a row
        answer["dropped_rows"] = _dropped_shown(dropped)
    refused = _refused(opened)
    if refused is not None:  # RS10: no key when no rank refused a batch
        answer["refused_batches"] = _dropped_shown(refused)
    not_newer = _not_newer(opened)
    if not_newer is not None:  # L30: no key when no rank has rows not newer
        answer["rows_not_newer"] = _dropped_shown(not_newer)
    if rank is not None:
        answer["rank"] = _rank_entry(evidence, rank)
        mine = _rank_dropped(dropped, rank)
        if mine is not None:
            answer["rank"] = {**answer["rank"], "dropped_rows": mine}  # a copy: the entry is the kept evidence's
        theirs = _rank_dropped(refused, rank)
        if theirs is not None:
            answer["rank"] = {**answer["rank"], "refused_batches": theirs}
        late = _rank_not_newer(not_newer, rank)
        if late is not None:
            answer["rank"] = {**answer["rank"], "rows_not_newer": late}
    elif len(rows) <= PER_RANK_ROWS:
        answer["per_rank"] = [
            {"rank": number, "report": (entry.get("detection") or {}).get("state"),
             "judged": (entry.get("detection") or {}).get("judged"),
             "last_step": (entry.get("detection") or {}).get("report_last_step"),
             **({"incidents": [i.get("kind") for i in entry["incidents"] if isinstance(i, dict)]}
                if isinstance(entry.get("incidents"), list) else {}),
             # Of the kinds this rank's own report judges (`SERVER_KINDS`): where a rank differs from the others.
             **({"kinds": {key: entry["kind_counts"].get(key) for key in (
                 "checked", "not_enough_history", "not_configured", "unavailable")}}
                if isinstance(entry.get("kind_counts"), dict) else {}),
             **({"stream": entry["stream"]} if isinstance(entry.get("stream"), dict) else {}),
             **({"dropped_rows": mine["rows"]} if (mine := _rank_dropped(dropped, number)) is not None else {}),
             **({"refused_batches": theirs["batches"]} if (theirs := _rank_dropped(refused, number)) is not None
                else {}),
             # L30: each count as the status writes it, each only when the rank has it.
             **({"rows_not_newer": late["rows"],
                 **({"late_steps_confirmed": late["late_steps_confirmed"]} if "late_steps_confirmed" in late else {})}
                if (late := _rank_dropped(not_newer, number)) is not None else {})}
            for number, entry in sorted(rows.items(), key=lambda item: item[0] if isinstance(item[0], int) else -1)
        ]
    else:
        answer["per_rank_note"] = f"{len(rows)} ranks: pass rank= for one rank's entry"
    # L29 (lane AD5): each judged rank's skipped updates and checkpoint tensors, and what `kinds`
    # leaves out of a kind's entry for the run (replica coverage, the no-peer words).
    _carry_blocks(evidence, answer, ranks=[rank] if rank is not None else None)
    kind_keys = _kind_check_keys(evidence)
    if kind_keys is not None:
        answer["kind_checks"] = kind_keys
    # A rank whose capture stopped, as the server's status says it (DETECTOR_RULES_CONTRACT.md, part 7):
    # its `capture_stopped` as written, so `step` 0, `step` null and no `step` stay three things.
    stopped = _capture_stopped(opened)
    if rank is not None and rank in stopped:
        answer["rank"] = {**answer["rank"], "capture_stopped": stopped[rank]}
    for item in answer.get("per_rank") or ():
        if item.get("rank") in stopped:
            item["capture_stopped"] = stopped[item["rank"]]
    summary = _summary(evidence)
    if summary:
        answer["summary"] = summary
    return answer
