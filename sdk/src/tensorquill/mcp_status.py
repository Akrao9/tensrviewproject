"""The MCP server's all-ranks status tool, `get_all_ranks_status`: every rank of a run folder, judged, unknown, clean
or with incidents, from one look at the run (`all_ranks_look`). An unknown rank is never shown as a clean one.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `evidence_common`, `mcp_source`, `mcp_render` and `mcp_incidents`. It
must not import `mcp_server`, `mcp_tools` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

from typing import Any, Mapping

from .evidence_common import ALL_RANKS_VIEW
from .mcp_source import ToolError, _ranges, Source, _integer, records_folder_view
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



def get_all_ranks_status(source: Source, arguments: Mapping[str, Any]) -> dict[str, Any]:
    rank = _integer(arguments, "rank", minimum=0)
    kind, where, _ = source.locate()
    if kind == "capture" or (kind == "evidence" and source.document(where).get("view") != ALL_RANKS_VIEW):
        raise ToolError(
            f"{source.path} is one rank's {'capture' if kind == 'capture' else 'evidence file'}, so it has no all-ranks"
            " status: nothing is known here about the job's other ranks. list_incidents gives this rank's run state."
            " For every rank, start the server on the run folder in the server's store (runs/<run_id>), or on the"
            " folder of records files every rank writes to."
        )
    opened = (records_folder_view(where) if kind == "store" else None) or source.open(None)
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
    if isinstance(evidence.get("whole_norms"), dict):
        answer["whole_norms"] = evidence["whole_norms"]
    if isinstance(evidence.get("stopped_stacks"), dict):
        answer["stopped_stacks"] = evidence["stopped_stacks"]
    dropped = _dropped(opened)
    if dropped is not None:
        answer["dropped_rows"] = _dropped_shown(dropped)
    refused = _refused(opened)
    if refused is not None:
        answer["refused_batches"] = _dropped_shown(refused)
    not_newer = _not_newer(opened)
    if not_newer is not None:
        answer["rows_not_newer"] = _dropped_shown(not_newer)
    if rank is not None:
        answer["rank"] = _rank_entry(evidence, rank)
        mine = _rank_dropped(dropped, rank)
        if mine is not None:
            answer["rank"] = {**answer["rank"], "dropped_rows": mine}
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
             **({"kinds": {key: entry["kind_counts"].get(key) for key in (
                 "checked", "not_enough_history", "not_configured", "unavailable")}}
                if isinstance(entry.get("kind_counts"), dict) else {}),
             **({"stream": entry["stream"]} if isinstance(entry.get("stream"), dict) else {}),
             **({"dropped_rows": mine["rows"]} if (mine := _rank_dropped(dropped, number)) is not None else {}),
             **({"refused_batches": theirs["batches"]} if (theirs := _rank_dropped(refused, number)) is not None
                else {}),
             **({"rows_not_newer": late["rows"],
                 **({"late_steps_confirmed": late["late_steps_confirmed"]} if "late_steps_confirmed" in late else {})}
                if (late := _rank_dropped(not_newer, number)) is not None else {})}
            for number, entry in sorted(rows.items(), key=lambda item: item[0] if isinstance(item[0], int) else -1)
        ]
    else:
        answer["per_rank_note"] = f"{len(rows)} ranks: pass rank= for one rank's entry"
    _carry_blocks(evidence, answer, ranks=[rank] if rank is not None else None)
    kind_keys = _kind_check_keys(evidence)
    if kind_keys is not None:
        answer["kind_checks"] = kind_keys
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
