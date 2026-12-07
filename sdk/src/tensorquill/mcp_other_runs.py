"""The MCP server's tools over the runs kept beside the one at PATH: `list_runs` (their rows, by project, from
`runs.list_runs`) and `compare_runs` (two or more of them, from `compare`). They take run IDs and names and never
a path, so a tool argument cannot point the server at another part of the disk.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `compare`, `identity`, `runs`, `mcp_source` and `mcp_render`. It
must not import `mcp_server`, `mcp_tools` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

from typing import Any, Mapping

from . import compare as _compare
from . import runs as _runs
from .identity import MalformedRecordError
from .mcp_source import ToolError, Source, _integer
from .mcp_render import _dropped_shown


DEFAULT_RUNS = 50
MAX_RUNS = 200
MAX_COMPARED = 8


# --- Other runs -----------------------------------------------------------------------------

_ROW_KEYS = ("project", "name", "run_id", "group", "tags", "has_manifest", "source", "started", "run_state", "last_step",
             "incidents", "first_incident", "kinds_checked", "ranks", "evidence", "rank_count", "ranks_with_incidents",
             "kinds_not_stated", "rank_count_not_known", "end", "dropped_rows", "refused_batches", "rows_not_newer",
             "freshness", "refused")
_BOUNDED_ROW_KEYS = ("dropped_rows", "refused_batches", "rows_not_newer")  # their ranks listed up to PER_RANK_ROWS


def _text_argument(arguments: Mapping[str, Any], name: str) -> str | None:
    value = arguments.get(name)
    if value is not None and (not isinstance(value, str) or not value):
        raise ToolError(f"`{name}` must be a string that is not empty, not {value!r}.")
    return value


def list_runs(source: Source, arguments: Mapping[str, Any]) -> dict[str, Any]:
    folder = source.runs_folder()
    project = _text_argument(arguments, "project")
    limit = _integer(arguments, "limit", minimum=1, maximum=MAX_RUNS) or DEFAULT_RUNS
    try:
        rows = _runs.list_runs(folder, None)
    except (OSError, ValueError) as error:
        raise ToolError(f"the runs at {folder} cannot be listed ({error}).") from None
    projects: dict[str, int] = {}
    for row in rows:
        projects[row["project"]] = projects.get(row["project"], 0) + 1
    if project is not None:
        if project not in projects:
            known = ", ".join(f"{name} ({count})" for name, count in projects.items()) or "none"
            raise ToolError(f"no run of project {project!r} at {folder}. Projects there: {known}.")
        rows = [row for row in rows if row["project"] == project]
    shown = rows[:limit]
    return {
        "folder": str(folder),
        "projects": projects,
        "count": len(rows),
        **({"shown": len(shown), "note": f"{len(rows) - len(shown)} more runs: pass project= or a larger limit"}
           if len(shown) < len(rows) else {}),
        # A row says nothing it did not read: `run_state` null with `evidence.state` "missing"
        # means no evidence file was written for that run, not that the run is clean.
        "runs": [{key: _dropped_shown(row[key]) if key in _BOUNDED_ROW_KEYS else row[key] for key in _ROW_KEYS if key in row}
                 for row in shown],
    }


def compare_runs(source: Source, arguments: Mapping[str, Any]) -> dict[str, Any]:
    folder = source.runs_folder()
    wanted = arguments.get("runs")
    if not isinstance(wanted, list) or not 2 <= len(wanted) <= MAX_COMPARED or not all(isinstance(w, str) and w for w in wanted):
        raise ToolError(f"`runs` must be a list of 2 to {MAX_COMPARED} run IDs or names, as list_runs gives them.")
    project = _text_argument(arguments, "project")
    rank = _integer(arguments, "rank", minimum=0)
    try:
        result = _compare.compare_runs(*wanted, source=folder, project=project, rank=rank, paths=False,
                                       read_parts=False)
    except MalformedRecordError as error:
        raise ToolError(str(error)) from None  # the error's own text (section 1)
    except (ValueError, OSError, RuntimeError) as error:
        # A run that is not there, a name that fits several runs (the message lists their IDs),
        # or records that cannot be read.
        raise ToolError(f"{error} (the runs are looked up at {folder}; list_runs shows them)") from None
    # L22 (lane AA5): a store run's dropped rows, and its refused batches (RS10, lane AB5), with the
    # ranks bounded as the other answers bound them.
    result["runs"] = [{**run, **{key: _dropped_shown(run[key]) for key in _BOUNDED_ROW_KEYS if key in run}}
                      for run in result["runs"]]
    return result
