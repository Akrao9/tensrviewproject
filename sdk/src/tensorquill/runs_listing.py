"""The listing of the runs at a folder or store: `list_runs` (`tensorquill.list_runs`), every run's row, by project and
start, and `listing_text`, the table `python -m tensorquill runs` prints, with its notes.

Divided out of `runs.py` on Dec 6, 2026, moved without a change: `tensorquill.runs` still gives every name
defined here.

Imports: the standard library and, of the package, `manifest`, `runs_find`, `runs_rows`, `runs_freshness` and
`runs_not_stored`, and `evidence` inside `list_runs` and `_below_precision_text`. It must not import `runs`, which
imports it, nor `evidence` at its top: `evidence` imports `runs` at its top.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from . import manifest as _manifest
from .runs_find import DEFAULT_SOURCE, discover_runs
from .runs_freshness import freshness_text
from .runs_not_stored import _not_newer_text, _refused_text, _dropped_text
from .runs_rows import refused_detail, run_row


def _below_precision_text(found: Mapping[str, Any]) -> str:
    from .evidence import optimizer_words

    ranks = [rank for rank in found.get("ranks") or () if isinstance(rank, int)]
    where = f" on rank{'s' if len(ranks) != 1 else ''} {', '.join(map(str, ranks))}" if ranks else ""
    return (f"stalled_weights shows {found.get('count')} weight(s) held as 16-bit floats unchanged from step"
            f" {found.get('step')}{where}, not an incident: {found.get('reason')}; {optimizer_words(found.get('optimizer'))}")


def list_runs(source: str | Path = DEFAULT_SOURCE, project: str | None = None) -> list[dict[str, Any]]:
    """One row for each run at `source`, ordered by project, then start time, then run ID.
    `project` keeps one project's runs. See the module's text for what is read."""
    from .evidence import STATUS_RECHECK_BUDGET_SECONDS, status_wait_budget

    # A status whose time disagrees with this reader's clock is watched a moment, for all the runs together at most
    # this long (`evidence.read_status_once`).
    with status_wait_budget(STATUS_RECHECK_BUDGET_SECONDS):
        rows = [run_row(run) for run in discover_runs(source)]
    if project is not None:
        rows = [row for row in rows if row["project"] == project]
    return sorted(rows, key=lambda row: (row["project"], row["started"] is None, row["started"] or "", row["run_id"]))


# --- The printed listing ------------------------------------------------------------------


def _incidents_text(row: Mapping[str, Any]) -> str:
    counts = row.get("incidents")
    if counts is None:
        return "?"
    if not counts:
        return "none"
    order = ["invariant", "anomaly", "observation"]
    names = [name for name in order if name in counts] + sorted(name for name in counts if name not in order)
    text = ", ".join(f"{counts[name]} {name}" for name in names)
    return text + " (ranks not judged)" if row.get("rank_incidents_not_known") else text


def _cells(row: Mapping[str, Any]) -> list[str]:
    first = row.get("first_incident")
    checked = row.get("kinds_checked")
    return [
        str(row["name"]),
        str(row["run_id"]),
        str(row.get("run_state") or "?"),
        # A count the files cannot settle: the ranks seen, and "+" (a note says why).
        str(row["rank_count"]) if row.get("rank_count") else f"{len(row['ranks'])}+" if row.get("ranks") else "?",
        "?" if row.get("last_step") is None else str(row["last_step"]),
        _incidents_text(row),
        (f"{first['kind']} since step {first['step']}, reportable at step {first.get('reportable_step')}"
         if first and first.get("since_start") else f"{first['kind']} at step {first['step']}" if first
         else ("-" if row.get("incidents") is not None else "?")),
        f"{checked['checked']} of {checked['of']}" if checked else "?",
        str(row.get("started") or "?").replace("T", " ").rstrip("Z"),
        _end_text(row.get("end")),
    ]


def _end_text(end: Any) -> str:
    """`closed`, `closed, raised` (closed by an exception), `not closed` (running, killed or
    never closed: the files cannot tell which), `capture stopped (rank N: reason, ...)` when a rank's
    file has a stop notice beside it (followed by `; not closed` when another rank is neither), or
    `-` for a store's run (see its state)."""
    if not isinstance(end, Mapping):
        return "-"
    if end.get("state") == "closed":
        return "closed, raised" if end.get("raised_ranks") else "closed"
    stopped = end.get("capture_stopped") if isinstance(end.get("capture_stopped"), Mapping) else {}
    if stopped:
        said = ", ".join(f"rank {rank}: {(why or {}).get('reason') or 'unknown'}" for rank, why in stopped.items())
        others = set(end.get("not_closed_ranks") or ()) - {int(rank) for rank in stopped if str(rank).isdigit()}
        return f"capture stopped ({said})" + ("; not closed" if others or end.get("ranks_not_counted") else "")
    return "not closed"


def listing_text(rows: list[Mapping[str, Any]], source: str | Path, project: str | None = None) -> str:
    if not rows:
        return f"no runs at {source}" + (f" in project {project!r}" if project is not None else "")
    header = ["name", "run ID", "state", "ranks", "last step", "incidents", "first incident", "kinds checked", "started (UTC)",
              "end"]
    lines: list[str] = []
    notes: list[str] = []
    projects: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        projects.setdefault(row["project"], []).append(row)
    for name, found in projects.items():
        table = [header] + [_cells(row) for row in found]
        widths = [max(len(line[column]) for line in table) for column in range(len(header))]
        lines.append(f"project {name} ({len(found)} run{'s' if len(found) != 1 else ''})")
        lines += ["  " + "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table]
        for row in found:
            evidence = row.get("evidence") or {}
            if evidence.get("detail"):
                notes.append(f"{row['run_id']}: {evidence['detail']}")
                if evidence.get("capture_stopped"):
                    from .evidence import capture_stopped_words

                    notes.append(f"{row['run_id']}: {capture_stopped_words(evidence['capture_stopped'])}")
            elif evidence.get("state") == "ranks_unknown":
                from .evidence import capture_stopped_words, judged_to_stop_words

                stopped = capture_stopped_words(evidence.get("capture_stopped") or {})
                judged_said = judged_to_stop_words(evidence.get("judged_to_stop"))
                notes.append(f"{row['run_id']}: {evidence.get('unknown_ranks')} of its ranks have no current report "
                             f"({evidence.get('judged_ranks')} judged)" + (f"; {stopped}" if stopped else "")
                             + (f"; {judged_said}" if judged_said else ""))
            if isinstance(row.get("refused"), Mapping) and evidence.get("state") != "refused":
                notes.append(f"{row['run_id']}: {refused_detail(row['refused'])}")
            if isinstance(row.get("other_form"), dict):
                notes.append(f"{row['run_id']}: {row['other_form']['detail']}")
            if isinstance(row.get("status_clock"), dict):
                notes.append(f"{row['run_id']}: {row['status_clock']['detail']}")
            if row.get("also_in_store"):
                notes.append(f"{row['run_id']}: also in the store at {row['also_in_store']}; listed once, from its local "
                             "files, which hold every record")
            if isinstance(row.get("freshness"), Mapping):
                notes.append(f"{row['run_id']}: {freshness_text(row['freshness'])}")
            if row.get("replica_not_raised"):
                notes.append(f"{row['run_id']}: replica_drift not checked: {row['replica_not_raised']}")
            if isinstance(row.get("below_precision"), Mapping):
                notes.append(f"{row['run_id']}: {_below_precision_text(row['below_precision'])}")
            if row.get("activation_not_checked") and not row.get("activation_not_raised"):
                notes.append(f"{row['run_id']}: replica_activation_mismatch not checked: {row['activation_not_checked']}")
            if row.get("activation_not_raised"):
                notes.append(f"{row['run_id']}: replica_activation_mismatch not checked: {row['activation_not_raised']}")
            if row.get("rank_count_not_known"):
                notes.append(f"{row['run_id']}: ranks not counted: {row['rank_count_not_known']}")
            if isinstance(row.get("dropped_rows"), Mapping):
                notes.append(f"{row['run_id']}: {_dropped_text(row['dropped_rows'])}")
            if isinstance(row.get("refused_batches"), Mapping):
                notes.append(f"{row['run_id']}: {_refused_text(row['refused_batches'])}")
            if isinstance(row.get("rows_not_newer"), Mapping):
                notes.append(f"{row['run_id']}: {_not_newer_text(row['rows_not_newer'])}")
            if not row["has_manifest"]:
                notes.append(f"{row['run_id']}: no run manifest (recorded before there was one, or by a sink with no "
                             f"file), so it is listed under {_manifest.DEFAULT_PROJECT!r} with its run ID as its name")
    return "\n".join(lines + notes)
