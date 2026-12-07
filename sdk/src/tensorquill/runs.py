"""List the runs in a folder of local files or in a server's store, by project.

    python -m tensorquill runs <folder or store> [--project P] [--json]

    import tensorquill
    tensorquill.list_runs("tensorquill-out", project="granite")

One row a run: its name, run ID, run state, how many ranks, last step, incidents by class, the
first incident, how many kinds were checked, and its start time. For a run of several ranks
the row is the whole run's, by the all-ranks view's rules: the incidents of every rank whose
report or evidence file is current, and a kind counted as checked only when every such rank
checked it. A rank without one is unknown (the run state says so), never clean. A run is
found by its files:

- local files, as `tensorquill.init` writes them: `<run_id>.rank<N>.jsonl`, with the manifest
  `<run_id>.run.json` beside them and, once `python -m tensorquill <file>` has run, the
  evidence file `<file>.evidence.json` (or `<file>.evidence.compact.json`, which `--compact`
  writes; when both are there, the one written later is read, and the full one on a tie);
- a server's store: `runs/<run_id>/` with `run.json`, `watchdog.json` and a `rank=<n>` folder
  for each rank. `<folder or store>` is the folder that holds `runs/`, or `runs/` itself.

A run kept both as local files and in a store under one folder is one row, read from its local
files, and the row says where its store copy is (`also_in_store`). A rank whose records are in
several files (a restart that wrote a file of a name of its own) keeps them all: every record of
those files is read, as `compare` reads them, so its attempts are in contract 1's order (each
file's own order first, then `ts`, then number; never path order) and its last step and `end`
cell are the newest attempt's; its files are named, and it is not judged by the listing (an
evidence file is of one file).
A store run with no judged rank lists its incidents as not known (`?`), never as none.

The listing reads the manifest and the small evidence or report files only. It never opens a
Parquet part and never runs a detector, so a local run whose evidence file was never written
is listed with its state unknown and a note saying how to write it. A local run of several
ranks reads each rank's evidence file. Of a `.jsonl` file it
reads the first line and the last megabyte, every whole line of it (for the run ID, the start
time, the last step, and the ranks and attempts they name: about 8 ms a file at the rate below),
except the files of a rank whose records are in several files, which are read whole, line by line (lane X5, CLI-13, Nov 19, 2026: from their first and last records
alone, an attempt seen only in the middle of a file was not seen, and the order across the
files could be wrong). That costs a JSON parse of every line, about 120 MB a second on a
recorded capture here, and only for such a rank; what is kept is each attempt's first record in
each file and its steps, never the records. A file whose last megabyte shows a rank in more
than one attempt is read whole the same way, for that rank's last step (XC4, lane
Y3, Nov 20, 2026: a late row of an attempt that a later one replaced was taken as the last step).
The part of a file larger than a megabyte before its last megabyte is scanned for the attempts
its lines name, from each line's start and without parsing it (`_attempts_in_file`): when an
attempt newer than the last megabyte's is there, the file is read whole the same way (L21, lane
Z5, Nov 20, 2026: an attempt seen only in the middle of such a file was not seen, and a late row of
the attempt it replaced was taken as the last step). That scan reads every byte of each such file
at each listing, about 1.5 GB a second on the recorded captures here from the page cache, and as
slowly as a full parse for some files (the notes above `_RECORD_HEAD`);
within one process a file that only grew is scanned from where the last scan stopped.

A store's run whose server dropped rows (`dropped_rows` and `dropped_row_keys` on a rank's entry
of `watchdog.json`), for a null key or, since wave AA, for a `schema_version` it does not support
(`unsupported_schema_version`), has `dropped_rows` on its row, in all, by key and by rank, and
the printed listing a note. The count is an upper bound: a batch sent again after a lost
acknowledgement is counted again (L22, lane Z5). A run that dropped none has no such key.
Batches the server refused whole, because a key column was missing or of another type
(`refused_batches` and `refused_batch_keys` on a rank's entry, RS10, wave AA), are not dropped
rows: they are `refused_batches` on the row, in all, by column and by rank, with a note of their
own, and are never added to the rows dropped (lane AB5, Nov 20, 2026). A run that refused none
has no such key.
Rows the server received and did not store because their step was not above the highest step
it had kept for their attempt (`rows_not_newer`, and beside it `late_steps_confirmed`, on a rank's
entry, L30, WAVE_AE_CONTRACT.md, section 6) are `rows_not_newer` on the row, in all and by rank,
with the page's sentence as its note and in the listing: a row sent again is counted again, so it
is not a number of steps lost, and the confirmed late steps are a lower bound. Never added to the
rows dropped. A run with neither key has no such key.

A records file of which a rank holds more than one run ID (two jobs that wrote one file) is not
one run's: its run's row has `evidence.state` `several_run_ids`, with the IDs and the files, no
run state, last step or incident, and an evidence file beside it is not read (WAVE_AE_CONTRACT.md,
section 5). The run ID of every line is read for it by what the listing reads anyway: the last
megabyte, parsed, and the scan of the part before it, whose keys are each line's run ID and attempt.

A local run of which a file holds a record whose identity is not valid (`identity.check`: a step past Int64, a
negative step, a rank that is not an integer...), which `compare` and `python -m tensorquill` refuse, is listed and
never left out: its row is built as before (its last step as written) and has `refused` (the file and the refusal's
text, `evidence.records_refusal`, the words `compare` refuses it with, cut to `REFUSED_REASON_CHARS`), and where no
evidence file was read, `evidence.state` `refused` with that text instead of advice to write one (the block's other
keys kept). Only the records the listing reads are checked: a file's first line, its last megabyte and a last line with
no newline. When one is not valid, the files are taken in the order `compare` reads them (by rank number) and the file
is read whole for the reason, a line at a time and stopping at the first such record, once in a process while the file
stays the same. A record that is not valid in the middle of a file larger than a megabyte is not seen by the listing:
the row reads as if that record were valid, and `compare` still refuses the run.

A rank that two processes wrote at once (the second found the first's file locked and wrote
`<run_id>.rank<N>.<pid>.jsonl` beside it, `sink.JsonlSink`) is not one rank's records either: its
run's row has `evidence.state` `several_writers`, with each such rank's files, no run state, last
step or incident, and no evidence file beside them is read. The second file is never read as a
restart of the rank (`more_files`), which would have kept one process's attempt and hidden the
other's. Its name is read from the right, the pid in ASCII digits, so `x.rank0.bak.jsonl` is not a
writer's; a copy named `x.rank0.<digits>.jsonl` cannot be told from one by its name.

How many ranks: a file named `<run_id>.rank<N>.jsonl` holds the ranks its lines name. Every
line of it is read for that: the last megabyte parsed, and the part before it scanned for each
line's rank and attempt (`_attempts_in_file`, which runs anyway for L21), so a file over a
megabyte with no manifest is counted, not listed as "1+" (lane AA5, Nov 20, 2026; it was counted
from the manifest's `world_size` alone). Holding rank N alone, it is rank N's file; holding
others too (XC5), it is a file of several ranks, all of them named, so the count is still
settled, and its evidence file is one rank's of several. Only when the scan cannot read every
line (the file cut or unreadable while it is read) is the count the manifest's `world_size`,
and with none not known (`rank_count` None, with why), never a definite count that may be
wrong. A line torn by a killed writer with the next record written onto it is skipped by the
readers and read here by its start: when that start names a rank no whole line of the file
names, that rank is counted here and not by `compare` (the scan's one difference from a full
parse, which for the attempts could only add a needless whole read). A rank named only in the
part before the last megabyte has no last step in the row. A file with a name of its own may hold several ranks, and only reading
it whole would name them all, so its ranks are counted from its name, its first and last
records and the manifest's `world_size`: when the world size equals the ranks seen, that is the
count; otherwise `rank_count` is None (printed as the ranks seen and "+") and
`rank_count_not_known` says why. When every file holds its rank alone and the manifest's
`world_size` is above the files, the ranks without a file are counted and unknown, never
clean, as a store's ranks its status expects. A `world_size` above `MAX_EXPECTED_RANKS` is not
made into a list (XC6): the ranks without a file are a count, the row is unknown for them, and
`rank_count` is None, with why. The evidence file beside a file of several
ranks (its ends name two, or, for a lone file, the manifest's `world_size` is above 1) is one
rank's and does not say which, so it is given to no rank: its incidents are listed with no
rank, its ranks are unknown (the row is `ranks_unknown`), and what was checked is not counted
for them. When such a file is the run's only file and its evidence names the rank it judged
(`rank`, with `ranks_in_source` when that rank was picked out of the file: lane Z2), the row's
evidence cell names that rank and the ranks the file held (lane AA5, Nov 20, 2026); in a run of
several files the evidence of such a file is still given to no rank. The last step of such a
file is its furthest rank's, each rank's read from its last line in the last megabyte.
`compare` reads every rank of it.

A run without a manifest (every run recorded before the manifest existed) is listed under
`uncategorized` with its run ID as its name.

Steps newer than the last judgment (CLI-10, lane AD5, Nov 21, 2026): a local row whose evidence
files do not cover the newest step its records reach has `freshness`, `{"current": false,
"judged_to_step", "records_to_step", "why"}`, and the printed listing a note `as of step J;
records reach step R` (in words where a step is not known). `why` is `records_newer` (the row
keeps its evidence's state and incidents beside the block, as before), `nothing_judged` (the
evidence judged no step: no result is carried over and the state is unknown) or
`thresholds_changed` (the same, for a reader that gives thresholds; the listing gives none, so
it never says this). A file the command line writes does not name the step it judged, so its
`judged_to_step` is null and its judgment is dated by the file's time, as `older_than_records`
always was; a watcher's evidence taken from a server's report names it. A row whose evidence
covers the newest step has no such key, and is as before. A store's row has none: a rank whose
report stops before its newest stored part is already unknown there, with nothing carried over.

`compare` (`compare.py`) finds runs by ID or name through `find_run` here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import manifest as _manifest
from .jsontext import loads as _json_loads
from .identity import MalformedRecordError, is_scalar_record, plainly_valid
from .identity import check as check_identity
from .sink import (
    GZIP_SUFFIX,
    RECORDS_SUFFIX,
    beside_records,
    is_gzip_records,
    is_records_path,
    other_form,
    read_end_marker,
    read_members,
    records_file_parts,
    records_lines,
    records_stem,
    writers_of,
)

# This module's code is divided into the modules below (Dec 6, 2026), each of which imports only modules listed
# before it, and never this one: `runs_scan` (a records file read at its ends and scanned between), `runs_ranks` (a
# local run's ranks), `runs_find` (finding runs, and one run by ID or name for `compare`), `runs_freshness` and
# `runs_not_stored` (what a row says beside its result), `runs_rows` (one row a run) and `runs_listing` (`list_runs`
# and the printed listing). This module keeps the docstring, which `tensorquill runs --help` prints, and the command
# line, and gives every name of those modules as it gave them when it held them. A test that replaces a name
# replaces it in the module whose code reads it.
from .runs_scan import (  # noqa: F401
    _TAIL_BYTES,
    _HEAD_BYTES,
    _first_record,
    _tail,
    _member_starts,
    _gzip_tail_from,
    _tail_from,
    _tail_parts,
    _JSON_STRING,
    _SPACE,
    _RECORD_HEAD,
    _SCAN_BLOCK,
    _CHECK_BYTES,
    _SCANNED,
    _SCANNED_MOST,
    _SKIPS_MOST,
    _decode_head,
    _scan_block,
    _scan_lines,
    _scan_gzip,
    _scan_file,
    _tail_lines,
    _last_of,
    _last_record,
    _record_of,
    _record_rank,
)
from .runs_ranks import (  # noqa: F401
    _attempts_in_file,
    _hidden_attempts,
    _attempts_by_rank,
    _steps_by_rank,
    _file_lines,
    _rank_across_files,
    _run_ids_by_rank,
    _several_run_ids,
    _run_ids_text,
    _local_ranks,
    _identity_valid,
    _REFUSALS,
    _REFUSALS_MOST,
    REFUSED_REASON_CHARS,
    _refusal,
    _refused,
    _rank_list,
    _named_rank,
)
from .runs_find import (  # noqa: F401
    DEFAULT_SOURCE,
    RunLookupError,
    AmbiguousRunName,
    _rank_of_file,
    _is_run_folder,
    _store_runs,
    _local_runs,
    _once,
    discover_runs,
    records_folder_runs,
    find_run,
    files_holding_run,
)
from .runs_freshness import (  # noqa: F401
    FRESHNESS_WHY,
    _judged_to_step,
    _judged_nothing,
    freshness,
    _with_freshness,
    freshness_text,
)
from .runs_not_stored import (  # noqa: F401
    DROPPED_ROWS_NOTE,
    UNSUPPORTED_VERSION_KEY,
    DROPPED_ROWS_NOTE_WITH_VERSIONS,
    _count,
    dropped_rows,
    REFUSED_BATCHES_NOTE,
    refused_batches,
    rows_not_newer_note,
    rows_not_newer,
    _not_newer_text,
    _refused_text,
    _dropped_text,
)
from .runs_rows import (  # noqa: F401
    _by_class,
    _first,
    _below_precision,
    _kinds_checked,
    _iso,
    refused_detail,
    _with_refused,
    _holds,
    _local_row,
    _local_row_of,
    _several_run_ids_row,
    _several_writers_row,
    _file_step,
    _local_shared_file_row,
    EVIDENCE_ENDINGS,
    _evidence_path,
    _read_evidence_file,
    _local_all_ranks_row,
    _incident_cells,
    _all_ranks_cells,
    _status_clock_cell,
    _store_row,
    run_row,
    _local_end,
    _newest_end,
)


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


# --- The command line ---------------------------------------------------------------------


def _note_shadowed(verb: str) -> None:
    if Path(verb).exists():
        print(f"note: `{verb}` is read as the verb. To read the file or folder named {verb!r} here, "
              f"write ./{verb}", file=sys.stderr)


def main_runs(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="tensorquill runs", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", default=DEFAULT_SOURCE, type=Path,
                        help=f"a folder of local files or a server's store (default: {DEFAULT_SOURCE})")
    parser.add_argument("--project", help="list this project's runs only")
    parser.add_argument("--json", action="store_true", help="print the rows as JSON")
    args = parser.parse_args(argv)
    try:
        rows = list_runs(args.source, args.project)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(rows, indent=2) if args.json else listing_text(rows, args.source, args.project))


def main(verb: str, argv: list[str]) -> None:
    """`python -m tensorquill runs ...` and `python -m tensorquill compare ...`.

    The first argument decides, whatever is on disk: `runs` and `compare` are always the
    verbs, and a file or folder with one of those names is read as `./runs` or `./compare`.
    """
    _note_shadowed(verb)
    if verb == "runs":
        main_runs(argv)
    else:
        from . import compare

        compare.main(argv)
