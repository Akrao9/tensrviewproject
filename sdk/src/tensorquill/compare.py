"""Compare two or more runs: their setup, what was checked, and their incidents.

    python -m tensorquill compare A B [C ...] [--source FOLDER] [--project P] [-o compare.json]

    import tensorquill
    result = tensorquill.compare_runs("baseline", "after-the-fix", source="tensorquill-out")

Each run is given by its run ID or its name, looked up at `--source` (a folder of local files
or a server's store, as `python -m tensorquill runs` lists it; default `tensorquill-out`), or
as a path: a `.jsonl` capture, a run folder of a store, or one rank's `evidence.json`. An
exact run ID wins; a name that fits several runs is refused with their IDs.

The result has four parts, in this order, and the printed summary keeps the order:

1. `setup`: what differs between the run manifests: project, group, world size, the SDK and
   PyTorch versions, each `config` key that differs, and each of the run's numerical settings
   that differs (`numerical_settings.<what was read>`, as `init` found them on rank 0, from the manifest; a run
   whose manifest is older than them is `numerical_settings_not_recorded`, never compared). A run
   started again is compared by its latest start, and `numerical_settings_starts_differ` names a
   run whose own starts differ in them. `init`'s `pinned_flush` switch differs as `pinned_flush`
   between runs that recorded it; a run whose manifest is older is `pinned_flush_not_recorded`.
   Within a run read from local files, `numerical_settings_ranks` sets each rank above 0's
   settings (its `<run_id>.rank<N>.settings.json`) against rank 0's.
2. `checked`: the runs' `kind_checks` side by side. A kind checked in one run and not
   configured, unavailable or not yet with enough history in another is listed here, before
   any incident, so "no incident" in one run is never set against "not looked for" in another.
3. `incidents`: by kind and what the incident names (the layer and router, the parameters,
   the modules; for the run's own incidents, such as a stall or a stuck collective, how it
   stopped or which collective, with each run's ranks in `where`), with the runs that show it
   and each run's first step. For a run that does not show it, the entry says whether that
   run looked.
4. `divergence`: where two runs part (`where_runs_part`, which calls `divergence.first_divergence`).

Every rank of each run is read, unless `rank=` names one rank to read of every run. A run of
several ranks is compared as a whole, by the all-ranks view's rules: its incidents are every
judged rank's, grouped across ranks (an entry's `ranks` names the ranks that show it), and a
kind is `checked` for the run only when every judged rank checked it with enough history. A
run in a server's store is read through the all-ranks view (`all_ranks_evidence`: each rank's
`incidents.json` and the status; no part is opened); a rank whose report is not current is
unknown there, and the command line judges it from its parts, as for one rank, when they can
be read. When they cannot (no `pyarrow`, a torn part), the rank stays unknown with why
(`read_from.unknown_why`), for one rank read alone too: the comparison is still made, and
never counts that rank as clean. Local files are judged here by the Python detectors with the default thresholds,
each rank on its own, and put together by the same rules (`combine_rank_evidence`). A local
run's ranks are the ranks its records hold, its files are named for and its manifest's
`world_size` counts: one of them that no file holds a record of is unknown, with why, as a
store's rank its status expects that stored nothing. Ranks
that are not judged are named (`other_ranks_not_compared`, `read_from.unknown_ranks`), never
counted as clean. A run of one rank is read as before.

Part 4 compares rank r of one run with rank r of the other, for each rank, and gives the
earliest divergence with its rank. Runs whose ranks differ are not compared there
(`ranks_differ`); nothing is ever made across ranks. A rank whose step records cannot be read
is named (`ranks_not_read`) and the other ranks are still compared.

A run's `last_step` is where it stands after any resume: the highest step of the records the
detectors judge (`evidence.resolve_attempts`), not of every attempt. A rank whose records are
in several local files is read from all of them, the attempts resolved across them.

A run in a server's store whose server dropped rows (`dropped_rows` and `dropped_row_keys` on a
rank's entry of `watchdog.json`), for a null key or a `schema_version` it does not support, has
`dropped_rows` on its entry in `runs` (`runs.dropped_rows`: in all, by key and by rank; with
`rank`, that rank's alone) and a line under it in the summary. The count is an upper bound: a
batch sent again after a lost acknowledgement is counted again (L22, lane AA5, Nov 20, 2026).
Batches the server refused whole, because a key column was missing or of another type
(`refused_batches` and `refused_batch_keys`), are `refused_batches` beside it, in the same
shape counted in batches (`runs.refused_batches`), with a line of their own; the two are
never added together (lane AB5). Both are read from `watchdog.json` on every store path: from
the server's reports alone, and where a rank's parts are judged here. A run that dropped and
refused none, and every local run, has neither key, and its result is as before.
Rows the server received and did not store because their step was not above one it had kept
for their attempt (`rows_not_newer` and `late_steps_confirmed` on a rank's entry, L30,
WAVE_AE_CONTRACT.md, section 6) are `rows_not_newer` beside them (`runs.rows_not_newer`), with the
page's sentence as their note and line; never added to the rows dropped, and absent when the
status has neither key. A run named by an ID that is not found, which a file there holds among
the records of several runs, is refused with that file and its IDs (section 5).

`compare_runs` returns the result and writes nothing. The command line writes `compare.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping

from . import manifest as _manifest
from . import runs as _runs
from .jsontext import loads as _json_loads
from .identity import MalformedRecordError
from .sink import is_records_path, read_records

COMPARE_VIEW = "compare"
COMPARE_VIEW_VERSION = 1
DEFAULT_OUTPUT = "compare.json"
SETUP_FIELDS = ("project", "group", "world_size", "sdk_version", "torch_version")
_WHERE_NAMES = 8  # the most names of one list an incident's `where` carries


def _labels(count: int) -> list[str]:
    return [chr(ord("A") + i) if i < 26 else f"R{i + 1}" for i in range(count)]


# --- Opening a run --------------------------------------------------------------------------


def _is_step(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_local(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Every record of a `.jsonl` file, and whether a line that is not whole was left out."""
    from .evidence import _load_counted, _Tail

    # A record that is not valid refuses the input (WAVE_AF_CONTRACT.md, section 1): it raises here.
    records, left_out = _load_counted(path, None)
    if not left_out:
        return records, False
    # A line the job is still writing, or one torn by a killed process: the whole lines are read, as
    # the watcher reads them, and the result says so.
    tail = _Tail(Path(path), None)
    tail.poll()
    return tail.records, True


def _rank_of(record: Mapping[str, Any]) -> int:
    return int(record.get("rank", 0))


def _record_key(record: Mapping[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, default=str)


def _not_read_yet(found: list[dict[str, Any]], seen: set[str]) -> list[dict[str, Any]]:
    """Of the records of one of a rank's several files, those not already read, whole and
    identical, from another of its files; `seen` then holds this file's too. A copy of a file
    (`x.rank0.bak.jsonl`) is read once, not as a second attempt: twice gave `repeated_steps`.
    A step written twice within one file is kept, as one file is read (lane V4, CLI-13)."""
    new = [record for record in found if _record_key(record) not in seen]
    seen.update(_record_key(record) for record in found)
    return new


def _last_step(records: list[dict[str, Any]]) -> int | None:
    """The last step of one rank's records as the run stands: the highest step of the records
    `resolve_attempts` keeps, the same records the detectors judge. After a resume from an
    earlier checkpoint, the steps the later attempt rolled back are not the run's (lane V4, E2:
    the highest step of every attempt was taken, and a run that ended at 199 read as 299)."""
    from .evidence import resolve_attempts

    steps = [r["step"] for r in resolve_attempts([r for r in records if _is_step(r.get("step"))])]
    return max(steps) if steps else None


def _across_files(per_file: list[list[dict[str, Any]]], names: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A rank's records from several files, with its attempts put in contract 1's order across
    files (each file's own order first, then `ts`, then number; never path order: lane W3), and
    what `read_from` says of that order: `attempt_order`, and `reason` and `files` when the files
    disagree, or `by_number` when attempt numbers decided."""
    from .evidence import attempt_order_report, in_attempt_order

    report = attempt_order_report(per_file, names)
    ordered = in_attempt_order([r for records in per_file for r in records], {k: v["order"] for k, v in report.items()})
    said: dict[str, Any] = {}
    for info in report.values():
        said = {"attempt_order": info["attempt_order"],
                **({"attempt_order_reason": info["reason"], "attempt_order_files": names} if "reason" in info else {}),
                **({"attempts_by_number": info["by_number"]} if "by_number" in info else {})}
        if info["attempt_order"] == "numeric":
            break
    return ordered, said


def _world_size(manifest: Mapping[str, Any] | None) -> int:
    """The run manifest's `world_size`, or 0 when it does not say one that can be counted."""
    from .evidence import MAX_EXPECTED_RANKS

    world = (manifest or {}).get("world_size")
    return world if isinstance(world, int) and not isinstance(world, bool) and 0 < world <= MAX_EXPECTED_RANKS else 0


def _world_over_cap(manifest: Mapping[str, Any] | None) -> int:
    """The run manifest's `world_size` when it is above the ranks a reader lists
    (`MAX_EXPECTED_RANKS`), else 0. Such a run is never judged as the ranks it has files of
    (XC6, lane Y3): the others are counted, not listed, and are unknown."""
    from .evidence import MAX_EXPECTED_RANKS

    world = (manifest or {}).get("world_size")
    return world if isinstance(world, int) and not isinstance(world, bool) and world > MAX_EXPECTED_RANKS else 0


def _open_local(run: Mapping[str, Any], rank: int | None) -> dict[str, Any]:
    from .evidence import build_evidence, capture_stopped_in
    from .sink import read_end_marker

    files: Mapping[int, Path] = run.get("files") or {}
    # A rank two processes wrote at once (`runs.discover_runs`' `other_writers`): its files are not
    # one rank's records, so it is not compared, as the listing claims nothing for it.
    others = {n: paths for n, paths in (run.get("other_writers") or {}).items() if rank is None or n == rank}
    if others:
        number = min(others)
        names = [p.name for p in ([files[number]] if number in files else []) + list(others[number])]
        raise _runs.RunLookupError(
            f"run {run['run_id']}: rank {number} was written by two processes at once, each in a file of its own "
            f"({', '.join(names)}), so its records are not one rank's and are not compared. Give each process its "
            "own rank (start it under torchrun or srun, or set RANK and WORLD_SIZE) or its own run_id="
        )
    if not files:
        raise _runs.RunLookupError(f"run {run['run_id']} has a manifest and no records yet: nothing to compare")
    key = rank if rank is not None and rank in files else min(files)
    path = files[key]
    records, unfinished = _read_local(path)
    if rank is None and len(files) > 1:
        # Every rank's file is read, whether or not the lowest rank's holds a whole record yet:
        # a rank whose process has written none is unknown there, never a reason to compare
        # nothing while the other ranks have records.
        return _open_local_all_ranks(run, files, path, records, unfinished)
    # The rank's other files (`runs.discover_runs`' `more_files`): read with it, and the attempts
    # across them resolved as within one file (`build_evidence`, `_last_step`) (lane V4, CLI-13).
    extra = [Path(more) for more in ((run.get("more_files") or {}).get(key) or ())]
    own, torn = list(records), unfinished
    seen = {_record_key(record) for record in records} if extra else set()
    per_file = [list(records)]
    for more in extra:
        found, cut = _read_local(more)
        per_file.append(_not_read_yet(found, seen))
        torn = torn or cut
    order_said: dict[str, Any] = {}
    if extra:
        own, order_said = _across_files(per_file, [path.name, *(more.name for more in extra)])
    if not own:
        raise _runs.RunLookupError(f"run {run['run_id']} has no whole record in {path} yet: nothing to compare")
    held = sorted({_rank_of(r) for r in own})
    ranks = sorted(set(files) | set(held))
    # A rank the manifest's world size counts that no file holds is unknown, as a store's rank its
    # status expects that stored nothing: the run is read whole, never as the ranks it has.
    if rank is None and (len(ranks) > 1 or _world_over_cap(run.get("manifest"))
                         or any(n not in ranks for n in range(_world_size(run.get("manifest"))))):
        return _open_local_all_ranks(run, files, path, records, unfinished)
    # The rank asked for; a run with one rank is read on the rank it has, and says which.
    picked = rank if rank in held else held[0] if held and (rank is None or len(ranks) == 1) else None
    if picked is None:
        raise _runs.RunLookupError(f"run {run['run_id']} has no rank {rank} here: it has rank{'s' if len(ranks) != 1 else ''} "
                                   f"{', '.join(map(str, ranks))}")
    records = [r for r in own if _rank_of(r) == picked]
    # How the rank's file ended (`sink.read_end_marker`), as the single-file reader reads it: a stop notice beside it is
    # the rank's capture stopping (`evidence.capture_stopped_in`), in its run state and named in `read_from`.
    ended = read_end_marker(path)
    evidence = build_evidence(records, run_manifest=run.get("manifest") or {}, records_file=path)
    stop = capture_stopped_in(None, [picked], {picked: ended}).get(picked)
    every = [str(path), *map(str, extra)] if extra else None
    return {
        "evidence": evidence, "last_step": _last_step(records),
        "read_from": {"path": str(path), "kind": "local records", "rank": picked, "ranks": ranks,
                      **({"unknown_ranks": [picked], "capture_stopped": {str(picked): stop},
                          "unknown_why": {picked: _unknown_said({"capture_stopped": {str(picked): stop}}, picked)}}
                         if stop is not None else {}),
                      **({"paths": every} if every else {}), **order_said,
                      "judged_by": "the Python detectors, here, with the default thresholds",
                      **({"unfinished_lines_left_out": True} if torn else {})},
        "records": {"path": str(path), "rank": picked, **({"paths": every} if every else {})},
    }


def _all_ranks_run(combined: Mapping[str, Any]) -> dict[str, Any]:
    """The run-level evidence parts 2 and 3 read, from the all-ranks view or
    `combine_rank_evidence`: the view's keys, with `incidents` the grouped incidents (one for
    each group, whatever its ranks) and the run's own."""
    groups = [g for g in combined.get("incident_groups") or () if isinstance(g, Mapping) and isinstance(g.get("incident"), Mapping)]
    run_incidents = [i for i in combined.get("run_incidents") or () if isinstance(i, Mapping)]
    return {**combined, "incidents": [g["incident"] for g in groups] + run_incidents}


def _open_local_all_ranks(run: Mapping[str, Any], files: Mapping[int, Path], first: Path,
                          records: list[dict[str, Any]], unfinished: bool) -> dict[str, Any]:
    """Every rank of a run kept as local files: each rank judged here by `build_evidence`, as
    one rank's is, and the ranks put together by the all-ranks view's rules
    (`combine_rank_evidence`). The ranks are those the records hold, the files' names and the
    run manifest's `world_size`: a rank named by a file or counted by the world size that no
    file holds a record of is unknown, with why."""
    from .evidence import MAX_EXPECTED_RANKS, RUN_STATES, build_evidence, combine_rank_evidence
    from .sink import read_end_marker

    by_rank: dict[int, list[dict[str, Any]]] = {}
    paths: dict[int, str] = {}
    held_in: dict[str, set[int]] = {}
    unfinished_in: list[str] = [str(first)] if unfinished else []
    # A rank's other files (`more_files`): its records there are read with it (lane V4, CLI-13).
    more_of = {str(path): number for number, more in (run.get("more_files") or {}).items() for path in more}
    extra_read: dict[int, list[str]] = {}
    seen: dict[int, set[str]] = {}  # of a rank with other files: the records read so far, from the files before
    per_file: dict[int, dict[str, list[dict[str, Any]]]] = {}  # of a rank with other files: its records by file
    for path in [first, *(files[n] for n in sorted(files) if files[n] != first),
                 *(Path(p) for p in more_of if Path(p) not in files.values())]:
        found, torn = (records, unfinished) if path == first else _read_local(path)
        if torn and str(path) not in unfinished_in:
            unfinished_in.append(str(path))
        added: dict[int, set[str]] = {}
        for record in found:
            number = _rank_of(record)
            held_in.setdefault(str(path), set()).add(number)
            if paths.setdefault(number, str(path)) == str(path):  # a rank is read from the first file that holds it
                by_rank.setdefault(number, []).append(record)
            elif more_of.get(str(path)) == number:  # and from its other files, a record already read there once
                if _record_key(record) in seen.get(number, ()):
                    continue
                by_rank.setdefault(number, []).append(record)
                if str(path) not in extra_read.setdefault(number, []):
                    extra_read[number].append(str(path))
            else:
                continue
            if number in (run.get("more_files") or {}):
                added.setdefault(number, set()).add(_record_key(record))
                per_file.setdefault(number, {}).setdefault(str(path), []).append(record)
        for number, keys in added.items():
            seen.setdefault(number, set()).update(keys)
    if not by_rank:
        names = ", ".join(sorted({p.name for p in files.values()}))
        raise _runs.RunLookupError(f"run {run['run_id']} has no whole record in any of its files ({names}) yet: nothing to compare")
    unknown: dict[int, str] = {}
    for number in sorted(n for n in files if n not in by_rank):
        holds = sorted(held_in.get(str(files[number])) or ())
        # A file named for a rank whose records are another rank's says so, not that it is empty.
        unknown[number] = (f"its file {files[number].name} holds no record of rank {number}: its whole records are "
                           f"{_rank_text(holds)}'s" if holds else f"its file {files[number].name} holds no whole record yet")
    world = _world_size(run.get("manifest"))
    # A run given as the path of one file: its other ranks' files were not looked for.
    names = ", ".join(sorted({p.name for p in files.values()}))
    why = (f"the run manifest says world size {world}, and only {names} {'was' if len(files) == 1 else 'were'} given: "
           "this rank was not read" if run.get("files_given") else
           f"the run manifest says world size {world}, and no file holds a record of this rank")
    unknown.update((n, why) for n in range(world) if n not in by_rank and n not in unknown)
    orders_said: dict[int, dict[str, Any]] = {}
    for number, files_of in per_file.items():
        if len(files_of) > 1:
            by_rank[number], orders_said[number] = _across_files(list(files_of.values()), [Path(p).name for p in files_of])
    per_rank = {}
    for number, own in sorted(by_rank.items()):
        per_rank[number] = {**build_evidence(own, run_manifest=run.get("manifest") or {}), "last_step": _last_step(own),
                            # How the rank's file ended (`sink.read_end_marker`), as the single-file reader and `runs`
                            # read it: a stop notice beside it is the rank's capture stopping (`capture_stopped_in`).
                            "run_end": read_end_marker(Path(paths[number]))}
    # SDK-22: the ranks' replica observations are compared across ranks from every rank's records
    # as written (each rank's in its own order, a rank of several files in its attempts' order).
    combined = combine_rank_evidence(per_rank, unknown_ranks=unknown,
                                     replica_records=[r for n in sorted(by_rank) for r in by_rank[n]])
    last = combined.get("last_step")
    ranks = sorted(set(per_rank) | set(unknown))
    over = _world_over_cap(run.get("manifest"))
    beyond = max(over - len(ranks), 0)
    if beyond:
        # XC6: the ranks above the cap are counted and unknown, as a rank of `unknown` is: in no
        # value, and the run is not healthy for them.
        said = (f"the run manifest says world size {over:,}, more than the {MAX_EXPECTED_RANKS:,} ranks this reader "
                f"lists: {beyond:,} rank{'s' if beyond != 1 else ''} beside the {len(ranks)} read {'are' if beyond != 1 else 'is'}"
                " not judged")
        state = combined.get("run_state") or {}
        combined["run_state"] = {
            **state, "state": max((state.get("state") or "unknown", "unknown"), key=RUN_STATES.index),
            "reasons": [*(state.get("reasons") or ()), {"state": "unknown", "code": "ranks_not_counted",
                                                        "count": beyond, "detail": said}],
        }
    return {
        "evidence": _all_ranks_run(combined), "last_step": last.get("max") if isinstance(last, Mapping) else None,
        "read_from": {"path": str(first.parent if len(set(files.values())) > 1 else first), "kind": "local records",
                      "rank": None, "ranks": ranks, "all_ranks": True,
                      "judged_ranks": combined["judged_ranks"], "unknown_ranks": combined["unknown_ranks"],
                      **({"capture_stopped": dict(combined["capture_stopped"]),
                          **({"judged_to_stop": dict(combined["judged_to_stop"])} if combined.get("judged_to_stop") else {})} if combined.get("capture_stopped") else {}),
                      **({"unknown_why": {n: unknown.get(n) or _unknown_said(combined, n) for n in combined["unknown_ranks"]}}
                         if combined["unknown_ranks"] else {}),
                      **({"ranks_not_counted": beyond, "ranks_not_counted_why": said} if beyond else {}),
                      **({"attempt_orders": orders_said} if orders_said else {}),
                      "judged_by": "the Python detectors, here, with the default thresholds, on each rank; the ranks put "
                                   "together by the all-ranks view's rules",
                      **({"unfinished_lines_left_out": True, "unfinished_in": unfinished_in} if unfinished_in else {})},
        "records": {"path": str(first), "rank": None,
                    "ranks": {n: [paths[n], *extra_read[n]] if extra_read.get(n) else paths[n] for n in sorted(per_rank)}},
    }


def _open_store(run: Mapping[str, Any], rank: int | None, read_parts: bool) -> dict[str, Any]:
    from .evidence import (
        _discover_rank_folders, _ranks_without_folder, _report_evidence, applied_thresholds, build_evidence,
        load_records, read_server_report, read_status_once, read_watchdog,
    )

    folder = Path(run["path"])
    folders = _discover_rank_folders(folder)
    if not folders:
        raise _runs.RunLookupError(f"run {run['run_id']} at {folder} has no rank=<n> folder yet: nothing to compare")
    # Several ranks, as the all-ranks view counts them: the folders, and the ranks the server's
    # status expects that stored nothing (unknown, never clean).
    expected = _ranks_without_folder(folders, read_watchdog(folder / "watchdog.json")) if rank is None else {}
    if rank is None and len(folders) + len(expected) > 1:
        return _open_store_all_ranks(run, folder, folders, read_parts)
    picked = rank if rank in folders else min(folders) if rank is None or len(folders) == 1 else None
    if picked is None:
        raise _runs.RunLookupError(f"run {run['run_id']} has no rank {rank}: its store holds ranks "
                                   f"{', '.join(map(str, sorted(folders)))}")
    look = read_server_report(folders[picked])
    earlier = _earlier_attempt_reason(folder, folders, picked) if look["state"] == "current" else None
    if earlier is not None:
        # Its report is current, and the server's status shows the job started again on it: what
        # the report judged is an earlier attempt's, so the rank is unknown with why, as the
        # all-ranks view leaves it, and its parts (the same attempt's) are not judged again (L14).
        return _unread_store_rank(run, folder, folders, picked, earlier)
    if look["state"] == "current":
        # One look: a status whose time disagrees with this reader's clock is watched a moment (`read_status_once`).
        evidence = _report_evidence(folders[picked], look, read_status_once(folder / "watchdog.json"))
        last = look["report"].get("last_step")
        judged = "the server's report (incidents.json), with the thresholds the server applied; no part was read"
    elif not read_parts:
        raise _runs.RunLookupError(
            f"run {run['run_id']} rank {picked} has no current report from its server: it is {look['state']} "
            f"({look['reason']}). Nothing current to compare without reading its parts and judging them here, which "
            f"`python -m tensorquill compare` does")
    else:
        # The report cannot be used (see `read_server_report`), so the parts are read and judged
        # here, as the watcher does: with the thresholds the server applied, when a report says
        # them, so the incidents do not change with who judged them.
        applied = applied_thresholds(look["report"]) if isinstance(look.get("report"), Mapping) else {}
        try:
            records = load_records(folder, rank=picked, all_attempts=True)
        except MalformedRecordError:
            raise  # a record that is not valid refuses the input (WAVE_AF_CONTRACT.md, section 1)
        except (OSError, ValueError, ImportError) as error:  # ImportError: the parts need pyarrow
            return _unread_store_rank(run, folder, folders, picked,
                                      f"{look['state']}: {look['reason']}; its parts could not be read here ({error})")
        if not records:  # nothing to judge: unknown, never clean (lane V4, CLI-08)
            return _unread_store_rank(run, folder, folders, picked,
                                      f"{look['state']}: {look['reason']}; its parts hold no record")
        looked = read_status_once(folder / "watchdog.json")
        evidence = build_evidence(records, watchdog=looked if looked is not None else folder / "watchdog.json",
                                  run_manifest=run.get("manifest") or {}, **applied)
        last = _last_step(records)
        judged = ("the Python detectors, here, on the stored parts, with "
                  + ("the thresholds the server's last report applied" if applied else "the default thresholds")
                  + f": the server's report is {look['state']} ({look['reason']})")
    # A rank whose capture stopped (`evidence.capture_stopped_in`): judged on the steps it stored, unknown since.
    stop = _store_rank_stop(folder, picked)
    return {
        "evidence": evidence, "last_step": last if _is_step(last) else None,
        "read_from": {"path": str(folder), "kind": "server store", "rank": picked, "ranks": sorted(folders),
                      **({"unknown_ranks": [picked], "capture_stopped": {str(picked): stop},
                          "unknown_why": {picked: _unknown_said({"capture_stopped": {str(picked): stop}}, picked)}}
                         if stop is not None else {}),
                      "judged_by": judged},
        "records": {"path": str(folder), "rank": picked},
    }


def _unknown_said(combined: Mapping[str, Any], rank: int) -> str:
    """Why an unknown rank of a run put together by `combine_rank_evidence` is unknown, when nothing else said: its
    capture's stop (`evidence.capture_stopped_words`), or that the all-ranks rules left it out."""
    from .evidence import CAPTURE_STOPPED_LOOK, capture_stopped_words

    stop = (combined.get("capture_stopped") or {}).get(str(rank))
    if isinstance(stop, Mapping):
        return f"{CAPTURE_STOPPED_LOOK}: {capture_stopped_words({rank: stop})}"
    return "not judged: the all-ranks rules left it out, and gave no reason"


def _store_rank_stop(folder: Path, rank: int) -> dict[str, Any] | None:
    """The stop of one rank of a store whose capture stopped, as the server's status says it
    (`evidence.capture_stopped_in`), else None."""
    from .evidence import capture_stopped_in, read_watchdog

    return capture_stopped_in(read_watchdog(folder / "watchdog.json"), [rank]).get(rank)


def _earlier_attempt_reason(folder: Path, folders: Mapping[int, Path], rank: int) -> str | None:
    """`earlier_attempt: why` when the server's status shows that rank `rank`'s current report
    was judged by an earlier attempt (`evidence._not_current_by_status`, the all-ranks view's
    rule, L6), else None."""
    from .evidence import EARLIER_ATTEMPT, _not_current_by_status, _whole_attempt, read_server_report, read_watchdog

    status = read_watchdog(folder / "watchdog.json")
    if status is None or rank not in folders:
        return None
    look = read_server_report(folders[rank])
    if look["state"] != "current":
        return None
    found = _not_current_by_status(status, {rank: _whole_attempt((look.get("report") or {}).get("attempt"))})
    return f"{EARLIER_ATTEMPT}: {found[rank]}" if rank in found else None


def _unread_store_rank(run: Mapping[str, Any], folder: Path, folders: Mapping[int, Path], picked: int,
                       why: str) -> dict[str, Any]:
    """One rank of a store whose report is not current and whose parts cannot be read here (no
    `pyarrow`, a torn part): unknown, with why, as the all-ranks path leaves such a rank. Its
    evidence is the all-ranks rules' over no judged rank: no incident of its own, what was
    checked not stated, the run state unknown; the server's status still counts."""
    from .evidence import combine_rank_evidence, read_status_once

    combined = combine_rank_evidence({}, status=read_status_once(folder / "watchdog.json"), status_expected=True,
                                     unknown_ranks={picked: why})
    return {
        "evidence": _all_ranks_run(combined), "last_step": None,
        "read_from": {"path": str(folder), "kind": "server store", "rank": picked, "ranks": sorted(folders),
                      "judged_ranks": [], "unknown_ranks": [picked], "unknown_why": {picked: why},
                      **({"capture_stopped": dict(combined["capture_stopped"]),
                          **({"judged_to_stop": dict(combined["judged_to_stop"])} if combined.get("judged_to_stop") else {})} if combined.get("capture_stopped") else {}),
                      "judged_by": f"nothing: rank {picked} is not judged ({why})"},
        "records": {"path": str(folder), "rank": picked},
    }


def _open_store_all_ranks(run: Mapping[str, Any], folder: Path, folders: Mapping[int, Path],
                          read_parts: bool) -> dict[str, Any]:
    """Every rank of a run in a server's store: the all-ranks view (`all_ranks_evidence`),
    which reads each rank's report and the status and opens no part. A rank whose report is
    not current is in no value there. With `read_parts`, such a rank's parts are read and
    judged here, as for one rank, and the ranks are put together by the same rules
    (`combine_rank_evidence`); a rank whose parts cannot be read (no `pyarrow`, a torn part)
    stays unknown, with why."""
    from .evidence import (
        _report_evidence, all_ranks_evidence, applied_thresholds, build_evidence, combine_rank_evidence,
        load_records, read_server_report, read_status_once,
    )

    view = all_ranks_evidence(folder)
    reasons = {entry["rank"]: f"{entry['detection'].get('state')}: {entry['detection'].get('reason')}"
               for entry in view.get("ranks") or () if entry.get("rank") in view.get("unknown_ranks", ())}
    stale = [n for n in view.get("unknown_ranks") or () if n in folders]
    if not view.get("judged_ranks") and not (read_parts and stale):
        raise _runs.RunLookupError(
            f"run {run['run_id']} has no rank with a current report from its server ("
            + "; ".join(f"rank {n} {why}" for n, why in sorted(reasons.items())[:4])
            + "). Nothing current to compare without reading its parts and judging them here, which "
              "`python -m tensorquill compare` does")
    judged_here: list[int] = []
    not_read: dict[int, str] = {}  # ranks whose parts were tried here and give no record: part 4 does not read them again
    if read_parts and stale:
        # Read as the view above read it: a second wait is not made (`read_status_once` remembers what it saw).
        status = read_status_once(folder / "watchdog.json")
        per_rank: dict[int, dict[str, Any]] = {}
        memory: dict[int, Any] = {}
        unknown = {n: why for n, why in reasons.items() if n not in folders}
        for number in sorted(folders):
            look = read_server_report(folders[number])
            if look["state"] == "current":
                report = look["report"]
                per_rank[number] = {**_report_evidence(folders[number], look, status), "last_step": report.get("last_step")}
                memory[number] = report.get("memory")
                continue
            applied = applied_thresholds(look["report"]) if isinstance(look.get("report"), Mapping) else {}
            try:
                records = load_records(folder, rank=number, all_attempts=True)
            except MalformedRecordError:
                raise  # a record that is not valid refuses the input (WAVE_AF_CONTRACT.md, section 1)
            except (OSError, ValueError, ImportError) as error:  # ImportError: the parts need pyarrow
                unknown[number] = not_read[number] = (f"{look['state']}: {look['reason']}; its parts could not be read "
                                                      f"here ({error})")
                continue
            if not records:  # nothing to judge: unknown, never clean (lane V4, CLI-08)
                unknown[number] = not_read[number] = f"{look['state']}: {look['reason']}; its parts hold no record"
                continue
            per_rank[number] = {**build_evidence(records, watchdog=status if status is not None else folder / "watchdog.json",
                                                 run_manifest=run.get("manifest") or {}, **applied),
                                "last_step": _last_step(records)}
            judged_here.append(number)
        combined = combine_rank_evidence(per_rank, status=status, status_expected=True, unknown_ranks=unknown,
                                         memory=memory)
    else:
        combined, unknown = view, reasons
    last = combined.get("last_step")
    judged = ("the all-ranks view: each rank's report from its server (incidents.json), with the thresholds the "
              "server applied, and the server's status; no part was read")
    if judged_here:
        judged += (f", but for rank{'s' if len(judged_here) != 1 else ''} {', '.join(map(str, judged_here))}, whose "
                   "reports are not current: the Python detectors judged their stored parts here, with the thresholds "
                   "the server's last report applied")
    unknown_now = list(combined.get("unknown_ranks") or ())
    # A rank whose report is current and that the status shows was judged by an earlier attempt
    # is moved to the unknown ranks by `combine_rank_evidence`, which keeps no reason: it is the
    # view's (`earlier_attempt: why`), or the status's again (L14, lane Y3: it was null).
    for number in unknown_now:
        if not unknown.get(number):
            unknown[number] = (reasons.get(number) or _earlier_attempt_reason(folder, folders, number)
                               or _unknown_said(combined, number))
    return {
        "evidence": _all_ranks_run(combined), "last_step": last.get("max") if isinstance(last, Mapping) else None,
        "read_from": {"path": str(folder), "kind": "server store", "rank": None,
                      "ranks": sorted(set(folders) | set(unknown_now)), "all_ranks": True,
                      "judged_ranks": list(combined.get("judged_ranks") or ()), "unknown_ranks": unknown_now,
                      **({"capture_stopped": dict(combined["capture_stopped"]),
                          **({"judged_to_stop": dict(combined["judged_to_stop"])} if combined.get("judged_to_stop") else {})}
                         if isinstance(combined.get("capture_stopped"), Mapping) and combined["capture_stopped"] else {}),
                      **({"judged_here": judged_here} if judged_here else {}),
                      **({"unknown_why": {n: unknown.get(n) for n in unknown_now}} if unknown_now else {}),
                      "judged_by": judged},
        "records": {"path": str(folder), "rank": None, "ranks": {n: str(folder) for n in sorted(folders) if n not in not_read},
                    **({"not_read": not_read} if not_read else {})},
    }


def _open_evidence_file(path: Path, rank: int | None) -> dict[str, Any]:
    try:
        evidence = _json_loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise _runs.RunLookupError(f"{path} cannot be read as an evidence file ({error})") from None
    if isinstance(evidence, dict) and evidence.get("view") == "all_ranks" and isinstance(evidence.get("incident_groups"), list):
        if rank is not None:
            raise _runs.RunLookupError(f"{path} is an all-ranks view; to read rank {rank} alone, give the run folder")
        return _open_all_ranks_file(path, evidence)
    if not isinstance(evidence, dict) or "incidents" not in evidence:
        raise _runs.RunLookupError(f"{path} is not one rank's evidence or an all-ranks view")
    own = (evidence.get("detection") or {}).get("rank") if isinstance(evidence.get("detection"), Mapping) else None
    if rank is not None and _is_step(own) and own != rank:
        raise _runs.RunLookupError(f"{path} is rank {own}'s evidence, not rank {rank}'s")
    run_id = evidence.get("run_id")
    block = evidence.get("run") if isinstance(evidence.get("run"), Mapping) else None
    return {
        "run_id": run_id, "manifest": None,
        "block": {**_manifest.run_block(run_id, block), "run_id": run_id},
        "evidence": evidence, "last_step": None,
        "read_from": {"path": str(path), "kind": "evidence file", "rank": own if _is_step(own) else None, "ranks": None,
                      "judged_by": "whatever wrote the file" + (" (compact)" if isinstance(evidence.get("compact"), Mapping) else "")},
        "records": None,
    }


def _open_all_ranks_file(path: Path, view: Mapping[str, Any]) -> dict[str, Any]:
    """An all-ranks view as the watcher wrote it (`--rank all`): read as it stands."""
    run_id = view.get("run_id")
    block = view.get("run") if isinstance(view.get("run"), Mapping) else None
    last = view.get("last_step")
    ranks = sorted(e["rank"] for e in view.get("ranks") or () if isinstance(e, Mapping) and _is_step(e.get("rank")))
    return {
        "run_id": run_id, "manifest": None,
        "block": {**_manifest.run_block(run_id, block), "run_id": run_id},
        "evidence": _all_ranks_run(view),
        "last_step": last.get("max") if isinstance(last, Mapping) and _is_step(last.get("max")) else None,
        "read_from": {"path": str(path), "kind": "evidence file", "rank": None, "ranks": ranks, "all_ranks": True,
                      "judged_ranks": list(view.get("judged_ranks") or ()),
                      "unknown_ranks": list(view.get("unknown_ranks") or ()),
                      **({"capture_stopped": dict(view["capture_stopped"]),
                          **({"judged_to_stop": dict(view["judged_to_stop"])} if view.get("judged_to_stop") else {})}
                         if isinstance(view.get("capture_stopped"), Mapping) and view["capture_stopped"] else {}),
                      "judged_by": "whatever wrote the file (the all-ranks view)"},
        "records": None,
    }


def open_run(wanted: str | Path, source: str | Path | None = None, project: str | None = None,
             rank: int | None = None, *, paths: bool = True, read_parts: bool = True) -> dict[str, Any]:
    """One run, ready to compare: its manifest, one rank's evidence and where both were read.

    `wanted` is a run ID or name at `source`, or (with `paths`) a path. The lookup at `source`
    comes first, so an ID never changes meaning because a file of that name appears.
    `read_parts=False` refuses a run in a store whose report is not current, where the parts
    would otherwise be opened and judged here.
    """
    source = Path(source) if source is not None else Path(_runs.DEFAULT_SOURCE)
    run: dict[str, Any] | None = None
    lookup_error: Exception | None = None
    if isinstance(wanted, str):
        try:
            run = _runs.find_run(source, wanted, project)
        except FileNotFoundError as error:
            lookup_error = _runs.RunLookupError(str(error))
        except _runs.AmbiguousRunName:  # several runs of that name: never guessed around
            raise
        except _runs.RunLookupError as error:
            lookup_error = error
    if run is None:
        path = Path(wanted)
        if not paths or not path.exists():
            if lookup_error is not None:
                raise _held_among_several(source, wanted, lookup_error)
            raise _runs.RunLookupError(f"{path} does not exist")
        if path.is_file() and not is_records_path(path):
            return _open_evidence_file(path, rank)
        found = _runs.discover_runs(path)
        if len(found) != 1:
            raise _runs.RunLookupError(
                f"{path} holds {len(found)} runs; name one by its ID or name with source={str(path)!r}")
        run = found[0]
    opened = _open_local(run, rank) if run["source"] == "local" else _open_store(run, rank, read_parts)
    # With `rank`, the rank read: a run of one rank is read on the rank it has (`_open_store`).
    read = opened["read_from"].get("rank") if rank is not None else None
    dropped = _store_dropped(Path(run["path"]), read) if run["source"] != "local" else None
    refused = _store_refused(Path(run["path"]), read) if run["source"] != "local" else None
    not_newer = _store_not_newer(Path(run["path"]), read) if run["source"] != "local" else None
    return {"run_id": run["run_id"], "manifest": run.get("manifest"),
            "block": _manifest.run_block(run["run_id"], run.get("manifest")), **opened,
            **({"dropped_rows": dropped} if dropped is not None else {}),
            **({"refused_batches": refused} if refused is not None else {}),
            **({"rows_not_newer": not_newer} if not_newer is not None else {})}


def _held_among_several(source: Path, wanted: Any, error: Exception) -> Exception:
    """A run that was not found by its ID, and a file at `source` that holds that ID among the
    records of several runs: the error names the file and the IDs it holds (WAVE_AE_CONTRACT.md,
    section 5; the file's run is listed as `several_run_ids`). Otherwise `error` as it is."""
    if not isinstance(wanted, str) or isinstance(error, _runs.AmbiguousRunName):
        return error
    held = _runs.files_holding_run(source, wanted)
    if not held:
        return error
    said = "; ".join(f"{Path(item['path']).name} holds, for {_runs._rank_list(item['ranks'])}, the records of runs "
                     f"{_runs._run_ids_text(item['run_ids'])}" for item in held)
    return _runs.RunLookupError(
        f"{error}. {wanted!r} is in a file that holds more than one run's records: {said}. Its rows are not read as one "
        "run: give each run's records in a file of its own"
    )


def _store_dropped(folder: Path, rank: int | None) -> dict[str, Any] | None:
    """The rows a store run's server dropped, for a null key or an unsupported schema version
    (`runs.dropped_rows`, from its `watchdog.json`; L22, lane AA5, Nov 20, 2026): the whole
    run's, or with `rank` (the rank
    read) that rank's alone, in the same shape. None when none was dropped (of that rank), so such a run's result
    is as before. An upper bound: a batch sent again after a lost acknowledgement is counted
    again. Never raises."""
    from .evidence import read_watchdog

    try:
        dropped = _runs.dropped_rows(read_watchdog(folder / "watchdog.json"))
    except (OSError, ValueError):
        return None
    if dropped is None or rank is None:
        return dropped
    mine = [item for item in dropped["ranks"] if item.get("rank") == rank]
    if not mine:
        return None
    (item,) = mine
    # The note of the rank's own reasons: a rank that dropped rows for null keys alone is not
    # said to have dropped any for their schema version because another rank did.
    note = (_runs.DROPPED_ROWS_NOTE_WITH_VERSIONS if _runs.UNSUPPORTED_VERSION_KEY in (item.get("by_key") or {})
            else _runs.DROPPED_ROWS_NOTE)
    return {"rows": item["rows"], **({"by_key": item["by_key"]} if item.get("by_key") else {}), "ranks": mine,
            "upper_bound": True, "note": note}


def _store_refused(folder: Path, rank: int | None) -> dict[str, Any] | None:
    """The batches a store run's server refused whole (`runs.refused_batches`, from its
    `watchdog.json`; RS10, lane AB5, Nov 20, 2026): the whole run's, or with `rank` (the rank
    read) that rank's alone, in the same shape. None when none was refused (of that rank).
    Never added to `_store_dropped`. Never raises."""
    from .evidence import read_watchdog

    try:
        refused = _runs.refused_batches(read_watchdog(folder / "watchdog.json"))
    except (OSError, ValueError):
        return None
    if refused is None or rank is None:
        return refused
    mine = [item for item in refused["ranks"] if item.get("rank") == rank]
    if not mine:
        return None
    (item,) = mine
    return {"batches": item["batches"], **({"by_key": item["by_key"]} if item.get("by_key") else {}), "ranks": mine,
            "note": refused["note"]}


def _store_not_newer(folder: Path, rank: int | None) -> dict[str, Any] | None:
    """The rows a store run's server received and did not store because their step was not above
    one it had kept for their attempt (`runs.rows_not_newer`, from its `watchdog.json`; L30,
    WAVE_AE_CONTRACT.md, section 6): the whole run's, or with `rank` (the rank read) that rank's
    alone, in the same shape with the note of its own counts. None when there are none (of that
    rank), so such a run's result is as before. Never added to `_store_dropped`. Never raises."""
    from .evidence import read_watchdog

    try:
        found = _runs.rows_not_newer(read_watchdog(folder / "watchdog.json"))
    except (OSError, ValueError):
        return None
    if found is None or rank is None:
        return found
    mine = [item for item in found["ranks"] if item.get("rank") == rank]
    if not mine:
        return None
    (item,) = mine
    late = item.get("late_steps_confirmed", 0)
    return {"rows": item["rows"], **({"late_steps_confirmed": late} if late else {}), "ranks": mine,
            "includes_replays": True, "note": _runs.rows_not_newer_note(item["rows"], late)}


# --- Part 1: the setup ----------------------------------------------------------------------


def _differ(values: list[Any]) -> bool:
    return any(json.dumps(v, sort_keys=True, default=str) != json.dumps(values[0], sort_keys=True, default=str)
               for v in values[1:])


_SETTING_COMPARED = _manifest.SETTING_COMPARED  # what of an entry of `numerical_settings` is compared


def _starts_differ(block: Mapping[str, Any]) -> dict[str, Any] | None:
    """For a run started again whose starts' numerical settings differ (`earlier_starts`, see
    `manifest.merge_numerical_settings`): how many earlier starts are kept, how many were left out
    and whether one was not recorded, and the settings that differ among its starts. None for a
    run of one start or of starts with the same settings. Two runs are still compared by their
    latest start (`settings`)."""
    earlier = [e for e in block.get("earlier_starts") or () if isinstance(e, Mapping)]
    left_out = block.get("earlier_starts_left_out")
    left_out = left_out if isinstance(left_out, int) and not isinstance(left_out, bool) and left_out > 0 else 0
    if not earlier and not left_out:
        return None
    starts = [*earlier, block]
    names: list[str] = []
    for start in reversed(starts):  # the latest start's order first
        settings = start.get("settings")
        names += [str(n) for n in (settings if isinstance(settings, Mapping) else ()) if str(n) not in names]

    def entry(start: Mapping[str, Any], name: str) -> Any:
        settings = start.get("settings")
        found = settings.get(name) if isinstance(settings, Mapping) else None
        return ({k: found[k] for k in _SETTING_COMPARED if k in found} if isinstance(found, Mapping)
                else {"not_read": start.get("not_read")})

    return {
        "earlier_starts": len(earlier),
        **({"earlier_starts_left_out": left_out} if left_out else {}),
        **({"earlier_starts_not_recorded": True} if block.get("earlier_starts_not_recorded") else {}),
        "settings": [name for name in names if _differ([entry(start, name) for start in starts])],
    }


def _compare_numerical_settings(known: list[tuple[str, Mapping[str, Any]]],
                                differs: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """The runs' numerical settings (`manifest.numerical_settings`) set side by side: each setting
    that differs is added to `differs` as `numerical_settings.<name>`, with `not_read_in` for a run
    that could not read it (and its reason). Returns the names that are the same in every run that
    recorded them, and the runs whose manifest is older than the settings: those are said, never
    compared, so a setting not recorded is never taken for its default."""
    blocks = [(label, _manifest.numerical_settings(m)) for label, m in known]
    not_recorded = [label for label, block in blocks if not block["recorded"]]
    recorded = []
    for label, block in blocks:
        if block["recorded"]:
            settings = block.get("settings")
            whole = block.get("not_read") if isinstance(block.get("not_read"), str) else None
            recorded.append((label, settings if isinstance(settings, Mapping) else {}, whole))
    same: list[str] = []
    if len(recorded) < 2:
        return same, not_recorded
    names = list(dict.fromkeys(str(name) for _, settings, _ in recorded for name in settings))
    for name in names:
        entries = []
        for _, settings, whole in recorded:
            entry = settings.get(name)
            entries.append(entry if isinstance(entry, Mapping) else
                           {"not_read": whole or "the run manifest does not list this setting"})
        # What was read decides, not a warning given while reading it; a value cut to its first
        # characters also carries its length, so two cut alike and of other lengths differ.
        if not _differ([{key: entry[key] for key in _SETTING_COMPARED if key in entry} for entry in entries]):
            same.append(name)
            continue
        labelled = list(zip((label for label, _, _ in recorded), entries))
        unread = {label: str(entry.get("not_read")) for label, entry in labelled if "value" not in entry}
        cut = {label: entry["cut_from_length"] for label, entry in labelled if "cut_from_length" in entry}
        differs.append({
            "field": f"{_manifest.NUMERICAL_SETTINGS_KEY}.{name}",
            "values": {label: entry.get("value") for label, entry in labelled},
            **({"not_read_in": unread} if unread else {}),
            **({"cut_from_length": cut} if cut else {}),
        })
    return same, not_recorded


def _rank_files(run: Mapping[str, Any]) -> dict[int, Path]:
    """The records file of each rank a local run was read from (`records`), by rank."""
    records = run.get("records") if isinstance(run.get("records"), Mapping) else {}
    ranks = records.get("ranks")
    found: dict[int, Path] = {}
    if isinstance(ranks, Mapping):
        for number, where in ranks.items():
            first = where[0] if isinstance(where, (list, tuple)) and where else where
            if isinstance(number, int) and isinstance(first, (str, Path)):
                found[number] = Path(first)
    elif isinstance(records.get("rank"), int) and isinstance(records.get("path"), (str, Path)):
        found[records["rank"]] = Path(records["path"])
    return found


def _compare_rank_settings(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    """Within each run read from local files, each rank above 0's numerical settings (its
    `<run_id>.rank<N>.settings.json`, `manifest.write_rank_settings`) set against rank 0's (the
    manifest's), by the latest start of each: the ranks compared, the ones that differ with the
    settings that do, and the ranks whose file is not there (a run recorded before the file
    existed, or a write that failed). Only runs with a rank above 0 read and rank 0's settings
    recorded; a run in a server's store is not here, since the store never has the file. Rank N
    of one run is not set against rank N of another: the runs are compared by rank 0's."""
    found: dict[str, Any] = {}
    for label, run in zip(labels, opened):
        if (run.get("read_from") or {}).get("kind") != "local records":
            continue
        others = {n: p for n, p in _rank_files(run).items() if n > 0}
        zero = _manifest.numerical_settings(run.get("manifest"))
        if not others or not zero["recorded"]:
            continue
        compared: list[int] = []
        differ: list[dict[str, Any]] = []
        missing: list[int] = []
        # A run ID with a path in it, read from a record, would name a file outside the folder (as `find_manifest`).
        own = os.path.basename(str(run["run_id"])) == str(run["run_id"])
        for number, path in sorted(others.items()):
            document = (_manifest.read_rank_settings(_manifest.rank_settings_path(path, str(run["run_id"]), number))
                        if own else None)
            if document is None or document.get("run_id") != run["run_id"] or document.get("rank") != number:
                missing.append(number)
                continue
            compared.append(number)
            block = _manifest.numerical_settings(document)
            settings = [s if isinstance(s, Mapping) else {} for s in (zero.get("settings"), block.get("settings"))]
            names = list(dict.fromkeys(str(n) for one in settings for n in one))

            def entry(one: Mapping[str, Any], name: str, whole: Any) -> Any:
                got = one.get(name)
                return ({k: got[k] for k in _SETTING_COMPARED if k in got} if isinstance(got, Mapping)
                        else {"not_read": whole or "not listed"})

            wholes = (zero.get("not_read"), block.get("not_read"))
            names = [n for n in names if _differ([entry(one, n, w) for one, w in zip(settings, wholes)])]
            if names:
                differ.append({"rank": number, "settings": names})
        found[label] = {"compared_with_rank_0": compared, **({"differ": differ} if differ else {}),
                        **({"not_recorded": missing} if missing else {})}
    return found


def compare_setup(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    known = [(label, run["manifest"]) for label, run in zip(labels, opened) if isinstance(run.get("manifest"), Mapping)]
    differs: list[dict[str, Any]] = []
    same: list[str] = []
    if len(known) > 1:
        for field in SETUP_FIELDS:
            values = [m.get(field) for _, m in known]
            if _differ(values):
                differs.append({"field": field, "values": {label: value for (label, _), value in zip(known, values)}})
            else:
                same.append(field)
    # A config that was too large for the stream is not in the store's copy of the manifest
    # (`manifest.manifest_to_send`): not known, which is not the same as "no keys set".
    config_unknown = [label for label, m in known if m.get("config_left_out")]
    with_config = [(label, m) for label, m in known if label not in config_unknown]
    same_config: list[str] = []
    if len(with_config) > 1:
        configs = [m.get("config") if isinstance(m.get("config"), Mapping) else {} for _, m in with_config]
        keys = sorted({str(key) for config in configs for key in config})
        for key in keys:
            values = [config.get(key) for config in configs]
            missing = [label for (label, _), config in zip(with_config, configs) if key not in config]
            if missing or _differ(values):
                differs.append({
                    "field": f"config.{key}",
                    "values": {label: value for (label, _), value in zip(with_config, values)},
                    **({"not_set_in": missing} if missing else {}),
                })
        same_config = [key for key in keys if not any(d["field"] == f"config.{key}" for d in differs)]
    # `init`'s pinned-flush switch (lane AR-6): compared among the runs whose manifest records it; a
    # manifest older than it says so, and is never read as off.
    switches = [(label, _manifest.pinned_flush_of(m)) for label, m in known]
    with_switch = [(label, value) for label, value in switches if value is not None]
    switch_unknown = [label for label, value in switches if value is None] if with_switch else []
    if len(with_switch) > 1 and _differ([value for _, value in with_switch]):
        differs.append({"field": _manifest.PINNED_FLUSH_KEY, "values": dict(with_switch)})
    settings_same, settings_unknown = _compare_numerical_settings(known, differs)
    # A run whose own starts differ in them (a run started again): said, and compared by its latest start.
    starts_differ = {}
    for label, m in known:
        block = _manifest.numerical_settings(m)
        found = _starts_differ(block) if block["recorded"] else None
        if found is not None:
            starts_differ[label] = found
    by_rank = _compare_rank_settings(opened, labels)
    return {
        "differs": differs,
        "same": same,
        "config_keys_same": same_config,
        **({"config_not_known": config_unknown} if config_unknown else {}),
        **({"pinned_flush_not_recorded": switch_unknown} if switch_unknown else {}),
        "numerical_settings_same": settings_same,
        **({"numerical_settings_not_recorded": settings_unknown} if settings_unknown else {}),
        **({"numerical_settings_starts_differ": starts_differ} if starts_differ else {}),
        # Each rank above 0 against rank 0 within one run of local files (lane AR-6).
        **({"numerical_settings_ranks": by_rank} if by_rank else {}),
        # A run without a manifest says nothing of its setup; it is left out of the differences.
        "no_manifest": [label for label, run in zip(labels, opened) if not isinstance(run.get("manifest"), Mapping)],
    }


# --- Part 2: what was checked ---------------------------------------------------------------


def _check_of(evidence: Mapping[str, Any], kind: str) -> Mapping[str, Any] | None:
    checks = evidence.get("kind_checks")
    found = checks.get(kind) if isinstance(checks, Mapping) else None
    return found if isinstance(found, Mapping) else None


def _looked(evidence: Mapping[str, Any], kind: Any) -> str:
    """Whether one run's evidence looked for `kind`: `checked`, `not_enough_history` (checked,
    but its slowest rule has not had the records it needs), `not_configured`, `unavailable`,
    or `not_said` for evidence without `kind_checks` or a kind it does not list. For a run of
    several ranks read whole, also `history_not_stated`: checked on every judged rank, and
    some rank does not say whether it had the records it needs."""
    check = _check_of(evidence, kind) if isinstance(kind, str) else None
    if check is None:
        return "not_said"
    value = check.get("value")
    if value == "checked" and "judged_ranks" in evidence:
        # The whole run's (the all-ranks rule): `checked` on every judged rank, and its history
        # is enough only when every one of them says so. A rank that does not say is not read
        # as enough.
        from .evidence import kind_history

        return {"enough": "checked", "not_enough": "not_enough_history"}.get(kind_history(check), "history_not_stated")
    if value == "checked":
        return "checked" if check.get("enough_history", True) else "not_enough_history"
    return value if isinstance(value, str) else "not_said"


def compare_checked(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    from .evidence import INCIDENT_CLASSES

    kinds = list(INCIDENT_CLASSES)
    for run in opened:  # kinds a newer writer lists and this version does not know
        checks = run["evidence"].get("kind_checks")
        kinds += [kind for kind in (checks if isinstance(checks, Mapping) else ()) if kind not in kinds]
    not_said = [label for label, run in zip(labels, opened) if not isinstance(run["evidence"].get("kind_checks"), Mapping)]
    said = [(label, run) for label, run in zip(labels, opened) if label not in not_said]
    differs: list[dict[str, Any]] = []
    same = 0
    for kind in kinds:
        states = {label: _looked(run["evidence"], kind) for label, run in said}
        if len(set(states.values())) <= 1:
            same += 1
            continue
        entry: dict[str, Any] = {"kind": kind, "looked": states}
        for field in ("records", "records_needed"):
            values = {label: (_check_of(run["evidence"], kind) or {}).get(field) for label, run in said}
            if any(value is not None for value in values.values()):
                entry[field] = values
        needs = next((c["needs"] for _, run in said if (c := _check_of(run["evidence"], kind)) and c.get("needs")), None)
        if needs:
            entry["needs"] = needs
        # In a run read on every rank, the ranks by value when they differ within that run.
        by_rank = {label: c["ranks"] for label, run in said
                   if (c := _check_of(run["evidence"], kind)) and isinstance(c.get("ranks"), Mapping)}
        if by_rank:
            entry["ranks"] = by_rank
        differs.append(entry)
    whole = {label: run["read_from"].get("judged_ranks") or [] for label, run in zip(labels, opened)
             if run["read_from"].get("all_ranks")}
    # The stalls of weights held as 16-bit floats each run shows and does not raise (`stalled_weights.below_precision`).
    below = {label: {key: found[key] for key in ("count", "step", "ranks", "optimizer", "reason") if key in found}
             for label, run in said if isinstance(found := (_check_of(run["evidence"], "stalled_weights") or {})
                                                     .get("below_precision"), Mapping)}
    return {
        "ranks_read": {label: run["read_from"].get("rank") for label, run in zip(labels, opened)},
        # Runs read on every rank (`ranks_read` is None for them): the judged ranks, which are
        # the ones the run's `kind_checks` count.
        **({"all_ranks_read": whole} if whole else {}),
        "differs": differs,
        "same": same if len(said) > 1 else 0,
        "not_said_by": not_said,
        **({"below_precision": below} if below else {}),
        **({"not_said_why": {label: (run["evidence"].get("kind_checks_not_stated") or {}).get("detail")
                             for label, run in zip(labels, opened)
                             if label in not_said and isinstance(run["evidence"].get("kind_checks_not_stated"), Mapping)}}
           if any(isinstance(run["evidence"].get("kind_checks_not_stated"), Mapping) for run in opened) else {}),
    }


# --- Part 3: the incidents ------------------------------------------------------------------


# The run's own kinds: from the server's status, the checks across ranks, and the sources read
# beside the records. The all-ranks view never groups them across ranks, so
# `evidence._incident_identity` does not know them; their identity here is `_run_level_parts`.
RUN_LEVEL_KINDS = ("job_stalled", "rank_silent", "duplicate_batches", "memory_imbalance", "collective_hang",
                   "collective_desync", "traincheck_violation", "replica_activation_mismatch")
_STALL_KINDS = ("job_stalled", "rank_silent")
_COLLECTIVE_KINDS = ("collective_hang", "collective_desync")
# A hang is suspected from the status alone and confirmed when Flight Recorder dumps given beside
# it show a stuck collective: the same stall, whether or not dumps were given.
_HANG_ASSESSMENTS = ("suspected_hang", "confirmed_hang")


def _run_level_parts(incident: Mapping[str, Any]) -> list[Any]:
    """What names one of the run's own incidents and stays the same whenever the run is read."""
    kind = incident.get("kind")
    if kind in _STALL_KINDS:
        assessment = incident.get("assessment")
        return ["hang" if assessment in _HANG_ASSESSMENTS else assessment]
    if kind in _COLLECTIVE_KINDS:
        group = incident.get("group") if isinstance(incident.get("group"), Mapping) else {}
        return [incident.get("collective"), group.get("id"), group.get("desc"), group.get("size")]
    if kind == "traincheck_violation":
        return sorted({str(v.get("display_name")) for v in incident.get("violations") or () if isinstance(v, Mapping)})
    if kind == "replica_activation_mismatch":
        # The blocks whose outputs differ, in the model's order; the launch and the group of ranks are each run's own.
        return [str(block) for block in incident.get("blocks") or ()] if isinstance(incident.get("blocks"), list) else []
    return []  # duplicate_batches, memory_imbalance: the ranks are each run's own, in `where`


def incident_identity(incident: Mapping[str, Any]) -> str:
    """What makes two runs' incidents "the same": the kind and what it names, without the step.

    It is the identity the all-ranks view groups one incident across ranks by
    (`evidence._incident_identity`), with the step taken out, since two runs meet the same
    fault at different steps. For the two MoE kinds it is cut down to the layer and router:
    which experts are overloaded or starved differs from run to run on the same router, and
    each run's own experts are listed in the entry.

    The run's own kinds (`RUN_LEVEL_KINDS`) carry readings of the moment they were read (times,
    seconds since progress, severity, steps, byte counts, sequence numbers), so their identity is
    what names the fault and stays the same whenever the run is read, and the ranks they name are
    each run's own, listed in the entry (`incident_where`), as which ranks show a per-rank
    incident is: a stall (`job_stalled`, `rank_silent`) by how it stopped, a hang (suspected or
    confirmed) or a lost connection; a stuck collective (`collective_hang`, `collective_desync`)
    by the collective and its process group; `traincheck_violation` by the invariants violated;
    `replica_activation_mismatch` by the blocks whose outputs differ (its launch and group of ranks
    are each run's own); `duplicate_batches` and `memory_imbalance` by the kind alone. A
    `routing_entropy_collapse` is named by its routers, without the step it was confirmed at, as
    the attention kinds are. A `replica_drift` from the ranks' observations is named by its
    parameters and its source: its launch is each launch's own and its group of ranks each run's,
    shown in `where`.
    """
    from .evidence import ATTN_KINDS, _incident_identity

    if incident.get("kind") in RUN_LEVEL_KINDS:
        return json.dumps([incident["kind"], _run_level_parts(incident)], sort_keys=True, default=str)
    kind, _, parts = json.loads(_incident_identity(incident))
    if kind == "moe_imbalance" and isinstance(parts, list):
        parts = parts[:2]
    elif kind == "starved_experts" and isinstance(parts, list):
        parts = sorted({json.dumps(part[:2]) for part in parts if isinstance(part, list)})
    elif (kind in ATTN_KINDS or kind == "routing_entropy_collapse") and isinstance(parts, list) and len(parts) == 2:
        parts = parts[1]  # without the step the excursion was confirmed at
    elif kind == "replica_drift" and incident.get("source") is not None and isinstance(parts, list):
        parts = parts[:2]  # the parameters and the source, without the launch and the group
    elif isinstance(parts, dict):  # a kind this version does not know
        parts = {k: v for k, v in parts.items() if k not in ("step", "class")}
    return json.dumps([kind, parts], sort_keys=True, default=str)


def _name(item: Any) -> Any:
    if not isinstance(item, Mapping):
        return item
    for key in ("name", "module", "rank", "display_name"):
        if key in item:
            return item[key]
    if "expert" in item:
        return {key: item[key] for key in ("layer", "router", "expert") if key in item}
    if "router" in item:  # a router of a routing entropy collapse: its name, not its numbers
        return item["router"]
    return dict(item)


_WHERE_LISTS = ("overloaded", "dead", "parameters", "modules", "layers", "gradients", "experts", "ranks", "missing_ranks",
                "violations", "blocks", "routers")


def incident_where(incident: Mapping[str, Any]) -> dict[str, Any]:
    """What an incident names: the MoE layer and router with its experts, and the parameters,
    modules, layers, gradients or experts. For the run's own kinds: the collective and its
    process group, how a stall stopped (`assessment`), the ranks, the ranks missing (never
    connected, or not in the stuck collective) and the invariants violated. For an activation
    mismatch the group of ranks compared and the blocks whose outputs differ; for a routing
    entropy collapse of more than one router, every router besides the first; for a replica drift
    from the ranks' observations the group of ranks compared. At most eight
    names of each list, with the count beyond."""
    kind = incident.get("kind")
    where: dict[str, Any] = {}
    for key in ("layer", "router"):
        if incident.get(key) is not None:
            where[key] = incident[key]
    if kind in _COLLECTIVE_KINDS:
        group = incident.get("group") if isinstance(incident.get("group"), Mapping) else {}
        for key, value in (("collective", incident.get("collective")), ("group", group.get("desc") or group.get("id"))):
            if value is not None:
                where[key] = value
    if kind in _STALL_KINDS and incident.get("assessment") is not None:
        where["assessment"] = incident["assessment"]
    group_shown = kind == "replica_activation_mismatch" or (kind == "replica_drift" and incident.get("source") is not None)
    if group_shown and isinstance(incident.get("group"), list):
        where["group"] = list(incident["group"])
    for key in _WHERE_LISTS:
        if key == "routers" and not (isinstance(incident.get(key), list) and len(incident[key]) > 1):
            continue  # one router is `router` above
        value = incident.get(key)
        names = list(value) if isinstance(value, Mapping) else [_name(i) for i in value] if isinstance(value, list) else None
        if names is None or not (names or key in ("overloaded", "dead")):
            continue
        where[key] = names[:_WHERE_NAMES]
        if len(names) > _WHERE_NAMES:
            where[f"{key}_count"] = len(names)
    return where


def compare_incidents(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    from .evidence import INCIDENT_CLASSES, incident_class

    groups: dict[str, dict[str, Any]] = {}
    for label, run in zip(labels, opened):
        for incident, ranks in _shown_incidents(run["evidence"]):
            group = groups.setdefault(incident_identity(incident), {"kind": incident["kind"], "runs": {}})
            step = incident.get("step") if _is_step(incident.get("step")) else None
            shown = group["runs"].get(label)
            # A router flagged since its first sample began at `step` and became reportable later
            # (DETECTOR_RULES_CONTRACT.md, part 3, lane AD5): kept apart, never read as found at `step`.
            reportable = incident.get("reportable_step") if incident.get("since_start") is True else None
            if shown is None:
                shown = group["runs"][label] = {"first_step": step, "count": 1, "where": incident_where(incident), "ranks": set(),
                                                "reportable_step": reportable}
            else:
                shown["count"] += 1
                if step is not None and (shown["first_step"] is None or step < shown["first_step"]):
                    shown.update(first_step=step, where=incident_where(incident), reportable_step=reportable)
            if ranks is not None:
                shown["ranks"].update(ranks)
    order = {kind: index for index, kind in enumerate(INCIDENT_CLASSES)}
    entries: list[dict[str, Any]] = []
    for group in groups.values():
        shown = group["runs"]
        first_steps = [s["first_step"] for s in shown.values() if s["first_step"] is not None]
        absent: dict[str, str] = {}
        for label, run in zip(labels, opened):
            if label in shown:
                continue
            looked = _looked(run["evidence"], group["kind"])
            # A run that looked and stopped before the step the others first show it at never
            # reached the place where it could have shown it.
            if looked == "checked" and first_steps and run.get("last_step") is not None and run["last_step"] < min(first_steps):
                looked = "ended_before_step"
            absent[label] = looked
        own_class = incident_class(group["kind"])
        entries.append({
            "kind": group["kind"],
            "class": own_class or "unclassified",
            "in": [label for label in labels if label in shown],
            "first_step": {label: shown[label]["first_step"] for label in labels if label in shown},
            **({"reportable_step": {label: shown[label]["reportable_step"] for label in labels
                                    if label in shown and shown[label]["reportable_step"] is not None}}
               if any(s["reportable_step"] is not None for s in shown.values()) else {}),
            "where": {label: shown[label]["where"] for label in labels if label in shown},
            **({"count": {label: s["count"] for label, s in shown.items()}} if any(s["count"] > 1 for s in shown.values()) else {}),
            # For a run read on every rank: the ranks that show it there.
            **({"ranks": {label: sorted(shown[label]["ranks"]) for label in labels if label in shown and shown[label]["ranks"]}}
               if any(s["ranks"] for s in shown.values()) else {}),
            # For each run that does not show it: `checked` (it looked, with enough history, and
            # found none), or why its silence is not a "none": `not_enough_history`,
            # `not_configured`, `unavailable`, `not_said`, `ended_before_step`.
            "absent_from": absent,
        })
    entries.sort(key=lambda e: (min((s for s in e["first_step"].values() if s is not None), default=float("inf")),
                                order.get(e["kind"], len(order)), json.dumps(e["where"], sort_keys=True, default=str)))
    only = {label: [i for i, e in enumerate(entries) if e["in"] == [label]] for label in labels}
    # The ranks of each run whose incidents are not here: the others, when one rank was read
    # (`rank=`), or those with no current report or evidence, when every rank was.
    other: dict[str, list[int]] = {}
    for label, run in zip(labels, opened):
        read = run["read_from"]
        if read.get("all_ranks"):
            # A rank whose capture stopped is compared on the steps it stored (`read_from.capture_stopped`).
            unread = [n for n in read.get("unknown_ranks") or () if str(n) not in (read.get("capture_stopped") or {})]
            if unread:
                other[label] = unread
        elif (read.get("ranks") and len(read["ranks"]) > 1) or read.get("unknown_ranks"):
            # One rank read (`rank=`): the others, and that rank itself when it could not be judged. A rank whose capture
            # stopped was judged on the steps it stored and its incidents are compared: never listed here.
            judged_alone = str(read.get("rank")) in (read.get("capture_stopped") or {}) and read.get("judged_ranks") != []
            listed = sorted({r for r in read.get("ranks") or () if r != read["rank"]}
                            | {r for r in read.get("unknown_ranks") or () if not (judged_alone and r == read["rank"])})
            if listed:
                other[label] = listed
    return {
        "entries": entries,
        "only_in": only,
        "in_all": [i for i, e in enumerate(entries) if len(e["in"]) == len(labels)],
        "counts": {label: sum(1 for e in entries if label in e["in"]) for label in labels},
        **({"other_ranks_not_compared": other} if other else {}),
    }


def _shown_incidents(evidence: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], list[int] | None]]:
    """A run's incidents, each with the ranks that show it: from the incident groups for a run
    read on every rank (the run's own incidents, such as a stall, have no ranks of their own
    here), and with None for one rank's evidence."""
    found: list[tuple[Mapping[str, Any], list[int] | None]] = []
    if "incident_groups" in evidence:
        for group in evidence.get("incident_groups") or ():
            if isinstance(group, Mapping) and isinstance(group.get("incident"), Mapping) and "kind" in group["incident"]:
                found.append((group["incident"], [r for r in group.get("ranks") or () if _is_step(r)]))
        found += [(i, None) for i in evidence.get("run_incidents") or () if isinstance(i, Mapping) and "kind" in i]
        return found
    return [(i, None) for i in evidence.get("incidents") or () if isinstance(i, Mapping) and "kind" in i]


# --- Part 4: where two runs part -------------------------------------------------------------


def where_runs_part(opened: list[Mapping[str, Any]], labels: list[str], *, read_parts: bool = True) -> dict[str, Any]:
    """Part 4: the first step, and the layer or parameter, where a series leaves two runs' own
    early agreement and stays out (`divergence.first_divergence`, which reads both runs' step
    records). The block always carries a `state` and a `detail`, which `summary_text` prints.

    `state` is the rule's own answer (`diverged`, `no_divergence`, `no_answer`), or says why it
    was not asked: `not_asked` (it is for two runs only), `no_records` (a run was given as an
    evidence file, or its records could not be read), `not_read` (`read_parts=False` and a run
    is in a server's store, whose parts are not opened then) or `ranks_differ`. It is for paired
    runs, so `no_answer` is common and correct, and no step is ever given without `diverged`.
    Of the rule's per-series table only the series that do not agree are kept: on a 700-series
    model the whole table is half a megabyte. A `.jsonl` file the job is still writing is read on
    its whole lines, as parts 2 and 3 read it; `unfinished_lines_left_out` names the runs (and
    ranks) where a line was left out, and `detail` ends by saying so.
    """
    if len(opened) != 2:
        return {"state": "not_asked", "detail": f"where runs part is answered for two runs only, and {len(opened)} were given"}
    without = [label for run, label in zip(opened, labels) if not run.get("records")]
    if without:
        return {"state": "no_records", "detail": f"where the two runs part needs both runs' step records, and {' and '.join(without)} "
                f"{'was' if len(without) == 1 else 'were'} given as an evidence file"}
    stored = [label for run, label in zip(opened, labels) if (run.get("read_from") or {}).get("kind") == "server store"]
    if stored and not read_parts:
        return {"state": "not_read", "detail": f"where the two runs part reads every step record, and the stored parts of "
                f"{' and '.join(stored)} are not opened here: use the command line"}
    if any(run["records"].get("rank") is None for run in opened):
        return _where_ranks_part(opened, labels)
    ranks = [run["records"]["rank"] for run in opened]
    if ranks[0] != ranks[1]:
        return {"state": "ranks_differ", "detail": f"where the two runs part compares one rank of each run, and rank {ranks[0]} of "
                f"{labels[0]} and rank {ranks[1]} of {labels[1]} were read"}
    from .divergence import divergence_summary, first_divergence

    try:
        read = [_step_records(run["records"].get("paths") or run["records"]["path"], run["records"]["rank"]) for run in opened]
    except MalformedRecordError:
        raise  # a record that is not valid refuses the input (WAVE_AF_CONTRACT.md, section 1)
    except (OSError, ValueError, ImportError) as error:  # ImportError: a store's parts need pyarrow
        return {"state": "no_records", "detail": f"the step records could not be read for where the runs part ({error})"}
    left_out = {label: [rank] for label, rank, (_, torn) in zip(labels, ranks, read) if torn}
    # Resolved already (`_step_records`): not resolved a second time (lane AD5).
    found = first_divergence(read[0][0], read[1][0], rank=ranks[0], resolved=True)
    lines = divergence_summary(found)
    series = found.get("series") or {}
    kept = {name: entry for name, entry in series.items() if entry.get("status") != "agrees"}
    return {
        "state": found["answer"], "detail": found["reason"] + _left_out_text(left_out, of_ranks=False), "lines": lines,
        "labels": {"a": labels[0], "b": labels[1]},
        **{key: value for key, value in found.items() if key not in ("answer", "reason", "series")},
        "series": kept, "series_agreeing": len(series) - len(kept),
        **({"unfinished_lines_left_out": left_out} if left_out else {}),
    }


def _whole_lines(source: Path, rank: int) -> list[dict[str, Any]]:
    """One rank's records of a `.jsonl` file's whole lines, training and scalar-only together in
    the file's order: the lines the watcher reads (`evidence._Tail`, as `_read_local` reads the
    file), so a line that is not a JSON object is left out, and so is a last line with no newline,
    which the job may still be writing. Every record is checked as it is read, whatever its rank,
    with its file and line (WAVE_AF_CONTRACT.md, section 1).

    The file's order is the order the attempts first appear in, which `resolve_attempts` reads as
    their order (contract 1). `_Tail` sets the scalar-only records apart as it reads, and joining
    its two lists put every attempt that wrote a training record before every attempt that wrote
    only scalar-only records so far: an older attempt whose first line was a scalar-only record
    became the newest, and a partial last line could turn `no_divergence` into `diverged` (lane
    AO-6, BUG-22)."""
    from .identity import check, in_file

    data, _ = read_records(source)  # a `.jsonl.gz` file's complete members, a cut one as a torn line
    end = data.rfind(b"\n") + 1  # a last line with no newline is still being written
    found: list[dict[str, Any]] = []
    for number, line in enumerate(data[:end].splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = _json_loads(line)
        except ValueError:
            continue  # a line torn by a killed process
        if isinstance(record, dict):
            check(record, in_file(source, number))
            if record.get("rank", 0) == rank:
                found.append(record)
    return found


def _step_records(path: str | Path | list[str], rank: int) -> tuple[list[dict[str, Any]], bool]:
    """One rank's step records for part 4, as `load_records(path, rank=rank, scalars=True)` reads
    them, and whether a line that is not whole was left out: a `.jsonl` file the job is still
    writing (or one with a line torn by a killed process) is read on its whole lines in the
    file's order (`_whole_lines`), as `_open_local` reads it, with the attempts resolved as
    `load_records` resolves them. A list is a rank's several files: every attempt of each, in
    that order, then resolved together (lane V4, CLI-13). The scalar-only records are among them,
    in their place, resolved with the training records' cutoffs: `first_divergence` reads them as
    series points (WAVE_AL_CONTRACT.md Q8 a).

    Either way the records come with each rank's attempts oldest first (`in_attempt_order`), one
    attempt's in the order read, so the order `first_divergence` reads from them is the whole
    stream's: once a rollback has left out every training record of an older attempt, its late
    scalar-only point would otherwise come after the newer attempt's records and stand (BUG-20)."""
    from .evidence import _load_counted, resolve_attempts_across

    # A record that is not valid refuses the input (WAVE_AF_CONTRACT.md, section 1): it raises here.
    # `left_out` counts a `.jsonl` file's lines that are not a JSON object (0 for a store's parts).
    if isinstance(path, (list, tuple)):
        per_file: list[list[dict[str, Any]]] = []  # each file's own order kept (contract 1, lane W3)
        seen: set[str] = set()
        torn = False
        for one in path:
            found, left_out = _load_counted(one, rank, scalars=True)
            if left_out:
                found = _whole_lines(Path(one), rank)
                torn = True
            per_file.append(_not_read_yet(found, seen))
        return resolve_attempts_across(per_file), torn
    every, left_out = _load_counted(path, rank, scalars=True)
    if left_out:
        return _in_stream_order(_whole_lines(Path(path), rank)), True
    return _in_stream_order(every), False


def _in_stream_order(every: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`resolve_attempts(every)`, the records it keeps with each rank's attempts in the order they
    first appear in `every` (`attempts_first_seen`), oldest first: the same records `load_records`
    keeps, in the order `resolve_attempts_across` gives a rank's several files."""
    from .evidence import attempts_first_seen, in_attempt_order, resolve_attempts

    order = attempts_first_seen(every)
    return resolve_attempts(in_attempt_order(every, order), order=order)


def _left_out_text(left_out: Mapping[str, list[int]], *, of_ranks: bool) -> str:
    """The sentence part 4's `detail` ends with when a line that is not whole was left out."""
    if not left_out:
        return ""
    whose = " and ".join(f"{label}'s records" + (f" ({_rank_text(ranks)})" if of_ranks else "")
                         for label, ranks in left_out.items())
    return f" A line that is not whole was left out of {whose}: the run{'s' if len(left_out) > 1 else ''} may still be going."


def _where_ranks_part(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    """Part 4 for runs read on every rank: rank r of one run against rank r of the other, for
    each rank, by the same rule as for one rank. Nothing is made across ranks. Runs whose
    ranks differ are not compared: a rank's share of the data depends on how many there are.

    The answer is the earliest divergence over the ranks (the lowest rank on a tie), with the
    keys one rank's answer has, read from that rank; `no_divergence` only when every rank
    says so; else `no_answer`, naming the ranks without one. `by_rank` has each rank's answer
    in brief: a rank without an answer carries its reason when it is not the chosen rank's.

    A rank whose step records cannot be read, in either run, is left out with why
    (`ranks_not_read`, and `detail` names it) and the other ranks are still compared: one torn
    part never ends part 4 for every rank (lane V4, CLI-08). A rank whose parts were already
    found unreadable or empty when the run was opened (`records["not_read"]`) is not read again.
    `no_records` only when no rank could be read in both runs.
    """
    from .divergence import divergence_summary, first_divergence

    # Each run's step records by rank, and its ranks: all of them, whether or not a rank has
    # records yet, so that a run of two ranks is never taken for a run of one.
    paths: list[dict[int, Any]] = []
    sets: list[list[int]] = []
    not_read: dict[int, list[str]] = {}
    for label, run in zip(labels, opened):
        for rank, why in sorted((run["records"].get("not_read") or {}).items()):
            not_read.setdefault(rank, []).append(f"{label}: {why}")
    for run in opened:
        records = run["records"]
        own = dict(records["ranks"]) if records.get("rank") is None else {records["rank"]: records["path"]}
        paths.append(own)
        listed = run["read_from"].get("ranks") if records.get("rank") is None else None
        sets.append(sorted(set(listed or ()) | set(own)))
    if sets[0] != sets[1]:
        return {"state": "ranks_differ", "ranks": {labels[0]: sets[0], labels[1]: sets[1]},
                "detail": f"where the two runs part compares each rank with the same rank of the other run, and {labels[0]} "
                          f"has {_rank_text(sets[0])} where {labels[1]} has {_rank_text(sets[1])}: with other ranks a rank reads another share of the data, so no rank is "
                          "compared"}
    without = {rank: [label for label, own in zip(labels, paths) if rank not in own] for rank in sets[0]
               if rank not in not_read}
    without = {rank: missing for rank, missing in without.items() if missing}
    compared = [rank for rank in sets[0] if rank not in without and rank not in not_read]
    answers: dict[int, dict[str, Any]] = {}
    summaries: dict[int, str] = {}
    torn_in: dict[str, list[int]] = {}
    for rank in compared:
        read = []
        for label, own in zip(labels, paths):
            try:
                read.append(_step_records(own[rank], rank))
            except MalformedRecordError:
                raise  # a record that is not valid refuses the input (WAVE_AF_CONTRACT.md, section 1)
            except (OSError, ValueError, ImportError) as error:  # ImportError: a store's parts need pyarrow
                not_read.setdefault(rank, []).append(f"{label}: its step records could not be read ({error})")
        if rank in not_read:
            del read
            continue
        for label, (_, torn) in zip(labels, read):
            if torn:
                torn_in.setdefault(label, []).append(rank)
        pair = [records for records, _ in read]
        del read
        found = first_divergence(pair[0], pair[1], rank=rank, resolved=True)  # `_step_records` resolved them
        summaries[rank] = divergence_summary(found)
        series = found.get("series") or {}
        answers[rank] = {**found, "series": {name: e for name, e in series.items() if e.get("status") != "agrees"},
                         "series_agreeing": sum(1 for e in series.values() if e.get("status") == "agrees")}
        del pair
    unread = {rank: "; ".join(why) for rank, why in sorted(not_read.items())}
    unread_text = ("" if not unread else f" Not read: {_rank_text(sorted(unread))} ("
                   + "; ".join(f"rank {rank}: {why}" for rank, why in list(unread.items())[:8]) + ").")
    if not answers:
        found = {"state": "no_records", **({"ranks_without_records": without} if without else {}),
                 **({"ranks_not_read": unread} if unread else {})}
        if unread:
            return {**found, "detail": "where the two runs part needs both runs' step records of a rank, and no rank's "
                                       "could be read in both" + unread_text}
        return {**found, "detail": "where the two runs part needs both runs' step records of a rank, and no rank has "
                                   "them in both"}
    diverged = [r for r, found in answers.items() if found["answer"] == "diverged"]
    unanswered = [r for r, found in answers.items() if found["answer"] == "no_answer"]

    def step(rank: int) -> float:
        value = (answers[rank].get("divergence") or {}).get("step")
        return value if _is_step(value) else float("inf")

    if diverged:
        picked = min(diverged, key=lambda r: (step(r), r))
        state = "diverged"
        detail = (f"on rank {picked}, earliest of the {len(diverged)} of {len(answers)} ranks that part: "
                  f"{answers[picked]['reason']}")
    elif unanswered:
        picked = unanswered[0]
        state = "no_answer"
        detail = (f"no answer on {_rank_text(unanswered)} of the {len(answers)} compared"
                  + (f", and no divergence on the others" if len(unanswered) < len(answers) else "")
                  + f"; rank {picked}: {answers[picked]['reason']}")
    else:
        picked = min(answers)
        state = "no_divergence"
        detail = f"no divergence on any of the {len(answers)} ranks compared; rank {picked}: {answers[picked]['reason']}"
    if without:
        detail += (f" Not compared: {_rank_text(sorted(without))}, with no step records yet in "
                   + "; ".join(f"rank {rank}: {' and '.join(missing)}" for rank, missing in sorted(without.items())[:8]) + ".")
    detail += unread_text
    left_out = {label: torn_in[label] for label in labels if label in torn_in}
    detail += _left_out_text(left_out, of_ranks=True)
    chosen = answers[picked]
    brief = []
    for rank, found in answers.items():
        item: dict[str, Any] = {"rank": rank, "answer": found["answer"]}
        if found["answer"] == "diverged":
            item.update(step=(found.get("divergence") or {}).get("step"), series=(found.get("divergence") or {}).get("series"))
        elif found["answer"] == "no_answer" and (rank == picked or found["reason"] != chosen["reason"]):
            item["reason"] = found["reason"]  # the same paragraph as the chosen rank's is given once
        brief.append(item)
    return {
        "state": state, "detail": detail,
        "lines": f"On rank {picked}: {summaries[picked]}",
        "labels": {"a": labels[0], "b": labels[1]},
        **{key: value for key, value in chosen.items() if key not in ("answer", "reason")},
        "ranks_compared": sorted(answers),
        **({"ranks_without_records": without} if without else {}),
        **({"ranks_not_read": unread} if unread else {}),
        "by_rank": brief,
        **({"unfinished_lines_left_out": left_out} if left_out else {}),
    }


# --- The whole comparison ---------------------------------------------------------------------


def _ev_budget() -> Any:
    from .evidence import STATUS_RECHECK_BUDGET_SECONDS, status_wait_budget

    return status_wait_budget(STATUS_RECHECK_BUDGET_SECONDS)


def compare_runs(*runs: str | Path, source: str | Path | None = None, project: str | None = None,
                 rank: int | None = None, paths: bool = True, read_parts: bool = True) -> dict[str, Any]:
    """Compare two or more runs and return the result (see the module's text). Nothing is written.

    Each of `runs` is a run ID or a name at `source` (default `tensorquill-out`), or a path.
    `project` narrows a name to one project. `rank` is the one rank read of every run
    (default: every rank of each run; a run of one rank is read on the rank it has). `paths=False` takes IDs and names only. `read_parts=False`
    refuses a run in a server's store whose report is not current; otherwise its parts are read
    and judged here.
    Raises `runs.RunLookupError` (a `ValueError`) for a run that is not found, a name that fits
    several runs, or fewer than two runs.
    """
    if len(runs) < 2:
        raise _runs.RunLookupError("compare needs at least two runs")
    # A status whose time disagrees with this reader's clock is watched a moment, for all the runs together at most
    # this long (`evidence.read_status_once`).
    with _ev_budget():
        opened = [open_run(wanted, source, project, rank, paths=paths, read_parts=read_parts) for wanted in runs]
    seen: dict[tuple[str, str], int] = {}
    for index, run in enumerate(opened):
        key = (str(run["run_id"]), run["read_from"]["path"])
        if key in seen:
            raise _runs.RunLookupError(
                f"{runs[seen[key]]!r} and {runs[index]!r} are the same run ({run['run_id']}): nothing to compare")
        seen[key] = index
    labels = _labels(len(opened))
    result: dict[str, Any] = {
        "view": COMPARE_VIEW,
        "view_version": COMPARE_VIEW_VERSION,
        "written_at_ms": int(time.time() * 1000),
        "runs": [{
            "label": label, "asked_for": str(wanted), **run["block"],
            "has_manifest": isinstance(run.get("manifest"), Mapping),
            "run_state": (run["evidence"].get("run_state") or {}).get("state"),
            "last_step": run["last_step"],
            "incidents": len([i for i in run["evidence"].get("incidents") or () if isinstance(i, Mapping)]),
            # None where the ranks are more than are listed (XC6): `read_from.ranks_not_counted` says how many.
            "rank_count": (len(run["read_from"]["ranks"]) if run["read_from"].get("ranks")
                           and not run["read_from"].get("ranks_not_counted") else None),
            "read_from": run["read_from"],
            # L22: only for a store run whose server dropped rows (of the rank read, with `rank`).
            **({"dropped_rows": run["dropped_rows"]} if run.get("dropped_rows") else {}),
            # RS10 (lane AB5): the batches it refused whole, apart from the rows.
            **({"refused_batches": run["refused_batches"]} if run.get("refused_batches") else {}),
            # L30: the rows not stored because their step was not newer, apart from both.
            **({"rows_not_newer": run["rows_not_newer"]} if run.get("rows_not_newer") else {}),
            # A server's status whose time disagreed with this reader's clock (`evidence.read_status_once`).
            **({"status_clock": clock} if (clock := _runs._status_clock_cell(run["evidence"])) else {}),
        } for label, wanted, run in zip(labels, runs, opened)],
        # The order of the four parts is part of the format: what was checked is read before
        # the incidents.
        "setup": compare_setup(opened, labels),
        "checked": compare_checked(opened, labels),
        "incidents": compare_incidents(opened, labels),
        "divergence": where_runs_part(opened, labels, read_parts=read_parts),
    }
    result["summary"] = summary_text(result)
    return result


# --- The printed summary ----------------------------------------------------------------------

_LOOKED_TEXT = {
    "checked": "checked",
    "not_enough_history": "checked, not yet with enough history",
    "not_configured": "not configured",
    "unavailable": "unavailable",
    "not_said": "not said",
    "history_not_stated": "checked, without saying whether it had enough history on every rank",
}
def _rank_text(ranks: list[int]) -> str:
    from .evidence import _rank_ranges

    return f"rank{'s' if len(ranks) != 1 else ''} {_rank_ranges(ranks, 8)}"


_ABSENT_TEXT = {
    "checked": "{run} checked this kind and found none",
    "not_enough_history": "{run} checked this kind without enough history yet, so its silence is not a \"none\"",
    "not_configured": "{run} did not look: the kind is not configured there",
    "unavailable": "{run} did not look: the kind was unavailable there",
    "not_said": "{run}'s evidence does not say whether it looked",
    "ended_before_step": "{run} ended before this step",
    "history_not_stated": "{run} checked this kind on every rank, and some rank does not say whether it had enough "
                          "history, so its silence is not a \"none\"",
}


def _value(value: Any) -> str:
    return "not set" if value is None else json.dumps(value, default=str) if not isinstance(value, str) else repr(value)


def _where_text(where: Mapping[str, Any]) -> str:
    parts = []
    if "layer" in where or "router" in where:
        parts.append(" ".join(str(x) for x in (f"layer {where['layer']}" if "layer" in where else None,
                                               f"router {where['router']}" if "router" in where else None) if x))
    for key in ("collective", "group", "assessment"):
        if where.get(key) is not None:
            value = where[key]
            parts.append(f"{key} {', '.join(map(str, value)) if isinstance(value, list) else value}")
    for key in _WHERE_LISTS:
        if where.get(key):
            more = where.get(f"{key}_count")
            names = ", ".join(str(n) if not isinstance(n, Mapping) else json.dumps(n, sort_keys=True) for n in where[key])
            parts.append(f"{key.replace('_', ' ')} {names}" + (f" and {more - len(where[key])} more" if more else ""))
    return "; ".join(parts)


def summary_text(result: Mapping[str, Any]) -> str:
    runs = result["runs"]
    labels = [run["label"] for run in runs]
    lines = [f"Comparing {len(runs)} runs"]
    for run in runs:
        read = run["read_from"]
        if read.get("all_ranks"):
            judged, unknown = read.get("judged_ranks") or [], read.get("unknown_ranks") or []
            from .evidence import capture_stopped_words, judged_to_stop_words

            stopped = read.get("capture_stopped") or {}
            others = [n for n in unknown if str(n) not in stopped]
            rank = (f"all {len(read['ranks'])} ranks" if not unknown
                    else f"{len(judged)} of {len(read['ranks'])} ranks ("
                    + "; ".join([*([f"{_rank_text(others)} not judged"] if others else []),
                                 *([capture_stopped_words(stopped)] if stopped else []),
                                 *([said] if (said := judged_to_stop_words(read.get("judged_to_stop"))) else [])]) + ")")
            if read.get("ranks_not_counted"):
                rank = (f"{len(judged)} of {len(read['ranks']) + read['ranks_not_counted']:,} ranks "
                        f"({read['ranks_not_counted']:,} beyond the ranks read are not judged)")
            of = ""
        else:
            rank = f"rank {read['rank']}" if read.get("rank") is not None else "one rank"
            of = f" of {len(read['ranks'])}" if read.get("ranks") and len(read["ranks"]) > 1 else ""
            stop = (read.get("capture_stopped") or {}).get(str(read.get("rank")))
            if isinstance(stop, Mapping) and read.get("judged_ranks") != []:
                # Judged on the steps it stored, unknown since (`evidence.capture_stopped_words`).
                from .evidence import capture_stopped_words

                of += f" ({capture_stopped_words({read['rank']: stop})})"
            elif read.get("unknown_ranks"):  # the one rank read could not be judged
                why = (read.get("unknown_why") or {}).get(read["rank"], "no current report")
                if isinstance(stop, Mapping) and str(why).find("capture stopped") < 0:
                    from .evidence import capture_stopped_words

                    why = f"{why}; {capture_stopped_words({read['rank']: stop})}"
                of += f" (not judged: {why})"
        lines.append(
            f"  {run['label']}  {run['name']} (run ID {run['run_id']}, project {run['project']}): "
            f"{run['run_state'] or 'state unknown'}, "
            + (f"last step {run['last_step']}, " if run["last_step"] is not None else "")
            + f"{run['incidents']} incident{'s' if run['incidents'] != 1 else ''}; {rank}{of} from {read['path']}"
            + (" (a line that is not whole was left out: the run may still be going)" if read.get("unfinished_lines_left_out") else "")
        )
        if run.get("dropped_rows"):
            lines.append(f"      {run['label']}: {_runs._dropped_text(run['dropped_rows'])}")
        if run.get("refused_batches"):
            lines.append(f"      {run['label']}: {_runs._refused_text(run['refused_batches'])}")
        if run.get("rows_not_newer"):
            lines.append(f"      {run['label']}: {_runs._not_newer_text(run['rows_not_newer'])}")
        if isinstance(run.get("status_clock"), Mapping):
            lines.append(f"      {run['label']}: {run['status_clock'].get('detail')}")

    setup = result["setup"]
    lines.append(f"1. Setup: {len(setup['differs'])} difference{'s' if len(setup['differs']) != 1 else ''}")
    for item in setup["differs"]:
        unread, cut = item.get("not_read_in") or {}, item.get("cut_from_length") or {}
        lines.append(f"   {item['field']}: " + ", ".join(
            f"{label} not read ({unread[label]})" if label in unread else
            f"{label} {_value(value)}" + (f" (the first characters of {cut[label]:,})" if label in cut else "")
            for label, value in item["values"].items()))
    if setup.get("config_not_known"):
        lines.append(f"   the config of {', '.join(setup['config_not_known'])} was too large to send to its server and is "
                     "not in the store: left out of the differences (the run's local manifest has it)")
    if setup["no_manifest"]:
        lines.append(f"   no run manifest for {', '.join(setup['no_manifest'])}: "
                     "its setup is not known and is left out of the differences")
    if setup.get("pinned_flush_not_recorded"):
        lines.append(f"   pinned_flush not recorded for {', '.join(setup['pinned_flush_not_recorded'])}: its manifest was "
                     "written before TensorQuill recorded the switch, so it is left out of the differences")
    if setup.get("numerical_settings_not_recorded"):
        lines.append(f"   numerical settings not recorded for {', '.join(setup['numerical_settings_not_recorded'])}: "
                     "its manifest was written before TensorQuill recorded them, so they are left out of the "
                     "differences")
    for label, found in (setup.get("numerical_settings_starts_differ") or {}).items():
        kept = found["earlier_starts"]
        notes = [f"{kept} earlier start{'s' if kept != 1 else ''} kept"]
        if found.get("earlier_starts_left_out"):
            notes.append(f"{found['earlier_starts_left_out']} more left out")
        if found.get("earlier_starts_not_recorded"):
            notes.append("one recorded before the settings were")
        lines.append(f"   {label}'s own starts differ in their numerical settings: "
                     f"{', '.join(found['settings']) or 'none of those kept'} ({'; '.join(notes)}); "
                     "it is compared by its latest start")
    for label, found in (setup.get("numerical_settings_ranks") or {}).items():
        for item in found.get("differ") or ():
            lines.append(f"   {label}'s rank {item['rank']} differs from its rank 0 in its numerical settings: "
                         f"{', '.join(item['settings'])}")
        if found.get("not_recorded"):
            missing = found["not_recorded"]
            lines.append(f"   numerical settings of {label}'s rank{'s' if len(missing) != 1 else ''} "
                         f"{', '.join(map(str, missing))} not recorded (no settings file beside "
                         f"{'their' if len(missing) != 1 else 'its'} records): only rank 0's are compared there")

    checked = result["checked"]
    whole = checked.get("all_ranks_read") or {}
    ranks = ", ".join(f"{label} rank {rank}" if rank is not None else
                      f"{label} {_rank_text(whole[label])}" if label in whole else f"{label} one rank"
                      for label, rank in checked["ranks_read"].items())
    lines.append(f"2. What was checked: {len(checked['differs'])} kind{'s' if len(checked['differs']) != 1 else ''} differ"
                 f"{'s' if len(checked['differs']) == 1 else ''} ({ranks})")
    for item in checked["differs"]:
        states = []
        for label, state in item["looked"].items():
            text = _LOOKED_TEXT.get(state, state)
            records, needed = (item.get("records") or {}).get(label), (item.get("records_needed") or {}).get(label)
            if state in ("checked", "not_enough_history") and records is not None and needed is not None:
                text += f" ({records} of the {needed} records its slowest rule needs)" if state == "not_enough_history" else f" ({records} records)"
            within = (item.get("ranks") or {}).get(label)
            if within:
                text += " (" + ", ".join(f"{_LOOKED_TEXT.get(value, value)} on {_rank_text(ranks)}" for value, ranks in within.items()) + ")"
            states.append(f"{text} in {label}")
        lines.append(f"   {item['kind']}: " + "; ".join(states))
    from .evidence import optimizer_words

    for label, found in (checked.get("below_precision") or {}).items():
        ranks = found.get("ranks") or ()
        lines.append(f"   stalled_weights in {label}: {found.get('count')} weight(s) held as 16-bit floats unchanged from step"
                     f" {found.get('step')}{f' on {_rank_text(ranks)}' if ranks else ''}, shown and not an incident"
                     f" ({found.get('reason')}; {optimizer_words(found.get('optimizer'))})")
    if checked["not_said_by"]:
        lines.append(f"   the evidence of {', '.join(checked['not_said_by'])} does not say what was checked")
        for label, why in (checked.get("not_said_why") or {}).items():
            if why:
                lines.append(f"      {label}: {why}")

    incidents = result["incidents"]
    entries = incidents["entries"]
    counts = [f"{len(incidents['only_in'][label])} in {label} only" for label in labels]
    some = len(entries) - sum(len(v) for v in incidents["only_in"].values()) - len(incidents["in_all"])
    counts.append(f"{len(incidents['in_all'])} in {'both' if len(labels) == 2 else 'all'}")
    if some:
        counts.append(f"{some} in some")
    lines.append("3. Incidents: " + ", ".join(counts))
    for entry in entries:
        shown = entry["in"]
        if len(shown) == len(labels):
            head = "both" if len(labels) == 2 else "all"
        else:
            head = (", ".join(shown) + " only") if len(shown) == 1 else ", ".join(shown)
        on = entry.get("ranks") or {}
        since = entry.get("reportable_step") or {}
        steps = ", ".join((f"{label} step {step}" if step is not None else f"{label} (no step)")
                          + (f" (collapsed since step {step}, reportable at step {since[label]})" if label in since else "")
                          + (f" (on {_rank_text(on[label])})" if label in on else "")
                          for label, step in entry["first_step"].items())
        first = entry["where"][shown[0]]
        where = _where_text(first)
        lines.append(f"   {head}: {entry['kind']} ({entry['class']}), first at {steps}" + (f": {where}" if where else ""))
        for label in shown[1:]:
            if entry["where"][label] != first:
                lines.append(f"      in {label}: {_where_text(entry['where'][label])}")
        for label, why in entry["absent_from"].items():
            lines.append("      " + _ABSENT_TEXT.get(why, "{run}: " + why).format(run=label))
    other = incidents.get("other_ranks_not_compared")
    if other:
        lines.append("   incidents on other ranks were not compared: " + "; ".join(
            f"{label} ranks {', '.join(map(str, ranks))}" for label, ranks in other.items())
            + (" (not judged: no current report or evidence)" if any(
                run["read_from"].get("all_ranks") or run["read_from"].get("unknown_ranks")
                for run in runs if run["label"] in other) else ""))
    lines.append(f"4. Where the runs part: {result['divergence']['detail']}")
    return "\n".join(lines)


# --- The command line -------------------------------------------------------------------------


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="tensorquill compare", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", metavar="RUN", help="a run ID or name at --source, or a path "
                        "(a .jsonl capture, a run folder of a server's store, or one rank's evidence.json)")
    parser.add_argument("--source", type=Path, default=Path(_runs.DEFAULT_SOURCE),
                        help=f"where IDs and names are looked up: a folder of local files or a server's store "
                        f"(default: {_runs.DEFAULT_SOURCE})")
    parser.add_argument("--project", help="look a name up in this project only")
    parser.add_argument("--rank", type=int, help="read this one rank of every run (default: every rank)")
    parser.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT),
                        help=f"where the comparison is written (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args(argv)
    if is_records_path(args.output) or args.output.exists() and any(
            Path(run).exists() and args.output.samefile(run) for run in args.runs):
        parser.error(f"-o {args.output} names a records file or an input: the comparison is never written over records")
    try:
        result = compare_runs(*args.runs, source=args.source, project=args.project, rank=args.rank)
    except MalformedRecordError:
        raise  # a record that is not valid refuses the input (WAVE_AF_CONTRACT.md, section 1)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    from .evidence import write_evidence

    written = write_evidence(result, args.output)  # by a temporary file and a rename
    print(result["summary"])
    print(f"wrote comparison -> {written}")
