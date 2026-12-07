"""A local run's ranks as the listing reads them from their records files (`_local_ranks`): each rank's attempts and
last step, across the several files of a rank in the order `compare` reads them (`_rank_across_files`, which reads
the files whole, a line at a time), the attempts seen only before a file's last megabyte (`_hidden_attempts`), how
many ranks there are and which have no file, the files of which a rank holds more than one run ID, and the records
whose identity is not valid (`_refused`, cut to `REFUSED_REASON_CHARS`).

Divided out of `runs.py` on Dec 6, 2026, moved without a change: `tensorquill.runs` still gives every name
defined here. `_local_ranks` looks up `_scan_file` and
`_rank_across_files` here, and `_rank_across_files` looks up `_file_lines`, so a test that replaces one of them
replaces it in this module.

Imports: the standard library and, of the package, `identity`, `sink` and `runs_scan`, and `evidence` inside
`_refusal`. It must not import `runs` or the `runs_*` modules that import it, nor `evidence` at its top: `evidence`
imports `runs` at its top.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from .identity import MalformedRecordError, is_scalar_record, plainly_valid, check as check_identity
from .sink import records_file_parts, records_lines
from .runs_scan import _first_record, _tail_parts, _scan_file, _last_of, _record_of, _record_rank


def _attempts_in_file(path: Path, before: int) -> dict[int, list[tuple[str, Any]]]:
    """Each rank's `(run, attempt)` keys among the lines of `path` that start before byte
    `before`, in the order they first appear (see the notes above `_RECORD_HEAD`). Never raises:
    a file that cannot be read gives what was read of it."""
    return _scan_file(path, before)[0]


def _hidden_attempts(path: Path, before: int, tail: list[dict[str, Any]], by_rank: Mapping[int, set[Any]],
                     scanned: Mapping[int, list[tuple[str, Any]]] | None = None) -> list[int]:
    """The ranks of `tail` (the records of a file's last megabyte) that show one attempt there
    while a newer one, of the same run, is in the part of the file before it (L21): the newest is
    the last to first appear in the file (contract 1), and only reading the file whole says where
    such a rank stands. `scanned` is `_attempts_in_file(path, before)` when it was read already."""
    from .evidence import _run_of

    order = {rank: list(keys) for rank, keys in (scanned if scanned is not None else _attempts_in_file(path, before)).items()}
    for record in tail:
        rank = _record_rank(record)
        if rank is None or is_scalar_record(record):
            continue
        try:
            key = (_run_of(record), record.get("attempt", 0))
            if key not in order.setdefault(rank, []):
                order[rank].append(key)
        except TypeError:
            continue
    hidden = []
    for rank, keys in by_rank.items():
        if len(keys) != 1:
            continue
        (only,) = keys
        same_run = [key for key in order.get(rank, ()) if key[0] == only[0]]
        if same_run and same_run[-1] != only:
            hidden.append(rank)
    return hidden


def _attempts_by_rank(tail: list[dict[str, Any]]) -> dict[int, set[Any]]:
    """The attempts each rank's records name among the records of a file's last megabyte
    (`tail`), as `(run, attempt)`. More than one for a rank means the file may hold a late row of
    an attempt that a later one replaced (XC4), and the rank's last line is then not where it
    stands. One means its last line stands: a resume whose new attempt fills the last megabyte is
    not read again (a late row of the old attempt after it would be in the tail too)."""
    from .evidence import _run_of

    found: dict[int, set[Any]] = {}
    for record in tail:
        rank = _record_rank(record)
        if rank is None or is_scalar_record(record):  # the training records' attempts (section 4.6)
            continue
        try:
            key = (_run_of(record), record.get("attempt", 0))
            hash(key)
        except TypeError:  # an attempt that is not a number or a string: no reader orders it
            continue
        found.setdefault(rank, set()).add(key)
    return found


def _steps_by_rank(tail: list[dict[str, Any]]) -> dict[int, int]:
    """Each rank's step on its last record among `tail` (the records of a file's last megabyte).
    In a file of several ranks the last line is one rank's, and another rank may be ahead of it.
    A rank's last line is where that rank is when it has one attempt there; a rank whose
    attempts are several is read whole (`_local_ranks`, XC4)."""
    steps: dict[int, int] = {}
    for record in reversed(tail):
        if is_scalar_record(record):  # a series point, never the rank's step (section 4.6)
            continue
        rank, step = _record_rank(record), record.get("step")
        if rank is not None and rank not in steps and isinstance(step, int) and not isinstance(step, bool):
            steps[rank] = step
    return steps


def _file_lines(path: Path) -> Iterable[tuple[bytes, dict[str, Any]]]:
    """Each record of a `.jsonl` file with its line, as `compare` reads the file (`_read_local`):
    every line that is a JSON object. A line that is not one (torn by a killed process) is left
    out, and then so is a last line with no newline, as the watcher reads the file; otherwise
    that last line is read when it is whole. Read a line at a time: no file is held whole. A
    `.jsonl.gz` file is read a member at a time (`sink.records_lines`), a cut member as a torn line."""
    torn = False
    held: bytes | None = None
    try:
        for line in records_lines(path):
            if not line.endswith(b"\n"):
                held = line  # the last line, with no newline
                break
            record = _record_of(line)
            if record is None:
                torn = torn or bool(line.strip())
                continue
            yield line, record
    except OSError:
        return
    if held is not None and not torn and (record := _record_of(held)) is not None:
        yield held, record


def _rank_across_files(paths: list[Path], rank: int, run_id: str | None = None) -> dict[str, Any]:
    """One rank's records in several files, read as `compare` reads them (lane X5, CLI-13): every
    record of every file, a record identical, line for line, to one of an earlier file read once
    (`compare._not_read_yet`), the attempts in contract 1's order across the files
    (`attempt_order_report`), and the last step the highest that `resolve_attempts` keeps.

    What is kept is each attempt's first record in each file (all the order needs) and its
    steps, 8 bytes each (a step at or above 2**63, which no 8 bytes hold, in a list beside them:
    lane AO-6, BUG-29, where such a step was dropped and the last step read 0); never the records. `last_step` (None for no step), `order` (oldest
    first), `report` (`attempt_order_report`'s entry for the rank) and `holders`, the files that
    hold the newest attempt's records, in the order given."""
    from array import array
    from bisect import bisect_left

    from .evidence import _run_of, attempt_order_report, resolve_attempts

    seen: set[int] = set()
    firsts: list[list[dict[str, Any]]] = []
    steps: dict[tuple[str, Any], array] = {}
    wide: dict[tuple[str, Any], list[int]] = {}  # the steps no `array("q")` holds
    holders: dict[tuple[str, Any], list[Path]] = {}
    for path in paths:
        mine: set[int] = set()
        here: dict[tuple[str, Any], dict[str, Any]] = {}
        for line, record in _file_lines(path):
            # The training records alone: a scalar-only record is no step and cuts no attempt (section 4.6).
            if _record_rank(record) != rank or is_scalar_record(record):
                continue
            attempt = record.get("attempt", 0)
            try:
                found = (_run_of(record), attempt)
                hash(found)
            except TypeError:  # an attempt that is not a number or a string: `compare` cannot read it either
                continue
            # A file holds the attempt whether or not its lines were read from an earlier file:
            # a copy sorting first leaves the file the attempt wrote, and its end marker, a holder.
            if path not in holders.setdefault(found, []):
                holders[found].append(path)
            line_key = hash(line.strip())
            mine.add(line_key)
            if line_key in seen:
                continue
            if found not in here:
                here[found] = {"run_id": found[0], "rank": rank, "attempt": attempt, "ts": record.get("ts")}
            step = record.get("step")
            if isinstance(step, int) and not isinstance(step, bool):
                held = steps.setdefault(found, array("q"))
                if -(1 << 63) <= step < (1 << 63):
                    held.append(step)
                else:
                    wide.setdefault(found, []).append(step)
        seen |= mine
        firsts.append(list(here.values()))
    report = attempt_order_report(firsts, [p.name for p in paths])
    # The run IDs of the rank's lines in each file, every line read (WAVE_AE_CONTRACT.md, section 5).
    run_ids: dict[Path, set[str]] = {}
    for (run, _), held_by in holders.items():
        for path in held_by:
            run_ids.setdefault(path, set()).add(run)
    keys = list(report)
    picked = next((k for k in keys if k[0] == run_id), keys[0] if keys else None)
    if picked is None:
        return {"last_step": None, "order": [], "report": None, "holders": [], "run_ids": run_ids}
    order = report[picked]["order"]
    # The furthest step `resolve_attempts` keeps, from a few of each attempt's steps: its first
    # and last, and its last below each other attempt's first, where every cut it can make falls.
    chosen: list[dict[str, Any]] = []
    firsts = {key: min(min(held, default=math.inf), min(wide.get(key, ()), default=math.inf))
              for key, held in steps.items() if key[0] == picked[0]}
    for (run, attempt), held in steps.items():
        if run != picked[0]:
            continue
        ordered = sorted(set(held) | set(wide.get((run, attempt), ())))
        cuts = {first for (r, a), first in firsts.items() if a != attempt}
        keep = {ordered[0], ordered[-1]} | {ordered[at - 1] for cut in cuts if (at := bisect_left(ordered, cut)) > 0}
        chosen += [{"run_id": run, "rank": rank, "attempt": attempt, "step": step} for step in sorted(keep)]
    kept = resolve_attempts(chosen, order={(picked[0], rank): order})
    newest = order[-1] if order else None
    return {"last_step": max((r["step"] for r in kept), default=None), "order": order, "report": report[picked],
            "holders": holders.get((picked[0], newest), []), "run_ids": run_ids}


def _run_ids_by_rank(tail: Iterable[Mapping[str, Any]], scanned: Mapping[int, list[tuple[str, Any]]]) -> dict[int, set[str]]:
    """Each rank's run IDs among the records of a file's last megabyte (`tail`, every line parsed)
    and the scan of the part before it (`scanned`, `_scan_file`, whose keys are `(run, attempt)`
    read from every line's start): "" for a line that names none. No line is read again for this
    (WAVE_AE_CONTRACT.md, section 5)."""
    from .evidence import run_of

    found: dict[int, set[str]] = {rank: {key[0] for key in keys} for rank, keys in scanned.items()}
    for record in tail:
        rank = _record_rank(record)
        if rank is not None:
            found.setdefault(rank, set()).add(run_of(record))
    return found


def _several_run_ids(run_ids: Mapping[Path, Mapping[int, set[str]]], order: Iterable[Path]) -> list[dict[str, Any]]:
    """The files of which a rank holds more than one run ID, each as `{"path", "ranks", "run_ids"}`
    (the ranks that do, and the run IDs of those ranks, sorted, null for lines that name none), in
    the order given. Empty when every rank of every file holds one run ID (WAVE_AE_CONTRACT.md,
    section 5)."""
    found = []
    for path in dict.fromkeys(order):
        mixed = {rank: ids for rank, ids in (run_ids.get(path) or {}).items() if len(ids) > 1}
        if mixed:
            ids = sorted(set().union(*mixed.values()))
            found.append({"path": path, "ranks": sorted(mixed), "run_ids": [None if run == "" else run for run in ids]})
    return found


def _run_ids_text(ids: Iterable[str | None]) -> str:
    return ", ".join("no run_id" if run is None else str(run) for run in ids)


def _local_ranks(files: Mapping[int, Path], manifest: Mapping[str, Any] | None, given: bool = False,
                 more: Mapping[int, list[Path]] | None = None, run_id: str | None = None) -> dict[str, Any]:
    """The ranks of a local run, from what the listing reads anyway: the file names, the first
    line and the last megabyte of each file (every whole line of it), the scan of the part before
    the last megabyte (the rank and attempt at each line's start, `_scan_file`), and the
    manifest's `world_size`. No file is parsed whole to count them.

    A file named `<run_id>.rank<N>.jsonl` holds the ranks its lines name (`tensorquill.init`
    writes one such file a rank): every line of it is read for them, the last megabyte parsed and
    the part before it scanned (`_scan_file`, the scan L21 makes anyway; lane AA5). Rank N alone,
    it is rank N's file; others too (XC5, lane Y3, Nov 20, 2026: only the first and last records
    were read, so a row of another rank in between was not seen), it is a file of several ranks
    whose ranks are all named (`every_line`), and the count is settled. When the scan cannot
    read every line, the file is read as before: rank N's when what was read names N alone (then
    `middle_not_read`), else as a file with a name of its own. A file of a name of its own is counted from its first
    and last records, as before. Such a file may hold several ranks: its name and what
    was read name some of them, and only reading it whole would name them all. Its count is
    settled when the manifest's `world_size` equals the ranks seen; otherwise it is not known,
    and `why` says so (the row prints it rather than a count that may be wrong). A file of its
    rank alone whose middle the scan could not read (`middle_not_read`) may hold another rank
    there: its count is settled by the manifest's `world_size` and, with none, is not known
    either. When every file holds its rank alone, the ranks the manifest's `world_size`
    counts that have no file are `missing`, as the store counts a rank its status expects and
    that stored nothing: unknown, never clean. A world size above `MAX_EXPECTED_RANKS` (XC6) is
    not made into a list: the ranks without a file are a count, `beyond`, and are as unknown.

    With `given` (a run given as the path of one file, `discover_runs`), the other ranks' files
    were not looked for: a missing rank is one not read, and `missing_verb` says so.

    `held` gives each file of its own name (or misnamed) the ranks it is seen to hold, and
    `several` the files among them that hold several; `last_steps` the ranks' last steps
    (`_steps_by_rank`) of each file that holds or may hold several, where the row uses them.
    `resolved` has, for each file whose last megabyte shows a rank in more than one attempt (XC4),
    or in one attempt while a newer one is in the part before it (`_hidden_attempts`, L21), that
    rank's last step as `resolve_attempts` keeps it, the file read whole
    (`_rank_across_files`): a late row of a replaced attempt does not move it.

    `more` are a rank's other files (`discover_runs`' `more_files`): read as the others are for
    the count. `split` has, for each rank in `more`, its files read whole (`_rank_across_files`):
    the attempts' order across them, the last step and the files of the newest attempt.
    """
    from .evidence import MAX_EXPECTED_RANKS

    seen: set[int] = set()
    own_name: list[str] = []
    misnamed: list[str] = []
    several: list[Path] = []
    middle_not_read: list[str] = []
    every_line: set[Path] = set()  # files named for a rank, of several ranks, read on every line
    held: dict[Path, list[int]] = {}
    run_ids: dict[Path, dict[int, set[str]]] = {}  # each file's ranks' run IDs, from every line read
    tails: dict[Path, list[dict[str, Any]]] = {}
    read: dict[Path, tuple[dict[str, Any] | None, dict[str, Any] | None]] = {}
    resolved: dict[Path, dict[int, int | None]] = {}
    suspect: list[tuple[int, int, Path]] = []  # files of which a record read here is one `compare` refuses
    split_ranks = {number for number, paths in (more or {}).items() if number in files and paths}
    pairs = [*files.items(), *((number, path) for number, paths in (more or {}).items() for path in paths)]
    for index, (number, path) in enumerate(pairs):
        lines, whole, tail_starts, unfinished = _tail_parts(path)
        read[path] = first, last = _first_record(path), _last_of(lines)  # kept: the row reads them too
        tail = [r for r in map(_record_of, lines) if r is not None]
        # A whole last line with no newline is read by `compare` and refused there when it is not valid; one still
        # being written is not JSON and is left out by both.
        after = _record_of(unfinished) if unfinished.strip() else None
        if not all(_identity_valid(r) for r in (first, *tail, after) if r is not None):
            suspect.append((number, index, path))
        ends = {r for r in (_record_rank(first), _record_rank(last)) if r is not None}
        named = _named_rank(path)
        # Every record read names its rank for a file named for one (XC5). A file of a name of its
        # own is counted from its ends as before: the files never settle its count either way.
        in_tail = {r for r in map(_record_rank, tail) if r is not None} if named is not None else set()
        # The part before the last megabyte, scanned for the attempts (and so the ranks) its lines
        # name (L21). `complete`: every whole line of the file was read, by the scan or the tail.
        # A split rank's file of a name of its own is read whole anyway and not counted by its
        # lines, so it is not scanned: the scan adds no read where it was not made before.
        scan = not whole and (number not in split_ranks or named is not None)
        scanned, complete = _scan_file(path, tail_starts) if scan else ({}, whole)
        run_ids[path] = _run_ids_by_rank(tail, scanned)
        if number not in split_ranks:  # a rank's several files are read whole anyway (`split`)
            by_attempt = _attempts_by_rank(tail)
            restarted = [r for r, attempts in by_attempt.items() if len(attempts) > 1]
            if not whole:
                # L21: an attempt newer than the last megabyte's, in the part before it.
                restarted += [r for r in _hidden_attempts(path, tail_starts, tail, by_attempt, scanned)
                              if r not in restarted]
            if restarted:
                resolved[path] = {r: _rank_across_files([path], r, run_id)["last_step"] for r in restarted}
        # A file named for a rank whose every line was read holds the ranks they name, no more
        # (lane AA5, L21's "1+": a rank file over a megabyte was counted only by the manifest).
        in_middle = set(scanned) if named is not None and complete else set()
        if named is not None and (ends | in_tail | in_middle) <= {named}:
            seen.add(named)
            if not complete:
                middle_not_read.append(path.name)
            continue
        if named is not None and complete:
            # It holds other ranks too, and every one of them is named: the count is theirs, and
            # its evidence file is still one rank's of several (`several`, `shared`).
            # Its rank is counted though no line names it, as `compare` counts it (unknown there).
            here = ends | in_tail | in_middle | {named}
            seen |= here
            held[path] = sorted(here)
            tails[path] = tail
            several.append(path)
            every_line.add(path)
            continue
        here = ends | in_tail | {named if named is not None else number}
        seen |= here
        held[path] = sorted(here)
        tails[path] = tail
        if len(here) > 1:
            several.append(path)
        if named is None:
            own_name.append(path.name)
        else:
            by = "its first and last records name" if not ends <= {named} else "its first record and last megabyte name"
            misnamed.append(f"{path.name} is named for rank {named} and {by} {_rank_list(sorted(ends | in_tail))}, so "
                            "may hold other ranks")
    world = (manifest or {}).get("world_size")
    world = world if isinstance(world, int) and not isinstance(world, bool) and world > 0 else None
    unsettled = bool(own_name or misnamed)
    reason = f"the run manifest says world size {world}"
    if given:
        reason = (f"only {', '.join(sorted(p.name for _, p in pairs))} {'was' if len(pairs) == 1 else 'were'} "
                  f"given, and {reason}")
    missing = {n: reason for n in range(world) if n not in seen} if (
        not unsettled and world is not None and world <= MAX_EXPECTED_RANKS) else {}
    # Above the cap the ranks without a file are counted, never listed (XC6): as unknown as `missing`.
    beyond = world - len(seen) if not unsettled and world is not None and world > MAX_EXPECTED_RANKS else 0
    # `shared`: a lone file read as one run of several ranks, for its ends or for the world size.
    # Not on which rank wrote the last line alone, which changes from one listing to the next.
    # A file read on every line that holds several ranks is shared with its count settled (AA5).
    shared = len(pairs) == 1 and (bool(several) or (unsettled and (world or 1) > 1))
    # Each rank's last step is read only where the row uses it: a file of several ranks in a run
    # of several files, or a lone file read as several ranks. A rank seen in several attempts is
    # where `resolve_attempts` leaves it (XC4).
    last_steps = {path: {**_steps_by_rank(tail), **{r: s for r, s in resolved.get(path, {}).items() if s is not None}}
                  for path, tail in tails.items() if path in several or shared}
    split = {number: _rank_across_files([files[number], *paths], number, run_id)
             for number, paths in (more or {}).items() if number in files and paths}
    for number, across in split.items():  # a split rank's files are read whole: every line's run ID
        for path, runs_here in (across.get("run_ids") or {}).items():
            run_ids.setdefault(path, {}).setdefault(number, set()).update(runs_here)
    found: dict[str, Any] = {"ranks": sorted(seen | set(missing)), "ends": read, "held": held, "several": several,
                             "last_steps": last_steps, "missing": missing, "beyond": beyond, "resolved": resolved,
                             "missing_verb": ("was not read", "were not read") if given else ("has no file", "have no file"),
                             "shared": shared, "every_line": every_line, "split": split,
                             "several_run_ids": _several_run_ids(run_ids, [path for _, path in pairs]),
                             "refused": _refused([path for _, _, path in sorted(suspect, key=lambda item: item[:2])])}
    clauses = []
    if unsettled and world != len(seen):
        if own_name:
            names = ", ".join(own_name[:4]) + (f" and {len(own_name) - 4} more" if len(own_name) > 4 else "")
            clauses.append(f"{names} {'has a name' if len(own_name) == 1 else 'have names'} of "
                           f"{'its' if len(own_name) == 1 else 'their'} own, so may hold several ranks")
        clauses += misnamed[:4] + ([f"{len(misnamed) - 4} more files are named for a rank their records do not hold alone"]
                                   if len(misnamed) > 4 else [])
    if middle_not_read and world is None:
        names = ", ".join(middle_not_read[:4]) + (f" and {len(middle_not_read) - 4} more" if len(middle_not_read) > 4 else "")
        one = len(middle_not_read) == 1
        clauses.append(f"{names} {'is' if one else 'are'} larger than the part of a file the listing reads (the first "
                       f"line and the last megabyte), and the middle of {'it' if one else 'each'} may hold another rank")
    if clauses:
        said = (f"the run manifest says world size {world}" if world is not None
                else "no run manifest says the world size" if manifest is None
                else "the run manifest does not say the world size")
        by = ("the file names and their first lines and last megabytes" if len(own_name) < len(pairs)
              else "the first lines and last megabytes")
        found["why"] = (f"{'; '.join(clauses)}; {by} name {_rank_list(sorted(seen))}, and {said}. How many ranks the run "
                        "has is not known without reading every record (python -m tensorquill compare reads them)")
    elif beyond:
        found["why"] = (f"the run manifest says world size {world:,}, more than the {MAX_EXPECTED_RANKS:,} ranks this "
                        f"listing counts: {_rank_list(sorted(seen))} {'has a file' if len(seen) == 1 else 'have files'}, "
                        f"and the other {beyond:,} are not judged")
    return found


def _identity_valid(record: Mapping[str, Any]) -> bool:
    """Whether a record's identity fields are valid, as `identity.check` decides it (every reader of the records runs
    it): the usual training record is passed at once (`identity.plainly_valid`), any other is checked."""
    if plainly_valid(record):
        return True
    try:
        check_identity(record)
    except MalformedRecordError:
        return False
    return True


# Each file's refusal (`evidence.records_refusal`) by its path, kept while the file is the same (device, inode, size,
# time changed): a refused file is read once in a process, not at every listing (the MCP server lists at each call).
_REFUSALS: dict[str, tuple[tuple[int, int, int, int], str | None]] = {}
_REFUSALS_MOST = 4096
# The most characters of the reason a row carries; `compare` prints it whole.
REFUSED_REASON_CHARS = 300


def _refusal(path: Path) -> str | None:
    """`evidence.records_refusal` of `path`, read once while the file stays the same."""
    from .evidence import records_refusal

    try:
        stat = path.stat()
    except OSError:
        return None
    name, ident = os.path.abspath(path), (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    held = _REFUSALS.get(name)
    if held is not None and held[0] == ident:
        return held[1]
    reason = records_refusal(path)
    _REFUSALS.pop(name, None)
    if len(_REFUSALS) >= _REFUSALS_MOST:
        _REFUSALS.pop(next(iter(_REFUSALS)))
    _REFUSALS[name] = (ident, reason)
    return reason


def _refused(suspect: list[Path]) -> dict[str, Any] | None:
    """Of the files in which the listing read a record `compare` refuses, given in the order `compare` reads them (by
    rank number, then a rank's own file before its others), the first that the readers refuse when they read it whole:
    `{"path", "reason"}`, the reason in their words (`evidence.records_refusal`, a line at a time, once while the file
    stays the same), cut to `REFUSED_REASON_CHARS` with "..." where it is longer; None for none.

    Only the records the listing reads are looked at first (a file's first line, its last megabyte and a last line with
    no newline), so a record that is not valid in the middle of a file larger than a megabyte is not seen here:
    `compare` and `python -m tensorquill` still refuse that file, and the row reads as if that record were valid."""
    for path in suspect:
        reason = _refusal(path)
        if reason is not None:
            cut = reason if len(reason) <= REFUSED_REASON_CHARS else reason[:REFUSED_REASON_CHARS - 3] + "..."
            return {"path": str(path), "reason": cut}
    return None


def _rank_list(ranks: list[int]) -> str:
    return f"rank{'s' if len(ranks) != 1 else ''} {', '.join(map(str, ranks))}"


def _named_rank(path: Path) -> int | None:
    """N for a file named `<anything>.rank<N>.jsonl` (or a second writer's
    `<anything>.rank<N>.<pid>.jsonl`), as `tensorquill.init` names them (`sink.records_file_parts`)."""
    parts = records_file_parts(path)
    return None if parts is None else parts[1]
