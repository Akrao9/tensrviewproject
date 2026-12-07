"""Finding runs: every run at a folder of local files, a server's store, one run folder of a store or one records
file (`discover_runs`; a run kept both ways is one), the runs of a folder as `tensorquill.init` writes them, newest
first (`records_folder_runs`, which the command line uses to place a folder it is given), one run by ID or name for
`compare` (`find_run`, which raises `RunLookupError` or `AmbiguousRunName`), and, for a run not found, the files
of which a rank holds it among other run IDs (`files_holding_run`). `DEFAULT_SOURCE` is the folder read when none
is given.

Divided out of `runs.py` on Dec 6, 2026, moved without a change: `tensorquill.runs` still gives every name
defined here. `compare` reads `files_holding_run` as an attribute
of `runs`, so a test that replaces it there still reaches `compare`.

Imports: the standard library and, of the package, `manifest`, `sink`, `runs_scan` and `runs_ranks`, and `evidence`
inside `_is_run_folder` and `records_folder_runs`. It must not import `runs` or the `runs_*` modules that import
it, nor `evidence` at its top: `evidence` imports `runs` at its top.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import manifest as _manifest
from .sink import (
    GZIP_SUFFIX,
    RECORDS_SUFFIX,
    is_gzip_records,
    is_records_path,
    other_form,
    records_file_parts,
    records_stem,
    writers_of,
)
from .runs_scan import _first_record, _tail_from, _scan_file, _last_record, _record_of
from .runs_ranks import _run_ids_by_rank, _several_run_ids, _named_rank


DEFAULT_SOURCE = "tensorquill-out"  # where `tensorquill.init` writes without a sink


class RunLookupError(ValueError):
    """A run named by ID or name was not found, or cannot be read for a comparison."""


class AmbiguousRunName(RunLookupError):
    """A name fits several runs. Never guessed around: the message lists their IDs."""


# --- Finding the runs ---------------------------------------------------------------------


def _rank_of_file(path: Path, first: Mapping[str, Any] | None) -> int:
    named = _named_rank(path)
    if named is not None:
        return named
    value = (first or {}).get("rank")
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _is_run_folder(folder: Path) -> bool:
    # `rank=<n>` read as the evidence readers read it, ASCII digits only (lane X5, DET-17: any
    # folder whose name began `rank=` made a run folder here).
    from .evidence import rank_number

    try:
        if (folder / _manifest.STORE_MANIFEST).is_file() or (folder / "watchdog.json").is_file():
            return True
        with os.scandir(folder) as entries:  # closed here: `any` may stop before the iterator ends
            return any(entry.is_dir() and rank_number(entry.name) is not None for entry in entries)
    except OSError:
        return False


def _store_runs(runs_folder: Path) -> list[dict[str, Any]]:
    found = []
    try:
        with os.scandir(runs_folder) as listed:
            entries = sorted(listed, key=lambda entry: entry.name)
    except OSError:
        return []
    for entry in entries:
        folder = Path(entry.path)
        if _is_run_folder(folder):  # False for a file and for a link that cannot be followed
            found.append({"run_id": entry.name, "source": "store", "path": folder,
                          "manifest": _manifest.find_manifest(folder, entry.name)})
    return found


def _local_runs(folder: Path, files: Iterable[Path] | None = None) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}

    def entry(run_id: str) -> dict[str, Any]:
        # `files_given`: the run is the file given, and its other ranks' files were not looked for.
        return by_id.setdefault(run_id, {"run_id": run_id, "source": "local", "path": None, "files": {},
                                         "manifest": None, **({"files_given": True} if files is not None else {})})

    # A file given alone brings its rank's other writers' files with it (`sink.writers_of`), so a
    # rank of two writers is never read as the one file given.
    given = None if files is None else list(dict.fromkeys(p for path in files for p in writers_of(path)))
    listed = sorted([*folder.glob(f"*{RECORDS_SUFFIX}"), *folder.glob(f"*{GZIP_SUFFIX}")]) if given is None else given
    for path in listed:
        if not path.is_file():
            continue
        # Only when the folder is listed: a gzip file given by name is read, as `build_evidence` of it reads it.
        twin = other_form(path) if given is None and is_gzip_records(path) else None
        if twin is not None and twin.is_file():
            # The same file in both forms (`x.rank0.jsonl` and `x.rank0.jsonl.gz`): the plain one is read,
            # this one is listed beside it and never merged with it (`sink.resolve_records_path`).
            parts = records_file_parts(path)
            if parts is not None:
                run_id = _manifest.run_id_of_file(path) or parts[0]
                entry(run_id).setdefault("other_forms", {}).setdefault(parts[1], []).append(path)
                continue
        parts = records_file_parts(path)
        if parts is not None and parts[2] is not None:
            # `<run_id>.rank<N>.<pid>.jsonl`: a second process that wrote rank N of the run at once
            # with the first (`sink.JsonlSink`). Kept apart, never read as a restart of the rank.
            entry(parts[0]).setdefault("other_writers", {}).setdefault(parts[1], []).append(path)
            continue
        first = None
        run_id = _manifest.run_id_of_file(path)
        if run_id is None:  # a file with a name of its own: its records say whose it is
            first = _first_record(path)
            run_id = str(first["run_id"]) if first and first.get("run_id") else records_stem(path)
        found = entry(run_id)
        rank = _rank_of_file(path, first)
        if found["files"].setdefault(rank, path) != path:  # another file of this rank: kept, never left out
            found.setdefault("more_files", {}).setdefault(rank, []).append(path)
    if files is None:
        for path in sorted(folder.glob(f"*{_manifest.MANIFEST_SUFFIX}")):
            # A manifest whose rank 0 has not written a record yet is still a run that started.
            entry(path.name[: -len(_manifest.MANIFEST_SUFFIX)])
    for run_id, found in by_id.items():
        ranks = sorted(found["files"])
        found["path"] = found["files"][ranks[0]] if ranks else folder / f"{run_id}{_manifest.MANIFEST_SUFFIX}"
        found["manifest"] = _manifest.find_manifest(folder / f"{run_id}{_manifest.MANIFEST_SUFFIX}", run_id)
    return [by_id[run_id] for run_id in sorted(by_id)]


def _once(local: list[dict[str, Any]], stored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The runs of one folder that holds local files and a store, each run once (lane V4,
    CLI-21: a run kept both ways was listed twice). The run ID is the identity. A run with
    local records is read from them, as `find_run` always read it, since they hold every record;
    the entry says where its store copy is (`also_in_store`). A run whose local side is only
    its manifest is read from the store, with the local manifest when the store has none."""
    kept = list(local)
    by_id = {run["run_id"]: index for index, run in enumerate(kept)}
    for run in stored:
        index = by_id.get(run["run_id"])
        if index is None:
            kept.append(run)
        elif kept[index]["files"]:
            kept[index]["also_in_store"] = run["path"]
        else:
            mine = kept[index]
            kept[index] = {**run, "manifest": run["manifest"] or mine["manifest"], "also_local": mine["path"]}
    return kept


def discover_runs(source: str | Path) -> list[dict[str, Any]]:
    """Every run at `source`, each as `{"run_id", "source", "path", "manifest"}` (and `files`,
    a `.jsonl` file per rank, for local files). `source` is a folder of local files, a
    server's store (the folder that holds `runs/`, or `runs/` itself), one run folder of a
    store, or one `.jsonl` file. A folder may hold local files and a store both; a run kept both
    ways is one entry (`_once`).

    `files` keeps one file a rank. A rank whose records are in several files (a restart that
    wrote a file of a name of its own) has the others in `more_files`, by rank, so no file is
    left out (lane V4, CLI-13). A rank that two processes wrote at once has the second
    process's `<run_id>.rank<N>.<pid>.jsonl` files in `other_writers`, by rank (`sink.JsonlSink`),
    never in `more_files`: they are not a restart of the rank. A file given alone brings them."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"{source} does not exist: nothing to list")
    if source.is_file():
        if not is_records_path(source):
            raise ValueError(f"{source} is not a folder of runs or a .jsonl capture (or a .jsonl.gz one)")
        return _local_runs(source.parent, [source])
    if (source / "runs").is_dir() and not _is_run_folder(source):
        return _once(_local_runs(source), _store_runs(source / "runs"))
    if _is_run_folder(source):  # one run of a store
        folder = source.resolve()
        return [{"run_id": folder.name, "source": "store", "path": source,
                 "manifest": _manifest.find_manifest(source, folder.name)}]
    return _once(_local_runs(source), _store_runs(source))


def records_folder_runs(folder: str | Path) -> list[dict[str, Any]] | None:
    """The runs of a folder of records files as `tensorquill.init` writes them (`tensorquill-out/`), newest
    first, each as `discover_runs` gives a local run, with at least one records file; or None when `folder`
    is not such a folder: not a folder, a folder that holds a store's `runs/`, a store's `runs/` folder (one
    that holds a run folder), a run folder of a store or a `rank=<n>` folder in one, or a folder with no
    records file of a run directly in it.

    The newest run is the one written to last: the one whose latest attempt started last, read from the
    `attempt` (its `init`'s start, in Unix milliseconds) on the last record of each of its files, and for a
    run whose files' last records give none (a torn last line), the time its files were last changed; a tie
    goes to the files changed last. It is not the order `list_runs` shows, which is by the time a run first
    started (the manifest keeps the first start's `created_at` when a run is resumed): a run started early and
    resumed after a later one is listed first there and is the newest here."""
    from .evidence import rank_number

    folder = Path(folder)
    try:
        if not folder.is_dir() or (folder / "runs").is_dir() or _is_run_folder(folder):
            return None
        if rank_number(folder.resolve().name) is not None:
            return None
        with os.scandir(folder) as entries:  # closed here: `any` may stop before the iterator ends
            if any(entry.is_dir() and _is_run_folder(Path(entry.path)) for entry in entries):
                return None  # a store's `runs/` folder, whose folders are runs
        runs = [run for run in _local_runs(folder) if run["files"]]
    except OSError:
        return None
    if not runs:
        return None

    def newest(run: dict[str, Any]) -> tuple[float, float]:
        written, attempt = 0.0, None
        for path in run["files"].values():
            try:
                written = max(written, path.stat().st_mtime)
            except OSError:
                pass
            try:
                found = (_last_record(path) or {}).get("attempt")
            except Exception:  # noqa: BLE001  a last line that cannot be read: the files' time decides
                found = None
            if isinstance(found, int) and not isinstance(found, bool) and found > 0:
                attempt = found if attempt is None else max(attempt, found)
        return (attempt / 1000.0 if attempt is not None else written), written

    return sorted(runs, key=newest, reverse=True)


def find_run(source: str | Path, wanted: str, project: str | None = None,
             runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The run at `source` whose run ID is `wanted`, or else the one run named `wanted`.

    The run ID is the identity, so an exact ID wins whatever the project. A name is a label
    and may repeat: `project` narrows the search to one project, and a name that still fits
    several runs raises `AmbiguousRunName` (a `RunLookupError`) with their IDs. A run kept both as local files and in
    a store under one folder is read from the local files, which hold every record.
    """
    runs = discover_runs(source) if runs is None else runs
    by_id = [run for run in runs if run["run_id"] == wanted]
    if by_id:
        return next((run for run in by_id if run["source"] == "local"), by_id[0])
    blocks = [(run, _manifest.run_block(run["run_id"], run["manifest"])) for run in runs]
    named = [(run, block) for run, block in blocks
             if block["name"] == wanted and (project is None or block["project"] == project)]
    ids = sorted({run["run_id"] for run, _ in named})
    within = f" in project {project!r}" if project is not None else ""
    if len(ids) > 1:
        listed = ", ".join(f"{run['run_id']} (project {block['project']})"
                           for run, block in sorted(named, key=lambda item: item[0]["run_id"]))
        raise AmbiguousRunName(
            f"the name {wanted!r} fits {len(ids)} runs{within} at {source}: {listed}. "
            "A name is a label and may repeat; give the run ID."
        )
    if not named:
        known = ", ".join(f"{run['run_id']}" + (f" ({block['name']})" if block["name"] != run["run_id"] else "")
                          for run, block in blocks[:20]) or "none"
        raise RunLookupError(f"no run with the ID or name {wanted!r}{within} at {source}. Runs there: {known}")
    return next((run for run, _ in named if run["source"] == "local"), named[0][0])


def files_holding_run(source: str | Path, wanted: str) -> list[dict[str, Any]]:
    """The local files at `source` of which a rank holds `wanted` among more than one run ID, each
    as `{"path", "ranks", "run_ids"}` (`_several_run_ids`): where a run that is not found by its
    ID may be (WAVE_AE_CONTRACT.md, section 5). Every line of each file is read for its run ID, as
    the listing reads it (the last megabyte parsed and the scan of the part before it). Only for a
    run not found, so a lookup that finds its run reads nothing more. Never raises."""
    try:
        found_runs = discover_runs(source)
    except (OSError, ValueError):
        return []
    paths: list[Path] = []
    for run in found_runs:
        if run.get("source") != "local":
            continue
        paths += list((run.get("files") or {}).values())
        paths += [path for more in (run.get("more_files") or {}).values() for path in more]
    run_ids: dict[Path, dict[int, set[str]]] = {}
    for path in dict.fromkeys(paths):
        lines, whole, tail_starts = _tail_from(path)
        tail = [r for r in map(_record_of, lines) if r is not None]
        scanned = _scan_file(path, tail_starts)[0] if not whole else {}
        run_ids[path] = _run_ids_by_rank(tail, scanned)
    return [item for item in _several_run_ids(run_ids, paths) if wanted in item["run_ids"]]
