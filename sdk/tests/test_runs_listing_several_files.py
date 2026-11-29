"""The run listing of a rank whose records are in several files, a store or a compact evidence file: the
attempts are ordered as `compare` orders them, a copy is read once, `rank=<n>` folders are read by one
rule, a compact evidence file is read, a store run with no judged rank is unknown, and a run kept both
ways is listed once.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import tensorquill
from tensorquill import compare as cmp
from tensorquill import evidence as ev
from tensorquill import runs as runs_module
from tensorquill.sink import write_end_marker


# --------------------------------------------------------------------------------------------------
# Lane X5 (wave X): the run listing, the MCP server and the compact file, one test or more for
# each row it fixes.
#
# - CLI-13, open part: `runs` reads every record of a rank whose records are in several files, so
#   an attempt seen only in the middle of a file orders the attempts as `compare` orders them
#   (contract 1), and the `end` cell is taken from the file of the rank's newest attempt.
# - DET-17, open part: `manifest.py`, `runs.py` and `mcp_server.py` read `rank=<n>` folder names
#   with `evidence.rank_number` (ASCII digits only).
#
# The records are built here, so nothing depends on another lane's test file.
# --------------------------------------------------------------------------------------------------


RUN = "lane-x5"


def rows(attempt: int, steps: range, first_ts: float, *, rank: int = 0, run: str = RUN) -> list[dict[str, Any]]:
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step, "ts": first_ts + at,
             "layers": {}, "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "lr": [0.1]}
            for at, step in enumerate(steps)]


def write(path: Path, records: list[dict[str, Any]], *, tail: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + tail, encoding="utf-8")
    return path


def only_row(folder: Path) -> dict[str, Any]:
    (row,) = tensorquill.list_runs(folder)
    return row


# --- CLI-13 -----------------------------------------------------------------------------------
#
# One run and rank in two files. In `one.jsonl` attempt B is seen only in the middle: A, then B,
# then C. `two.jsonl` holds B's later rows. Every record: the order is A, B, C (one file orders
# all three), C replaces B from step 25, and the run ends at C's step 34. From the files' first
# and last records only, B is not seen in `one.jsonl`, so the order went by `ts` (A, C, B), B was
# taken as the newest, and the row said 99.

A, B, C = 900, 500, 2


def mid_file_case(folder: Path, first: str = "one.jsonl", second: str = "two.jsonl") -> tuple[Path, Path]:
    one = write(folder / first, rows(A, range(0, 60), 1000.0) + rows(B, range(20, 30), 3000.0)
                + rows(C, range(25, 35), 1500.0))
    two = write(folder / second, rows(B, range(30, 100), 3010.0))
    return one, two


def test_cli13_an_attempt_seen_only_mid_file_orders_the_attempts_as_compare_does(tmp_path):
    folder = tmp_path / "out"
    mid_file_case(folder)
    assert cmp.open_run(RUN, folder)["last_step"] == 34
    assert only_row(folder)["last_step"] == 34


def test_cli13_the_listing_agrees_with_compare_whichever_file_sorts_first(tmp_path):
    for first, second in (("one.jsonl", "two.jsonl"), ("z-one.jsonl", "a-two.jsonl")):
        folder = tmp_path / first
        mid_file_case(folder, first, second)
        assert only_row(folder)["last_step"] == cmp.open_run(RUN, folder)["last_step"] == 34


def test_cli13_a_copy_a_torn_line_and_files_that_disagree_read_as_compare_reads_them(tmp_path):
    # A copy of a file is read once.
    copy = tmp_path / "copy"
    one, _ = mid_file_case(copy)
    (copy / "one.bak.jsonl").write_bytes(one.read_bytes())
    assert only_row(copy)["last_step"] == cmp.open_run(RUN, copy)["last_step"] == 34
    # A torn line in the middle of a file (a killed writer, then a restart) is left out.
    torn = tmp_path / "torn"
    write(torn / "one.jsonl", rows(A, range(0, 60), 1000.0), tail='{"run_id": "lane-x5", "step": 7')
    with (torn / "one.jsonl").open("a") as file:
        file.write("\n" + "".join(json.dumps(r) + "\n" for r in rows(B, range(20, 30), 3000.0) + rows(C, range(25, 35), 1500.0)))
    write(torn / "two.jsonl", rows(B, range(30, 100), 3010.0))
    assert only_row(torn)["last_step"] == cmp.open_run(RUN, torn)["last_step"] == 34
    # Files that disagree on the order (here only through the attempt in the middle): by number,
    # and the row says so, as compare does.
    disagree = tmp_path / "disagree"
    write(disagree / "one.jsonl", rows(900, range(0, 10), 1000.0) + rows(2, range(5, 8), 2000.0)
          + rows(900, range(10, 12), 2100.0))
    write(disagree / "two.jsonl", rows(2, range(15, 20), 3000.0) + rows(900, range(12, 13), 4000.0))
    opened = cmp.open_run(RUN, disagree)
    row = only_row(disagree)
    assert opened["read_from"]["attempt_order"] == "numeric"
    assert row["last_step"] == opened["last_step"] == 12
    assert "disagree" in json.dumps(row)


def test_cli13_the_end_cell_is_the_newest_attempts_file(tmp_path):
    # The first file by name is the old attempt's, never closed; the resume's file closed.
    folder = tmp_path / "out"
    write(folder / "a-old.jsonl", rows(1, range(0, 50), 1000.0))
    new = write(folder / "b-new.jsonl", rows(2, range(20, 40), 2000.0))
    assert write_end_marker(new, run_id=RUN, rank=0, attempt=2)
    row = only_row(folder)
    assert row["last_step"] == 39
    assert row["end"]["state"] == "closed" and row["end"]["closed_ranks"] == [0]

    # The other way round: the old attempt's file closed (a raised session), the newest did not.
    other = tmp_path / "other"
    old = write(other / "a-old.jsonl", rows(1, range(0, 50), 1000.0))
    write(other / "b-new.jsonl", rows(2, range(20, 40), 2000.0))
    assert write_end_marker(old, run_id=RUN, rank=0, attempt=1, exception=RuntimeError())
    end = only_row(other)["end"]
    assert end["state"] == "not_closed" and end["not_closed_ranks"] == [0] and "raised_ranks" not in end
    assert "b-new.jsonl" in end["detail"]

    # A copy beside the newest attempt's file has no marker of its own: the marker of the file
    # the newest attempt wrote still says the rank closed.
    copy = tmp_path / "copy"
    closed = write(copy / f"{RUN}.rank0.jsonl", rows(1, range(0, 30), 1000.0))
    assert write_end_marker(closed, run_id=RUN, rank=0, attempt=1)
    (copy / "x.bak.jsonl").write_bytes(closed.read_bytes())
    assert only_row(copy)["end"]["state"] == "closed"
    # The same with the copy's name sorting first: its lines are read and the closed file's are
    # then read once, but the closed file still holds the newest attempt.
    flipped = tmp_path / "flipped"
    closed = write(flipped / f"{RUN}.rank0.jsonl", rows(1, range(0, 30), 1000.0))
    assert write_end_marker(closed, run_id=RUN, rank=0, attempt=1)
    (flipped / "a.bak.jsonl").write_bytes(closed.read_bytes())
    assert sorted(p.name for p in runs_module.discover_runs(flipped)[0]["files"].values())[0] == "a.bak.jsonl"
    assert only_row(flipped)["end"]["state"] == "closed"


# --- DET-17 -----------------------------------------------------------------------------------
#
# `rank=<n>` is ASCII digits, as the server writes it (`server/src/storage.rs`) and as the
# evidence readers read it (`evidence.rank_number`). `rank=٣` (Arabic-Indic three) passed
# `isdecimal()` in these modules and was read as rank 3; `²` and `--1` already failed it.

STRAY = ["rank=٣", "rank=²", "rank=--1", "rank=+1", "rank= 1", "rank=x"]


def test_det17_every_module_reads_rank_folders_with_the_evidence_readers_parser(tmp_path):
    from tensorquill import manifest as manifest_module
    from tensorquill import mcp_server
    from tensorquill.evidence import rank_number

    for name in [*STRAY, "rank=3", "rank=0"]:
        folder = tmp_path / "runs" / "r" / name
        folder.mkdir(parents=True)
        is_rank = rank_number(name) is not None
        # The manifest of a rank folder is its run folder's; any other folder's is its own.
        (where,) = manifest_module.manifest_candidates(folder)
        assert where == (folder.parent if is_rank else folder) / manifest_module.STORE_MANIFEST, name
        # The MCP server started on a rank folder reads that rank of its run folder.
        kind, path, rank = mcp_server.Source(folder).locate()
        assert (kind, path, rank) == (("store", folder.parent, rank_number(name)) if is_rank else ("store", folder, None)), name
        # A folder that holds only such a folder is a run folder only for a real rank folder.
        lone = tmp_path / "lone" / name.replace("=", "_") / "runid"
        (lone / name).mkdir(parents=True)
        assert runs_module._is_run_folder(lone) is is_rank, name
        shutil.rmtree(folder)


def test_det17_a_store_with_a_stray_rank_folder_is_not_listed_as_a_run(tmp_path):
    store = tmp_path / "store" / "runs"
    (store / "real" / "rank=0").mkdir(parents=True)
    (store / "stray" / "rank=٣").mkdir(parents=True)
    assert [run["run_id"] for run in runs_module.discover_runs(tmp_path / "store")] == ["real"]


# --------------------------------------------------------------------------------------------------
# Lane V4 (wave V): the run listing and `compare`, one test or more for each row it fixes.
#
# - E4: an observation in a file of several ranks does not make the run `unhealthy`.
# - E7 / CLI-12: the listing reads the compact evidence file `--compact` writes.
# - CLI-09: a store run with no judged rank lists its incidents as unknown, not as none.
# - CLI-13: two files of one run and rank are both kept, read and named.
# - CLI-21: a run kept as local files and in a store under one folder is listed once.
#
# The records are built here, so nothing depends on another lane's test file.
# --------------------------------------------------------------------------------------------------


SPIKED = "blocks.1.weight"


def records(steps: int | range, *, run: str, rank: int = 0, attempt: int = 1, spike: int | None = None,
            drift_from: int | None = None) -> list[dict]:
    """Step records of a small dense model. `spike` multiplies one parameter's gradient norm by
    60 at that step; `drift_from` moves the loss away from step on, for part 4."""
    out = []
    for step in (range(steps) if isinstance(steps, int) else steps):
        wobble = 1.0 + 0.05 * math.sin(step * 0.7)
        grads = {f"blocks.{block}.weight": 0.2 * wobble * (block + 1) for block in range(3)}
        if spike is not None and step == spike:
            grads[SPIKED] *= 60.0
        loss = 2.0 * wobble + (5.0 + step if drift_from is not None and step >= drift_from else 0.0)
        out.append({
            "schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step,
            "ts": 1.7e9 + attempt * 1e5 + step,
            "layers": {f"blocks.{block}": {"mean": wobble, "std": 2 * wobble} for block in range(3)},
            "grad_norm": math.sqrt(sum(v * v for v in grads.values())), "grad_norms": grads,
            "lr": [1e-3], "scalars": {"loss": loss},
        })
    return out


def manifest(folder: Path, run_id: str, **fields) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{run_id}.run.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run_id, "project": "p", "name": run_id, "created_at": "2026-11-17T10:00:00Z",
        **fields}))


def store_rank(root: Path, run_id: str, ranks: tuple[int, ...]) -> Path:
    """A run folder of a store whose ranks have no report: their parts are read and judged."""
    folder = root / "runs" / run_id
    for rank in ranks:
        parts = folder / f"rank={rank}" / "attempt=1"
        parts.mkdir(parents=True)
        (parts / "part-0-299.parquet").write_bytes(b"read through load_records, which the test stands in for")
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "summary": "finished", "world_size": len(ranks),
        "ranks": [{"rank": rank, "state": "finished", "last_step": 199} for rank in ranks]}))
    (folder / "run.json").write_text(json.dumps({"run_id": run_id, "project": "p", "name": run_id}))
    return folder


# --- E4 ---------------------------------------------------------------------------------------


def evidence_of(rows: list[dict], *, add: list[dict] = ()) -> dict:
    found = ev.build_evidence(rows)
    found["incidents"] = list(found["incidents"]) + [dict(i) for i in add]
    return found


OBSERVATION = {"kind": "memory_pressure", "step": 10, "class": "observation", "device": "cuda:0", "reserved_fraction": 0.97}
INVARIANT = {"kind": "non_finite", "step": 12, "class": "invariant", "layers": ["blocks.2"], "gradients": []}


def mixed_run(folder: Path, *, shared_adds: list[dict], rank2_spike: bool = False) -> None:
    """A shared file holding ranks 0 and 1 (with one rank's evidence file beside it) and rank 2's
    own file, judged clean unless `rank2_spike`."""
    zero, one = records(60, run="mixed", rank=0), records(60, run="mixed", rank=1)
    shared = write(folder / "shared.jsonl", [r for pair in zip(zero, one) for r in pair])
    ev.write_evidence(evidence_of(zero, add=shared_adds), shared.with_suffix(".evidence.json"))
    own = write(folder / "mixed.rank2.jsonl", records(60, run="mixed", rank=2, spike=40 if rank2_spike else None))
    ev.write_evidence(ev.build_evidence(own), own.with_suffix(".evidence.json"))
    manifest(folder, "mixed", world_size=3)


def test_e4_an_observation_in_a_file_of_several_ranks_does_not_make_the_run_unhealthy(tmp_path):
    assert ev.incident_class(OBSERVATION["kind"]) == "observation"
    mixed_run(tmp_path / "out", shared_adds=[OBSERVATION])
    (row,) = tensorquill.list_runs(tmp_path / "out")
    assert row["incidents"] == {"observation": 1}
    # Ranks 0 and 1 are not judged, so the run is unknown; an observation never makes it unhealthy.
    assert row["run_state"] == "unknown"


def test_e4_an_invariant_in_a_file_of_several_ranks_still_makes_the_run_unhealthy(tmp_path):
    assert ev.incident_class(INVARIANT["kind"]) == "invariant"
    mixed_run(tmp_path / "out", shared_adds=[INVARIANT])
    (row,) = tensorquill.list_runs(tmp_path / "out")
    assert row["run_state"] == "unhealthy" and row["incidents"].get("invariant") == 1


def test_e4_a_rank_already_judged_unhealthy_stays_so_beside_a_shared_observation(tmp_path):
    mixed_run(tmp_path / "out", shared_adds=[OBSERVATION], rank2_spike=True)
    (row,) = tensorquill.list_runs(tmp_path / "out")
    assert row["run_state"] == "unhealthy"
    assert row["incidents"] == {"anomaly": 1, "observation": 1}


# --- E7 / CLI-12 ------------------------------------------------------------------------------


def compact_beside(records_file: Path, evidence: dict) -> Path:
    from tensorquill import compact

    return compact.write_compact(evidence, records_file.with_suffix(".evidence.json"))


def test_e7_a_run_with_only_the_compact_evidence_file_is_listed_from_it(tmp_path):
    folder = tmp_path / "out"
    path = write(folder / "c.rank0.jsonl", records(60, run="c", spike=40))
    written = compact_beside(path, ev.build_evidence(path))
    assert written.name == "c.rank0.evidence.compact.json" and not path.with_suffix(".evidence.json").exists()
    (row,) = tensorquill.list_runs(folder)
    assert row["evidence"]["state"] == "current" and row["evidence"].get("compact") is True
    assert row["evidence"]["path"] == str(written)
    assert row["first_incident"] == {"kind": "grad_spike", "step": 40} and row["run_state"] == "unhealthy"


def test_e7_each_rank_of_a_run_of_several_ranks_is_read_from_its_compact_evidence_file(tmp_path):
    folder = tmp_path / "out"
    for rank in (0, 1):
        path = write(folder / f"c.rank{rank}.jsonl", records(60, run="c", rank=rank, spike=40 if rank else None))
        compact_beside(path, ev.build_evidence(path))
    manifest(folder, "c", world_size=2)
    (row,) = tensorquill.list_runs(folder)
    assert row["evidence"]["judged_ranks"] == 2 and row["evidence"]["unknown_ranks"] == 0
    assert row["run_state"] == "unhealthy" and row["ranks_with_incidents"] == [1]


def test_e7_when_both_evidence_files_are_beside_the_records_the_newer_is_read_and_the_full_one_on_a_tie(tmp_path):
    folder = tmp_path / "out"
    path = write(folder / "c.rank0.jsonl", records(60, run="c", spike=40))
    full = path.with_suffix(".evidence.json")
    ev.write_evidence(ev.build_evidence(path), full)  # shows the spike
    small = compact_beside(path, ev.build_evidence(records(60, run="c")))  # clean
    base = path.stat().st_mtime
    os.utime(full, (base, base + 10))
    os.utime(small, (base, base + 20))
    (row,) = tensorquill.list_runs(folder)
    assert row["evidence"]["path"] == str(small) and row["incidents"] == {}
    os.utime(small, (base, base + 5))
    (row,) = tensorquill.list_runs(folder)
    assert row["evidence"]["path"] == str(full) and row["incidents"] == {"anomaly": 1}
    os.utime(small, (base, base + 10))
    (row,) = tensorquill.list_runs(folder)
    assert row["evidence"]["path"] == str(full)


# --- CLI-09 -----------------------------------------------------------------------------------


def test_cli09_a_store_run_with_no_judged_rank_lists_its_incidents_as_unknown(tmp_path):
    root = tmp_path / "store"
    store_rank(root, "solo", (0,))  # no report: nothing judged
    store_rank(root, "pair", (0, 1))
    rows = {row["run_id"]: row for row in tensorquill.list_runs(root)}
    for run_id in ("solo", "pair"):
        row = rows[run_id]
        assert row["evidence"]["judged_ranks"] == 0
        assert row["incidents"] is None and row["first_incident"] is None
    text = runs_module.listing_text(list(rows.values()), root)
    assert " none " not in text and "?" in text


def test_cli09_a_store_run_with_no_judged_rank_still_lists_the_status_incidents_and_says_ranks_are_not_judged(tmp_path):
    root = tmp_path / "store"
    folder = store_rank(root, "pair", (0, 1))
    status = json.loads((folder / "watchdog.json").read_text())
    status["duplicate_batches"] = {"step": 5, "ranks": [0, 1], "pairs": 1}
    (folder / "watchdog.json").write_text(json.dumps(status))
    (row,) = tensorquill.list_runs(root)
    assert row["evidence"]["judged_ranks"] == 0
    assert row["incidents"] and sum(row["incidents"].values()) == 1
    assert row.get("rank_incidents_not_known") is True
    assert "not judged" in runs_module._incidents_text(row)


# --- CLI-13 -----------------------------------------------------------------------------------


def test_cli13_two_files_of_one_run_and_rank_are_both_kept_and_the_listing_names_them(tmp_path):
    folder = tmp_path / "custom"
    first = write(folder / "first-try.jsonl", records(3, run="cli13", attempt=1))
    second = write(folder / "second-try.jsonl", records(5, run="cli13", attempt=2))
    (found,) = runs_module.discover_runs(folder)
    kept = [found["files"][0], *found.get("more_files", {}).get(0, [])]
    assert sorted(kept) == [first, second]
    (row,) = tensorquill.list_runs(folder)
    # The later attempt replaced the earlier one from step 0 (`resolve_attempts` on the files' ends).
    assert row["last_step"] == 4
    said = json.dumps(row)
    assert "first-try.jsonl" in said and "second-try.jsonl" in said


def test_cli13_compare_reads_every_file_of_a_rank_and_resolves_the_attempts_across_them(tmp_path):
    folder = tmp_path / "custom"
    write(folder / "a-first.jsonl", records(300, run="resumed", attempt=1, spike=250))
    write(folder / "b-second.jsonl", records(range(100, 200), run="resumed", attempt=2))
    other = write(tmp_path / "other" / "clean.jsonl", records(300, run="clean"))
    opened = cmp.open_run("resumed", folder)
    assert opened["last_step"] == 199
    # The spike at 250 was rolled back: it is not the run's.
    assert not [i for i in opened["evidence"]["incidents"] if i.get("kind") == "grad_spike"]
    result = tensorquill.compare_runs("resumed", str(other), source=folder)
    assert result["divergence"]["runs"]["a"]["last_step"] == 199


def test_cli13_the_files_are_read_the_same_whichever_sorts_first(tmp_path):
    seen = []
    for first, second in (("a-first.jsonl", "b-second.jsonl"), ("b-first.jsonl", "a-second.jsonl")):
        folder = tmp_path / first
        write(folder / first, records(300, run="resumed", attempt=1, spike=250))
        write(folder / second, records(range(100, 200), run="resumed", attempt=2))
        opened = cmp.open_run("resumed", folder)
        seen.append((opened["last_step"], sorted(i["kind"] for i in opened["evidence"]["incidents"])))
    assert seen[0] == seen[1] == (199, [])


def test_cli13_a_copy_of_a_rank_file_is_read_once_not_as_a_repeat(tmp_path):
    folder = tmp_path / "out"
    path = write(folder / "x.rank0.jsonl", records(60, run="x"))
    (folder / "x.bak.jsonl").write_bytes(path.read_bytes())
    (found,) = runs_module.discover_runs(folder)
    assert found.get("more_files")  # both files are kept
    opened = cmp.open_run("x", folder)
    assert opened["last_step"] == 59
    assert not [i for i in opened["evidence"]["incidents"] if i.get("kind") == "repeated_steps"]
    part = tensorquill.compare_runs("x", str(write(tmp_path / "o" / "y.jsonl", records(60, run="y"))), source=folder)
    assert part["divergence"]["runs"]["a"]["records"] == 60
    # A step written twice within one file is still a repeat.
    twice = write(tmp_path / "t" / "t.rank0.jsonl", records(60, run="t") + records(range(30, 31), run="t"))
    assert [i["kind"] for i in cmp.open_run(twice)["evidence"]["incidents"]] == ["repeated_steps"]


def test_cli13_a_copy_of_one_ranks_file_in_a_run_of_several_ranks_is_read_once(tmp_path):
    folder = tmp_path / "out"
    write(folder / "two.rank0.jsonl", records(60, run="two"))
    one = write(folder / "two.rank1.jsonl", records(60, run="two", rank=1))
    (folder / "two-copy.jsonl").write_bytes(one.read_bytes())
    manifest(folder, "two", world_size=2)
    opened = cmp.open_run("two", folder)
    assert opened["read_from"]["judged_ranks"] == [0, 1]
    assert not [g for g in opened["evidence"]["incident_groups"] if g["incident"].get("kind") == "repeated_steps"]


# --- CLI-21 -----------------------------------------------------------------------------------


def test_cli21_a_run_kept_as_local_files_and_in_a_store_under_one_folder_is_listed_once(tmp_path):
    root = tmp_path / "both"
    write(root / "cli21.rank0.jsonl", records(60, run="cli21"))
    manifest(root, "cli21", world_size=1, name="twice")
    store_rank(root, "cli21", (0,))
    found = runs_module.discover_runs(root)
    assert [(r["run_id"], r["source"]) for r in found] == [("cli21", "local")]
    assert found[0]["also_in_store"] == root / "runs" / "cli21"
    (row,) = tensorquill.list_runs(root)
    assert row["source"] == "local" and row["also_in_store"] == str(root / "runs" / "cli21")
    assert "also in the store" in runs_module.listing_text([row], root)
    # By ID and by name it is the one run, read from its local files.
    assert runs_module.find_run(root, "cli21")["source"] == "local"
    assert runs_module.find_run(root, "twice")["source"] == "local"
    # Given as the folder, it is one run, not two.
    assert cmp.open_run(root)["run_id"] == "cli21"


def test_cli21_a_store_run_whose_local_side_is_only_a_manifest_is_listed_once_from_the_store(tmp_path):
    root = tmp_path / "both"
    manifest(root, "cli21", world_size=1)
    store_rank(root, "cli21", (0,))
    found = runs_module.discover_runs(root)
    assert [(r["run_id"], r["source"]) for r in found] == [("cli21", "store")]
