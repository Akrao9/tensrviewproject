"""An evidence file beside a run's records whose `run_state` is not a JSON object (a string, a
number, a list) is that row's unreadable evidence file, and the other runs of the folder are listed
as before. Until Dec 2, 2026 one such file stopped the whole listing, the command line's `runs`
and the MCP server's `list_runs` alike, with AttributeError, whichever of the three row shapes read
it: a lone rank file, a rank of a run of several files, and a file that holds several ranks.

They need what the SDK needs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence as ev


def records(run: str, rank: int = 0, steps: int = 20) -> list[dict]:
    return [{"schema_version": 1, "run_id": run, "rank": rank, "step": step, "ts": 1_000.0 + step,
             "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "lr": [0.1], "layers": {}} for step in range(steps)]


def write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def good_run(folder: Path) -> None:
    capture = write(folder / "good.rank0.jsonl", records("good"))
    ev.write_evidence(ev.build_evidence(capture), capture.with_suffix(".evidence.json"))


def odd_evidence(path: Path, run_state) -> None:
    path.write_text(json.dumps({"run_state": run_state, "incidents": []}), encoding="utf-8")


@pytest.mark.parametrize("run_state", ["healthy", 5, ["healthy"]])
def test_a_lone_rank_file_s_evidence_whose_run_state_is_not_an_object_is_unreadable(tmp_path, run_state):
    good_run(tmp_path)
    capture = write(tmp_path / "bad.rank0.jsonl", records("bad"))
    odd_evidence(capture.with_suffix(".evidence.json"), run_state)
    rows = {row["run_id"]: row for row in tensorquill.list_runs(tmp_path)}
    assert rows["good"]["run_state"] == "healthy"
    assert rows["bad"]["evidence"]["state"] == "unreadable"
    assert "run_state is not a JSON object" in rows["bad"]["evidence"]["detail"]
    assert rows["bad"]["run_state"] is None and rows["bad"]["incidents"] is None


@pytest.mark.parametrize("run_state", ["healthy", 5])
def test_a_rank_of_a_run_of_several_files_with_such_evidence_is_unknown(tmp_path, run_state):
    good_run(tmp_path)
    for rank in (0, 1):
        capture = write(tmp_path / f"two.rank{rank}.jsonl", records("two", rank))
        if rank == 0:
            ev.write_evidence(ev.build_evidence(capture), capture.with_suffix(".evidence.json"))
        else:
            odd_evidence(capture.with_suffix(".evidence.json"), run_state)
    rows = {row["run_id"]: row for row in tensorquill.list_runs(tmp_path)}
    assert rows["good"]["run_state"] == "healthy"
    assert rows["two"]["run_state"] == "unknown"
    assert (rows["two"]["evidence"]["judged_ranks"], rows["two"]["evidence"]["unknown_ranks"]) == (1, 1)


@pytest.mark.parametrize("run_state", ["healthy", 5])
def test_a_file_of_several_ranks_with_such_evidence_is_listed(tmp_path, run_state):
    good_run(tmp_path)
    both = [r for pair in zip(records("both"), records("both", 1)) for r in pair]
    capture = write(tmp_path / "both.jsonl", both)
    odd_evidence(capture.with_suffix(".evidence.json"), run_state)
    rows = {row["run_id"]: row for row in tensorquill.list_runs(tmp_path)}
    assert rows["good"]["run_state"] == "healthy"
    assert rows["both"]["evidence"]["state"] == "unreadable"


def test_an_evidence_file_with_no_run_state_or_a_null_one_is_read_as_before(tmp_path):
    for name, document in (("none", {"incidents": []}), ("null", {"run_state": None, "incidents": []})):
        capture = write(tmp_path / f"{name}.rank0.jsonl", records(name))
        capture.with_suffix(".evidence.json").write_text(json.dumps(document), encoding="utf-8")
    rows = {row["run_id"]: row for row in tensorquill.list_runs(tmp_path)}
    assert {name: rows[name]["evidence"]["state"] for name in ("none", "null")} == {"none": "current", "null": "current"}


def test_the_command_line_lists_the_folder(tmp_path):
    good_run(tmp_path)
    capture = write(tmp_path / "bad.rank0.jsonl", records("bad"))
    odd_evidence(capture.with_suffix(".evidence.json"), "healthy")
    done = subprocess.run([sys.executable, "-m", "tensorquill", "runs", str(tmp_path), "--json"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "AttributeError" not in done.stderr
    listed = json.loads(done.stdout)
    rows = {row["run_id"]: row for row in (listed["runs"] if isinstance(listed, dict) else listed)}
    assert rows["bad"]["evidence"]["state"] == "unreadable" and rows["good"]["run_state"] == "healthy"
