"""`python -m tensorquill <folder>` given the folder `tensorquill.init` writes its records files in
(`tensorquill-out`): the run written to last there is read, rank 0 unless `--rank N`, and one line on standard
output says which file, run and rank, and what else the folder holds. A folder the command reads nothing
from, and which is none of a store's folders, gets one line on standard error saying what was found and what
to pass; its standard output and exit status are as before. A store's root, `runs/`, `runs/<run_id>` and
`rank=<n>` folders are not records folders and are read as before.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.runs import records_folder_runs

LAUNCHER_NAMES = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK")


@pytest.fixture
def folder(monkeypatch, tmp_path):
    for name in LAUNCHER_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(run_id, steps=3, started=None, rank=None, monkeypatch=None):
    if rank is not None:
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("WORLD_SIZE", "2")
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    session = tensorquill.init(model, run_id=run_id, every=1, quiet=True, heartbeat_seconds=None, stack_seconds=None)
    for _ in range(steps):
        model(torch.randn(3, 2)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()
    session.close()
    if started is not None:
        manifest = Path("tensorquill-out") / f"{run_id}.run.json"
        document = json.loads(manifest.read_text())
        document["created_at"] = started
        manifest.write_text(json.dumps(document))


def _cli(*args, cwd):
    env = {k: v for k, v in os.environ.items() if k not in LAUNCHER_NAMES}
    return subprocess.run([sys.executable, "-m", "tensorquill", *map(str, args)], capture_output=True, text=True,
                          cwd=cwd, env={**env, "PYTHONPATH": os.pathsep.join(sys.path)}, timeout=120)


def test_the_run_written_to_last_is_read_also_after_a_resume(folder):
    """Run A starts, run B starts later, then A is resumed: A is the newest here, though `runs` lists it first
    (it orders by the first start, which A's manifest keeps)."""
    _run("a-run", started="2026-12-03T10:00:00Z")
    _run("b-run", started="2026-12-03T11:00:00Z")
    _run("a-run", started="2026-12-03T10:00:00Z")  # resumed: a new attempt appended to A's file
    assert [row["run_id"] for row in tensorquill.list_runs(folder / "tensorquill-out")] == ["a-run", "b-run"]
    assert [run["run_id"] for run in records_folder_runs(folder / "tensorquill-out")] == ["a-run", "b-run"]
    done = _cli("tensorquill-out", cwd=folder)
    assert done.returncode == 0, done.stderr
    first = done.stdout.splitlines()[0]
    assert first == (f"reading run a-run, rank 0: {Path('tensorquill-out') / 'a-run.rank0.jsonl'} (of 2 runs in "
                     "tensorquill-out, the one written to last; python -m tensorquill runs tensorquill-out lists them)")
    assert "wrote evidence -> tensorquill-out/a-run.rank0.evidence.json" in done.stdout


def test_the_run_whose_latest_attempt_started_last_is_newest_whatever_its_files_times(folder):
    _run("one")
    _run("two")
    # A copy or a backup can change a file's time; the attempt on its last record still says when it was written.
    os.utime(folder / "tensorquill-out" / "two.rank0.jsonl", (1e9, 1e9))
    assert [run["run_id"] for run in records_folder_runs(folder / "tensorquill-out")] == ["two", "one"]


def test_a_run_none_of_whose_last_lines_gives_an_attempt_is_placed_by_its_files_time(folder):
    """A bad last line alone no longer does this: since Dec 6, 2026 the record before it is read (AUDIT.md B-12)."""
    _run("whole")
    _run("torn")
    out = folder / "tensorquill-out"
    (out / "torn.rank0.jsonl").write_text('{"torn\n')  # no line of the file is a record
    os.utime(out / "torn.rank0.jsonl", (1e9, 1e9))  # written long before
    assert [run["run_id"] for run in records_folder_runs(out)] == ["whole", "torn"]
    os.utime(out / "torn.rank0.jsonl", (4e9, 4e9))  # written after the other run's last attempt started
    assert [run["run_id"] for run in records_folder_runs(out)] == ["torn", "whole"]


def test_a_run_of_several_ranks_reads_rank_zero_or_the_rank_given(folder, monkeypatch):
    _run("pair", rank=0, monkeypatch=monkeypatch)
    _run("pair", rank=1, monkeypatch=monkeypatch)
    done = _cli("tensorquill-out", cwd=folder)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0] == (
        f"reading run pair, rank 0: {Path('tensorquill-out') / 'pair.rank0.jsonl'} (the only run in tensorquill-out; it "
        "has records of ranks 0-1: choose another with --rank N)")
    one = _cli("tensorquill-out", "--rank", "1", cwd=folder)
    assert one.returncode == 0, one.stderr
    assert one.stdout.splitlines()[0] == (
        f"reading run pair, rank 1: {Path('tensorquill-out') / 'pair.rank1.jsonl'} (the only run in tensorquill-out)")
    absent = _cli("tensorquill-out", "--rank", "5", cwd=folder)
    assert absent.returncode == 2
    assert "the run written to last in tensorquill-out, pair, has records of ranks 0-1, not of rank 5" in absent.stderr


def test_watch_reads_the_newest_runs_file(folder):
    _run("watched")
    done = subprocess.Popen([sys.executable, "-m", "tensorquill", "tensorquill-out", "--watch", "--interval", "0.2"],
                            cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    killer = threading.Timer(60, done.kill)  # a watcher that never prints its lines fails the test, never hangs it
    killer.start()
    try:
        lines = [done.stdout.readline() for _ in range(2)]
    finally:
        killer.cancel()
        done.kill()
        done.communicate()
    assert lines[0].startswith("reading run watched, rank 0: ")
    assert lines[1].startswith(f"watching {Path('tensorquill-out') / 'watched.rank0.jsonl'} every")


def test_a_folder_with_nothing_to_read_says_so_on_stderr_and_keeps_its_output(folder):
    (folder / "empty").mkdir()
    (folder / "empty" / "notes.txt").write_text("not a record")
    done = _cli("empty", cwd=folder)
    assert done.returncode == 0
    assert "Run state: unknown" in done.stdout and "nothing was read" not in done.stdout
    said = [line for line in done.stderr.splitlines() if line.startswith("tensorquill: nothing was read from empty")]
    assert len(said) == 1 and "Pass a records file, the folder that holds them" in said[0]


def test_a_stores_folders_are_not_records_folders(folder):
    store = folder / "store"
    rank_folder = store / "runs" / "r1" / "rank=0"
    rank_folder.mkdir(parents=True)
    (store / "runs" / "r1" / "watchdog.json").write_text("{}")
    # Records files beside a store's folders do not make them a records folder.
    _run("local")
    for place in (store, store / "runs", store / "runs" / "r1", rank_folder):
        (place / "local.rank0.jsonl").write_bytes((folder / "tensorquill-out" / "local.rank0.jsonl").read_bytes())
    assert records_folder_runs(store) is None
    assert records_folder_runs(store / "runs") is None
    assert records_folder_runs(store / "runs" / "r1") is None
    assert records_folder_runs(rank_folder) is None
    assert [run["run_id"] for run in records_folder_runs(folder / "tensorquill-out")] == ["local"]
    for place in (store, store / "runs", store / "runs" / "r1", rank_folder):
        done = _cli(place, cwd=folder)
        assert not done.stdout.startswith("reading run"), done.stdout
        assert "nothing was read from" not in done.stderr, done.stderr


def test_a_folder_with_only_a_manifest_is_not_a_records_folder(folder):
    (folder / "out").mkdir()
    (folder / "out" / "x.run.json").write_text(json.dumps({"run_id": "x", "created_at": "2026-12-03T10:00:00Z"}))
    assert records_folder_runs(folder / "out") is None
    assert records_folder_runs(folder / "missing") is None


@pytest.mark.filterwarnings("error::ResourceWarning")
def test_the_folder_walks_close_their_scandir_iterators(folder):
    """The listing's folder walks stop at the first folder that answers (`any`) and close what they opened: no
    "unclosed scandir iterator" ResourceWarning (before, two of the three walks left theirs to the collector)."""
    import gc
    import warnings

    from tensorquill import runs

    store = folder / "store"
    for run in ("r1", "r2"):
        (store / "runs" / run / "rank=0").mkdir(parents=True)
        (store / "runs" / run / "rank=1").mkdir()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert runs._is_run_folder(store / "runs" / "r1")
        assert records_folder_runs(store / "runs") is None
        assert [run["run_id"] for run in runs._store_runs(store / "runs")] == ["r1", "r2"]
        gc.collect()
    assert [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)] == []


def test_the_mcp_source_finds_a_records_folder_through_the_module_that_defines_the_finder(folder):
    """The MCP source's all-ranks view of a records folder asks `evidence_all_ranks._records_run` on that module, so a
    patch of the finder there is the one patch every reader sees."""
    from tensorquill import evidence_all_ranks, mcp_source

    _run("finder")
    where = folder / "tensorquill-out"
    assert mcp_source.records_folder_view(where)["shape"] == "all_ranks"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evidence_all_ranks, "_records_run", lambda source: None)
        assert mcp_source.records_folder_view(where) is None


@pytest.mark.parametrize("given", [{"overload_threshold": 2.0}, {"traincheck": "checks.json"},
                                   {"flight_recorder": "dumps"}, {"watchdog": "watchdog.json"}],
                         ids=["threshold", "traincheck", "flight-recorder", "watchdog"])
def test_the_all_ranks_view_of_a_records_folder_refuses_what_it_would_not_apply_by_name(folder, given):
    """The view of a folder of records files judges its ranks here with the default thresholds and nothing else, so a
    threshold or another source given to it raises `ValueError` naming it, never left unapplied."""
    from tensorquill import evidence_all_ranks

    _run("refused")
    with pytest.raises(ValueError, match=f"{next(iter(given))} cannot be applied to the all-ranks view"):
        evidence_all_ranks.all_ranks_evidence(folder / "tensorquill-out", **given)
