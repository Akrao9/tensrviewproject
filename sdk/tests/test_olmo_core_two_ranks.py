"""TensorQuill's OLMo-core callback on two CPU ranks of a model sharded by FSDP2 over Gloo, each started with the
environment of a node of its own (local rank 0 on both), both writing to one folder (`olmo_core_two_ranks_worker.py`).

OLMo-core 2.6.0 runs its tiny trainer with FSDP2 on two CPU ranks: tried on macOS, Python 3.12, PyTorch 2.11.0
(Dec 16, 2026). The callback's records from both ranks combine into whole values, the total norm OLMo-core reduced
across ranks before the callback read it is recorded once a rank, the same on both, marked the job's value, and both
ranks record SkipStepAdamW's skip on the same update. Needs
OLMo-core and runs in CI's olmo-core job; no server and no pyarrow. FSDP2 trains on the CPU from PyTorch 2.7 on.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("olmo_core", reason="needs OLMo-core (pip install ai2-olmo-core)")

import tensorquill  # noqa: E402
from tensorquill import evidence as ev  # noqa: E402
from tensorquill import evidence_whole  # noqa: E402

from _ports import communicate, with_a_port  # noqa: E402
from test_whole_norms_ranks import needs_cpu_fsdp2  # noqa: E402

pytestmark = needs_cpu_fsdp2

HERE = Path(__file__).resolve().parent
WORKER = HERE / "olmo_core_two_ranks_worker.py"
STEPS = 6
TIMEOUT = 300
STACKS_AFTER = TIMEOUT - 30


def _fit(tmp: Path, *case: str) -> Path:
    """Both ranks' folder of records after a fit on two ranks (`case`: the worker's)."""
    folder = tmp / "records"
    source = str(Path(tensorquill.__file__).resolve().parents[1])

    def attempt(port: int) -> None:
        procs = []
        for rank in (0, 1):
            env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL")}
            env.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1", MASTER_ADDR="127.0.0.1",
                       MASTER_PORT=str(port), TENSORQUILL_DIR=str(folder), TENSORQUILL_QUIET="1",
                       STACKS_AFTER_SECONDS=str(STACKS_AFTER),
                       PYTHONPATH=os.pathsep.join([source, str(HERE), *filter(None, [os.environ.get("PYTHONPATH")])]))
            env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
            procs.append(subprocess.Popen([sys.executable, str(WORKER), str(tmp), *case], env=env, cwd=tmp, text=True,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
        try:
            said = communicate(procs, TIMEOUT)
        except subprocess.TimeoutExpired:
            ended = ["still running" if code is None else f"ended with {code}" for code in (p.poll() for p in procs)]
            for proc in procs:
                proc.kill()
            said = [proc.communicate()[0] or "" for proc in procs]
            pytest.fail(f"a rank had not ended after {TIMEOUT} s; a rank still running at {STACKS_AFTER} s wrote every "
                        "thread's stack then.\n" + "\n".join(f"--- rank {rank}, {state} ---\n{text[-12000:]}"
                                                              for rank, (state, text) in enumerate(zip(ended, said))))
        assert [proc.returncode for proc in procs] == [0, 0], "\n".join(said)

    with_a_port(attempt, folders=[folder])
    return folder


@pytest.fixture(scope="module")
def records_folder(tmp_path_factory):
    """Both ranks' records, after a fit of `STEPS` updates on two ranks."""
    return _fit(tmp_path_factory.mktemp("olmo-two-ranks"))


def _run(folder: Path) -> str:
    files = sorted(folder.glob("*.jsonl"))
    run = files[0].name.split(".rank")[0]
    assert [f.name for f in files] == [f"{run}.rank0.jsonl", f"{run}.rank1.jsonl"]
    return run


def _records(folder: Path, run: str, rank: int) -> list[dict]:
    return ev.load_records(folder / f"{run}.rank{rank}.jsonl", all_attempts=True)


def test_the_callbacks_records_from_two_fsdp2_ranks_combine_into_whole_values(records_folder):
    run = _run(records_folder)
    records = {rank: _records(records_folder, run, rank) for rank in (0, 1)}
    assert [{r["rank"] for r in records[rank]} for rank in (0, 1)] == [{0}, {1}]
    series = ev.whole_series(records)
    assert series["not_checked"] == [] and series["not_combined"] == {}
    assert [entry["step"] for entry in series["steps"]] == list(range(1, STEPS + 1))
    for entry in series["steps"]:
        assert entry["not_checked"] == []
        (group,) = entry["groups"]
        assert group["ranks"] == [0, 1] and group["params"]
        clips = [next(r for r in records[rank] if r["step"] == entry["step"])["clip_grad_norm"] for rank in (0, 1)]
        # OLMo-core's total is the same on both ranks, and it is the whole of the slices combined here.
        assert clips[0] == clips[1]
        assert group["grad_norm"]["whole"] == pytest.approx(clips[0], rel=1e-5)
        assert all(own < group["grad_norm"]["whole"] for own in group["grad_norm"]["by_rank"].values())
    view = ev.all_ranks_evidence(records_folder)
    assert view["run_id"] == run and view["judged_ranks"] == [0, 1]
    assert view[evidence_whole.WHOLE_CHECK]["groups"][0]["step"] == STEPS


def test_the_total_olmo_core_reduced_is_recorded_once_a_rank_and_said_to_be_the_jobs(records_folder):
    run = _run(records_folder)
    for rank in (0, 1):
        records = _records(records_folder, run, rank)
        assert [r["step"] for r in records] == list(range(1, STEPS + 1))
        assert all(r["clip_grad_norm_whole"] is True for r in records)
        words = ev.build_evidence(records)["slices"]["words"]
        assert "clip_grad_norm is the job's total" in words and "over this rank's slice" in words


@pytest.fixture(scope="module")
def skip_run(tmp_path_factory):
    """Both ranks' records and the folder of what each rank wrote, after a fit of 72 updates on SkipStepAdamW with a
    loss spike planted at update 68 on each rank (the worker's `skip` case)."""
    tmp = tmp_path_factory.mktemp("olmo-two-ranks-skip")
    return _fit(tmp, "skip"), tmp


def test_both_ranks_record_skip_step_adamws_skip_on_the_same_update_as_olmo_core_says(skip_run):
    """SkipStepAdamW decides from the loss reduced across ranks and the total norm, so a spike in the job's loss is
    skipped on every rank at once: over 72 updates with the spike planted at update 68 on each rank, both ranks'
    records read that update skipped by the optimizer and every other one applied, as each rank's own
    "optim/step skipped" says."""
    folder, tmp_path = skip_run
    run = _run(folder)
    decided = {}
    for rank in (0, 1):
        olmo = {int(step): value for step, value in json.loads((tmp_path / f"skips{rank}.json").read_text()).items()}
        records = _records(folder, run, rank)
        assert [r["step"] for r in records] == list(range(1, 73)) == sorted(olmo)
        assert [s for s, v in olmo.items() if v] == [68]
        for record in records:
            assert record["step_skipped"] is (olmo[record["step"]] == 1.0)
            assert record.get("step_skipped_by") == ("optimizer" if record["step_skipped"] else None)
        decided[rank] = [(r["step"], r["step_skipped"], r.get("step_skipped_by")) for r in records]
    assert decided[0] == decided[1]


def test_under_skip_step_adamw_the_metrics_olmo_core_reduced_before_recording_them_are_said_to_be_the_jobs(skip_run):
    """Under a skip-step optimizer OLMo-core all-reduces the loss itself and records it with no reduce type; its total
    norm is reduced by the clipping, the perplexity is worked out from the reduced loss, and the skip flag from both.
    Each of those rows is marked the job's value on both ranks and equal on both; a rank's own metric recorded with no
    reduction (`experiment/rank`) is unmarked and differs."""
    folder, _ = skip_run
    run = _run(folder)
    reduced = ("train/CE loss", "train/PPL", "optim/total grad norm", "optim/step skipped")
    rows = {}
    for rank in (0, 1):
        got = {}
        for line in (folder / f"{run}.rank{rank}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row.get("seq") is not None:
                got.update({(row["step"], name): (value, row.get("whole")) for name, value in row["scalars"].items()})
        for step in range(1, 73):
            for name in reduced:
                assert got[step, name][1] is True, (rank, step, name)
            assert got[step, "experiment/rank"] == (float(rank), None)
        rows[rank] = got
    assert all(rows[0][step, name] == rows[1][step, name] for step in range(1, 73) for name in reduced)


def test_metrics_olmo_core_reduced_across_ranks_are_forwarded_once_a_rank_and_said_to_be_the_jobs(tmp_path):
    """OLMo-core's bookkeeping runs on its own thread and hands its callbacks each step's metrics every 3 updates.
    On each rank every metric is a scalar row on its step, once, as OLMo-core handed it to that rank, but the one its
    dry-run batch records on step 0; those OLMo-core reduced across ranks (the loss, the data loading time) are the
    same on both ranks and marked the job's value (`"whole": true`), and a rank's own (`experiment/rank`, recorded
    with no reduction) is unmarked and differs."""
    from tensorquill.integrations.olmo_core import LEFT_OUT
    from test_olmo_core_metrics import DRY_RUN

    folder = _fit(tmp_path, "metrics")
    run = _run(folder)
    forwarded = {}
    for rank in (0, 1):
        said = json.loads((tmp_path / f"metrics{rank}.json").read_text())
        assert "MainThread" not in said["threads"]
        given = {int(step): values for step, values in said["given"].items()}
        rows = [json.loads(line) for line in (folder / f"{run}.rank{rank}.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows if r.get("seq") is None] == list(range(1, STEPS + 1))
        got, marks = {}, {}
        for row in rows:
            if row.get("seq") is not None:
                for name, value in row["scalars"].items():
                    assert (row["step"], name) not in got
                    got[row["step"], name], marks[row["step"], name] = value, row.get("whole")
        assert got == {(step, name): value for step, values in given.items() for name, value in values.items()
                       if name not in LEFT_OUT and not (step == 0 and name == DRY_RUN)}
        assert all(marks[step, "train/CE loss"] is True and marks[step, "experiment/rank"] is None
                   and got[step, "experiment/rank"] == float(rank) for step in range(1, STEPS + 1))
        forwarded[rank] = got, marks
    for step in range(1, STEPS + 1):
        assert forwarded[0][0][step, "train/CE loss"] == forwarded[1][0][step, "train/CE loss"]
    whole = {key for key, mark in forwarded[0][1].items() if mark}
    assert whole == {key for key, mark in forwarded[1][1].items() if mark}
    assert all(forwarded[0][0][key] == forwarded[1][0][key] for key in whole)
