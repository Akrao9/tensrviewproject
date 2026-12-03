"""`examples/activation_compare_check.py`: the cross-rank activation compare on data-parallel ranks, run here on Gloo
ranks of the CPU, from the rank files and through a server and its judge.

Healthy ranks are compared at every probe step and agree; a block output changed on one rank in the probe's forward
only is found at every probe step, inconclusive with two ranks and named with three, as one incident; the probe leaves
every step of training as it was with no probe. `--plant-size 0` (nothing planted) and `--control collective` (an
all-reduce in the probe's forward) must each fail the check that sees it. What healthy GPU ranks give is the GPU run's.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pytest
import torch

SDK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK / "examples"))

import activation_compare_check as check  # noqa: E402

needs_distributed = pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")


def drive(main, *args: str) -> tuple[int, dict | None, str]:
    """A driver's `main` in this process (it starts the ranks itself), with the variables the ranks need."""
    saved = dict(os.environ)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SDK / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    env["OMP_NUM_THREADS"] = "1"
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(name, None)
    os.environ.clear()
    os.environ.update(env)
    try:
        code = main(["--cpu", *args])
    finally:
        os.environ.clear()
        os.environ.update(saved)
    out = Path(args[args.index("--out") + 1])
    verdict = out / "verdict.json"
    logs = "".join(p.read_text(errors="replace")[-1500:] for p in sorted(out.glob("*/launcher.log")))
    return code, (json.loads(verdict.read_text()) if verdict.exists() else None), logs


def _kinds(verdict: dict) -> list[str]:
    return [line.split(":", 1)[0] for line in verdict["lines"]]


@needs_distributed
def test_three_cpu_ranks_agree_when_healthy_name_the_planted_rank_and_leave_training_alone(tmp_path):
    code, verdict, logs = drive(check.main, "--nproc", "3", "--out", str(tmp_path / "three"))
    assert verdict is not None, logs
    assert code == check.EXIT_PASS, json.dumps(verdict["lines"], indent=1) + logs
    assert "FAIL" not in _kinds(verdict) and "NOT PROVEN" not in _kinds(verdict)
    assert verdict["healthy"]["agree"] == [3, 7, 11] and verdict["healthy"]["differ"] == {}
    assert verdict["healthy"]["kind"]["value"] == "checked" and verdict["healthy"]["device"] == "cpu"
    assert any(line.startswith("PASS: planted on the CPU: one replica_activation_mismatch") and "'outliers': [2]" in line
               for line in verdict["lines"]), verdict["lines"]
    _judged_as_on_a_gpu(tmp_path / "three", verdict)


def _judged_as_on_a_gpu(out: Path, verdict: dict) -> None:
    """The same rank files with every probe said to have run on one CUDA device, judged as a GPU run is: nothing can
    be raised there, so the healthy kind reads unavailable with why and the planted steps are evidence only, the rank
    still named. Shows the GPU branches of the judgement on records the capture wrote."""
    import tensorquill

    def launch(name: str) -> dict:
        ranks = {}
        for rank in range(3):
            records = tensorquill.load_records(out / name / f"{verdict['launches'][name]}.rank{rank}.jsonl")
            for record in records:
                if "replica_probe" in record:
                    record["replica_probe"].update(device="cuda", device_name="a GPU")
            ranks[rank] = {"records": records, "saved": None}
        return {"name": name, "ranks": ranks}

    args = argparse.Namespace(nproc=3, steps=12, probe_every=4, plant_rank=2, plant_block=1, plant_size=1e-3)
    lines = check.Lines()
    measured = check.judge_healthy(args, launch("healthy"), lines, on_cpu=False)
    check.judge_planted(args, launch("planted"), lines, on_cpu=False, healthy_differed=bool(measured["differ"]))
    assert lines.failures == [] and lines.not_proven == [], lines.lines
    assert measured["kind"]["value"] == "unavailable" and measured["device"] == "cuda"
    assert any(line.startswith("PASS: planted on cuda: nothing raised (0 incidents) and every entry kept as evidence")
               for line in lines.lines), lines.lines


@needs_distributed
def test_with_nothing_planted_two_ranks_fail_the_planted_checks_only(tmp_path):
    code, verdict, logs = drive(check.main, "--nproc", "2", "--plant-size", "0", "--out", str(tmp_path / "none"))
    assert verdict is not None, logs
    assert code == check.EXIT_FAIL, verdict["lines"]
    failed = [line for line in verdict["lines"] if line.startswith("FAIL")]
    assert len(failed) == 2 and all(line.startswith("FAIL: planted") for line in failed), failed
    assert any("'why': 'two_ranks'" in line for line in failed)


@needs_distributed
def test_a_collective_in_the_probe_forward_fails_the_training_checks(tmp_path):
    code, verdict, logs = drive(check.main, "--nproc", "2", "--control", "collective", "--out", str(tmp_path / "ctl"))
    assert verdict is not None, logs
    assert code == check.EXIT_FAIL, verdict["lines"]
    failed = [line for line in verdict["lines"] if line.startswith("FAIL")]
    assert len(failed) == 2, failed
    assert failed[0].startswith("FAIL: probe: no collective inside optimizer.step()") and "rank 0: 3" in failed[0]
    assert failed[1].startswith("FAIL: probe: training with the probe differs from training without it: "
                                "['rank 0: steps [3, 7, 11] differ")
    assert failed[1].endswith("two runs with no probe are equal")
    assert (tmp_path / "ctl" / "off-again" / "launcher.log").exists()


def _fake(name: str, losses: list[str]) -> dict:
    steps = [{"loss": loss, "collectives": 1, "in_optimizer_step": 0, "optimizer_step_seconds": 0.0} for loss in losses]
    rank = {"saved": {"steps": steps, "state": {"w": torch.zeros(2)}}, "facts": {"steps_taken": len(losses)},
            "records": [], "log": ""}
    return {"name": name, "run_id": name, "status": 0, "left": [], "ranks": {0: rank}}


@pytest.mark.parametrize("again, kind", [(["a", "c"], "NOT PROVEN"), (["a", "b"], "FAIL")])
def test_a_difference_from_training_with_no_probe_is_not_proven_when_two_runs_without_it_differ(monkeypatch, again, kind):
    """When the run with the probe differs from the one without, `off` is run again: two runs with no probe that
    differ too make it NOT PROVEN (training is not bitwise repeatable there), two that are equal a FAIL."""
    monkeypatch.setattr(check, "run_launch", lambda *a, **k: _fake("off-again", again))
    lines = check.Lines()
    args = argparse.Namespace(nproc=1, steps=2)
    check.judge_training(args, Path("unused"), _fake("off", ["a", "b"]), _fake("healthy", ["a", "x"]), lines)
    assert [line.split(":", 1)[0] for line in lines.lines] == ["PASS", kind], lines.lines


@pytest.mark.parametrize("argv, text", [
    (["--nproc", "1"], "--nproc"),
    (["--plant-rank", "2"], "--plant-rank"),
    (["--plant-block", "3"], "--plant-block"),
    (["--probe-every", "12"], "--probe-every"),
    (["--endpoint", "grpc://127.0.0.1:1"], "--store"),
])
def test_bad_arguments_exit_2_before_anything_starts(tmp_path, argv, text, capsys):
    out = tmp_path / "bad"
    assert check.main(["--cpu", "--out", str(out), *argv]) == check.EXIT_USAGE
    assert text in capsys.readouterr().err
    assert not out.exists()


@needs_distributed
def test_through_a_server_the_judge_holds_what_the_files_give(tmp_path):
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "1", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    try:
        code, verdict, logs = drive(check.main, "--nproc", "2", "--endpoint", server.endpoint, "--store", str(store),
                                    "--out", str(tmp_path / "server"))
    finally:
        assert server.terminate() == 0
    assert verdict is not None, logs
    assert code == check.EXIT_PASS, json.dumps(verdict["lines"], indent=1) + "\n".join(server.err[-20:])
    served = [line for line in verdict["lines"] if line.startswith("PASS: server")]
    assert len(served) == 2 and "'incidents': [('replica_activation_mismatch', 3, 3," in served[1], served
