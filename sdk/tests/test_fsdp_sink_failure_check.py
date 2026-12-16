"""`examples/fsdp_sink_failure_check.py`: one rank's sink fails part way under FSDP with `probe=` set, run here on Gloo
ranks of the CPU. Under FSDP2 the probe callback is entered at every probe step on every rank, the failed one too, and
under FSDP1 never; every rank trains to the end, the healthy rank's file is whole with its end marker, and the failed
rank's has none and says the stop once.

The `ddp` arm is the control: there the probe runs on the module inside the wrapper, so the script's first check
must fail. NCCL ranks on GPUs are the GPU run's.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch

SDK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK / "examples"))

import fsdp_sink_failure_check as check  # noqa: E402

needs_distributed = pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")


def _cpu_fsdp2_supported() -> bool:
    """As `test_fsdp_check.py` asks it: FSDP2 on the CPU needs `torch.cpu.Stream.record_event` (2.7+)."""
    stream = getattr(getattr(torch, "cpu", None), "Stream", None)
    return stream is not None and hasattr(stream, "record_event")


def _drive(*args: str) -> tuple[int, dict | None, str]:
    """The driver in this process (it starts the ranks itself), with the variables the ranks need."""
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
        code = check.main(["--cpu", *args])
    finally:
        os.environ.clear()
        os.environ.update(saved)
    out = Path(args[args.index("--out") + 1])
    verdict = out / "verdict.json"
    log = (out / "launcher.log").read_text(errors="replace") if (out / "launcher.log").exists() else ""
    return code, (json.loads(verdict.read_text()) if verdict.exists() else None), log


@needs_distributed
@pytest.mark.parametrize("arm", [
    pytest.param("fsdp2", marks=pytest.mark.skipif(not _cpu_fsdp2_supported(),
                                                   reason="FSDP2 on the CPU needs PyTorch 2.7 or later")),
    "fsdp1",
])
def test_a_failed_sink_on_one_sharded_rank_leaves_both_training_and_only_the_healthy_file_closed(tmp_path, arm):
    out = tmp_path / arm
    code, verdict, log = _drive("--arm", arm, "--out", str(out))
    assert verdict is not None, log[-4000:]
    assert code == check.EXIT_PASS, json.dumps(verdict["lines"], indent=1) + log[-3000:]
    assert [line.split(":", 1)[0] for line in verdict["lines"]] == ["PASS"] * 5
    healthy, failed = verdict["ranks"]["0"], verdict["ranks"]["1"]
    assert healthy["steps"] == list(range(16)) and healthy["end_marker"]["outcome"] == "closed"
    if arm == "fsdp2":
        assert healthy["probe_steps"] == [3, 7, 11, 15] and healthy["probe_entered"] == failed["probe_entered"] == 4
    else:
        assert "shard" in healthy["first_probe_note"]["not_run"] and healthy["probe_entered"] == 0
    assert failed["end_marker"] is None and max(failed["steps"]) < 5 and failed["stopped_said"] == 1
    assert (out / "fsdp-sink-failure.rank0.end.json").exists() and not (out / "fsdp-sink-failure.rank1.end.json").exists()


@needs_distributed
def test_the_ddp_control_enters_the_probe_and_fails_the_first_check(tmp_path):
    out = tmp_path / "ddp"
    code, verdict, log = _drive("--arm", "ddp", "--out", str(out))
    assert verdict is not None, log[-4000:]
    assert code == check.EXIT_FAIL and verdict["status"] == "FAIL"
    assert verdict["lines"][1].startswith("FAIL: the probe callback was never entered (entered on ranks [0, 1])")
    assert [line.split(":", 1)[0] for line in verdict["lines"]] == ["PASS", "FAIL", "PASS", "PASS", "PASS"]


@needs_distributed
def test_a_rank_that_ends_nonzero_after_training_fails_the_run(tmp_path):
    """Rank 1 trains, closes, writes every file and then exits with status 3: torchrun ends with that status, and the
    run fails on it, every other check passing."""
    out = tmp_path / "exit"
    code, verdict, log = _drive("--arm", "fsdp1", "--end-with", "1:3", "--out", str(out))
    assert verdict is not None, log[-4000:]
    assert code == check.EXIT_FAIL and verdict["status"] == "FAIL", verdict["lines"]
    assert verdict["lines"][0].startswith("FAIL: the launcher and every rank ended with status 0"), verdict["lines"]
    assert "launcher: status 0" not in verdict["lines"][0] and "launcher: timed out" not in verdict["lines"][0]
    assert "exitcode: 3" in log  # torchrun's own line for rank 1; torchrun itself ends with status 1
    assert all(line.startswith("PASS") for line in verdict["lines"][1:]), verdict["lines"]


def test_under_torchrun_directly_the_script_refuses_to_judge(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WORLD_SIZE", "2")
    out = tmp_path / "direct"
    assert check.main(["--cpu", "--arm", "fsdp1", "--out", str(out)]) == check.EXIT_USAGE
    assert "not under torchrun" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("argv, text", [
    (["--fail-step", "16"], "--fail-step"),
    (["--fail-step", "2", "--probe-every", "4"], "--probe-every"),
    (["--fail-rank", "2"], "--fail-rank"),
    (["--nproc", "1"], "--nproc"),
])
def test_bad_arguments_exit_2_before_anything_starts(tmp_path, argv, text, capsys):
    out = tmp_path / "bad"
    assert check.main(["--cpu", "--arm", "fsdp1", "--out", str(out), *argv]) == check.EXIT_USAGE
    assert text in capsys.readouterr().err
    assert not out.exists()
