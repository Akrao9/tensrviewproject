"""The overhead benchmark's script (`run.py`): what its summary may say, and that it runs on the CPU with toy models.

Run from `sdk/`, as CI runs the experiments' tests: `pytest -ra ../experiments/overhead/test_overhead.py`.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("overhead_run", HERE / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


def _run(verdict, status="passed", code=0):
    return {"exit": code, "status": status, "verdict": verdict, "median": 0.01, "interval": [0.0, 0.02], "rounds": 30}


def test_the_summary_is_met_only_when_every_configuration_is_met():
    """A configuration that cannot be told, is not met, failed or left no result is never summed into "met"."""
    met = {name: _run("met") for name in run.CONFIGS}
    assert run.summarize(met, limit=0.03, toy=False)["status"] == "met"
    assert run.summarize(met, limit=0.03, toy=False)["code"] == 0
    for worse, code, status in (
        (_run("cannot tell", "not_proven", 3), 3, "not_proven"),
        (_run("not met", "failed", 1), 1, "failed"),
        ({"exit": 0, "status": "no_result", "why": "FileNotFoundError"}, 1, "failed"),
        ({"exit": 2, "status": "no_result", "why": "usage"}, 2, "not_run"),
        (_run("reported"), 3, "not_proven"),
    ):
        summary = run.summarize({**met, "lora": worse}, limit=0.03, toy=False)
        assert (summary["code"], summary["status"]) == (code, status), worse
    assert run.summarize({}, limit=0.03, toy=False)["code"] == 2


def test_a_dry_run_and_a_configuration_not_built_are_never_read_as_met():
    dry = {name: {"exit": 0, "status": "dry_run", "verdict": "cannot tell"} for name in run.CONFIGS}
    summary = run.summarize(dry, limit=0.03, toy=True)
    assert (summary["status"], summary["code"]) == ("dry_run", 0)
    assert "rl" in summary["not_measured"] and "rl" not in summary["configurations"]
    part = run.summarize({"moe": _run("met")}, limit=0.03, toy=False)
    assert set(part["not_measured"]) == {"rl", "dense", "lora"}
    text = run.table(part)
    assert "Not measured: rl" in text and "Not measured: dense" in text and "wasted" not in text


def test_every_configuration_times_the_default_capture_against_the_limit(tmp_path):
    for name in ("dense", "lora", "moe"):
        command = run.harness_command(name, tmp_path, toy=False, limit=0.03, resume=True, rest=["--rounds", "40"])
        arm = command[command.index("--arm") + 1]
        assert arm.startswith("default=") and json.loads(arm.split("=", 1)[1]) == {"init": {}, "limit": 0.03}
        assert command[command.index("--arm-set") + 1] == "none" and command[-2:] == ["--rounds", "40"]
        assert ("--lora" in command) == (name == "lora") and "--resume" not in command
    (tmp_path / "moe").mkdir()
    (tmp_path / "moe" / "plan.json").write_text("{}")
    assert "--resume" in run.harness_command("moe", tmp_path, toy=False, limit=0.03, resume=True, rest=[])


def test_options_the_script_sets_itself_and_unknown_configurations_are_refused(tmp_path, capsys):
    assert run.main(["--out", str(tmp_path / "a"), "--configs", "rl"]) == 2
    assert "no RL setup is recorded" in capsys.readouterr().err
    assert run.main(["--out", str(tmp_path / "a"), "--configs", "moe", "--toy", "--", "--model", "granite"]) == 2
    assert "--model is set by this script" in capsys.readouterr().err
    assert run.main(["--out", str(tmp_path), "--configs", "moe", "--toy"]) == 2
    assert not (tmp_path / "a").exists()


def _toy(tmp_path, configs):
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, str(HERE / "run.py"), "--out", str(out), "--toy", "--configs", configs, "--",
         "--rounds", "1", "--warmup", "50", "--steps", "50", "--compile", "none"],
        capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "dry_run" and summary["toy"] is True and "rl" in summary["not_measured"]
    return out, summary


def test_the_toy_run_of_the_moe_configuration_runs_on_the_cpu(tmp_path):
    out, summary = _toy(tmp_path, "moe")
    assert list(summary["configurations"]) == ["moe"]
    result = json.loads((out / "moe" / "result.json").read_text())
    assert [arm["name"] for arm in result["arms"]] == ["off", "off-again", "default"]
    assert result["rounds"]["default-r0"]["records"] == 100 and result["rounds"]["default-r0"]["routers"] > 0
    assert "Not measured: rl" in (out / "summary.txt").read_text()


def test_the_toy_run_of_dense_and_lora_trains_all_weights_and_only_the_adapter(tmp_path):
    pytest.importorskip("transformers", reason="transformers is not installed")
    pytest.importorskip("peft", reason="peft is not installed")
    out, summary = _toy(tmp_path, "dense,lora")
    dense, lora = summary["configurations"]["dense"], summary["configurations"]["lora"]
    assert dense["trainable"] == dense["parameters"] > 0
    assert 0 < lora["trainable"] < lora["parameters"] and lora["parameters"] > dense["parameters"]
    for name in ("dense", "lora"):
        rounds = json.loads((out / name / "result.json").read_text())["rounds"]
        assert rounds["default-r0"]["records"] == 100 and rounds["default-r0"]["loss_finite"] is True
        assert rounds["off-r0"]["records"] is None
