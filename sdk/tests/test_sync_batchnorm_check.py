"""`examples/sync_batchnorm_check.py`: BatchNorm and SyncBatchNorm under DDP with the cross-rank activation compare,
in its CPU form on Gloo ranks.

The CPU form checks the BatchNorm side in full (training unharmed, no collective added in the step, every buffer
signed, every probe step read `buffers_differ` by name and nothing raised), checks that PyTorch refuses SyncBatchNorm
on the CPU, says NOT RUN for each SyncBatchNorm check and ends NOT PROVEN. `--control collective` must fail the
collective checks. The SyncBatchNorm path's judgement is run here on a stand-in (the same ranks with LayerNorm in its
place), where the check that the counter sees SyncBatchNorm's own collectives must fail. SyncBatchNorm itself is the
GPU run's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

SDK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK / "examples"))

import sync_batchnorm_check as check  # noqa: E402

from test_activation_compare_check import drive  # noqa: E402

needs_distributed = pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")


def _split(verdict: dict) -> dict[str, list[str]]:
    kinds: dict[str, list[str]] = {}
    for line in verdict["lines"]:
        kind, text = line.split(": ", 1)
        kinds.setdefault(kind, []).append(text)
    return kinds


@needs_distributed
def test_the_cpu_form_checks_batchnorm_says_what_it_cannot_run_and_ends_not_proven(tmp_path):
    code, verdict, logs = drive(check.main, "--nproc", "2", "--out", str(tmp_path / "cpu"))
    assert verdict is not None, logs
    assert code == check.EXIT_NOT_PROVEN and verdict["status"] == "NOT PROVEN", verdict["lines"]
    kinds = _split(verdict)
    assert "FAIL" not in kinds
    assert [t.split(":", 2)[1].strip() for t in kinds["PASS"] if t.startswith("BatchNorm")] == [
        "launch batch-off", "launch batch-on", "capture", "probe", "probe", "compare"], kinds["PASS"]
    assert any(t.startswith("BatchNorm: compare: every probe step reads not_compared (buffers_differ)")
               for t in kinds["PASS"])
    assert any(t.startswith("SyncBatchNorm: PyTorch refuses SyncBatchNorm on the CPU under DDP") for t in kinds["PASS"])
    assert len(kinds["NOT RUN"]) == 3 and all(t.endswith("SyncBatchNorm needs CUDA") for t in kinds["NOT RUN"])
    assert verdict["measured"]["sync"]["cpu_refused"]


@needs_distributed
def test_a_collective_in_the_probe_forward_fails_the_collective_checks(tmp_path):
    code, verdict, logs = drive(check.main, "--nproc", "2", "--control", "collective", "--out", str(tmp_path / "ctl"))
    assert verdict is not None, logs
    assert code == check.EXIT_FAIL, verdict["lines"]
    failed = _split(verdict)["FAIL"]
    assert len(failed) == 2 and failed[0].startswith("BatchNorm: probe: no collective inside optimizer.step()")
    assert failed[1].startswith("BatchNorm: probe: training with the probe differs from training without it")


@needs_distributed
def test_the_syncbatchnorm_judgement_on_a_stand_in_fails_only_where_syncbatchnorm_is_missing(tmp_path, monkeypatch):
    """The ranks of the SyncBatchNorm launches train LayerNorm instead (the CPU cannot train SyncBatchNorm): every check
    of that path runs and passes but the one that needs SyncBatchNorm's own collectives, which must fail."""
    launch, buffers = check.acc.run_launch, check.expected_buffers
    monkeypatch.setattr(check.acc, "run_launch",
                        lambda script, args, name, run_id, norm=None, **k: launch(
                            script, args, name, run_id, norm="layer" if norm == "sync" else norm, **k))
    monkeypatch.setattr(check, "expected_buffers", lambda args, norm: buffers(args, "layer" if norm == "sync" else norm))
    code, verdict, logs = drive(check.main, "--nproc", "2", "--out", str(tmp_path / "stand-in"))
    assert verdict is not None, logs
    kinds = _split(verdict)
    assert code == check.EXIT_FAIL, verdict["lines"]
    assert [t.split(":", 1)[0] for t in kinds["FAIL"]] == ["the counter sees SyncBatchNorm's own collectives"]
    assert "NOT RUN" not in kinds
    synced = [t for t in kinds["PASS"] if t.startswith("SyncBatchNorm")]
    assert len(synced) == 9, synced  # two launches, capture, two of training, four of the compare
    assert any(t.startswith("SyncBatchNorm: healthy: every probe step [3, 7, 11] compared") for t in synced)
    assert verdict["measured"]["sync"]["healthy"]["agree"] == [3, 7, 11]


def test_an_endpoint_is_refused_before_anything_starts(tmp_path, capsys):
    out = tmp_path / "bad"
    assert check.main(["--cpu", "--out", str(out), "--endpoint", "grpc://127.0.0.1:1", "--store", str(tmp_path)]) == 2
    assert "--endpoint" in capsys.readouterr().err
    assert not out.exists()
