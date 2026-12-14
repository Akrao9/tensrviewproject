"""`update_spike`'s verdict on nanochat's `MuonAdamW` read through TensorQuill's reader interface (lane
update-readers, Dec 14, 2026).

`nanochat_muon.update_rms` (one detached 0-d tensor per parameter, no host read) is given to `tensorquill.init` as
`update_adapters={optimizer: update_rms}`, and the tiny two-layer GPT of `nanochat_muon.py` is trained for
`UPDATE_WINDOW + 8` steps three ways: healthy, with every rate times 30 at step `UPDATE_WINDOW + 4` (after warm-up), and
with the loss times 1000 at that step. Measured on the CPU of this machine (Apple M-series, PyTorch 2.15 and 2.6), Dec 14,
2026: the healthy run has no `update_spike`; the rate spike is an `update_spike` anomaly at its step; the gradient spike is
none, since nanochat's Muon step holds each matrix's update at a size set by the rate and the shape and AdamW divides by
the second moment, while `grad_spike` counts that step. That size is a property of nanochat's step, not of every
orthogonalised one: `torch.optim.Muon`'s update follows the gradient's rank at one rate (`test_torch_muon_rank.py`). The CUDA case is written, not run.

Run from `sdk/`: `pytest -ra ../experiments/optimizer_updates/test_nanochat_muon_reader.py`. nanochat is loaded from its
clone (`NANOCHAT_PATH`, or a `nanochat` folder beside the project), never edited or copied. The measured copy of
nanochat's `optim.py` that `test_nanochat_muon.py` built in the same process is used again: a second copy of its compiled
kernels, under the same file name, fails in PyTorch 2.6's Dynamo (seen here, Dec 14, 2026).
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import pytest
import torch

import tensorquill
from tensorquill import evidence as ev

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("nanochat_muon", HERE / "nanochat_muon.py")
nm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nm)

ROOT = nm.find_nanochat()
pytestmark = pytest.mark.skipif(ROOT is None, reason="no nanochat clone beside the project (set NANOCHAT_PATH)")

STEPS, AT = ev.UPDATE_WINDOW + 8, ev.UPDATE_WINDOW + 4
SPIKES = {"healthy": {}, "rate x30": {"lr_spike": (AT, 30.0)}, "loss x1000": {"grad_spike": (AT, 1000.0)}}


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def runs(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA optimizer check requires a GPU")
    pytest.importorskip("filelock")
    nano = nm.load(ROOT)
    measured = sys.modules.get("nanochat_optim_measured")
    if measured is not None and hasattr(measured, "MeasuredMuonAdamW"):
        nano.measured = measured
    out = {}
    for name, spike in SPIKES.items():
        model = nm.tiny_model(nano, device=request.param)
        optimizer = nm.make_optimizer(nano, model, measured=True)
        sink = tensorquill.MemorySink()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with tensorquill.init(model, sink=sink, run_id=f"nanochat-{name}", every=4, updates=True, weights=False,
                                  update_adapters={optimizer: nm.update_rms}, heartbeat_seconds=None,
                                  stack_seconds=None):
                nm.train(model, optimizer, STEPS, **spike)
        names = [n for n, _ in model.named_parameters()]
        out[name] = (sink.records, tensorquill.build_evidence(sink.records), names)
    return out


def _update_spikes(evidence):
    return [i for i in evidence["incidents"] if i["kind"] == "update_spike"]


@pytest.mark.parametrize("name", SPIKES)
def test_every_parameter_is_read_on_every_step_and_the_kind_is_checked(runs, name):
    records, evidence, names = runs[name]
    assert [r["step"] for r in records] == list(range(STEPS))
    assert all(sorted(r["update_rms"]) == sorted(names) for r in records)
    assert not any("update_not_read" in r for r in records)
    check = evidence["kind_checks"]["update_spike"]
    assert (check["value"], check["enough_history"]) == ("checked", True)


def test_the_healthy_run_has_no_update_spike(runs):
    assert _update_spikes(runs["healthy"][1]) == []


def test_a_30x_rate_spike_after_warm_up_is_an_update_spike_at_its_step(runs):
    found = _update_spikes(runs["rate x30"][1])
    assert [(i["step"], i["class"]) for i in found] == [(AT, "anomaly")]
    assert found[0]["update_rms"] > 20 * found[0]["previous"]


def test_a_1000x_loss_spike_is_no_update_spike_and_is_counted_by_grad_spike(runs):
    evidence = runs["loss x1000"][1]
    assert _update_spikes(evidence) == []
    assert any(AT in i.get("spike_steps", []) or i["step"] == AT for i in evidence["incidents"] if i["kind"] == "grad_spike")
