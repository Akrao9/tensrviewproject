"""What `nanochat_muon.py` claims about measuring `update_rms` for nanochat's `MuonAdamW` on one rank.

Run from `sdk/`, as the other experiments' tests are run: `pytest -ra ../experiments/optimizer_updates/test_nanochat_muon.py`.
CI's extras job runs this file, where every case skips for want of a clone and is named there as an expected skip.
The tests need a nanochat clone (`NANOCHAT_PATH`, or a `nanochat` folder beside the project) and skip without one.
Each runs on the CPU and, where CUDA is present, on the GPU; the CUDA cases have only been written, not run.
"""
from __future__ import annotations

import importlib.util
import math
import os
import warnings
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("nanochat_muon", HERE / "nanochat_muon.py")
nm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nm)

ROOT = nm.find_nanochat()
pytestmark = pytest.mark.skipif(ROOT is None, reason="no nanochat clone beside the project (set NANOCHAT_PATH)")

REASON = ("MuonAdamW is not Adam or AdamW: it keeps exp_avg and exp_avg_sq, but its update is not known to be worked "
          "out from them by Adam's formula")


@pytest.fixture(scope="module")
def nano():
    pytest.importorskip("filelock")
    return nm.load(ROOT)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA optimizer check requires a GPU")
    return request.param


def _low_precision(nano):
    return nano.common.COMPUTE_DTYPE != torch.float32


def test_the_required_change_adds_one_return_line_to_each_kernel_and_removes_nothing(nano):
    diff = nm.required_change(nano).splitlines()
    added = [line[1:] for line in diff if line.startswith("+") and not line.startswith("+++")]
    removed = [line for line in diff if line.startswith("-") and not line.startswith("---")]
    assert removed == []
    assert added == [patch[2].rstrip("\n") for patch in nm.PATCHES]
    assert all(line.startswith("    return ") for line in added)


def test_a_changed_nanochat_is_refused_by_the_kernel_it_no_longer_matches():
    source = "def adamw_step_fused():\n    exp_avg_sq.copy_(exp_avg_sq32)\n"
    with pytest.raises(RuntimeError, match="muon_step_fused"):
        nm.patched_source(source)
    with pytest.raises(RuntimeError, match="adamw_step_fused"):
        nm.patched_source(source.replace("exp_avg_sq.copy_", "exp_avg_sq.set_"))


def test_the_measured_optimizer_trains_to_the_same_bits_as_the_stock_one(nano, device):
    agree = nm.stock_and_measured_agree(nano, device=device)
    assert agree["parameters"] == 21
    assert agree["differ"] == []


def test_every_parameter_is_measured_once_as_a_detached_scalar_on_its_device_in_its_group_kind(nano, device):
    model = nm.tiny_model(nano, device=device)
    optimizer = nm.make_optimizer(nano, model, measured=True)
    x, y = nm.batches(1, device=device)[0]
    model(x, y).backward()
    optimizer.step()
    measured, kinds = nm.update_rms(optimizer), nm.update_kinds(optimizer)
    assert set(measured) == set(model.parameters())
    for group in optimizer.param_groups:
        for p in group["params"]:
            value = measured[p]
            assert isinstance(value, torch.Tensor) and value.dim() == 0 and not value.requires_grad
            assert value.device == p.device and kinds[p] == group["kind"]
    assert sorted(set(kinds.values())) == ["adamw", "muon"]
    with pytest.raises(TypeError, match="keeps no direction"):
        nm.update_rms(nm.make_optimizer(nano, model))


def test_the_measured_rms_equals_the_float64_reference_in_both_branches(nano, device):
    result = nm.compare_reference(nano, device=device)
    low = _low_precision(nano)
    assert set(result["worst"]) == {"adamw", "muon"}
    for kind, worst in result["worst"].items():
        assert worst["rms"] < (1e-3 if low else 1e-4), (kind, worst)
        assert worst["after"] < (1e-1 if low else 1e-3), (kind, worst)
    assert result["edge"] < 1e-4 * result["elements"]
    assert {row["kind"] for row in result["rows"] if row["reference"] > 0} == {"adamw", "muon"}


def test_each_stacked_matrix_is_reduced_on_its_own_and_mapped_back_to_its_parameter(nano, device):
    found = nm.stack_mapping(nano, device=device)
    assert found["kinds"] == ["adamw"] * 2 + ["muon"] * 5
    assert found["dims"] == [0] * 7 and set(found["devices"]) == {device if device == "cpu" else "cuda:0"}
    measured, reference = found["measured"], found["reference"]
    assert measured[2] == 0.0
    assert math.isnan(measured[3]) and math.isnan(reference[3])
    assert not found["whole_stack_finite"]
    for i in (0, 1, 4, 5, 6):
        assert math.isfinite(measured[i]) and measured[i] == pytest.approx(reference[i], rel=1e-4)
    for i in (4, 5, 6):
        assert measured[i] == pytest.approx(found["level"][i], rel=1e-4)
    assert measured[5] / measured[4] == pytest.approx(math.sqrt(2), rel=1e-4)


@pytest.mark.parametrize("shape", [(8, 32), (32, 32), (64, 64), (32, 8)], ids=["8x32", "32x32", "64x64", "32x8"])
def test_a_change_of_the_gradients_rank_leaves_the_muon_matrix_update_at_its_level(nano, device, shape):
    """Dense and rank-one gradients of one norm at one rate, the construction under which `torch.optim.Muon`'s update
    differs by 0.10 to 0.26 times (`test_torch_muon_rank.py`): nanochat's Muon step gives both the level of
    `muon_level` within 1e-5, on the first step and over six steps of momentum (measured within 1.1e-6 on the CPU,
    Dec 14, 2026)."""
    found = nm.rank_steps(nano, shape, steps=6, device=device)
    assert found["rank_one"]["norm"] == pytest.approx(found["dense"]["norm"], rel=1e-5)
    level = nm.muon_level(*shape, found["lr"])
    for name in ("dense", "rank_one"):
        assert found[name]["change"] == pytest.approx([level] * 6, rel=1e-5), name


@pytest.mark.parametrize("lr", [0.2, 0.01])
def test_the_adamw_direction_is_taken_before_bfloat16_storage_rounding(nano, device, lr):
    found = nm.storage_rounding(nano, lr=lr, device=device)
    assert found["same_as_stock"]
    for row in found["rows"]:
        assert row["measured"] == pytest.approx(row["reference"], rel=1e-5)
    if lr == 0.01:
        assert max(abs(r["stored_change"] / r["reference"] - 1) for r in found["rows"]) > 1e-3


def test_a_seeded_learning_rate_spike_shows_in_every_parameter_and_a_gradient_spike_not_in_muon(nano, device):
    spike = nm.seeded_spike(nano, device=device)
    assert spike["lr"]["same_before"] and spike["grad"]["same_before"]
    lr_ratio, grad_ratio = spike["lr"]["ratio"], spike["grad"]["ratio"]
    assert len(lr_ratio) == 21
    for name, ratio in lr_ratio.items():
        assert ratio == pytest.approx(spike["factor"], rel=1e-4), name
    muon = [n for n, kind in spike["kinds"].items() if kind == "muon"]
    assert len(muon) == 13
    for name in muon:
        assert grad_ratio[name] == pytest.approx(1.0, abs=1e-4), name
    before = [row for row in spike["healthy"][: spike["at"]]]
    assert all(row[name] > 0 for row in before[1:] for name in muon)


def test_capture_off_and_on_train_alike_and_say_exactly_why_the_update_is_not_read(nano, device):
    parity = nm.capture_parity(nano, device=device)
    records = parity["records"]
    assert parity["params_differ"] == [] and parity["grads_differ"] == []
    assert [r["step"] for r in records] == list(range(6))
    assert records[0]["update_not_read"] == {"MuonAdamW": REASON}
    assert not any("update_rms" in r for r in records)
    assert [r["lr"] for r in records] == parity["rates"]
    for record, norms in zip(records, parity["norms"]):
        assert set(record["grad_norms"]) == set(norms)
        for name, norm in norms.items():
            assert record["grad_norms"][name] == pytest.approx(norm, rel=1e-5, abs=1e-12), name


def test_compiling_with_capture_adds_no_graph_break_and_no_recompile(nano, device):
    import tensorquill
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(Path(tensorquill.__file__).parents[1]), env.get("PYTHONPATH")) if p)
    backend = "aot_eager" if device == "cpu" else "inductor"
    off = nm.run_arm(False, backend, nanochat=str(ROOT), env=env, device=device)
    on = nm.run_arm(True, backend, nanochat=str(ROOT), env=env, device=device)
    assert off["graph_breaks"] == {} and on["graph_breaks"] == {}
    for key in ("frames_ok", "unique_graphs", "frames_compiled", "compiled_more_than_once"):
        assert on[key] == off[key], key
    assert on["steps"] == list(range(6)) and on["layers_recorded"]
    assert set(off["compiled_more_than_once"]) == {"adamw_step_fused", "muon_step_fused"}


def test_the_measured_step_adds_no_host_synchronization_on_cuda(nano):
    if not torch.cuda.is_available():
        pytest.skip("CUDA optimizer check requires a GPU")
    counts = {}
    for measured in (False, True):
        model = nm.tiny_model(nano, device="cuda")
        optimizer = nm.make_optimizer(nano, model, measured=measured)
        data = nm.batches(2, device="cuda")
        model(*data[0]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
        model(*data[1]).backward()
        torch.cuda.synchronize()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                optimizer.step()
                if measured:
                    nm.update_rms(optimizer)
            finally:
                torch.cuda.set_sync_debug_mode(0)
        counts[measured] = sum("synchroniz" in str(w.message).lower() for w in caught)
    assert counts[True] == counts[False]
