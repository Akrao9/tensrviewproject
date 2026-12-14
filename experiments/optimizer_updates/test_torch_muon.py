"""What `torch_muon.py` claims about measuring `update_rms` for `torch.optim.Muon` on one rank.

Run from `sdk/`: `pytest -ra ../experiments/optimizer_updates/test_torch_muon.py`. `torch.optim.Muon` is not in
PyTorch 2.6, the declared floor, so there every test skips.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("torch_muon", HERE / "torch_muon.py")
tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm)

pytestmark = pytest.mark.skipif(not tm.has_muon(), reason="this PyTorch has no torch.optim.Muon")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA optimizer check requires a GPU")
    return request.param

REASON = ("Muon is not Adam or AdamW: the update size is worked out from the two moments Adam keeps "
          "(exp_avg and exp_avg_sq), which this optimizer does not have")


def test_the_kept_direction_is_the_change_applied_and_matches_the_float64_reference(device):
    rows = tm.compare_reference(device=device)["rows"]
    assert {row["name"] for row in rows} == {"0.weight", "2.weight", "4.weight"}
    for row in rows:
        assert row["dim"] == 0 and row["device"].split(":")[0] == device
        assert row["measured"] == pytest.approx(row["change"], rel=1e-5), row
        assert row["measured"] == pytest.approx(row["same_precision"], rel=1e-6), row
        assert row["measured"] == pytest.approx(row["reference"], rel=0.1), row


def test_keeping_the_direction_leaves_the_step_unchanged(device):
    assert tm.measured_and_plain_agree(device=device) == []


def test_a_seeded_learning_rate_spike_shows_and_a_gradient_spike_does_not_raise_the_update(device):
    spike = tm.seeded_spike(device=device)
    assert spike["lr"]["same_before"] and spike["grad"]["same_before"]
    for name, ratio in spike["lr"]["ratio"].items():
        assert ratio == pytest.approx(spike["factor"], rel=1e-4), name
    for name, ratio in spike["grad"]["ratio"].items():
        assert ratio < 1.5, name


def test_capture_off_and_on_train_alike_and_say_exactly_why_the_update_is_not_read(device):
    parity = tm.capture_parity(device=device)
    records = parity["records"]
    assert parity["params_differ"] == [] and parity["grads_differ"] == []
    assert [r["step"] for r in records] == list(range(6))
    assert records[0]["update_not_read"] == {"Muon": REASON}
    assert not any("update_rms" in r for r in records)
    assert [r["lr"] for r in records] == parity["rates"]
    for record, norms in zip(records, parity["norms"]):
        for name, norm in norms.items():
            assert record["grad_norms"][name] == pytest.approx(norm, rel=1e-5), name


def test_an_optimizer_other_than_muon_itself_is_refused():
    model = tm.tiny_model()
    with pytest.raises(TypeError, match="torch.optim.Muon itself"):
        tm.attach(torch.optim.SGD(model.parameters(), lr=0.1))
    with pytest.raises(TypeError, match="attach"):
        tm.update_rms(torch.optim.Muon(model.parameters()))
