"""A change of the gradient's rank at one learning rate moves `torch.optim.Muon`'s update (`torch_muon.py`), on one rank.

An orthogonalised step does not fix the update's size by the rate and the matrix's shape alone: it also follows the
singular values of what it orthogonalises. Two gradients of one norm, one dense and one with all of it in one singular
value (`rank_gradients`), give updates whose RMS differs by a factor set by the shape, at the same rate. Measured on the
CPU (Dec 14, 2026, macOS, PyTorch 2.15.0): rank-one over dense 0.248 for 8 by 32 (0.0004297 against 0.0017322 at a
rate of 0.01, as the repository's owner measured), 0.143 for 32 by 32, 0.0995 for 64 by 64 and 0.265 for 32 by 8, on
the first step and the same within 1.5% over six steps of momentum. Mid-run, at a rate of 0.02 after 104 steps of one
gradient: a rank-one history then a dense gradient moved the update at that step by 3.8 times (8 by 32 and 32 by 8),
7.4 times (32 by 32) and 10.0 times (64 by 64); a dense history then a rank-one gradient moved it by less than 1.1
times at that step, since the momentum still holds the dense direction. Through TensorQuill (the direction given as the
optimizer's update reader) the records hold the same sizes at a constant `lr`; each rise is under `update_spike`'s limit
on a flat history (21 times the level), so the kind is checked and raises nothing, and `grad_spike` raises nothing, the
gradient's norm being the same. The tolerances are 10% on each factor, for bfloat16 orthogonalisation elsewhere.

A case whose rise passes the limit was measured once and is not held here: from a rank-one history to a dense gradient
the rise was 23.0 times for 320 by 320 (10.3 s on an Apple M-series CPU) and 25.0 times for 384 by 384 (25.5 s), and `update_spike`
was raised at the switch with `lr` constant and no `grad_spike`. Too slow for this suite, and the 320 by 320 margin is
within what another platform's bfloat16 rounding might take.

Run from `sdk/`: `pytest -ra ../experiments/optimizer_updates/test_torch_muon_rank.py`. `torch.optim.Muon` is not in
PyTorch 2.6, the declared floor, so there every test skips.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from tensorquill import evidence as ev

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("torch_muon", HERE / "torch_muon.py")
tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm)

pytestmark = pytest.mark.skipif(not tm.has_muon(), reason="this PyTorch has no torch.optim.Muon")

SHAPE_IDS = [f"{rows}x{cols}" for rows, cols in tm.SHAPES]
FIRST_STEP = {(8, 32): 0.248, (32, 32): 0.143, (64, 64): 0.0995, (32, 8): 0.265}
RISE_AT_SWITCH = {(8, 32): 3.81, (32, 32): 7.37, (64, 64): 10.0, (32, 8): 3.81}
STEPS, SWITCH = ev.UPDATE_WINDOW + 8, ev.UPDATE_WINDOW + 4


@pytest.mark.parametrize("shape", tm.SHAPES, ids=SHAPE_IDS)
def test_two_gradients_of_one_norm_and_rate_give_updates_that_differ_by_their_rank(shape):
    found = tm.rank_steps(shape, steps=6)
    dense, rank_one = found["dense"], found["rank_one"]
    assert rank_one["norm"] == pytest.approx(dense["norm"], rel=1e-5)
    for side in (dense, rank_one):
        for kept, change in zip(side["kept"], side["change"]):
            assert kept == pytest.approx(change, rel=1e-5)
    ratios = [low / high for low, high in zip(rank_one["kept"], dense["kept"])]
    for step, ratio in enumerate(ratios):
        assert ratio == pytest.approx(FIRST_STEP[shape], rel=0.1), (step, ratios)
    if shape == (8, 32):
        assert dense["kept"][0] == pytest.approx(0.0017322, rel=0.05)
        assert rank_one["kept"][0] == pytest.approx(0.00042969, rel=0.05)


@pytest.fixture(scope="module")
def switches():
    return {}


def _switch(switches, shape, direction):
    key = (shape, direction)
    if key not in switches:
        first, then = direction.split("_to_")
        switches[key] = tm.rank_switch(shape, first, then, STEPS, SWITCH)
    return switches[key]


def _records_hold_what_the_optimizer_kept_at_a_constant_rate(run):
    records = run["records"]
    assert [r["step"] for r in records] == list(range(STEPS))
    assert not any("update_not_read" in r for r in records)
    assert [r["update_rms"]["weight"] for r in records] == pytest.approx(run["kept"], rel=1e-6)
    assert {repr(r["lr"]) for r in records} == {repr(records[0]["lr"])}
    assert records[0]["lr"] == pytest.approx([0.02])
    norms = [r["grad_norm"] for r in records]
    assert norms == pytest.approx([run["norms"]["dense"]] * STEPS, rel=1e-5)
    return [r["update_rms"]["weight"] for r in records]


@pytest.mark.parametrize("shape", tm.SHAPES, ids=SHAPE_IDS)
def test_a_rank_one_history_then_a_dense_gradient_raises_the_recorded_update_at_one_rate(switches, shape):
    """The rise at the switch is recorded at its step, on a history that is flat (one value), and stays under the
    flat-history limit of 21 times: `update_spike` is checked with enough history and raises nothing. The verdict is for
    a history flat to the bit, as measured on macOS (Apple M-series); a history whose bfloat16 orthogonalisation rounds
    one step differently has a spread, its limit is 20 times that spread, and the same rise would be raised, so the
    flatness is asserted first and a failure there names the cause."""
    run = _switch(switches, shape, "rank_one_to_dense")
    sizes = _records_hold_what_the_optimizer_kept_at_a_constant_rate(run)
    assert len(set(sizes[:SWITCH])) == 1, sorted(set(sizes[:SWITCH]))
    rise = sizes[SWITCH] / sizes[SWITCH - 1]
    assert rise == pytest.approx(RISE_AT_SWITCH[shape], rel=0.1)
    assert rise < 1 + 1 / ev.UPDATE_ALPHA
    evidence = run["evidence"]
    check = evidence["kind_checks"]["update_spike"]
    assert (check["value"], check["enough_history"]) == ("checked", True)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "checked"
    assert [i["kind"] for i in evidence["incidents"] if i["kind"] in ("update_spike", "grad_spike")] == []


@pytest.mark.parametrize("shape", tm.SHAPES, ids=SHAPE_IDS)
def test_a_dense_history_then_a_rank_one_gradient_moves_the_update_little_at_its_step(switches, shape):
    """Momentum carries the dense direction past the switch, so the update at that step is within 10% of the one before;
    nothing is raised."""
    run = _switch(switches, shape, "dense_to_rank_one")
    sizes = _records_hold_what_the_optimizer_kept_at_a_constant_rate(run)
    assert sizes[SWITCH] / sizes[SWITCH - 1] == pytest.approx(1.0, abs=0.1)
    evidence = run["evidence"]
    check = evidence["kind_checks"]["update_spike"]
    assert (check["value"], check["enough_history"]) == ("checked", True)
    assert [i["kind"] for i in evidence["incidents"] if i["kind"] in ("update_spike", "grad_spike")] == []


def test_the_rank_switch_reads_the_same_with_tensorquill_on_and_off():
    on = tm.rank_switch((8, 32), "rank_one", "dense", 12, 6)
    off = tm.rank_switch((8, 32), "rank_one", "dense", 12, 6, capture=False)
    assert on["kept"] == off["kept"]
