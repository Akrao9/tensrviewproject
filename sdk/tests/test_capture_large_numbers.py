"""Large finite numbers are read as numbers, never as overflow (C22) or `inf` (BUG-04): norms, logits
and the probe's histograms and head numbers near float32's range.
"""

from __future__ import annotations

import math
import random

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import data as D
from tensorquill import probe as P
from tensorquill.sink import MemorySink


# ==== Lane AD3 (wave AD): C22 =====================================================================
# C22: two of the three overflow cases still counted and not read are read now (a squared norm
# past float32's range on MPS; logits near float32's largest value with both signs in one row),
# and the third (a BF16 logit past BF16's range) stays counted.
# Every test here failed on `eb5a71b` and passes with the lane's change.


MPS = torch.backends.mps.is_available()


DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not MPS, reason="no MPS"))]


def _numbers(hidden, weight, bias=None):
    sums = P._head_logit_sums(hidden, weight, bias)
    return P._head_numbers([{**sums, "input_dtype": "torch.float32", "weight_dtype": "torch.float32"}])


# --- C22 (a): a squared norm past float32's range on MPS ------------------------------------------


@pytest.mark.skipif(not MPS, reason="no MPS")
def test_c22_a_norm_whose_square_passes_float32_is_read_on_mps():
    # Every logit 1e20 over 1,000 entries: a norm of 3.16e21, whose square (1e43) is past float32's
    # range. Before, MPS added the squares in float32 and counted the position as overflow.
    numbers = _numbers(torch.ones(1, 4, device="mps"), torch.full((1000, 4), 2.5e19, device="mps"))
    assert numbers["positions"] == 1 and "overflow_positions" not in numbers and "not_read" not in numbers
    assert numbers["norm"] == pytest.approx(1e20 * 1000 ** 0.5, rel=1e-5)
    assert numbers["mean"] == pytest.approx(1e20, rel=1e-5)
    assert numbers["log_z"] == pytest.approx(1e20, rel=1e-5)


@pytest.mark.skipif(not MPS, reason="no MPS")
def test_c22_the_spread_and_gap_of_large_logits_are_read_on_mps():
    # A spread of 1e20 about a mean of 1e20: the squared deviations and the BF16 gap's squares are
    # past float32's range, and each was counted as overflow on MPS before.
    weight = torch.tensor([[2e20], [0.0]] * 500)
    numbers = _numbers(torch.ones(1, 1, device="mps"), weight.to("mps"))
    cpu = _numbers(torch.ones(1, 1), weight)
    assert numbers["positions"] == 1 and "overflow_positions" not in numbers
    for key in ("norm", "mean", "log_z", "gap", "gap_relative"):
        assert numbers[key] == pytest.approx(cpu[key], rel=1e-5), key
    assert numbers["gap"] / numbers["gap_relative"] == pytest.approx(1e20, rel=1e-5)


# --- C22 (c): both signs near float32's largest value ---------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_c22_logits_near_float32_max_with_both_signs_are_read(device):
    # 3e38, 3e38 and -3e38: a mean of 1e38, and -3e38 - 1e38 overflows float32.
    weight = torch.tensor([[3e38], [3e38], [-3e38]])
    numbers = _numbers(torch.ones(1, 1, device=device), weight.to(device))
    z = weight.double().reshape(-1)
    assert numbers["positions"] == 1 and numbers["nonfinite_positions"] == 0
    assert "overflow_positions" not in numbers and "not_read" not in numbers
    assert numbers["mean"] == pytest.approx(float(z.mean()), rel=1e-6)
    assert numbers["norm"] == pytest.approx(float(z.norm()), rel=1e-6)
    assert numbers["log_z"] == pytest.approx(float(torch.logsumexp(z, 0)), rel=1e-6)
    spread = float(z.std(unbiased=False))
    assert numbers["gap"] / numbers["gap_relative"] == pytest.approx(spread, rel=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_c22_both_signs_are_read_across_chunks(monkeypatch, device):
    monkeypatch.setattr(P, "CHUNK_ELEMENTS", 3)  # one position: three logits a chunk, four chunks
    weight = torch.tensor([[3e38], [1e38], [3e38], [-3e38], [-2e38], [3e38], [3e38], [-3e38], [2e38], [3e38], [0.0], [1.0]])
    numbers = _numbers(torch.ones(1, 1, device=device), weight.to(device))
    z = weight.double().reshape(-1)
    assert numbers["positions"] == 1 and "overflow_positions" not in numbers
    assert numbers["mean"] == pytest.approx(float(z.mean()), rel=1e-6)
    assert numbers["norm"] == pytest.approx(float(z.norm()), rel=1e-6)
    assert numbers["gap"] / numbers["gap_relative"] == pytest.approx(float(z.std(unbiased=False)), rel=1e-5)


def test_c22_only_the_broken_row_is_taken_again_and_its_neighbours_are_unchanged():
    # Three positions: an ordinary one, one with both signs near float32's largest value, and one
    # whose BF16 logit is past BF16's range, which is still counted as overflow, alone.
    # The third position's FP32 logit is 2 x 1.7e38 = 3.4e38, finite; in BF16 it rounds past 3.39e38.
    hidden = torch.tensor([[1e-38, 0.0], [1.0, 0.0], [0.0, 2.0]])
    weight = torch.tensor([[3e38, 1.7e38], [3e38, 0.0], [-3e38, 0.0]])
    numbers = _numbers(hidden, weight)
    assert numbers["positions"] == 2 and numbers["overflow_positions"] == 1 and numbers["nonfinite_positions"] == 0
    z = torch.nn.functional.linear(hidden.double(), weight.double())[:2]
    assert numbers["mean"] == pytest.approx(float(z.mean()), rel=1e-6)
    assert numbers["norm"] == pytest.approx(float(z.norm(dim=-1).mean()), rel=1e-6)


class _Head(nn.Module):
    """A model whose head gives every position the logits `bias`."""

    def __init__(self, bias: list[float]) -> None:
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.head = nn.Linear(4, len(bias))
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.copy_(torch.tensor(bias))

    def forward(self, ids):
        return self.head(self.embed(ids))


def test_c22_both_signs_are_read_in_the_record():
    model = _Head([3e38, 3e38, -3e38, 0.0])
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, probe=torch.arange(6).reshape(2, 3), probe_every=1,
                               probe_head="head")
    opt = torch.optim.SGD(model.embed.parameters(), lr=0.01)
    for _ in range(2):
        model.embed(torch.arange(4)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    session.close()
    heads = [r["probe"]["head"] for r in sink.records if "probe" in r]
    assert heads and all(h["positions"] == 6 and "overflow_positions" not in h for h in heads)
    assert heads[-1]["mean"] == pytest.approx(float(torch.tensor([3e38, 3e38, -3e38, 0.0]).double().mean()), rel=1e-6)
    assert math.isfinite(heads[-1]["gap_relative"])


# --- Router counting in proportion to the assignments ----------------------------------------------





# --- Item 7 (contract part 7): `layers_not_read` and `moe_source` on the record ---------------------





# ==== Lane V2 (wave V): C22 (SDK-11, SDK-17) ======================================================
# Each test reproduces a row of OPEN_BUGS.md and failed on the base commit (66b52d7).


# --- C22 (SDK-11, SDK-17): large finite numbers in the probe ----------------------------------


def test_c22_finite_logits_of_1e20_are_read_not_called_nonfinite():
    numbers = _numbers(torch.ones(1, 4), torch.full((1000, 4), 2.5e19))  # every logit 1e20
    assert numbers["positions"] == 1 and numbers["nonfinite_positions"] == 0 and "not_read" not in numbers
    assert numbers["norm"] == pytest.approx(1e20 * 1000 ** 0.5, rel=1e-5)
    assert numbers["mean"] == pytest.approx(1e20, rel=1e-5)


def test_c22_logits_beyond_the_sums_range_are_not_said_to_hold_nan_or_inf():
    # Finite FP32 logits whose float32 sum overflows; BF16 rounds 3.39e38 to its largest finite
    # value. Lane X4 (C22, open part): the mean is read, not counted as overflow.
    numbers = _numbers(torch.ones(1, 1), torch.tensor([[3.39e38], [3.39e38]]))
    assert numbers["nonfinite_positions"] == 0 and numbers["positions"] == 1
    assert "overflow_positions" not in numbers and "not_read" not in numbers
    # Nothing says NaN or Inf: no reason text, and every number read is finite.
    assert all(numbers[key] < float("inf") and numbers[key] == numbers[key] for key in ("norm", "mean", "log_z", "gap"))
    assert numbers["mean"] == pytest.approx(3.39e38, rel=1e-6)


def test_c22_a_bf16_pass_that_overflows_leaves_the_position_out_as_overflow():
    # 3.4e38 is finite in FP32 and past BF16's largest finite value: the BF16 logit is Inf.
    numbers = _numbers(torch.ones(1, 1), torch.tensor([[3.4e38], [0.0]]))
    assert numbers["nonfinite_positions"] == 0 and numbers["overflow_positions"] == 1


def test_c22_no_positions_is_not_said_to_hold_nan_or_inf():
    numbers = _numbers(torch.zeros(1, 0, 4), torch.randn(10, 4))
    assert numbers["positions"] == 0 and numbers["nonfinite_positions"] == 0
    assert numbers["not_read"] == "the head saw no positions"


def test_c22_genuinely_nonfinite_logits_are_still_counted():
    hidden = torch.randn(3, 4)
    hidden[1, 0] = float("inf")
    numbers = _numbers(hidden, torch.randn(8, 4))
    assert numbers["positions"] == 2 and numbers["nonfinite_positions"] == 1 and "overflow_positions" not in numbers


@pytest.fixture(params=[False, True], ids=["histc", "deterministic"])
def deterministic(request):
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(request.param)
    yield request.param
    torch.use_deterministic_algorithms(before)


@pytest.mark.parametrize("span", [1e36, 1e37, 1e38, 6e38])
def test_c22_histogram_counts_every_finite_value_at_any_span(deterministic, span):
    from tensorquill import probe as P

    values = (torch.linspace(-0.5, 0.5, 1000, dtype=torch.float64) * span).float()  # float32 linspace overflows
    assert values.isfinite().all()
    values[-1] = float("nan")
    out = P._histogram(values, 64)
    assert sum(out["counts"]) == 999 and out["nonfinite"] == 1
    assert (out["lo"], out["hi"]) == (float(values[0]), float(values[-2]))
    # The same as the histogram of the values scaled down by a power of two, where nothing overflows.
    assert out["counts"] == P._histogram(values * 2.0 ** -80, 64)["counts"]


def test_c22_histogram_of_two_values_near_the_float32_limits():
    from tensorquill import probe as P

    out = P._histogram(torch.tensor([-3e38, 3e38]), 8)
    assert out["counts"] == [1, 0, 0, 0, 0, 0, 0, 1] and out["nonfinite"] == 0


def test_c22_histogram_of_one_huge_value_counts_it():
    from tensorquill import probe as P

    for determinism in (False, True):
        before = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(determinism)
        try:
            out = P._histogram(torch.full((5,), 3e38), 8)
        finally:
            torch.use_deterministic_algorithms(before)
        assert sum(out["counts"]) == 5, determinism


# ==== Lane X4 (wave X): C22 =======================================================================
# Each test reproduces the open part of a row of OPEN_BUGS.md and failed on the base commit (727b71f).


# --- C22: a mean that overflows float32 in the probe's head numbers ------------------------------


def test_c22_logits_whose_float32_sum_overflows_are_read():
    # Eight logits of 3e38 each: finite in FP32 and BF16, their sum (2.4e39) is past float32's range.
    numbers = _numbers(torch.ones(1, 1), torch.full((8, 1), 3e38))
    assert numbers["positions"] == 1 and "overflow_positions" not in numbers and "not_read" not in numbers
    assert numbers["mean"] == pytest.approx(3e38, rel=1e-6)
    assert numbers["norm"] == pytest.approx(3e38 * 8 ** 0.5, rel=1e-6)
    assert numbers["log_z"] == pytest.approx(3e38, rel=1e-6)


def test_c22_a_centred_sum_that_overflows_float32_is_read():
    # A mean of 0 from +-3e38: the shift is 0, and the centred logits' float32 sum overflows.
    weight = torch.tensor([[3e38]] * 4 + [[-3e38]] * 4)
    numbers = _numbers(torch.ones(1, 1), weight)
    assert numbers["positions"] == 1 and "overflow_positions" not in numbers
    assert numbers["mean"] == 0.0
    assert numbers["norm"] == pytest.approx(3e38 * 8 ** 0.5, rel=1e-6)


def test_c22_the_overflowing_mean_is_read_across_chunks(monkeypatch):
    from tensorquill import probe as P

    monkeypatch.setattr(P, "CHUNK_ELEMENTS", 3)  # one position: three logits a chunk, three chunks
    weight = torch.tensor([[3e38], [2e38], [3e38], [3e38], [1e38], [3e38], [3e38], [2e38], [3e38]])
    numbers = _numbers(torch.ones(1, 1), weight)
    assert numbers["positions"] == 1 and "overflow_positions" not in numbers
    assert numbers["mean"] == pytest.approx(float(weight.double().mean()), rel=1e-6)
    spread = float(weight.double().std(unbiased=False))
    assert numbers["gap_relative"] is not None and numbers["gap"] / numbers["gap_relative"] == pytest.approx(spread, rel=1e-5)


def test_c22_ordinary_logits_give_the_same_numbers_as_before():
    torch.manual_seed(0)
    hidden, weight, bias = torch.randn(5, 7, 16), torch.randn(50, 16), torch.randn(50)
    numbers = _numbers(hidden, weight, bias)
    z = torch.nn.functional.linear(hidden.reshape(-1, 16), weight, bias).double()
    assert numbers["positions"] == 35
    assert numbers["mean"] == pytest.approx(float(z.mean()), rel=1e-6, abs=1e-9)
    assert numbers["norm"] == pytest.approx(float(z.norm(dim=-1).mean()), rel=1e-6)
    assert numbers["log_z"] == pytest.approx(float(torch.logsumexp(z, -1).mean()), rel=1e-6)


class _OneLogitHead(torch.nn.Module):
    def __init__(self, logit: float, vocab: int = 32) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(8, 4)
        self.head = torch.nn.Linear(4, vocab)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.fill_(logit)  # every logit of every position is `logit`

    def forward(self, ids):
        return self.head(self.embed(ids))


def _probe_records(model):
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, probe=torch.arange(6).reshape(2, 3), probe_every=1,
                               probe_head="head")
    opt = torch.optim.SGD(model.embed.parameters(), lr=0.01)
    for _ in range(2):
        model.embed(torch.arange(4)).pow(2).mean().backward()  # the head is left as it is
        opt.step()
        opt.zero_grad()
    session.close()
    return [r["probe"]["head"] for r in sink.records if "probe" in r]


def test_c22_a_head_whose_float32_mean_overflows_is_read_in_the_record():
    heads = _probe_records(_OneLogitHead(3e38))  # 32 logits of 3e38: a float32 sum of 9.6e39
    assert heads and all(h["positions"] == 6 and "overflow_positions" not in h for h in heads)
    assert heads[-1]["mean"] == pytest.approx(3e38, rel=1e-6)


def test_c22_positions_that_still_overflow_are_counted_in_the_record():
    # 3.4e38 is finite in FP32 and past BF16's range: the BF16 pass's logits are Inf.
    heads = _probe_records(_OneLogitHead(3.4e38))
    assert heads and all(h["positions"] == 0 and h["overflow_positions"] == 6 for h in heads)
    assert all(h["nonfinite_positions"] == 0 and "overflow" in h["not_read"] for h in heads)


def test_c22_a_position_with_a_nan_leaves_the_others_and_an_overflowing_mean_read():
    hidden = torch.tensor([[1.0], [float("nan")], [2.0]])
    weight = torch.full((8, 1), 1.5e38)  # position 2: eight logits of 3e38, a float32 sum past its range
    numbers = _numbers(hidden, weight)
    assert numbers["positions"] == 2 and numbers["nonfinite_positions"] == 1 and "overflow_positions" not in numbers
    assert numbers["mean"] == pytest.approx((1.5e38 + 3e38) / 2, rel=1e-6)


def test_c16_the_step_record_of_a_mixed_batch_is_v3_and_differs_from_its_integers():
    def recorded(batch):
        sink = tensorquill.MemorySink()
        model = torch.nn.Linear(2, 1)
        session = tensorquill.init(model, sink=sink)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        session.data(batch)
        model(torch.ones(1, 2)).sum().backward()
        opt.step()
        session.close()
        return [r["data"]["batch_hash"] for r in sink.records if "batch_hash" in (r.get("data") or {})]

    mixed, ints = recorded([1, True]), recorded([1, 1])
    assert mixed == [D.batch_hash([1, True])] and ints == [D.batch_hash([1, 1])]
    assert mixed[0].startswith("v3:") and ints[0].startswith("v2:")


# ==== Wave AO, lane AO-1: BUG-04 ==================================================================
# Committed failing before its fix on `453f1e2`; the tests that need Apple's MPS skip where it is
# not there.


# ---- BUG-04: a finite gradient norm of any float64 size is recorded finite -----------------------
#
# `record_grad_norm` added each norm's square into a float32 buffer, so a finite norm above about
# 1.8e19 (a float64 model's, or one a caller passes) became `inf` and a false `non_finite` incident
# fired; a Python float above about 1.3e154 raised `OverflowError` into training. The buffer now holds
# the sum of squares with an exponent beside it, on the session's device with no sync, and the square
# root is taken on the host when the record is written, as before.

_HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def _clip_run(model, inputs, scale, *, max_norm=1.0, groups=1):
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    sink = MemorySink()
    with tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None):
        (model(inputs) * scale).sum().backward()
        params = list(model.parameters())
        norms = [torch.nn.utils.clip_grad_norm_(params[i::groups], max_norm=max_norm) for i in range(groups)]
        optimizer.step()
    return sink.records, norms


def test_a_float64_models_norm_above_float32s_range_is_recorded_finite_and_fires_nothing():
    torch.manual_seed(0)
    model = nn.Linear(2, 1, bias=False, dtype=torch.float64)
    records, (norm,) = _clip_run(model, torch.ones(1, 2, dtype=torch.float64), 2e20)
    assert math.isfinite(float(norm)) and float(norm) > 1e20
    assert records[0]["clip_grad_norm"] == pytest.approx(float(norm), rel=1e-6, abs=0)
    evidence = tensorquill.build_evidence(records, detectors="python")
    assert "non_finite" not in [incident["kind"] for incident in evidence["incidents"]]


def test_two_clipping_calls_far_above_float32s_range_add_up_finite():
    torch.manual_seed(0)
    model = nn.Linear(2, 2, dtype=torch.float64)
    records, norms = _clip_run(model, torch.ones(1, 2, dtype=torch.float64), 1e100, groups=2)
    expected = math.hypot(*(float(n) for n in norms))
    assert math.isfinite(expected) and expected > 1e100
    assert records[0]["clip_grad_norm"] == pytest.approx(expected, rel=1e-6, abs=0)


@pytest.mark.parametrize("norms", [[1e200], [1e300, 1e300], [1e-300, 2e-300], [3.0, 4.0]])
@pytest.mark.parametrize("kind", ["float", "cpu_float64_tensor"])
def test_a_norm_given_by_hand_of_any_float64_size_is_recorded_finite(norms, kind):
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    sink = MemorySink()
    with tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None) as session:
        model(torch.ones(1, 2)).sum().backward()
        for norm in norms:
            session.record_grad_norm(norm if kind == "float" else torch.tensor(norm, dtype=torch.float64))
        optimizer.step()
    assert sink.records[0]["clip_grad_norm"] == pytest.approx(math.hypot(*norms), rel=1e-6, abs=0)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_a_norm_that_is_not_finite_stays_not_finite(bad):
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    sink = MemorySink()
    with tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None) as session:
        model(torch.ones(1, 2)).sum().backward()
        session.record_grad_norm(torch.tensor(1.0))
        session.record_grad_norm(torch.tensor(bad))
        optimizer.step()
    written = sink.records[0]["clip_grad_norm"]
    assert not math.isfinite(float(written))
    assert math.isnan(float(written)) == math.isnan(bad)


@pytest.mark.parametrize("kind", ["float64_tensor", "float32_tensor", "python_float"])
def test_an_ordinary_norm_is_recorded_bit_for_bit_as_before(kind):
    """In float32's range nothing in a report moves: what the float32 buffer gave, the square root in
    float64 on the host of the float32 sum of squares. A tensor was moved to float32 and squared there;
    a Python float was squared in float64 and then rounded to float32 as it was added."""
    torch.manual_seed(1)
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    rng = random.Random(0)
    cases = [[1.2345678], [0.1], [0.1, 0.2, 0.3], [3.0, 4.0], [1e-3, 7e5], [1.8e19]]
    cases += [[rng.uniform(0, 100) for _ in range(rng.randint(1, 3))] for _ in range(60)]
    for norms in cases:
        sink = MemorySink()
        with tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None) as session:
            model(torch.ones(1, 2)).sum().backward()
            for norm in norms:
                if kind == "python_float":
                    session.record_grad_norm(norm)
                else:
                    dtype = torch.float64 if kind == "float64_tensor" else torch.float32
                    session.record_grad_norm(torch.tensor(norm, dtype=dtype))
            optimizer.step()
            optimizer.zero_grad()
        before = torch.zeros((), dtype=torch.float32)
        for norm in norms:
            if kind == "python_float":
                before.add_(float(norm) ** 2)
            else:
                dtype = torch.float64 if kind == "float64_tensor" else torch.float32
                before.add_(torch.tensor(norm, dtype=dtype).to(before).square())
        assert sink.records[0]["clip_grad_norm"] == math.sqrt(float(before)), norms


@pytest.mark.skipif(not _HAS_MPS, reason="needs Apple's MPS")
@pytest.mark.parametrize("given", ["mps_tensors", "python_floats", "cpu_float64_tensors"])
def test_on_mps_with_no_float64_a_finite_norm_of_any_float64_size_is_recorded_finite(given):
    model = nn.Linear(2, 2).to("mps")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    sink = MemorySink()
    norms = {"mps_tensors": [3e38, 3e38], "python_floats": [1e300, 1e300], "cpu_float64_tensors": [1e300, 2e-300]}[given]
    with tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None) as session:
        assert session.device.type == "mps"
        model(torch.ones(1, 2, device="mps")).sum().backward()
        for norm in norms:
            if given == "mps_tensors":
                session.record_grad_norm(torch.tensor(norm, device="mps"))
            elif given == "python_floats":
                session.record_grad_norm(norm)
            else:
                session.record_grad_norm(torch.tensor(norm, dtype=torch.float64))
        optimizer.step()
    assert sink.records[0]["clip_grad_norm"] == pytest.approx(math.hypot(*norms), rel=1e-6, abs=0)


@pytest.mark.skipif(not _HAS_MPS, reason="needs Apple's MPS")
def test_on_mps_three_and_four_still_make_exactly_five():
    model = nn.Linear(2, 2).to("mps")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    sink = MemorySink()
    with tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None) as session:
        model(torch.ones(1, 2, device="mps")).sum().backward()
        session.record_grad_norm(torch.tensor(3.0, device="mps"))
        session.record_grad_norm(torch.tensor(4.0, device="mps"))
        optimizer.step()
    assert sink.records[0]["clip_grad_norm"] == 5.0



@pytest.mark.parametrize("norms", [[1e-25], [3e-30, 4e-30], [1e-40], [1e-25, 1.0]])
def test_a_float32_norm_too_small_to_square_in_float32_is_recorded_not_as_zero(norms):
    """AUDIT B-18: a float32 norm's square underflowed below about 1e-23 (there was a split for large values and none
    for small), so 1e-25 as a float32 tensor was recorded as exactly 0: a vanishing gradient read as a zero one."""
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    sink = MemorySink()
    with tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None) as session:
        model(torch.ones(1, 2)).sum().backward()
        given = [torch.tensor(norm, dtype=torch.float32) for norm in norms]
        for norm in given:
            session.record_grad_norm(norm)
        optimizer.step()
    expected = math.hypot(*(float(norm) for norm in given))
    assert sink.records[0]["clip_grad_norm"] == pytest.approx(expected, rel=1e-6, abs=0)
