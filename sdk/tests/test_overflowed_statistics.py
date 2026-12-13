"""A statistic that overflowed float32 while summing finite values is never a `non_finite` value (FIX-overflow,
Dec 13, 2026, after the validation runs of Dec 12 found two false `non_finite` incidents).

The rule: `non_finite` fires only when a value of the tensor itself is NaN or infinite. For a layer that is read from
its `abs_max`, the largest magnitude of its output: an `abs_max` that is not finite (or not recorded) is a non-finite
value, and a `mean` or `std` that reads inf or NaN while the `abs_max` beside it is finite and large enough for a
float32 sum of at most 2**63 such values to overflow (`evidence_steps.OVERFLOW_PEAK`) overflowed in its sum and is
reported under `not_checked` as `layer_overflow` with the finite peak. A parameter's gradient norm is still summed
in float32, so a finite norm above about 1.8e19 is recorded as inf and raises `non_finite`: a documented limit, held
by the last test."""

from __future__ import annotations

import math

import pytest
import torch

import tensorquill
from tensorquill import evidence as ev
from tensorquill import judge as jd


def layer(mean, std, abs_max, zero_frac=0.0):
    return {"mean": mean, "std": std, "abs_max": abs_max, "zero_frac": zero_frac}


def records_with(stats_at: dict[int, dict], steps: int = 6) -> list[dict]:
    out = []
    for step in range(steps):
        stats = stats_at.get(step, layer(0.0, 1.0, 3.0))
        out.append({"run_id": "ovf", "rank": 0, "attempt": 1, "step": step, "grad_norm": 1.0,
                    "grad_norms": {"blk.weight": 1.0}, "layers": {"blk": stats, "other": layer(0.0, 1.0, 3.0)}})
    return out


def non_finite(evidence: dict) -> list[dict]:
    return [i for i in evidence["incidents"] if i["kind"] == "non_finite"]


def overflow_entry(evidence: dict) -> dict | None:
    return next((n for n in evidence.get("not_checked", []) if n.get("check") == "layer_overflow"), None)


@pytest.mark.parametrize("stats, names", [
    (layer(0.0, "inf", 1e18), ["std"]),
    (layer("inf", "inf", 3e37), ["mean", "std"]),
    (layer("nan", "nan", 3e38), ["mean", "std"]),
    (layer(0.0, math.inf, 1e18), ["std"]),
    (layer("inf", 0.0, 1e35), ["mean"]),
    (layer(0.0, "inf", 3.1e9), ["std"]),
    (layer("-inf", 1.0, 3.7e19), ["mean"]),
])
def test_a_mean_or_std_not_finite_beside_a_finite_abs_max_is_an_overflow_not_non_finite(stats, names):
    evidence = tensorquill.build_evidence(records_with({2: stats, 4: stats}))
    assert non_finite(evidence) == []
    entry = overflow_entry(evidence)
    assert entry is not None and entry["coverage"] == "partial" and "kinds" not in entry
    assert entry["modules"] == ["blk"] and entry["step"] == 2 and entry["steps"] == 2 and entry["last_step"] == 4
    peak = stats["abs_max"]
    assert entry["overflowed"] == {"blk": {"step": 2, "stats": names, "abs_max": peak}}
    assert "blk: " + " and ".join(names) + " at step 2" in entry["reason"]
    assert evidence["kind_checks"]["non_finite"]["value"] == "checked"


@pytest.mark.parametrize("stats", [
    layer("nan", "nan", "inf"),
    layer("nan", "nan", "-inf"),
    layer("nan", "nan", "nan"),
    layer(0.0, "inf", math.inf),
    {"mean": 0.0, "std": "inf"},
    layer(0.0, "inf", None),
    layer(0.0, "inf", "1e18"),
    layer(0.0, 1.0, 3.0, "nan"),
    layer("nan", 1.0, 1.0),
    layer(0.0, "inf", 1.0),
    layer(math.nan, 1.0, 1e18),
    layer("inf", 0.0, 3.6e19),
    layer(0.0, "inf", 3.0e9),
])
def test_a_layer_whose_statistic_cannot_have_overflowed_is_still_non_finite(stats):
    """No finite abs_max, or one too small for float32 sums of at most 2**63 such values to overflow the statistic
    (3.7e19 for a mean, 3.0e9 for a std: `OVERFLOW_PEAK`), and a statistic that is not finite is raised."""
    evidence = tensorquill.build_evidence(records_with({3: stats}))
    hits = non_finite(evidence)
    assert len(hits) == 1 and hits[0]["step"] == 3 and hits[0]["layers"] == ["blk"]
    assert overflow_entry(evidence) is None


def test_an_overflow_before_a_true_non_finite_value_leaves_the_incident_at_the_true_one():
    records = records_with({1: layer(0.0, "inf", 1e18), 4: layer("nan", "nan", "nan")}, steps=8)
    evidence = tensorquill.build_evidence(records)
    hits = non_finite(evidence)
    assert len(hits) == 1 and hits[0]["step"] == 4 and hits[0]["layers"] == ["blk"]
    entry = overflow_entry(evidence)
    assert entry["step"] == 1 and entry["steps"] == 1


def test_one_record_with_both_names_only_the_layer_that_held_a_non_finite_value():
    records = records_with({}, steps=4)
    records[2]["layers"] = {"blk": layer(0.0, "inf", 1e18), "other": layer("nan", "nan", "inf")}
    evidence = tensorquill.build_evidence(records)
    assert non_finite(evidence)[0]["layers"] == ["other"]
    assert overflow_entry(evidence)["modules"] == ["blk"]


def test_an_overflow_on_a_skipped_step_is_no_non_finite_either():
    records = records_with({2: layer(0.0, "inf", 1e18)})
    records[2]["step_skipped"] = True
    evidence = tensorquill.build_evidence(records)
    assert non_finite(evidence) == [] and overflow_entry(evidence)["step"] == 2


def test_the_rank_judge_fed_one_record_at_a_time_gives_the_same_entry():
    records = records_with({1: layer(0.0, "inf", 1e18), 3: layer("nan", "inf", 4e19), 5: layer("nan", "nan", "nan")},
                           steps=9)
    records[3]["layers"]["other"] = layer(0.0, "inf", 5e17)
    whole = tensorquill.build_evidence(records)
    judge = ev.RankJudge()
    for record in records:
        assert judge.feed([dict(record)]) == "ok"
    fed = judge.evidence()
    assert overflow_entry(fed) == overflow_entry(whole)
    assert non_finite(fed) == non_finite(whole)
    assert overflow_entry(whole)["overflowed"]["other"] == {"step": 3, "stats": ["std"], "abs_max": 5e17}
    assert overflow_entry(whole)["overflowed"]["blk"] == {"step": 1, "stats": ["std"], "abs_max": 1e18}


def test_the_judges_report_carries_the_entry():
    evidence = tensorquill.build_evidence(records_with({2: layer(0.0, "inf", 1e18)}))
    report = jd.report_from_evidence(evidence, attempt=1, last_step=5, steps=6)
    assert overflow_entry(report) == overflow_entry(evidence)


def capture_grads(tmp_path, model, fill, steps=2, device="cpu", dtype=None):
    path = tmp_path / "run.jsonl"
    if dtype is not None:
        model = model.to(dtype)
    model = model.to(device)
    model.weight.register_hook(fill)
    session = tensorquill.init(model, run_id="ovf", sink=tensorquill.JsonlSink(path), every=1, capture="full",
                               heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for _ in range(steps):
            optimizer.zero_grad()
            model(torch.randn(2, 64, device=device, dtype=dtype)).float().sum().backward()
            optimizer.step()
    records = tensorquill.load_records(path)
    return records, tensorquill.build_evidence(records)


def test_a_finite_gradient_whose_squares_overflow_float32_is_still_recorded_as_inf(tmp_path):
    """The documented limit (sdk/README.md, "`non_finite` and overflowed statistics"): a parameter's gradient norm is
    summed in float32 from its squares, so 4096 finite values of 1e18 (a norm of 6.4e19, squares of 1e36 summing past
    3.4e38) are recorded as inf and raise non_finite. A fix that summed in float64 on CUDA cost +0.75% of step time
    and was not taken (Dec 13, 2026); held here so a change is seen."""
    records, evidence = capture_grads(tmp_path, torch.nn.Linear(64, 64), lambda g: torch.full_like(g, 1e18))
    assert records[-1]["grad_norms"]["weight"] in ("inf", math.inf)
    assert non_finite(evidence)[0]["gradients"] == ["weight"]
