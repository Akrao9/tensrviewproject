"""`update_spike` over a flat history (the audit of Dec 13, 2026): a constant update gives a baseline of no spread, and the
limit is then the rule's factor against the level before (`detect_update_spikes`, `FLAT_TOLERANCE`). Real AdamW loops on
the CPU, one weight and a constant gradient, so the update applied is the learning rate itself.
"""

from __future__ import annotations

import pytest
import torch

import tensorquill as tq
from tensorquill import evidence as ev
from test_rank_judge import _hold_the_prefix_rule


def _run(rates, *, betas=(0.0, 0.0), optimizer="adamw", scale=None, clip=None):
    """Records of a loop of `len(rates)` steps on one weight, the step's learning rate from `rates`, the loss times
    `scale(step)` when given, and the gradient clipped to `clip` when given."""
    torch.manual_seed(0)
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    if optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=rates[0], betas=betas, weight_decay=0.0)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=rates[0])
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, run_id="flat", updates=True, heartbeat_seconds=None, stack_seconds=None):
        for step, rate in enumerate(rates):
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad()
            loss = model(torch.ones(1, 1)).sum() * (scale(step) if scale is not None else 1.0)
            loss.backward()
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
    assert len(sink.records) == len(rates)
    return sink.records


def _spikes(records):
    found = ev.build_evidence(records)
    return [i for i in found["incidents"] if i["kind"] == "update_spike"], found["kind_checks"]["update_spike"]["value"]


def test_a_jump_of_100_times_after_a_flat_history_is_raised_at_its_step():
    records = _run([0.001] * 105 + [0.1] * 5)
    assert len({r["update_rms"]["weight"] for r in records[:105]}) == 1
    hits, value = _spikes(records)
    assert value == "checked"
    assert [(h["step"], h.get("flat_history")) for h in hits] == [(105, True)]
    assert hits[0]["baseline"] == 0.0 and hits[0]["threshold"] == pytest.approx(records[104]["update_rms"]["weight"] / 0.05)
    text = tq.incident_summary(ev.build_evidence(records))
    assert "Update-size jump at step 105" in text and "against a flat history" in text


def test_a_flat_history_that_stays_flat_raises_nothing():
    assert _spikes(_run([0.001] * 150)) == ([], "checked")


def test_a_history_with_a_tiny_jitter_is_judged_against_its_spread_as_before():
    rates = [0.001 + 1e-6 * (step % 2) for step in range(105)] + [0.1] * 5
    hits, value = _spikes(_run(rates))
    assert value == "checked"
    assert [(h["step"], "flat_history" in h) for h in hits] == [(105, False)]
    assert hits[0]["threshold"] == pytest.approx(hits[0]["baseline"] / 0.05)


def test_updates_of_zero_then_a_flat_positive_level_are_no_spike():
    """A learning rate of 0 for 110 steps writes updates of 0: the level before the first positive update is 0, which
    the flat path does not judge, and the change joins the baseline."""
    records = _run([0.0] * 110 + [0.001] * 40)
    assert {r["update_rms"]["weight"] for r in records[:110]} == {0.0}
    assert _spikes(records) == ([], "checked")


@pytest.mark.parametrize("factor", [2.0, 10.0])
def test_a_scheduled_step_up_of_a_small_factor_after_a_flat_history_raises_nothing(factor):
    assert _spikes(_run([0.001] * 110 + [0.001 * factor] * 40)) == ([], "checked")


def test_a_linear_warmup_then_a_flat_rate_raises_nothing():
    rates = [0.001 * min(1.0, (step + 1) / 100) for step in range(250)]
    assert _spikes(_run(rates)) == ([], "checked")


def test_a_clipped_gradient_spike_on_a_flat_history_raises_no_update_spike():
    records = _run([0.001] * 150, betas=(0.9, 0.999), scale=lambda step: 1000.0 if step == 120 else 1.0, clip=1.0)
    assert _spikes(records) == ([], "checked")


def test_a_history_flat_to_float32_spacing_is_flat():
    """Under Adam's default betas a constant gradient writes updates that differ by a float32 spacing or so: a baseline
    within FLAT_TOLERANCE of the level is flat. An unclipped gradient 1000 times too large moves Adam's update by about
    8 percent, which is no spike (`grad_spike` reports the gradient); before the tolerance the noise was the baseline
    and the 8 percent rise was raised."""
    records = _run([0.001] * 150, betas=(0.9, 0.999), scale=lambda step: 1000.0 if step == 120 else 1.0)
    assert len({r["update_rms"]["weight"] for r in records[100:120]}) > 1
    before, after = records[119]["update_rms"]["weight"], records[120]["update_rms"]["weight"]
    assert 1.01 < after / before < 1.2
    assert _spikes(records) == ([], "checked")
    assert [i["kind"] for i in ev.build_evidence(records)["incidents"]] == ["grad_spike"]


def test_an_optimizer_that_is_not_adam_still_reads_unavailable_on_a_flat_history():
    records = _run([0.001] * 105 + [0.1] * 5, optimizer="sgd")
    hits, value = _spikes(records)
    assert hits == [] and value == "unavailable"


def test_the_flat_path_holds_the_prefix_rule():
    records = [dict(r, run_id="flat") for r in _run([0.001] * 105 + [0.1] * 5 + [0.001] * 5)]
    assert _hold_the_prefix_rule("flat", records, sizes=(1, 7, "all"), every=7) > 0
