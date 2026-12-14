"""`stalled_weights` under a learning rate of 0 (the audit of Dec 13, 2026): a weight check whose interval had every
recorded rate at 0 is passed over, its streaks start again, and `not_checked` says so (`zero_lr`). Real SGD loops on the
CPU and CUDA, and records written by hand where the edges of the interval are the point.
"""

from __future__ import annotations

import torch

import tensorquill as tq
from tensorquill import evidence as ev
from test_rank_judge import _hold_the_prefix_rule


def _loop(rates, steps=210, groups=None, device="cpu"):
    """A loop of `steps` SGD steps on a linear layer, its weight and bias in two groups at `rates` (`groups` of 2) or
    one weight in one group at `rates[0]`; the default weight check every 50 steps."""
    torch.manual_seed(0)
    if groups == 2:
        model = torch.nn.Linear(1, 1, device=device)
        opt = torch.optim.SGD([{"params": [model.weight], "lr": rates[0]}, {"params": [model.bias], "lr": rates[1]}])
    else:
        model = torch.nn.Linear(1, 1, bias=False, device=device)
        opt = torch.optim.SGD(model.parameters(), lr=rates[0])
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, run_id="zero", heartbeat_seconds=None, stack_seconds=None):
        for _ in range(steps):
            opt.zero_grad()
            model(torch.ones(1, 1, device=device)).sum().backward()
            opt.step()
    assert len(sink.records) == steps
    return sink.records


def _judged(records):
    found = ev.build_evidence(records)
    stalls = [i for i in found["incidents"] if i["kind"] == "stalled_weights"]
    entries = [e for e in found.get("not_checked", ()) if e.get("check") == "zero_lr"]
    return found, stalls, entries


def test_every_group_at_zero_for_the_whole_run_raises_nothing_and_says_the_weights_were_not_judged(optimizer_device):
    records = _loop([0.0], device=optimizer_device)
    assert {tuple(r["lr"]) for r in records} == {(0.0,)}
    found, stalls, entries = _judged(records)
    assert stalls == []
    assert found["kind_checks"]["stalled_weights"]["value"] == "unavailable"
    assert found["kind_checks"]["stalled_weights"]["check"] == "zero_lr"
    assert found["run_state"]["state"] == "degraded"
    assert [r["code"] for r in found["run_state"]["reasons"]] == ["not_checked"]
    [entry] = entries
    assert entry["kinds"] == ["stalled_weights"] and entry["judged"] == 0
    assert entry["weight_checks"] >= 3 and entry["first_step"] < entry["last_step"] <= 209
    assert "none of the weight checks of stalled_weights was judged" in entry["reason"]
    text = tq.incident_summary(found)
    assert "Not checked (zero_lr): every learning rate recorded since the weight check before was 0" in text


def test_a_positive_rate_is_judged_as_before(optimizer_device):
    found, stalls, entries = _judged(_loop([0.001], device=optimizer_device))
    assert (stalls, entries, found["run_state"]["state"]) == ([], [], "healthy")


def test_a_group_at_zero_beside_a_group_above_zero_is_judged_as_before():
    """The records give one rate a group and do not say which group holds a parameter: the weight's group at 0 beside the
    bias's at 0.1 is judged as before, and the weight, which does not move, is raised."""
    records = _loop([0.0, 0.1], groups=2)
    assert {tuple(r["lr"]) for r in records} == {(0.0, 0.1)}
    found, stalls, entries = _judged(records)
    assert [s["parameters"] for s in stalls] == [["weight"]] and entries == []


def _hand(rates, checks=range(50, 401, 50), stalled=True, lr=True):
    """Records of steps 0 to the last check, a weight check (one parameter, unchanged when `stalled`, with a gradient)
    at each of `checks`, the rate of step s `rates(s)` (no `lr` key when `lr` is False)."""
    last = max(checks)
    out = []
    for step in range(last + 1):
        record = {"run_id": "hand", "rank": 0, "step": step, "grad_norm": 1.0}
        if lr:
            record["lr"] = [rates(step)]
        if step in checks:
            record |= {"weights_unchanged": ["w"] if stalled else [], "grad_norms": {"w": 1.0}}
        out.append(record)
    return out


def _stall_step(records):
    found, stalls, _ = _judged(records)
    return [s["step"] for s in stalls]


def test_the_streak_starts_again_where_the_rate_becomes_positive():
    """Stalled at checks 50 and 100 at a positive rate, then the rate is 0 over the interval of check 150, then positive
    again: the streak starts again after 150 and the stall is raised at the third positive check after it, 300; were it
    held across, it would be raised at 200."""
    records = _hand(lambda s: 0.0 if 101 <= s <= 150 else 0.1)
    assert _stall_step(records) == [300]
    [entry] = _judged(records)[2]
    assert (entry["weight_checks"], entry["judged"], entry["first_step"], entry["last_step"]) == (1, 7, 150, 150)
    assert _judged(records)[0]["kind_checks"]["stalled_weights"]["value"] == "checked"


def test_records_without_a_learning_rate_are_judged_as_before():
    assert _stall_step(_hand(lambda s: 0.0, lr=False)) == [150]


def test_one_positive_rate_at_either_edge_of_an_interval_keeps_it_judged():
    zero_but_first = _hand(lambda s: 0.1 if s % 50 == 1 else 0.0)
    zero_but_check = _hand(lambda s: 0.1 if s % 50 == 0 else 0.0)
    assert _stall_step(zero_but_first) == [150] and _judged(zero_but_first)[2] == []
    assert _stall_step(zero_but_check) == [150] and _judged(zero_but_check)[2] == []


def test_one_zero_sample_does_not_pass_an_interval_over():
    records = _hand(lambda s: 0.0 if s % 50 == 0 else 0.1)
    assert _stall_step(records) == [150] and _judged(records)[2] == []


def test_a_gap_in_the_steps_of_an_interval_keeps_it_judged():
    records = [r for r in _hand(lambda s: 0.0) if r["step"] not in (120, 220, 320)]
    found, stalls, entries = _judged(records)
    assert [e["weight_checks"] for e in entries] == [5]
    assert [s["step"] for s in stalls] == []
    gapped = [r for r in _hand(lambda s: 0.0) if r["step"] % 50 != 25]
    assert _stall_step(gapped) == [150] and _judged(gapped)[2] == []


def test_a_zero_rate_holds_the_prefix_rule():
    whole = [dict(r, run_id="zero") for r in _loop([0.0], steps=160)]
    assert _hold_the_prefix_rule("zero", whole, sizes=(1, 7, "all"), every=7) > 0
    edge = _hand(lambda s: 0.0 if 101 <= s <= 150 else 0.1)
    assert _hold_the_prefix_rule("edge", edge, sizes=(1, 7, "all"), every=7) > 0
    mixed = _hand(lambda s: 0.1 if s % 50 == 1 else 0.0)
    assert _hold_the_prefix_rule("mixed", mixed, sizes=(1, 7, 64, "all"), every=7) > 0
