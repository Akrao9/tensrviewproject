"""Python's verdict after each stretch of the server tests' runs, after a rollback and across resumes and restarts.

This file was added on Nov 30, 2026. The server comparison tests (removed with the Rust detectors) streamed these
record sets to the server a stretch at a time and held its report after each stretch to `build_evidence` on the
records sent so far; what Python gives on each prefix was asserted only through that comparison. Here those verdicts are written out, as
`build_evidence` gave them on Nov 30, 2026 at commit 9cf4507 (where the server tests passed), at the same cut
points, so they stand when the Rust engine goes.

Not held here: the forward-only property itself, that a judge fed stretch by stretch, or started again from its
store, gives what one look over the whole prefix gives. At 9cf4507 only the Rust twin has such state; the Python
judge that keeps a rank's state between looks does not exist yet, and must be held on these cut points when it
comes.
(`test_lane_ad11_costs.py::test_every_golden_record_set_fed_look_by_look_gives_what_a_full_judgment_gives` holds
the watcher's look-by-look path.) Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import pytest

import tensorquill
from _records import PORTED, everything, moe_edges, one_parameter, record, reference, wobble


def _found(records: list[dict]) -> list[tuple[str, int]]:
    # Every stall an incident, a 16-bit weight's too: `one_parameter`'s weights are all bfloat16, whose stalls are
    # shown apart by default (`test_stalled_precision.py`); the stretches here are about when each rule fires.
    return [(i["kind"], i["step"]) for i in tensorquill.build_evidence(records, below_precision="incident")["incidents"]
            if i["kind"] in PORTED]


def flagged(records: list[dict]) -> dict:
    """The MoE samples Python flags: how many, and the last step (as the server comparison tests counted them)."""
    steps = [s["step"] for s in tensorquill.build_evidence(records)["samples"]
             if not s.get("missing") and s["routed_tokens"] > 0 and (s["overloaded"] or s["dead"])]
    return {"samples": len(steps), "last_step": max(steps, default=None)}


MOE, STARVED, GRAD, STALLED = ("moe_imbalance", 60), ("starved_experts", 52), ("grad_spike", 150), ("stalled_weights", 245)
SCALE, SPIKE, DRIFT, DEAD = ("loss_scale_trouble", 271), ("activation_spike", 130), ("activation_drift", 185), ("dead_activations", 215)
NAN, REPLICA = ("non_finite", 40), ("replica_drift", 175)

# Prefix length -> (incidents of the kinds the server had, flagged MoE samples and the last flagged step).
EVERYTHING = {
    7: ([], (0, None)), 19: ([], (0, None)), 21: ([], (0, None)), 41: ([NAN], (0, None)), 45: ([NAN], (0, None)),
    61: ([MOE, STARVED, NAN], (1, 60)), 100: ([MOE, STARVED, NAN], (40, 99)),
    131: ([MOE, STARVED, SPIKE, NAN], (71, 130)), 150: ([MOE, STARVED, SPIKE, NAN], (90, 149)),
    152: ([MOE, STARVED, GRAD, SPIKE, NAN], (92, 151)), 176: ([MOE, STARVED, GRAD, SPIKE, NAN, REPLICA], (116, 175)),
    215: ([MOE, STARVED, GRAD, SPIKE, DRIFT, NAN, REPLICA], (140, 199)),
    246: ([MOE, STARVED, GRAD, STALLED, SPIKE, DRIFT, DEAD, NAN, REPLICA], (140, 199)),
    251: ([MOE, STARVED, GRAD, STALLED, SPIKE, DRIFT, DEAD, NAN, REPLICA], (141, 250)),
    272: ([MOE, STARVED, GRAD, STALLED, SCALE, SPIKE, DRIFT, DEAD, NAN, REPLICA], (162, 271)),
    300: ([MOE, STARVED, GRAD, STALLED, SCALE, SPIKE, DRIFT, DEAD, NAN, REPLICA], (190, 299)),
}


@pytest.fixture(scope="module")
def run() -> list[dict]:
    return everything()


@pytest.mark.parametrize("upto", list(EVERYTHING))
def test_everything_after_each_stretch(run, upto):
    """Nothing early, every kind by the end; the collapse from step 60 stays flagged to its end at 199 and no
    further, until router c takes everything from step 250."""
    found, (samples, last) = EVERYTHING[upto]
    assert _found(run[:upto]) == found
    assert flagged(run[:upto]) == {"samples": samples, "last_step": last}


def test_the_collapse_is_dated_at_its_start_in_the_middle_of_it(run):
    """`test_a_restart_in_the_middle_of_a_collapse_changes_nothing`'s Python side: at 260 steps the collapse is the
    one found at step 60, and at least its 140 steps are flagged."""
    assert [i["step"] for i in reference(run[:260]) if i["kind"] == "moe_imbalance"] == [60]
    assert flagged(run[:260]) == {"samples": 150, "last_step": 259} and flagged(run[:120]) == {"samples": 60, "last_step": 119}


ONE_PARAMETER = {40: [("stalled_weights", 39)], 61: [("stalled_weights", 39)], 231: [("stalled_weights", 39)],
                 233: [("stalled_weights", 39)], 240: [("stalled_weights", 39)], 251: [("stalled_weights", 39)],
                 252: [("stalled_weights", 39)], 253: [("grad_spike", 250), ("stalled_weights", 39)],
                 300: [("grad_spike", 250), ("stalled_weights", 39)], 331: [("grad_spike", 250), ("stalled_weights", 39)],
                 334: [("grad_spike", 250), ("stalled_weights", 39)], 400: [("grad_spike", 250), ("stalled_weights", 39)]}


def test_one_parameters_spike_is_made_on_its_third_recorded_step_and_dated_at_its_first():
    records = one_parameter()
    assert {upto: _found(records[:upto]) for upto in ONE_PARAMETER} == ONE_PARAMETER


def test_moe_rules_before_a_baseline_after_each_stretch():
    records = moe_edges()
    assert {upto: (_found(records[:upto]), flagged(records[:upto])) for upto in (3, 4, 10, 13, 30)} == {
        3: ([], {"samples": 0, "last_step": None}), 4: ([("moe_imbalance", 3)], {"samples": 1, "last_step": 3}),
        10: ([("moe_imbalance", 3)], {"samples": 3, "last_step": 5}),
        13: ([("moe_imbalance", 3)], {"samples": 4, "last_step": 12}),
        30: ([("moe_imbalance", 3)], {"samples": 21, "last_step": 29})}


def test_a_resume_takes_back_the_incidents_of_the_steps_it_rolled_back():
    def attempt(steps, number, spikes=()):
        return [record(step, number, grad_norm=wobble(step) * (9 if step in spikes else 1),
                       moe={"r": [200, 210, 190, 200]}, moe_top_k={"r": 1}) for step in steps]

    first = attempt(range(150), 1, spikes={120})
    assert [(i["kind"], i["step"]) for i in reference(first)] == [("grad_spike", 120)]
    second = attempt(range(100, 180), 2)  # resumed from step 100; this time nothing spiked
    assert reference(first + second) == []
    third = attempt(range(170, 200), 3, spikes={175})
    assert [(i["kind"], i["step"]) for i in reference(first + second + third)] == [("grad_spike", 175)]


def _resume_stretches():
    def warmup(start):
        return lambda step: 1e-3 * min(1.0, (step - start + 1) / 100)

    def attempt(number, steps, lr):
        return [record(step, number, grad_norm=wobble(step), scalars={"train/loss": 2.0 - step / 1000 + number / 100},
                       **({} if lr is None else {"lr": [lr(step), 0.1 * lr(step)]})) for step in steps]

    return [
        ("the first attempt", attempt(1, range(150), warmup(0))),
        ("warmup starts over at a step the run had", attempt(2, range(100, 180), warmup(100))),
        ("a resume past the stored steps", attempt(3, range(200, 220), lambda step: 5e-4)),
        ("warmup starts over past the stored steps", attempt(4, range(230, 240), lambda step: 1e-5)),
        ("a resume that continues the schedule", attempt(5, range(235, 250), lambda step: 1e-5)),
        ("a resume with no learning rate", attempt(6, range(220, 245), None)),
        ("a resume that matches only what was rolled back", attempt(7, range(120, 130), warmup(0))),
        ("a restart from step 0", attempt(8, range(0, 30), warmup(0))),
        ("the restart goes on", attempt(8, range(30, 60), warmup(0))),
        ("the restart passes the first resume", attempt(8, range(60, 120), warmup(0))),
        ("a restart from before the run began is not a resume", attempt(9, range(0, 10), lambda step: 3e-4)),
        ("the second restart goes on", attempt(9, range(10, 20), lambda step: 3e-4)),
    ]


def test_resumes_and_restarts_are_compared_with_the_attempts_before_them():
    """The server comparison test of resumes and restarts (removed with the Rust detectors), on Python's
    evidence of the records sent so far after each stretch."""
    sent: list[dict] = []
    by_stretch = {}
    for name, records in _resume_stretches():
        sent = sent + records
        by_stretch[name] = tensorquill.build_evidence(sent)
    last = by_stretch["the second restart goes on"]
    by_kind = {i["kind"]: i for i in last["incidents"]}
    assert set(by_kind) == {"repeated_steps", "resume_lr_change"}
    assert by_kind["repeated_steps"]["repeated"] == 120 and by_kind["repeated_steps"]["steps"] == list(range(20))
    assert [(c["step"], c["basis"], c["previous_attempt"], c["equals_first_lr"]) for c in by_kind["resume_lr_change"]["changes"]] == [
        (100, "same_step", 1, True), (120, "same_step", 2, False), (230, "extrapolated", 3, True)]

    def logged_at_the_resume(name):
        [incident] = [i for i in by_stretch[name]["incidents"] if i["kind"] == "resume_lr_change"]
        return incident.get("scalars", {}).get("train/loss", {}).get("value")

    assert logged_at_the_resume("the restart goes on") is None
    assert logged_at_the_resume("the restart passes the first resume") == pytest.approx(2.0 - 0.1 + 0.08)
    assert logged_at_the_resume("the second restart goes on") is None
    reasons = [n["reason"] for n in last["not_checked"] if n["check"] == "resume_lr"]
    assert len(reasons) == 2 and "no learning rate recorded in the resumed attempt" in reasons
