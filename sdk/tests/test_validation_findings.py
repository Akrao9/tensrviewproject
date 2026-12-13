"""Three detector rules changed after the CPU validation campaign of Dec 12, 2026 (`examples/validate_detectors.py`),
each held here on the smallest records that show it.

- `update_spike` is about the update that was applied (Dec 13, 2026): it flags a step whose largest RMS update grew
  from the step before by more than 1 / alpha (20) times the mean of its recent step-to-step changes, whatever the
  gradient norm did. Before, it needed the total gradient norm to rise (Altenbernd et al. eq. 13), so an applied update
  100 times too large on a step whose gradient norm fell was flagged one step late, and a large gradient clipped before
  the optimizer, whose applied update stayed of normal size, lowered the threshold and was flagged.
- `moe_imbalance` passes over a top-1 or top-2 router's step (Dec 13, 2026) only when it holds fewer than
  9 (n - 1) assignments for n experts, where the normal picture its mean-plus-three-sigma threshold is built on does not
  hold, and uniform routing would put some expert over that threshold on more than the 0.135% of steps three standard
  deviations claim (the exact binomial tail of one expert's count, times the experts). `not_checked` says so
  (`imbalance_traffic`). Before, at 16 assignments a step (one sequence of 8 tokens, top-2 of 8 experts) one expert
  chosen by 6 of the 8 tokens, common under healthy routing, raised it.
- `resume_incomplete` read checked, with enough history, from the optimizer snapshot alone when nothing else about the
  checkpoint was recorded; fixed Dec 12, 2026: such a resume is listed under `not_checked` (the tests below).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import tensorquill
from tensorquill.evidence import detect_update_spikes

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _update_records(changes, seeded=None):
    """150 records of one parameter: update size 1e-3 moving by a known small amount each step, gradient norm
    alternating around 1. `seeded` maps a step to (update size, gradient norm, pre-clip total or None)."""
    records = []
    size = 1e-3
    for step in range(150):
        size += changes[step % len(changes)]
        grad = 1.0 + (0.01 if step % 2 else -0.01)
        record = {"step": step, "rank": 0, "attempt": 0, "grad_norm": grad, "update_rms": {"w": size}, "lr": [1e-3]}
        if seeded and step in seeded:
            update, grad_norm, clip = seeded[step]
            record["update_rms"] = {"w": update}
            record["grad_norm"] = grad_norm
            if clip is not None:
                record["clip_grad_norm"] = clip
        if seeded and any(v[2] is not None for v in seeded.values()) and "clip_grad_norm" not in record:
            record["clip_grad_norm"] = record["grad_norm"]
        records.append(record)
    return records


def test_an_applied_update_spike_on_a_falling_gradient_is_dated_at_its_step():
    records = _update_records([1e-6, -1e-6], seeded={120: (0.1, 0.98, None), 121: (1e-3, 2.0, None)})
    found = detect_update_spikes(records)
    assert found is not None and found["step"] == 120, found
    assert found["update_rms"] == 0.1 and found["grad_rise"] == 0
    assert found["spike_steps"] == [120]


def test_the_threshold_is_the_baseline_over_alpha_whatever_the_gradient_did():
    records = _update_records([1e-6, -1e-6], seeded={120: (0.1, 5.0, None)})
    found = detect_update_spikes(records)
    assert found is not None and found["step"] == 120
    assert math.isclose(found["threshold"], found["baseline"] / 0.05)


def test_a_clipped_large_gradient_with_a_bounded_update_is_not_flagged():
    records = _update_records([1e-6, -1e-6], seeded={120: (1e-3 + 2e-6, 1.0, 1e4)})
    assert detect_update_spikes(records) is None


def test_a_clipped_large_gradient_with_a_bounded_update_is_grad_spike_alone():
    records = _update_records([1e-6, -1e-6], seeded={120: (1e-3 + 2e-6, 1.0, 1e4)})
    evidence = tensorquill.build_evidence(records)
    kinds = {(i["kind"], i["step"]) for i in evidence["incidents"]}
    assert ("grad_spike", 120) in kinds
    assert not [k for k in kinds if k[0] == "update_spike"]
    assert evidence["kind_checks"]["update_spike"]["value"] == "checked"


def _routed(counts_by_router, steps=40):
    return [{"step": step, "rank": 0, "attempt": 0, "moe": {name: list(counts) for name, counts in counts_by_router.items()},
             "moe_top_k": {name: 2 for name in counts_by_router}} for step in range(steps)]


def test_the_chance_is_the_exact_binomial_tail_at_the_threshold_times_the_experts():
    from tensorquill.evidence_moe import UNIFORM_CROSSING_LIMIT, effective_overload_threshold, uniform_crossing_chance

    assert math.isclose(UNIFORM_CROSSING_LIMIT, 0.0013498980316301)

    def by_hand(n, k, assignments):
        tokens, pick = assignments // k, k / n
        first = math.floor(effective_overload_threshold(n, assignments) * assignments) + 1
        tail = sum(math.comb(tokens, c) * pick ** c * (1 - pick) ** (tokens - c) for c in range(first, tokens + 1))
        return min(1.0, n * tail)

    for n, k, assignments in ((8, 2, 16), (8, 2, 32), (8, 1, 37), (8, 1, 38), (4, 1, 20), (32, 1, 14), (128, 1, 142)):
        got = uniform_crossing_chance(n, k, assignments, effective_overload_threshold(n, assignments))
        assert math.isclose(got, by_hand(n, k, assignments), rel_tol=1e-9, abs_tol=1e-300), (n, k, assignments)
    over = lambda n, k, a: uniform_crossing_chance(n, k, a, effective_overload_threshold(n, a)) > UNIFORM_CROSSING_LIMIT  # noqa: E731
    assert over(8, 2, 16) and not over(8, 2, 32) and over(8, 1, 37) and not over(8, 1, 38)
    assert not over(128, 1, 142) and not over(32, 2, 64)
    assert uniform_crossing_chance(2, 2, 10, 0.75) == 0.0


def test_a_step_is_passed_over_only_below_nine_times_one_less_than_the_experts_and_with_the_chance_over_the_limit():
    from tensorquill.evidence_moe import effective_overload_threshold, imbalance_step_judged, uniform_crossing_chance

    judged = lambda n, k, a: imbalance_step_judged(n, k, a, effective_overload_threshold(n, a))  # noqa: E731
    assert not judged(8, 2, 16) and judged(8, 2, 32) and not judged(8, 1, 37) and judged(8, 1, 38)
    assert uniform_crossing_chance(4, 1, 100, effective_overload_threshold(4, 100)) > 0.0013499
    assert judged(4, 1, 100) and judged(4, 1, 27) and not judged(4, 1, 26)
    assert judged(128, 1, 142) and judged(256, 2, 64)
    assert judged(8, 3, 3) and judged(64, 8, 8)


def test_a_router_with_too_few_assignments_a_step_is_not_judged():
    records = _routed({"gate": [2, 2, 2, 2, 2, 2, 2, 2]})
    records[20]["moe"]["gate"] = [2, 1, 6, 1, 2, 1, 2, 1]
    evidence = tensorquill.build_evidence(records)
    assert not [i for i in evidence["incidents"] if i["kind"] == "moe_imbalance"]
    assert evidence["kind_checks"]["moe_imbalance"]["value"] == "unavailable"
    [entry] = [n for n in evidence["not_checked"] if n["check"] == "imbalance_traffic"]
    assert (entry["coverage"], entry["kinds"], entry["routers"], entry["step"]) == ("none", ["moe_imbalance"], ["gate"], 0)
    assert entry["steps_not_judged"] == {"gate": 40} and entry["assignments"] == {"gate": [16, 16]}
    assert "too few assignments (16 assignments)" in entry["reason"] and "0.135%" in entry["reason"]
    assert evidence["run_state"]["state"] == "degraded"


def test_a_low_router_beside_a_judged_one_is_named_and_the_judged_one_still_raises():
    records = _routed({"low": [2, 2, 2, 2, 2, 2, 2, 2], "big": [80, 80, 80, 80, 80, 80, 80, 80]})
    for record in records[20:]:
        record["moe"]["big"] = [400, 40, 40, 40, 40, 40, 40, 0]
    evidence = tensorquill.build_evidence(records)
    [found] = [i for i in evidence["incidents"] if i["kind"] == "moe_imbalance"]
    assert (found["step"], found["router"], found["overloaded"]) == (20, "big", [1])
    check = evidence["kind_checks"]["moe_imbalance"]
    assert check["value"] == "checked" and check["routers_not_judged"] == ["low"]
    [entry] = [n for n in evidence["not_checked"] if n["check"] == "imbalance_traffic"]
    assert entry["coverage"] == "partial" and "kinds" not in entry and entry["routers"] == ["low"]


def test_a_router_below_the_floor_on_some_steps_is_named_with_their_count():
    records = _routed({"gate": [10, 10, 10, 10, 10, 10, 10, 10]})
    for record in records[30:33]:
        record["moe"]["gate"] = [1, 1, 1, 1, 1, 1, 1, 1]
    evidence = tensorquill.build_evidence(records)
    [entry] = [n for n in evidence["not_checked"] if n["check"] == "imbalance_traffic"]
    assert (entry["coverage"], entry["step"], entry["steps_not_judged"]) == ("partial", 30, {"gate": 3})
    assert evidence["kind_checks"]["moe_imbalance"]["routers_not_judged"] == ["gate"]


def test_the_traffic_entry_is_running_state():
    from tensorquill.evidence import RankJudge

    records = _routed({"low": [2, 2, 2, 2, 2, 2, 2, 2], "big": [80, 80, 80, 80, 80, 80, 80, 80]})
    for record in records[25:]:
        record["moe"]["low"] = [20, 20, 20, 20, 20, 20, 20, 20]
    judge = RankJudge()
    for start in range(0, 40, 7):
        assert judge.feed(records[start:start + 7]) == "ok"
    whole = tensorquill.build_evidence(records)
    built = judge.evidence()
    assert [n for n in built["not_checked"] if n["check"] == "imbalance_traffic"] == \
        [n for n in whole["not_checked"] if n["check"] == "imbalance_traffic"]
    assert built["kind_checks"]["moe_imbalance"] == whole["kind_checks"]["moe_imbalance"]


def test_the_run_view_names_the_routers_moe_imbalance_did_not_judge_on_a_rank():
    from tensorquill import evidence as ev

    checks = {rank: {kind: {"value": "checked", "enough_history": True} for kind in ev.SERVER_KINDS} for rank in (0, 1)}
    checks[0]["moe_imbalance"]["routers_not_judged"] = ["low"]
    others = ev.other_kind_checks(status=None, status_expected=False, not_checked=[], flight_recorder=False,
                                  traincheck=False)
    run = ev.run_kind_checks(checks, others, memory={}, status=None)
    assert run["moe_imbalance"]["routers_not_judged"] == ["low"]
    assert run["moe_imbalance"]["routers_not_judged_by_rank"] == {"0": ["low"]}


def test_the_traffic_entry_holds_the_prefix_rule_and_reads_back_from_a_judge_report(tmp_path):
    from test_judge_report import _j5
    from test_rank_judge import _hold_the_prefix_rule

    alone = _routed({"gate": [2, 2, 2, 2, 2, 2, 2, 2]})
    beside = _routed({"low": [2, 2, 2, 2, 2, 2, 2, 2], "big": [80, 80, 80, 80, 80, 80, 80, 80]})
    for record in beside[20:]:
        record["moe"]["big"] = [400, 40, 40, 40, 40, 40, 40, 0]
    for name, records in (("alone", alone), ("beside", beside)):
        assert _hold_the_prefix_rule(name, records) > 0
        assert _j5(tmp_path / name, records) == [], name


def _resumed_records(first_checkpoint):
    """Two attempts of one rank: steps 0 to 9, then a resume at step 6 whose first row carries `first_checkpoint`
    (None for none)."""
    records = [{"run_id": "r", "rank": 0, "attempt": 1, "step": s, "lr": [1e-3], "grad_norm": 1.0} for s in range(10)]
    resumed = [{"run_id": "r", "rank": 0, "attempt": 2, "step": s, "lr": [1e-3], "grad_norm": 1.0} for s in range(6, 13)]
    if first_checkpoint is not None:
        resumed[0]["checkpoint"] = first_checkpoint
    return records + resumed


def test_a_resume_judged_from_the_optimizer_snapshot_alone_is_not_checked():
    """Fixed Dec 12, 2026: a resume with no checkpoint load or save recorded was read as checked from the optimizer
    snapshot the capture takes at the resumed attempt's first step, while the model, scheduler, RNG state and data
    position went uncompared. The resume is now listed under `not_checked` (`resume_state`), saying what was compared
    and what was not, and the kind reads unavailable."""
    snapshot = {"optimizer": {"entries_before": 2, "entries_after": 2, "step_after": 7.0}}
    evidence = tensorquill.build_evidence(_resumed_records(snapshot))
    assert evidence["kind_checks"]["resume_incomplete"]["value"] == "unavailable"
    [entry] = [n for n in evidence.get("not_checked", []) if n.get("check") == "resume_state"]
    assert entry["step"] == 6 and entry["rank"] == 0
    assert "only the optimizer snapshot" in entry["reason"] and "the model" in entry["reason"]
    assert not [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]


def test_a_reset_optimizer_seen_in_the_snapshot_is_still_raised_beside_the_entry():
    snapshot = {"optimizer": {"entries_before": 0, "entries_after": 2, "step_after": 1.0}}
    evidence = tensorquill.build_evidence(_resumed_records(snapshot))
    [found] = [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    assert found["step"] == 6 and found["changes"][0]["findings"][0]["finding"] == "empty"
    assert [n["step"] for n in evidence.get("not_checked", []) if n.get("check") == "resume_state"] == [6]


def test_a_resume_of_a_run_that_records_no_checkpoint_field_adds_nothing():
    evidence = tensorquill.build_evidence(_resumed_records(None))
    assert evidence["kind_checks"]["resume_incomplete"]["value"] == "not_configured"
    assert not [n for n in evidence.get("not_checked", []) if n.get("check") == "resume_state"]


def test_a_resume_with_no_checkpoint_recorded_is_not_read_as_checked(tmp_path):
    spec = importlib.util.spec_from_file_location("data_checkpoint_check", EXAMPLES / "data_checkpoint_check.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["data_checkpoint_check"] = module
    spec.loader.exec_module(module)
    evidence = module.run("unrecorded", tmp_path)
    assert evidence["kind_checks"]["resume_incomplete"]["value"] == "unavailable"
    assert not [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    records = tensorquill.load_records(tmp_path / "data-unrecorded.rank0.jsonl", all_attempts=True)
    inspected = [r["checkpoint"] for r in records if r.get("checkpoint")]
    assert [sorted(c) for c in inspected] == [["optimizer"]]
