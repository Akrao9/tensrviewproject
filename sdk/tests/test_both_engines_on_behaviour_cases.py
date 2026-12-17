"""The behaviour cases that give records (`fixtures/behaviour/cases.json`), through `build_evidence`.

Until the Rust detectors were retired this file held the two engines equal on every such case (hence its
name). It now holds what the Python detectors give on each, written out as they gave it on Nov 30, 2026 (the
replaced test asserted only that both engines gave the same): the incidents, the run state, the `not_checked` entries, which kinds were checked
or unavailable, and `skipped_updates`. What each case's own `expected` says is held by
test_step_and_evidence_rules.py (the cases over records) and test_step_and_evidence_contract.py (the pins).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import evidence as ev


# --------------------------------------------------------------------------------------------------
# Where the lanes of wave AB met, on the tree that held all of them: lane AB1 built
# `STEP_AND_EVIDENCE_CONTRACT.md` in the Python detectors and lane AB2 in the server, each against the cases
# alone. On the first merged tree they parted on nine cases, all with a skip only the caller reported: the
# server counted such a row as input to `loss_scale_trouble` (so the kind read `checked`) and the Python
# reader did not (`not_configured`). The settled verdict is below.
# --------------------------------------------------------------------------------------------------

_CASES = json.loads((Path(__file__).parent / "fixtures" / "behaviour" / "cases.json").read_text())["cases"]


def _case_records(body):
    records = body.get("records") if body["status"] == "pin" else (body.get("given") or {}).get("records")
    return records if isinstance(records, list) else None


_OVER_RECORDS = [(name, _case_records(body)) for name, body in _CASES.items() if _case_records(body) is not None]


def _numbers(value):
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    return float(value) if value in ("nan", "inf", "-inf") else value


# Each case: (incidents as (kind, step), run state, the checks `not_checked` names, the kinds `unavailable`, the
# kinds `checked` (every other kind reads `not_configured`), `skipped_updates` or None).
VERDICTS = {
    "a_spike_on_a_skipped_step": (
        [], "healthy", [], [],
        ["grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        None),
    "a_spike_on_an_applied_step": (
        [("grad_spike", 40)], "healthy", [], [],
        ["grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        None),
    "a_spike_with_nothing_said": (
        [("grad_spike", 40)], "healthy", [], [],
        ["grad_spike", "non_finite", "repeated_steps"],
        None),
    "a_gradient_not_finite_on_a_skipped_step": (
        [], "healthy", [], [],
        ["grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        None),
    "an_activation_not_finite_on_a_skipped_step": (
        [("non_finite", 3)], "unhealthy", [], [],
        ["activation_drift", "activation_spike", "dead_activations", "grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        None),
    "ten_skips_in_a_row_with_no_loss_scale": (
        [("loss_scale_trouble", 14)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        None),
    "weights_unchanged_across_skipped_steps": (
        [], "healthy", [], [],
        ["loss_scale_trouble", "non_finite", "repeated_steps", "stalled_weights"],
        None),
    "weights_unchanged_across_skips_the_caller_reported": (
        [], "healthy", [], [],
        ["non_finite", "repeated_steps", "stalled_weights"],
        {"caller": 3, "scaler": 0, "both": 0}),
    "weights_unchanged_across_skips_the_scaler_reported": (
        [], "healthy", [], [],
        ["loss_scale_trouble", "non_finite", "repeated_steps", "stalled_weights"],
        {"caller": 0, "scaler": 3, "both": 0}),
    "weights_unchanged_across_skips_both_reported": (
        [], "healthy", [], [],
        ["loss_scale_trouble", "non_finite", "repeated_steps", "stalled_weights"],
        {"caller": 0, "scaler": 0, "both": 3}),
    "weights_unchanged_across_skips_the_optimizer_reported": (
        [], "healthy", [], [],
        ["non_finite", "repeated_steps", "stalled_weights"],
        {"caller": 0, "scaler": 0, "both": 0, "optimizer": 3}),
    "weights_unchanged_across_skips_the_scaler_and_the_optimizer_reported": (
        [], "healthy", [], [],
        ["loss_scale_trouble", "non_finite", "repeated_steps", "stalled_weights"],
        {"caller": 0, "scaler": 0, "both": 0, "scaler_and_optimizer": 3}),
    "a_stall_across_a_skipped_step": (
        [("stalled_weights", 3)], "unhealthy", [], [],
        ["loss_scale_trouble", "non_finite", "repeated_steps", "stalled_weights"],
        {"caller": 1, "scaler": 0, "both": 0}),
    "ten_skips_only_the_caller_reported": (
        [], "healthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 10, "scaler": 0, "both": 0}),
    "ten_skips_the_scaler_reported": (
        [("loss_scale_trouble", 14)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 0, "scaler": 10, "both": 0}),
    "ten_skips_both_reported": (
        [("loss_scale_trouble", 14)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 10}),
    "ten_skips_only_the_optimizer_reported": (
        [], "healthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 0, "optimizer": 10}),
    "ten_skips_the_scaler_and_the_optimizer_reported": (
        [("loss_scale_trouble", 14)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 0, "scaler_and_optimizer": 10}),
    "optimizer_skips_inside_a_run_of_scaler_skips": (
        [("loss_scale_trouble", 14)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 0, "scaler": 10, "both": 0, "optimizer": 3}),
    "an_optimizer_skip_the_scaler_applied_inside_scaler_skips": (
        [], "healthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 0, "scaler": 10, "both": 0, "optimizer": 1}),
    "a_gradient_not_finite_on_a_skip_the_optimizer_reported": (
        [], "healthy", [], [],
        ["grad_spike", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 0, "optimizer": 1, "non_finite_gradients": {"steps": 1, "first_step": 3, "gradients": ["blk.weight"]}}),
    "applied_and_skipped_steps_an_optimizers_flag_alone_reported": (
        [], "healthy", [], [],
        ["grad_spike", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 0, "optimizer": 1}),
    "an_applied_step_only_an_optimizers_flag_reported_inside_a_run_of_scaler_skips": (
        [("loss_scale_trouble", 12)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 0, "scaler": 10, "both": 0}),
    "the_same_steps_written_before_the_verdicts_source": (
        [], "healthy", [], [],
        ["grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 0, "optimizer": 1}),
    "a_spike_on_a_step_whose_skip_flag_was_not_read": (
        [], "degraded", ["skip_flag"], [],
        ["grad_spike", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 0, "optimizer": 1}),
    "caller_skips_inside_a_run_of_scaler_skips": (
        [("loss_scale_trouble", 14)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 3, "scaler": 10, "both": 0}),
    "a_low_loss_scale_on_a_skip_only_the_caller_reported": (
        [("loss_scale_trouble", 3)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps", "resume_incomplete"],
        {"caller": 1, "scaler": 0, "both": 0}),
    "an_activation_not_finite_on_a_skip_the_caller_reported": (
        [("non_finite", 3)], "unhealthy", [], [],
        ["activation_drift", "activation_spike", "dead_activations", "grad_spike", "non_finite", "repeated_steps"],
        {"caller": 1, "scaler": 0, "both": 0, "non_finite_gradients": {"steps": 1, "first_step": 3, "gradients": ["<total>"]}}),
    "an_activation_not_finite_on_a_skip_the_scaler_reported": (
        [("non_finite", 3)], "unhealthy", [], [],
        ["activation_drift", "activation_spike", "dead_activations", "grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 1, "both": 0}),
    "an_activation_not_finite_on_a_skip_both_reported": (
        [("non_finite", 3)], "unhealthy", [], [],
        ["activation_drift", "activation_spike", "dead_activations", "grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 1, "non_finite_gradients": {"steps": 1, "first_step": 3, "gradients": ["<total>"]}}),
    "an_activation_not_finite_on_a_skip_the_optimizer_reported": (
        [("non_finite", 3)], "unhealthy", [], [],
        ["activation_drift", "activation_spike", "dead_activations", "grad_spike", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 0, "optimizer": 1, "non_finite_gradients": {"steps": 1, "first_step": 3, "gradients": ["<total>"]}}),
    "an_activation_not_finite_on_a_skip_the_scaler_and_the_optimizer_reported": (
        [("non_finite", 3)], "unhealthy", [], [],
        ["activation_drift", "activation_spike", "dead_activations", "grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 0, "scaler_and_optimizer": 1, "non_finite_gradients": {"steps": 1, "first_step": 3, "gradients": ["<total>"]}}),
    "a_gradient_not_finite_on_a_skip_the_caller_reported": (
        [], "healthy", [], [],
        ["grad_spike", "non_finite", "repeated_steps"],
        {"caller": 1, "scaler": 0, "both": 0, "non_finite_gradients": {"steps": 1, "first_step": 3, "gradients": ["blk.weight"]}}),
    "a_gradient_not_finite_on_a_skip_the_scaler_reported": (
        [], "healthy", [], [],
        ["grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 1, "both": 0}),
    "a_gradient_not_finite_on_a_skip_both_reported": (
        [], "healthy", [], [],
        ["grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        {"caller": 0, "scaler": 0, "both": 1, "non_finite_gradients": {"steps": 1, "first_step": 3, "gradients": ["blk.weight"]}}),
    "an_activation_and_a_gradient_not_finite_on_a_skip_the_caller_reported": (
        [("non_finite", 3)], "unhealthy", [], [],
        ["activation_drift", "activation_spike", "dead_activations", "grad_spike", "non_finite", "repeated_steps"],
        {"caller": 1, "scaler": 0, "both": 0, "non_finite_gradients": {"steps": 1, "first_step": 3, "gradients": ["blk.weight"]}}),
    "a_capture_written_before_the_key": (
        [], "healthy", [], [],
        ["grad_spike", "loss_scale_trouble", "non_finite", "repeated_steps"],
        None),
    "a_caller_skip_of_unknown_scaler_outcome_inside_scaler_skips": (
        [("loss_scale_trouble", 10)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 1, "scaler": 10, "both": 0}),
    "a_caller_skip_the_scaler_applied_inside_scaler_skips": (
        [], "healthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 1, "scaler": 10, "both": 0}),
    "ten_scaler_skips_after_a_caller_skip_the_scaler_applied": (
        [("loss_scale_trouble", 17)], "unhealthy", [], [],
        ["loss_scale_trouble", "repeated_steps"],
        {"caller": 1, "scaler": 15, "both": 0}),
    "a_nan_layer_beside_an_unread_gradient": (
        [("non_finite", 1)], "unhealthy", ["gradients"], ["grad_spike"],
        ["activation_drift", "activation_spike", "dead_activations", "non_finite", "repeated_steps"],
        None),
    "a_spike_beside_an_unread_gradient": (
        [("grad_spike", 40)], "degraded", ["gradients"], ["grad_spike"],
        ["non_finite", "repeated_steps"],
        None),
    "a_stall_beside_an_unread_gradient": (
        [("stalled_weights", 2)], "unhealthy", ["gradients"], ["grad_spike"],
        ["non_finite", "repeated_steps", "stalled_weights"],
        None),
}


def test_the_cases_over_records_are_all_here():
    assert len(_OVER_RECORDS) == 43
    assert [name for name, _ in _OVER_RECORDS] == list(VERDICTS)


@pytest.mark.parametrize("name,records", _OVER_RECORDS, ids=[n for n, _ in _OVER_RECORDS])
def test_a_behaviour_case_gives_its_verdict(name, records):
    records = [{"schema_version": 1, "run_id": "case", "rank": 0, "attempt": 1, **r} for r in _numbers(records)]
    built = ev.build_evidence(records)
    incidents, state, not_checked, unavailable, checked, skipped = VERDICTS[name]
    assert [(i["kind"], i.get("step")) for i in built["incidents"]] == incidents
    assert built["run_state"]["state"] == state
    assert [entry["check"] for entry in built.get("not_checked", ())] == not_checked
    values = {kind: check["value"] for kind, check in built["kind_checks"].items()}
    assert sorted(kind for kind, value in values.items() if value == "unavailable") == unavailable
    assert sorted(kind for kind, value in values.items() if value == "checked") == checked
    assert set(values.values()) <= {"checked", "unavailable", "not_configured"}
    assert built.get("skipped_updates") == skipped
