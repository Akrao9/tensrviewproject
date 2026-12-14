"""`loss_scale_trouble` on a scale that started low (the audit of Dec 13, 2026): a positive scale below 1 that never fell is the
user's setting and raises nothing; one that fell below 1 from a higher scale recorded before it, of any attempt, still
raises with reason `scale`, and ten scaler skips in a row still raise with reason `skips`. Real CPU and CUDA `GradScaler`s
where the scaler's own behaviour is the point, records by hand where the shape of the scale series is.
"""

from __future__ import annotations

import torch

import tensorquill as tq
from tensorquill import evidence as ev
from test_rank_judge import _hold_the_prefix_rule


def _scaled(steps, init_scale, overflow_at=(), *, device="cpu", **options):
    """Records of `steps` SGD steps under a CPU `GradScaler` from `init_scale`, a gradient made infinite at
    `overflow_at` (the scaler skips that step and halves its scale)."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1, device=device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler(device, init_scale=init_scale)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, run_id="scale", scaler=scaler, heartbeat_seconds=None, stack_seconds=None, **options):
        for step in range(steps):
            opt.zero_grad()
            scaler.scale(model(torch.ones(2, 4, device=device)).sum()).backward()
            if step in overflow_at:
                model.weight.grad[0, 0] = float("inf")
            scaler.step(opt)
            scaler.update()
    assert len(sink.records) == steps
    return sink.records


def _trouble(records):
    found = ev.build_evidence(records)
    return [i for i in found["incidents"] if i["kind"] == "loss_scale_trouble"], found


def test_a_scaler_started_at_half_that_applies_every_update_raises_nothing(optimizer_device):
    records = _scaled(5, 0.5, device=optimizer_device)
    assert [r["grad_scale"] for r in records] == [0.5] * 5 and not any(r["step_skipped"] for r in records)
    hits, found = _trouble(records)
    assert hits == [] and found["run_state"]["state"] == "healthy"
    assert found["kind_checks"]["loss_scale_trouble"]["value"] == "checked"


def test_an_initial_scale_that_underflows_to_zero_is_caught_from_the_scaler_alone(optimizer_device):
    records = _scaled(12, 1e-50, device=optimizer_device, grads=False, weights=False, layers=[])
    assert records[0]["grad_scale"] == 0.0
    hits, found = _trouble(records)
    assert [(h["step"], h["reason"], h["grad_scale"]) for h in hits] == [(0, "scale", 0.0)]
    assert found["run_state"]["state"] == "unhealthy"
    assert "loss scale must be positive" in tq.incident_summary(found)
    assert _hold_the_prefix_rule("zero", records, sizes=(1, 3, "all")) > 0


def test_a_scale_from_65536_driven_below_one_by_overflow_skips_raises_where_it_falls_below_one(optimizer_device):
    """Seventeen overflows, each followed by an applied step, halve the scale from 65536 to 0.5 with never two skips in a
    row: the rule is raised for the scale, at the first record whose scale is below 1."""
    records = _scaled(36, 65536.0, overflow_at=range(0, 34, 2), device=optimizer_device)
    scales = [r["grad_scale"] for r in records]
    below = next(r["step"] for r in records if r["grad_scale"] < 1)
    assert scales[0] == 65536.0 and min(scales) == 0.5
    [hit], _ = _trouble(records)
    assert (hit["step"], hit["reason"], hit["grad_scale"]) == (below, "scale", 0.5)
    assert hit["consecutive_skips"] <= 1


def test_ten_real_scaler_skips_in_a_row_raise_for_the_skips(optimizer_device):
    records = _scaled(14, 1024.0, overflow_at=range(2, 12), device=optimizer_device)
    assert [r["step"] for r in records if r["step_skipped"]] == list(range(2, 12))
    [hit], _ = _trouble(records)
    assert (hit["step"], hit["reason"], hit["consecutive_skips"]) == (11, "skips", 10)
    assert hit["grad_scale"] >= 1


def _hand(scales, attempts=None, **more):
    return [{"run_id": "hand", "rank": 0, "step": step, "step_skipped": False, "grad_scale": scale,
             **({"attempt": attempts[step]} if attempts else {}), **more} for step, scale in enumerate(scales)]


def test_the_shape_of_the_scale_series_decides():
    assert _trouble(_hand([0.5] * 8))[0] == []
    assert _trouble(_hand([0.25, 0.25, 0.5, 0.5, 0.75]))[0] == []
    assert [(h["step"], h["reason"]) for h in _trouble(_hand([0.5, 0.5, 0.25, 0.25]))[0]] == [(2, "scale")]
    assert [(h["step"], h["reason"]) for h in _trouble(_hand([0.5, 2.0, 0.5]))[0]] == [(2, "scale")]
    assert [(h["step"], h["reason"]) for h in _trouble(_hand([4.0, 4.0, 1.0, 0.5, 2.0, 4.0]))[0]] == [(3, "scale")]


def test_nonpositive_scales_need_no_baseline_and_skip_streaks_keep_priority():
    for scale in (0.0, -1.0):
        [hit], _ = _trouble(_hand([scale, 0.5]))
        assert (hit["step"], hit["reason"], hit["grad_scale"]) == (0, "scale", scale)
    [hit], _ = _trouble(_hand([1.0] * 9 + [0.0], step_skipped=True))
    assert (hit["step"], hit["reason"]) == (9, "skips")


def test_a_resume_whose_first_scale_is_below_one_after_an_earlier_attempt_recorded_a_higher_one_raises():
    records = _hand([1024.0] * 5 + [0.5] * 5, attempts=[0] * 5 + [1] * 5)
    [hit], _ = _trouble(records)
    assert (hit["step"], hit["reason"]) == (5, "scale")
    assert _trouble(records[5:])[0] == []


def test_a_rollback_resume_whose_first_scale_is_below_one_raises():
    """Attempt 1 resumes at step 5, below attempt 0's last step: the earlier attempt's scale before the resume point
    is still a higher scale recorded before."""
    records = _hand([1024.0] * 10, attempts=[0] * 10) + [dict(r, step=5 + k) for k, r in enumerate(
        _hand([0.5] * 5, attempts=[1] * 5))]
    [hit], _ = _trouble(records)
    assert (hit["step"], hit["reason"], hit["grad_scale"]) == (5, "scale", 0.5)
    assert _hold_the_prefix_rule("rollback", records, sizes=(1, 3, "all")) > 0


def test_caller_skips_on_a_low_scale_that_never_fell_raise_nothing():
    records = [dict(r, step_skipped=True, step_skipped_by="caller") for r in _hand([0.5] * 12)]
    assert _trouble(records)[0] == []


def test_partial_steps_on_a_low_scale_that_never_fell_raise_nothing():
    part = {"step_skipped": True, "step_skipped_by": "scaler", "step_skipped_part": {"skipped": 1, "of": 2}}
    records = [dict(r, **part) for r in _hand([0.5] * 4)]
    hits, found = _trouble(records)
    assert hits == [] and found["skipped_updates"]["partial"] == 4


def test_a_low_start_and_a_fall_hold_the_prefix_rule():
    assert _hold_the_prefix_rule("low", [dict(r) for r in _scaled(12, 0.5)], sizes=(1, 3, "all")) > 0
    fell = _hand([1024.0] * 4 + [0.5] * 4 + [0.25], attempts=[0] * 4 + [1] * 5)
    assert _hold_the_prefix_rule("fell", fell, sizes=(1, 3, "all")) > 0
