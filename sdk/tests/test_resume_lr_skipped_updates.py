"""`resume_lr` across a resume that follows skipped updates (Dec 14, 2026).

The Hugging Face Trainer, Accelerate's `AcceleratedScheduler` and DeepSpeed's engine do not step the scheduler on an
update that was skipped; Lightning and a hand-written loop that calls `scheduler.step()` after `scaler.step()` do.
Where the step reading lists an extrapolated resume, the rule reads the history again by the updates applied, and
takes that reading only where the records before the resume show it. Records by hand: the shape of the rates is the
point. The schedule is a warmup straight in the updates applied, so no case sits on the step reading's tolerance.
"""

from __future__ import annotations

import pytest

import tensorquill
from tensorquill import evidence_steps as steps
from test_rank_judge import _hold_the_prefix_rule


def _warm(updates):
    return [1e-3 * (1 + updates)]


def _rows(plan, skips=None, *, held=True, rate=_warm, resumed=None):
    """Records of the attempts in `plan`, `[(attempt, first step, stop)]`, each starting where the one before it is
    rolled back to. `skips` maps `(attempt, step)` to the skip written there: `scaler`, `caller`, `both`,
    `partial` (the scaler skipped one optimizer of two) or `caller_applied` (a caller's skip the scaler was seen
    to apply). The rate is `rate` of the updates applied before the step, counting a step lost between attempts as
    applied, and counting a skip too unless `held` (Lightning, a hand-written loop). `resumed` overrides the rate of
    the first row of an attempt: `{attempt: rate}`."""
    skips, resumed = skips or {}, resumed or {}
    timeline, out = {}, []
    for attempt, first, stop in plan:
        timeline = {k: v for k, v in timeline.items() if k < first}
        start = min(timeline, default=first)
        for step in range(first, stop):
            updates = sum(timeline.values()) + sum(1 for k in range(start, step) if k not in timeline)
            kind = skips.get((attempt, step))
            record = {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": attempt, "step": step,
                      "lr": rate(updates), "scalars": {"train/loss": 0.1}, "step_skipped": kind is not None}
            if step == first and attempt in resumed:
                record["lr"] = resumed[attempt]
            if kind in ("scaler", "caller", "both"):
                record["step_skipped_by"] = kind
            elif kind == "partial":
                record["step_skipped_by"], record["step_skipped_part"] = "scaler", {"skipped": 1, "of": 2}
            elif kind == "caller_applied":
                record["step_skipped_by"], record["scaler_applied"] = "caller", True
            out.append(record)
            timeline[step] = 1 if kind is None or not held else 0
    return out


def _listed(records):
    found = tensorquill.build_evidence(records)
    lr = [i for i in found["incidents"] if i["kind"] == "resume_lr_change"]
    return ([(n["check"], n.get("step")) for n in found.get("not_checked", [])],
            [c["step"] for i in lr for c in i["changes"]])


TWO = [(1, 0, 6), (2, 6, 8)]
SKIPS = {(1, 1): "scaler", (1, 3): "scaler"}


@pytest.mark.parametrize("by", ["scaler", "caller", "both"])
def test_a_held_schedule_after_skips_is_followed_across_the_resume(by):
    """Skips at 1 and 3, each followed by the same rate while the rate moved on the applied steps beside it, are read
    by updates applied: the resume at 6 continues the run, where the step reading alone listed it."""
    records = _rows(TWO, {(1, 1): by, (1, 3): by})
    assert _listed(records) == ([], [])
    _hold_the_prefix_rule(f"held-{by}", records)


def test_a_wrong_rate_after_skips_is_still_listed_and_a_reset_still_raised():
    """A resumed rate off both readings stays listed; one back at the run's first rate is raised as before."""
    assert _listed(_rows(TWO, SKIPS, resumed={2: [7e-3]})) == ([("resume_lr", 6)], [])
    reset = _rows(TWO, SKIPS, resumed={2: [1e-3]})
    assert _listed(reset) == ([], [6])
    _hold_the_prefix_rule("held-reset", reset)


def test_a_schedule_that_moves_on_skips_is_not_read_by_updates():
    """Under Lightning's order the rate moves after each skip, so the records refute the reading by updates: a resumed
    rate on the step reading continues the run, and one that only the refuted reading would give is listed."""
    assert _listed(_rows(TWO, SKIPS, held=False)) == ([], [])
    by_updates = 6e-3 + 5e-3 / 3
    assert _listed(_rows(TWO, SKIPS, held=False, resumed={2: [by_updates]})) == ([("resume_lr", 6)], [])


def test_a_skip_only_on_the_last_step_before_the_resume_stays_listed():
    """With nothing after the skip to show which reading the run follows, the held rate is listed, not passed."""
    assert _listed(_rows(TWO, {(1, 5): "scaler"})) == ([("resume_lr", 6)], [])


def test_a_last_step_skip_after_an_earlier_held_one_continues_at_the_rate_before_it():
    """An earlier skip of the same kind showed the schedule held, so after a skip on the last step the resumed rate
    must equal the last one recorded: it continues, and a rate off both readings is listed."""
    skips = {(1, 2): "scaler", (1, 5): "scaler"}
    records = _rows(TWO, skips)
    assert records[6]["lr"] == records[5]["lr"]
    assert _listed(records) == ([], [])
    assert _listed(_rows(TWO, skips, resumed={2: [5.3e-3]})) == ([("resume_lr", 6)], [])


def test_a_resumed_rate_is_not_a_witness_for_a_later_resume():
    """A skip on attempt 1's last step and attempt 2's first rate equal to it do not show the schedule held: that rate
    is what the first resume is judged on. Both resumes stay listed."""
    records = _rows([(1, 0, 4), (2, 4, 6), (3, 6, 8)], {(1, 3): "scaler", (2, 5): "scaler"})
    assert _listed(records) == ([("resume_lr", 4), ("resume_lr", 6)], [])


def test_one_skip_that_moved_the_rate_refutes_the_reading_by_updates():
    """The rate held after the skip at 1 and moved after the skip at 3: the records do not show one reading, so a
    resumed rate only the reading by updates would continue is listed."""
    records = _rows(TWO, SKIPS, resumed={2: [6.5e-3]})
    for record, lr in zip(records, [1, 2, 2, 3, 4, 5]):
        record["lr"] = [lr * 1e-3]
    assert _listed(records) == ([("resume_lr", 6)], [])


def test_a_kind_of_skip_no_record_showed_held_stays_listed():
    """A caller's skip between the extrapolation and the resume is not read by what the scaler's skips showed."""
    assert _listed(_rows(TWO, {(1, 1): "scaler", (1, 3): "scaler", (1, 5): "caller"})) == ([("resume_lr", 6)], [])


@pytest.mark.parametrize("kind", ["partial", "caller_applied"])
def test_a_step_whose_update_is_in_doubt_stays_listed(kind):
    """A partial step, or a caller's skip the scaler was seen to apply, leaves the updates applied unknown."""
    assert _listed(_rows(TWO, {(1, 1): "scaler", (1, 3): kind})) == ([("resume_lr", 6)], [])


def test_a_skip_whose_extra_json_was_not_read_stays_listed():
    """Who skipped and whether some optimizers applied travel in `extra_json`: a skip the store's reader could not read
    it on may be a partial step, so the updates applied are unknown."""
    from tensorquill.flight_rows import COLUMNS_NOT_READ, ColumnsNotRead

    records = _rows(TWO, SKIPS)
    records[3][COLUMNS_NOT_READ] = ColumnsNotRead({"extra_json": "extra_json is not JSON text"})
    listed, raised = _listed(records)
    assert ("resume_lr", 6) in listed and raised == []


def test_scalar_rows_between_the_steps_change_nothing():
    """A scalar-only row after each skipped step is never a training step and leaves the reading as it was."""
    records = _rows(TWO, SKIPS)
    for at in (4, 2):
        records.insert(at, {"schema_version": 2, "record": "scalars", "run_id": "r", "rank": 0, "attempt": 1,
                            "step": at - 1, "seq": at, "scalars": {"eval/loss": 0.5}})
    assert _listed(records) == ([], [])
    _hold_the_prefix_rule("scalar-rows", records)


def test_skips_at_the_start_as_a_scaler_calibrates_are_followed():
    """Three skips in a row at the start, as a GradScaler from 65536 makes, then five applied updates: the last skip's
    next step kept its rate and the step after moved, so the resume at 8 is read by updates and continues."""
    plan = [(1, 0, 8), (2, 8, 10)]
    records = _rows(plan, {(1, 0): "scaler", (1, 1): "scaler", (1, 2): "scaler"})
    assert _listed(records) == ([], [])
    _hold_the_prefix_rule("calibrating", records)


def test_a_flat_start_shows_nothing_and_a_constant_rate_reads_as_before():
    """A skip whose neighbours did not move (DeepSpeed's WarmupLR gives its minimum twice; a constant rate) shows
    nothing: the resume is judged by the step reading alone."""
    flat = lambda u: [1e-4 + 9e-5 * max(0, u - 1)]
    assert _listed(_rows([(1, 0, 5), (2, 5, 6)], {(1, 0): "scaler"}, rate=flat)) == ([("resume_lr", 5)], [])
    constant = lambda u: [1e-3]
    assert _listed(_rows(TWO, SKIPS, rate=constant)) == ([], [])
    assert _listed(_rows(TWO, SKIPS, rate=constant, resumed={2: [2e-3]})) == ([("resume_lr", 6)], [])


def test_several_parameter_groups_are_read_together():
    """Two groups, one warming up and one constant: the warming one shows the schedule held; a resume that continues
    both continues the run, and one whose constant group changed by more than the tolerance (half the largest slope
    of any group, as in the step reading) is listed."""
    groups = lambda u: [1e-3 * (1 + u), 5e-4]
    assert _listed(_rows(TWO, SKIPS, rate=groups)) == ([], [])
    assert _listed(_rows(TWO, SKIPS, rate=groups, resumed={2: [5e-3, 1.2e-3]})) == ([("resume_lr", 6)], [])
    both = lambda u: [1e-3 * (1 + u), 2e-3 * (1 + u)]
    assert _listed(_rows(TWO, SKIPS, rate=both)) == ([], [])


def test_a_rollback_is_read_on_the_history_it_leaves():
    """Attempt 2 rolls back to 4 and records only that step; attempt 3 resumes at 7. Steps 5 and 6 of attempt 1 were
    rolled back, so the updates between are unknown and the resume stays listed; a resume after a rollback whose
    history is whole is followed."""
    gap = _rows([(1, 0, 10), (2, 4, 5), (3, 7, 8)], {(1, 1): "scaler", (1, 3): "scaler"})
    assert _listed(gap) == ([("resume_lr", 7)], [])
    _hold_the_prefix_rule("rollback-gap", gap)
    whole = _rows([(1, 0, 10), (2, 4, 6), (3, 6, 8)], {(1, 1): "scaler", (1, 3): "scaler"})
    assert _listed(whole) == ([], [])
    _hold_the_prefix_rule("rollback-whole", whole)


def test_a_load_inside_an_attempt_is_read_by_updates_as_a_resume_is():
    """The running state alone, a load placed at step 6 on the row of step 6 inside the attempt."""
    def judged(lr):
        state = steps._ResumeLr(0)
        for record in _rows([(1, 0, 6)], SKIPS):
            state.row(1, record["step"], record["lr"], None, steps.update_outcome(record))
        state.row(1, 6, lr, {"step": 6, "from": "global_step"}, "applied")
        return [n["step"] for n in state.skipped], state.changes
    assert judged([5e-3]) == ([], [])
    assert judged([7e-3]) == ([6], [])
