"""`resume_lr` across a resume that follows skipped updates (Dec 14, 2026).

The Hugging Face Trainer, Accelerate's `AcceleratedScheduler` and DeepSpeed's engine do not step the scheduler on an
update that was skipped; Lightning and a hand-written loop that calls `scheduler.step()` after `scaler.step()` do.
Where the step reading lists an extrapolated resume, the rule reads the history again by the updates applied, and
takes that reading only where the records before the resume show it: a skip that kept the rate with the rate moving
on the two applied steps before it and the two after, and every applied step moving the rate. A schedule flat for
two steps or more (a stair under Lightning's order, where the scheduler moves on a skip) cannot show that, so a rate
held across a skip there stays listed (the review of Dec 14, 2026 read wrong rates clean on such stairs). Records by
hand: the shape of the rates is the point. The schedule is a warmup straight in the updates applied, so no case sits
on the step reading's tolerance.
"""

from __future__ import annotations

import math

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


PLAN = [(1, 0, 10), (2, 10, 12)]


def _skips(by="scaler", burst=None):
    """A skip at 2, with two applied steps that moved the rate on each side, and three skips in a row at 6, 7 and 8,
    which take the step reading off the line (`burst` gives their kind; `by` by default)."""
    return {(1, 2): by, **{(1, s): burst or by for s in (6, 7, 8)}}


SKIPS = _skips()


def _stair(length):
    return lambda u: [1e-3 * (1 + u // length)]


@pytest.mark.parametrize("by", ["scaler", "caller", "both"])
def test_a_held_schedule_after_skips_is_followed_across_the_resume(by):
    """The skip at 2 kept the rate while the rate moved on steps 0, 1, 3 and 4, and every applied step moved it: the
    resume at 10 is read by updates applied and continues the run, where the step reading alone listed it."""
    records = _rows(PLAN, _skips(by))
    assert _listed(records) == ([], [])
    _hold_the_prefix_rule(f"held-{by}", records)


def test_a_held_cosine_schedule_is_followed_across_the_resume():
    """A cosine decay over 100 updates, held on its skips and read from its 40th update, continues the run on the
    reading by updates applied. Near the top of a cosine the straight line from the window's first rate misses by
    either reading, as it did before."""
    cosine = lambda u: [1e-3 * 0.5 * (1 + math.cos(math.pi * (u + 40) / 100))]
    assert _listed(_rows(PLAN, SKIPS, rate=cosine)) == ([], [])


def test_a_wrong_rate_after_skips_is_still_listed_and_a_reset_still_raised():
    """A resumed rate off both readings stays listed; one back at the run's first rate is raised as before."""
    assert _listed(_rows(PLAN, SKIPS, resumed={2: [8e-3]})) == ([("resume_lr", 10)], [])
    reset = _rows(PLAN, SKIPS, resumed={2: [1e-3]})
    assert _listed(reset) == ([], [10])
    _hold_the_prefix_rule("held-reset", reset)


def test_a_schedule_that_moves_on_skips_is_not_read_by_updates():
    """Under Lightning's order the rate moves after each skip, so the records refute the reading by updates: a resumed
    rate on the step reading continues the run, and one that only the refuted reading would give is listed."""
    assert _listed(_rows(PLAN, SKIPS, held=False)) == ([], [])
    assert _listed(_rows(PLAN, SKIPS, held=False, resumed={2: [12.5e-3]})) == ([("resume_lr", 10)], [])


def test_one_skip_that_moved_the_rate_refutes_the_reading_by_updates():
    """The rate held after the skip at 2 and moved after the skip at 6: the records do not show one reading, so a
    resumed rate only the reading by updates would continue is listed."""
    records = _rows(PLAN, SKIPS, resumed={2: [8.4e-3]})
    for record, lr in zip(records, [1, 2, 3, 3, 4, 5, 6, 7, 7, 7]):
        record["lr"] = [lr * 1e-3]
    assert _listed(records) == ([("resume_lr", 10)], [])


def test_a_skip_only_on_the_last_step_before_the_resume_stays_listed():
    """With nothing after the skip to show which reading the run follows, the held rate is listed, not passed."""
    assert _listed(_rows(PLAN, {(1, 9): "scaler"})) == ([("resume_lr", 10)], [])


def test_a_last_step_skip_after_an_earlier_held_one_continues_at_the_rate_before_it():
    """An earlier skip of the same kind showed the schedule held, so after a skip on the last step the resumed rate
    must equal the last one recorded: it continues, and a rate off both readings is listed."""
    skips = {(1, 2): "scaler", (1, 9): "scaler"}
    records = _rows(PLAN, skips)
    assert records[10]["lr"] == records[9]["lr"]
    assert _listed(records) == ([], [])
    assert _listed(_rows(PLAN, skips, resumed={2: [8.5e-3]})) == ([("resume_lr", 10)], [])


def test_a_resumed_rate_is_not_a_witness_for_a_later_resume():
    """A skip on attempt 1's last step and attempt 2's first rate equal to it do not show the schedule held: that rate
    is what the first resume is judged on. Both resumes stay listed."""
    records = _rows([(1, 0, 6), (2, 6, 9), (3, 9, 11)], {(1, 5): "scaler", (2, 8): "scaler"})
    assert _listed(records) == ([("resume_lr", 6), ("resume_lr", 9)], [])


def test_a_kind_of_skip_no_record_showed_held_stays_listed():
    """Caller's skips between the extrapolation and the resume are not read by what the scaler's skip showed."""
    assert _listed(_rows(PLAN, _skips("scaler", burst="caller"))) == ([("resume_lr", 10)], [])


@pytest.mark.parametrize(("by", "kind"), [("scaler", "partial"), ("caller", "caller_applied")])
def test_a_step_whose_update_is_in_doubt_stays_listed(by, kind):
    """A partial step, or a caller's skip the scaler was seen to apply, leaves the updates applied unknown."""
    assert _listed(_rows(PLAN, {**_skips(by), (1, 7): kind})) == ([("resume_lr", 10)], [])


def test_a_skip_whose_extra_json_was_not_read_stays_listed():
    """Who skipped and whether some optimizers applied travel in `extra_json`: a skip the store's reader could not read
    it on may be a partial step, so the updates applied are unknown."""
    from tensorquill.flight_rows import COLUMNS_NOT_READ, ColumnsNotRead

    records = _rows(PLAN, SKIPS)
    records[7][COLUMNS_NOT_READ] = ColumnsNotRead({"extra_json": "extra_json is not JSON text"})
    listed, raised = _listed(records)
    assert ("resume_lr", 10) in listed and raised == []


def test_scalar_rows_between_the_steps_change_nothing():
    """A scalar-only row after skipped steps is never a training step and leaves the reading as it was."""
    records = _rows(PLAN, SKIPS)
    for at in (8, 3):
        records.insert(at, {"schema_version": 2, "record": "scalars", "run_id": "r", "rank": 0, "attempt": 1,
                            "step": at - 1, "seq": at, "scalars": {"eval/loss": 0.5}})
    assert _listed(records) == ([], [])
    _hold_the_prefix_rule("scalar-rows", records)


def test_skips_at_the_start_as_a_scaler_calibrates_stay_listed():
    """Three skips in a row at the start, as a GradScaler from 65536 makes: nothing before them shows the rate moving
    on updates, and a schedule flat for its first four steps looks the same, so the resume stays listed."""
    plan = [(1, 0, 8), (2, 8, 10)]
    records = _rows(plan, {(1, 0): "scaler", (1, 1): "scaler", (1, 2): "scaler"})
    assert _listed(records) == ([("resume_lr", 8)], [])
    _hold_the_prefix_rule("calibrating", records)


def test_a_flat_start_shows_nothing_and_a_constant_rate_reads_as_before():
    """A skip whose neighbours did not move (DeepSpeed's WarmupLR gives its minimum twice; a constant rate) shows
    nothing: the resume is judged by the step reading alone."""
    flat = lambda u: [1e-4 + 9e-5 * max(0, u - 1)]
    assert _listed(_rows([(1, 0, 5), (2, 5, 6)], {(1, 0): "scaler"}, rate=flat)) == ([("resume_lr", 5)], [])
    assert _listed(_rows(PLAN, {(1, 3): "scaler", **{(1, s): "scaler" for s in (6, 7, 8)}}, rate=flat)) \
        == ([("resume_lr", 10)], [])
    constant = lambda u: [1e-3]
    assert _listed(_rows(PLAN, SKIPS, rate=constant)) == ([], [])
    assert _listed(_rows(PLAN, SKIPS, rate=constant, resumed={2: [2e-3]})) == ([("resume_lr", 10)], [])


def test_several_parameter_groups_are_read_together():
    """Two groups, one warming up and one constant: the warming one shows the schedule held; a resume that continues
    both continues the run, and one whose constant group changed by more than the tolerance (half the largest slope
    of any group, as in the step reading) is listed."""
    groups = lambda u: [1e-3 * (1 + u), 5e-4]
    assert _listed(_rows(PLAN, SKIPS, rate=groups)) == ([], [])
    assert _listed(_rows(PLAN, SKIPS, rate=groups, resumed={2: [7e-3, 1.2e-3]})) == ([("resume_lr", 10)], [])
    both = lambda u: [1e-3 * (1 + u), 2e-3 * (1 + u)]
    assert _listed(_rows(PLAN, SKIPS, rate=both)) == ([], [])


def test_a_rollback_is_read_on_the_history_it_leaves():
    """Attempt 2 rolls back to 8 and records only that step; attempt 3 resumes at 11. Steps 9 and 10 of attempt 1 were
    rolled back, so the updates between are unknown and the resume stays listed; a resume after a rollback whose
    history is whole is followed."""
    gap = _rows([(1, 0, 12), (2, 8, 9), (3, 11, 12)], SKIPS)
    assert _listed(gap) == ([("resume_lr", 11)], [])
    _hold_the_prefix_rule("rollback-gap", gap)
    whole = _rows([(1, 0, 12), (2, 9, 10), (3, 10, 11)], SKIPS)
    assert _listed(whole) == ([], [])
    _hold_the_prefix_rule("rollback-whole", whole)


def _law(stop, skips=(), flats=()):
    """Rates for steps 0 to `stop` - 1, in units of 1e-3, rising by one on each step that is neither skipped nor in
    `flats` (an applied update on which the schedule itself stayed flat), and the rate after the last of them."""
    rates, rate = [], 1.0
    for step in range(stop):
        rates.append(rate)
        rate += step not in skips and step not in flats
    return rates, rate


def _hand(rates, skips, starts, resumed):
    """Records of the rates (units of 1e-3) for steps 0 on, skips at `skips`, a new attempt at each step of `starts`,
    and a last attempt resumed at the next step with the rate `resumed`."""
    attempt, out = 1, []
    for step, rate in enumerate([*rates, resumed]):
        if step in starts or step == len(rates):
            attempt += 1
        out.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": attempt, "step": step,
                    "lr": [rate * 1e-3], "scalars": {"train/loss": 0.1}, "step_skipped": step in skips,
                    **({"step_skipped_by": "scaler"} if step in skips else {})})
    return out


LONG_SKIPS = (4, 15, 16, 17)


def test_a_held_skip_long_before_the_resume_is_followed():
    """The layout of the two tests below without their flat: the skip at 4 has two moving updates on each side, far
    before the steps the rule reads (10 to 19), and the three skips at 15 to 17 among them are held. It continues."""
    rates, after = _law(20, LONG_SKIPS)
    records = _hand(rates, LONG_SKIPS, (), after)
    assert _listed(records) == ([], [])
    _hold_the_prefix_rule("held-long", records)


@pytest.mark.parametrize(("flat", "side"), [(2, "two before"), (6, "one after the next")])
def test_a_flat_update_two_steps_from_the_skip_refuses_it(flat, side):
    """The update two steps before the skip (2 to 3) or the one after the skip's next step (6 to 7) kept the rate, out
    of the steps the rule reads, so nothing else refuses: a scheduler that moved on the skip in a schedule flat at 2
    and 4, or at 4 and 6, gives the same records, and the rate on the reading by updates stays listed."""
    rates, after = _law(20, LONG_SKIPS, flats=(flat,))
    records = _hand(rates, LONG_SKIPS, (), after)
    assert _listed(records) == ([("resume_lr", 20)], [])
    _hold_the_prefix_rule(f"flat-{side}", records)


def test_a_resumed_attempts_first_rate_is_never_part_of_the_proof():
    """The skip at 5 is attempt 1's last step, and attempt 2's first rate, at 6, equals it: that is the rate the resume
    at 6 is judged on, so it shows nothing, though the updates at 3, 4, 6 and 7 all moved. Attempt 2's skips at 9 to 11
    are held, and the resume at 13 at the rate the reading by updates would give stays listed, as does the one at 6."""
    skips = (5, 9, 10, 11)
    rates, after = _law(13, skips)
    records = _hand(rates, skips, (6,), after)
    assert _listed(records) == ([("resume_lr", 6), ("resume_lr", 13)], [])
    _hold_the_prefix_rule("resumed-first-rate", records)


def test_a_skip_past_the_resume_step_shows_nothing():
    """Attempt 1 ran to step 26 with no rate recorded at 20, and attempt 2 resumes at 20. The skip at 23, its updates
    moving on each side, lies past the resume, in the steps the resume rolls back: only the steps before the resume
    are read, so with no skip before 20 shown held the resume stays listed."""
    skips = (15, 16, 17, 23)
    rates, _ = _law(27, skips)
    records = _hand(rates, skips, (), 0.0)[:-1]
    del records[20]["lr"]
    records.append({**records[19], "attempt": 2, "step": 20, "lr": [rates[20] * 1e-3], "step_skipped": False})
    records[-1].pop("step_skipped_by", None)
    assert _listed(records) == ([("resume_lr", 20)], [])
    _hold_the_prefix_rule("past-the-resume", records)


def test_a_one_step_flat_where_a_cosine_turns_is_not_a_held_skip():
    """The review's one-cycle cosine under Lightning's order (the scheduler moves on the skip), its trough a half step
    off so the rate is flat for one step at 11, where the skip falls: the rate falls on the updates before the skip and
    rises after it, so the flat is the schedule's turn. A rate 34% below the true one at the resume at 16 is listed."""
    cosine = lambda u: [1e-3 * (0.5 + 0.5 * math.cos(math.pi * (u + 0.5 - 6) / 6))]
    records = _rows([(1, 0, 16), (2, 16, 17)], {(1, 11): "scaler"}, held=False, rate=cosine,
                    resumed={2: [cosine(16)[0] * 0.66]})
    assert _listed(records) == ([("resume_lr", 16)], [])
    _hold_the_prefix_rule("cosine-turn", records)


def _rule(records, by_updates=True):
    """`_ResumeLr` fed `records` as `RankJudge` feeds it (a resume at each new attempt), with the reading by updates
    applied or without it, as before Dec 14, 2026: its `not_checked` steps and its changes' steps."""
    state, reading = steps._ResumeLr(0), steps._continues_by_updates
    if not by_updates:
        steps._continues_by_updates = lambda *args: False
    try:
        for record in records:
            state.row(record["attempt"], record["step"], record["lr"], None, steps.update_outcome(record))
    finally:
        steps._continues_by_updates = reading
    return [n["step"] for n in state.skipped], [c["step"] for c in state.changes]


def test_a_load_inside_an_attempt_is_read_by_updates_as_a_resume_is():
    """The running state alone, a load placed at step 10 on the row of step 10 inside the attempt."""
    def judged(lr):
        state = steps._ResumeLr(0)
        for record in _rows([(1, 0, 10)], SKIPS):
            state.row(1, record["step"], record["lr"], None, steps.update_outcome(record))
        state.row(1, 10, lr, {"step": 10, "from": "global_step"}, "applied")
        return [n["step"] for n in state.skipped], state.changes
    assert judged([7e-3]) == ([], [])
    assert judged([8e-3]) == ([10], [])


def test_the_reviewers_stairs_of_two_stay_listed():
    """Lightning's order, a rate in stairs of two steps, skips at 2 and 4 on the first step of a stair, the resume at
    10 at 5.8e-3 where the true rate is 6e-3: each skip's next rate equals its own because the stair is flat there.
    The applied steps 3 and 5 kept the rate too, so the records show a flat schedule and the resume stays listed."""
    records = _rows(PLAN[:1] + [(2, 10, 11)], {(1, 2): "scaler", (1, 4): "scaler"}, held=False, rate=_stair(2),
                    resumed={2: [5.8e-3]})
    assert _listed(records) == ([("resume_lr", 10)], [])
    _hold_the_prefix_rule("stairs-of-two", records)


def test_the_worst_stair_of_the_sweep_stays_listed():
    """Stairs of three, skips at 6, 9 and 12, the resume at 14 at 14% above the true rate."""
    true = 1e-3 * (1 + 14 // 3)
    records = _rows([(1, 0, 14), (2, 14, 15)], {(1, s): "scaler" for s in (6, 9, 12)}, held=False, rate=_stair(3),
                    resumed={2: [true * 1.14]})
    assert _listed(records) == ([("resume_lr", 14)], [])
    _hold_the_prefix_rule("stairs-of-three", records)


@pytest.mark.parametrize("length", [2, 3, 4])
def test_stairs_with_a_skip_on_each_stairs_first_step_and_one_just_before_the_resume_stay_listed(length):
    """Stairs of 2, 3 and 4 steps, skips on the first step of each stair, the last skip two steps before the resume so
    its witness has no step after it: no resumed rate other than the step reading's continues the run."""
    end = 6 * length + 2
    skips = {(1, s): "scaler" for s in range(length, end - 1, length) if s <= end - 2}
    for factor in (0.9, 0.95, 1.05, 1.1, 1.2):
        resumed = 1e-3 * (1 + end // length) * factor
        assert _rule(_rows([(1, 0, end), (2, end, end + 1)], skips, held=False, rate=_stair(length),
                           resumed={2: [resumed]})) \
            == _rule(_rows([(1, 0, end), (2, end, end + 1)], skips, held=False, rate=_stair(length),
                           resumed={2: [resumed]}), by_updates=False)


def test_no_stair_of_the_reviewers_sweep_reads_cleaner_than_before():
    """The review's sweep: stairs of 2, 3 and 4 steps under Lightning's order, runs of 10, 14 and 20 steps, one to
    three skips on stairs' first steps, resumed rates from 40% below to 40% above the true one. The reading by updates
    applied changes no verdict on any of them: each stair shows a flat on an applied step."""
    cases = []
    for length in (2, 3, 4):
        for end in (10, 14, 20):
            firsts = [s for s in range(1, end - 1) if s % length == 0]
            for count in (1, 2, 3):
                for start in range(len(firsts) - count + 1):
                    skips = {(1, s): "scaler" for s in firsts[start:start + count]}
                    true = 1e-3 * (1 + end // length)
                    for k in range(-40, 41):
                        cases.append(_rows([(1, 0, end), (2, end, end + 1)], skips, held=False, rate=_stair(length),
                                           resumed={2: [true * (1 + k / 100)]}))
    assert len(cases) == 7533
    assert [_rule(records) for records in cases] == [_rule(records, by_updates=False) for records in cases]


def _second_sweep():
    """The review's second sweep (Dec 14, 2026), every shape under Lightning's order (the scheduler moves on each
    skip): stairs of 2, 3 and 4 steps, exact and with a slope too small (5e-8) or large enough (2e-6, 1e-4) to read as
    moving inside a stair, with one to three skips anywhere; a warmup of 3 or 5 steps, then stairs of two; triangles
    of half-period 3, 4 and 5 and one-cycle cosines of 5, 6 and 7 steps, each turning a half step off so the rate is
    flat for a step at a turn, one skip anywhere; two groups, one rising every step and one in stairs; a whole skip
    beside a partial step; and a rollback over stairs. Each at resumed rates from 40% below to 40% above the true
    one, in steps of 2%, and 1% either side."""
    cases = []

    def add(rate, plan, skips, true):
        for k in [*range(-40, 41, 2), -1, 1]:
            cases.append(_rows(plan, skips, held=False, rate=rate,
                               resumed={plan[-1][0]: [t * (1 + k / 100) for t in true]}))

    for length in (2, 3, 4):
        for eps in (0.0, 5e-8, 2e-6, 1e-4):
            stair = (lambda n, e: (lambda s: [1e-3 * (1 + s // n) * (1 + e * (s % n))]))(length, eps)
            for end in (10, 14, 20):
                for count in (1, 2, 3):
                    for first in range(1, end - 1):
                        chosen = list(range(first, end, length))[:count] if count > 1 else [first]
                        if len(chosen) == count:
                            add(stair, [(1, 0, end), (2, end, end + 1)], {(1, s): "scaler" for s in chosen},
                                stair(end))
    for warm in (3, 5):
        rate = (lambda w: (lambda s: [1e-3 * (s + 1) / w if s < w else 1e-3 * (1 + (s - w) // 2)]))(warm)
        for end in (12, 16):
            for at in range(1, end - 1):
                add(rate, [(1, 0, end), (2, end, end + 1)], {(1, at): "scaler"}, rate(end))
    for half in (3, 4, 5):
        rate = (lambda h: (lambda s: [1e-3 * (1 + h - abs(((s + 0.5) % (2 * h)) - h))]))(half)
        for end in (12, 16, 20):
            for at in range(1, end - 1):
                add(rate, [(1, 0, end), (2, end, end + 1)], {(1, at): "scaler"}, rate(end))
    for period in (5, 6, 7):
        rate = (lambda p: (lambda s: [1e-3 * (0.5 + 0.5 * math.cos(math.pi * (s + 0.5 - p) / p))]))(period)
        for end in (12, 16):
            for at in range(1, end - 1):
                add(rate, [(1, 0, end), (2, end, end + 1)], {(1, at): "scaler"}, rate(end))
    for length in (2, 3):
        rate = (lambda n: (lambda s: [1e-3 * (1 + s), 1e-3 * (1 + s // n)]))(length)
        for end in (12, 16):
            for at in range(1, end - 1):
                add(rate, [(1, 0, end), (2, end, end + 1)], {(1, at): "scaler"}, rate(end))
    stair = _stair(2)
    for end in (12, 16):
        for at in range(2, end - 2):
            add(stair, [(1, 0, end), (2, end, end + 1)], {(1, at): "scaler", (1, at + 1): "partial"}, stair(end))
    for length in (2, 3):
        rate = _stair(length)
        for at in range(1, 12):
            skips = {(1, at): "scaler", (2, at + 8): "scaler"} if at + 8 < 16 else {(1, at): "scaler"}
            add(rate, [(1, 0, 14), (2, 8, 16), (3, 16, 17)], skips, rate(16))
    return cases


def test_no_shape_of_the_reviews_second_sweep_reads_cleaner_than_before():
    """Every case of `_second_sweep` gives the same verdict with the reading by updates applied as without it."""
    cases = _second_sweep()
    assert len(cases) > 60_000
    assert [_rule(records) for records in cases] == [_rule(records, by_updates=False) for records in cases]
