"""`update_spike` and `grad_spike` are judged apart: each is raised without the other, neither is read from the other or
from the learning rate, and neither one's incident changes the other's (Dec 14, 2026).

Under an orthogonalised step (Muon and its variants) the two part ways: in a 110-step run a gradient 1,024 times larger left
Microsoft Dion's update unchanged and gave a `grad_spike` observation only, and two of Dion's updates at one rate
differed 32.18 times for a 1024 by 1024 matrix whose gradient changed rank (measured by the repository's owner on
Dec 14, 2026, Dion at commit 7692479; not run by this repository's tests). These records stand in for both: plain
records, through `build_evidence` and through `RankJudge` fed in pieces, with no optional package.

- Update sizes that jump 32.18 times at one step, on a flat history and on a jittered one, while `lr` and every
  gradient norm stay the same: `update_spike` at that step and no `grad_spike`.
- A gradient norm 1,024 times larger at one step while the update sizes and `lr` stay the same: the `grad_spike`
  observation and no `update_spike`, and the run reads `healthy` with the observation named, as for an observation alone.
- Both at one step: both incidents. `grad_spike`'s incident is the one it gives alone; `update_spike`'s rule fields
  are the ones it gives alone, and only the gradient totals it reports beside them (`grad_norm`, `grad_norm_before`,
  `grad_rise`) follow the records.
"""

from __future__ import annotations

import math

import pytest

from tensorquill import evidence as ev
from test_rank_judge import _hold_the_prefix_rule

AT = ev.UPDATE_WINDOW + 5
STEPS = AT + 7
UPDATE_JUMP = 32.18
GRAD_JUMP = 1024.0
GRADIENT_FIELDS = {"grad_norm", "grad_norm_before", "grad_rise"}


def _records(*, update: bool = False, grad: bool = False, history: str = "flat") -> list[dict]:
    """Two parameters, `w` and `v`, at a learning rate of 0.01 throughout. `w`'s update is 0.001 (`flat`) or 0.001 to
    0.00102 in a cycle of three (`jittered`), times UPDATE_JUMP at step AT with `update`; its gradient norm is 1, times
    GRAD_JUMP at step AT with `grad`. `v` keeps an update of 0.001 and a gradient norm of 1."""
    out = []
    for step in range(STEPS):
        size = 0.001 if history == "flat" else 0.001 * (1 + 0.01 * (step % 3))
        norm = 1.0
        if step == AT and update:
            size *= UPDATE_JUMP
        if step == AT and grad:
            norm *= GRAD_JUMP
        out.append({"run_id": "apart", "rank": 0, "step": step, "grad_norm": math.hypot(norm, 1.0),
                    "grad_norms": {"w": norm, "v": 1.0}, "update_rms": {"w": size, "v": 0.001}, "lr": [0.01]})
    return out


def _of(evidence: dict, kind: str) -> list[dict]:
    return [i for i in evidence["incidents"] if i["kind"] == kind]


def _judged_in_pieces(records: list[dict], size: int = 7) -> dict:
    judge = ev.RankJudge()
    for start in range(0, len(records), size):
        assert judge.feed([dict(r) for r in records[start:start + size]]) == "ok"
    return judge.evidence()


def _both_ways(records: list[dict]) -> list[dict]:
    """`build_evidence` on the records, after checking that `RankJudge` fed them seven at a time gives the same
    incidents and kind checks."""
    whole = ev.build_evidence(records)
    pieces = _judged_in_pieces(records)
    assert pieces["incidents"] == whole["incidents"]
    assert pieces["kind_checks"] == whole["kind_checks"]
    return whole


@pytest.mark.parametrize("history", ["flat", "jittered"])
def test_an_update_jump_at_a_constant_rate_and_gradient_is_update_spike_and_no_grad_spike(history):
    records = _records(update=True, history=history)
    assert {r["grad_norm"] for r in records} == {math.hypot(1.0, 1.0)} and {repr(r["lr"]) for r in records} == {"[0.01]"}
    evidence = _both_ways(records)
    [found] = _of(evidence, "update_spike")
    assert (found["step"], found["class"], found["update_rms"]) == (AT, "anomaly", pytest.approx(0.001 * UPDATE_JUMP))
    assert found.get("flat_history", False) is (history == "flat")
    assert found["lr"] == found["lr_before"] == [0.01] and found["grad_rise"] == 0.0
    assert found["parameters"][0]["name"] == "w"
    assert _of(evidence, "grad_spike") == []
    for kind in ("update_spike", "grad_spike"):
        assert evidence["kind_checks"][kind]["value"] == "checked", kind
    assert evidence["run_state"]["state"] == "unhealthy"
    assert [(r["code"], r["kinds"]) for r in evidence["run_state"]["reasons"]] == [("incidents", ["update_spike"])]


def test_a_gradient_1024_times_larger_with_the_update_unchanged_is_a_grad_spike_observation_alone():
    clean = _both_ways(_records())
    assert clean["incidents"] == [] and clean["run_state"]["state"] == "healthy"
    evidence = _both_ways(_records(grad=True))
    [found] = _of(evidence, "grad_spike")
    assert (found["step"], found["class"]) == (AT, "observation")
    assert found["parameters"][0]["name"] == "w" and found["parameters"][0]["ratio"] == pytest.approx(GRAD_JUMP)
    assert _of(evidence, "update_spike") == []
    check = evidence["kind_checks"]["update_spike"]
    assert (check["value"], check["enough_history"]) == ("checked", True)
    assert evidence["run_state"]["state"] == clean["run_state"]["state"] == "healthy"
    assert [(r["code"], r["kinds"]) for r in evidence["run_state"]["reasons"]] == [("observations", ["grad_spike"])]


@pytest.mark.parametrize("history", ["flat", "jittered"])
def test_both_at_one_step_give_both_and_neither_changes_the_others_incident(history):
    update_alone = _of(_both_ways(_records(update=True, history=history)), "update_spike")[0]
    grad_alone = _of(_both_ways(_records(grad=True, history=history)), "grad_spike")[0]
    evidence = _both_ways(_records(update=True, grad=True, history=history))
    [update], [grad] = _of(evidence, "update_spike"), _of(evidence, "grad_spike")
    assert update["step"] == grad["step"] == AT
    assert grad == grad_alone
    assert {k: v for k, v in update.items() if k not in GRADIENT_FIELDS} == {
        k: v for k, v in update_alone.items() if k not in GRADIENT_FIELDS}
    assert set(update) == set(update_alone)
    assert update["grad_norm"] == pytest.approx(math.hypot(GRAD_JUMP, 1.0)) and update["grad_rise"] > 0
    assert [(r["code"], r["kinds"]) for r in evidence["run_state"]["reasons"]] == [
        ("incidents", ["update_spike"]), ("observations", ["grad_spike"])]


@pytest.mark.parametrize("case", ["update", "grad", "both"])
def test_the_spikes_apart_hold_the_prefix_rule(case):
    records = _records(update=case in ("update", "both"), grad=case in ("grad", "both"), history="jittered")
    assert _hold_the_prefix_rule(f"apart-{case}", records, sizes=(1, 7, "all"), every=5) > 0
