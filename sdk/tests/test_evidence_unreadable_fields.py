"""Fields the evidence cannot read as numbers: a clipping norm with no value, a malformed field outside the
identity fields, and a change of `moe_top_k` during a run; nothing raises. Until the Rust detectors were retired
some of these were held only as equal between the two engines; those tests now hold the values the Python detectors
give, written out.
"""

from __future__ import annotations

import random

import pytest

from tensorquill import evidence

from _reader_helpers import _rerun_recorder


# ---- BUG-09: a clipping norm that holds no value ------------------------------------------------
#
# Python chose the run's gradient series by whether any record has the key `clip_grad_norm`, so
# one explicit null switched `grad_spike`, `update_spike` and `gradient_trend` off `grad_norm` for
# the whole run. It now switches, as the Rust detectors (since retired) did, on a value a float64 column
# carries: a number, or the sink's "nan", "inf" or "-inf". A null, or a value the column cannot carry (a bool,
# other text), is none.


def _spiked(**at_12) -> list[dict]:
    rows = [{"run_id": "r", "rank": 0, "step": i, "grad_norm": 100.0 if i == 22 else 1.0} for i in range(36)]
    rows[12].update(at_12)
    return rows


def _kinds(built: dict) -> list[tuple[str, int]]:
    return [(i["kind"], i["step"]) for i in built["incidents"]]


@pytest.mark.parametrize("value", [None, True, "refused"], ids=["null", "bool", "text"])
def test_bug09_a_clipping_norm_with_no_value_leaves_the_run_on_grad_norm(value):
    built = evidence.build_evidence(_spiked(clip_grad_norm=value), detectors="python")
    assert _kinds(built) == [("grad_spike", 22)]
    assert built["gradient_trend"]["series"] == "grad_norm"


def test_bug09_a_grad_norm_the_column_cannot_carry_is_no_gradient_input():
    built = evidence.build_evidence([{"run_id": "r", "rank": 0, "step": 0, "grad_norm": True}], detectors="python")
    assert built["kind_checks"]["grad_spike"]["value"] == "not_configured"
    assert evidence.input_counts([{"step": 0, "grad_norm": True, "clip_grad_norm": "x"}])["grad_total"] == 0


@pytest.mark.parametrize("value", ["nan", "inf", 3.0], ids=["nan", "inf", "number"])
def test_bug09_pin_a_carried_clipping_norm_still_switches_the_whole_run(value):
    """A value the column carries, finite or not, says the run clips: every record's total is then
    the pre-clipping norm, and the records without one have none (the spike at 22 is not seen)."""
    built = evidence.build_evidence(_spiked(clip_grad_norm=value), detectors="python")
    assert ("grad_spike", 22) not in _kinds(built)
    assert evidence.input_counts([{"step": 0, "clip_grad_norm": value}])["grad_total"] == 1


# Each case's verdict as the Python detectors gave it on Nov 30, 2026 (the replaced test asserted only that both
# engines gave the same): (incidents, run state, grad_spike's check, the series the gradient trend reads, or None
# for no trend).
# A carried clipping norm switches the whole run to it, so the other records have no total and no trend is drawn.
GRADIENT_VERDICTS = {
    "control": ({}, [("grad_spike", 22)], "unhealthy", "checked", "grad_norm"),
    "null": ({"clip_grad_norm": None}, [("grad_spike", 22)], "unhealthy", "checked", "grad_norm"),
    "bool": ({"clip_grad_norm": True}, [("grad_spike", 22)], "unhealthy", "checked", "grad_norm"),
    "nan": ({"clip_grad_norm": "nan"}, [("non_finite", 12)], "unhealthy", "checked", None),
    "number": ({"clip_grad_norm": 3.0}, [], "healthy", "checked", None),
    "grad_norm_bool": ({"grad_norm": True}, [("grad_spike", 22)], "unhealthy", "checked", "grad_norm"),
}


@pytest.mark.parametrize("case", sorted(GRADIENT_VERDICTS))
def test_bug09_each_case_gives_its_gradient_verdict(case):
    at_12, kinds, state, check, series = GRADIENT_VERDICTS[case]
    built = evidence.build_evidence(_spiked(**at_12), detectors="python")
    assert _kinds(built) == kinds
    assert built["run_state"]["state"] == state
    assert built["kind_checks"]["grad_spike"]["value"] == check
    assert (built.get("gradient_trend") or {}).get("series") == series


# Thirty generated runs, with spikes, skipped steps and null clipping norms, are held seed by seed in
# test_clipping_norm_seeds_in_python.py.


# ---- BUG-13: a change of `moe_top_k` during a run -------------------------------------------------
#
# Each record is judged with the experts per token in force when it arrives (its own value, or the last one
# recorded before it; 1 before any), as the Rust detectors (since retired) did; Python took the run's last value
# for every step.

TOP_K_CHANGE = [{"run_id": "r", "rank": 0, "step": 0, "moe": {"router": [45, 45, 2, 2, 2, 2, 1, 1]}, "moe_top_k": {"router": 1}},
                {"run_id": "r", "rank": 0, "step": 1, "moe": {"router": [12, 13, 12, 13, 12, 13, 12, 13]}, "moe_top_k": {"router": 4}}]


def _overloaded(built: dict) -> list[tuple[int, list[int], str | None]]:
    return [(s["step"], s["overloaded"], (s.get("overload_rule") or {}).get("rule")) for s in built["samples"]]


def test_bug13_each_step_is_judged_with_the_experts_per_token_then_in_force():
    built = evidence.build_evidence(TOP_K_CHANGE, detectors="python")
    assert _overloaded(built) == [(0, [1, 2], "share"), (1, [], "diversity_drop")]
    assert built["top_k"] == {"router": 4}  # the value in force at the end, as before


def _changing_run() -> list[dict]:
    """Top-1 for 30 steps, then top-4 with a collapse onto two experts from step 50."""
    draw = random.Random(13)
    rows = []
    for step in range(80):
        k = 1 if step < 30 else 4
        counts = [draw.randrange(90, 110) for _ in range(8)]
        if step >= 50:
            counts = [400, 400, *[draw.randrange(0, 5) for _ in range(6)]]
        row = {"run_id": "r", "rank": 0, "step": step, "moe": {"router": counts}}
        if step % 10 == 0:  # recorded on some steps only: the last value stands between them
            row["moe_top_k"] = {"router": k}
        rows.append(row)
    return rows


# What the Python detectors gave on Nov 30, 2026 for each option (the replaced test asserted only that both engines
# gave the same): TOP_K_CHANGE's two samples (step, overloaded experts, overload rule), the overload rule of
# `_changing_run`'s steps 0-29 and 30-79, and the top_k reported. The rule follows the experts per token: `share`
# at top-1 and 2, `diversity_drop` above.
TOP_K_VERDICTS = {
    "recorded": (None, [(0, [1, 2], "share"), (1, [], "diversity_drop")], ("share", "diversity_drop"),
                 {"router": 4}),
    "one_for_all": (2, [(0, [1, 2], "share"), (1, [], "share")], ("share", "share"), {"router": 2}),
    "per_router": ({"router": 3}, [(0, [], "diversity_drop"), (1, [], "diversity_drop")],
                   ("diversity_drop", "diversity_drop"), {"router": 3}),
}


@pytest.mark.parametrize("case", sorted(TOP_K_VERDICTS))
def test_bug13_each_option_gives_its_samples_when_the_top_k_changes(case):
    top_k, short, (before_30, from_30), reported = TOP_K_VERDICTS[case]
    built = evidence.build_evidence(TOP_K_CHANGE, detectors="python", top_k=top_k)
    assert _overloaded(built) == short
    assert [(s["step"], s["dead"]) for s in built["samples"]] == [(0, []), (1, [])]
    assert _kinds(built) == [] and built["top_k"] == reported

    rows = _changing_run()
    built = evidence.build_evidence(rows, detectors="python", top_k=top_k)
    assert _overloaded(built) == [(step, [1, 2] if step >= 50 else [], before_30 if step < 30 else from_30)
                                  for step in range(80)]
    # The experts with no tokens are the records' own, whatever the experts per token.
    dead = [(s["step"], s["dead"]) for s in evidence.build_evidence(rows, detectors="python")["samples"]]
    assert [(s["step"], s["dead"]) for s in built["samples"]] == dead
    assert all(not experts for step, experts in dead if step < 50)
    assert _kinds(built) == [("moe_imbalance", 50)] and built["top_k"] == reported


def test_bug13_pin_an_override_stands_over_every_recorded_value():
    built = evidence.build_evidence(TOP_K_CHANGE, detectors="python", top_k=1)
    assert [rule for _, _, rule in _overloaded(built)] == ["share", "share"] and built["top_k"] == {"router": 1}


def test_bug13_pin_a_router_is_judged_top_1_before_its_first_recorded_value():
    rows = [{**TOP_K_CHANGE[0], "moe_top_k": {}}, TOP_K_CHANGE[1]]
    assert _overloaded(evidence.build_evidence(rows, detectors="python"))[0] == (0, [1, 2], "share")


# ---- BUG-12: a malformed field outside the identity fields ---------------------------------------
#
# WAVE_AF_CONTRACT.md section 1: only the identity fields refuse a record; any other field that
# cannot be read is unreadable to the detector that wants it, and nothing raises.

def _base(step: int) -> dict:
    record = {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "ts": 100.0 + step,
              "grad_norm": 1.0, "grad_norms": {"w": 0.9, "b": 0.1}, "lr": [0.01], "update_rms": {"w": 0.01, "b": 0.001},
              "moe": {"router": [10, 12, 9, 11]}, "moe_top_k": {"router": 1}, "scalars": {"loss": 2.0 - step / 100},
              "layers": {"block.0": {"mean": 0.0, "std": 1.0, "abs_max": 3.0, "zero_frac": 0.1}},
              "data_wait": 0.01, "step_time": 0.1, "grad_scale": 1024.0}
    if step % 5 == 0:
        record.update(weight_norms={"w": 1.0 + step / 100, "b": 0.5}, weights_unchanged=[])
    return record


FIELDS = ("ts", "grad_norm", "clip_grad_norm", "grad_norms", "lr", "update_rms", "weight_norms", "weights_unchanged",
          "weight_dtypes", "optimizer_ownership", "moe", "moe_top_k", "moe_stats", "moe_refused", "scalars", "layers",
          "probe", "data", "checkpoint", "system", "data_wait", "step_time", "grad_scale", "step_skipped",
          "step_skipped_part", "scaler_applied", "clip_calls", "replica", "replica_spread", "replica_spread_scope",
          "update_not_read", "grads_not_read", "layers_not_read", "batch_hash")
BAD = ([1, 2], 0.001, True, "x", {"w": "x"}, {"w": [1]}, [{"w": 1}], None, -1)


@pytest.mark.parametrize("field", FIELDS)
def test_bug12_no_malformed_field_outside_the_identity_fields_raises(field):
    for bad in BAD:
        records = [{**_base(step), field: bad} for step in range(12)]
        built = evidence.build_evidence(records, detectors="python")
        assert built["run_state"]["state"] in evidence.RUN_STATES, (field, bad)


@pytest.mark.parametrize("field", FIELDS)
def test_bug12_the_rerun_export_never_raises_on_one_either(field, tmp_path, monkeypatch):
    _rerun_recorder(monkeypatch)
    for bad in BAD:
        records = [{**_base(step), field: bad} for step in range(12)]
        evidence.export_rerun(evidence.build_evidence(records, detectors="python"), tmp_path / "r.rrd", records=records)


AUDIT_CASES = {
    "weight_norms_list": [{"run_id": "r", "rank": 0, "step": 0, "weight_norms": [1, 2]},
                          {"run_id": "r", "rank": 0, "step": 50, "weight_norms": [1, 2]}],
    "lr_number": [{"run_id": "r", "rank": 0, "step": 0, "lr": 0.001}],
    "weights_unchanged_bool": [{"run_id": "r", "rank": 0, "step": 0, "weights_unchanged": True}],
}


@pytest.mark.parametrize("name", sorted(AUDIT_CASES))
def test_bug12_the_audits_three_inputs_give_no_incident_and_a_healthy_run(name):
    # What the Python detectors gave on Nov 30, 2026 (the replaced test asserted only that both engines gave the same).
    built = evidence.build_evidence(AUDIT_CASES[name], detectors="python")
    assert _kinds(built) == []
    assert built["run_state"]["state"] == "healthy"


def test_bug12_weight_trends_reads_the_last_check_that_holds_a_norm():
    records = [{"run_id": "r", "rank": 0, "step": 0, "weight_norms": {"w": 1.0}},
               {"run_id": "r", "rank": 0, "step": 50, "weight_norms": {"w": 2.0}},
               {"run_id": "r", "rank": 0, "step": 100, "weight_norms": {"w": "refused"}}]
    built = evidence.build_evidence(records, detectors="python")
    assert built["weight_jumps"]["checks"] == 2
    assert built["weight_trends"]["latest_step"] == 50
    assert built["weight_trends"]["kinds"]["matrix"]["median_ratio"] == 2.0


def test_bug12_pin_a_weights_unchanged_list_of_names_is_still_read():
    records = []
    for step in range(8):
        records.append({"run_id": "r", "rank": 0, "step": step, "grad_norm": 1.0, "grad_norms": {"w": 1.0},
                        "weight_norms": {"w": 1.0}, "weights_unchanged": ["w"] if step else []})
    assert ("stalled_weights", 3) in _kinds(evidence.build_evidence(records, detectors="python"))



# ---- AUDIT.md A-12: a malformed `optimizer_ownership` beside a stall (Dec 6, 2026) ------------------
#
# The key travels in `extra_json`, so any JSON arrives. `.get` on text and `set()` on a null or a number raised out
# of the stall rule, and a raise in a feed stops that rank's judge for good. The tests above feed bad ownership with
# no stall, so they never reached it.


@pytest.mark.parametrize("ownership, state", [("adamw", "unknown"), ({"state": "known", "unheld": None}, "unknown"),
                                              ({"state": "known", "unheld": 3}, "unknown"),
                                              ({"state": "known", "unheld": [1, ["w"]]}, "known")],
                         ids=["text", "null", "number", "no-name-in-the-list"])
@pytest.mark.parametrize("sixteen", [False, True], ids=["float32", "bf16"])
def test_a12_malformed_ownership_beside_a_stall_reads_unknown_and_the_judge_goes_on(ownership, state, sixteen):
    """A list of names is read for its strings only. A 16-bit stall whose ownership cannot be read is shown
    below precision and is not an incident, as with ownership not recorded."""
    def record(step):
        row = {"run_id": "r", "rank": 0, "attempt": 1, "step": step, "grad_norm": 1.0, "grad_norms": {"w": 1.0},
               "weights_unchanged": ["w"], "optimizer_ownership": ownership}
        return {**row, "weights_unchanged_16bit": ["w"]} if sixteen else row

    records = [record(step) for step in range(12)]
    built = evidence.build_evidence(records, detectors="python")
    stalls = [i for i in built["incidents"] if i["kind"] == "stalled_weights"]
    assert [i["optimizer"]["state"] for i in stalls] == ([] if sixteen else [state])
    judge = evidence.RankJudge()
    assert judge.feed(records[:6]) == "ok" and judge.feed(records[6:]) == "ok"
    assert _kinds(judge.evidence()) == _kinds(built)
