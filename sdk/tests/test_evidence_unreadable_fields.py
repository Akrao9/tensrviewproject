"""Fields the evidence cannot read as numbers: a clipping norm with no value, a malformed field outside the
identity fields, and a change of `moe_top_k` during a run; nothing raises and both engines agree.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from unittest import mock

import pytest

from tensorquill import evidence


def _rerun_recorder(monkeypatch) -> list[tuple[int | None, str, object]]:
    """Rerun replaced by a recorder of `(step, entity, value)` for each `rr.log`; the entity path
    escaping is Rerun's own rule for the characters these tests use (a `/` in a part is `\\/`)."""
    pytest.importorskip("numpy")
    logged: list[tuple[int | None, str, object]] = []
    now: list[int | None] = [None]
    rr = mock.MagicMock(name="rerun")
    rr.escape_entity_path_part.side_effect = lambda part: part.replace("\\", "\\\\").replace("/", "\\/")
    rr.set_time.side_effect = lambda _timeline, sequence: now.__setitem__(0, sequence)
    rr.Scalars.side_effect = lambda value: ("scalars", value)
    rr.log.side_effect = lambda entity, value, **_: logged.append((now[0], entity, value))
    blueprint = mock.MagicMock(name="rerun.blueprint")
    rr.blueprint = blueprint
    monkeypatch.setitem(sys.modules, "rerun", rr)
    monkeypatch.setitem(sys.modules, "rerun.blueprint", blueprint)
    return logged


# ---- BUG-09: a clipping norm that holds no value ------------------------------------------------
#
# Python chose the run's gradient series by whether any record has the key `clip_grad_norm`, so
# one explicit null switched `grad_spike`, `update_spike` and `gradient_trend` off `grad_norm` for
# the whole run. Rust switches on a value its float64 column carries: a number, or the sink's
# "nan", "inf" or "-inf". A null, or a value the column cannot carry (a bool, other text), is none.

SERVER_BIN = os.environ.get("TENSORQUILL_SERVER_BIN")


def _rust(records: list[dict], **options) -> dict:
    pytest.importorskip("pyarrow")
    if not SERVER_BIN or not Path(SERVER_BIN).exists():
        pytest.skip("needs a tensorquill-server binary (TENSORQUILL_SERVER_BIN)")
    return evidence.build_evidence(records, detectors="rust", server_binary=SERVER_BIN, **options)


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


@pytest.mark.parametrize("at_12", [{}, {"clip_grad_norm": None}, {"clip_grad_norm": True}, {"clip_grad_norm": "nan"},
                                   {"clip_grad_norm": 3.0}, {"grad_norm": True}],
                         ids=["control", "null", "bool", "nan", "number", "grad_norm_bool"])
def test_bug09_both_engines_give_the_same_gradient_verdict(at_12):
    rows = _spiked(**at_12)
    python, rust = evidence.build_evidence(rows, detectors="python"), _rust(rows)
    assert _kinds(python) == _kinds(rust)
    assert python["run_state"]["state"] == rust["run_state"]["state"]
    assert python["kind_checks"]["grad_spike"]["value"] == rust["kind_checks"]["grad_spike"]["value"]
    assert python.get("gradient_trend") == rust.get("gradient_trend")


def _random_run(seed: int) -> list[dict]:
    """60 steps of gradient and update sizes, with a spike, a skipped step and, in every third seed,
    a null clipping norm somewhere; in some seeds a clipping run."""
    draw = random.Random(seed)
    clips = seed % 5 == 4
    spike, null_at = draw.randrange(20, 55), draw.randrange(0, 60) if seed % 3 == 0 else None
    rows = []
    for step in range(60):
        total = (25.0 if step == spike else 1.0) * (1 + draw.uniform(-0.05, 0.05))
        row = {"run_id": "r", "rank": 0, "step": step, "grad_norms": {"w": total * 0.8, "b": total * 0.2},
               "update_rms": {"w": 0.01 * total * (1 + draw.uniform(-0.02, 0.02)), "b": 0.001}, "lr": [0.01]}
        if clips:
            row.update(grad_norm=None, clip_grad_norm=total)
        else:
            row["grad_norm"] = total
        if step == null_at:
            row["clip_grad_norm"] = None
        if step == 40 and seed % 4 == 1:
            row["step_skipped"] = True
        rows.append(row)
    return rows


GRAD_KINDS = ("grad_spike", "update_spike")


@pytest.mark.parametrize("seed", range(30))
def test_bug09_thirty_seeds_both_engines_agree_on_the_gradient_kinds(seed):
    rows = _random_run(seed)
    python, rust = evidence.build_evidence(rows, detectors="python"), _rust(rows)
    assert ([x for x in _kinds(python) if x[0] in GRAD_KINDS] == [x for x in _kinds(rust) if x[0] in GRAD_KINDS])
    for kind in GRAD_KINDS:
        assert python["kind_checks"][kind]["value"] == rust["kind_checks"][kind]["value"]
    assert python.get("gradient_trend") == pytest.approx(rust.get("gradient_trend"))


# ---- BUG-13: a change of `moe_top_k` during a run -------------------------------------------------
#
# Rust judges each record with the experts per token in force when it arrives (its own value, or
# the last one recorded before it; 1 before any); Python took the run's last value for every step.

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


@pytest.mark.parametrize("top_k", [None, 2, {"router": 3}], ids=["recorded", "one_for_all", "per_router"])
def test_bug13_both_engines_give_the_same_samples_when_the_top_k_changes(top_k):
    for rows in (TOP_K_CHANGE, _changing_run()):
        python, rust = evidence.build_evidence(rows, detectors="python", top_k=top_k), _rust(rows, top_k=top_k)
        assert _overloaded(python) == _overloaded(rust)
        assert [(s["step"], s["dead"]) for s in python["samples"]] == [(s["step"], s["dead"]) for s in rust["samples"]]
        assert _kinds(python) == _kinds(rust)
        assert python["top_k"] == rust["top_k"]


def test_bug13_pin_an_override_stands_over_every_recorded_value():
    built = evidence.build_evidence(TOP_K_CHANGE, detectors="python", top_k=1)
    assert [rule for _, _, rule in _overloaded(built)] == ["share", "share"] and built["top_k"] == {"router": 1}


def test_bug13_pin_a_router_is_judged_top_1_before_its_first_recorded_value():
    rows = [{**TOP_K_CHANGE[0], "moe_top_k": {}}, TOP_K_CHANGE[1]]
    assert _overloaded(evidence.build_evidence(rows, detectors="python"))[0] == (0, [1, 2], "share")


# ---- BUG-12: a malformed field outside the identity fields ---------------------------------------
#
# WAVE_AF_CONTRACT.md section 1: only the identity fields refuse a record; any other field that
# cannot be read is unreadable to the detector that wants it, and nothing raises. Rust's `detect`
# reads such a field as absent (its column is null; the value travels in `extra_json`).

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
def test_bug12_the_audits_three_inputs_are_read_by_both_engines(name):
    records = AUDIT_CASES[name]
    python = evidence.build_evidence(records, detectors="python")
    rust = _rust(records)
    assert _kinds(python) == _kinds(rust)
    assert python["run_state"]["state"] == rust["run_state"]["state"]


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
