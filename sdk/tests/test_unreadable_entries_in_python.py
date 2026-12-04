"""Map entries and probe shapes the Python detectors cannot read: what the verdict is.

Lane 4H added this file on Nov 30, 2026, so that each rule below keeps a holder when the Rust detectors go. These
records were held only by comparing the engines until then: `test_unreadable_map_entries.py` (lane AJ-2, its
`agree` and `*_rust_awaits_aj1` tests), `test_engines_int64_router_and_probe.py` (lane AO-4, BUG-10) and
`test_layers_and_moe_fields.py::test_row_s5_reads_as_rust_reads_it` (row S5). The values are what
`build_evidence(detectors="python")` gave on Nov 30, 2026 at commit 9cf4507, where both engines agreed.

Also here: three Python tests first written in `test_unreadable_map_entries.py` (the A9 weight checks, an
unreadable spread entry that covers no drift, and a router entry out of range beside a valid router). The first
two are held here alone; the third, with one local name changed, is also still in that file.

Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tensorquill import evidence

REPLICA_NOTE = ("equal replicas do not rule out silent data corruption: a corrupted gradient is reduced with the "
                "others and the same wrong result goes back to every rank, so the replicas stay equal (SCOUT, arXiv "
                "2608.11034, pp. 1 and 3)")


def rec(step: int, attempt: int = 1, **fields):
    return {"run_id": "r", "rank": 0, "attempt": attempt, "step": step, "grad_norm": 1.0, **fields}


def kinds(built):
    return [(i["kind"], i.get("step"), i.get("router"), i.get("layer")) for i in built["incidents"]]


def _replica_check(records: int) -> dict:
    if not records:
        return {"value": "not_configured", "records": 0, "records_needed": 1, "enough_history": False,
                "needs": "replica_spread (replica_group=)"}
    return {"value": "checked", "records": records, "records_needed": 1, "enough_history": True,
            "needs": "replica_spread (replica_group=)", "note": REPLICA_NOTE}


# --- A4: a replica spread the column carries, alone on its record ---------------------------------------------

DRIFT = [{"state": "unhealthy", "code": "incidents", "kinds": ["replica_drift"], "detail": "1 incident listed: replica_drift"}]


@pytest.mark.parametrize(("table", "drift"), [
    ({"w": []}, False), ({"w": [None, 0.0, 0.0]}, True), ({"w": ["nan", 0.0, 0.0]}, True), ({"w": [1e-9, 0.0, 0.0]}, False)],
    ids=["empty", "null", "nan", "within"])
def test_a_spread_the_column_carries_is_judged_alone(table, drift):
    """An empty list is a spread with nothing apart; None and "nan" read as not finite, which is drift; 1e-9 is
    within the tolerance (1e-6)."""
    built = evidence.build_evidence([rec(0, replica_spread=table)], detectors="python")
    assert kinds(built) == ([("replica_drift", 0, None, None)] if drift else [])
    assert built["run_state"] == {"state": "unhealthy" if drift else "healthy", "reasons": DRIFT if drift else []}
    assert "not_checked" not in built
    assert built["kind_checks"]["replica_drift"] == _replica_check(1)


@pytest.mark.parametrize(("table", "count"), [({"w": "invalid"}, 0), ({"w": []}, 1), ({"w": "invalid", "v": [0.0, 0.0, 0.0]}, 1)],
                         ids=["refused", "empty", "refused_beside_one_held"])
def test_a_spread_map_counts_as_a_check_only_with_an_entry_the_column_holds(table, count):
    records = [rec(0, replica_spread=table)]
    built = evidence.build_evidence(records, detectors="python")
    assert built["kind_checks"]["replica_drift"] == _replica_check(count)
    assert evidence.input_counts(records)["replica_spread"] == count
    assert built["incidents"] == [] and built["run_state"] == {"state": "healthy", "reasons": []}


# --- A5: a router entry the column cannot carry, beside a collapsed router ------------------------------------

COLLAPSED = [100, 0, 0, 0]


@pytest.mark.parametrize("bad", ["x", [2**63, 1]], ids=["text", "past_int64"])
def test_an_unreadable_router_beside_a_collapsed_one_leaves_the_kinds_checked(bad):
    records = [rec(s, moe={"bad": bad, "good": COLLAPSED}, moe_top_k={"good": 1}) for s in range(15)]
    built = evidence.build_evidence(records, detectors="python")
    assert kinds(built) == [("moe_imbalance", 0, "good", 1)] and "not_checked" not in built
    assert built["run_state"]["state"] == "unhealthy"
    checks = built["kind_checks"]
    assert (checks["moe_imbalance"]["value"], checks["moe_imbalance"]["records"]) == ("checked", 15)
    assert (checks["starved_experts"]["value"], checks["starved_experts"]["records"]) == ("checked", 15)
    assert checks["starved_experts"]["enough_history"] is False


# --- A2: a router whose counts sum to 0 or less ---------------------------------------------------------------


@pytest.mark.parametrize("counts", [[0, 0]])
def test_a_router_whose_counts_do_not_sum_above_zero_is_unavailable(counts):
    built = evidence.build_evidence([rec(0, moe={"r0": counts}, moe_top_k={"r0": 1})], detectors="python")
    assert built["incidents"] == [] and built["run_state"]["state"] == "degraded"
    assert built["not_checked"] == [{"check": "moe_routing", "kinds": ["moe_imbalance", "starved_experts"],
                                     "routers": ["r0"],
                                     "reason": "router r0 recorded no tokens on any step: its routing was not read"}]
    assert [built["kind_checks"][k]["value"] for k in ("moe_imbalance", "starved_experts")] == ["unavailable"] * 2


@pytest.mark.parametrize("counts", [[5, -3], [5, -5], [1, -5]])
def test_a_negative_count_refuses_its_router_and_the_moe_kinds_are_unavailable(counts):
    """Since Dec 4, 2026 (before, `[5, -3]` read healthy and checked, and `[5, -5]` as a router with no tokens)."""
    built = evidence.build_evidence([rec(0, moe={"r0": counts}, moe_top_k={"r0": 1})], detectors="python")
    shown = ", ".join(map(str, counts))
    assert built["incidents"] == [] and built["run_state"]["state"] == "degraded"
    assert built["not_checked"] == [{"check": "router", "kinds": ["moe_imbalance", "starved_experts"], "routers": ["r0"],
                                     "reason": f"router r0 is not counted: its expert counts on step 0 hold a negative"
                                               f" number ([{shown}]); a count of tokens is 0 or more, so the router is"
                                               " not judged from that step on",
                                     "step": 0, "steps": {"r0": 0}}]
    assert [built["kind_checks"][k]["value"] for k in ("moe_imbalance", "starved_experts")] == ["unavailable"] * 2


# --- BUG-10: a probe whose attention is not an object ---------------------------------------------------------

ATTENTION_KINDS = ("attention_collapse", "attention_uniform", "attention_logit_growth")


@pytest.mark.parametrize(("probe", "reason"), [
    ({"error": "CUDA OOM", "attention": None}, "3 of 3 probes failed, the first at step 0: CUDA OOM"),
    ({"error": "CUDA OOM", "attention": [1]}, "3 of 3 probes failed, the first at step 0: CUDA OOM"),
    ({"error": "CUDA OOM", "attention": 3}, "3 of 3 probes failed, the first at step 0: CUDA OOM"),
    ({"error": "CUDA OOM", "attention": "x"}, "3 of 3 probes failed, the first at step 0: CUDA OOM"),
    ({"error": "CUDA OOM", "attention": True}, "3 of 3 probes failed, the first at step 0: CUDA OOM"),
    ({"not_run": "sharded model", "attention": None}, "the probe was not run: sharded model"),
], ids=["failed_null", "failed_list", "failed_number", "failed_text", "failed_bool", "not_run_null"])
def test_a_failed_or_skipped_probe_keeps_its_reason_whatever_its_attention_holds(probe, reason):
    built = evidence.build_evidence([{"run_id": "r", "rank": 0, "step": s, "probe": probe} for s in range(3)])
    assert built["run_state"]["state"] == "degraded" and built["incidents"] == []
    assert built["not_checked"] == [{"check": "probe", "kinds": list(ATTENTION_KINDS), "reason": reason, "step": 0}]
    assert [built["kind_checks"][k]["value"] for k in ATTENTION_KINDS] == ["unavailable"] * 3


@pytest.mark.parametrize("probe", [{"attention": None}, {"attention": [{"blocks.0.attn": {"entropy_share": [0.6]}}]}],
                         ids=["null", "list"])
def test_a_probe_with_no_attention_object_and_no_error_is_no_probe(probe):
    built = evidence.build_evidence([{"run_id": "r", "rank": 0, "step": s, "probe": probe} for s in range(3)])
    assert built["run_state"] == {"state": "healthy", "reasons": []} and "not_checked" not in built
    assert [built["kind_checks"][k]["value"] for k in ATTENTION_KINDS] == ["not_configured"] * 3


def test_a_probe_with_attention_is_checked():
    good = {"attention": {"blocks.0.attn": {"entropy_share": [0.6, 0.62], "max_logit": [2.0, 2.1]}}}
    built = evidence.build_evidence([{"run_id": "r", "rank": 0, "step": s, "probe": good} for s in range(5)])
    assert built["run_state"]["state"] == "healthy" and built["incidents"] == []
    assert [built["kind_checks"][k]["value"] for k in ATTENTION_KINDS] == ["checked"] * 3


# --- row S5: `layers` entries that are not objects --------------------------------------------------------------

S5_KINDS = ("non_finite", "activation_spike", "activation_drift", "dead_activations", "grad_spike")
NOT_READ = "layer not read: model.layers.9: a module the capture could not read"


def _s5(**fields) -> list[dict]:
    return [{"schema_version": 1, "run_id": "s5", "rank": 0, "attempt": 1, "step": s, "ts": float(s), **fields}
            for s in range(12)]


@pytest.mark.parametrize("records", [_s5(layers={"a": 5, "b": 5}), _s5(layers=[1, 2])], ids=["entries", "value"])
def test_row_s5_layers_that_are_not_objects_are_no_layers(records):
    built = evidence.build_evidence(copy.deepcopy(records), detectors="python")
    assert {k: built["kind_checks"][k]["value"] for k in S5_KINDS} == {k: "not_configured" for k in S5_KINDS}
    assert all(built["kind_checks"][k]["records"] == 0 for k in S5_KINDS)
    assert built["incidents"] == [] and "not_checked" not in built and built["run_state"]["state"] == "healthy"


def test_row_s5_layers_not_read_beside_entries_that_are_not_objects():
    records = _s5(layers={"a": 5}, layers_not_read={"model.layers.9": "a module the capture could not read"})
    built = evidence.build_evidence(copy.deepcopy(records), detectors="python")
    values = {k: built["kind_checks"][k]["value"] for k in S5_KINDS}
    assert values == {"non_finite": "not_configured", "activation_spike": "unavailable", "activation_drift": "unavailable",
                      "dead_activations": "unavailable", "grad_spike": "not_configured"}
    assert all(built["kind_checks"][k]["reason"] == NOT_READ for k, v in values.items() if v == "unavailable")
    assert built["not_checked"] == [{"check": "layers", "coverage": "none",
                                     "kinds": ["activation_spike", "activation_drift", "dead_activations"],
                                     "modules": ["model.layers.9"], "reason": NOT_READ, "step": 0}]
    assert built["incidents"] == [] and built["run_state"]["state"] == "degraded"


# --- first written in test_unreadable_map_entries.py ------------------------------------------------------------

BAD_ENTRIES = ["x", {"a": 1}, 7, None, True, [1.0, 2.0], [True, 3], ["1", "2"], (100, 0, 0, 0), [2**63, 1], [-(2**63) - 1]]


def _short(value):
    return repr(value)[:24]


def checks_of(built, name):
    return [n for n in built.get("not_checked") or [] if n.get("check") == name]


@pytest.mark.parametrize("bad", BAD_ENTRIES, ids=_short)
def test_an_unreadable_router_beside_a_collapsed_one(bad):
    records = [rec(s, moe={"bad": bad, "good": COLLAPSED}, moe_top_k={"good": 1}) for s in range(15)]
    assert evidence._router_sizes(records) == {"good": 4}
    assert evidence.routers_not_read_not_checked(records) is None
    assert evidence.input_counts(records)["moe"] == 15
    built = evidence.build_evidence(records, detectors="python")
    assert kinds(built) == [("moe_imbalance", 0, "good", 1)]
    assert checks_of(built, "moe_routing") == []
    assert {s["router"] for s in evidence._moe_samples(records, {"good": 4}, {"good": 1}, evidence.OVERLOAD_THRESHOLD)} == {"good"}


REPLICA_CASES = Path(__file__).parent / "fixtures" / "replica" / "incident_cases.json"


def _scoped_case(bad):
    document = json.loads(REPLICA_CASES.read_text())
    records = copy.deepcopy(document["cases"]["explicit_spread_and_observations_on_one_step"]["records"])
    for record in records:  # the gathered spread says nothing readable of w; the observations show w drift
        record["replica_spread"]["w"] = bad
    return records, document["tolerance"]


EXPECTED_UNCOVERED = {
    "gathered": ["b"],
    "replica_drift": [{"step": 99, "parameters": ["w"], "source": "replica",
                       "launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "group": [0, 1]}],
}


@pytest.mark.parametrize("bad", ["invalid", []], ids=_short)
def test_an_unreadable_spread_entry_does_not_cover_drift_seen_by_the_observations(bad):
    records, tolerance = _scoped_case(bad)
    result = evidence.compare_replicas(records, tolerance=tolerance)
    assert result["steps"][0]["gathered"] == EXPECTED_UNCOVERED["gathered"]
    assert result["steps"][0]["drift_parameters"] == ["w"]
    assert result["replica_drift"] == EXPECTED_UNCOVERED["replica_drift"]


@pytest.mark.parametrize("bad", ["invalid", []], ids=["text", "empty"])
def test_an_unreadable_spread_entry_does_not_cover_drift_in_the_run_report(bad):
    """`test_raw_report_against_python.py`'s line on the run report, which a server's cross-rank comparison wrote:
    with each rank's gathered spread saying nothing readable of `w`, the observations' drift on `w` is raised
    from `replica`. Here with `compare_replicas` at its own tolerance, as a run's report reads the records."""
    records, _ = _scoped_case(bad)
    replica = evidence.compare_replicas(records)
    assert replica["steps"][0]["gathered"] == ["b"]
    assert replica["replica_drift"] == [{"step": 99, "parameters": ["w"], "source": "replica",
                                         "launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "group": [0, 1]}]


A9_RECORDS = [
    {"run_id": "r", "rank": 0, "attempt": 1, "step": 0, "weight_norms": {"w": 1.0}},
    {"run_id": "r", "rank": 0, "attempt": 1, "step": 50, "weight_norms": {"w": 2.0}},
    {"run_id": "r", "rank": 0, "attempt": 1, "step": 100, "weight_norms": {"w": "not_a_number"}},
]
A9_EXPECTED = {"checks": 2, "parameters": 1, "largest": [{"name": "w", "ratio": 2.0, "step": 50, "previous_step": 0,
                                                          "before": 1.0, "after": 2.0}]}


def test_a_weight_map_with_no_entry_the_column_carries_is_no_check():
    assert evidence.weight_jumps(copy.deepcopy(A9_RECORDS)) == A9_EXPECTED
    assert evidence.build_evidence(copy.deepcopy(A9_RECORDS), detectors="python")["weight_jumps"] == A9_EXPECTED
