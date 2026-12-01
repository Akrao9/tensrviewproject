"""What the record sets the detector tests share hold, and what the Python detectors give on them.

The record sets are `CASES` (`_cases.py`, the sets the golden files are made from) and Gate 1's seven fixtures
(`_gate_fixtures.py`). Held here, through `build_evidence` alone:

- the sets reach every kind a rank's report covers (`SERVER_KINDS`), and the checks that could not be made;
- the sets with MoE counts hold every form a per-step MoE sample takes;
- the sets with MoE counts or a replica spread hold the data the threshold options judge;
- every kind of a rank's report says what was checked, with the records it needed (`BY_HAND` of
  `test_kind_checks.py`), and every value a kind can take is reached;
- a `top_k` given for one router stands against the value recorded on every row, and a router no row names is
  dropped;
- thresholds asked for and thresholds applied are compared to one part in 1e12.

Until Nov 30, 2026 these sat in a file that also compared the Python detectors with the Rust ones; the
comparisons went with the Rust detectors. Importing `_gate_fixtures.py` builds Gate 1's held-out records, so
the rule-selection allowlist keeps this module off as an import too. Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import pytest

import tensorquill
from tensorquill.evidence import SERVER_KINDS

from _cases import CASES
from _gate_fixtures import GATE_FIXTURES
from test_kind_checks import BY_HAND, probed, router_only


def test_the_cases_reach_every_kind_the_server_has():
    seen = {i["kind"] for records in CASES.values() for i in tensorquill.build_evidence(records)["incidents"]}
    assert set(SERVER_KINDS) <= seen, set(SERVER_KINDS) - seen
    # And the checks that could not be made.
    listed = {n["check"] for records in CASES.values() for n in tensorquill.build_evidence(records).get("not_checked", [])}
    assert {"resume_lr", "resume_data", "resume_state", "probe", "cuda_memory", "nvml", "update_size"} <= listed, listed
    assert "attention" not in listed, "too few probes is not a check that failed"


# --- the per-step MoE samples ---------------------------------------------------------------------


def moe_sets() -> dict[str, list[dict]]:
    """The record sets that have MoE samples at all."""
    sets = {**CASES, **{f"fixture {name}": records for name, records in GATE_FIXTURES.items()}}
    return {name: records for name, records in sets.items() if any(r.get("moe") for r in records)}


MOE_SETS = moe_sets()


def test_the_moe_sets_hold_every_form_a_sample_takes():
    assert len(MOE_SETS) >= 7, sorted(MOE_SETS)
    samples = [s for records in MOE_SETS.values() for s in tensorquill.build_evidence(records)["samples"]]
    judged = [s for s in samples if not s.get("missing")]
    assert {s["overload_rule"]["rule"] for s in judged} == {"share", "diversity_drop", "collapse"}
    assert any(s.get("missing") and not any(s["counts"]) for s in samples), "a router a step did not record"
    assert any(s["overloaded"] for s in judged) and any(s["dead"] for s in judged) and any(s["starved"] for s in judged)
    # A window that was judged with nobody starved, and one that could not be judged yet.
    assert any(s.get("starved_shares") == {} for s in judged) and any("starved_shares" not in s for s in judged)
    assert any(len(s["counts"]) != len(t["counts"]) for s in judged for t in judged[:1]), "routers of several sizes"


# --- the threshold options ------------------------------------------------------------------------


def option_sets() -> dict[str, list[dict]]:
    """The record sets the threshold options can change: the ones with MoE counts or a replica spread."""
    sets = dict(CASES)
    sets.update({f"fixture {name}": records for name, records in GATE_FIXTURES.items()})
    return {name: records for name, records in sets.items() if any(r.get("moe") or r.get("replica_spread") for r in records)}


OPTION_SETS = option_sets()


def test_the_option_sets_hold_the_data_the_options_judge():
    assert len(OPTION_SETS) >= 8, sorted(OPTION_SETS)
    recorded = {k for records in OPTION_SETS.values() for r in records for k in (r.get("moe_top_k") or {}).values()}
    # Top-1 routers for the share rule, top-k of three or more for the baseline rule, and a
    # recorded value on every row for an override to stand against.
    assert 1 in recorded and any(k >= 3 for k in recorded), recorded
    assert any(r.get("replica_spread") for records in OPTION_SETS.values() for r in records)


# One router of a record set, and a value for it other than the one recorded on every row, chosen
# (before Nov 30, 2026) because the override moves an incident there.
ONE_ROUTER = {
    "everything": ("a", 2),
    "moe edges": ("early", 1),
    "fixture unseen-3": ("layers.11.router", 2),
    "fixture unseen-4": ("layers.08.router", 3),
    "fixture unseen-6": ("layers.03.router", 8),
}
# For the two hand-written sets, the moe_imbalance incident (step, overloaded) without and with the override, as
# build_evidence gave them on Nov 30, 2026.
ONE_ROUTER_IMBALANCE = {
    "everything": ((60, list(range(9, 16))), (250, [1])),
    "moe edges": ((3, [1, 2, 3, 4]), (3, [])),
}


@pytest.mark.parametrize("name", ONE_ROUTER)
def test_a_top_k_for_one_router_stands_against_the_value_recorded_on_every_row(name):
    if name not in OPTION_SETS:
        pytest.skip("experiments/moe-bakeoff is not in this checkout")
    records = OPTION_SETS[name]
    target, override = ONE_ROUTER[name]
    recorded = {
        router: {r["moe_top_k"][router] for r in records if router in (r.get("moe_top_k") or {})}
        for router in {router for r in records for router in (r.get("moe") or {})}
    }
    assert recorded[target] and override not in recorded[target], "the override must differ from what the rows carry"
    usual = tensorquill.build_evidence(records)
    evidence = tensorquill.build_evidence(records, top_k={target: override, "not-a-router": 5})
    assert evidence["incidents"] != usual["incidents"], "this override changes no incident"
    assert evidence["top_k"][target] == override and "not-a-router" not in evidence["top_k"]
    # Every other router keeps what its rows recorded.
    others = [router for router in recorded if router != target]
    assert others and all(evidence["top_k"][router] == max(recorded[router], default=1) for router in others)
    if name in ONE_ROUTER_IMBALANCE:
        def imbalance(found):
            return [(i["step"], i["overloaded"]) for i in found["incidents"] if i["kind"] == "moe_imbalance"]

        before, after = ONE_ROUTER_IMBALANCE[name]
        assert imbalance(usual) == [before] and imbalance(evidence) == [after]


def test_thresholds_are_compared_to_one_part_in_1e12_in_case_json_text_moves_a_last_place():
    # A precaution: no run has shown a value come back changed.
    from tensorquill.evidence import _same_threshold

    assert _same_threshold(0.35, 0.35) and _same_threshold(0.35, 0.35000000000000003) and _same_threshold(1, 1.0)
    assert not _same_threshold(0.35, 0.5) and not _same_threshold(0.35, None) and not _same_threshold(None, 0.35)
    assert _same_threshold(None, None) and _same_threshold({"a": 2}, {"a": 2}) and _same_threshold(50, 50)
    assert not _same_threshold(2, None) and not _same_threshold({"a": 2}, {"a": 3}) and not _same_threshold(50, 20)


# --- what was checked: one of three values for every kind -----------------------------------------

# Probe runs with and without a failed probe, and a router-only capture, which CASES do not hold.
CHECK_SETS: dict[str, list[dict]] = {
    "router only": router_only(),
    "probes, all good": probed(),
    "probes, one failed": probed(fail_at=(30,)),
    "probes, all failed": probed(fail_at=tuple(range(0, 60, 10))),
    "probes, too few": probed(steps=30),
    "probes, too few and one failed": probed(steps=30, fail_at=(20,)),
    "a probe whose error is not text": [{"run_id": "r", "step": 0, "ts": 0.0, "probe": {"error": {"code": 3, "why": [1, 2]}}}],
    # A router's token entropy on every step (protocol 7), steady: `routing_entropy_collapse` reads `checked` with
    # enough history and reports nothing.
    "routers with token entropy": [{**r, "token_entropy": {"router": {"mean": 1.5, "tokens": 750}}} for r in router_only(20)],
    # The same records with an entropy the rule cannot read: nothing judged, so never checked.
    "routers with token entropy it cannot read": [{**r, "token_entropy": {"router": {"mean": None, "tokens": 750}}}
                                                   for r in router_only(20)],
}


def test_a_token_entropy_the_rule_cannot_read_is_never_counted_as_checked():
    checks = tensorquill.build_evidence(CHECK_SETS["routers with token entropy it cannot read"])["kind_checks"]
    check = checks["routing_entropy_collapse"]
    assert (check["value"], check["records"], check["check"]) == ("unavailable", 0, "token_entropy")
    read = tensorquill.build_evidence(CHECK_SETS["routers with token entropy"])["kind_checks"]["routing_entropy_collapse"]
    assert (read["value"], read["records"], read["enough_history"]) == ("checked", 20, True)


def test_every_kind_says_the_records_it_needs_and_every_value_is_reached():
    sets = {**CASES, **{f"fixture {name}": records for name, records in GATE_FIXTURES.items()}, **CHECK_SETS}
    reached: dict[str, set[str]] = {kind: set() for kind in SERVER_KINDS}
    history: dict[str, set[bool]] = {kind: set() for kind in SERVER_KINDS}
    for name, records in sets.items():
        checks = tensorquill.build_evidence(records)["kind_checks"]
        for kind in SERVER_KINDS:
            check = checks[kind]
            reached[kind].add(check["value"])
            assert check["records_needed"] == BY_HAND[kind], (name, kind)
            assert check["enough_history"] is (check["records"] >= check["records_needed"]), (name, kind)
            history[kind].add(check["enough_history"])
    # Every kind is seen with enough history, and every kind that needs more than a record without.
    assert all(True in found for found in history.values()), history
    assert {kind for kind, found in history.items() if False not in found} <= {"repeated_steps"}, history
    assert reached.pop("repeated_steps") == {"checked"}  # every record is its input
    assert all({"checked", "not_configured"} <= found for found in reached.values()), reached
    # The kinds a `not_checked` entry can name.
    can_fail = {
        "resume_lr_change", "resume_data_mismatch", "resume_incomplete", "attention_collapse", "attention_uniform",
        "attention_logit_growth", "memory_growth", "memory_pressure", "allocator_retries", "hardware_errors", "gpu_throttled",
        "update_spike", "routing_entropy_collapse",
    }
    assert {kind for kind, found in reached.items() if "unavailable" in found} == can_fail


@pytest.mark.parametrize("name", CHECK_SETS)
def test_what_was_checked_on_the_probe_and_router_sets(name):
    evidence = tensorquill.build_evidence(CHECK_SETS[name])
    # Too few probes alone is a rule warming up, which degrades nothing; a probe that failed does.
    degraded = "failed" in name or "error" in name or "cannot read" in name
    assert evidence["run_state"]["state"] == ("degraded" if degraded else "healthy")
    attention = evidence["kind_checks"]["attention_collapse"]
    if name == "probes, too few":
        assert "not_checked" not in evidence
        assert attention == {"value": "checked", "records": 3, "records_needed": 4, "enough_history": False,
                             "needs": "probe with attention (probe=)"}
    if name == "probes, too few and one failed":
        assert [n["check"] for n in evidence["not_checked"]] == ["probe"]
        assert (attention["value"], attention["check"], attention["enough_history"]) == ("unavailable", "probe", False)
