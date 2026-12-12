"""The detector validation runner (`examples/validate_detectors.py`): its scoring, as a pure function of a case's
predeclared expectation and the evidence a run gave, and a few of its cases run for real on the CPU. Added Dec 12,
2026 with the runner.

The scoring holds these rules: an incident of another kind never satisfies a positive case and is listed
as secondary; an incident outside the predeclared window, or naming another parameter, fails; a control with an
incident fails, and one whose rule did not look (not checked, or without enough history) is inconclusive; a
missing-input case that reads checked fails. The deliberate breaks at the end disable or misdate the rule itself
inside the real run and show that the runner's verdict turns to FAIL.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "validate_detectors.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("validate_detectors", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["validate_detectors"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def vd():
    return load_runner()


@pytest.fixture(scope="module")
def cases(vd):
    return {c["id"]: c for c in vd.load_expectations()["cases"]}


def evidence(*incidents, check=None, kind="grad_spike", not_checked=()):
    return {"incidents": list(incidents), "not_checked": list(not_checked),
            "kind_checks": {kind: check if check is not None else {"value": "checked", "enough_history": True}}}


def spike(step, *names, kind="grad_spike"):
    return {"kind": kind, "step": step, "parameters": [{"name": n} for n in names]}


def test_every_case_is_well_formed_and_the_twenty_rows_are_covered(cases):
    own = {c["row"] for c in cases.values() if c["runner"] != "seeded_kinds_rows"}
    assert sorted(own) == ["03", "04", "05", "06", "10", "12", "13", "14", "15", "17", "18", "19", "20"]
    assert sorted({c["row"] for c in cases.values()}) == [f"{n:02d}" for n in range(1, 21)]
    types = {"positive", "control", "boundary", "confounder", "missing", "external"}
    for case in cases.values():
        assert case["type"] in types and case["proof"] in ("pipeline", "rule") and case["derivation"], case["id"]
    for row in own:
        kinds = {c["type"] for c in cases.values() if c["row"] == row}
        assert "positive" in kinds or row == "20", row
        assert kinds & {"control", "confounder"} or row == "12", row
        assert kinds & {"boundary", "confounder", "missing"}, row


def test_a_positive_in_its_window_on_its_parameter_passes_and_other_kinds_are_listed(vd, cases):
    case = cases["03-pos-total"]
    other = {"kind": "update_spike", "step": 100}
    scored = vd.score(case, {"evidence": evidence(spike(100, "blocks.1.lin.weight", "head.weight"), other)})
    assert scored["status"] == vd.PASS, scored
    assert scored["secondary"] == [["update_spike", 100]]


@pytest.mark.parametrize("found, why", [
    ([{"kind": "update_spike", "step": 100}], "no grad_spike"),
    ([spike(103, "blocks.1.lin.weight")], "outside"),
    ([spike(100, "head.weight")], "do not name"),
    ([], "no grad_spike"),
])
def test_a_positive_fails_on_another_kind_a_misdated_one_or_a_wrong_parameter(vd, cases, found, why):
    scored = vd.score(cases["03-pos-total"], {"evidence": evidence(*found)})
    assert scored["status"] == vd.FAIL and why in scored["reason"], scored


def test_a_control_fails_on_an_incident_and_is_inconclusive_when_its_rule_did_not_look(vd, cases):
    case = cases["03-control"]
    assert vd.score(case, {"evidence": evidence()})["status"] == vd.PASS
    assert vd.score(case, {"evidence": evidence(spike(50))})["status"] == vd.FAIL
    short = {"value": "checked", "enough_history": False}
    assert vd.score(case, {"evidence": evidence(check=short)})["status"] == vd.INCONCLUSIVE
    off = {"value": "not_configured", "enough_history": False}
    assert vd.score(case, {"evidence": evidence(check=off)})["status"] == vd.INCONCLUSIVE


def test_a_missing_input_case_fails_when_the_kind_reads_checked(vd, cases):
    case = cases["04-missing-disabled"]
    off = evidence(check={"value": "not_configured"}, kind="update_spike")
    assert vd.score(case, {"evidence": off})["status"] == vd.PASS
    on = evidence(check={"value": "checked", "enough_history": True}, kind="update_spike")
    assert vd.score(case, {"evidence": on})["status"] == vd.FAIL


def test_a_miss_the_rule_text_predicts_is_classed_as_its_design(vd, cases):
    case = cases["04-pos-lr"]
    quiet = evidence(kind="update_spike")
    fell = vd.score(case, {"evidence": quiet, "facts": {"grad_rise": -0.01}})
    rose = vd.score(case, {"evidence": quiet, "facts": {"grad_rise": 0.01}})
    assert (fell["status"], fell["failure_class"]) == (vd.FAIL, "rule_design")
    assert (rose["status"], rose["failure_class"]) == (vd.FAIL, "defect_candidate")


def test_an_unread_step_must_read_null_not_zero(vd, cases):
    case = cases["03-missing-unread"]
    assert vd.score(case, {"evidence": evidence(), "facts": {"grad_norm_at": {"100": None}}})["status"] == vd.PASS
    assert vd.score(case, {"evidence": evidence(), "facts": {"grad_norm_at": {"100": 0.0}}})["status"] == vd.FAIL


def test_a_stall_window_is_placed_from_the_weight_checks_the_capture_made(vd, cases):
    case = cases["05-pos-fp32"]
    checks = list(range(9, 200, 10))
    assert vd.window_steps(case, {"weight_checks": checks}) == (129, 139)
    named = {"kind": "stalled_weights", "step": 129, "parameters": ["blocks.2.lin.weight"]}
    scored = vd.score(case, {"evidence": evidence(named, kind="stalled_weights"), "facts": {"weight_checks": checks}})
    assert scored["status"] == vd.PASS, scored


def test_a_liveness_negative_fails_when_a_rank_read_stopped_whatever_the_incident(vd, cases):
    case = cases["19-confounder-eval"]
    checked = {"incidents": [], "kind_checks": {"rank_silent": {"value": "checked", "enough_history": True}}}
    calm = [{"at": 10.0, "summary": "active", "ranks": [[0, "active", 50], [1, "paused", 28]], "kinds": []}]
    stall = {"start": 5.0, "end": 15.0}
    facts = {"looks": calm, "stall": stall, "stopped_looks": vd.stopped_looks(calm)}
    assert vd.score(case, {"evidence": checked, "facts": facts})["status"] == vd.PASS
    stalled = calm + [{"at": 15.4, "summary": "stalled", "ranks": [[0, "finished", 299], [1, "silent", 28]],
                       "kinds": ["job_stalled"]}]
    facts = {"looks": stalled, "stall": stall, "stopped_looks": vd.stopped_looks(stalled)}
    scored = vd.score(case, {"evidence": checked, "facts": facts})
    assert scored["status"] == vd.FAIL and "0.4 s after the planted stall or pause ended" in scored["reason"], scored
    assert ["job_stalled", -1] in scored["secondary"]


FAKE_SEEDED = '''
import argparse, json, os, sys
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("--toy", action="store_true")
parser.add_argument("--case", action="append")
parser.add_argument("--seed", type=int)
parser.add_argument("--out", type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True)
row = args.case[0][3:]
with (args.out / "summary.jsonl").open("a") as handle:
    for case, status in (("a.positive", "PASS"), ("a.control", "FAIL"), ("a.odd", "SOMETHING")):
        handle.write(json.dumps({"row": row, "kind": "data_stalled", "case": case, "case_type": "positive",
                                 "expected": {"outcome": "detected"}, "actual": {}, "status": status,
                                 "detail": "fake", "seed": args.seed}) + "\\n")
sys.exit(int(os.environ.get("FAKE_SEEDED_EXIT", "0")))
'''


def test_the_other_lanes_rows_are_read_into_the_matrix_or_not_run(vd, tmp_path, monkeypatch):
    absent = tmp_path / "absent"
    vd.main(["--case", "11-seeded-kinds", "--seeds", "1", "--out", str(absent), "--seeded-kinds",
             str(tmp_path / "missing.py")])
    [entry] = json.loads((absent / "summary.json").read_text())["entries"]
    assert (entry["row"], entry["status"]) == ("11", "NOT RUN") and "seeded_kinds.py" in entry["reason"]
    script = tmp_path / "fake_seeded_kinds.py"
    script.write_text(FAKE_SEEDED)
    read = tmp_path / "read"
    code = vd.main(["--case", "11-seeded-kinds", "--seeds", "1,2", "--out", str(read), "--seeded-kinds", str(script)])
    entries = json.loads((read / "summary.json").read_text())["entries"]
    assert [(e["case"], e["seed"], e["status"]) for e in entries] == [
        ("11-sk-a.positive", 1, "PASS"), ("11-sk-a.control", 1, "FAIL"), ("11-sk-a.odd", 1, "INCONCLUSIVE"),
        ("11-sk-a.positive", 2, "PASS"), ("11-sk-a.control", 2, "FAIL"), ("11-sk-a.odd", 2, "INCONCLUSIVE")]
    assert all(e["row"] == "11" and e["scored_by"] == "seeded_kinds.py" for e in entries)
    assert code == vd.EXIT_FAIL
    monkeypatch.setenv("FAKE_SEEDED_EXIT", "9")
    died = tmp_path / "died"
    vd.main(["--case", "11-seeded-kinds", "--seeds", "1", "--out", str(died), "--seeded-kinds", str(script)])
    last = json.loads((died / "summary.json").read_text())["entries"][-1]
    assert (last["case"], last["status"], last["actual"]) == ("11-sk-exit", "FAIL", 9)


def test_selection_exit_status_and_arguments(vd, cases, tmp_path, capsys):
    every = list(cases.values())
    assert [c["id"] for c in vd.select(every, ["05"])] == [c["id"] for c in every if c["row"] == "05"]
    assert {c["kind"] for c in vd.select(every, ["moe_imbalance"])} == {"moe_imbalance"}
    with pytest.raises(ValueError):
        vd.select(every, ["99"])
    assert vd.exit_status([{"status": vd.PASS}]) == vd.EXIT_PASS
    assert vd.exit_status([{"status": vd.PASS}, {"status": vd.BLOCKED}]) == vd.EXIT_NOT_PROVEN
    assert vd.exit_status([{"status": vd.FAIL}, {"status": vd.BLOCKED}]) == vd.EXIT_FAIL
    assert vd.exit_status([{"status": vd.NOT_RUN}]) == vd.EXIT_USAGE
    assert vd.main(["--case", "nonsense", "--out", str(tmp_path / "x")]) == vd.EXIT_USAGE
    assert vd.main(["--case", "03-control"]) == vd.EXIT_USAGE
    assert vd.main(["--list", "--case", "19"]) == vd.EXIT_PASS
    assert "19-pos" in capsys.readouterr().out
    assert vd.main(["--list", "--cuda"]) == vd.EXIT_PASS
    listed = {line.split()[0][:2] for line in capsys.readouterr().out.splitlines()}
    assert listed == {"03", "04", "05", "06", "15", "17"}


def test_cpu_cases_run_and_write_a_summary(vd, tmp_path):
    out = tmp_path / "run"
    code = vd.main(["--case", "03-pos-total", "--case", "03-control", "--case", "18-sharded", "--seeds", "1",
                    "--out", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    by_case = {e["case"]: e for e in summary["entries"]}
    assert by_case["03-pos-total"]["status"] == "PASS", by_case["03-pos-total"]
    assert by_case["03-control"]["status"] == "PASS", by_case["03-control"]
    assert by_case["18-sharded"]["status"] == "BLOCKED" and by_case["18-sharded"]["blocked"]["command"]
    assert code == vd.EXIT_NOT_PROVEN
    for entry in summary["entries"]:
        for key in ("row", "kind", "case", "type", "expected", "actual", "status", "proof", "command", "platform",
                    "seed", "artifact"):
            assert key in entry, (entry["case"], key)
    assert Path(by_case["03-pos-total"]["artifact"]).is_file()


BREAKS = [
    ("03-pos-total", "evidence_gradients", "_GradSpikes", "grad_spike", 5),
    ("05-pos-fp32", "evidence_weights", "_StalledWeights", "stalled_weights", 30),
    ("06-pos", "evidence_activations", "_ActivationAnomalies", "activation_spike", 5),
    ("17-pos", "evidence_moe", "_RoutingEntropy", "routing_entropy_collapse", 5),
]


def _shifted(found, kind, by):
    """`found` (a result of one rule: an incident, None, or a list of incidents) with the incidents of `kind` dated
    `by` steps later, or with them dropped when `by` is None."""
    if isinstance(found, list):
        kept = [i for i in found if not (i.get("kind") == kind and by is None)]
        return [{**copy.deepcopy(i), "step": i["step"] + by} if i.get("kind") == kind and by else i for i in kept]
    if found is None or by is None:
        return None
    return {**copy.deepcopy(found), "step": found["step"] + by}


@pytest.mark.parametrize("case_id, module_name, rule, kind, later", BREAKS)
def test_a_disabled_or_misdated_rule_turns_the_positive_into_a_failure(vd, monkeypatch, tmp_path, case_id, module_name,
                                                                       rule, kind, later):
    """The deliberate breaks: each rule's result is replaced, inside the real run, by nothing (the rule disabled) and
    then by its own incident dated later than the predeclared window (the rule misdated); the runner must read FAIL."""
    module = importlib.import_module(f"tensorquill.{module_name}")
    real = getattr(module, rule).result

    def run(by):
        def broken(self, *args, **kwargs):
            return _shifted(real(self, *args, **kwargs), kind, by)

        out = tmp_path / f"run{len(list(tmp_path.iterdir()))}"
        with monkeypatch.context() as patch:
            patch.setattr(getattr(module, rule), "result", broken)
            vd.main(["--case", case_id, "--seeds", "1", "--out", str(out)])
        return json.loads((out / "summary.json").read_text())["entries"][0]

    assert run(0)["status"] == "PASS"
    disabled = run(None)
    assert disabled["status"] == "FAIL" and f"no {kind}" in disabled["reason"], disabled
    misdated = run(later)
    assert misdated["status"] == "FAIL" and "outside" in misdated["reason"], misdated
