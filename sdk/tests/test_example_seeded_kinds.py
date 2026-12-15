"""`examples/seeded_kinds.py`: each seeded kind's CPU form, through the real capture and `build_evidence`, and the
verdict rules on made-up evidence.

The dense toy runs need `transformers` (the toy Llama) and skip without it; the MoE case and the verdict tests need
nothing but the SDK.
On the CPU the thirteen kinds that do not read the CUDA allocator pass, and the three memory kinds are NOT PROVEN (their
checks read `unavailable` there), so the script exits 3. Added Dec 12, 2026 with the script.
Where a CUDA device is present the toy runs on it and the memory kinds are judged, so the tests of the CPU form skip
there (`cpu_form`). On an RTX PRO 6000 (Dec 14, 2026, PyTorch 2.15.0) the toy's `memory_pressure` and
`allocator_retries` passed and its `memory_growth` read FAIL: the toy's logits add about 33 KB a step, 2.6 MB over
the run, and the rule needs 64 MiB (`MEMORY_GROWTH_BYTES`), so the toy cannot plant that kind on a GPU.

The validation cases (`--case validation`, Dec 12, 2026): each case's expected outcome was fixed from its rule's source
before it ran; on the CPU every one meets it but the KNOWN_FINDINGS, which hold what those runs found, and a positive case
of each row stops reading PASS when its rule is disabled or misdated through a test double of `judged`.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

SDK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK / "examples"))

import seeded_kinds as sk  # noqa: E402

CPU_PASS = [case for case in sk.CASES if case not in sk.CUDA_KINDS]


def run_main(out: Path, *argv: str) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        try:
            code = sk.main(["--toy", "--out", str(out), *argv])
        except SystemExit as exit:
            code = exit.code or 0
    return code, buffer.getvalue()


@pytest.fixture(scope="module")
def every_case(tmp_path_factory):
    pytest.importorskip("transformers")
    out = tmp_path_factory.mktemp("seeded-kinds") / "out"
    code, text = run_main(out, "--case", "all")
    return {"out": out, "code": code, "text": text}


def cpu_form() -> None:
    if sk.torch.cuda.is_available():
        pytest.skip("a CUDA device is present, where the toy's memory kinds are judged")


def test_the_cpu_forms_exit_3_with_every_kind_but_the_memory_ones_passed(every_case):
    cpu_form()
    assert every_case["code"] == 3, every_case["text"][-4000:]
    assert "FAIL" not in every_case["text"], every_case["text"][-4000:]


@pytest.mark.parametrize("case", CPU_PASS)
def test_each_kind_is_found_where_it_was_planted_and_not_in_its_control(every_case, case):
    verdict = json.loads((every_case["out"] / f"{case}.verdict.json").read_text())
    assert verdict["state"] == sk.PASS, verdict
    assert (every_case["out"] / f"{case}-planted.jsonl").exists() and (every_case["out"] / f"{case}-control.jsonl").exists()


@pytest.mark.parametrize("case", sk.CUDA_KINDS)
def test_the_memory_kinds_read_not_proven_on_the_cpu(every_case, case):
    cpu_form()
    verdict = json.loads((every_case["out"] / f"{case}.verdict.json").read_text())
    assert verdict["state"] == sk.NOT_PROVEN, verdict
    assert "unavailable" in verdict["summary"]


def test_one_case_alone_exits_by_its_own_verdict(tmp_path):
    pytest.importorskip("transformers")
    code, text = run_main(tmp_path / "out", "--case", "non_finite")
    assert code == 0, text[-3000:]
    assert "PASS: non_finite: non_finite at step 60, the seeded step" in text


def test_a_memory_case_alone_exits_3_on_the_cpu(tmp_path):
    pytest.importorskip("transformers")
    cpu_form()
    code, text = run_main(tmp_path / "mem", "--case", "allocator_retries")
    assert code == 3, text[-3000:]


def test_the_moe_case_needs_no_transformers_and_passes_on_its_own(tmp_path):
    code, text = run_main(tmp_path / "out", "--case", "starved_experts")
    assert code == 0, text[-3000:]
    assert "PASS: starved_experts: starved_experts at step" in text and "naming the gate's expert 4" in text


def test_without_cuda_and_without_toy_the_script_refuses_with_2(tmp_path):
    if sk.torch.cuda.is_available():
        pytest.skip("a CUDA device is present")
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer), pytest.raises(SystemExit) as exit:
        sk.main(["--case", "non_finite", "--out", str(tmp_path / "out")])
    assert exit.value.code == 2


def arm(kind: str, check: dict | None, *incidents: dict) -> sk.Arm:
    checks = {} if check is None else {kind: check}
    return sk.Arm(Path("x.jsonl"), [], {"incidents": list(incidents), "kind_checks": checks})


CHECKED = {"value": "checked", "records": 100, "records_needed": 10, "enough_history": True}
SHORT = {"value": "checked", "records": 2, "records_needed": 10, "enough_history": False}
UNAVAILABLE = {"value": "unavailable", "records": 0, "records_needed": 1, "reason": "no CUDA device"}


def test_a_seeded_finding_with_a_clean_control_that_looked_passes():
    verdict = sk.decide("non_finite", arm("non_finite", CHECKED, {"kind": "non_finite", "step": 60}),
                        arm("non_finite", CHECKED), (True, "found"), [])
    assert verdict.state == sk.PASS


def test_a_control_that_reports_the_kind_fails_whatever_the_planted_arm_found():
    verdict = sk.decide("non_finite", arm("non_finite", CHECKED, {"kind": "non_finite", "step": 60}),
                        arm("non_finite", CHECKED, {"kind": "non_finite", "step": 3}), (True, "found"), [])
    assert verdict.state == sk.FAIL and "the control arm, with nothing planted, reports non_finite at step 3" in verdict.summary


@pytest.mark.parametrize("check", [SHORT, UNAVAILABLE, None])
def test_a_control_whose_rule_did_not_look_is_not_proven(check):
    verdict = sk.decide("memory_growth", arm("memory_growth", CHECKED), arm("memory_growth", check), (False, "none"), [])
    assert verdict.state == sk.NOT_PROVEN and "proves nothing" in verdict.summary


def test_a_planted_arm_that_missed_the_kind_or_its_window_fails():
    missed = sk.decide("data_stalled", arm("data_stalled", CHECKED), arm("data_stalled", CHECKED), (False, "no incident"), [])
    late = sk.decide("data_stalled", arm("data_stalled", CHECKED, {"kind": "data_stalled", "step": 90}),
                     arm("data_stalled", CHECKED), (False, "data_stalled at step 90, expected step 61"), [])
    assert missed.state == sk.FAIL and late.state == sk.FAIL


def test_a_planted_arm_whose_rule_did_not_look_and_found_nothing_is_not_proven():
    verdict = sk.decide("memory_growth", arm("memory_growth", UNAVAILABLE), arm("memory_growth", CHECKED), (False, "none"), [])
    assert verdict.state == sk.NOT_PROVEN


def test_the_pruning_mask_zeroes_half_the_units_and_nothing_else():
    torch = sk.torch
    out = torch.arange(1.0, 9.0).reshape(1, 8)
    masked = sk.half_units_zeroed(out)
    assert masked.tolist() == [[0.0, 0.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0]]


def test_an_output_hook_changes_the_output_only_while_on_and_reaches_a_later_hook():
    torch = sk.torch
    module = torch.nn.Linear(4, 4)
    hook = sk.OutputHook(module, lambda x: x * 0)
    seen = []
    module.register_forward_hook(lambda m, a, o: seen.append(o.detach().clone()))
    x = torch.randn(2, 4)
    plain = module(x)
    hook.on = True
    module(x)
    assert torch.equal(seen[0], plain.detach()) and torch.count_nonzero(seen[1]) == 0
    hook.remove()
    module(x)
    assert torch.equal(seen[2], plain.detach())



KNOWN_FINDINGS = {case for case, (devices, _) in sk.KNOWN_LIMITS.items() if "cpu" in devices}
SUMMARY_KEYS = {"row", "kind", "case", "case_type", "expected", "actual", "status", "command", "platform", "seed"}


def summary_rows(out: Path) -> dict[str, dict]:
    return {row["case"]: row for row in map(json.loads, (out / "summary.jsonl").read_text().splitlines())}


@pytest.fixture(scope="module")
def validation(tmp_path_factory):
    pytest.importorskip("transformers")
    out = tmp_path_factory.mktemp("seeded-validation") / "out"
    code, text = run_main(out, "--case", "validation")
    return {"code": code, "text": text, "rows": summary_rows(out)}


def test_validation_exits_1_for_its_known_findings_and_runs_every_case(validation):
    assert validation["code"] == 1, validation["text"][-4000:]
    assert set(validation["rows"]) == {spec.case for spec in sk.SPECS}


@pytest.mark.parametrize("case", [spec.case for spec in sk.SPECS])
def test_each_validation_case_meets_its_expectation_on_the_cpu(validation, case):
    row = validation["rows"][case]
    assert row["status"] == (sk.FAILED if case in KNOWN_FINDINGS else sk.PASSED), row
    assert row.get("known_limit") == (sk.KNOWN_LIMITS[case][1] if case in KNOWN_FINDINGS else None), row
    assert SUMMARY_KEYS <= set(row) and row["row"] == sk.ROW_OF[row["kind"]] and row["seed"] == 0


def test_every_row_has_a_positive_a_control_a_boundary_or_confounder_and_a_missing_case():
    for kind in sk.ROW_OF:
        types = {spec.case_type for spec in sk.SPECS if spec.kind == kind}
        assert {"positive", "control", "missing"} <= types and types & {"boundary", "confounder"}, kind


def test_list_prints_every_case_with_its_expected_outcome(capsys):
    assert sk.main(["--list"]) == 0
    listed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [item["case"] for item in listed] == [spec.case for spec in sk.SPECS]
    assert all(item["expect"] in ("detected", "clean", "not_enough_history", "not_configured", "not_checked",
                                  "unavailable")
               for item in listed)


def test_the_starved_experts_row_runs_without_transformers(tmp_path):
    code, text = run_main(tmp_path / "out", "--case", "row16")
    rows = summary_rows(tmp_path / "out")
    assert code == 0, text[-3000:]
    assert {r["status"] for r in rows.values()} == {sk.PASSED} and len(rows) == 6


def test_every_row_has_a_missing_case_that_does_not_expect_a_plain_clean_verdict():
    for kind in sk.ROW_OF:
        expects = {s.expect for s in sk.SPECS if s.kind == kind and s.case_type == "missing"}
        assert expects - {"clean"}, kind


FIRST_POSITIVE = {kind: next(s.case for s in sk.SPECS if s.kind == kind and s.case_type == "positive") for kind in sk.ROW_OF}


@pytest.mark.parametrize("kind", list(sk.ROW_OF))
def test_a_positive_case_fails_when_its_rule_reports_nothing_or_reports_late(tmp_path, monkeypatch, kind):
    """The rule disabled (its incidents dropped from the evidence) or misdated (moved 40 steps on) through a test double
    of `judged`: the positive case must then not read PASS."""
    if kind != "starved_experts":
        pytest.importorskip("transformers")
    real = sk.judged

    def without(path, facts=None):
        arm = real(path, facts)
        arm.evidence["incidents"] = [i for i in arm.evidence["incidents"] if i.get("kind") != kind]
        return arm

    def late(path, facts=None):
        arm = real(path, facts)
        for incident in arm.evidence["incidents"]:
            if incident.get("kind") == kind:
                incident["step"] = incident["step"] + 40
        return arm

    for double, name in ((without, "disabled"), (late, "late")):
        monkeypatch.setattr(sk, "judged", double)
        out = tmp_path / name
        run_main(out, "--case", FIRST_POSITIVE[kind])
        status = summary_rows(out)[FIRST_POSITIVE[kind]]["status"]
        assert status in (sk.FAILED, sk.INCONCLUSIVE), (name, status)


def test_a_router_with_too_little_traffic_to_judge_starvation_does_not_read_as_checked(tmp_path):
    """Validation finding, Dec 12, 2026, fixed the same day: every window under STARVE_MIN_EXPECTED expected tokens
    an expert was passed over while the check read `checked`; the `starve_traffic` entry now names the router."""
    run_main(tmp_path / "out", "--case", "starved_experts.low_traffic")
    row = summary_rows(tmp_path / "out")["starved_experts.low_traffic"]
    assert row["status"] == sk.PASSED and row["actual"]["check"]["value"] == "unavailable"
    evidence = json.loads(next((tmp_path / "out" / "starved_experts.low_traffic").glob("*.evidence.json")).read_text())
    entry = next(n for n in evidence["not_checked"] if n.get("check") == "starve_traffic")
    assert entry["routers"] == ["gate"] and entry["kinds"] == ["starved_experts"] and entry["coverage"] == "none"
    assert evidence["kind_checks"]["starved_experts"]["reason"] == entry["reason"]


def made_arm(incidents, checks, facts):
    return sk.Arm(Path("x.jsonl"), [], {"incidents": incidents, "kind_checks": checks}, facts)


def test_score_never_lets_another_kind_satisfy_a_positive_case():
    spec = sk.SPEC_BY_CASE["non_finite.nan_gradient"]
    looked = {"non_finite": {"value": "checked", "records": 70, "records_needed": 1, "enough_history": True}}
    arm = made_arm([{"kind": "grad_spike", "step": 60}], looked, {"seed": 60, "where": "w"})
    assert sk.score(spec, arm)[0] == sk.FAILED
    arm = made_arm([{"kind": "non_finite", "step": 60, "gradients": ["other"], "layers": []}], looked, {"seed": 60, "where": "w"})
    assert sk.score(spec, arm)[0] == sk.FAILED
    arm = made_arm([{"kind": "non_finite", "step": 60, "gradients": ["w"], "layers": []}], looked, {"seed": 60, "where": "w"})
    assert sk.score(spec, arm)[0] == sk.PASSED


def test_score_reads_a_clean_case_without_history_as_inconclusive():
    spec = sk.SPEC_BY_CASE["activation_drift.control"]
    short = {"activation_drift": {"value": "checked", "records": 80, "records_needed": 110, "enough_history": False}}
    assert sk.score(spec, made_arm([], short, {"seed": 150}))[0] == sk.INCONCLUSIVE
    missing = sk.SPEC_BY_CASE["activation_drift.short_history"]
    assert sk.score(missing, made_arm([], short, {"seed": 60}))[0] == sk.PASSED


def test_the_known_limits_name_the_devices_they_hold_on():
    """The validation runs of Dec 12, 2026 found three non_finite limits. The activation std that overflows float32 on
    CUDA is no longer one (Dec 13, 2026: a mean or std beside a finite abs_max large enough to overflow is named under
    `layer_overflow`, not raised; its CUDA rows passed on an RTX PRO 6000 Blackwell). The gradient norm summed in
    float32 and the sign of an infinity still hold on every device, so their rows stay a FAIL with the limit named."""
    assert set(sk.KNOWN_LIMITS) == {"non_finite.neginf_activation", "non_finite.reduction_overflow_gradient"}
    assert all(sk.KNOWN_LIMITS[case][0] == ("cpu", "cuda") for case in KNOWN_FINDINGS)
    assert set(sk.KNOWN_LIMITS) <= set(sk.SPEC_BY_CASE)
    for case in ("non_finite.reduction_overflow_activation", "non_finite.reduction_overflow_gradient"):
        assert sk.SPEC_BY_CASE[case].expect == "clean"
