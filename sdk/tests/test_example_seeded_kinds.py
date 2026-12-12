"""`examples/seeded_kinds.py`: each seeded kind's CPU form, through the real capture and `build_evidence`, and the
verdict rules on made-up evidence.

The dense toy runs need `transformers` (the toy Llama) and skip without it; the MoE case and the verdict tests need
nothing but the SDK.
On the CPU the thirteen kinds that do not read the CUDA allocator pass, and the three memory kinds are NOT PROVEN (their
checks read `unavailable` there), so the script exits 3. Added Dec 12, 2026 with the script.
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


def test_the_cpu_forms_exit_3_with_every_kind_but_the_memory_ones_passed(every_case):
    assert every_case["code"] == 3, every_case["text"][-4000:]
    assert "FAIL" not in every_case["text"], every_case["text"][-4000:]


@pytest.mark.parametrize("case", CPU_PASS)
def test_each_kind_is_found_where_it_was_planted_and_not_in_its_control(every_case, case):
    verdict = json.loads((every_case["out"] / f"{case}.verdict.json").read_text())
    assert verdict["state"] == sk.PASS, verdict
    assert (every_case["out"] / f"{case}-planted.jsonl").exists() and (every_case["out"] / f"{case}-control.jsonl").exists()


@pytest.mark.parametrize("case", sk.CUDA_KINDS)
def test_the_memory_kinds_read_not_proven_on_the_cpu(every_case, case):
    verdict = json.loads((every_case["out"] / f"{case}.verdict.json").read_text())
    assert verdict["state"] == sk.NOT_PROVEN, verdict
    assert "unavailable" in verdict["summary"]


def test_one_case_alone_exits_by_its_own_verdict(tmp_path):
    pytest.importorskip("transformers")
    code, text = run_main(tmp_path / "out", "--case", "non_finite")
    assert code == 0, text[-3000:]
    assert "PASS: non_finite: non_finite at step 60, the seeded step" in text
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
