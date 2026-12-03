"""`examples/compiled_router_refusal_check.py`: a compiled model with one router the capture counts and one it must
refuse (its output's first integer tensor is per-expert counts), run here in its CPU form (`aot_eager`).

The CPU form passes: compiled once, no graph break, the refusal said once with eager mode's reason, the other router
counted as a direct calculation gives. Each `--control` breaks the model one way and must fail the check that sees
it, so a check that cannot fail is not taken for a pass. Inductor and CUDA graphs are the GPU run's.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))

import compiled_router_refusal_check as check  # noqa: E402


def _run(tmp_path: Path, *argv: str) -> tuple[int, dict]:
    out = tmp_path / "run"
    code = check.main(["--cpu", "--out", str(out), *argv])
    return code, json.loads((out / "verdict.json").read_text(encoding="utf-8"))


def test_the_cpu_form_passes_with_the_refused_router_named_once_and_the_other_counted(tmp_path: Path) -> None:
    code, verdict = _run(tmp_path)
    assert code == check.EXIT_PASS, verdict["lines"]
    assert [line.split(":", 1)[0] for line in verdict["lines"]] == ["PASS"] * 4 + ["NOT RUN", "PASS", "PASS"]
    assert verdict["recompiled"] is None and verdict["graph_breaks"] == {} and verdict["graphs"] == 1
    assert len(verdict["said"]) == 1 and check.REFUSED in verdict["said"][0] and check.COUNTED not in verdict["said"][0]
    records = [json.loads(line) for line in (tmp_path / "run" / "compiled.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records if "moe_refused" in r] == [0]
    assert "not expert indices" in records[0]["moe_refused"][check.REFUSED]
    assert all(sum(r["moe"][check.COUNTED]) == 256 and check.REFUSED not in r["moe"] for r in records)


@pytest.mark.parametrize("control, failing", [
    ("recompile", "recompiled at step"),
    ("graph-break", "no graph break"),
    ("readable", f"{check.REFUSED} refused by name"),
])
def test_each_control_fails_the_check_that_sees_it(tmp_path: Path, control: str, failing: str) -> None:
    code, verdict = _run(tmp_path, "--control", control)
    assert code == check.EXIT_FAIL and verdict["status"] == "FAIL", verdict["lines"]
    assert any(line.startswith(f"FAIL: {failing}") for line in verdict["lines"]), verdict["lines"]


def test_a_compiled_run_that_raises_is_a_fail_line_and_a_verdict_not_a_traceback(tmp_path: Path, monkeypatch) -> None:
    """A fault of the compiler (Inductor's C++ or Triton build, say) or of the capture inside the compiled model is
    judged like any other: a FAIL naming the step and the error, and `verdict.json` written."""

    def broken(model, **_options):  # noqa: ANN001, ANN202
        def call(*_args):  # noqa: ANN002, ANN202
            raise RuntimeError("planted: the compiled model raised")
        return call

    monkeypatch.setattr(check.torch, "compile", broken)
    code, verdict = _run(tmp_path)
    assert code == check.EXIT_FAIL, verdict["lines"]
    assert verdict["lines"][1] == ("FAIL: the compiled run trained every step without raising (raised at step 0: "
                                   "RuntimeError: planted: the compiled model raised)")
    assert verdict["raised"]["eager"] is None and verdict["raised"]["compiled"]["step"] == 0


def test_too_few_steps_to_reach_past_two_flushes_is_refused_before_anything_runs(tmp_path: Path) -> None:
    out = tmp_path / "short"
    assert check.main(["--cpu", "--out", str(out), "--steps", "6", "--every", "4"]) == check.EXIT_USAGE
    assert not out.exists()
