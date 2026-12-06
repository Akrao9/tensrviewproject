"""The checkpoint cases over records (`fixtures/checkpoint/cases.json`), through `build_evidence`.

Lane AC1 built `CHECKPOINT_TENSOR_CONTRACT.md` (TrainCheck B14) in the SDK and the Python detectors and lane
AC2 built section 4 in the server, each against the case file alone. Until the Rust detectors were retired this
file ran every case over records, and the records no case states, through both engines (hence its name), and
held them to the case and to each other. What stays here is what the Python detectors give on each case, as
they gave it on Nov 30, 2026 (beyond the case's own expectations, the replaced test asserted only that both
engines gave the same). The case's findings and block are held by
test_checkpoint_tensors.py::test_a_records_case_is_what_the_python_detectors_say, and the records no case
states, with the order of the findings, by test_checkpoint_records_no_case_states.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import evidence as ev

_CASES = json.loads((Path(__file__).parent / "fixtures" / "checkpoint" / "cases.json").read_text())["cases"]
_RECORDS = [(name, body) for name, body in _CASES.items() if body["group"] == "records"]
# The kinds every case over records reads `checked`; every other kind reads `not_configured`.
_CHECKED = ["grad_spike", "non_finite", "repeated_steps", "resume_incomplete", "resume_lr_change"]


def _findings(evidence):
    found = [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    return found[0]["changes"][0]["findings"] if found else None


def test_the_cases_over_records_are_all_here():
    assert len(_RECORDS) == 22


@pytest.mark.parametrize("name,body", _RECORDS, ids=[n for n, _ in _RECORDS])
def test_a_checkpoint_case_gives_its_verdict_and_what_the_case_says(name, body):
    records = [{"schema_version": 1, "run_id": "case", **record} for record in body["records"]]
    built = ev.build_evidence(records, detectors="python")
    expected = body["expected"]
    assert _findings(built) == (expected["findings"] if expected["fires"] else None)
    assert built.get("checkpoint_tensors") == expected["checkpoint_tensors"]
    # A finding is an observation: the run stays healthy whether or not the resume is reported.
    assert [(i["kind"], i["step"]) for i in built["incidents"]] == ([("resume_incomplete", 10)] if expected["fires"] else [])
    values = {kind: check["value"] for kind, check in built["kind_checks"].items()}
    if "not_checked" in expected:
        # A comparison that could not be made (lane H1, round 4): listed, and the run reads degraded.
        assert [n["check"] for n in built["not_checked"]] == expected["not_checked"]
        assert built["run_state"]["state"] == "degraded" and values["resume_incomplete"] == "unavailable"
        return
    assert built["run_state"]["state"] == "healthy" and "not_checked" not in built
    assert sorted(kind for kind, value in values.items() if value == "checked") == _CHECKED
    assert set(values.values()) == {"checked", "not_configured"}
