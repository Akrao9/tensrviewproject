"""Both engines, through `build_evidence`, on every behaviour case that gives records
(`fixtures/behaviour/cases.json`).
"""

from __future__ import annotations

from tensorquill import evidence as ev


# --------------------------------------------------------------------------------------------------
# Where the lanes of wave AB meet, on the tree that holds all of them: the two engines on the
# behaviour cases, which lanes AB1 and AB2 each built from the case file alone.
# --------------------------------------------------------------------------------------------------


# --- The two engines on the behaviour cases -------------------------------------------------------------
#
# Lane AB1 built `STEP_AND_EVIDENCE_CONTRACT.md` in the Python detectors and lane AB2 in the server, each
# against the cases alone. On the first merged tree they parted on nine cases, all with a skip only the
# caller reported: the server counted such a row as input to `loss_scale_trouble` (so the kind read
# `checked`) and the Python reader did not (`not_configured`). Neither lane's tests compare the two.

import json
import math
from pathlib import Path

import pytest

from tensorquill import server_detect

_CASES = json.loads((Path(__file__).parent / "fixtures" / "behaviour" / "cases.json").read_text())["cases"]


def _case_records(body):
    records = body.get("records") if body["status"] == "pin" else (body.get("given") or {}).get("records")
    return records if isinstance(records, list) else None


_OVER_RECORDS = [(name, _case_records(body)) for name, body in _CASES.items() if _case_records(body) is not None]


def _numbers(value):
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    return float(value) if value in ("nan", "inf", "-inf") else value


def _comparable(value):
    """NaN is not equal to itself: written as a word, so two reports that hold one compare equal."""
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, dict):
        return {k: _comparable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_comparable(v) for v in value]
    return value


def test_the_cases_over_records_are_all_here():
    assert len(_OVER_RECORDS) == 30


@pytest.mark.parametrize("name,records", _OVER_RECORDS, ids=[n for n, _ in _OVER_RECORDS])
def test_both_engines_say_the_same_of_a_behaviour_case(name, records):
    try:
        server_detect.rust_ready()
    except RuntimeError as error:
        pytest.skip(str(error))
    records = [{"schema_version": 1, "run_id": "case", "rank": 0, "attempt": 1, **r} for r in _numbers(records)]
    python = ev.build_evidence(records, detectors="python")
    rust = ev.build_evidence(records, detectors="rust")
    for key in ("incidents", "not_checked", "skipped_updates", "kind_checks", "run_state"):
        assert _comparable(python.get(key)) == _comparable(rust.get(key)), key
