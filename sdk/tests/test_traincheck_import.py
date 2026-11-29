"""The TrainCheck import (DET-19): invariants whose names share a long prefix stay two, and the first step
is the earliest genuine one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill.invariants import LABEL, read_traincheck, traincheck_incident


# --- E8 / DET-19: the TrainCheck import -------------------------------------------------------


def _summary(path: Path, document: dict) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _violation(name: str, first: object = None, **extra) -> dict:
    return {"display_name": name, "relation_type": "Consistent", "first_step": first, "last_step": first,
            "occurrences": 1, **extra}


def test_det19_two_invariants_whose_names_share_their_first_200_characters_are_two(tmp_path):
    shared = "x" * LABEL
    found = read_traincheck(_summary(tmp_path / "violations_summary.json", {
        "first_violation_step": 4, "distinct_invariants_violated": 2,
        "violations": [_violation(shared + "A", 4), _violation(shared + "B", 5)],
    }))
    assert found["distinct_invariants_violated"] == 2  # main: 1
    # The labels shown are still cut to LABEL characters.
    assert all(len(v["display_name"]) <= LABEL for v in found["violations"])


def test_det19_the_first_step_is_the_earliest_genuine_one_when_the_summary_gives_none(tmp_path):
    found = read_traincheck(_summary(tmp_path / "violations_summary.json", {
        "first_violation_step": None, "distinct_invariants_violated": 2,
        "violations": [_violation("a", 3), _violation("b", 2)],
    }))
    assert found["first_violation_step"] == 2
    assert traincheck_incident(found, step=80)["step"] == 2  # main: 80, the fallback


def test_det19_the_earliest_step_of_several_summaries_and_their_entries(tmp_path):
    folder = tmp_path / "check_results"
    for sub, first, entries in (("a", 9, [_violation("a", 9)]), ("b", None, [_violation("b", 6)])):
        (folder / sub).mkdir(parents=True)
        _summary(folder / sub / "violations_summary.json",
                 {"first_violation_step": first, "distinct_invariants_violated": 1, "violations": entries})
    assert read_traincheck(folder)["first_violation_step"] == 6


@pytest.mark.parametrize("field", ["first_violation_step", "distinct_invariants_violated"])
def test_det19_a_boolean_is_not_taken_for_a_number(tmp_path, field):
    document = {"first_violation_step": 4, "distinct_invariants_violated": 1, "violations": [_violation("a", 4)]}
    document[field] = True
    with pytest.raises(ValueError, match="not a TrainCheck violations summary"):
        read_traincheck(_summary(tmp_path / "violations_summary.json", document))


def test_det19_an_entrys_step_that_is_not_a_number_is_no_step(tmp_path):
    found = read_traincheck(_summary(tmp_path / "violations_summary.json", {
        "first_violation_step": None, "distinct_invariants_violated": 2,
        "violations": [_violation("a", True), _violation("b", "7")],
    }))
    assert found["first_violation_step"] is None
    assert [v["first_step"] for v in found["violations"]] == [None, None]
    assert traincheck_incident(found, step=80)["step"] == 80  # no genuine step: the fallback, as documented
