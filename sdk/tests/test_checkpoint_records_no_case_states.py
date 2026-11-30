"""Checkpoint load records that no case of the checkpoint case file states, through the Python detectors.

Lane 4H added this file on Nov 30, 2026. Wave AC settled how records that no case states are read (lane AC2
settled them while building and lane AC1 was given them as rules): a count is an integer from 1 within int64,
names are the strings of a list, a state is "compared" or "unavailable", and keys the block does not carry are
left out. Until now they ran only through `test_both_engines_on_checkpoint_cases.py`, which needs the Rust engine
for every test. Here Python's
reading of each is written out: the tensor findings of the resume (`resume_incomplete`) and the
`checkpoint_tensors` block, as `build_evidence(detectors="python")` gave them on Nov 30, 2026 at commit 9cf4507,
where both engines agreed. The case file's own records keep their Python holder in
`test_checkpoint_tensors.py::test_a_records_case_is_what_the_python_detectors_say`.

Also held: findings from the tensors come after those from the optimizer snapshot (the same claim on other records
is `test_checkpoint_tensors.py::test_the_tensor_findings_come_after_the_optimizer_snapshots_and_the_scalers`),
and RS11 (lane V7): only a `checkpoint` that is an object counts as one. Needs neither pyarrow nor the server.
"""

from __future__ import annotations

import pytest

from tensorquill import evidence as ev


def _findings(built):
    found = [i for i in built["incidents"] if i["kind"] == "resume_incomplete"]
    return found[0]["changes"][0]["findings"] if found else None


def _judged(rows):
    return ev.build_evidence([{"schema_version": 1, "run_id": "case", **row} for row in rows], detectors="python")


# Copied unchanged from test_both_engines_on_checkpoint_cases.py (Nov 30, 2026).
def _resumed(tensors, **first):
    """The cases' own shape: ten steps, then a second attempt resuming at step 10 from a load whose
    manifest carries `tensors`; `first` is added to the resumed attempt's first record."""
    components = {"model": {"tensors": 7, "keys": ["model"]}, "optimizer": {"entries": 7, "param_groups": 1, "step": 10},
                  "rng": {}, "data": {}}
    rows = [{"step": s, "rank": 0, "attempt": 1000, "lr": [1e-3], "grad_norm": 1.0} for s in range(10)]
    rows += [{"step": s, "rank": 0, "attempt": 2000, "lr": [1e-3], "grad_norm": 1.0} for s in range(10, 15)]
    rows[10]["checkpoint"] = {"load": {"components": components, "tensors": tensors}, **first.pop("checkpoint", {})}
    rows[10].update(first)
    return rows


_BASE = {"state": "compared", "entry": "model", "by": "name", "model": 7, "trainable": 7, "checkpoint": 5, "matched": 5}
_TWO = ["lstm.bias_hh_l0", "lstm.weight_hh_l0"]
_ODD = {
    "a_count_that_is_a_float": ({**_BASE, "missing": {"count": 2.0, "names": _TWO}}, None),
    "a_count_that_is_a_boolean": ({**_BASE, "missing": {"count": True, "names": _TWO}}, None),
    "a_count_that_is_a_string": ({**_BASE, "missing": {"count": "2", "names": _TWO}}, None),
    "a_count_below_one": ({**_BASE, "missing": {"count": -1, "names": _TWO}}, None),
    "a_count_the_server_cannot_hold": ({**_BASE, "missing": {"count": 2**63, "names": _TWO}}, None),
    "the_largest_count_read": ({**_BASE, "missing": {"count": 2**63 - 1, "names": _TWO}},
                               [{"component": "model", "finding": "missing_tensors", "count": 2**63 - 1, "tensors": _TWO}]),
    "a_list_that_is_not_an_object": ({**_BASE, "missing": _TWO}, None),
    "names_that_are_not_a_list": ({**_BASE, "missing": {"count": 2, "names": "lstm.bias_hh_l0"}},
                                  [{"component": "model", "finding": "missing_tensors", "count": 2, "tensors": []}]),
    "names_with_things_that_are_not_strings": ({**_BASE, "missing": {"count": 3, "names": ["a", 7, None, "b"]}},
                                               [{"component": "model", "finding": "missing_tensors", "count": 3, "tensors": ["a", "b"]}]),
    "scalar_keys_of_other_types": ({"state": "compared", "entry": None, "by": 3, "model": "seven", "trainable": None,
                                    "checkpoint": 5.5, "matched": [1]}, None),
    "an_unavailable_record_with_lists": ({"state": "unavailable", "why": "ambiguous", "missing": {"count": 2, "names": _TWO},
                                          "unexpected": {"count": 1, "names": ["x"]}}, None),
    "a_state_that_is_neither_word": ({**_BASE, "state": "partly", "missing": {"count": 2, "names": _TWO}}, None),
    "no_state": ({"missing": {"count": 2, "names": _TWO}}, None),
    "keys_the_block_does_not_carry": ({**_BASE, "tied": {"count": 1, "names": ["t"]}, "prefix": {"side": "model", "removed": "net."},
                                       "closest": {"entry": "x"}, "candidates": ["a", "b"],
                                       "shape_differs": {"count": 1, "names": ["head.weight"], "shapes": {"head.weight": {}}}},
                                      [{"component": "model", "finding": "shape_differs", "count": 1, "tensors": ["head.weight"]}]),
}


# The entry of the `checkpoint_tensors` block each gives: the identity and the scalar keys always, then what was read.
_ENTRY = {"step": 10, "rank": 0, "attempt": 2000, "state": "compared", "entry": "model", "by": "name", "model": 7,
          "trainable": 7, "checkpoint": 5, "matched": 5}
_BLOCK = {
    "a_count_that_is_a_float": _ENTRY,
    "a_count_that_is_a_boolean": _ENTRY,
    "a_count_that_is_a_string": _ENTRY,
    "a_count_below_one": _ENTRY,
    "a_count_the_server_cannot_hold": _ENTRY,
    "the_largest_count_read": {**_ENTRY, "missing": {"count": 2**63 - 1, "names": _TWO}},
    "a_list_that_is_not_an_object": _ENTRY,
    "names_that_are_not_a_list": {**_ENTRY, "missing": {"count": 2, "names": []}},
    "names_with_things_that_are_not_strings": {**_ENTRY, "missing": {"count": 3, "names": ["a", "b"]}},
    "scalar_keys_of_other_types": {"step": 10, "rank": 0, "attempt": 2000, "state": "compared", "entry": None, "by": 3,
                                   "model": "seven", "trainable": None, "checkpoint": 5.5, "matched": [1]},
    "an_unavailable_record_with_lists": {"step": 10, "rank": 0, "attempt": 2000, "state": "unavailable",
                                         "why": "ambiguous", "missing": {"count": 2, "names": _TWO},
                                         "unexpected": {"count": 1, "names": ["x"]}},
    "a_state_that_is_neither_word": None,
    "no_state": None,
    "keys_the_block_does_not_carry": {**_ENTRY, "shape_differs": {"count": 1, "names": ["head.weight"]}},
}


def test_every_odd_record_has_its_block():
    assert list(_BLOCK) == list(_ODD)


@pytest.mark.parametrize("name", list(_ODD))
def test_a_record_no_case_states_is_read_as_section_4_settles(name):
    tensors, findings = _ODD[name]
    built = _judged(_resumed(tensors))
    assert _findings(built) == findings
    block = built.get("checkpoint_tensors")
    assert block == (None if _BLOCK[name] is None else {"resumes": 1, "entries": [_BLOCK[name]]})
    # A finding is an observation: the run stays healthy, and the kind was checked either way.
    assert built["run_state"]["state"] == "healthy" and "not_checked" not in built
    assert [(i["kind"], i["step"]) for i in built["incidents"]] == ([("resume_incomplete", 10)] if findings else [])
    assert built["kind_checks"]["resume_incomplete"]["value"] == "checked"


def test_tensor_findings_come_after_the_optimizer_snapshot():
    tensors = {**_BASE, "missing": {"count": 2, "names": _TWO}}
    rows = _resumed(tensors, checkpoint={"optimizer": {"entries_before": 0, "entries_after": 7, "step_after": 11}})
    assert [f["finding"] for f in _findings(_judged(rows))] == ["empty", "missing_tensors"]


def test_rs11_only_a_checkpoint_object_counts():
    rows = [{"attempt": 1, "rank": 0, "step": s, "ts": float(s)} for s in range(5)]
    for row, value in zip(rows, ({}, "{ broken", [1], None)):
        row["checkpoint"] = value
    assert _judged(rows)["kind_checks"]["resume_incomplete"]["records"] == 1
