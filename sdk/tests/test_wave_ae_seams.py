"""Seams of wave AE: what no lane could run in its own tree.

1. `build_evidence` on every case of sections 1, 2 and 4 of `WAVE_AE_CONTRACT.md`: the Python
   detectors (lane AE6), built from the cases alone, give each case's `expected`.
2. A record as the capture writes it (lane AE5): `clip_calls` and `step_skipped_part` travel in
   `extra_json` and come back as written, which is how a reader of the store reads them.
3. The late-row counts (section 6): a real server's status (lane AE1) read by the evidence readers
   (lane AE6), on the 60-row part with every fifth row three places late.

Only 3 needs the built server and pyarrow.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill.flight import record_to_row, row_to_record

from _judge_harness import HAS_BINARY
from test_wave_ad_seams import _live, _out_of_order

CASES = json.loads((Path(__file__).parent / "fixtures" / "wave_ae" / "cases.json").read_text())["cases"]
ENGINE_CASES = sorted(name for name, body in CASES.items() if body["section"] in (1, 2, 4))


def _rows(body: dict) -> list[dict]:
    """A case's records as one run's, each with a run ID, a rank and an attempt, as a capture has."""
    return [{"schema_version": 1, "run_id": "seam", "rank": 0, "attempt": 1, **record} for record in body["given"]["records"]]


def _incident(evidence: dict, kind: str) -> dict | None:
    return next((i for i in evidence["incidents"] if i["kind"] == kind), None)


def _answer(body: dict, evidence: dict) -> dict:
    """The case's `expected` keys, read from the evidence."""
    expected, out = body["expected"], {}
    if "update_spike_step" in expected:
        found = _incident(evidence, "update_spike")
        out["update_spike_step"] = None if found is None else found["step"]
    if "clip_groups_entry" in expected:
        entries = [e for e in evidence.get("not_checked", []) if e.get("check") == "clip_groups"]
        want = expected["clip_groups_entry"]
        out["clip_groups_entry"] = None if not entries else ({k: entries[0].get(k) for k in want} if want else entries[0])
    if "update_spike_check" in expected:
        out["update_spike_check"] = evidence["kind_checks"]["update_spike"]["value"]
    if "not_checked_checks" in expected:
        out["not_checked_checks"] = [e.get("check") for e in evidence.get("not_checked", [])]
    if "stalled_weights_step" in expected:
        found = _incident(evidence, "stalled_weights")
        out["stalled_weights_step"] = None if found is None else found["step"]
    if "skipped_updates" in expected:
        out["skipped_updates"] = evidence.get("skipped_updates")
    if "loss_scale_trouble_step" in expected:
        found = _incident(evidence, "loss_scale_trouble")
        out["loss_scale_trouble_step"] = None if found is None else found["step"]
        for key in ("reason", "consecutive_skips"):
            if key in expected:
                out[key] = None if found is None else found[key]
        if "incident_partial_steps" in expected:
            out["incident_partial_steps"] = None if found is None else found.get("partial_steps")
        if found is not None and "counters_at_end" in expected:  # the incident carries the run's counts
            want = expected["counters_at_end"]
            assert found["recorded_steps"] == want["recorded_steps"] and found["skipped_steps"] == want["skipped_steps"]
            assert found.get("partial_steps", 0) == want["partial_steps"]
    return out


@pytest.mark.parametrize("name", ENGINE_CASES)
def test_the_python_detectors_give_a_case_its_expected_evidence(name):
    body = CASES[name]
    options = {"update_window": body["given"]["window"]} if "window" in body["given"] else {}
    python = ev.build_evidence(_rows(body), detectors="python", **options)
    expected = {k: v for k, v in body["expected"].items() if k != "counters_at_end"}
    assert _answer(body, python) == expected, f"{_answer(body, python)} is not {expected}"


def test_the_two_record_keys_travel_as_the_capture_writes_them():
    """`clip_calls` and `step_skipped_part` are no typed column: they go through `extra_json` and come
    back as written, which is how a reader of the store's parts reads them."""
    record = {"schema_version": 1, "run_id": "seam", "rank": 0, "attempt": 1, "step": 3, "step_skipped": True,
              "step_skipped_by": "scaler", "step_skipped_part": {"skipped": 1, "of": 2}, "clip_calls": 2, "clip_grad_norm": 16.0}
    row = record_to_row(record)
    extra = json.loads(row["extra_json"])
    assert extra["clip_calls"] == 2 and extra["step_skipped_part"] == {"skipped": 1, "of": 2}
    back = row_to_record(row)
    assert back["clip_calls"] == 2 and back["step_skipped_part"] == {"skipped": 1, "of": 2}


@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_the_late_row_counts_of_a_real_server_reach_the_evidence_readers(tmp_path):
    """Section 6, joined: the server takes the 60-row part with every fifth row three places late,
    stores 48, and its status says 12 rows not newer and 12 distinct late steps confirmed. The
    evidence built from that rank's report carries both as written, with the page's words."""
    _, stored, folder = _live(tmp_path, _out_of_order())
    assert len(stored) == 48
    status = json.loads((folder.parent / "watchdog.json").read_text())
    entry = next(r for r in status["ranks"] if r["rank"] == 0)
    assert (entry.get("rows_not_newer"), entry.get("late_steps_confirmed")) == (12, 12), entry
    evidence = ev._report_evidence(folder, ev.read_server_report(folder), ev.read_watchdog(folder.parent / "watchdog.json"))
    block = (evidence.get("watchdog") or {}).get("rows_not_newer")
    assert isinstance(block, dict) and (block.get("rows"), block.get("late_steps_confirmed")) == (12, 12), evidence.get("watchdog")
    assert "lower bound" in block["note"] and "not a number of steps lost" in block["note"], block["note"]


@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_a_step_repeated_within_one_attempt_is_said_beside_the_rows_not_newer(tmp_path):
    """A rank writes step 9 twice in one attempt. The server stores the first row only, so the judge never
    sees the repeat and `repeated_steps` reads `checked` with no incident; a replay after a lost
    acknowledgement gives the same count on a healthy run, so the kind is not made `unavailable`: the
    block of rows not newer says what they may hide (until Dec 2, 2026 it did not)."""
    from test_wave_ad_seams import _row

    rows = [_row(step, grad_norm=1.0) for step in range(10)] + [_row(9, grad_norm=1.0)] + [
        _row(step, grad_norm=1.0) for step in range(10, 21)]
    report, stored, folder = _live(tmp_path, rows)
    assert len(stored) == 21 and [i["kind"] for i in report.get("incidents", [])] == []
    status = ev.read_watchdog(folder.parent / "watchdog.json")
    evidence = ev._report_evidence(folder, ev.read_server_report(folder), status)
    assert evidence["kind_checks"]["repeated_steps"]["value"] == "checked"
    block = evidence["watchdog"]["rows_not_newer"]
    assert block["rows"] == 1 and block["repeated_steps_note"] == ev.REPEATS_NOT_SEEN
    assert "repeated_steps" in block["repeated_steps_note"] and "sent again" in block["repeated_steps_note"]
    view = ev.combine_rank_evidence({0: {**evidence, "last_step": 20}}, status=status)
    assert view["watchdog"]["rows_not_newer"]["repeated_steps_note"] == ev.REPEATS_NOT_SEEN
