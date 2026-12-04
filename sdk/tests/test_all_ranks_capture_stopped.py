"""A rank whose capture stopped while training went on, in the all-ranks view: judged up to the stop, unknown since.

Since Dec 4, 2026 the run state counts a rank whose status entry holds `capture_stopped` in `ranks_unknown`, as the
server does. The all-ranks view first kept counting such a rank as current, so its summary said "every rank's report
from tensorquill-server is current through steps ..." right above "1 rank without a current report"; then it read
the rank as not judged at all, which dropped an incident judged on the steps the rank had stored (a NaN at step 5,
before the stop at step 7), and the run read unknown instead of unhealthy. An incident judged from stored records is
real whatever happened to the capture after. The view now counts such a rank's incidents on its stored steps as any
rank's, so the run is unhealthy where the server's run state is (an unhealthy reason wins over an unknown one, in
both), and the rank is unknown from the stop on: in `unknown_ranks`, not in `judged_ranks`, never clean and never
called current, named in `capture_stopped_ranks` with its stop (`evidence.capture_stopped_in`; every reader is held
to it in test_capture_stopped_every_reader.py). None needs `pyarrow` or the server binary.
"""

from __future__ import annotations

import json

from tensorquill import evidence as ev

from test_evidence_all_ranks_attempt_without_steps import NAN, _per_rank, _status, _store

STOPPED = {"state": "capture_stopped", "capture_stopped": {"reason": "sink_error", "seconds": 2, "step": 7}}


def _stopped_store(tmp_path, state: str = "capture_stopped", incidents: bool = True):
    return _store(tmp_path, [{"rank": 0, "attempt": 1, "last_step": 9},
                             {"rank": 1, "attempt": 1, "last_step": 9, **STOPPED, "state": state}],
                  incidents={1: [NAN]} if incidents else None)


def _codes(evidence: dict) -> list[str]:
    return [r["code"] for r in evidence["run_state"]["reasons"]]


def test_a_stopped_rank_s_incident_is_kept_and_the_run_is_unhealthy(tmp_path):
    evidence = ev.all_ranks_evidence(_stopped_store(tmp_path))
    assert evidence["judged_ranks"] == [0] and evidence["unknown_ranks"] == [1]
    assert evidence["capture_stopped_ranks"] == [1] and evidence["clean_ranks"] == [0]
    assert evidence["capture_stopped"] == {"1": {"reason": "sink_error", "step": 7}}
    assert [(g["kind"], g["step"], g["ranks"]) for g in evidence["incident_groups"]] == [("non_finite", 5, [1])]
    assert evidence["ranks_with_incidents"] == [1]
    assert evidence["ranks_by_state"] == {"current": [0], ev.CAPTURE_STOPPED_LOOK: [1]}
    entry = next(e for e in evidence["ranks"] if e["rank"] == 1)
    assert entry["detection"]["judged"] is False and entry["detection"]["state"] == ev.CAPTURE_STOPPED_LOOK
    assert entry["detection"]["capture_stopped"] == {"reason": "sink_error", "step": 7}
    assert entry["detection"]["reason"] == ev.capture_stopped_words({1: {"reason": "sink_error", "step": 7}})
    assert [i["kind"] for i in entry["incidents"]] == ["non_finite"]
    # As the server's run state for the same store: the incident, then the rank without a current report and the stop.
    assert evidence["run_state"]["state"] == "unhealthy"
    assert _codes(evidence)[:3] == ["incidents", "ranks_unknown", "capture_stopped"], _codes(evidence)
    summary = ev._all_ranks_summary(evidence)
    assert "is current" not in summary and "1 of 2 ranks are judged" in summary, summary
    assert "rank 1's capture stopped while training went on (sink_error, after committing step 7)" in summary, summary
    assert "rank 1 only: NaN or Inf at step 5" in summary, summary


def test_a_stopped_rank_with_no_incident_is_not_called_clean_and_the_run_is_unknown(tmp_path):
    evidence = ev.all_ranks_evidence(_stopped_store(tmp_path, incidents=False))
    assert evidence["clean_ranks"] == [0] and evidence["capture_stopped_ranks"] == [1]
    assert evidence["run_state"]["state"] == "unknown" and _codes(evidence)[:2] == ["ranks_unknown", "capture_stopped"]
    summary = ev._all_ranks_summary(evidence)
    assert "is current" not in summary and "No incidents" not in summary.split("\n")[0], summary


def test_a_stopped_rank_whose_state_reads_lost_is_named_and_counted_either_way(tmp_path):
    """The stop is kept beside a later state (`lost`, `unresponsive`, `reconnecting`): the entry's `capture_stopped`
    decides, not its state, in the run state and in the view."""
    for state in ("lost", "unresponsive", "reconnecting"):
        folder = tmp_path / state
        folder.mkdir()
        evidence = ev.all_ranks_evidence(_stopped_store(folder, state))
        assert evidence["capture_stopped_ranks"] == [1] and evidence["run_state"]["state"] == "unhealthy", state
        unknown = [r for r in evidence["run_state"]["reasons"] if r["code"] == "ranks_unknown"]
        assert unknown and unknown[0]["ranks"] == [1], (state, evidence["run_state"])
        status = json.loads((_stopped_store(tmp_path / f"{state}-again", state) / "watchdog.json").read_text())
        found = ev.run_state(incidents=[], steps_judged=True, status=status, judged_ranks=[0, 1],
                             judged_attempts={0: 1, 1: 1})
        assert [r["ranks"] for r in found["reasons"] if r["code"] == "ranks_unknown"] == [[1]], (state, found)


def test_the_combined_view_keeps_a_stopped_rank_s_incident_and_names_the_rank():
    status = _status([{"rank": 0, "attempt": 1, "last_step": 9}, {"rank": 1, "attempt": 1, "last_step": 9, **STOPPED}])
    status["incidents"] = []
    combined = ev.combine_rank_evidence({0: _per_rank(0, 1), 1: _per_rank(1, 1, [NAN])}, status=status,
                                        status_expected=True)
    assert combined["judged_ranks"] == [0] and combined["unknown_ranks"] == [1]
    assert combined["capture_stopped_ranks"] == [1] and combined["capture_stopped"] == {"1": {"reason": "sink_error", "step": 7}}
    assert [(g["kind"], g["ranks"]) for g in combined["incident_groups"]] == [("non_finite", [1])]
    assert combined["run_state"]["state"] == "unhealthy" and _codes(combined)[:3] == [
        "incidents", "ranks_unknown", "capture_stopped"]
    summary = ev._all_ranks_summary(combined)
    assert "is current" not in summary and "1 of 2 ranks are judged" in summary, summary
