"""A rank whose capture stopped while training went on, in the all-ranks view: unknown, as the run state counts it.

Since Dec 4, 2026 the run state counts a rank whose status entry holds `capture_stopped` in `ranks_unknown`, as the
server does. The all-ranks view still counted such a rank among the judged ones, so its summary said "every rank's
report from tensorquill-server is current through steps ..." right above the run state's "1 rank without a current
report". The view now reads such a rank as it reads one started again (`earlier_attempt`): not judged, in the
unknown ranks with why, its last report shown apart and never counted as its incidents. None needs `pyarrow` or the
server binary.
"""

from __future__ import annotations

import json

from tensorquill import evidence as ev

from test_evidence_all_ranks_attempt_without_steps import NAN, _per_rank, _status, _store

STOPPED = {"state": "capture_stopped", "capture_stopped": {"reason": "sink_error", "seconds": 2, "step": 7}}


def _stopped_store(tmp_path, state: str = "capture_stopped"):
    return _store(tmp_path, [{"rank": 0, "attempt": 1, "last_step": 9},
                             {"rank": 1, "attempt": 1, "last_step": 9, **STOPPED, "state": state}],
                  incidents={1: [NAN]})


def test_a_capture_stopped_rank_is_not_judged_and_the_summary_never_calls_every_report_current(tmp_path):
    evidence = ev.all_ranks_evidence(_stopped_store(tmp_path))
    assert evidence["judged_ranks"] == [0] and evidence["unknown_ranks"] == [1]
    assert evidence["incident_groups"] == [] and evidence["ranks_by_state"] == {"current": [0], ev.CAPTURE_STOPPED_LOOK: [1]}
    entry = next(e for e in evidence["ranks"] if e["rank"] == 1)
    assert entry["detection"]["judged"] is False and entry["detection"]["reason"] == ev.CAPTURE_STOPPED_WHY
    assert "incidents" not in entry and [i["kind"] for i in entry["last_report"]["incidents"]] == ["non_finite"]
    codes = [r["code"] for r in evidence["run_state"]["reasons"]]
    assert evidence["run_state"]["state"] == "unknown" and codes[:2] == ["ranks_unknown", "capture_stopped"], codes
    summary = ev._all_ranks_summary(evidence)
    assert "is current" not in summary and "1 of 2 ranks are judged" in summary, summary


def test_a_stopped_rank_whose_state_reads_lost_is_not_judged_either(tmp_path):
    """The stop is kept beside a later state (`lost`, `unresponsive`, `reconnecting`): the entry's `capture_stopped`
    decides, not its state, in the run state and in the view."""
    for state in ("lost", "unresponsive", "reconnecting"):
        folder = tmp_path / state
        folder.mkdir()
        evidence = ev.all_ranks_evidence(_stopped_store(folder, state))
        assert evidence["judged_ranks"] == [0] and evidence["unknown_ranks"] == [1], state
        unknown = [r for r in evidence["run_state"]["reasons"] if r["code"] == "ranks_unknown"]
        assert unknown and unknown[0]["ranks"] == [1], (state, evidence["run_state"])
        status = json.loads((_stopped_store(tmp_path / f"{state}-again", state) / "watchdog.json").read_text())
        found = ev.run_state(incidents=[], steps_judged=True, status=status, judged_ranks=[0, 1],
                             judged_attempts={0: 1, 1: 1})
        assert [r["ranks"] for r in found["reasons"] if r["code"] == "ranks_unknown"] == [[1]], (state, found)


def test_the_combined_view_moves_a_capture_stopped_rank_to_the_unknown_ranks():
    status = _status([{"rank": 0, "attempt": 1, "last_step": 9}, {"rank": 1, "attempt": 1, "last_step": 9, **STOPPED}])
    status["incidents"] = []
    combined = ev.combine_rank_evidence({0: _per_rank(0, 1), 1: _per_rank(1, 1, [NAN])}, status=status,
                                        status_expected=True)
    assert combined["judged_ranks"] == [0] and combined["unknown_ranks"] == [1]
    assert combined["incident_groups"] == []
    summary = ev._all_ranks_summary(combined)
    assert "is current" not in summary and "1 of 2 ranks are judged" in summary, summary
