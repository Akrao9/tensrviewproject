"""A rank the status marks `attempt_without_steps` (started again, nothing stored yet), read by one rank's
readers: the run state, the single-rank watcher, the detectors over the earlier attempt's records.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import tensorquill
from tensorquill import evidence as ev


# --------------------------------------------------------------------------------------------------
# Lane V3 (wave V): the evidence core's open rows, each held by a test that failed before its fix.
#
# - L6: Python's readers did not look at the status's `attempt_without_steps`.
#
# Most tests need neither `pyarrow` nor the server binary; those that run the Rust detectors are
# skipped without them.
# --------------------------------------------------------------------------------------------------


try:
    import pyarrow  # noqa: F401

    HAVE_ARROW = True
except ImportError:
    HAVE_ARROW = False


def moe_records(steps: int = 120) -> list[dict]:
    """One router that collapses at step 60: `moe_imbalance` and `starved_experts` at the defaults."""
    out = []
    for s in range(steps):
        counts = [30, 30, 30, 30] if s < 60 else [118, 1, 1, 0]
        out.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
                    "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "moe": {"router": counts},
                    "moe_top_k": {"router": 1}})
    return out


# --- L6: a rank whose new attempt has stored nothing is not judged by its earlier attempt -----------

RUN = "l6run"


def _report(rank: int, attempt: int, last: int) -> dict:
    return {
        "schema_version": 1, "source": "tensorquill-server", "run_id": RUN, "rank": rank, "attempt": attempt,
        "last_step": last, "steps": last + 1, "incidents": [], "checked": list(ev.SERVER_KINDS),
        "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN},
    }


def _status(ranks: list[dict]) -> dict:
    return {
        "schema_version": 1, "run_id": RUN, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": len(ranks), "missing_ranks": [], "incidents": [],
        "ranks": [{"phase": "train", "state": "active", "severity": None, "stream": "open", **r} for r in ranks],
        "pauses": {}, "recommended_silent_seconds": None,
    }


def _store(tmp_path: Path, entries: list[dict]) -> Path:
    """A run folder with one attempt-1 part and a current report per rank, and `entries` as the status."""
    run = tmp_path / "store" / "runs" / RUN
    for entry in entries:
        folder = run / f"rank={entry['rank']}" / "attempt=1"
        folder.mkdir(parents=True)
        (folder / "part-00000000-00000009.parquet").write_bytes(b"")
        (folder.parent / "incidents.json").write_text(json.dumps(_report(entry["rank"], 1, 9)))
    (run / "watchdog.json").write_text(json.dumps(_status(entries)))
    return run


STARTED_AGAIN = {"attempt": 2, "last_step": 9, "attempt_without_steps": True}


def test_l6_run_state_reads_a_rank_started_again_with_nothing_stored_as_unknown():
    status = _status([{"rank": 0, **STARTED_AGAIN}])
    found = ev.run_state(incidents=[], steps_judged=True, status=status, judged_ranks=[0], judged_attempts={0: 1})
    assert found["state"] == "unknown" and found["reasons"][0]["ranks"] == [0]
    # Judged at the attempt the status shows, the same rank is current.
    status = _status([{"rank": 0, "attempt": 1, "last_step": 9}])
    found = ev.run_state(incidents=[], steps_judged=True, status=status, judged_ranks=[0], judged_attempts={0: 1})
    assert found["state"] == "healthy"
    # Another attempt than the one judged, with steps stored, is not current either.
    status = _status([{"rank": 0, "attempt": 3, "last_step": 12}])
    found = ev.run_state(incidents=[], steps_judged=True, status=status, judged_ranks=[0], judged_attempts={0: 1})
    assert found["state"] == "unknown"
    # A status that names no attempt (a server older than attempts) is not compared.
    status = _status([{"rank": 0, "last_step": 9}])
    found = ev.run_state(incidents=[], steps_judged=True, status=status, judged_ranks=[0], judged_attempts={0: 1})
    assert found["state"] == "healthy"


def test_l6_the_single_rank_watcher_on_a_current_report(tmp_path):
    run = _store(tmp_path, [{"rank": 0, **STARTED_AGAIN}])
    out = tmp_path / "out.json"
    ev.watch(run / "rank=0", out, interval=0.0, polls=1)
    evidence = json.loads(out.read_text())
    assert evidence["detection"]["state"] == "current"
    assert evidence["run_state"]["state"] == "unknown"
    assert "ranks_unknown" in [r["code"] for r in evidence["run_state"]["reasons"]]


def test_l6_the_all_ranks_view(tmp_path):
    run = _store(tmp_path, [{"rank": 0, "attempt": 1, "last_step": 9}, {"rank": 1, **STARTED_AGAIN}])
    out = tmp_path / "all.json"
    ev.watch(run, out, interval=0.0, polls=1, rank="all")
    evidence = json.loads(out.read_text())
    assert evidence["run_state"]["state"] == "unknown"
    unknown = [r for r in evidence["run_state"]["reasons"] if r["code"] == "ranks_unknown"]
    assert unknown and unknown[0]["ranks"] == [1]


def test_l6_detectors_run_here_over_the_earlier_attempts_records(tmp_path):
    status = _status([{"rank": 0, **STARTED_AGAIN}])
    records = [{**r, "rank": 0} for r in moe_records(10)]  # attempt 1, steps 0..9
    evidence = tensorquill.build_evidence(records, watchdog=status, detectors="python")
    assert evidence["run_state"]["state"] == "unknown"


def test_l6_the_flag_changing_is_news_to_a_watcher():
    before = _status([{"rank": 0, "attempt": 1, "last_step": 9}])
    after = _status([{"rank": 0, **STARTED_AGAIN}])
    assert ev._status_stamp(before, None) != ev._status_stamp(after, None)
