"""Detector inputs at their edges: a stopped rank's beats, the probe's count of overflowing head positions,
a duplicate batch beside a stuck collective, the median of two weight trends, and memory that grows at
one repeated step.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence as ev


# --------------------------------------------------------------------------------------------------
# Lane X3 (wave X): the evidence core's open parts, each held by a test that failed before its fix.
#
# - C03, the Python side: what a rank whose capture stopped raises is pinned as the author decided
#   (Nov 19, 2026): reading `unresponsive` or `lost`, the same stall as any rank; with fresh beats, none.
# - C22, the evidence half: the probe's count of head positions whose sums overflow was not in the
#   evidence.
#
# None needs `pyarrow` or the server binary.
# --------------------------------------------------------------------------------------------------


# --- C03, the Python side: what a rank whose capture stopped raises (the author's decision) -------
#
# Decided Nov 19, 2026 ("yes keep raising"): a rank whose capture stopped still sends heartbeats,
# so one that then reads `unresponsive` or `lost` (contract 3: "as for any rank") raises the same
# progress incident as any other rank, as the server's `progress_incidents` does. With fresh beats
# it reads `capture_stopped` and raises none.

STOPPED = {"capture_stopped": {"reason": "sink_error", "seconds": 3.0}}
STALLS = ("job_stalled", "rank_silent")


def _entry(rank: int, state: str, **extra) -> dict:
    severity = "critical" if state in ("silent", "lost", "unresponsive") else None
    return {"rank": rank, "state": state, "attempt": 1, "last_step": 40 + rank, "severity": severity, **extra}


def _stalls(incidents: list[dict]) -> list[dict]:
    return [i for i in incidents if i.get("kind") in STALLS]


def _shape(incident: dict) -> tuple:
    """What a stall says, without the status entries' own keys (the stop itself among them)."""
    return (incident["kind"], incident["assessment"], incident["severity"], incident.get("lost_ranks"),
            [r["rank"] for r in incident["ranks"]], [r["rank"] for r in incident.get("other_ranks", ())])


@pytest.mark.parametrize("state", ["unresponsive", "lost"])
@pytest.mark.parametrize("summary, others", [("stalled", []), ("degraded", ["active"]), ("stalled", ["silent"])],
                         ids=["alone", "beside-an-active-rank", "beside-a-silent-rank"])
def test_c03_a_stopped_rank_whose_beats_stop_raises_what_any_rank_raises(state, summary, others):
    def status(stopped: bool) -> dict:
        ranks = [_entry(0, state, **(STOPPED if stopped else {}))]
        ranks += [_entry(n, other) for n, other in enumerate(others, 1)]
        return {"summary": summary, "world_size": len(ranks), "missing_ranks": [], "ranks": ranks}

    with_stop, without = _stalls(ev.detect_watchdog_incidents(status(True))), _stalls(ev.detect_watchdog_incidents(status(False)))
    assert with_stop and [_shape(i) for i in with_stop] == [_shape(i) for i in without]
    assert 0 in [r["rank"] for r in with_stop[0]["ranks"]]
    # The run state still names the stop, with its reason.
    judged = ev.run_state(incidents=with_stop, steps_judged=True, status=status(True))
    assert "capture_stopped" in [r["code"] for r in judged["reasons"]]


@pytest.mark.parametrize("summary, others", [("capture_stopped", []), ("degraded", ["active"])],
                         ids=["alone", "beside-an-active-rank"])
def test_c03_a_stopped_rank_with_fresh_beats_raises_no_stall(summary, others):
    ranks = [_entry(0, "capture_stopped", **STOPPED)] + [_entry(n, other) for n, other in enumerate(others, 1)]
    status = {"summary": summary, "world_size": len(ranks), "missing_ranks": [], "ranks": ranks}
    assert _stalls(ev.detect_watchdog_incidents(status)) == []


# --- C22, the evidence half: the probe's overflow count is in the evidence -----------------------


def _head(**numbers) -> dict:
    return {"module": "lm_head", "positions": 8, "nonfinite_positions": 0, "vocab": 32, "calls": 1,
            "input_dtype": "float32", "weight_dtype": "float32", **numbers}


READ = {"norm": 4.0, "mean": 0.1, "log_z": 3.0, "gap": 0.01, "gap_relative": 0.002}


def _probed(heads: list[dict]) -> list[dict]:
    return [{"run_id": "p", "step": step, "probe": {"head": head}} for step, head in enumerate(heads)]


def test_c22_the_overflow_count_is_in_the_head_trends():
    heads = [_head(**READ), _head(**READ, overflow_positions=2), _head(**READ),
             _head(overflow_positions=8, positions=0, not_read="every position's FP32 logits are finite but too large:"
                                                                " their sums overflow"),
             _head(**READ, overflow_positions=1)]
    trends = ev.head_logit_trends(_probed(heads))
    assert trends["overflow_positions"] == {"probes": 3, "positions": 11, "most": 8, "first_step": 1, "latest_step": 4}
    assert trends["read"] == 4 and trends["not_read"]["probes"] == 1
    # And so in the evidence a reader opens.
    evidence = tensorquill.build_evidence(_probed(heads), detectors="python")
    assert evidence["head_trends"]["overflow_positions"]["positions"] == 11


def test_c22_without_an_overflow_the_key_is_absent():
    trends = ev.head_logit_trends(_probed([_head(**READ), _head(**READ, overflow_positions=0)]))
    assert "overflow_positions" not in trends


@pytest.mark.parametrize("count", [True, 2.5, "3", None, -1])
def test_c22_a_count_that_is_not_a_whole_number_of_positions_is_not_counted(count):
    trends = ev.head_logit_trends(_probed([_head(**READ, overflow_positions=count)]))
    assert "overflow_positions" not in trends


def test_c22_the_count_survives_a_stored_part(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from tensorquill import flight

    # The rows the sender sends and the server stores, written as a part and read back as a reader does.
    records = [{**r, "rank": 0} for r in _probed([_head(**READ, overflow_positions=3), _head(**READ)])]
    part = tmp_path / "part.parquet"
    pq.write_table(pa.Table.from_batches([flight.records_to_batch(records)]), part)
    back = ev._read_part(part)
    assert back[0]["probe"]["head"]["overflow_positions"] == 3
    assert ev.head_logit_trends(back)["overflow_positions"]["positions"] == 3


# --------------------------------------------------------------------------------------------------
# Lane U7 (Nov 19, 2026): the readers of `evidence.py`, `evidence_system.py`, `mcp_server.py`
# and `trigger.py` where the audit of the code found no report, a wrong report, or a report an
# agent cannot parse. Each test failed on `main` at 1767a4a and passes with the lane's fix.
#
# None needs the server binary. Nothing here sends to a webhook or starts any command but a shell
# `printf` into a file in the test's own temporary folder.
# --------------------------------------------------------------------------------------------------


# --- 1. A duplicate-batch incident beside a stuck collective ------------------------------------


def _flight_recorder_hang(directory: Path) -> Path:
    """The two-rank dump of `test_collectives.py`: rank 1 never entered all_reduce #2."""

    def entry(record_id, seq, state="completed"):
        return {"profiling_name": "nccl:all_reduce", "state": state, "process_group": ("0", "default_pg"),
                "input_sizes": [[4]], "output_sizes": [[4]], "input_dtypes": "float32", "output_dtypes": "float32",
                "collective_seq_id": str(seq), "p2p_seq_id": "0", "time_created_ns": 0, "frames": [],
                "record_id": record_id, "is_p2p": False}

    directory.mkdir()
    for rank, entries in ((0, [entry(0, 1), entry(1, 2, "started")]), (1, [entry(0, 1)])):
        (directory / f"nccl_trace_rank_{rank}").write_bytes(pickle.dumps({
            "entries": entries, "version": "2.8", "pg_config": {"0": {"name": "0", "desc": "default_pg", "ranks": "[0, 1]"}}}))
    return directory


def test_a_duplicate_batch_finding_beside_a_stuck_collective_leaves_both_in_the_report(tmp_path):
    pytest.importorskip("torch.distributed.flight_recorder.components.builder")  # PyTorch 2.10 or later
    dumps = _flight_recorder_hang(tmp_path / "fr")
    now = time.time()
    records = [{"run_id": "r", "step": s, "grad_norm": 1.0, "ts": now - 100 + s} for s in range(5)]
    duplicates = {"step": 3, "ranks": [0, 1], "duplicated_steps": 3, "ranks_compared": [0, 1]}
    silent = {"rank": 0, "attempt": 1, "last_step": 4, "seconds_since_progress": 900.0, "stream": "open",
              "state": "silent", "phase": "train", "heartbeat_age_seconds": 2.0, "severity": "critical"}
    status = {"schema_version": 1, "run_id": "r", "written_at_ms": 1_000, "silent_floor_seconds": 300.0,
              "summary": "stalled", "ranks": [silent], "missing_ranks": [], "duplicate_batches": duplicates}
    evidence = tensorquill.build_evidence(records, watchdog=status, flight_recorder=dumps)  # KeyError on main
    kinds = {incident["kind"]: incident for incident in evidence["incidents"]}
    assert {"duplicate_batches", "collective_hang", "job_stalled"} <= set(kinds)
    # Only the stall is corroborated by the stuck collective; the duplicate batches are as reported.
    assert kinds["job_stalled"]["assessment"] == "confirmed_hang"
    assert kinds["job_stalled"]["corroborated_by"] == "collective_hang"
    assert "assessment" not in kinds["duplicate_batches"] and "corroborated_by" not in kinds["duplicate_batches"]
    # With no stall at all, the duplicate batches and the collective are both reported.
    quiet = {**status, "summary": "active", "ranks": [{**silent, "state": "active", "severity": None}]}
    evidence = tensorquill.build_evidence(records, watchdog=quiet, flight_recorder=dumps)
    assert {"duplicate_batches", "collective_hang"} <= {i["kind"] for i in evidence["incidents"]}
    assert "Duplicate" in tensorquill.incident_summary(evidence) or "duplicate" in tensorquill.incident_summary(evidence)


def test_the_weight_trend_median_of_two_parameters_is_their_mean():
    rows = [{"run_id": "r", "step": 0, "weight_norms": {"a.weight": 1.0, "b.weight": 1.0, "c.bias": 1.0}},
            {"run_id": "r", "step": 1, "weight_norms": {"a.weight": 1.0, "b.weight": 5.0, "c.bias": 2.0}}]
    trends = ev.weight_norm_trends(rows)
    assert trends["kinds"]["matrix"]["median_ratio"] == 3.0  # main: 5.0, the upper middle value
    assert trends["kinds"]["matrix"]["highest"]["ratio"] == 5.0


def _growing_at_one_step() -> list[dict]:
    """Six allocations at one repeated step, 32 MiB apart: growth, with no steps between."""
    return [{"run_id": "r", "rank": 0, "step": 5,
             "system": {"cuda": {"allocated": 2**30 + i * 32 * 2**20, "total": 2**34}}} for i in range(6)]


def test_growing_memory_at_one_repeated_step_reports_the_repeat_and_no_rate():
    evidence = tensorquill.build_evidence(_growing_at_one_step())  # main: ZeroDivisionError
    kinds = {i["kind"]: i for i in evidence["incidents"]}
    assert {"repeated_steps", "memory_growth"} <= set(kinds)
    assert kinds["memory_growth"]["bytes_per_step"] is None and kinds["memory_growth"]["steps_to_total"] is None
    text = tensorquill.incident_summary(evidence)
    assert "every reading at step 5, so no rate per step" in text and "full in about" not in text
    # Across steps the rate is as before.
    across = [{**row, "step": i} for i, row in enumerate(_growing_at_one_step())]
    growth = [i for i in tensorquill.build_evidence(across)["incidents"] if i["kind"] == "memory_growth"][0]
    assert growth["bytes_per_step"] == 32 * 2**20 and growth["steps_to_total"] == (2**34 - 2**30 - 5 * 32 * 2**20) / (32 * 2**20)



# --- RS16 (lane V7): the largest step a record can hold is judged ----------------------------------


def test_rs16_the_largest_step_is_judged():
    """A step of 2**63 - 1, the largest int64, is a step like any other: both records are judged, in one look
    and by the judge fed them, as the Rust detectors (since retired) judged them."""
    rows = [{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "ts": float(index),
             "grad_norm": 1.0} for index, step in enumerate((0, 2**63 - 1))]
    judge = ev.RankJudge()
    assert judge.feed(rows) == "ok"
    for evidence in (tensorquill.build_evidence(rows), judge.evidence()):
        assert evidence["kind_checks"]["repeated_steps"]["records"] == 2
        assert evidence["kind_checks"]["grad_spike"]["records"] == 2
        assert evidence["run_state"]["state"] == "healthy" and evidence["incidents"] == []
