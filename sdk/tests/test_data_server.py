"""The data and checkpoint kinds of `data_checks.py` on the runs of `_data_cases.py`, and across ranks: ranks
that draw the same batch, as the run's `watchdog.json` shows them when the judge beside a real server has
compared the ranks (`_judge_harness.JudgedServer`).

Until the Rust detectors were retired this file also held the server's own data detectors equal to
Python after every stretch of a run, across a restart and over resumes. That a judge fed a run in
pieces, or started again on a store, gives what `build_evidence` gives on the same records is held by
`test_rank_judge.py` (the fed-in-pieces tests over the golden record sets, which hold these runs).
"""

from __future__ import annotations

import json
import time

import pytest

import tensorquill
from tensorquill.data_checks import detect_duplicate_batches
from tensorquill.evidence import detect_watchdog_incidents, resolve_attempts
from _records import PORTED, differences
from _data_cases import FULL, ORDERS, attempts, edges, hx, row, tag  # noqa: F401

DATA_KINDS = {"resume_data_mismatch", "resume_incomplete", "data_stalled", "epoch_order_repeated"}
CHECKS = ("resume_data", "resume_state")
FAST = ("--flush-steps", "50", "--flush-seconds", "0.2")


def reference(records):
    return [i for i in tensorquill.build_evidence(records)["incidents"] if i["kind"] in PORTED]


def not_checked(document_or_evidence):
    return [n for n in document_or_evidence.get("not_checked", []) if n["check"] in CHECKS]


def test_the_fixture_has_every_data_kind_where_it_was_planted():
    records = [r for _, stretch in attempts() for r in stretch]
    evidence = tensorquill.build_evidence(records)
    by_kind = {i["kind"]: i for i in evidence["incidents"]}
    assert set(by_kind) == DATA_KINDS
    assert (by_kind["epoch_order_repeated"]["step"], by_kind["epoch_order_repeated"]["through_step"]) == (20, 22)
    assert (by_kind["data_stalled"]["step"], by_kind["data_stalled"]["reason"]) == (30, "no_batch")
    data = by_kind["resume_data_mismatch"]
    assert [(c["step"], c["basis"], c["finding"], c["matched_step"]) for c in data["changes"]] == [
        (50, "same_step", "repeated", 45), (95, "lookup", "repeated", 85)]
    state = by_kind["resume_incomplete"]
    assert [(c["step"], c["source"]) for c in state["changes"]] == [(50, "load"), (95, "save"), (100, "save")]
    assert state["changes"][1]["findings"] == [{"component": "scheduler", "finding": "position", "last_epoch": 70}]
    assert [(f["component"], f["finding"]) for f in state["changes"][0]["findings"]] == [
        ("scheduler", "missing"), ("scaler", "missing"), ("rng", "missing"), ("optimizer", "empty"),
        ("scaler", "initial_scale")]
    assert all("scalars" in i for i in by_kind.values())
    assert [(n["check"], n["step"]) for n in not_checked(evidence)] == [("resume_data", 100)]


def test_edges_match():
    found = {name: reference(records) for name, records in edges().items()}
    assert {name: [(i["kind"], i["step"]) for i in incidents] for name, incidents in found.items()} == {
        "same-batch": [("data_stalled", 2)], "two-only": [], "kept-order": [], "short-epochs": [("epoch_order_repeated", 4)],
        "one-batch-epochs": [], "starts-alike": [], "unknown-shuffle": [("epoch_order_repeated", 3)],
        "skipped-epoch": [],
    }


def test_ranks_drawing_the_same_batch_show_in_the_runs_status(tmp_path):
    run_id = "dup"
    # Rank 1 draws rank 0's batches at steps 10-19 (an IterableDataset not split by rank);
    # rank 2 is rank 0's tensor-parallel peer (data rank 0) and always matches it. Rank 1's
    # second attempt resumes at 15 with its own batches: the resolved rows no longer duplicate there.
    def ranked(rank, attempt, steps, drawn, share=None):
        return [{"schema_version": 1, "run_id": run_id, "rank": rank, "attempt": attempt, "step": s, "ts": float(s),
                 "data": {"batches": 1, "batch_hash": hx(drawn(s)), **({} if share is None else {"data_rank": share})}}
                for s in steps]

    ranks = {
        0: ranked(0, 1, range(40), lambda s: f"r0-{s}", share=0),
        1: ranked(1, 1, range(30), lambda s: f"r0-{s}" if 10 <= s < 20 else f"r1-{s}")
           + ranked(1, 2, range(15, 40), lambda s: f"r1-{s}"),
        2: ranked(2, 1, range(40), lambda s: f"r0-{s}", share=0),
        # Rank 3 records no data rank, like rank 1, and draws rank 1's batches at 30-34: its own
        # number stands in, so the two are different shares and that is a duplicate too.
        3: ranked(3, 1, range(40), lambda s: f"r1-{s}" if 30 <= s < 35 else f"r3-{s}"),
    }
    pytest.importorskip("pyarrow.flight")
    from _judge_harness import JudgedServer
    from test_flight_e2e import BINARY
    from tensorquill.flight import send_file

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    store = tmp_path / "store"
    server = JudgedServer(store, 0, *FAST, "--watchdog-seconds", "0.2")
    for rank, records in ranks.items():
        path = tmp_path / f"{run_id}.rank{rank}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        assert send_file(path, server.endpoint, run_id, rank, timeout=30.0)
    expected = detect_duplicate_batches(resolve_attempts([r for records in ranks.values() for r in records]))
    assert expected == {"kind": "duplicate_batches", "step": 10, "ranks": [0, 1, 2], "duplicated_steps": 10,
                        "ranks_compared": [0, 1, 2, 3]}
    deadline = time.monotonic() + 60
    while True:
        try:
            status = json.loads((store / "runs" / run_id / "watchdog.json").read_text())
            if status.get("duplicate_batches", {}).get("ranks_compared") == [0, 1, 2, 3]:
                break
        except (FileNotFoundError, ValueError):
            pass
        assert time.monotonic() < deadline, "the status never compared every rank"
        time.sleep(0.1)
    # The status lists the ranks it compared beside the finding too, as it does when there is none,
    # and the all-ranks view's entry reads it: checked, with no note that it might not be.
    assert status["ranks_compared"] == [0, 1, 2, 3]
    check = tensorquill.evidence.all_ranks_evidence(store / "runs" / run_id)["kind_checks"]["duplicate_batches"]
    assert (check["value"], "note" in check) == ("checked", False), check
    [python] = [i for i in detect_watchdog_incidents(status) if i["kind"] == "duplicate_batches"]
    assert differences({**expected, "class": "invariant"}, python) == []  # the status's incidents carry their class
    assert [i for i in status["incidents"] if i["kind"] == "duplicate_batches"] == [python]
    # A rank's own evidence reads the run's status too.
    evidence = tensorquill.build_evidence(store / "runs" / run_id, rank=1)
    assert [i["step"] for i in evidence["incidents"] if i["kind"] == "duplicate_batches"] == [10]
    assert server.terminate() == 0


def test_a_resume_is_judged_against_the_history_after_every_rollback():
    sent = [row(s, 1, tag(s)) for s in range(30)] + [row(s, 2, f"b-{s}") for s in range(10, 15)] \
        + [row(s, 3, tag(s)) for s in range(20, 25)]
    python = not_checked(tensorquill.build_evidence(sent))
    assert [(n["check"], n["step"]) for n in python] == [("resume_data", 20)]


def test_a_resume_with_nothing_to_judge_is_listed_the_same_way():
    """A resume whose checkpoint the run cannot have loaded: `resume_state` is listed as not checked at the
    resume's first step."""
    first = [row(s, 1, tag(s)) for s in range(10)]
    first[3]["checkpoint"] = {"save": {"components": FULL, "after_step": 30}}  # one the resume cannot have loaded
    second = [row(s, 2, tag(s)) for s in range(5, 12)]
    python = not_checked(tensorquill.build_evidence(first + second))
    assert [(n["check"], n["step"]) for n in python] == [("resume_state", 5)]
