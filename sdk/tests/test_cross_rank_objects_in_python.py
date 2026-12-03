"""The cross-rank objects a run's status carries (`duplicate_batches`, `ranks_compared`, `replica`), as Python
computes them from the same records.

Lane 4H added this file on Nov 30, 2026. These objects reach `watchdog.json` today from the server's own Rust
comparison, and were held only against it: `test_data_server.py::test_ranks_drawing_the_same_batch_show_in_the_runs_status`
and `test_raw_report_against_python.py::test_a_live_server_judges_a_replica_observation_beside_an_oversized_integer`,
both skipped without pyarrow and the server binary. After the Rust detectors go, a judge computes them in Python
(`detect_duplicate_batches`, `compare_replicas`) and hands them to the server to write into the status; here the
content is held, with the values those two tests wrote out. That the judge's object reaches the status, and within
what time, is not held here: it needs the report intake, which does not exist at commit 9cf4507.

Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from tensorquill import evidence
from tensorquill.data_checks import detect_duplicate_batches

REPLICA_CASES = Path(__file__).parent / "fixtures" / "replica" / "incident_cases.json"


def hx(tag: object) -> str:
    """As `test_data_progress.hx`."""
    return hashlib.blake2b(str(tag).encode(), digest_size=8).hexdigest()


def test_ranks_drawing_the_same_batch_are_one_duplicate_and_every_rank_is_compared():
    """Rank 1 draws rank 0's batches at steps 10-19 and its second attempt resumes at 15 with its own; rank 2 is
    rank 0's tensor-parallel peer (data rank 0); rank 3 records no data rank and draws rank 1's batches at 30-34.
    The finding is dated at the first duplicate, step 10, and every rank is listed as compared."""
    def ranked(rank, attempt, steps, drawn, share=None):
        return [{"schema_version": 1, "run_id": "dup", "rank": rank, "attempt": attempt, "step": s, "ts": float(s),
                 "data": {"batches": 1, "batch_hash": hx(drawn(s)), **({} if share is None else {"data_rank": share})}}
                for s in steps]

    ranks = [
        *ranked(0, 1, range(40), lambda s: f"r0-{s}", share=0),
        *ranked(1, 1, range(30), lambda s: f"r0-{s}" if 10 <= s < 20 else f"r1-{s}"),
        *ranked(1, 2, range(15, 40), lambda s: f"r1-{s}"),
        *ranked(2, 1, range(40), lambda s: f"r0-{s}", share=0),
        *ranked(3, 1, range(40), lambda s: f"r1-{s}" if 30 <= s < 35 else f"r3-{s}"),
    ]
    assert detect_duplicate_batches(evidence.resolve_attempts(ranks)) == {
        "kind": "duplicate_batches", "step": 10, "ranks": [0, 1, 2], "duplicated_steps": 10, "ranks_compared": [0, 1, 2, 3]}


DRIFT_ON_B = {
    "steps": [{"launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "group": [0, 1], "step": 99, "coverage": "complete",
               "fingerprints": "drift", "drift_parameters": ["b"], "signatures": "differ",
               "signature_parameters": ["b"],
               # The fixture's observations carry no numerical settings (written before they were recorded).
               "settings": 0}],
    "replica_drift": [{"step": 99, "parameters": ["b"], "source": "replica",
                       "launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "group": [0, 1]}],
}


@pytest.mark.parametrize("oversized", [True, False], ids=["beside_10_400", "control"])
def test_a_replica_observation_beside_an_oversized_integer_is_judged(oversized):
    """`drift_between_two_ranks` of the replica fixtures, with every `update_rms` entry and one key of each record
    an integer of 10**400 where `oversized`: the observation beside it is judged as without it."""
    records = copy.deepcopy(json.loads(REPLICA_CASES.read_text())["cases"]["drift_between_two_ranks"]["records"])
    if oversized:
        for record in records:
            record["update_rms"] = {"big": 10**400}
            record["oversized_note"] = 10**400
    replica = evidence.compare_replicas(records)
    assert replica["steps"] == DRIFT_ON_B["steps"] and replica["replica_drift"] == DRIFT_ON_B["replica_drift"]


@pytest.mark.parametrize("field,value", [("rank", None), ("rank", "one"), ("step", None), ("step", "ten")])
def test_a_record_whose_rank_or_step_cannot_be_read_is_refused_by_name(field, value):
    """`detect_duplicate_batches` called on records a reader has not checked refuses one whose rank or step cannot be
    read as a number with `MalformedRecordError` naming the field and the record, as a reader does, where a null rank
    raised a bare `TypeError`; it is never read as rank 0."""
    from tensorquill.identity import MalformedRecordError

    records = [{"step": 0, "rank": rank, "data": {"batch_hash": "v2:a", "batches": 1}} for rank in (0, 1)]
    records[1][field] = value
    with pytest.raises(MalformedRecordError) as raised:
        detect_duplicate_batches(records)
    assert raised.value.field == field and raised.value.where == "record 1 of the records passed"
    without_step = {"rank": 1, "data": {"batch_hash": "v2:a", "batches": 1}}
    with pytest.raises(MalformedRecordError, match="step is absent at record 1"):
        detect_duplicate_batches([records[0], without_step])
