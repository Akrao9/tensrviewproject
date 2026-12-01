"""The judge's cross-rank activation compare against a real server: at every look the status's `replica.probe` is
`activation_compare.compare_probes` of every rank's records so far (the files), through resumes that judge a rank
again from its first part, a rank a part behind the other, and a launch its later attempt keeps; the run state counts
an incident; a judge made before the compare (`made_with` without `activation_compare`) is made again once. And a
row whose extra_json the store's reader could not read withholds only the differences whose comparison needed it.
Skipped without the binary or pyarrow."""

from __future__ import annotations

import json
import time

import pytest

from tensorquill import activation_compare as ac
from tensorquill import evidence as ev
from tensorquill import judge as jd

from _judge_harness import HAS_BINARY, HAS_PYARROW
from test_judge_cross_and_bad_parts import (RUN, _looks, _object_right, _object_wrong, _run_part_by_part,  # noqa: F401
                                             _wait, server)
from test_judge_worker import _write

pytestmark = [
    pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"),
    pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built"),
]


def _probe_records(first: int, resume_at: int, last: int, launches: dict, every: int = 4,
                differ: tuple = ()) -> dict[int, list[dict]]:
    """Two ranks, attempt 1 at steps 0 .. first - 1 and attempt 2 from resume_at to last - 1, each with a probe every
    `every` steps: the step's replica observation and its `replica_probe` under the attempt's launch (`launches`,
    by (rank, attempt)). At each (rank, attempt, step) in `differ` the rank's block output differs."""
    out = {}
    for rank in (0, 1):
        records = []
        for attempt, steps in ((1, range(first)), (2, range(resume_at, last))):
            launch = launches[(rank, attempt)]
            for step in steps:
                record = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": attempt, "step": step,
                          "ts": float(attempt * 10_000 + step), "loss": 1.0, "grad_norm": 1.0}
                if step % every == every - 1:
                    sig = "-99" if (rank, attempt, step) in differ else str(1000 + step)
                    record["replica"] = {"v": 1, "launch": launch, "group": [0, 1], "device": "cpu",
                                         "projection": "name-v1", "signature": "fold64-v1",
                                         "params": {"w": {"shape": [2], "dtype": "float32", "fp": [1.0, 2.0, 0.25],
                                                          "sig": str(7 + step)}}, "unread": {}}
                    record["replica_probe"] = {
                        "v": 1, "launch": launch, "group": [0, 1], "device": "cpu", "device_name": None, "threads": 4,
                        "signature": "fold64-v1", "seed": 0, "input": {"sig": "11", "shape": [2, 3], "dtype": "float32"},
                        "parameters": {"count": 1, "not_observed": 0}, "buffers": {"sig": "5", "count": 1},
                        "blocks": {"blocks.0": {"shape": [2, 3], "dtype": "float32", "sig": sig, "std": 0.5,
                                                "abs_max": 1.0, "nonfinite": 0}}, "unread": {}}
                records.append(record)
        out[rank] = records
    return out


@pytest.mark.parametrize("case", ["one attempt", "resume under a new launch", "resume under the same launch"])
def test_at_every_look_the_compare_is_the_function_on_the_records_so_far(server, case):  # noqa: F811
    first, resume_at, last, launches = {
        "one attempt": (24, 24, 24, {(0, 1): "L1", (1, 1): "L1", (0, 2): "L1", (1, 2): "L1"}),
        "resume under a new launch": (20, 8, 28, {(0, 1): "L1", (1, 1): "L1", (0, 2): "L2", (1, 2): "L2"}),
        "resume under the same launch": (20, 8, 28, {(0, 1): "L1", (1, 1): "L1", (0, 2): "L1", (1, 2): "L1"}),
    }[case]
    records = _probe_records(first, resume_at, last, launches, differ={(1, 1, 11), (1, 2, 15)})
    judge = _run_part_by_part(server, records, chunk=4, lead=1)
    status = server.status()
    probe = status["replica"]["probe"]
    expected = ac.compare_probes([r for rank in (0, 1) for r in records[rank]])
    assert probe == json.loads(json.dumps(ac.status_section(expected))) and probe["incidents"], probe
    assert status["replica"]["made_with"]["activation_compare"] == 1
    # The server's run state counts the incident (an invariant).
    reasons = status["run_state"]["reasons"]
    assert any(r.get("code") == "incidents" and "replica_activation_mismatch" in r.get("kinds", []) for r in reasons), reasons
    # Steps were let go once final: what is kept is the steps a rank may still give, not the run's.
    compare = judge.runs[RUN].replica.probes
    assert compare.fold.steps is not None and len(compare.cells) <= 2, (compare.fold.steps, list(compare.cells))
    # The all-ranks view reads it from the status: the first incident a run incident of class invariant, the kind
    # checked, the run unhealthy as the server's own run state is, and the summary says it.
    view = ev.all_ranks_evidence(server.store / "runs" / RUN)
    found = [i for i in view["run_incidents"] if i["kind"] == ac.KIND]
    assert found == [{**expected["incidents"][0], "class": "invariant"}], found
    assert view["kind_checks"][ac.KIND]["value"] == "checked" and view["run_state"]["state"] == "unhealthy"
    assert "probe" not in view.get("replica", {}) and view["activation_across_ranks"] == probe
    summary = ev._all_ranks_summary(view)
    assert ac.describe(found[0]) in summary and "Activation compare: " in summary


def _changed_in_place(part, old: str, new: str) -> None:  # noqa: ANN001
    """The part rewritten with `old` replaced by `new` in its extra_json, where `replica_probe` travels."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(part)
    column = table.column("extra_json").to_pylist()
    assert any(old in (text or "") for text in column), part
    index = table.schema.get_field_index("extra_json")
    table = table.set_column(index, "extra_json", pa.array([None if text is None else text.replace(old, new)
                                                            for text in column], type=table.schema.field(index).type))
    pq.write_table(table, part, compression="zstd")


@pytest.mark.parametrize("shape", ["a probe that failed", "no launch, two attempts at a step"])
def test_a_rank_judged_again_from_the_same_parts_makes_no_remake(server, shape):  # noqa: F811
    """A rank judged again from its first part gives its probe parts again; the same parts leave the compare as it
    was (no remake), whether a final step's probe failed on it or, with no launch named, it gave the step twice (two
    attempts). A part changed in the store makes the compare once from every rank's parts."""
    if shape == "a probe that failed":
        records = _probe_records(24, 24, 24, {key: "L1" for key in ((0, 1), (1, 1), (0, 2), (1, 2))})
        at = next(r for r in records[1] if r["step"] == 11)
        at["replica_probe"] = {"v": 1, "launch": "L1", "group": [0, 1], "error": "the forward raised: boom"}
        old, new = "raised: boom", "raised: another"
    else:
        records = _probe_records(20, 8, 28, {key: None for key in ((0, 1), (1, 1), (0, 2), (1, 2))})
        old, new = '"2011"', '"-5"'  # rank 1's attempt 2 block output at step 11, which replaced attempt 1's
        for record in records[1]:
            if record["attempt"] == 2 and record["step"] == 11:
                record["replica_probe"]["blocks"]["blocks.0"]["sig"] = "2011"
        for record in records[0]:
            if record["attempt"] == 2 and record["step"] == 11:
                record["replica_probe"]["blocks"]["blocks.0"]["sig"] = "2011"
    for rank, own in records.items():
        _write(server.records, RUN, rank, own)
    server.start()
    last = max(r["step"] for r in records[0])
    _wait(lambda: server.stored_through(0, last) and server.stored_through(1, last), "the ranks stored")
    judge = server.judge()
    _looks(judge, lambda: _object_right(server), "the first object", server=server)
    assert judge.runs[RUN].remakes == 0
    assert all(key[2] > 19 for key in judge.runs[RUN].replica.probes.cells)  # the steps with the part in question final
    for change in (False, True):
        if change:
            parts = ev._parquet_parts(server.folder(1), 1)
            _changed_in_place(next(p for p in parts if _holds(p, old)), old, new)
        judge.rebuild(RUN, 1, server.folder(1), judge.ranks[(RUN, 1)])
        judge.dirty.add(RUN)
        judge.look()
        assert judge.runs[RUN].remakes == int(change), (shape, change)
        assert not judge.runs[RUN].replica.probes.spoiled
        stored = [json.loads(json.dumps(r).replace(old, new)) if change and r["rank"] == 1 else r
                  for rank in (0, 1) for r in records[rank]]
        expected = json.loads(json.dumps(ac.status_section(ac.compare_probes(stored))))
        _wait(lambda: server.status()["replica"].get("probe") == expected, "the object made from the parts as stored")


def _holds(part, text: str) -> bool:  # noqa: ANN001
    import pyarrow.parquet as pq

    return any(text in (value or "") for value in pq.read_table(part, columns=["extra_json"]).column(0).to_pylist())


def test_a_compare_whose_stub_does_not_fit_is_said_not_sent_and_its_incident_still_counts(server, monkeypatch):  # noqa: F811
    """The judge's object over the intake's cap, with the comparison within a few hundred bytes of it: the compare's
    stub does not fit, so the status carries the line that says it was not sent, with the first incident's kind and
    step; the judge says so once, and the server's run state counts the incident and the check not made."""
    records = _probe_records(24, 24, 24, {key: "L1" for key in ((0, 1), (1, 1), (0, 2), (1, 2))}, differ={(1, 1, 11)})
    for rank, own in records.items():
        _write(server.records, RUN, rank, own[:16])
    server.start()
    _wait(lambda: server.stored_through(0, 15) and server.stored_through(1, 15), "the first rows stored")
    said: list[str] = []
    judge = server.judge(said)
    _looks(judge, lambda: (server.status().get("replica") or {}).get("probe", {}).get("incidents"), "the first object",
           server=server)
    status = server.status()
    bare = {"duplicate_batches": status.get("duplicate_batches"), "ranks_compared": status.get("ranks_compared"),
            "replica": {k: v for k, v in status["replica"].items() if k != "probe"}}
    monkeypatch.setattr(jd, "PROBE_STUB", 1500)
    monkeypatch.setattr(jd, "INTAKE_CAP", len(jd._object_body(bare)) + 400)
    for rank, own in records.items():
        _write(server.records, RUN, rank, own[16:], mode="a")
    _wait(lambda: server.stored_through(0, 23) and server.stored_through(1, 23), "the last rows stored")
    _looks(judge, lambda: "not_sent" in (server.status().get("replica") or {}).get("probe", {}), "the line", server=server)
    status = server.status()
    assert status["replica"]["probe"] == {"v": 2, "not_sent": "over_cap", "not_checked": {"check": "replica_probe"},
                                          "incidents": [{"kind": ac.KIND, "step": 11}], "incidents_total": 1}
    assert status["replica"]["steps"], "the replica comparison is kept"
    assert sum("activation compare's result is not sent" in line for line in said) == 1, said
    reasons = {r["code"]: r for r in status["run_state"]["reasons"]}
    assert ac.KIND in reasons["incidents"]["kinds"] and "replica_probe" in reasons["not_checked"]["checks"], reasons
    view = ev.all_ranks_evidence(server.store / "runs" / RUN)
    assert view["kind_checks"][ac.KIND]["value"] == "unavailable" and view["run_state"]["state"] == "unhealthy"
    assert [i["step"] for i in view["run_incidents"] if i["kind"] == ac.KIND] == [11]
