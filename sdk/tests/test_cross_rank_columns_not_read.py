"""The cross-rank kinds when a rank's stored column could not be read on some steps: `duplicate_batches` (a rank's
batches, in data_json), the ranks' replica comparison (their observations, in extra_json) and `replica_drift` from
gathered spreads (their scope, in extra_json) read not checked for the ranks and steps the judge could not read,
never as compared with nothing found.

The judge counts, for each rank, the records whose data_json or extra_json the store's reader could not read
(`judge.RankCross`) and puts them in the run's cross-rank object under `replica`'s `columns_not_read` (the intake
takes the object's three keys only, and `replica` may hold more); the readers of the status
(`evidence.run_kind_checks`, `_fold_replica`, in the all-ranks view and `combine_rank_evidence`) then call the kind
`unavailable` with `check: "columns_not_read"` and add a `not_checked` entry, so the run reads `degraded`.
Before Nov 30, 2026 a duplicated batch on a step whose data_json one rank's row could not be read on disappeared,
with `duplicate_batches` still `checked`. Each case runs through a real server and its judge (rows sent over DoPut,
since a records file cannot hold text that does not parse), beside the same rows read cleanly.
"""

from __future__ import annotations

import json
import time

import pytest

from tensorquill import evidence as ev
from tensorquill import flight

BAD = "{bad json"


def _put(endpoint: str, run: str, rank: int, rows: list[dict]) -> None:
    pa = pytest.importorskip("pyarrow")
    fl = pytest.importorskip("pyarrow.flight")
    batch = pa.RecordBatch.from_pylist(rows, schema=flight.flight_schema())
    client = fl.FlightClient(endpoint)
    try:
        writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", run, f"rank={rank}"), batch.schema)
        steps = [row["step"] for row in rows]
        metadata = {"schema_version": 2, "run_id": run, "rank": rank, "min_step": min(steps), "max_step": max(steps),
                    "end_byte_offset": 1000}
        writer.write_with_metadata(batch, pa.py_buffer(json.dumps(metadata).encode()))
        writer.done_writing()
        while reader.read() is not None:
            pass
        writer.close()
    finally:
        client.close()


def _rows(records: list[dict], column: str | None, steps: set[int]) -> list[dict]:
    rows = []
    for record in records:
        row = flight.record_to_row(record)
        if column is not None and record["step"] in steps:
            row[column] = BAD
        rows.append(row)
    return rows


def _batches(run: str, rank: int) -> list[dict]:
    """Twenty steps a rank, each with a batch of its own share; rank 1 draws rank 0's batch at step 10."""
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": s, "ts": 1000.0 + s,
             "grad_norm": 1.0, "data": {"batches": s + 1, "data_rank": rank,
                                        "batch_hash": f"{(0 if (rank, s) == (1, 10) else rank) * 1000 + s:016x}"}}
            for s in range(20)]


def _observed(run: str, rank: int) -> list[dict]:
    """A hundred steps a rank, with a replica observation at steps 49 (equal) and 99 (rank 1's `w` off)."""
    out = []
    for s in range(100):
        record = {"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": s, "ts": 1000.0 + s,
                  "grad_norm": 1.0}
        if s in (49, 99):
            off = 0.1 if (rank, s) == (1, 99) else 0.0
            record["replica"] = {"v": 1, "launch": "launch-1", "group": [0, 1], "device": "cuda",
                                 "projection": "name-v1", "params": {"w": {"shape": [8], "dtype": "float32",
                                                                           "fp": [3.5 + off, -1.25, 0.75]}}}
        out.append(record)
    return out


def _spreads(run: str, rank: int) -> list[dict]:
    """Seventy steps a rank, with a gathered spread every ten steps scoped to launch-1 and group [0, 1]."""
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": s, "ts": 1000.0 + s,
             "grad_norm": 1.0,
             **({"replica_spread": {"w": [0.0, 0.0]}, "replica_spread_scope": {"launch": "launch-1", "group": [0, 1]}}
                if s % 10 == 0 else {})}
            for s in range(70)]


CASES = {
    # name: (records of a rank, the column not read on rank 1, its steps, the kind); each on one step and on every
    # step of rank 1 (where it reads as a rank with no batch or no observation at all)
    "dup": (_batches, "data_json", {10}, "duplicate_batches"),
    "obs": (_observed, "extra_json", {99}, "replica_drift"),
    "spread": (_spreads, "extra_json", {60}, "replica_drift"),
    "dup-all": (_batches, "data_json", set(range(20)), "duplicate_batches"),
    "obs-all": (_observed, "extra_json", set(range(100)), "replica_drift"),
    "spread-all": (_spreads, "extra_json", set(range(70)), "replica_drift"),
}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """One server and its judge, given each case twice: rows read cleanly (`<name>-clean`), and rank 1's column not
    readable on its steps (`<name>-bad`)."""
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    base = tmp_path_factory.mktemp("cross")
    store = base / "store"
    server = JudgedServer(store, 0, "--flush-steps", "10", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    try:
        lasts = {}
        for name, (make, column, steps, _) in CASES.items():
            for how in ("clean", "bad"):
                run = f"{name}-{how}"
                for rank in (0, 1):
                    records = make(run, rank)
                    _put(server.endpoint, run, rank, _rows(records, column if (how, rank) == ("bad", 1) else None, steps))
                lasts[run] = records[-1]["step"]

        def done(run):
            status = ev.read_watchdog(store / "runs" / run / "watchdog.json")
            covers = ((status or {}).get("replica") or {}).get("covers") or {}
            return judged(store, run, {0: lasts[run], 1: lasts[run]}) and all(
                isinstance(covers.get(str(rank)), list) and covers[str(rank)][1] == lasts[run] for rank in (0, 1))

        deadline = time.monotonic() + 120
        while not all(done(run) for run in lasts):
            assert time.monotonic() < deadline, "the judge did not judge every run:\n" + "\n".join(server.err)
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    return store


def _view(store, run):
    folder = store / "runs" / run
    return ev.read_watchdog(folder / "watchdog.json"), ev.all_ranks_evidence(folder)


def _found(evidence: dict, kind: str) -> list:
    return [i for i in evidence["run_incidents"] if i["kind"] == kind]


@pytest.mark.parametrize("name", list(CASES))
def test_a_rank_whose_column_could_not_be_read_leaves_the_cross_rank_kind_not_checked(store, name):
    _, column, steps, kind = CASES[name]
    clean_status, clean = _view(store, f"{name}-clean")
    status, got = _view(store, f"{name}-bad")
    assert "columns_not_read" not in clean_status["replica"]
    assert clean["kind_checks"][kind]["value"] in ("checked", "unavailable")
    if not name.startswith("spread"):
        assert clean["kind_checks"][kind]["value"] == "checked" and _found(clean, kind), clean["kind_checks"][kind]
    # The cross-rank object says which rank's column was not read, on which steps; the intake kept it.
    assert status["replica"]["columns_not_read"] == {"1": {column: {
        "records": len(steps), "first_step": min(steps), "last_step": max(steps), "kinds": [kind]}}}
    check = got["kind_checks"][kind]
    assert (check["value"], check["check"], check["not_read_ranks"]) == ("unavailable", "columns_not_read", [1]), check
    where = f"step {min(steps)}" if len(steps) == 1 else f"steps {min(steps)} to {max(steps)}"
    assert f"rank 1 on {len(steps)} record{'s' if len(steps) != 1 else ''} ({where})" in check["reason"]
    assert not _found(got, kind) or name.startswith("spread"), got["run_incidents"]
    [entry] = [i for i in got["not_checked"] if i.get("kinds") == [kind] and i.get("check") == "columns_not_read"]
    assert (entry["column"], entry["ranks"]) == (column, [1])
    assert got["run_state"]["state"] == "degraded"
    if name == "obs":  # every step of rank 1 unread: none compared
        # Step 49 was compared, step 99 could not be: not "rank 1 sent no observation".
        assert check["coverage"]["compared"] == 1 and not _found(got, kind)


def test_the_view_made_from_each_rank_s_evidence_says_it_too(store):
    """`combine_rank_evidence` (the all-ranks view of ranks judged from their parts) reads the same object."""
    for name, (_, _, _, kind) in CASES.items():
        folder = store / "runs" / f"{name}-bad"
        status = ev.read_watchdog(folder / "watchdog.json")
        per_rank = {rank: ev.build_evidence(folder / f"rank={rank}") for rank in (0, 1)}
        got = ev.combine_rank_evidence(per_rank, status=status, status_expected=True)
        check = got["kind_checks"][kind]
        assert (check["value"], check["check"], check["not_read_ranks"]) == ("unavailable", "columns_not_read", [1])


def test_the_object_sent_without_the_comparison_keeps_the_ranks_not_read():
    """An object over the intake's size goes without the replica comparison (`Judge._not_made`): the ranks whose
    columns could not be read go with it, so `duplicate_batches`, which it still carries, reads not checked."""
    import types

    from tensorquill import judge as jd

    unread = {"1": {"data_json": {"records": 1, "first_step": 10, "last_step": 10, "kinds": ["duplicate_batches"]}}}
    made = {"duplicate_batches": None, "ranks_compared": [0, 1],
            "replica": {"v": 1, "tolerance": 1e-6, "steps": [{"step": 1}], "replica_drift": [], "covers": {},
                        "made_with": {}, "columns_not_read": unread}}
    sent = json.loads(jd.Judge._not_made(types.SimpleNamespace(_say=lambda *_: None), "r", made, "too large"))
    assert sent["replica"]["steps"] == [] and sent["replica"]["columns_not_read"] == unread
    others = ev.other_kind_checks(status=sent, status_expected=True, not_checked=(), flight_recorder=False,
                                  traincheck=False)
    checks = ev.run_kind_checks({0: _data_checked(), 1: _data_checked()}, others, memory={}, status=sent)
    assert (checks["duplicate_batches"]["value"], checks["duplicate_batches"]["not_read_ranks"]) == ("unavailable", [1])


def _data_checked() -> dict:
    checks = {kind: {"value": "not_configured", "enough_history": False} for kind in ev.SERVER_KINDS}
    checks[ev._DATA_KIND] = {"value": "checked", "enough_history": True, "records": 20}
    return checks
