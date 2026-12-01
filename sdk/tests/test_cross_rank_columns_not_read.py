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
from pathlib import Path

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


# --- rows the comparisons do not read, and an object made before the mark -----------------------------------------


def _judged_view(records):
    """The cross-rank object the judge makes of `records` (several ranks), and the all-ranks view of it."""
    from tensorquill import judge as jd

    by_rank: dict[int, list] = {}
    for record in records:
        by_rank.setdefault(record["rank"], []).append(record)
    crosses = {}
    for rank, own in by_rank.items():
        crosses[rank] = jd.RankCross(rank)
        crosses[rank].feed(own)
    made = jd.cross_rank_object(crosses, ev.DRIFT_TOLERANCE)
    view = ev.combine_rank_evidence({rank: ev.build_evidence(own) for rank, own in by_rank.items()},
                                    status=dict(made), status_expected=True)
    return made, view


def _resumed_batches() -> list[dict]:
    """Two ranks: attempt 1 to step 19, then attempt 2 from step 15 (rows 15 to 19 of attempt 1 replaced); rank 1
    draws rank 0's batch at step 10."""
    out = []
    for rank in (0, 1):
        for attempt, steps in ((1, range(20)), (2, range(15, 25))):
            for s in steps:
                digest = f"{(0 if (rank, s) == (1, 10) else rank) * 1000 + attempt * 100 + s:016x}"
                if (rank, s) == (1, 10):
                    digest = f"{0 * 1000 + 100 + 10:016x}"
                out.append({"schema_version": 1, "run_id": "dup", "rank": rank, "attempt": attempt, "step": s,
                            "ts": 1000.0 + attempt * 100 + s, "grad_norm": 1.0,
                            "data": {"batches": s + 1, "data_rank": rank, "batch_hash": digest}})
    return out


def test_data_json_not_read_only_on_replaced_rows_leaves_duplicate_batches_checked():
    """The batches compared are those of the rows that count: data_json not read on rank 1's rows of attempt 1 that
    attempt 2 replaced changes no batch compared, so the incident and the check are as with every row read."""
    from test_columns_not_read import unreadable

    records = _resumed_batches()
    replaced = {at for at, r in enumerate(records) if r["rank"] == 1 and r["attempt"] == 1 and r["step"] >= 15}
    clean_made, clean = _judged_view(records)
    made, got = _judged_view(unreadable(records, replaced, "data_json"))
    assert clean_made["duplicate_batches"] and made["duplicate_batches"] == clean_made["duplicate_batches"]
    assert "columns_not_read" not in made["replica"]
    assert got["kind_checks"]["duplicate_batches"] == clean["kind_checks"]["duplicate_batches"]
    assert got["kind_checks"]["duplicate_batches"]["value"] == "checked"
    # A rank read whole (its parts at a judge's start) counts as one fed part by part.
    from tensorquill import judge as jd

    marked = unreadable(records, replaced | {min(replaced) - 10}, "data_json")
    fed = jd.RankCross(1)
    fed.feed([r for r in marked if r["rank"] == 1])
    whole = jd.RankCross.whole(1, [("part", [r for r in marked if r["rank"] == 1])])
    step = records[min(replaced) - 10]["step"]
    assert fed.unread == whole.unread == {"data_json": [1, step, step]}
    # A row that counts is still counted.
    made, got = _judged_view(marked)
    assert made["replica"]["columns_not_read"]["1"]["data_json"]["records"] == 1
    assert got["kind_checks"]["duplicate_batches"]["value"] == "unavailable"


def _launch_case() -> list[dict]:
    cases = json.loads((Path(__file__).parent / "fixtures" / "replica" / "no_incident_cases.json").read_text())["cases"]
    [case] = [c for c in cases if c["name"] == "launch_read_from_an_earlier_start"] if isinstance(cases, list) \
        else [cases["launch_read_from_an_earlier_start"]]
    return case["records"]


def test_an_observation_lost_with_its_launch_raises_no_drift_and_reads_not_checked():
    """A launch is kept by the first attempt that names it, and a later attempt's rows under it are set aside
    (`fixtures/replica/no_incident_cases.json`, `launch_read_from_an_earlier_start`: no drift). With rank 1's first
    row, the one attempt 1 keeps the old launch by, not read, rank 1's later row under that launch took its place and
    was compared with rank 0's earlier row: a drift at step 99 from the gap. It is not raised (it is under
    `not_raised`, with the row that withheld it), replica_drift reads not checked, and the kind's reason says what
    was seen and why it was not raised."""
    from test_columns_not_read import unreadable

    from tensorquill import judge as jd

    records = _launch_case()
    made, got = _judged_view(records)
    assert made["replica"]["replica_drift"] == [] and got["kind_checks"]["replica_drift"]["value"] == "checked"
    first_of_rank_1 = next(at for at, r in enumerate(records) if r["rank"] == 1)
    made, got = _judged_view(unreadable(records, {first_of_rank_1}, "extra_json"))
    assert made["replica"]["replica_drift"] == []
    [held] = made["replica"]["not_raised"]
    assert (held["step"], held["not_read"]) == (99, [{"rank": 1, "column": "extra_json", "step": 99}])
    assert not [i for i in got["run_incidents"] if i["kind"] == "replica_drift"]
    check = got["kind_checks"]["replica_drift"]
    assert (check["value"], check["check"]) == ("unavailable", "columns_not_read")
    assert check["not_raised"] == [held]
    assert check["reason"].endswith("a difference between ranks 0, 1 was seen at step 99 and not raised, because rank"
                                    " 1's extra_json could not be read at step 99")
    # Without holding it back, the gap raised a drift: what the rule is for.
    kept = jd._hold_back
    try:
        jd._hold_back = lambda *_: None
        made, _ = _judged_view(unreadable(records, {first_of_rank_1}, "extra_json"))
    finally:
        jd._hold_back = kept
    assert [i["step"] for i in made["replica"]["replica_drift"]] == [99]


@pytest.mark.parametrize("then", ["c804308", "b2cb4ea"])
def test_an_object_made_before_the_mark_is_made_again_once_at_the_first_look(tmp_path, monkeypatch, then):
    """An object made by a judge before the cross-rank count of columns not read (its `made_with` without
    `columns_not_read`, and no `columns_not_read`, as at c804308), or before a drift was withheld only where its
    comparison needed a row not read (`columns_not_read` 1, as at 2e5e789 and b2cb4ea), with every report current
    and its `covers` matching: a judge
    started now makes it again at its first look, reading the ranks' parts, and carries rank 1's data_json not read;
    at its second look it reads no part and leaves the object as it is. A judge started after that, finding the
    object made with the mark, reads no part for it at its first look either."""
    import secrets
    import signal
    import subprocess

    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import BINARY, HAS_BINARY, serve_env

    from tensorquill import judge as jd

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    store, token = tmp_path / "store", secrets.token_urlsafe(32)
    process = subprocess.Popen(
        [str(BINARY), "--listen", "127.0.0.1:0", "--store", str(store), "--http-listen", "127.0.0.1:0",
         "--flush-seconds", "0.2", "--watchdog-seconds", "0.2", "--catalog", "off"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        env=serve_env(tmp_path, TENSORQUILL_JUDGE_TOKEN=token))
    endpoint = address = ""
    for line in iter(process.stdout.readline, ""):
        if line.startswith("tensorquill-server listening on "):
            endpoint = "grpc://" + line.split()[-1]
        elif line.startswith("tensorquill-server http on "):
            address = line.split()[-1]
        if endpoint and address:
            break
    folder = store / "runs" / "dup-bad"

    def status():
        return ev.read_watchdog(folder / "watchdog.json") or {}

    def judged():
        replica = status().get("replica") or {}
        return all((replica.get("covers") or {}).get(str(r)) == [1, 19] for r in (0, 1))

    def looks(judge, until, what):
        deadline = time.monotonic() + 60
        while not until():
            assert time.monotonic() < deadline, f"no {what}"
            judge.look()
            time.sleep(0.2)

    try:
        for rank in (0, 1):
            _put(endpoint, "dup-bad", rank, _rows(_batches("dup-bad", rank), "data_json" if rank else None, {10}))
        deadline = time.monotonic() + 60
        while not all(any((folder / f"rank={r}").glob("attempt=*/part-*-00000019.parquet")) for r in (0, 1)):
            assert time.monotonic() < deadline, "both ranks stored"
            time.sleep(0.1)
        # The judge as c804308 made the object.
        before = {"drift_tolerance": ev.DRIFT_TOLERANCE, "duplicate_window": jd.DUPLICATE_WINDOW,
                  **({"columns_not_read": 1} if then == "b2cb4ea" else {})}
        made_now = jd._object

        def made_then(*args, **kwargs):
            found = made_now(*args, **kwargs)
            found["replica"].pop("columns_not_read", None)
            return found

        monkeypatch.setattr(jd, "_object", made_then)
        monkeypatch.setattr(jd.Judge, "made_with", lambda self: dict(before))
        old = jd.Judge(store, address, token, interval=0.2)
        looks(old, judged, "object from the earlier judge")
        assert status()["replica"]["made_with"] == before and "columns_not_read" not in status()["replica"]
        monkeypatch.undo()
        reads: list = []
        monkeypatch.setattr(jd, "PART_READS", reads)
        new = jd.Judge(store, address, token, interval=0.2)
        new.look()
        first = len(reads)
        deadline = time.monotonic() + 30
        while "columns_not_read" not in (status().get("replica") or {}):
            assert time.monotonic() < deadline, "the object made again"
            time.sleep(0.1)
        replica = status()["replica"]
        assert replica["made_with"] == new.made_with() and replica["columns_not_read"] == {
            "1": {"data_json": {"records": 1, "first_step": 10, "last_step": 10, "kinds": ["duplicate_batches"]}}}
        new.look()
        assert first > 0 and len(reads) == first, (first, len(reads))
        time.sleep(0.6)
        assert status()["replica"] == replica
        third = jd.Judge(store, address, token, interval=0.2)
        reads.clear()
        third.look()
        assert reads == [], reads
    finally:
        process.send_signal(signal.SIGTERM)
        process.wait(60)
        process.stdout.close()


def _observed_pair(steps: int = 151) -> list[dict]:
    """Two ranks, observations at steps 49 (equal) and 99 (rank 1's `w` off)."""
    out = []
    for rank in (0, 1):
        for s in range(steps):
            record = {"schema_version": 1, "run_id": "pair", "rank": rank, "attempt": 1, "step": s, "ts": 1000.0 + s,
                      "grad_norm": 1.0}
            if s in (49, 99):
                record["replica"] = {"v": 1, "launch": "L", "group": [0, 1], "device": "cuda", "projection": "name-v1",
                                     "params": {"w": {"shape": [8], "dtype": "float32",
                                                      "fp": [3.6 if (rank, s) == (1, 99) else 3.5, -1.25, 0.75]}}}
            out.append(record)
    return out


def test_a_row_the_comparison_does_not_read_never_withholds_a_drift():
    """Rank 1's extra_json not read only at steps 0 and 150, neither of which the comparison at step 99 reads (both
    ranks' rows at 99 were read, and rank 1 has one attempt): the drift at 99 is raised, as it is with every row read,
    beside replica_drift read not checked. Before Dec 1, 2026 every step between a rank's lowest and highest row not
    read was withheld."""
    from test_columns_not_read import unreadable

    records = _observed_pair()
    at = {(r["rank"], r["step"]): place for place, r in enumerate(records)}
    clean, _ = _judged_view(records)
    for places in ({at[1, 0], at[1, 150]}, {at[1, 0]}, {at[1, 150]}):
        made, got = _judged_view(unreadable(records, places, "extra_json"))
        assert made["replica"]["replica_drift"] == clean["replica"]["replica_drift"] != []
        assert "not_raised" not in made["replica"]
        assert [i["step"] for i in got["run_incidents"] if i["kind"] == "replica_drift"] == [99]
        assert got["kind_checks"]["replica_drift"]["value"] == "unavailable"


def _drifts(made: dict) -> list[tuple]:
    return [(e["step"], e["launch"], tuple(e["group"]), tuple(e.get("parameters") or ()))
            for e in made["replica"]["replica_drift"] if e.get("source") == "replica"]


def _reads(records: list[dict], place: int, drift: tuple) -> bool:
    """Whether the comparison of `drift` (step, launch, group) reads the row at `place`, worked out here from the
    readable records on their own: a row at the drift's step, of any rank; or, for a rank of its group, a row of an
    attempt that first came before the attempt keeping the launch for it (the attempt of its first row, in the order
    written, that names the launch), since such a row may have named the launch first. A row of the keeping attempt
    itself, at another step, changes nothing the comparison takes."""
    row, (step, launch, group, _) = records[place], drift
    if row["step"] == step:
        return True
    rank = row["rank"]
    if rank not in group:
        return False
    own = [(at, r) for at, r in enumerate(records) if r["rank"] == rank]
    first = next(((at, r) for at, r in own if (r.get("replica") or {}).get("launch") == launch), None)
    if first is None:
        return False
    seen = []
    for at, r in own:
        if r.get("attempt", 0) not in seen:
            seen.append(r.get("attempt", 0))
    attempt = row.get("attempt", 0)
    return attempt != first[1].get("attempt", 0) and seen.index(attempt) < seen.index(first[1].get("attempt", 0))


def _restarted_under_one_launch() -> list[dict]:
    """Rank 0 under launch L to step 99, observations at 49 and 99; rank 1's attempt 1 to step 60 under L (an
    observation at 49, equal), then its attempt 2 from step 50 still naming L (it read the launch an earlier start
    left), its observation at 99 off. Attempt 1 keeps L for rank 1, so attempt 2's row at 99 is set aside: no drift."""
    def observation(off: float) -> dict:
        return {"v": 1, "launch": "L", "group": [0, 1], "device": "cuda", "projection": "name-v1",
                "params": {"w": {"shape": [8], "dtype": "float32", "fp": [3.5 + off, -1.25, 0.75]}}}

    out = []
    for rank, attempt, steps in ((0, 1, range(100)), (1, 1, range(61)), (1, 2, range(50, 100))):
        for s in steps:
            record = {"schema_version": 1, "run_id": "again", "rank": rank, "attempt": attempt, "step": s,
                      "ts": 1000.0 + attempt * 1000 + s, "grad_norm": 1.0}
            if s in (49, 99):
                record["replica"] = observation(0.1 if (rank, attempt, s) == (1, 2, 99) else 0.0)
            out.append(record)
    return out


def test_the_row_that_keeps_a_launch_for_a_rank_not_read_withholds_the_drift_it_lets_through():
    """Rank 1's observation at step 49 of attempt 1, the row by which attempt 1 keeps launch L for it, not read:
    attempt 2's row at 99 under L, set aside on the readable records, would then be compared with rank 0's and drift.
    That drift is not raised: the row not read is of an attempt that came before the one now keeping L. A row of
    attempt 2 not read at another step withholds nothing."""
    from test_columns_not_read import unreadable

    records = _restarted_under_one_launch()
    clean, _ = _judged_view(records)
    assert _drifts(clean) == []
    keeper = next(at for at, r in enumerate(records) if (r["rank"], r["attempt"], r["step"]) == (1, 1, 49))
    made, got = _judged_view(unreadable(records, {keeper}, "extra_json"))
    assert _drifts(made) == []
    [held] = made["replica"]["not_raised"]
    assert (held["step"], held["not_read"]) == (99, [{"rank": 1, "column": "extra_json", "step": 49}])
    assert "rank 1's extra_json could not be read at step 49" in got["kind_checks"]["replica_drift"]["reason"]


def _replica_lists() -> list[tuple[str, list[dict]]]:
    from test_rank_judge import _fixture_sets

    found = [("two ranks, a drift at 99", _observed_pair(120)), ("launch_read_from_an_earlier_start", _launch_case()),
             ("rank 1 restarted under one launch", _restarted_under_one_launch())]
    for name, records in _fixture_sets():
        if len({r.get("rank", 0) for r in records}) > 1 and any("replica" in r for r in records):
            found.append((name, records))
    return found


def test_one_row_not_read_at_a_time_withholds_a_drift_only_where_its_comparison_reads_that_row():
    """Every list of records of several ranks with observations in the shared cases, and the two above, with one
    row's extra_json not read at a time: each drift raised on the readable records is raised again, unchanged, unless
    its comparison reads that row (`_reads`), and then it is not raised; no drift is raised that the readable records
    do not raise, and each one withheld is in `not_raised` and in the kind's reason."""
    from test_columns_not_read import unreadable

    lists = _replica_lists()
    assert len(lists) >= 10
    checked = withheld = raised = 0
    for name, records in lists:
        try:
            clean, _ = _judged_view(records)
        except (ValueError, KeyError):
            continue  # records the detectors refuse as a whole
        expected = _drifts(clean)
        for place in range(len(records)):
            made, got = _judged_view(unreadable(records, {place}, "extra_json"))
            now = _drifts(made)
            assert set(now) <= set(expected), (name, place, now, expected)
            for drift in expected:
                checked += 1
                if _reads(records, place, drift):
                    assert drift not in now, (name, place, drift)
                    withheld += 1
                else:
                    assert drift in now, (name, place, drift)
                    raised += 1
            reason = got["kind_checks"]["replica_drift"].get("reason") or ""
            for entry in made["replica"].get("not_raised", ()):
                assert f"was seen at step {entry['step']} and not raised" in reason, (name, place, reason)
    assert withheld > 5 and raised > 20, (checked, withheld, raised)


WITHHELD = "a difference between ranks 0, 1 was seen at step 99 and not raised, because rank 1's extra_json could not be read at step 99"


def test_every_reader_of_the_ranks_comparison_shows_a_drift_not_raised(tmp_path):
    """Through a real server and its judge: `launch_read_from_an_earlier_start` with rank 1's first row not readable.
    The drift is not raised, and the all-ranks view in Python, the command line's all-ranks view (text and --json),
    `runs` (text and --json), the compact file and the MCP server's all-ranks status each say what was seen and why
    it was not raised. One rank's own view, and `compare`, which reads one rank of each run, compare no ranks, so they
    show no comparison at all."""
    import os
    import subprocess
    import sys

    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    records = _launch_case()
    first = next(at for at, r in enumerate(records) if r["rank"] == 1)
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "1", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    run = records[0]["run_id"]
    folder = store / "runs" / run
    try:
        for rank in (0, 1):
            rows = []
            for at, record in enumerate(records):
                if record["rank"] == rank:
                    row = flight.record_to_row(record)
                    if at == first:
                        row["extra_json"] = BAD
                    rows.append(row)
            for row in rows:  # one batch a row: each attempt as its own stream batch, in the order written
                _put(server.endpoint, run, rank, [row])
        deadline = time.monotonic() + 120
        while "not_raised" not in ((ev.read_watchdog(folder / "watchdog.json") or {}).get("replica") or {}):
            assert time.monotonic() < deadline, "the judge's object with not_raised:\n" + "\n".join(server.err[-20:])
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    view = ev.all_ranks_evidence(folder)
    assert WITHHELD in view["kind_checks"]["replica_drift"]["reason"]
    assert any(WITHHELD in (e.get("reason") or "") for e in view["not_checked"])
    assert not [i for i in view["run_incidents"] if i["kind"] == "replica_drift"]
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def command(*argv) -> str:
        done = subprocess.run([sys.executable, "-m", "tensorquill", *argv], capture_output=True, text=True,
                              timeout=300, cwd=tmp_path, env=env)
        assert done.returncode == 0 and "Traceback" not in done.stderr, done.stdout + done.stderr
        return done.stdout

    said = {
        "--rank all": command(str(folder), "--rank", "all", "-o", str(tmp_path / "all.json")),
        "--rank all --json": (tmp_path / "all.json").read_text(encoding="utf-8"),
        "runs": command("runs", str(store), "--json"),
    }
    plain = tmp_path / "plain"
    plain.mkdir()
    for rank in (0, 1):
        (plain / f"{run}-plain.rank{rank}.jsonl").write_text("".join(
            json.dumps({**r, "run_id": f"{run}-plain"}) + "\n" for r in records if r["rank"] == rank), encoding="utf-8")
    said["runs text"] = command("runs", str(store))
    # compare reads one rank of each run, and so shows no comparison of ranks: it says nothing of the drift either.
    assert WITHHELD not in command("compare", str(folder), str(plain), "--rank", "1")
    from tensorquill.compact import compact_evidence

    said["compact"] = json.dumps(compact_evidence(json.loads(said["--rank all --json"])))
    from test_mcp_server import Client

    client = Client(folder, cwd=tmp_path, log=tmp_path / "mcp.log")
    try:
        client.initialize()
        said["mcp"] = json.dumps(client.call("get_all_ranks_status"))
    finally:
        client.kill()
    missing = [reader for reader, text in said.items() if WITHHELD not in text]
    assert missing == [], {reader: said[reader][:1500] for reader in missing}
