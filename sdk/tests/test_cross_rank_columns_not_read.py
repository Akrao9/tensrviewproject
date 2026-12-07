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
import math
from pathlib import Path

import pytest

from conftest import ProofSource
from tensorquill import evidence as ev
from tensorquill import evidence_common, evidence_replica
from tensorquill import flight

BAD = "{bad json"


# Each run and rank's source, kept across streams and servers: every `_put` claims the next 1,000 bytes of it, since
# a range sent again with another count of rows is refused.
_SOURCES: dict[tuple[str, int], ProofSource] = {}


def _put(endpoint: str, run: str, rank: int, rows: list[dict]) -> None:
    pa = pytest.importorskip("pyarrow")
    fl = pytest.importorskip("pyarrow.flight")
    from _judge_harness import bearer

    source = _SOURCES.setdefault((run, rank), ProofSource(run, rank))
    batch, proof = source.prove(pa.RecordBatch.from_pylist(rows, schema=flight.flight_schema()), source.end + 1000)
    client = fl.FlightClient(endpoint)
    try:
        writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", run, f"rank={rank}"), batch.schema,
                                       fl.FlightCallOptions(headers=bearer(endpoint)))
        steps = [row["step"] for row in rows]
        metadata = {"schema_version": flight.SCHEMA_VERSION, "run_id": run, "rank": rank, "min_step": min(steps),
                    "max_step": max(steps), "end_byte_offset": source.end, **proof}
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
    assert check["not_raised"]["not_raised"]["count"] == 1
    assert check["not_raised"]["not_raised"]["listed"][0]["not_read"] == held["not_read"]
    assert ev._withheld_words(check["not_raised"]).startswith(
        "a difference between ranks 0-1 was seen at step 99 and not raised, because rank 1's extra_json could not be"
        " read at step 99")
    # Without holding it back, the gap raised a drift: what the rule is for.
    kept = jd._hold_back
    try:
        jd._hold_back = lambda *_: None
        made, _ = _judged_view(unreadable(records, {first_of_rank_1}, "extra_json"))
    finally:
        jd._hold_back = kept
    assert [i["step"] for i in made["replica"]["replica_drift"]] == [99]


@pytest.mark.parametrize("then", ["c804308", "b2cb4ea", "3f5ff29", "f60e0eb", "0be6238", "29aa648", "d9b29d7",
                                  "before_settings", "b0675f0"])
def test_an_object_made_before_the_mark_is_made_again_once_at_the_first_look(tmp_path, monkeypatch, then):
    """An object made by a judge before the cross-rank count of columns not read (its `made_with` without
    `columns_not_read`, and no `columns_not_read`, as at c804308), or before a drift was withheld only where its
    comparison needed a row not read (`columns_not_read` 1, as at 2e5e789 and b2cb4ea), or before the step entries
    named the ranks' numerical settings (`made_with` with `columns_not_read` 7 and without `numerical_settings`,
    `before_settings`), or before a row not read gave no judgment of its own in `legacy` and a rank's spreads not
    raised were bounded (`columns_not_read` 7 beside `numerical_settings` 2 and `activation_compare` 1, as at
    b0675f0), with every
    report current and its `covers` matching: a judge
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
                  **({"columns_not_read": {"b2cb4ea": 1, "3f5ff29": 2, "f60e0eb": 3, "0be6238": 4,
                                           "29aa648": 5, "d9b29d7": 6, "before_settings": 7, "b0675f0": 7}[then]}
                     if then != "c804308" else {}),
                  **({"numerical_settings": 2, "activation_compare": 1} if then == "b0675f0" else {})}
        made_now = jd._object

        def made_then(*args, **kwargs):
            found = made_now(*args, **kwargs)
            if then not in ("before_settings", "b0675f0"):
                found["replica"].pop("columns_not_read", None)
            return found

        monkeypatch.setattr(jd, "_object", made_then)
        monkeypatch.setattr(jd.Judge, "made_with", lambda self: dict(before))
        old = jd.Judge(store, address, token, interval=0.2)
        looks(old, judged, "object from the earlier judge")
        assert status()["replica"]["made_with"] == before
        assert ("columns_not_read" in status()["replica"]) is (then in ("before_settings", "b0675f0"))
        monkeypatch.undo()
        reads: list = []
        monkeypatch.setattr(jd, "PART_READS", reads)
        new = jd.Judge(store, address, token, interval=0.2)
        new.look()
        first = len(reads)
        deadline = time.monotonic() + 30
        while not ("columns_not_read" in (status().get("replica") or {})
                   and status()["replica"].get("made_with") == new.made_with()):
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


def _attempts_and_keeper(records: list[dict], rank: int, launch) -> tuple[list, object]:
    """The rank's attempts in the order they first came, and the attempt of its first row, in the order written, that
    names `launch` (None when none does): the attempt that keeps the launch for it."""
    order, keeper = [], None
    for r in records:
        if r["rank"] != rank:
            continue
        if r.get("attempt", 0) not in order:
            order.append(r.get("attempt", 0))
        if keeper is None and (r.get("replica") or {}).get("launch") == launch:
            keeper = r.get("attempt", 0)
    return order, keeper


def _reads(records: list[dict], place: int, drift: tuple) -> bool:
    """Whether the comparison of `drift` (step, launch, group) reads the row at `place`, worked out here from the
    records as the store's reader gives them back (`row_to_record`, which takes a gathered spread and its scope from
    extra_json too): a row at the drift's step, of any rank and any attempt (with its extra_json not read, it may
    have held a gathered spread covering the step); or, for a rank of its group, a row of an attempt that came before
    the one keeping the launch for it (the attempt of its first row, in the order written, that names the launch),
    since such a row may have named the launch first. A row of the keeping attempt itself, at another step, changes
    nothing the comparison takes."""
    row, (step, launch, group, _) = records[place], drift
    if row["step"] == step:
        return True
    order, keeper = _attempts_and_keeper(records, row["rank"], launch)
    if row["rank"] not in group or keeper is None:
        return False
    return order.index(row.get("attempt", 0)) < order.index(keeper)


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
    assert "rank 1's extra_json could not be read at step 49" in ev._withheld_words(
        got["kind_checks"]["replica_drift"]["not_raised"])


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
            summary = got["kind_checks"]["replica_drift"].get("not_raised")
            if made["replica"].get("not_raised"):
                assert summary["not_raised"]["count"] == len(made["replica"]["not_raised"]), (name, place)
                reason = ev._withheld_words(summary)
                for entry in made["replica"]["not_raised"][:ev.NOT_RAISED_LISTED]:
                    assert f"was seen at step {entry['step']} and not raised" in reason, (name, place, reason)
    assert withheld > 5 and raised > 20, (checked, withheld, raised)


def test_every_row_not_read_tried_with_a_gathered_spread_in_extra_json_raises_no_drift_the_store_would_not():
    """The sweep again, each hidden row first given a gathered spread of its step's observed parameters, under its
    step's launch and group, carried in extra_json (its `replica_spread` column null) as the store's reader merges it
    back: read cleanly it covers the step; with its extra_json not read, no drift is raised that the readable store
    does not raise, and a drift is withheld exactly where its comparison reads the hidden row. With a narrowing put
    back that sets aside a row of an attempt after the one keeping the launch when its `replica_spread` column is
    null (taking the null column for "no spread"), 4 of the 183 rows tried here raise a drift the readable store does
    not (measured Dec 1, 2026), and this test fails."""
    lists = _replica_lists()
    tried = 0
    for name, records in lists:
        try:
            _judged_view(records)
        except (ValueError, KeyError):
            continue
        observed = {}
        for r in records:
            observation = r.get("replica")
            if isinstance(observation, dict) and isinstance(observation.get("params"), dict) and observation["params"]:
                observed.setdefault(r["step"], (observation.get("launch"), observation.get("group") or [],
                                                sorted(observation["params"])))
        for place, record in enumerate(records):
            if record["step"] not in observed:
                continue
            tried += 1
            launch, group, names = observed[record["step"]]
            rows = [flight.record_to_row(r) for r in records]
            rows[place] = _spread_in_extra_json(record, launch, group, names)
            readable = [flight.row_to_record(dict(r)) for r in rows]
            assert readable[place].get("replica_spread") and readable[place].get("replica_spread_scope")
            expected = _drifts(_judged_view(readable)[0])
            rows[place] = dict(rows[place], extra_json=BAD)
            now = _drifts(_judged_view([flight.row_to_record(dict(r)) for r in rows])[0])
            assert set(now) <= set(expected), (name, place, now, expected)
            for drift in expected:
                assert (drift not in now) == _reads(readable, place, drift), (name, place, drift)
    assert tried > 50, tried


WITHHELD = "a difference between ranks 0-1 was seen at step 99 and not raised, because rank 1's extra_json could not be read at step 99"
RUNS_LINE = "1 difference between ranks seen and not raised (step 99)"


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
    assert view["kind_checks"]["replica_drift"]["not_raised"]["not_raised"]["count"] == 1
    assert sum(WITHHELD in (e.get("reason") or "") for e in view["not_checked"]) == 1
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
    missing = [reader for reader, text in said.items() if (RUNS_LINE if reader.startswith("runs") else WITHHELD) not in text]
    assert missing == [], {reader: said[reader][:1500] for reader in missing}


def _observation(group, off: float = 0.0, launch: str = "L") -> dict:
    return {"v": 1, "launch": launch, "group": list(group), "device": "cuda", "projection": "name-v1",
            "params": {"w": {"shape": [8], "dtype": "float32", "fp": [3.5 + off, -1.25, 0.75]}}}


def _drift_then_a_restart() -> list[dict]:
    """Ranks 0 and 1 under launch L, observations at 49 and 99, rank 1 off at 99 (a drift); then rank 1's attempt 2,
    still naming L, from step 90 to 119, its own row at 99 set aside since attempt 1 keeps L for rank 1."""
    out = []
    for rank, attempt, steps in ((0, 1, range(120)), (1, 1, range(100)), (1, 2, range(90, 120))):
        for s in steps:
            record = {"schema_version": 1, "run_id": "aside", "rank": rank, "attempt": attempt, "step": s,
                      "ts": 1000.0 + attempt * 1000 + s, "grad_norm": 1.0}
            if s in (49, 99):
                record["replica"] = _observation([0, 1], 0.1 if (rank, attempt, s) == (1, 1, 99) else 0.0)
            out.append(record)
    return out


def _spread_in_extra_json(record: dict, launch, group, names) -> dict:
    """`record`'s stored row with a gathered spread of `names` (each 0) and its scope carried in extra_json, its
    `replica_spread` column null: as an SDK before Nov 22, 2026 wrote the whole map there when an entry was refused,
    and as any other sender can. The store's reader merges it back (`flight.row_to_record`)."""
    row = flight.record_to_row(record)
    extra = json.loads(row["extra_json"]) if row.get("extra_json") else {}
    extra.update(replica_spread={name: [0.0, 0.0] for name in names},
                 replica_spread_scope={"launch": launch, "group": list(group)})
    row["replica_spread"], row["extra_json"] = None, json.dumps(extra, sort_keys=True)
    return row


def _restart_rows_with_a_spread_in_extra_json() -> tuple[list[dict], int]:
    """`_drift_then_a_restart` as stored rows, rank 1's attempt-2 row at step 99 holding a gathered spread of `w`
    under launch L and group [0, 1] in extra_json; and that row's place."""
    records = _drift_then_a_restart()
    at = next(i for i, r in enumerate(records) if (r["rank"], r["attempt"], r["step"]) == (1, 2, 99))
    rows = [flight.record_to_row(r) for r in records]
    rows[at] = _spread_in_extra_json(records[at], "L", [0, 1], ["w"])
    return rows, at


def test_a_row_whose_extra_json_was_not_read_may_have_held_a_gathered_spread_so_it_withholds():
    """Rank 1's row at step 99 of attempt 2, after the attempt keeping L for it, holds a gathered
    spread of `w` that the store's reader takes from extra_json. Read, it covers the step: no drift. Its extra_json
    not read, the judge cannot know it held none, so the drift at 99 is not raised but listed under `not_raised`. A
    rule that set such a row aside, taking its null `replica_spread` column for "no spread", raised the drift."""
    rows, at = _restart_rows_with_a_spread_in_extra_json()
    clean, _ = _judged_view([flight.row_to_record(dict(r)) for r in rows])
    assert _drifts(clean) == []
    rows[at] = dict(rows[at], extra_json=BAD)
    made, got = _judged_view([flight.row_to_record(dict(r)) for r in rows])
    assert _drifts(made) == [] and not [i for i in got["run_incidents"] if i["kind"] == "replica_drift"]
    [held] = made["replica"]["not_raised"]
    assert (held["step"], held["not_read"]) == (99, [{"rank": 1, "column": "extra_json", "step": 99}])


def test_a_row_that_may_have_held_a_gathered_spread_withholds_through_a_real_server(tmp_path):
    """The same rows over DoPut to a server and its judge, read cleanly and with the row's extra_json not readable:
    neither status raises a drift, the second lists it under `not_raised`, and its all-ranks view is not unhealthy."""
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    rows, at = _restart_rows_with_a_spread_in_extra_json()
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "50", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    folders = {}
    try:
        for name, bad in (("aside-read", False), ("aside-not-read", True)):
            stored = [dict(r, run_id=name, extra_json=(BAD if bad and i == at else r.get("extra_json")))
                      for i, r in enumerate(rows)]
            for rank, attempt in ((0, 1), (1, 1), (1, 2)):
                _put(server.endpoint, name, rank, [r for r in stored if (r["rank"], r["attempt"]) == (rank, attempt)])
            folders[name] = store / "runs" / name

        def covered(folder):
            replica = (ev.read_watchdog(folder / "watchdog.json") or {}).get("replica") or {}
            covers = replica.get("covers") or {}
            return covers.get("0") == [1, 119] and covers.get("1") == [2, 119]

        deadline = time.monotonic() + 120
        while not all(covered(f) for f in folders.values()):
            assert time.monotonic() < deadline, "the judge's objects:\n" + "\n".join(server.err[-20:])
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    read = ev.read_watchdog(folders["aside-read"] / "watchdog.json")["replica"]
    not_read = ev.read_watchdog(folders["aside-not-read"] / "watchdog.json")["replica"]
    assert read["replica_drift"] == [] and "not_raised" not in read
    assert not_read["replica_drift"] == [] and [e["step"] for e in not_read["not_raised"]] == [99]
    view = ev.all_ranks_evidence(folders["aside-not-read"])
    assert not [i for i in view["run_incidents"] if i["kind"] == "replica_drift"]
    assert view["run_state"]["state"] != "unhealthy", view["run_state"]


def test_a_step_left_not_compared_by_a_row_not_read_is_listed():
    """Two shapes that left nothing in `not_raised` and vanished unlisted: a group member's own row at the step not
    read (the group then insufficient), and a non-member's row of an earlier attempt not read (its later attempt's
    row, set aside on the readable records, then overlaps the group: not established). Each is under
    `not_compared_unread` with the step and the row not read, and the kind's reason says so."""
    from test_columns_not_read import unreadable

    records = _observed_pair(120)
    own = next(at for at, r in enumerate(records) if (r["rank"], r["step"]) == (1, 99))
    made, got = _judged_view(unreadable(records, {own}, "extra_json"))
    [entry] = made["replica"]["not_compared_unread"]
    assert (entry["step"], entry["coverage"], entry["not_read"]) == (99, "insufficient", [
        {"rank": 1, "column": "extra_json", "step": 99}])
    # Rank 2, outside the group of ranks 0 and 1: its attempt 1 names L at step 49 (group [1, 2]), its attempt 2
    # names L again at step 99, set aside while attempt 1's row is read.
    more = []
    for attempt, steps in ((1, range(60)), (2, range(50, 120))):
        for s in steps:
            record = {"schema_version": 1, "run_id": "pair", "rank": 2, "attempt": attempt + 10, "step": s,
                      "ts": 1000.0 + attempt * 1000 + s, "grad_norm": 1.0}
            if (attempt, s) in ((1, 49), (2, 99)):
                record["replica"] = _observation([1, 2])
            more.append(record)
    records = _observed_pair(120) + more
    clean, _ = _judged_view(records)
    assert "not_compared_unread" not in clean["replica"]
    first = next(at for at, r in enumerate(records) if (r["rank"], r["attempt"], r["step"]) == (2, 11, 49))
    made, got = _judged_view(unreadable(records, {first}, "extra_json"))
    listed = [e for e in made["replica"]["not_compared_unread"] if e["step"] == 99]
    assert listed and listed[0]["coverage"] == "not_established" and listed[0]["not_read"] == [
        {"rank": 2, "column": "extra_json", "step": 49}], made["replica"]["steps"]


def _many_unread(rows: int, drifts: int):
    """The cross-rank state of rank 1 with `rows` rows of attempt 1 not read, before attempt 2 that keeps launch L,
    and a comparison holding `drifts` drifts of the group of ranks 0 and 1, one a step."""
    from tensorquill import flight
    from tensorquill import judge as jd

    crosses = {0: jd.RankCross(0), 1: jd.RankCross(1)}
    mark = flight.ColumnsNotRead(extra_json="x")
    crosses[1].feed([{"run_id": "many", "rank": 1, "attempt": 1, "step": s, flight.COLUMNS_NOT_READ: mark}
                     for s in range(rows)])
    for rank in (0, 1):
        crosses[rank].feed([{"run_id": "many", "rank": rank, "attempt": 2, "step": rows + s,
                             "replica": _observation([0, 1])} for s in range(0, drifts * 10, 10)])
    replica = {"steps": [], "tolerance": 1e-6, "replica_drift": [
        {"step": rows + s, "launch": "L", "group": [0, 1], "source": "replica", "parameters": ["w"]}
        for s in range(0, drifts * 10, 10)]}
    return crosses, replica


def test_holding_back_costs_the_same_however_many_rows_were_not_read():
    """Counted, not timed: the lines of Python `_hold_back` runs are the same with 650 rows not read as with 65,000,
    for 650 drifts (none sorts or walks a rank's rows a drift), and every drift is withheld by the lowest row not read.
    Before Dec 1, 2026 each drift sorted its rank's rows of earlier attempts: 10.44 s at 65,000 rows and 6,500 drifts
    (the comparison itself 0.27 s)."""
    import sys

    from tensorquill import judge as jd

    lines = []
    for rows in (650, 65_000):
        crosses, replica = _many_unread(rows, 650)
        counted = [0]

        def tracer(frame, event, arg):
            if frame.f_code.co_filename != jd.__file__:  # every frame of judge.py, a generator's among them
                return None
            if event == "line":
                counted[0] += 1
            return tracer

        sys.settrace(tracer)
        try:
            jd._hold_back(replica, crosses)
        finally:
            sys.settrace(None)
        assert len(replica["not_raised"]) == 650 and replica["replica_drift"] == []
        assert {tuple(e["not_read"][0].items()) for e in replica["not_raised"]} == {
            (("rank", 1), ("column", "extra_json"), ("step", 0))}
        lines.append(counted[0])
    assert lines[0] == lines[1], lines


def _withheld_many(count: int) -> list[dict]:
    """Two ranks whose observations at `count` steps all differ, every one withheld: rank 1's row at step 0 of
    attempt 1, before the attempt 2 that keeps launch L for it, is the one not read."""
    out = [{"schema_version": 1, "run_id": "many", "rank": 1, "attempt": 1, "step": 0, "ts": 1000.0, "grad_norm": 1.0}]
    for rank, attempt in ((0, 1), (1, 2)):
        for s in range(1, 2 * count + 2):
            record = {"schema_version": 1, "run_id": "many", "rank": rank, "attempt": attempt, "step": s,
                      "ts": 1000.0 + s, "grad_norm": 1.0}
            if s % 2 == 0:
                record["replica"] = _observation([0, 1], 0.1 if rank == 1 else 0.0)
            out.append(record)
    return out


@pytest.fixture(scope="module")
def withheld_stores(tmp_path_factory):
    """A real server and its judge given `_withheld_many` at 1, 3 and 500 drifts, rank 1's first row not readable."""
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    base = tmp_path_factory.mktemp("withheld")
    store = base / "store"
    server = JudgedServer(store, 0, "--flush-steps", "50", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    runs = {}
    try:
        for count in (1, 3, 500):
            run = f"many-{count}"
            records = [{**r, "run_id": run} for r in _withheld_many(count)]
            for rank in (0, 1):
                rows = []
                for at, record in enumerate(records):
                    if record["rank"] == rank:
                        row = flight.record_to_row(record)
                        if at == 0:
                            row["extra_json"] = BAD
                        rows.append(row)
                for attempt in sorted({row["attempt"] for row in rows}):
                    _put(server.endpoint, run, rank, [row for row in rows if row["attempt"] == attempt])
            runs[count] = store / "runs" / run
        deadline = time.monotonic() + 180
        while not all(len(((ev.read_watchdog(f / "watchdog.json") or {}).get("replica") or {}).get("not_raised") or ())
                      == count for count, f in runs.items()):
            assert time.monotonic() < deadline, "the judge's objects:\n" + "\n".join(server.err[-20:])
            time.sleep(0.2)
    finally:
        assert server.terminate() == 0
    return base, store, runs


def _outputs(base, store, folder) -> dict[str, str]:
    import os
    import subprocess
    import sys

    from tensorquill.compact import compact_evidence

    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def command(*argv) -> str:
        done = subprocess.run([sys.executable, "-m", "tensorquill", *argv], capture_output=True, text=True,
                              timeout=300, cwd=base, env=env)
        assert done.returncode == 0 and "Traceback" not in done.stderr, done.stdout + done.stderr
        return done.stdout

    out = base / f"{folder.name}.json"
    said = {"--rank all": command(str(folder), "--rank", "all", "-o", str(out)),
            "runs": command("runs", str(store)), "runs --json": command("runs", str(store), "--json")}
    said["--rank all --json"] = out.read_text(encoding="utf-8")
    said["compact"] = json.dumps(compact_evidence(json.loads(said["--rank all --json"])))
    said["view"] = json.dumps(ev.all_ranks_evidence(folder))
    from test_mcp_server import Client

    client = Client(folder, cwd=base, log=base / f"{folder.name}.mcp.log")
    try:
        client.initialize()
        said["mcp"] = json.dumps(client.call("get_all_ranks_status"))
    finally:
        client.kill()
    return said


def test_what_a_view_says_of_drifts_not_raised_is_bounded(withheld_stores):
    """1, 3 and 500 drifts not raised: each reader lists at most `NOT_RAISED_LISTED` of them, in words once an output
    (the kind's `not_checked` entry; the kind's own entry holds them as data, `runs` one count a run), and its output
    grows by under 2 KB from 1 to 500. Before Dec 1, 2026 500 drifts made a reason of 63,060 characters, written three
    times: 64 KB of --rank all text and a 63 KB line of runs."""
    base, store, runs = withheld_stores
    said = {count: _outputs(base, store, folder) for count, folder in runs.items()}
    for count in (1, 3, 500):
        listed = min(count, ev.NOT_RAISED_LISTED)
        for reader in ("--rank all", "--rank all --json", "compact", "view", "mcp"):
            words = said[count][reader]
            # The MCP server answers with its block as text and as structured content: one copy each.
            copies = words.count("every one is in the run's status") if reader == "mcp" else 1
            assert copies <= 2, (count, reader, copies)
            assert copies >= 1 and words.count("and not raised, because") == listed * copies, (count, reader)
            if count > ev.NOT_RAISED_LISTED:
                assert f"{count - listed} more drifts were not raised for a row not read between steps 12 and" in words, \
                    (count, reader)
                assert "every one is in the run's status" in words
        line = f"{count} difference{'s' if count != 1 else ''} between ranks seen and not raised"
        assert line in said[count]["runs"] and line in said[count]["runs --json"]
    # Text: the whole output. JSON: what it holds of the drifts not raised (any value under a key not_raised or
    # not_compared_unread, and any text that says one was not raised); the rest of a view grows with the steps
    # compared, as it did before (its replica's step entries), and the view's copy of the object holds no whole list.
    for reader in said[1]:
        if reader in ("--rank all", "runs"):
            sizes = [len(said[count][reader].encode()) for count in (1, 500)]
        else:
            sizes = [len(_withheld_bytes(json.loads(said[count][reader]))) for count in (1, 500)]
            assert '"not_compared_unread"' not in said[500][reader]
        assert 0 <= sizes[1] - sizes[0] < 2_048, (reader, sizes)


def _withheld_bytes(value, under: bool = False) -> bytes:
    """Every value under a key `not_raised` or `not_compared_unread`, and every text that says a drift was not raised."""
    if isinstance(value, dict):
        return b"".join(_withheld_bytes(v, under or k in ("not_raised", "not_compared_unread")) for k, v in value.items())
    if isinstance(value, list):
        return b"".join(_withheld_bytes(v, under) for v in value)
    text = json.dumps(value).encode()
    return text if under or (isinstance(value, str) and "not raised" in value) else b""


# --- a drift from a gathered spread whose record's extra_json was not read --------------------------------------


def _spreads_pair(drift_at: int | None = None) -> list[dict]:
    """Two ranks, a gathered spread of `w` every ten steps scoped to launch L and group [0, 1], all 0 but rank 1's at
    `drift_at` (0.5)."""
    out = []
    for rank in (0, 1):
        for s in range(100):
            record = {"schema_version": 1, "run_id": "spreads", "rank": rank, "attempt": 1, "step": s,
                      "ts": 1000.0 + s, "grad_norm": 1.0}
            if s % 10 == 0:
                record["replica_spread"] = {"w": [0.0, 0.5 if (rank, s) == (1, drift_at) else 0.0]}
                record["replica_spread_scope"] = {"launch": "L", "group": [0, 1]}
            out.append(record)
    return out


def _spread_replaced_in_extra_json(record: dict) -> dict:
    """`record`'s stored row with its typed `replica_spread` of `w` over the tolerance ([0, 0.5]) and a spread of 0 in
    its extra_json, which the store's reader takes in its place (`flight.row_to_record`)."""
    row = flight.record_to_row(record)
    row["replica_spread"] = [("w", [0.0, 0.5])]
    extra = json.loads(row["extra_json"]) if row.get("extra_json") else {}
    extra["replica_spread"] = {"w": [0.0, 0.0]}
    row["extra_json"] = json.dumps(extra, sort_keys=True)
    return row


def _spread_rows() -> tuple[list[dict], int]:
    """`_spreads_pair` as stored rows, rank 1's row at step 60 holding `_spread_replaced_in_extra_json`; its place."""
    records = _spreads_pair()
    at = next(i for i, r in enumerate(records) if (r["rank"], r["step"]) == (1, 60))
    rows = [flight.record_to_row(r) for r in records]
    rows[at] = _spread_replaced_in_extra_json(records[at])
    return rows, at


def _spread_drifts(made: dict, view: dict) -> list[tuple]:
    """The drifts from gathered spreads: the object's entries, and the ranks' incidents in the view."""
    return sorted([("object", e.get("step")) for e in made["replica"]["replica_drift"] if e.get("source") == "replica_spread"]
                  + [("rank", g["incident"].get("step")) for g in view["incident_groups"]
                     if g["incident"]["kind"] == "replica_drift"])


def test_a_gathered_spread_whose_extra_json_was_not_read_raises_no_drift():
    """Rank 1's row at step 60 holds a typed spread over the tolerance and, in its extra_json, the spread of 0 the
    store's reader takes in its place: read, no drift. Its extra_json not read, the typed spread stood and a drift was
    raised, by the judge's object and by the rank (the run unhealthy), at 92cec16 and at f60e0eb alike. Now neither
    raises it: the object lists it under `not_raised` (source replica_spread) and the rank's extra_json entry says so."""
    rows, at = _spread_rows()
    clean = [flight.row_to_record(dict(r)) for r in rows]
    assert clean[at]["replica_spread"] == {"w": [0.0, 0.0]}
    assert _spread_drifts(*_judged_view(clean)) == []
    rows[at] = dict(rows[at], extra_json=BAD)
    hidden = [flight.row_to_record(dict(r)) for r in rows]
    made, view = _judged_view(hidden)
    assert _spread_drifts(made, view) == []
    [held] = made["replica"]["not_raised"]
    assert (held["step"], held["source"], held["not_read"]) == (60, "replica_spread", [
        {"rank": 1, "column": "extra_json", "step": 60}])
    # The judgment of that spread on its own (`legacy`) agrees: not raised, and why.
    [legacy] = [e for e in made["replica"]["legacy"] if e["step"] == 60 and e["rank"] == 1]
    assert (legacy["drift"], legacy["not_raised"], legacy["not_read"]) == (None, True, held["not_read"])
    assert ev._withheld_words(view["kind_checks"]["replica_drift"]["not_raised"]).startswith(
        "a gathered spread over the tolerance (w) was seen at step 60 and not raised, because rank 1's extra_json could"
        " not be read at step 60: that column holds the spread's scope and can replace it, so a scope may have been lost")
    rank = ev.build_evidence([r for r in hidden if r["rank"] == 1])
    assert not [i for i in rank["incidents"] if i["kind"] == "replica_drift"]
    [entry] = [i for i in rank["not_checked"] if i.get("column") == "extra_json"]
    assert entry["not_raised"] == [{"step": 60, "source": "replica_spread"}]


def test_a_gathered_spread_whose_extra_json_was_not_read_through_a_real_server(tmp_path):
    """The same rows over DoPut to a server and its judge: no drift in the status, the rank's report or the
    all-ranks view, which is not unhealthy, and the status lists it under `not_raised`."""
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    rows, at = _spread_rows()
    rows[at] = dict(rows[at], extra_json=BAD)
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "50", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    folder = store / "runs" / "spreads"
    try:
        for rank in (0, 1):
            _put(server.endpoint, "spreads", rank, [r for r in rows if r["rank"] == rank])
        deadline = time.monotonic() + 120
        while not (judged(store, "spreads", {0: 99, 1: 99}) and "not_raised" in (
                (ev.read_watchdog(folder / "watchdog.json") or {}).get("replica") or {})):
            assert time.monotonic() < deadline, "the judge:\n" + "\n".join(server.err[-20:])
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    replica = ev.read_watchdog(folder / "watchdog.json")["replica"]
    assert [e for e in replica["replica_drift"] if e.get("source") == "replica_spread"] == []
    assert [(e["step"], e["source"]) for e in replica["not_raised"]] == [(60, "replica_spread")]
    report = json.loads((folder / "rank=1" / "incidents.json").read_text(encoding="utf-8"))
    assert not [i for i in report["incidents"] if i["kind"] == "replica_drift"]
    view = ev.all_ranks_evidence(folder)
    assert not [g for g in view["incident_groups"] if g["incident"]["kind"] == "replica_drift"]
    assert view["run_state"]["state"] != "unhealthy", view["run_state"]
    # runs names it as what it is: a gathered spread, not a difference between ranks.
    import os
    import subprocess
    import sys

    done = subprocess.run([sys.executable, "-m", "tensorquill", "runs", str(store), "--json"], capture_output=True,
                          text=True, timeout=300, cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
    assert "1 gathered spread over the tolerance seen and not raised (step 60)" in done.stdout, done.stdout[-2000:]
    assert "difference between ranks" not in done.stdout


def _spread_lists() -> dict[str, list[dict]]:
    """Two ranks gathering spreads every ten steps, a drift at step 60: scoped to launch L and group [0, 1], rank 1's
    alone or both ranks'; with no scope; and scoped with rank 1 started twice (an attempt to step 9, then another)."""
    def pair(scoped: bool, drifting: tuple, restart: bool = False) -> list[dict]:
        out = []
        for rank in (0, 1):
            for attempt, steps in (((1, range(10)), (2, range(100))) if (restart and rank == 1) else ((1, range(100)),)):
                for s in steps:
                    record = {"schema_version": 1, "run_id": "spreads", "rank": rank, "attempt": attempt, "step": s,
                              "ts": 1000.0 + attempt * 1000 + s, "grad_norm": 1.0}
                    if s % 10 == 0 or (restart and attempt == 1 and s == 5):
                        record["replica_spread"] = {"w": [0.0, 0.5 if (rank in drifting and s == 60) else 0.0]}
                        if scoped:
                            record["replica_spread_scope"] = {"launch": "L", "group": [0, 1]}
                    out.append(record)
        return out

    return {"scoped, rank 1": pair(True, (1,)), "scoped, both ranks": pair(True, (0, 1)),
            "no scope, rank 1": pair(False, (1,)), "scoped, rank 1 started twice": pair(True, (1,), restart=True)}


def _over_names(record: dict) -> set:
    """The parameters `record`'s gathered spread, as read, puts over the tolerance (not finite counts)."""
    names = set()
    for name, entry in (record.get("replica_spread") or {}).items():
        values = [v for v in entry if isinstance(v, (int, float))] if isinstance(entry, list) else []
        if any(not math.isfinite(v) or v > ev.DRIFT_TOLERANCE for v in values):
            names.add(str(name))
    return names


def _over(record: dict) -> bool:
    return bool(_over_names(record))


def _expected_spread_object(hidden: list[dict], place: int) -> tuple[dict, dict, dict]:
    """What the object holds of gathered spreads with the row at `place` not read, worked out from the records as the
    store's reader gives them (`hidden`: that row with no scope and its typed spread): the drifts raised with no scope
    (step: parameters, only those a row read with no scope puts over the tolerance where the row not read is at the
    step), the scoped ones ((step, launch, group): parameters, rows read only), and those not raised (step: every
    parameter the row not read puts over, its scope possibly lost, whether or not a row read raises it too)."""
    unscoped: dict = {}
    scoped: dict = {}
    for at, record in enumerate(hidden):
        names = _over_names(record)
        if not names:
            continue
        scope = record.get("replica_spread_scope")
        if isinstance(scope, dict) and scope.get("launch") is not None:
            scoped.setdefault((record["step"], scope["launch"], tuple(scope["group"])), set()).update(names)
        else:
            unscoped.setdefault(record["step"], {"read": set(), "not_read": set()})[
                "not_read" if at == place else "read"].update(names)
    raised = {step: held["read"] if step == hidden[place]["step"] else held["read"] | held["not_read"]
              for step, held in unscoped.items()}
    withheld = {step: held["not_read"] for step, held in unscoped.items()
                if step == hidden[place]["step"] and held["not_read"]}
    return {s: p for s, p in raised.items() if p}, scoped, withheld


def test_one_row_not_read_at_a_time_raises_every_certain_spread_drift_and_withholds_only_the_others():
    """Each list of `_spread_lists`, one row's extra_json not read at a time, plainly and with that row first given a
    typed spread over the tolerance that its extra_json replaces by 0 (`_spread_replaced_in_extra_json`). Against the
    records as the store's reader merges them (`row_to_record`): a spread's scope travels only in extra_json, so the
    row not read has none, and its typed spread may not be the one it held. Each entry the object holds is held to
    `_expected_spread_object` by its parameters: a drift from scoped spreads is raised with the parameters rows read
    put over (it rests on them); one with no scope with only the parameters a row read with no scope puts over; and
    every parameter the row not read puts over is under `not_raised`, its scope possibly lost. No parameter is raised that the readable store does not raise at that step. Each
    `legacy` entry reads its own row: the row not read's drift null with its `not_read` mark (`not_raised` when its
    typed spread is over), as written for every other. A rank's own drift is raised unless its own record there is
    the one not read."""
    tried = 0
    lists = {**_spread_lists(), "another drift's parameter": _a_parameter_of_another_drift()}
    for name, records in lists.items():
        for place, record in enumerate(records):
            for replaced in (False, True):
                if replaced and "replica_spread" not in record:
                    continue
                tried += 1
                rows = [flight.record_to_row(r) for r in records]
                if replaced:
                    rows[place] = _spread_replaced_in_extra_json(record)
                readable = [flight.row_to_record(dict(r)) for r in rows]
                readable_made, readable_view = _judged_view(readable)
                readable_params = {}
                for e in readable_made["replica"]["replica_drift"]:
                    if e.get("source") == "replica_spread":
                        readable_params.setdefault(e["step"], set()).update(e["parameters"])
                rows[place] = dict(rows[place], extra_json=BAD)
                hidden = [flight.row_to_record(dict(r)) for r in rows]
                made, view = _judged_view(hidden)
                where = (name, place, replaced)
                want_unscoped, want_scoped, want_withheld = _expected_spread_object(hidden, place)
                got = [e for e in made["replica"]["replica_drift"] if e.get("source") == "replica_spread"]
                assert {e["step"]: set(e["parameters"]) for e in got if e.get("launch") is None} == want_unscoped, where
                assert {(e["step"], e["launch"], tuple(e["group"])): set(e["parameters"])
                        for e in got if e.get("launch") is not None} == want_scoped, where
                assert {e["step"]: set(e["parameters"]) for e in made["replica"].get("not_raised", ())
                        if e.get("source") == "replica_spread"} == want_withheld, where
                for e in got:
                    assert set(e["parameters"]) <= readable_params.get(e["step"], set()), where
                # Legacy entries carry no attempt: held as a list for each rank and step (a rank started twice has two
                # rows at a step), each row's own judgment, the row not read's `not_raised` when it was over.
                legacy: dict = {}
                for entry in made["replica"].get("legacy", ()):
                    legacy.setdefault((entry["rank"], entry["step"]), []).append(
                        (entry["drift"], entry.get("not_raised", False), bool(entry.get("not_read"))))
                want_legacy: dict = {}
                for at, r in enumerate(hidden):
                    if "replica_spread" in r and "replica" not in r:
                        judged = (None, _over(r), True) if at == place else (_over(r), False, False)
                        want_legacy.setdefault((r["rank"], r["step"]), []).append(judged)
                assert {k: sorted(v, key=repr) for k, v in legacy.items()} == \
                    {k: sorted(v, key=repr) for k, v in want_legacy.items()}, where
                ranks_now = [g["incident"]["step"] for g in view["incident_groups"] if g["incident"]["kind"] == "replica_drift"]
                ranks_then = [g for g in readable_view["incident_groups"] if g["incident"]["kind"] == "replica_drift"]
                assert set(ranks_now) <= {g["incident"]["step"] for g in ranks_then}, where
    assert tried > 800, tried


def test_a_scoped_spread_drift_is_raised_whatever_row_was_not_read():
    """Both ranks gather the same spread over the tolerance at step 60, scoped; rank 0's row at 60 not read: rank 1's
    row, read, carries the drift under its scope, so it is raised (it was withheld at 0be6238). And a row of rank 1's
    first attempt not read, at step 5, withholds nothing at 60."""
    lists = _spread_lists()
    records = lists["scoped, both ranks"]
    at = next(i for i, r in enumerate(records) if (r["rank"], r["step"]) == (0, 60))
    made, _ = _judged_view(unreadable_rows(records, {at}))
    assert [(e["step"], e.get("launch")) for e in made["replica"]["replica_drift"]
            if e.get("source") == "replica_spread"] == [(60, "L")]
    records = lists["scoped, rank 1 started twice"]
    at = next(i for i, r in enumerate(records) if (r["rank"], r["attempt"], r["step"]) == (1, 1, 5))
    made, _ = _judged_view(unreadable_rows(records, {at}))
    assert [(e["step"], e.get("launch")) for e in made["replica"]["replica_drift"]
            if e.get("source") == "replica_spread"] == [(60, "L")]
    assert "not_raised" not in made["replica"]


def unreadable_rows(records: list[dict], places: set) -> list[dict]:
    rows = [flight.record_to_row(r) for r in records]
    return [flight.row_to_record(dict(row, extra_json=BAD) if at in places else row) for at, row in enumerate(rows)]


def test_a_rank_s_spreads_not_raised_are_counted_with_their_last_step():
    """Rank 1's spread over the tolerance at step 0, read, raises its drift; then 30 more at steps 10 to 300, each
    record's extra_json not read: its extra_json entry lists the first five steps of those and counts every one with
    the last, past the drift raised at 0 (the rule reads on for them), keys and words alike."""
    records = [{"schema_version": 1, "run_id": "many", "rank": 1, "attempt": 1, "step": s, "ts": 1000.0 + s,
                "grad_norm": 1.0, "replica_spread": {"w": [0.0, 0.5]}} for s in range(0, 310, 10)]
    rank = ev.build_evidence(unreadable_rows(records, set(range(1, len(records)))))
    assert [(i["kind"], i["step"]) for i in rank["incidents"] if i["kind"] == "replica_drift"] == [("replica_drift", 0)]
    [entry] = [i for i in rank["not_checked"] if i.get("column") == "extra_json"]
    assert [e["step"] for e in entry["not_raised"]] == [10, 20, 30, 40, 50]
    assert (entry["not_raised_count"], entry["not_raised_last_step"]) == (30, 300)
    assert "at steps 10, 20, 30, 40, 50 and 25 more, the last at step 300, and not raised" in entry["reason"]
    assert len(entry["reason"]) < 800


def test_the_words_for_what_more_was_not_raised_count_one_and_the_rest():
    """Past the five listed: one more is said as one, at its step; more as their number, between the first and last
    step of those not listed (not of every one)."""
    def entry(step, **more):
        return {"step": step, "source": "replica", "launch": "L", "group": [0, 1], "parameters": ["w"],
                "not_read": [{"rank": 1, "column": "extra_json", "step": step}], **more}

    replica = {"not_raised": [entry(s) for s in (5, 6, 7, 8, 9, 40)],
               "not_compared_unread": [entry(s, coverage="insufficient") for s in (1, 2, 3, 4, 10, 15, 30)]}
    words = ev._withheld_words(ev._withheld_summary(replica))
    assert "1 more drift was not raised for a row not read at step 40" in words
    assert "2 more steps were left not compared for a row not read between steps 15 and 30" in words


def _observed_with_a_spread(run: str, rank: int) -> list[dict]:
    """A rank observing at steps 49 and 99 (equal), and gathering a spread over the tolerance at step 60."""
    out = []
    for s in range(100):
        record = {"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": s, "ts": 1000.0 + s,
                  "grad_norm": 1.0}
        if s in (49, 99):
            record["replica"] = _observation([0, 1])
        if s == 60:
            record["replica_spread"] = {"w": [0.0, 0.5]}
        out.append(record)
    return out


def test_a_rank_with_observations_and_a_spread_not_raised_reads_replica_drift_unavailable():
    """A rank whose records hold observations too: the comparison of observations (`replica_kind_check`) made its
    `replica_drift` not_configured (one rank) or checked, over the `unavailable` its extra_json not read at step 60
    had set while a spread there was withheld. It reads unavailable, with that entry's check and reason."""
    records = _observed_with_a_spread("k", 1)
    check = ev.build_evidence(unreadable_rows(records, {60}))["kind_checks"]["replica_drift"]
    assert (check["value"], check["check"]) == ("unavailable", "columns_not_read")
    assert "a gathered spread over the tolerance was seen at step 60 and not raised" in check["reason"]
    assert ev.build_evidence(records)["kind_checks"]["replica_drift"]["value"] == "checked"


def test_a_rank_with_observations_and_a_spread_not_raised_through_a_real_server(tmp_path):
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "50", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    try:
        for rank in (0, 1):
            rows = [flight.record_to_row(r) for r in _observed_with_a_spread("k", rank)]
            if rank == 1:
                rows[60] = dict(rows[60], extra_json=BAD)
            _put(server.endpoint, "k", rank, rows)
        deadline = time.monotonic() + 120
        while not judged(store, "k", {0: 99, 1: 99}):
            assert time.monotonic() < deadline, "\n".join(server.err[-20:])
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    report = json.loads((store / "runs" / "k" / "rank=1" / "incidents.json").read_text(encoding="utf-8"))
    check = report["kind_checks"]["replica_drift"]
    assert (check["value"], check["check"]) == ("unavailable", "columns_not_read"), check
    assert not [i for i in report["incidents"] if i["kind"] == "replica_drift"]
    view = ev.all_ranks_evidence(store / "runs" / "k")
    assert view["kind_checks"]["replica_drift"]["value"] == "unavailable"


def _rec(rank: int, step: int, **more) -> dict:
    return {"schema_version": 1, "run_id": "params", "rank": rank, "attempt": 1, "step": step, "ts": 1000.0 + step,
            "grad_norm": 1.0, **more}


def _a_parameter_of_another_drift(steps: int = 30) -> list[dict]:
    """At step 20 rank 0's spread of `w` over the tolerance with no scope, and rank 1's of `v` over it under launch L
    and group [0, 1]: as written, two drifts, (20, no scope, [w]) and (20, L [0, 1], [v])."""
    records = [_rec(rank, s) for rank in (0, 1) for s in range(steps)]
    records[20]["replica_spread"] = {"w": [0.0, 0.5]}
    records[steps + 20].update(replica_spread={"v": [0.0, 0.5]}, replica_spread_scope={"launch": "L", "group": [0, 1]})
    return records


def test_a_drift_with_no_scope_lists_only_the_parameters_rows_read_put_over():
    """Rank 1's row at 20 not read: its `v` lost its scope and was counted with the drift with no scope, which then
    listed [v, w] with nothing in `not_raised` (v moved to another drift, the scoped one neither raised nor listed).
    The drift with no scope lists [w], which rank 0's read row puts over; [v] is under `not_raised` with the row not
    read. Rank 0's legacy entry keeps its drift; rank 1's says not raised."""
    records = _a_parameter_of_another_drift()
    read = _judged_view(records)[0]["replica"]
    assert sorted(((e["step"], e.get("launch") or "", tuple(e["parameters"])) for e in read["replica_drift"])) == [
        (20, "", ("w",)), (20, "L", ("v",))]
    made = _judged_view(unreadable_rows(records, {50}))[0]["replica"]
    assert [(e["step"], e.get("launch"), e["parameters"]) for e in made["replica_drift"]] == [(20, None, ["w"])]
    assert [(e["step"], e["parameters"], e["not_read"]) for e in made["not_raised"]] == [
        (20, ["v"], [{"rank": 1, "column": "extra_json", "step": 20}])]
    assert sorted((e["rank"], e["drift"], e.get("not_raised")) for e in made["legacy"]) == [
        (0, True, None), (1, None, True)]


def test_a_scoped_drift_raised_keeps_the_legacy_entry_of_its_read_row():
    """At step 60 rank 0's read row holds a scoped spread of `w` over the tolerance, rank 1's row not read a typed
    spread of `v` its extra_json replaces by 0: the scoped drift (60, L, [w]) is raised, [v] is under `not_raised`,
    rank 0's legacy entry keeps drift true (every legacy entry at a step with something withheld was blanked) and only
    rank 1's says not raised."""
    records = [_rec(rank, s) for rank in (0, 1) for s in range(70)]
    records[60].update(replica_spread={"w": [0.0, 0.5]}, replica_spread_scope={"launch": "L", "group": [0, 1]})
    records[130]["replica_spread"] = {"v": [0.0, 0.5]}
    rows = [flight.record_to_row(r) for r in records]
    extra = json.loads(rows[130]["extra_json"]) if rows[130].get("extra_json") else {}
    extra["replica_spread"] = {"v": [0.0, 0.0]}
    rows[130]["extra_json"] = json.dumps(extra)
    rows[130] = dict(rows[130], extra_json=BAD)
    made = _judged_view([flight.row_to_record(dict(r)) for r in rows])[0]["replica"]
    assert [(e["step"], e.get("launch"), e["parameters"]) for e in made["replica_drift"]] == [(60, "L", ["w"])]
    assert [(e["step"], e["parameters"]) for e in made["not_raised"]] == [(60, ["v"])]
    assert sorted((e["rank"], e["drift"], e.get("not_raised")) for e in made["legacy"]) == [
        (0, True, None), (1, None, True)]


def test_a_read_spread_at_exactly_the_tolerance_makes_nothing_certain():
    """Rank 0's read row at 20 has `w` at exactly the tolerance, which is not over it; rank 1's row not read has `w`
    over it: the drift rests on the row not read alone, and is withheld."""
    records = [_rec(rank, s) for rank in (0, 1) for s in range(30)]
    records[20]["replica_spread"] = {"w": [0.0, ev.DRIFT_TOLERANCE]}
    records[50]["replica_spread"] = {"w": [0.0, 0.5]}
    made = _judged_view(unreadable_rows(records, {50}))[0]["replica"]
    assert [e for e in made["replica_drift"] if e.get("source") == "replica_spread"] == []
    assert [(e["step"], e["parameters"]) for e in made["not_raised"]] == [(20, ["w"])]


def test_a_drift_with_no_scope_through_a_real_judge_stopped_and_started_between_parts(tmp_path):
    """`_a_parameter_of_another_drift` over DoPut in two parts, the server and its judge stopped after the first and
    started again before the second, so the ranks are read whole at the second start: the object raises (20, no
    scope, [w]) and lists [v] under `not_raised`, and the legacy entries are as in process."""
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    records = _a_parameter_of_another_drift(40)
    rows = [flight.record_to_row(r) for r in records]
    rows[60] = dict(rows[60], extra_json=BAD)  # rank 1's row at step 20
    store = tmp_path / "store"
    folder = store / "runs" / "params"
    for part, steps in enumerate((range(0, 15), range(15, 40))):
        server = JudgedServer(store, 0, "--flush-steps", "50", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
        try:
            for rank in (0, 1):
                _put(server.endpoint, "params", rank, [r for r in rows if r["rank"] == rank and r["step"] in steps])
            last = steps[-1]
            deadline = time.monotonic() + 120
            while not (judged(store, "params", {0: last, 1: last}) and all(
                    ((ev.read_watchdog(folder / "watchdog.json") or {}).get("replica") or {}).get("covers", {}).get(str(r))
                    == [1, last] for r in (0, 1))):
                assert time.monotonic() < deadline, "\n".join(server.err[-20:])
                time.sleep(0.1)
        finally:
            assert server.terminate() == 0
    replica = ev.read_watchdog(folder / "watchdog.json")["replica"]
    assert [(e["step"], e.get("launch"), e["parameters"]) for e in replica["replica_drift"]] == [(20, None, ["w"])]
    assert [(e["step"], e["parameters"]) for e in replica["not_raised"]] == [(20, ["v"])]
    assert sorted((e["rank"], e["drift"], e.get("not_raised")) for e in replica["legacy"]) == [
        (0, True, None), (1, None, True)]


def test_a_spread_whose_scope_may_have_been_lost_is_listed_even_where_a_row_read_raises_its_parameter():
    """Rank 0's row at 20 read, `w` over the tolerance with no scope; rank 1's row at 20 `w` over it under launch L
    and group [0, 1], its extra_json not read. As written there are two drifts, (20, no scope, [w]) and (20, L
    [0, 1], [w]); read with that row's extra_json lost, the scoped one cannot be told: (20, no scope, [w]) is raised
    from rank 0's row, and rank 1's spread is under `not_raised` as one whose scope may have been lost (until
    Dec 1, 2026 nothing listed it, since a row read raised the same parameter)."""
    records = [_rec(rank, s) for rank in (0, 1) for s in range(30)]
    records[20]["replica_spread"] = {"w": [0.0, 0.5]}
    records[50].update(replica_spread={"w": [0.0, 0.5]}, replica_spread_scope={"launch": "L", "group": [0, 1]})
    made, view = _judged_view(unreadable_rows(records, {50}))
    replica = made["replica"]
    assert [(e["step"], e.get("launch"), e["parameters"]) for e in replica["replica_drift"]] == [(20, None, ["w"])]
    [held] = replica["not_raised"]
    assert (held["step"], held["parameters"], held["scope_lost"], held["not_read"]) == (
        20, ["w"], True, [{"rank": 1, "column": "extra_json", "step": 20}])
    words = ev._withheld_words(view["kind_checks"]["replica_drift"]["not_raised"])
    assert "a scope may have been lost" in words and "(w) was seen at step 20" in words


@pytest.mark.parametrize("unread_over", [True, False])
def test_each_legacy_entry_is_its_own_row_s_when_a_rank_has_two_rows_at_a_step(unread_over):
    """Rank 1 started twice holds two rows at step 20: attempt 1's, its extra_json not read (its typed spread over the
    tolerance or not), and attempt 2's, read, `w` over it with no scope. Each legacy entry is made from its own row
    as the row is read: the read row's says drift, the row not read's says neither (drift null, with its `not_read`
    mark), and not raised when its typed spread is over (until Dec 1, 2026 every legacy entry of a rank with a row not
    read at the step was blanked, the read row's among them; and the row not read said no drift when its typed spread
    was under the tolerance, though its extra_json may have held one over it)."""
    records = [_rec(0, s) for s in range(30)]
    records += [dict(_rec(1, s), attempt=1) for s in range(25)] + [dict(_rec(1, s), attempt=2) for s in range(15, 30)]
    first = next(i for i, r in enumerate(records) if (r["rank"], r["attempt"], r["step"]) == (1, 1, 20))
    second = next(i for i, r in enumerate(records) if (r["rank"], r["attempt"], r["step"]) == (1, 2, 20))
    records[first]["replica_spread"] = {"w": [0.0, 0.5 if unread_over else 0.0]}
    records[second]["replica_spread"] = {"w": [0.0, 0.5]}
    made, _ = _judged_view(unreadable_rows(records, {first}))
    legacy = sorted(((e["drift"], e.get("not_raised", False), e.get("not_read")) for e in made["replica"]["legacy"]
                     if e["rank"] == 1), key=repr)
    assert legacy == sorted([(True, False, None),
                             (None, unread_over, [{"rank": 1, "column": "extra_json", "step": 20}])], key=repr)


def test_a_healthy_run_s_spreads_cost_the_rank_s_feed_nothing(monkeypatch):
    """Counted, not timed: a rank's feed reads one value of a record's gathered spread, to tell whether it holds one,
    whatever its parameters, and keeps nothing for it when no column was left unread (the comparison reads them, as
    before); and the comparison keeps nothing of a spread under the
    tolerance on a row read. 29aa648 to 17d5e6a kept a map of every parameter of every read row with a spread and no
    scope: 432 MB at 65,000 steps of 200 parameters each, the feed of 20,000 of them 5.5 s against 0.1 s now (Apple M1
    Pro, Dec 1, 2026)."""
    from tensorquill import judge as jd

    calls = [0]
    real = ev._spread_values

    def counted(value):
        calls[0] += 1
        return real(value)

    for module in (ev, evidence_common, evidence_replica): monkeypatch.setattr(module, "_spread_values", counted)
    names = [f"p{i}" for i in range(200)]
    records = [{"run_id": "m", "rank": 0, "attempt": 1, "step": s, "replica_spread": {n: [0.0, 0.0, 0.0] for n in names}}
               for s in range(50)]
    cross = jd.RankCross(0)
    cross.feed(records)
    # One value a record, as before: whether it holds a spread at all (`_held_spread_table`), whatever its parameters.
    assert calls[0] == len(records)
    assert vars(cross).keys() == vars(jd.RankCross(0)).keys()
    assert not cross.unread_steps and not cross.unread_low
    replica = jd.RunReplica(ev.DRIFT_TOLERANCE)
    replica.take(0, cross.pending)
    assert replica.unread_over == {}


def _unread_spreads(rank: int, steps, names=("w",), value: float = 0.5, attempt: int = 1) -> list[dict]:
    """Rank `rank`'s rows at `steps`, each with a typed gathered spread of `names` at [0, `value`] and its extra_json
    not read, as the store's reader gives them."""
    spread = {name: [0.0, value] for name in names}
    return [{"schema_version": 1, "run_id": "u", "rank": rank, "attempt": attempt, "step": s, "ts": 1000.0 + s,
             "grad_norm": 1.0, "replica_spread": spread, flight.COLUMNS_NOT_READ: flight.ColumnsNotRead(extra_json="x")}
            for s in steps]


def _taken(chunks: list[tuple[int, list[dict]]]):
    """A `RunReplica` given each (rank, records) in turn, through a fresh `RankCross` for each chunk."""
    from tensorquill import judge as jd

    replica = jd.RunReplica(ev.DRIFT_TOLERANCE)
    for rank, records in chunks:
        cross = jd.RankCross(rank)
        cross.feed(records)
        replica.take(rank, cross.pending)
    return replica


def test_a_rank_forgotten_and_given_again_read_lists_none_of_its_spreads_not_raised():
    """Rank 1's row at step 2, its extra_json not read and its typed spread of `w` over the tolerance, is listed under
    `not_raised`; once the rank is forgotten (judged again) and given its rows read, with no spread over, nothing of
    it is listed: not the step, not its parameters, not a count past the steps kept."""
    from tensorquill import judge as jd

    replica = _taken([(0, _unread_spreads(0, [2], value=0.0)), (1, _unread_spreads(1, [2]))])
    assert [(e["step"], e["parameters"]) for e in replica.current()["not_raised"]] == [(2, ["w"])]
    replica.forget(1)
    cross = jd.RankCross(1)
    cross.feed([{k: v for k, v in r.items() if k != flight.COLUMNS_NOT_READ}
                for r in _unread_spreads(1, [2], value=0.0)])
    replica.take(1, cross.pending)
    made = replica.current()
    assert "not_raised" not in made and "not_raised_more" not in made, made


def test_an_unread_row_s_spread_at_exactly_the_tolerance_is_not_listed_as_over_it():
    """A row not read whose typed spread is exactly the tolerance is not over it (a strict comparison, as for a row
    read): its legacy entry reads no judgment (drift null, its `not_read` mark) and is not `not_raised`, and the
    object lists nothing under `not_raised`."""
    replica = _taken([(0, _unread_spreads(0, [4], value=0.0)), (1, _unread_spreads(1, [4], value=ev.DRIFT_TOLERANCE))])
    made = replica.current()
    assert "not_raised" not in made, made
    assert [(e["rank"], e["drift"], e.get("not_raised"), e["not_read"]) for e in made["legacy"]] == [
        (0, None, None, [{"rank": 0, "column": "extra_json", "step": 4}]),
        (1, None, None, [{"rank": 1, "column": "extra_json", "step": 4}])]


def test_what_is_kept_of_unread_spreads_is_the_same_however_the_rows_came():
    """30 steps of rows not read over the tolerance on two ranks, rank 1 started twice so that it holds two rows at
    steps 5 to 9: given in one chunk a rank, or in chunks of 7 in reverse order, the object lists the same lowest
    `UNREAD_SPREAD_STEPS_KEPT` steps with the same parameters and counts the same rows past them; a rank whose rows
    all sit at steps kept is counted as listed whole, its two rows at a step not taken for one past them."""
    kept = ev.UNREAD_SPREAD_STEPS_KEPT
    zero = _unread_spreads(0, range(30), names=("w", "v"))
    one = _unread_spreads(1, range(10), names=("u",)) + _unread_spreads(1, range(5, 30), names=("w",), attempt=2)
    whole = _taken([(0, zero), (1, one)]).current()
    pieces = [(rank, records[i:i + 7]) for rank, records in ((0, zero), (1, one)) for i in range(0, 30, 7)]
    chunked = _taken(list(reversed(pieces))).current()
    assert whole["not_raised"] == chunked["not_raised"] and whole["not_raised_more"] == chunked["not_raised_more"]
    assert [e["step"] for e in whole["not_raised"]] == list(range(kept))
    assert whole["not_raised"][5]["parameters"] == ["u", "v", "w"]
    assert whole["not_raised_more"] == [
        {"rank": 0, "source": "replica_spread", "rows": 30, "rows_listed": kept, "first_step": 0, "last_step": 29},
        {"rank": 1, "source": "replica_spread", "rows": 35, "rows_listed": kept + 5, "first_step": 0,
         "last_step": 29}]
    few = _taken([(1, _unread_spreads(1, range(5)) + _unread_spreads(1, range(5), attempt=2))]).current()
    assert [e["step"] for e in few["not_raised"]] == list(range(5)) and "not_raised_more" not in few
    summary = ev._withheld_summary(whole)
    assert summary["spread_rows_more"] == {"rows": 20, "ranks": 2, "first_step": 0, "last_step": 29}
    assert summary["not_raised"]["count"] == kept
    assert (f"20 more rows of 2 ranks held a gathered spread over the tolerance not raised for a row not read, past"
            f" the first {kept} steps of each rank listed (of such rows between steps 0 and 29); every one is in the"
            f" run's status (watchdog.json), under replica's not_raised and not_compared_unread, but for a rank's"
            f" gathered spreads past its lowest {kept} steps listed, which it counts under not_raised_more") in \
        ev._withheld_words(summary)


def test_every_row_not_read_keeps_the_object_flat_but_for_one_legacy_entry_a_row():
    """Counted bytes, not timed: 8 ranks of 200 and of 1,500 steps, each row's extra_json not read and its typed
    gathered spread of 50 parameters all over the tolerance. Apart from `legacy` (one entry a row, the row's mark
    alone, counted here on its own), the object as the judge sends it is the same size at both, but for the digits of
    the counts and steps that grew (two numbers a rank in `not_raised_more` and two in `columns_not_read`): its
    `not_raised` lists each rank's lowest `UNREAD_SPREAD_STEPS_KEPT` steps, the same entries at both, and
    `not_raised_more` counts the rest.

    Measured at 8 ranks of 6,500 steps with 200 parameters each (Apple M1 Pro, Dec 1, 2026; about 40 s, too long for
    this test): 5,886,225 bytes, of which 6,586,240 bytes of JSON text are the 52,000 legacy entries and 83,390 are
    `not_raised`, under the intake's cap (`judge.INTAKE_CAP`). At 935e7cf, which listed every step's 200 names in
    both, the same rows made 213,641,161 bytes (199,298,240 of them `legacy`), over the cap, and its `RunReplica`
    kept 1,075 MB against 571 MB now, of which 508 MB are the parameters each rank's spreads cover at each step,
    which every row with a spread adds, read or not, as at 935e7cf (tracemalloc)."""
    from tensorquill import judge as jd

    names = [f"layer{i}.weight" for i in range(50)]
    made, rest, legacy = {}, {}, {}
    for steps in (200, 1500):
        crosses = {}
        for rank in range(8):
            crosses[rank] = jd.RankCross(rank)
            crosses[rank].feed(_unread_spreads(rank, range(steps), names=names))
        made[steps] = jd.cross_rank_object(crosses, ev.DRIFT_TOLERANCE)
        replica = made[steps]["replica"]
        legacy[steps] = len(jd._object_body(replica["legacy"]))
        rest[steps] = len(jd._object_body(dict(made[steps], replica={k: v for k, v in replica.items()
                                                                      if k != "legacy"})))
        assert len(replica["legacy"]) == 8 * steps and all(
            set(e) == {"rank", "step", "drift", "not_raised", "not_read"} and e["drift"] is None
            for e in replica["legacy"])
    assert rest[1500] - rest[200] == 8 * 4, rest  # one more digit in each of 4 numbers a rank
    for steps in (200, 1500):
        assert made[steps]["replica"]["not_raised_more"] == [
            {"rank": rank, "source": "replica_spread", "rows": steps, "rows_listed": ev.UNREAD_SPREAD_STEPS_KEPT,
             "first_step": 0, "last_step": steps - 1} for rank in range(8)]
    assert legacy[1500] <= 8 * 1500 * 130, legacy
    assert made[1500]["replica"]["not_raised"] == made[200]["replica"]["not_raised"]
    assert len(made[1500]["replica"]["not_raised"]) == ev.UNREAD_SPREAD_STEPS_KEPT
    assert [len(made[1500]["replica"]["not_raised"][0][k]) for k in ("parameters", "not_read")] == [50, 8]

def test_spreads_not_raised_past_the_steps_kept_are_counted_through_a_real_server(tmp_path):
    """Rank 1's rows at steps 0 to 24 over DoPut, each with `w` over the tolerance in its typed spread and its
    extra_json not read: the status lists the lowest `UNREAD_SPREAD_STEPS_KEPT` steps under `not_raised` and counts
    the 25 rows under `not_raised_more`, the all-ranks view counts the 5 past them in rows, and runs says so."""
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    kept = ev.UNREAD_SPREAD_STEPS_KEPT
    rows = []
    for rank in (0, 1):
        for s in range(30):
            over = rank == 1 and s < 25
            record = {"schema_version": 1, "run_id": "kept", "rank": rank, "attempt": 1, "step": s, "ts": 1000.0 + s,
                      "grad_norm": 1.0, "replica_spread": {"w": [0.0, 0.5 if over else 0.0]},
                      "replica_spread_scope": {"launch": "L", "group": [0, 1]}}
            row = flight.record_to_row(record)
            rows.append(dict(row, extra_json=BAD) if over else row)
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "50", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    folder = store / "runs" / "kept"
    try:
        for rank in (0, 1):
            _put(server.endpoint, "kept", rank, [r for r in rows if r["rank"] == rank])
        deadline = time.monotonic() + 120
        while not (judged(store, "kept", {0: 29, 1: 29}) and "not_raised_more" in (
                (ev.read_watchdog(folder / "watchdog.json") or {}).get("replica") or {})):
            assert time.monotonic() < deadline, "the judge:\n" + "\n".join(server.err[-20:])
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    replica = ev.read_watchdog(folder / "watchdog.json")["replica"]
    assert [(e["step"], e["parameters"]) for e in replica["not_raised"]] == [(s, ["w"]) for s in range(kept)]
    assert replica["not_raised_more"] == [{"rank": 1, "source": "replica_spread", "rows": 25, "rows_listed": kept,
                                           "first_step": 0, "last_step": 24}]
    view = ev.all_ranks_evidence(folder)
    assert view["kind_checks"]["replica_drift"]["not_raised"]["spread_rows_more"] == {
        "rows": 25 - kept, "ranks": 1, "first_step": 0, "last_step": 24}
    import os
    import subprocess
    import sys

    done = subprocess.run([sys.executable, "-m", "tensorquill", "runs", str(store), "--json"], capture_output=True,
                          text=True, timeout=300, cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
    assert f"{kept} gathered spreads over the tolerance seen and not raised (steps 0 to {kept - 1})" in done.stdout, \
        done.stdout[-2000:]
    assert (f"{25 - kept} more rows with a gathered spread over the tolerance not listed (of such rows at steps 0 to"
            f" 24), for a column not read; the all-ranks view lists the first, and every one is in the run's status,"
            f" which counts a rank's spreads past the steps it lists") in done.stdout, done.stdout[-2000:]


def test_an_unread_row_past_the_spread_steps_kept_still_withholds_an_activation_difference():
    """Rank 0's rows at steps 0 to 39 and at 289, each with its extra_json not read and a typed gathered spread over
    the tolerance: the object keeps the lowest `UNREAD_SPREAD_STEPS_KEPT` of those steps and counts the 41 rows
    (`not_raised_more`), but the activation compare's withholding reads every row not read (`judge._Gaps.rows`, from
    each `RankCross`'s rows, not from what the comparison keeps of spreads): rank 2's differing block output at step
    289, raised with every row read, is withheld for rank 0's row there."""
    from test_activation_compare_not_read import _probe_rows, _raised
    from test_columns_not_read import unreadable

    records = _probe_rows(steps=300, differ=((2, 1, 289),))
    places = {at for at, r in enumerate(records) if r["rank"] == 0 and (r["step"] < 40 or r["step"] == 289)}
    for at in places:
        records[at]["replica_spread"] = {"w": [0.0, 0.5]}
    clean, _ = _judged_view(records)
    assert (289, "L", (0, 1, 2)) in _raised(clean)
    made, view = _judged_view(unreadable(records, places, "extra_json"))
    assert made["replica"]["not_raised_more"] == [
        {"rank": 0, "source": "replica_spread", "rows": 41, "rows_listed": ev.UNREAD_SPREAD_STEPS_KEPT,
         "first_step": 0, "last_step": 289}]
    assert 289 not in [e["step"] for e in made["replica"]["not_raised"]]
    probe = made["replica"]["probe"]
    assert (289, "L", (0, 1, 2)) not in _raised(made)
    assert [(e["step"], e["not_read"]) for e in probe["not_raised"] if e["step"] == 289] == [
        (289, [{"rank": 0, "column": "extra_json", "step": 289}])]
