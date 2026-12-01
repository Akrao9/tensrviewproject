"""The cross-rank activation compare when a rank's extra_json (where `replica_probe` travels) could not be read on some
rows: `replica_activation_mismatch` reads not checked (`columns_not_read`), and a difference is withheld only where
its comparison needed a row that could not be read, as `replica_drift`'s are (`judge._hold_back`). The comparison at
launch L, group G and step S reads every rank's rows at S and, for each rank of G, the rows of its attempts before
the one keeping L. Each difference withheld is under the object's `probe.not_raised` with the rows that withheld it,
and every reader of the ranks' comparison says what was seen and why it was not raised.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from tensorquill import activation_compare as ac
from tensorquill import evidence as ev
from tensorquill import flight
from tensorquill import judge as jd

KIND = ac.KIND
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "replica_probe" / "cases.json").read_text())


def _probe_rows(run: str = "acts", steps: int = 21, differ: tuple = ((2, 1, 19),), ranks=(0, 1, 2),
                attempts=None) -> list[dict]:
    """Ranks `ranks` of one launch "L", a probe and an observation at steps 9 and 19; the block output of each
    (rank, attempt, step) in `differ` differs. `attempts`: for each rank, its (attempt, steps) in the order
    written (one attempt of `steps` steps by default)."""
    out = []
    for rank in ranks:
        for attempt, own in (attempts or {}).get(rank, ((1, range(steps)),)):
            for s in own:
                record = {"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": s,
                          "ts": 1000.0 + attempt * 1000 + s, "grad_norm": 1.0}
                if s % 10 == 9:
                    sig = "-1" if (rank, attempt, s) in differ else str(500 + s)
                    record["replica"] = {"v": 1, "launch": "L", "group": list(ranks), "device": "cpu",
                                         "projection": "name-v1", "signature": "fold64-v1",
                                         "params": {"w": {"shape": [2], "dtype": "float32", "fp": [1.0, 2.0, 0.5],
                                                          "sig": str(s)}}, "unread": {}}
                    record["replica_probe"] = {
                        "v": 1, "launch": "L", "group": list(ranks), "device": "cpu", "device_name": None, "threads": 4,
                        "signature": "fold64-v1", "seed": 0, "input": {"sig": "3", "shape": [1], "dtype": "int64"},
                        "parameters": {"count": 1, "not_observed": 0}, "buffers": {"sig": "5", "count": 1},
                        "blocks": {"b": {"shape": [2], "dtype": "float32", "sig": sig, "std": 0.5, "abs_max": 1.0,
                                         "nonfinite": 0}}, "unread": {}}
                out.append(record)
    return out


def _judged_view(records: list[dict]) -> tuple[dict, dict]:
    """The cross-rank object the judge makes of `records` (several ranks), and the all-ranks view of it."""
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


def _raised(made: dict, records: list[dict] | None = None) -> list[tuple]:
    """The steps raised, as (step, launch, group): an incident covers its probe steps from `step` to `last_step` (one
    incident is a run of consecutive differing steps); without `records`, each incident's first step."""
    found = []
    for incident in (made["replica"].get("probe") or {}).get("incidents", ()):
        place = (incident["launch"], tuple(incident["group"]))
        steps = [incident["step"]] if records is None else sorted({
            r["step"] for r in records if isinstance(r.get("replica_probe"), dict)
            and (r["replica_probe"].get("launch"), tuple(r["replica_probe"].get("group") or ())) == place
            and incident["step"] <= r["step"] <= incident["last_step"]})
        found.extend((step, *place) for step in steps)
    return found


WITHHELD = ("a difference in the activations of ranks 0, 1, 2 was seen at step 19 and not raised, because rank 0's"
            " extra_json could not be read at step 19")


def test_a_row_the_compare_needs_not_read_withholds_its_difference_and_says_so():
    from test_columns_not_read import unreadable

    records = _probe_rows()
    clean, view = _judged_view(records)
    assert _raised(clean) == [(19, "L", (0, 1, 2))]
    assert view["kind_checks"][KIND]["value"] == "checked" and [i["kind"] for i in view["run_incidents"]] == [KIND]
    place = next(at for at, r in enumerate(records) if (r["rank"], r["step"]) == (0, 19))
    made, got = _judged_view(unreadable(records, {place}, "extra_json"))
    probe = made["replica"]["probe"]
    assert probe["incidents"] == [] and [(e["step"], e["not_read"]) for e in probe["not_raised"]] == [
        (19, [{"rank": 0, "column": "extra_json", "step": 19}])]
    assert not [i for i in got["run_incidents"] if i["kind"] == KIND]
    check = got["kind_checks"][KIND]
    assert (check["value"], check["check"], check["not_read_ranks"]) == ("unavailable", "columns_not_read", [0])
    assert check["reason"].endswith(WITHHELD) and check["not_raised"] == probe["not_raised"]
    assert got["activation_not_raised"] == WITHHELD
    assert WITHHELD in ev._all_ranks_summary(got)


def test_a_row_the_compare_does_not_read_never_withholds_a_difference():
    """Rank 1's extra_json not read at step 3, which no probe step reads: the difference at 19 is raised as with every
    row read, beside the kind read not checked."""
    from test_columns_not_read import unreadable

    records = _probe_rows()
    place = next(at for at, r in enumerate(records) if (r["rank"], r["step"]) == (1, 3))
    made, got = _judged_view(unreadable(records, {place}, "extra_json"))
    assert _raised(made) == [(19, "L", (0, 1, 2))] and "not_raised" not in made["replica"]["probe"]
    assert [i["kind"] for i in got["run_incidents"]] == [KIND]
    assert got["kind_checks"][KIND]["value"] == "unavailable" and "activation_not_raised" not in got


def _restarted() -> list[dict]:
    """Rank 2's attempt 1 to step 12 under L (equal at 9), then its attempt 2 from step 5 still naming L, its block
    output off at 19: attempt 1 keeps L for rank 2, so attempt 2's rows are set aside and nothing is raised."""
    return _probe_rows(differ=((2, 2, 19),), attempts={2: ((1, range(13)), (2, range(5, 21)))})


def _reads(records: list[dict], place: int, incident: tuple) -> bool:
    """Whether the comparison of `incident` (step, launch, group) reads the row at `place`, worked out from the
    readable records alone: a row at its step, of any rank; or, for a rank of its group, a row of an attempt that
    first came before the attempt keeping the launch for it (the attempt of its first row naming the launch)."""
    row, (step, launch, group) = records[place], incident
    if row["step"] == step:
        return True
    rank = row["rank"]
    if rank not in group:
        return False
    own = [r for r in records if r["rank"] == rank]
    first = next((r for r in own if (r.get("replica_probe") or {}).get("launch") == launch), None)
    if first is None:
        return False
    seen = list(dict.fromkeys(r.get("attempt", 0) for r in own))
    attempt = row.get("attempt", 0)
    return attempt != first.get("attempt", 0) and seen.index(attempt) < seen.index(first.get("attempt", 0))


def test_the_row_that_keeps_a_launch_for_a_rank_not_read_withholds_the_difference_it_lets_through():
    from test_columns_not_read import unreadable

    records = _restarted()
    clean, _ = _judged_view(records)
    assert _raised(clean) == [] and clean["replica"]["probe"]["set_aside"]
    keeper = next(at for at, r in enumerate(records) if (r["rank"], r["attempt"], r["step"]) == (2, 1, 9))
    made, got = _judged_view(unreadable(records, {keeper}, "extra_json"))
    assert _raised(made) == []
    [held] = made["replica"]["probe"]["not_raised"]
    assert (held["step"], held["not_read"]) == (19, [{"rank": 2, "column": "extra_json", "step": 9}])
    assert "rank 2's extra_json could not be read at step 9" in got["kind_checks"][KIND]["reason"]


def test_one_row_not_read_at_a_time_withholds_a_difference_only_where_its_comparison_reads_that_row():
    """Every list of records of several ranks with a `replica_probe` in the shared cases, and the two above, with one
    row's extra_json not read at a time: each incident raised on the readable records is raised again unless its
    comparison reads that row, and then it is under `not_raised`; none is raised that the readable records do not."""
    from test_columns_not_read import unreadable

    lists = [("three ranks", _probe_rows()), ("restarted", _restarted())] + [
        (name, case["records"]) for name, case in FIXTURE.items()
        if len({r["rank"] for r in case["records"]}) > 1]
    withheld = raised = 0
    for name, records in lists:
        clean, _ = _judged_view(records)
        expected = _raised(clean, records)
        for place in range(len(records)):
            made, got = _judged_view(unreadable(records, {place}, "extra_json"))
            now = _raised(made, records)
            held = [(e["step"], e["launch"], tuple(e["group"])) for e in made["replica"].get("probe", {}).get("not_raised", ())]
            assert set(now) <= set(expected), (name, place, now, expected)
            for incident in expected:
                if _reads(records, place, incident):
                    assert incident not in now, (name, place, incident)
                    withheld += 1
                else:
                    assert incident in now, (name, place, incident)
                    raised += 1
            reason = got["kind_checks"][KIND].get("reason") or ""
            for step, _, _ in held:
                assert f"was seen at step {step} and not raised" in reason, (name, place, reason)
    assert withheld > 5 and raised > 20, (withheld, raised)


def test_every_reader_of_the_ranks_comparison_shows_a_difference_not_raised(tmp_path):
    """Through a real server and its judge: three ranks, rank 2's block off at step 19, rank 0's row at 19 not readable.
    The difference is not raised, and the all-ranks view in Python, the command line's all-ranks view (text and
    --json), `runs` (text and --json), the compact file and the MCP server's all-ranks status each say what was seen
    and why it was not raised."""
    import os
    import subprocess
    import sys

    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer

    from test_cross_rank_columns_not_read import BAD, _put

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    records = _probe_rows()
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "1", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    run = records[0]["run_id"]
    folder = store / "runs" / run
    try:
        for rank in (0, 1, 2):
            rows = []
            for record in records:
                if record["rank"] == rank:
                    row = flight.record_to_row(record)
                    if (rank, record["step"]) == (0, 19):
                        row["extra_json"] = BAD
                    rows.append(row)
            _put(server.endpoint, run, rank, rows)
        deadline = time.monotonic() + 120
        while "not_raised" not in (((ev.read_watchdog(folder / "watchdog.json") or {}).get("replica") or {}).get("probe") or {}):
            assert time.monotonic() < deadline, "the judge's object with not_raised:\n" + "\n".join(server.err[-20:])
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    view = ev.all_ranks_evidence(folder)
    assert WITHHELD in view["kind_checks"][KIND]["reason"]
    assert any(WITHHELD in (e.get("reason") or "") for e in view["not_checked"])
    assert view["run_state"]["state"] == "degraded", view["run_state"]
    assert not [i for i in view["run_incidents"] if i["kind"] == KIND]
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
        "runs text": command("runs", str(store)),
    }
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



def _plain_rows(run: str = "plain", steps: int = 12) -> list[dict]:
    """Two ranks with no `replica_probe` at all: the compare was not asked for."""
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": s, "ts": 1000.0 + s,
             "grad_norm": 1.0, "loss": 1.0} for rank in (0, 1) for s in range(steps)]


@pytest.mark.parametrize("case", ["not asked for, rank 0's first row", "asked for, rank 1's row at step 3"])
def test_every_view_reads_the_kind_unavailable_where_a_rank_s_extra_json_was_not_read(tmp_path, case):
    """Where a rank's extra_json (which holds `replica_probe`) could not be read on a row, the kind reads unavailable
    (`columns_not_read`) in every view: that rank's own evidence (`build_evidence`, and its view of the store),
    `combine_rank_evidence`, the store's all-ranks view in Python, the command line's `--rank all` and the MCP
    server's all-ranks status. Before, the store's all-ranks view read it not_configured when the compare was not
    asked for, though the rank's report named the kind. With the compare asked for, the difference at step 19, whose
    comparison does not read that row, is still raised."""
    import os
    import subprocess
    import sys

    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer
    from test_columns_not_read import unreadable
    from test_cross_rank_columns_not_read import BAD, _put

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    asked = case.startswith("asked")
    records = _probe_rows("asked") if asked else _plain_rows()
    bad_rank, bad_step = (1, 3) if asked else (0, 0)
    place = next(at for at, r in enumerate(records) if (r["rank"], r["step"]) == (bad_rank, bad_step))
    read_back = unreadable(records, {place}, "extra_json")
    views: dict[str, dict] = {}
    own = [r for r in read_back if r["rank"] == bad_rank]
    views["build_evidence"] = ev.build_evidence(own)["kind_checks"][KIND]
    _, combined = _judged_view(read_back)
    views["combine_rank_evidence"] = combined["kind_checks"][KIND]
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "1", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    run = records[0]["run_id"]
    folder = store / "runs" / run
    last = max(r["step"] for r in records)
    try:
        for rank in sorted({r["rank"] for r in records}):
            rows = []
            for record in records:
                if record["rank"] == rank:
                    row = flight.record_to_row(record)
                    if (rank, record["step"]) == (bad_rank, bad_step):
                        row["extra_json"] = BAD
                    rows.append(row)
            _put(server.endpoint, run, rank, rows)
        deadline = time.monotonic() + 120

        def done() -> bool:
            status = ev.read_watchdog(folder / "watchdog.json") or {}
            covers = (status.get("replica") or {}).get("covers") or {}
            return all(isinstance(covers.get(str(rank)), list) and covers[str(rank)][1] == last
                       for rank in {r["rank"] for r in records})

        while not done():
            assert time.monotonic() < deadline, "the judge's object:\n" + "\n".join(server.err[-20:])
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    view = ev.all_ranks_evidence(folder)
    views["all_ranks_evidence"] = view["kind_checks"][KIND]
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def command(*argv) -> str:
        done = subprocess.run([sys.executable, "-m", "tensorquill", *argv], capture_output=True, text=True,
                              timeout=300, cwd=tmp_path, env=env)
        assert done.returncode == 0 and "Traceback" not in done.stderr, done.stdout + done.stderr
        return done.stdout

    command(str(folder), "--rank", "all", "-o", str(tmp_path / "all.json"))
    views["--rank all"] = json.loads((tmp_path / "all.json").read_text(encoding="utf-8"))["kind_checks"][KIND]
    command(str(folder), "--rank", str(bad_rank), "-o", str(tmp_path / "one.json"))
    views[f"--rank {bad_rank}"] = json.loads((tmp_path / "one.json").read_text(encoding="utf-8"))["kind_checks"][KIND]
    from test_mcp_server import Client

    client = Client(folder, cwd=tmp_path, log=tmp_path / "mcp.log")
    try:
        client.initialize()
        mcp = client.call("get_all_ranks_status")
    finally:
        client.kill()
    wrong = {name: check for name, check in views.items()
             if (check.get("value"), check.get("check")) != ("unavailable", "columns_not_read")}
    assert wrong == {}, wrong
    assert KIND in json.dumps(mcp["kinds"]["unavailable"]), mcp["kinds"]
    raised = [i["kind"] for i in view["run_incidents"]]
    assert raised == ([KIND] if asked else []), raised
    assert view["run_state"]["state"] == ("unhealthy" if asked else "degraded"), view["run_state"]
