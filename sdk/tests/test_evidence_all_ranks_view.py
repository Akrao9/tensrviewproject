"""Lane AA2 of wave AA: the evidence (`evidence.py`).

1. Decision 4 of Nov 20, 2026 (L26): the words for a server status with no `replica` key. The
   key comes from the judge (`python -m tensorquill serve`), which hands the ranks' comparison to
   the server to write into every status, so a status without it is from a server no judge has
   given one or from one older than the comparison. The words name both, or the missing judge
   alone where the status's `run_state` says the server's reports come from a judge (a server of
   protocol 5 or before says `--no-detect` there).
2. Decision 8 (L26): two sources drifting on one step stay two entries in the stored result,
   each with its scope, and the incident shown names both sources. Already so on the base: the
   tests here pin it on one rank's evidence, the local all-ranks view and the store's view.
3. L20: the all-ranks view carries each judged rank's probe `head_trends`, under
   `head_trends_by_rank`, from what the view already reads.
4. L22: the all-ranks view's `watchdog` block carries the rows the server dropped for a null
   key, as an upper bound; a run that dropped none reads as before.

Fail before: each section says how its tests were run on the base (`2e2f4dc`, exported with
`git archive` and put on `PYTHONPATH` in place of this tree's `sdk/src`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_all_ranks, evidence_records, evidence_replica, evidence_status

sys.path.insert(0, str(Path(__file__).parent))

RUN = "r1"
CASES = Path(__file__).parent / "fixtures" / "replica"


def _case(name: str) -> tuple[dict, float]:
    document = json.loads((CASES / "incident_cases.json").read_text())
    return json.loads(json.dumps(document["cases"][name])), document["tolerance"]


def _report(rank: int, **extra: object) -> dict:
    """A current server report of one rank, as `read_server_report` takes it."""
    return {
        "schema_version": 1, "source": "tensorquill-server", "run_id": RUN, "rank": rank, "attempt": 1,
        "last_step": 9, "steps": 10, "incidents": [], "checked": list(ev.SERVER_KINDS),
        "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN}, "kind_checks": ev.kind_checks(ev.input_counts([]), []),
        **extra,
    }


def _status(ranks: list[int], replica: object = None, **extra: object) -> dict:
    status = {
        "schema_version": 1, "run_id": RUN, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": len(ranks), "missing_ranks": [],
        "ranks": [{"rank": r, "attempt": 1, "last_step": 9, "phase": "train", "state": "active", "severity": None,
                   "stream": "open"} for r in ranks],
        "pauses": {}, "recommended_silent_seconds": None, "incidents": [], "ranks_compared": ranks,
        **extra,
    }
    if replica is not None:
        status["replica"] = replica
    return status


def _store(tmp_path: Path, ranks: list[int], status: dict, reports: dict[int, dict] | None = None) -> Path:
    """A run folder in a server's store: one current report per rank (an empty part names its
    attempt and steps) and the run's status."""
    run = tmp_path / "store" / "runs" / RUN
    for rank in ranks:
        folder = run / f"rank={rank}" / "attempt=1"
        folder.mkdir(parents=True)
        (folder / "part-00000000-00000009.parquet").write_bytes(b"")
        (folder.parent / "incidents.json").write_text(json.dumps((reports or {}).get(rank) or _report(rank)))
    (run / "watchdog.json").write_text(json.dumps(status))
    return run


@pytest.fixture(autouse=True)
def servers_are_stopped():
    """Every server a test here started is gone when it ends, passed or failed (the servers of
    `test_watch_all_ranks.Run`, which keeps them in `STARTED`)."""
    yield
    started = getattr(sys.modules.get("test_watch_all_ranks"), "STARTED", None)
    for server in started or ():
        if server.process.poll() is None:
            server.kill()  # the server and, for a judged one, the command beside it
        if not server.process.stdout.closed:
            server.process.stdout.close()
    if started is not None:
        started.clear()


def _refuse_parts(monkeypatch) -> None:
    """From here on, opening a part or comparing observations here fails the test."""
    def refuse(*_args, **_kwargs):
        raise AssertionError("the store's all-ranks view opened a part")
    for module in (ev, evidence_records, evidence_status, evidence_all_ranks):
        monkeypatch.setattr(module, "_read_part", refuse)
    for module in (ev, evidence_replica, evidence_all_ranks): monkeypatch.setattr(module, "_replica_judged", refuse)


@pytest.fixture
def no_part_is_opened(monkeypatch):
    """The store's all-ranks view reads the reports and the status, and opens no part."""
    _refuse_parts(monkeypatch)


# --- 1. Decision 4: a status with no `replica` key ----------------------------------------------
#
# Fail before: on the base every test here but the control fails, 6 of 7 with the parameters (the
# detail said "an older tensorquill-server" alone, for a `--no-detect` server too).

NO_DETECT_STATE = {"state": "unknown", "reasons": [
    {"state": "unknown", "code": "no_steps", "detail": "no step has been judged yet"},
    {"state": "unknown", "code": "ranks_unknown", "ranks": [0, 1],
     "detail": "2 ranks without a current report from this server (this server runs with --no-detect): nothing is"
               " said about incidents on them"},
]}
NO_JUDGE = ("no judge has given this server the ranks' comparison yet (python -m tensorquill serve runs the judge"
            " beside the server)")
NO_JUDGE_OR_OLDER = "no judge has given this server the ranks' comparison, or the server is an older tensorquill-server"


def _server_sentence(name: str) -> str:
    """One of the server's own sentences for unknown ranks (`pub const <name>` in server/src/watchdog.rs), as it
    writes it: what the reader must know whatever its words become."""
    import re

    source = (Path(__file__).resolve().parents[2] / "server" / "src" / "watchdog.rs").read_text(encoding="utf-8")
    found = re.search(rf'pub const {name}: &str = "((?:[^"\\]|\\\n)*)";', source)
    assert found, name
    return re.sub(r"\\\n\s*", "", found.group(1))


SENTENCES = {
    "protocol 5 or before, --no-detect": NO_DETECT_STATE["reasons"][1]["detail"],
    "protocol 5, the judge's intake on": " (its reports come from the judge, which has given none current for them)",
    "protocol 6, no judge attached": _server_sentence("NO_JUDGE"),
    "protocol 6, a judge attached": _server_sentence("JUDGE_PENDING"),
}


def test_the_server_s_own_sentences_are_the_ones_read():
    assert "python -m tensorquill serve" in SENTENCES["protocol 6, no judge attached"]
    assert "has not yet reported" in SENTENCES["protocol 6, a judge attached"]


@pytest.mark.parametrize("detail", list(SENTENCES.values()), ids=list(SENTENCES))
def test_a_status_that_says_no_detect_is_not_called_an_older_server(tmp_path, no_part_is_opened, detail):
    run_state = json.loads(json.dumps(NO_DETECT_STATE))
    run_state["reasons"][1]["detail"] = detail
    evidence = ev.all_ranks_evidence(_store(tmp_path, [0, 1], _status([0, 1], run_state=run_state)))
    said = evidence["replica_not_stated"]
    assert said["code"] == "status_without_replica"
    assert NO_JUDGE in said["detail"] and "older" not in said["detail"]
    assert "replica" not in evidence and ev.replica_line(evidence) is None
    # The same words through `combine_rank_evidence`, which `compare` uses for such a store.
    combined = ev.combine_rank_evidence({}, status=_status([0, 1], run_state=run_state), status_expected=True)
    assert combined["replica_not_stated"] == said


@pytest.mark.parametrize("run_state", [
    None,  # a server older than `run_state` in its status
    {"state": "healthy", "reasons": []},  # detection on, and older than the comparison
    {"state": "unknown", "reasons": [{"state": "unknown", "code": "ranks_unknown", "ranks": [1],
                                      "detail": "1 rank without a current report from this server: nothing is said"
                                                " about incidents on them"}]},
    {"state": "unknown", "reasons": "?"},  # not a list: read as saying nothing
])
def test_a_status_that_does_not_say_names_both(tmp_path, no_part_is_opened, run_state):
    status = _status([0, 1], **({"run_state": run_state} if run_state is not None else {}))
    said = ev.all_ranks_evidence(_store(tmp_path, [0, 1], status))["replica_not_stated"]
    assert said["code"] == "status_without_replica"
    assert NO_JUDGE_OR_OLDER in said["detail"]


def test_the_words_are_true_for_a_real_server_started_without_a_judge(tmp_path):
    """Through the real server with no judge beside it: its status has no `replica`, its `run_state`
    says its reports come from a judge, and the view names the missing judge. Fail before: the detail
    called it an older server."""
    twa, quick = _server()
    from tensorquill.flight import send_file

    run = twa.Run(tmp_path, *twa.FAST, *quick, judge=False)
    run.file(0).write_text("".join(json.dumps({**r, "rank": 0}) + "\n" for r in twa.steady(20)))
    assert send_file(run.file(0), run.server.endpoint, twa.RUN, 0, timeout=30.0)
    status = _wait_for_status(run, lambda s: (s.get("run_state") or {}).get("state") == "unknown")
    assert "replica" not in status and ev._status_says_no_judge(status)
    said = ev.all_ranks_evidence(run.folder)["replica_not_stated"]
    assert NO_JUDGE in said["detail"] and "older" not in said["detail"]
    assert run.server.terminate() == 0


def test_control_a_real_server_with_detection_on_writes_the_key(tmp_path):
    """What the words rest on: with the judge beside it, the server writes the judge's `replica` in
    its status, an empty result for a run without observations, so the view states no reason. A
    control: it passes on the base too."""
    twa, quick = _server()
    run = twa.Run(tmp_path, *twa.FAST, *quick)
    run.send(0, twa.steady(20))
    status = _wait_for_status(run, lambda s: "replica" in s)
    assert status["replica"]["steps"] == [] and status["replica"]["replica_drift"] == []
    evidence = ev.all_ranks_evidence(run.folder)
    assert "replica_not_stated" not in evidence
    assert run.server.terminate() == 0


def _server():
    pytest.importorskip("pyarrow.flight")
    from test_flight_e2e import BINARY

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    import test_watch_all_ranks as twa
    from test_server_reports import QUICK_STATUS

    return twa, QUICK_STATUS


def _wait_for_status(run, done) -> dict:
    deadline = time.monotonic() + 10
    while True:
        try:
            status = json.loads((run.folder / "watchdog.json").read_text())
            if done(status):
                return status
        except (FileNotFoundError, ValueError):
            pass
        assert time.monotonic() < deadline, "watchdog.json never said what was waited for"
        time.sleep(0.05)


# --- 2. Decision 8: two sources on one step ------------------------------------------------------
#
# The author's rule: the evidence keeps two findings, each with its own scope, and a display may
# group them while showing both sources. These tests pin what the base already does, so they pass
# there too (run on the base export: the 4 pass); no code changed for this item.

UNSCOPED = "explicit_spread_without_a_scope_and_both_drift"
SCOPED = "explicit_spread_and_observations_on_one_step"
LAUNCH = "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47"


def _local_view(records: list[dict], tolerance: float) -> dict:
    """Every rank of a run kept as local files, as `compare` puts them together."""
    per_rank = {}
    for rank in sorted({r["rank"] for r in records}):
        own = [r for r in records if r["rank"] == rank]
        per_rank[rank] = {**ev.build_evidence(own, drift_tolerance=tolerance), "last_step": max(r["step"] for r in own)}
    return ev.combine_rank_evidence(per_rank, replica_records=records, drift_tolerance=tolerance)


def _two_sources_shown(view: dict, tolerance: float) -> None:
    """The stored result holds both entries, each with its own scope; the run's incident is the
    observations' and names the gathered spread; its words name both."""
    body, _ = _case(UNSCOPED)
    assert view["replica"]["replica_drift"] == body["expected"]["replica_drift"]
    observed, gathered = view["replica"]["replica_drift"]
    assert (observed["source"], observed["launch"], observed["group"]) == ("replica", LAUNCH, [0, 1])
    assert gathered["source"] == "replica_spread" and "launch" not in gathered and "group" not in gathered
    [found] = [i for i in view["run_incidents"] if i.get("kind") == "replica_drift"]
    assert (found["source"], found["step"], found["launch"], found["group"]) == ("replica", 99, LAUNCH, [0, 1])
    assert list(found["parameters"]) == ["w"] and found["tolerance"] == tolerance
    assert found["also"] == [{"source": "replica_spread", "parameters": ["w"]}]
    text = ev._describe(found)
    assert "from the observations of ranks 0-1" in text and "a gathered spread (replica_spread) shows drift" in text
    assert text in ev._all_ranks_summary(view)
    # Each rank's own record is judged as before (contract 6), as that rank's incident.
    [group] = [g for g in view["incident_groups"] if g["kind"] == "replica_drift"]
    assert group["ranks"] == [0, 1] and group["incident"]["step"] == 99 and list(group["incident"]["parameters"]) == ["w"]


def test_two_sources_on_one_step_in_the_local_all_ranks_view():
    body, tolerance = _case(UNSCOPED)
    _two_sources_shown(_local_view(body["records"], tolerance), tolerance)


def test_two_sources_on_one_step_in_the_store_view(tmp_path, no_part_is_opened):
    body, tolerance = _case(UNSCOPED)
    replica = {"v": 1, "tolerance": tolerance, **body["expected"]}
    evidence = ev.all_ranks_evidence(_store(tmp_path, [0, 1], _status([0, 1], replica)))
    _two_sources_shown_from_the_server(evidence, replica)


def _two_sources_shown_from_the_server(evidence: dict, replica: dict) -> None:
    """As `_two_sources_shown`, for the server's result: the spreads of the observations were
    computed by the server, so the incident names the parameters without them."""
    assert evidence["replica"] == replica
    [found] = [i for i in evidence["run_incidents"] if i.get("kind") == "replica_drift"]
    assert (found["source"], found["launch"], found["group"], found["parameters"]) == ("replica", LAUNCH, [0, 1], {"w": {}})
    assert found["also"] == [{"source": "replica_spread", "parameters": ["w"]}]
    assert ev._describe(found) in ev._all_ranks_summary(evidence)
    assert "a gathered spread (replica_spread) shows drift on that step too" in ev._all_ranks_summary(evidence)


def test_two_sources_on_one_step_in_one_ranks_evidence():
    """One rank's evidence compares no other rank, so the observations' step is `insufficient`
    there and only the gathered spread, judged on the rank's own record, is listed: the second
    entry is due only where every rank's observation is read (the two views above)."""
    body, tolerance = _case(UNSCOPED)
    evidence = ev.build_evidence(body["records"], rank=0, drift_tolerance=tolerance)  # a file of both ranks
    assert evidence["replica"]["replica_drift"] == [{"step": 99, "parameters": ["w"], "source": "replica_spread"}]
    [step] = evidence["replica"]["steps"]
    assert (step["coverage"], step["missing"]) == ("insufficient", [1])
    [found] = [i for i in evidence["incidents"] if i.get("kind") == "replica_drift"]
    assert found["step"] == 99 and list(found["parameters"]) == ["w"] and "source" not in found and "also" not in found
    check = evidence["kind_checks"]["replica_drift"]
    assert check["value"] == "checked"  # the gathered spread was judged, on the rank's own record
    assert check["coverage"]["missing_ranks"] == [1] and check["coverage"]["compared"] == 0


def test_a_spread_of_the_same_scope_is_one_finding_in_every_view(tmp_path, monkeypatch):
    """The other case: a gathered spread whose scope names the step's launch and group decides
    the parameters it holds (contract 5), so there is one entry, from it, and no incident from
    the observations, in each view."""
    body, tolerance = _case(SCOPED)
    [entry] = body["expected"]["replica_drift"]
    assert (entry["source"], entry["launch"], entry["group"]) == ("replica_spread", LAUNCH, [0, 1])
    local = _local_view(body["records"], tolerance)
    one = ev.build_evidence(body["records"], rank=0, drift_tolerance=tolerance)
    replica = {"v": 1, "tolerance": tolerance, **body["expected"]}
    _refuse_parts(monkeypatch)
    store = ev.all_ranks_evidence(_store(tmp_path, [0, 1], _status([0, 1], replica)))
    for view in (local, store):
        assert view["replica"]["replica_drift"] == [entry]
        assert [i for i in view["run_incidents"] if i.get("kind") == "replica_drift"] == []
        assert view["replica"]["steps"][0]["gathered"] == ["b", "w"]
    assert [g["kind"] for g in local["incident_groups"]] == ["replica_drift"]  # each rank's spread, as before
    assert one["replica"]["replica_drift"] == [entry]


# --- 3. L20: the all-ranks view carries each rank's `head_trends` --------------------------------
#
# Fail before: on the base the view had no `head_trends_by_rank` (KeyError in each test but the
# control, which says the key is absent where no rank has trends and passes there too).

TRENDS = {"probes": 3, "read": 2, "module": "lm_head", "first_step": 0, "latest_step": 20,
          "numbers": {"norm": {"first": 4.0, "latest": 6.0, "lowest": 4.0, "highest": 6.0, "probes": 2}},
          "overflow_positions": {"probes": 1, "positions": 3, "most": 3, "first_step": 10, "latest_step": 10}}


def test_the_store_view_carries_each_judged_ranks_head_trends(tmp_path, no_part_is_opened):
    """From each current report, as one rank's evidence built from that report has them, and
    nothing from a rank whose report is not current (it is not judged)."""
    other = {**TRENDS, "probes": 1, "read": 1}
    reports = {0: _report(0, head_trends=TRENDS), 1: _report(1), 2: _report(2, head_trends=other),
               3: _report(3, head_trends=TRENDS, last_step=5)}  # behind: stops before the stored step 9
    run = _store(tmp_path, [0, 1, 2, 3], _status([0, 1, 2, 3]), reports)
    evidence = ev.all_ranks_evidence(run)
    assert evidence["judged_ranks"] == [0, 1, 2]
    assert evidence["head_trends_by_rank"] == [{"rank": 0, "head_trends": TRENDS}, {"rank": 2, "head_trends": other}]
    assert "head_trends" not in evidence  # one rank's key, which a reader takes as one rank's
    one = ev._report_evidence(run / "rank=0", ev.read_server_report(run / "rank=0"), None)
    assert one["head_trends"] == evidence["head_trends_by_rank"][0]["head_trends"]


def test_control_no_rank_with_head_trends_gives_no_key(tmp_path, no_part_is_opened):
    evidence = ev.all_ranks_evidence(_store(tmp_path, [0, 1], _status([0, 1])))
    assert "head_trends_by_rank" not in evidence and "head_trends" not in evidence


def _probed(rank: int, with_head: bool) -> list[dict]:
    rows = []
    for step in range(12):
        row = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": 1, "step": step, "ts": float(step),
               "grad_norm": 1.0}
        if with_head and step % 4 == 0:
            row["probe"] = {"head": {"module": "lm_head", "positions": 8, "nonfinite_positions": 0, "vocab": 32,
                                     "calls": 1, "norm": 4.0 + step, "mean": 0.1, "log_z": 3.0, "gap": 0.01,
                                     "gap_relative": 0.002, **({"overflow_positions": 2} if step == 4 else {})}}
        rows.append(row)
    return rows


def test_the_local_all_ranks_view_carries_each_ranks_head_trends():
    """`combine_rank_evidence`, as `compare` builds the view of a run's local files: each rank's
    evidence has its own trends, and the view lists them by rank."""
    per_rank = {0: ev.build_evidence(_probed(0, True)), 1: ev.build_evidence(_probed(1, False)),
                2: ev.build_evidence(_probed(2, True))}
    combined = ev.combine_rank_evidence(per_rank)
    assert [e["rank"] for e in combined["head_trends_by_rank"]] == [0, 2]
    assert combined["head_trends_by_rank"][0]["head_trends"] == per_rank[0]["head_trends"]
    assert combined["head_trends_by_rank"][0]["head_trends"]["overflow_positions"]["positions"] == 2


def test_the_store_view_of_a_real_server_carries_the_head_trends(tmp_path):
    """Through the real server and the judge beside it: the stored report's trends of rank 0, as the
    Python detectors make them from rank 0's records, and none for rank 1, which probed nothing."""
    twa, _ = _server()
    run = twa.Run(tmp_path, *twa.FAST)
    records = {0: [{**r, "run_id": twa.RUN} for r in _probed(0, True)],
               1: [{**r, "run_id": twa.RUN} for r in _probed(1, False)]}
    for rank, rows in records.items():
        run.send(rank, rows)
    evidence = ev.all_ranks_evidence(run.folder)
    assert evidence["judged_ranks"] == [0, 1]
    assert evidence["head_trends_by_rank"] == [{"rank": 0, "head_trends": ev.build_evidence(records[0])["head_trends"]}]
    assert run.server.terminate() == 0


# --- 4. L22: the rows the server dropped, in the all-ranks view's `watchdog` block ----------------
#
# Fail before: on the base the block had no `dropped_rows` and the watcher did not write again for
# a change in them (3 tests fail); the control, a run that dropped nothing or whose value is not a
# count (7 cases), passes there too. The statuses are written by hand in the shape the server writes
# (`rows_dropped_for_a_null_key_are_counted_in_their_own_runs_status` in `server/tests/ingest/server/streams.rs`):
# the Python sender cannot send a null key, and a hand-built Flight put was not got to work here.

WATCHDOG_KEYS = ("summary", "written_at_ms", "world_size", "pauses", "recommended_silent_seconds",
                 "silent_floor_seconds", "critical_seconds")


def _dropping(status: dict, drops: dict[int, object]) -> dict:
    """`status` with rank entries counting dropped rows: `{rank: {key: count}}` sets both keys as
    the server does, any other value sets `dropped_rows` alone."""
    for entry in status["ranks"]:
        keys = drops.get(entry["rank"])
        if isinstance(keys, dict):
            entry["dropped_row_keys"], entry["dropped_rows"] = keys, sum(keys.values())
        elif entry["rank"] in drops:
            entry["dropped_rows"] = keys
    return status


def test_the_watchdog_block_carries_the_dropped_rows_as_an_upper_bound(tmp_path, no_part_is_opened):
    from tensorquill.runs import DROPPED_ROWS_NOTE

    status = _dropping(_status([0, 1, 2, 3]), {1: {"step": 2, "run_id": 1}, 2: {"step": 4}, 3: {"step": 1}})
    evidence = ev.all_ranks_evidence(_store(tmp_path, [0, 1, 2, 3], status))
    assert evidence["watchdog"]["dropped_rows"] == {
        "rows": 8, "by_key": {"run_id": 1, "step": 7}, "rank_ranges": "1-3", "upper_bound": True,
        "note": DROPPED_ROWS_NOTE}
    assert "upper bound" in evidence["watchdog"]["dropped_rows"]["note"]
    assert {k: v for k, v in evidence["watchdog"].items() if k != "dropped_rows"} == {
        k: status[k] for k in WATCHDOG_KEYS if k in status}


def test_the_ranks_are_ranges_and_bounded(tmp_path, no_part_is_opened):
    """However many ranks dropped rows, the block names 8 ranges and counts the rest."""
    ranks = list(range(40))
    evidence = ev.all_ranks_evidence(_store(tmp_path, ranks, _dropping(_status(ranks), {r: {"step": 1} for r in ranks[::2]})))
    said = evidence["watchdog"]["dropped_rows"]
    assert said["rows"] == 20 and said["rank_ranges"] == "0, 2, 4, 6, 8, 10, 12, 14, and 12 more"


@pytest.mark.parametrize("drops", [{}, {0: 0}, {0: -3}, {0: True}, {0: "5"}, {0: 1.5}, {0: None}])
def test_control_a_run_that_dropped_nothing_reads_as_before(tmp_path, no_part_is_opened, drops):
    status = _dropping(_status([0, 1]), drops)
    evidence = ev.all_ranks_evidence(_store(tmp_path, [0, 1], status))
    assert evidence["watchdog"] == {k: status[k] for k in WATCHDOG_KEYS if k in status}


def test_the_watcher_writes_again_when_only_the_dropped_rows_change(tmp_path):
    """Nothing else in the status changes: the count alone is news, as the block now carries it."""
    run = _store(tmp_path, [0, 1], _status([0, 1]))
    written: list[dict] = []

    def update(evidence: dict, _path: Path) -> None:
        written.append(evidence)
        if len(written) == 1:
            status = json.loads((run / "watchdog.json").read_text())
            (run / "watchdog.json").write_text(json.dumps(_dropping(status, {1: {"step": 3}})))

    ev.watch_all_ranks(run, tmp_path / "all.json", interval=0.0, polls=3, on_update=update)
    assert len(written) == 2
    assert "dropped_rows" not in written[0]["watchdog"]
    assert written[1]["watchdog"]["dropped_rows"]["rows"] == 3
