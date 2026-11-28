"""The liveness seam of wave AS: a rank whose liveness cannot be judged, in Python's run state.

Since lane FR-4 the server (`server/src/watchdog.rs`) writes, for a rank of a records folder whose
liveness cannot be judged (no beat file, or a folder on a network filesystem), `liveness: "not_checked"`
and `liveness_reason` in the rank's entry of `watchdog.json`, and its own `run_state` adds the
`degraded` reason `liveness_not_checked`, which names `rank_silent` and `job_stalled`
(WAVE_AS_CONTRACT.md section 5.4, Q10 (a), the owner's: never called silent or lost, the stall kinds
unavailable, the run degraded). Python's `run_state` and `other_kind_checks` knew nothing of it, so
for the same status the two engines gave different run states and the two kinds read `checked`.

The cases are shared with `server/tests/lane_ls_liveness_run_state_test.rs`
(`sdk/tests/fixtures/ranks_unknown/cases.json`, its `liveness_not_checked` object). The rest holds
the evidence (both detector engines), the all-ranks view, the CLI's run state line, the run listing,
the MCP tools and the watcher to the same reason, and one store the real server wrote from a records
folder with no beat file.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence as ev

DOCUMENT = json.loads((Path(__file__).parent / "fixtures" / "ranks_unknown" / "cases.json").read_text())
LIVENESS = DOCUMENT["liveness_not_checked"]
CASES = LIVENESS["cases"]
STALLS = ("job_stalled", "rank_silent")
NO_BEAT = "no beat file beside the records file"


def _expand(spans: list[list[int]]) -> list[int]:
    return [rank for first, last in spans for rank in range(first, last + 1)]


def _status(given: dict) -> dict | None:
    if "status" in given and given["status"] is None:
        return None
    entries = []
    for item in given["ranks"]:
        keys = {key: value for key, value in item.items() if key != "span"}
        entries.extend({"rank": rank, "attempt": 1, "last_step": 19, "state": "active", **keys}
                       for rank in range(item["span"][0], item["span"][1] + 1))
    return {"summary": given["summary"], "world_size": given["world_size"], "ranks": entries, "missing_ranks": [],
            "incidents": list(given.get("incidents", ()))}


def _python(given: dict) -> dict:
    status = _status(given)
    judged = _expand(given["judged"])
    not_checked = [{"check": check} for checks in (given.get("not_checked") or {}).values() for check in checks]
    return ev.run_state(incidents=(status or {}).get("incidents", ()), steps_judged=bool(judged), status=status,
                        not_checked=not_checked, judged_ranks=judged, judged_attempts=dict.fromkeys(judged, 1))


def _written(reason: dict | None) -> dict | None:
    """The case's reason with its ranks expanded from spans."""
    return None if reason is None else {**reason, "ranks": _expand(reason["ranks"])}


def test_the_cap_is_the_ranks_unknown_cap():
    assert ev.LISTED_RANKS == DOCUMENT["cap"] == 1000


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_shared_case_gives_the_written_run_state(name):
    case = CASES[name]
    expected = case["expected"]
    found = _python(case["given"])
    codes = expected["codes"]["python"] if isinstance(expected["codes"], dict) else expected["codes"]
    assert (found["state"], [r["code"] for r in found["reasons"]]) == (expected["state"], codes), found
    reasons = [r for r in found["reasons"] if r["code"] == "liveness_not_checked"]
    assert (reasons[0] if reasons else None) == _written(expected["liveness"])


def test_every_case_the_server_can_read_is_read_by_both_engines():
    """Only the case with no status at all is Python's alone: the server's run state has its own status."""
    assert {name for name, case in CASES.items() if case.get("engines", ["python", "rust"]) != ["python", "rust"]} == {
        "beside_no_status"}


def test_the_listed_ranks_and_the_count_add_up_to_the_detail_s_count():
    for name, case in CASES.items():
        reason = _written(case["expected"]["liveness"])
        if reason is None:
            continue
        whole = len(reason["ranks"]) + reason.get("ranks_omitted", 0)
        assert len(reason["ranks"]) <= DOCUMENT["cap"], name
        assert reason["detail"].startswith(f"rank_silent and job_stalled not checked on {whole} rank"), name


# --- what was checked ------------------------------------------------------------------------------------------


def _status_of(name: str) -> dict:
    """A case's status as a server writes the file (`read_watchdog` takes none without its schema version)."""
    return {"schema_version": 1, **_status(CASES[name]["given"])}


def test_the_stall_kinds_are_unavailable_with_the_liveness_reason():
    for name in ("one_rank_not_checked", "several_ranks_with_two_reasons", "more_ranks_than_are_listed"):
        reason = _written(CASES[name]["expected"]["liveness"])
        why = reason["detail"].split(": ", 1)[1]
        checks = ev.other_kind_checks(status=_status_of(name), status_expected=True, not_checked=(),
                                      flight_recorder=False, traincheck=False)
        for kind in STALLS:
            assert checks[kind] == {"value": "unavailable", "enough_history": False,
                                    "needs": "the server's progress status (watchdog.json)", "check": "liveness",
                                    "reason": why}, (name, kind)
    # A status without the key, and one whose not-judged rank has ended (no key), leave them checked.
    for name in ("an_older_status_without_the_keys", "a_rank_that_has_ended_has_no_liveness_key"):
        checks = ev.other_kind_checks(status=_status_of(name), status_expected=True, not_checked=(),
                                      flight_recorder=False, traincheck=False)
        assert all(checks[kind]["value"] == "checked" for kind in STALLS), name


def _records(steps: int = 30) -> list[dict]:
    return [{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
             "grad_norm": 0.9 + (s * 37 % 21) / 100} for s in range(steps)]


@pytest.mark.parametrize("detectors", ["python", "rust"])
def test_the_evidence_reads_degraded_with_the_reason_in_both_engines(detectors, tmp_path):
    if detectors == "rust":
        _need_rust()
    status = _status_of("one_rank_not_checked")
    found = tensorquill.build_evidence(_records(), watchdog=status, detectors=detectors)
    assert found["run_state"] == {"state": "degraded", "reasons": [_written(CASES["one_rank_not_checked"]["expected"]["liveness"])]}
    for kind in STALLS:
        assert (found["kind_checks"][kind]["value"], found["kind_checks"][kind]["check"]) == ("unavailable", "liveness")
    # Not a `not_checked` entry: the reason is the run state's own, as a missing status's is (`no_status`).
    assert "not_checked" not in found
    assert ev.incident_summary(found).splitlines()[1].endswith("2 unavailable (job_stalled, rank_silent)")
    # Without the keys the same records read healthy and the stall kinds checked.
    plain = tensorquill.build_evidence(_records(), watchdog=_status_of("an_older_status_without_the_keys"),
                                       detectors=detectors)
    assert plain["run_state"] == {"state": "healthy", "reasons": []}
    assert all(plain["kind_checks"][kind]["value"] == "checked" for kind in STALLS)


def test_both_engines_give_the_same_evidence_beside_a_not_judged_rank():
    _need_rust()
    status = _status_of("beside_a_lost_rank")
    python = tensorquill.build_evidence(_records(), watchdog=status, detectors="python")
    rust = tensorquill.build_evidence(_records(), watchdog=status, detectors="rust")
    for key in ("incidents", "kind_checks", "run_state"):
        assert python[key] == rust[key], key
    assert python.get("not_checked") == rust.get("not_checked")
    assert [r["code"] for r in python["run_state"]["reasons"]] == CASES["beside_a_lost_rank"]["expected"]["codes"]


def _need_rust():
    pytest.importorskip("pyarrow")
    from test_flight_e2e import BINARY

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")


def test_a_stop_notice_read_later_goes_before_the_liveness_reason(tmp_path):
    """`with_run_end` puts a local file's `capture_stopped` where `run_state` would: before this reason."""
    status = _status_of("one_rank_not_checked")
    found = tensorquill.build_evidence(_records(), watchdog=status)
    later = ev.with_run_end(found, {"state": "capture_stopped", "reason": "sink_error", "step": 7})
    whole = ev.run_state(incidents=(), steps_judged=True, status=status, judged_attempts={0: 1},
                         stopped_here={0: {"reason": "sink_error", "step": 7}})
    assert [r["code"] for r in later["run_state"]["reasons"]] == [r["code"] for r in whole["reasons"]] == [
        "capture_stopped", "liveness_not_checked"]


# --- the readers ------------------------------------------------------------------------------------------------


def _store(tmp_path: Path) -> Path:
    """A store's run of two ranks, as test_kind_checks writes one by hand, whose status says rank 0's
    liveness is not judged."""
    from test_kind_checks import hand_store, steps

    folder = hand_store(tmp_path, {0: steps(60), 1: steps(60)}, status="active")
    status = json.loads((folder / "watchdog.json").read_text())
    status["ranks"][0].update({"state": "active", "liveness": "not_checked", "liveness_reason": NO_BEAT})
    (folder / "watchdog.json").write_text(json.dumps(status), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "project": "p", "name": "liveness"}))
    return folder


LINE = f"Run state: degraded (rank_silent and job_stalled not checked on 1 rank: {NO_BEAT})"
REASON = {"state": "degraded", "code": "liveness_not_checked", "ranks": [0], "kinds": ["rank_silent", "job_stalled"],
          "detail": f"rank_silent and job_stalled not checked on 1 rank: {NO_BEAT}"}


def test_the_all_ranks_view_the_watcher_and_the_mcp_status_agree(tmp_path):
    from test_kind_checks import three_ways

    folder = _store(tmp_path)
    view, summary, status = three_ways(folder, tmp_path)
    assert view["run_state"] == {"state": "degraded", "reasons": [REASON]}
    for kind in STALLS:
        assert (view["kind_checks"][kind]["value"], view["kind_checks"][kind]["check"]) == ("unavailable", "liveness")
    assert status["run_state"] == view["run_state"]
    assert status["kinds"]["unavailable"] == dict.fromkeys(STALLS, NO_BEAT)
    assert ev.run_state_line(view) == LINE


def test_one_rank_s_evidence_from_the_store_says_it_too(tmp_path):
    folder = _store(tmp_path)
    seen: list[dict] = []
    for rank in (0, 1):  # the run's reason, whichever rank is looked at
        ev.watch(folder / f"rank={rank}", tmp_path / f"e{rank}.json", interval=0.0, polls=1,
                 on_update=lambda found, path: seen.append(found))
        assert seen[-1]["run_state"] == {"state": "degraded", "reasons": [REASON]}, rank
        assert ev.run_state_line(seen[-1]) == LINE


def test_the_command_line_prints_it(tmp_path):
    folder = _store(tmp_path)
    env = {**os.environ, "PYTHONPATH": str(Path(ev.__file__).parents[1])}
    shown = subprocess.run([sys.executable, "-m", "tensorquill", str(folder), "--rank", "all", "-o", str(tmp_path / "o.json")],
                           capture_output=True, text=True, env=env, timeout=120)
    assert LINE in shown.stdout.splitlines(), (shown.stdout, shown.stderr)


def test_the_run_listing_and_its_mcp_tool_say_degraded(tmp_path):
    from tensorquill import mcp_server, runs

    folder = _store(tmp_path)
    store = folder.parent.parent
    [row] = tensorquill.list_runs(store)
    assert row["run_state"] == "degraded" == ev.all_ranks_evidence(folder)["run_state"]["state"]
    assert " degraded " in runs.listing_text([row], store)
    [listed] = mcp_server.list_runs(mcp_server.Source(folder), {})["runs"]  # the store's runs/ beside the run
    assert listed["run_state"] == "degraded"
    answer = mcp_server.list_incidents(mcp_server.Source(folder), {})
    assert answer["run_state"]["state"] == "degraded"
    assert REASON in answer["run_state"]["reasons"]


# --- through the server: a records folder with no beat file ------------------------------------------------------


def test_the_server_s_reason_and_python_s_are_the_same_for_a_folder_with_no_beat_file(tmp_path):
    pytest.importorskip("pyarrow")
    from test_flight_e2e import BINARY

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    records, store = tmp_path / "records", tmp_path / "store"
    records.mkdir()
    rows = [{**r, "run_id": "liveness", "attempt": 1} for r in _records(40)]
    (records / "liveness.rank0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    env = {**os.environ, "XDG_CACHE_HOME": str(tmp_path / "cache"), "XDG_STATE_HOME": str(tmp_path / "state")}
    server = subprocess.Popen([str(BINARY), "--records", str(records), "--store", str(store), "--flush-seconds", "0.2",
                               "--watchdog-seconds", "0.5"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env=env)
    status_file = store / "runs" / "liveness" / "watchdog.json"
    try:
        deadline = time.monotonic() + 60
        while True:
            status = None
            try:
                status = json.loads(status_file.read_text())
            except (FileNotFoundError, ValueError):
                pass
            # Once the rank's report is counted: a status written before it reads `unknown` beside `no_steps`.
            if status and status["ranks"] and status["ranks"][0].get("last_step") == 39 and [
                    r.get("code") for r in status["run_state"]["reasons"]] == ["liveness_not_checked"]:
                break
            assert time.monotonic() < deadline, status
            time.sleep(0.1)
        entry = status["ranks"][0]
        assert (entry["state"], entry["liveness"], entry["liveness_reason"]) == ("active", "not_checked", NO_BEAT)
        rust = next(r for r in status["run_state"]["reasons"] if r["code"] == "liveness_not_checked")
        found = tensorquill.build_evidence(store / "runs" / "liveness")
        python = next(r for r in found["run_state"]["reasons"] if r["code"] == "liveness_not_checked")
        assert python == rust == REASON
        assert found["run_state"]["state"] == status["run_state"]["state"] == "degraded"
        assert all(found["kind_checks"][kind]["value"] == "unavailable" for kind in STALLS)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=30)
