"""The judge worker against a real server (one-engine contract J2 to J8): `python -m tensorquill serve` over a
records folder (the folder route), the server as its child and the judge in the command's process. What the server then shows of each rank, through `GET .../report`, `GET .../incidents` and the Python
store readers, is `build_evidence` on the rank's file, each incident through the read API with the line a summary
prints for it as `sentence` and how its kind's rule has been proven as `proven`; the run's cross-rank object in `watchdog.json` is what the
Python functions give on the files; a resume is one rebuild; a run judged before a restart is not judged again;
and a kill of the command, its server or both, while the run keeps writing, loses nothing and stores no step
twice. Each test starts its own command, and is skipped without the binary or pyarrow.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

import tensorquill
from tensorquill import activation_compare as ac
from tensorquill import evidence as ev
from tensorquill import kind_support
from tensorquill.data_checks import _hashed_steps, _ranks_compared, detect_duplicate_batches
from tensorquill.identity import MalformedRecordError, is_scalar_record

from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, alive, judged, stored_rows
from _records import differences, everything
from test_judge_report import SHOWN

pytestmark = [
    pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"),
    pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built"),
]


def _two_ranks(steps: int, run: str = "two") -> dict[int, list[dict]]:
    """Two ranks of one run that every rule reads (`everything`), with batch hashes that one step draws twice
    across the ranks' shares, and replica observations that agree but at step 60, where rank 1 drifts."""
    out = {}
    for rank in (0, 1):
        records = []
        for record in everything(steps):
            step = record["step"]
            record = {**record, "run_id": run, "rank": rank}
            record["data"] = {"batches": 1, "epoch": 0, "data_rank": rank,
                              "batch_hash": f"v2:{step}" if step == 40 else f"v2:{rank}-{step}"}
            if step % 10 == 0:
                drift = 0.5 if (rank, step) == (1, 60) else 0.0
                record["replica"] = {"v": 1, "launch": "launch-1", "group": [0, 1],
                                     "params": {"w": {"fp": [1.0 + drift, 2.0, 0.25]}}}
            records.append(record)
        out[rank] = records
    return out


def _single_rank_cases() -> dict[str, list[dict]]:
    """The int64 cases and the values the columns cannot hold, one run each, as the engines' own tests give them."""
    import test_engines_int64_data_and_resume as int64_data
    import test_engines_int64_router_and_probe as int64_router
    import test_values_the_columns_cannot_hold as values

    cases: dict[str, list[dict]] = {}
    for name, records in int64_data.CASES.items():
        cases[f"int64-{name}"] = records
    for name, (records, options) in int64_router.MOE_CASES.items():
        if not options:
            cases[f"moe-{name}"] = records
    for name, records in int64_router.MEMORY_CASES.items():
        cases[f"memory-{name}"] = records
    for name, (value, _) in values.STALL_GRAD_NORMS.items():
        cases[f"stall-{name}"] = values._stall(value)
        cases[f"gradients-{name}"] = values._gradient_run(value)
    out = {}
    for name, records in cases.items():
        run = "".join(c if c.isalnum() or c in "-_." else "-" for c in name)[:60]
        records = [{"schema_version": 1, **r, "run_id": run, "rank": 0} for r in records]
        try:
            tensorquill.build_evidence(records)
        except (ValueError, MalformedRecordError):
            continue  # refused by every reader, by design of the case
        out[run] = records
    return out


def _write(folder: Path, run: str, rank: int, records: list[dict], mode: str = "w") -> Path:
    path = folder / f"{run}.rank{rank}.jsonl"
    with path.open(mode, encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")
    return path


def _last(records: list[dict]) -> int:
    training = [r for r in records if not is_scalar_record(r)]
    order = list(dict.fromkeys(r.get("attempt", 0) for r in training))
    effective = ev.resolve_attempts(training)
    return max(int(r["step"]) for r in effective if r.get("attempt", 0) == order[-1])


def _nulled(value):
    """`value` with the capture's spellings of a value that is not finite as null, as a report carries a float NaN:
    `differences` takes "nan" on the Python side against null on the other."""
    if isinstance(value, str) and value in ("nan", "inf", "-inf"):
        return None
    if isinstance(value, dict):
        return {key: _nulled(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_nulled(item) for item in value]
    return value


def _rank_differences(served: Served, run: str, rank: int, file: Path) -> list[str]:
    """Where what the server shows of one rank differs from `build_evidence` on its file."""
    folder = served.store / "runs" / run / f"rank={rank}"
    status = ev.read_watchdog(served.store / "runs" / run / "watchdog.json")
    look = ev.read_server_report(folder)
    if look["state"] != "current":
        return [f"{run} rank {rank}: {look['state']}: {look['reason']}"]
    got = ev._report_evidence(folder, look, status)
    want = tensorquill.build_evidence(file, watchdog=status)
    # A difference of the two readers that is not the report's: `build_evidence` gives the status's
    # `duplicate_batches` incident the rank's scalar context, and the store reader (`_report_evidence`) adds none to
    # an incident it takes from the status, whatever made the report.
    for incident in want["incidents"]:
        if incident["kind"] in ev._STATUS_INCIDENT_KINDS:
            incident.pop("scalars", None)
    # And one more: the store reader's `watchdog` block names the rows the server dropped for the rank (a server
    # started again reads a records file again from its saved offset), which a file's evidence has no status for.
    if isinstance(got.get("watchdog"), dict):
        dropped = ev._rank_dropped_rows_said(status, rank)
        got["watchdog"] = {k: v for k, v in got["watchdog"].items() if k not in dropped}
    found = []
    for key in SHOWN:
        if (key in want) != (key in got):
            found.append(f"{run} rank {rank} {key}: in build_evidence {key in want}, read back {key in got}")
        elif key in want:
            # A value that is not finite is spelled as the capture spells it (`json_safe`): a rank's parts give
            # the scalars' "nan" as text where its file gives a float, and a report carries null for a float NaN.
            found += differences(ev.json_safe(want[key]), _nulled(got[key]), f"{run} rank {rank} {key}")
    # The same report through the read API, as the server stored it.
    code, served_report = served.get(f"/v1/runs/{run}/ranks/{rank}/report")
    stored = json.loads((folder / "incidents.json").read_text(encoding="utf-8"))
    if code != 200 or served_report != stored:
        found.append(f"{run} rank {rank}: GET .../report gave {code}, not the stored incidents.json")
    own = [i for i in want["incidents"] if i["kind"] not in ev._STATUS_INCIDENT_KINDS]
    # Each incident's `sentence` is the line a summary prints for the incident build_evidence gives; the rest of the
    # incident is build_evidence's.
    said = [i.get("sentence") for i in stored["incidents"]]
    if len(said) != len(own) or said != [ev.incident_line(i) for i in own]:
        found.append(f"{run} rank {rank} GET .../report sentences {said}")
    # And its `proven`, its kind's row of kind_support, which the intake keeps as given, as it keeps `sentence`.
    proven = [i.get("proven") for i in stored["incidents"]]
    if proven != [kind_support.proven(i["kind"]) for i in own] or None in proven:
        found.append(f"{run} rank {rank} GET .../report proven {proven}")
    bare = [{k: v for k, v in i.items() if k not in ("sentence", "proven")} for i in stored["incidents"]]
    found += differences(ev.json_safe(own), _nulled(bare), f"{run} rank {rank} GET .../report incidents")
    # GET .../incidents: the first incident of each kind, with its sentence as stored.
    code, listed = served.get(f"/v1/runs/{run}/incidents")
    firsts = {}
    for incident in stored["incidents"]:
        firsts.setdefault(incident["kind"], incident.get("sentence"))
    served_said = {e["kind"]: e.get("sentence") for e in listed.get("incidents", ()) if e.get("rank") == rank}
    if code != 200 or served_said != firsts:
        found.append(f"{run} rank {rank}: GET .../incidents sentences {served_said}, not {firsts}")
    served_proven = {e["kind"]: e.get("proven") for e in listed.get("incidents", ()) if e.get("rank") == rank}
    if served_proven != {kind: kind_support.proven(kind) for kind in firsts}:
        found.append(f"{run} rank {rank}: GET .../incidents proven {served_proven}")
    found += differences({k: want["kind_checks"][k] for k in ev.SERVER_KINDS}, stored["kind_checks"],
                         f"{run} rank {rank} GET .../report kind_checks")
    return found


def _incident_kinds(served: Served, run: str) -> dict[int, list[str]]:
    code, body = served.get(f"/v1/runs/{run}/incidents")
    assert code == 200, body
    out: dict[int, list[str]] = {}
    for entry in body["incidents"]:
        out.setdefault(entry["rank"], []).append(entry["kind"])
    return {rank: sorted(kinds) for rank, kinds in out.items()}


def _expected_cross(files: list[Path]) -> dict:
    records = [r for path in files for r in tensorquill.load_records(path, all_attempts=True)]
    resolved = ev.resolve_attempts([r for r in records if not is_scalar_record(r)])
    found = detect_duplicate_batches(resolved)
    replica = ev.replica_across_ranks(records) or ev._replica_object(ev.compare_replicas(records), ev.DRIFT_TOLERANCE)
    probe = ev.activation_across_ranks(records)  # the ranks' activations compared, where any rank wrote replica_probe
    if probe is not None and ac.asked(probe):
        replica = {**replica, "probe": ac.status_section(probe)}
    return {"duplicate_batches": {k: v for k, v in found.items() if k != "kind"} if found else None,
            "ranks_compared": _ranks_compared(_hashed_steps(resolved)), "replica": replica}


def _cross_differences(served: Served, run: str, files: list[Path]) -> list[str]:
    """Where the status's cross-rank object differs from the Python functions on the files, `legacy` in step order
    (the judge's order, whatever order the ranks' records came in), and where its `covers` differs from the
    attempt and last step of each rank's report."""
    status = json.loads((served.store / "runs" / run / "watchdog.json").read_text(encoding="utf-8"))
    expected = _expected_cross(files)
    if isinstance(expected["replica"], dict) and "legacy" in expected["replica"]:
        expected["replica"]["legacy"] = sorted(expected["replica"]["legacy"], key=lambda e: (e["step"], e["rank"]))
    found = {key: status.get(key) for key in expected}
    covers = found["replica"].pop("covers", None) if isinstance(found["replica"], dict) else None
    if isinstance(found["replica"], dict):
        found["replica"].pop("made_with", None)
        found["replica"].pop("waiting", None)
    reports = {}
    for folder in sorted((served.store / "runs" / run).glob("rank=*")):
        try:
            report = json.loads((folder / "incidents.json").read_text(encoding="utf-8"))
        except OSError:
            continue
        reports[str(report["rank"])] = [report["attempt"], report["last_step"]]
    out = differences(expected, found, f"{run} watchdog.json")
    if covers != reports:
        out.append(f"{run} watchdog.json replica.covers {covers} != the reports' {reports}")
    return out


def _cross_written(served: Served, run: str, ranks: list[int]) -> bool:
    try:
        status = json.loads((served.store / "runs" / run / "watchdog.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return status.get("ranks_compared") == ranks and isinstance(status.get("replica"), dict)


def test_every_rank_reads_as_build_evidence_on_its_file_and_the_cross_rank_object_as_the_python_functions(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    two = _two_ranks(150)
    files = {("two", rank): _write(records, "two", rank, own) for rank, own in two.items()}
    singles = _single_rank_cases()
    assert len(singles) >= 10, sorted(singles)
    for run, own in singles.items():
        files[(run, 0)] = _write(records, run, 0, own)
    lasts = {key: _last(tensorquill.load_records(path, all_attempts=True)) for key, path in files.items()}
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: all(judged(served.store, run, {rank: last}) for (run, rank), last in lasts.items()),
                        "every rank judged through its last step")
        served.wait_for(lambda: _cross_written(served, "two", [0, 1]), "the cross-rank object in the status")
        found = [d for (run, rank), path in sorted(files.items()) for d in _rank_differences(served, run, rank, path)]
        assert found == []
        assert _cross_differences(served, "two", [files[("two", 0)], files[("two", 1)]]) == []
        status = json.loads((served.store / "runs" / "two" / "watchdog.json").read_text(encoding="utf-8"))
        assert status["duplicate_batches"]["step"] == 40 and status["ranks_compared"] == [0, 1]
        assert any(i.get("source") == "replica" for i in status["replica"]["replica_drift"])
        # GET .../incidents: each rank's kinds, one entry a kind, as build_evidence finds them.
        want = {rank: sorted({i["kind"] for i in tensorquill.build_evidence(files[("two", rank)])["incidents"]})
                for rank in (0, 1)}
        assert _incident_kinds(served, "two") == want
        # The all-ranks view of the store (reports and status) against the same view of the files' evidence.
        view = ev.all_ranks_evidence(served.store / "runs" / "two")
        local = ev.combine_rank_evidence(
            {rank: tensorquill.build_evidence(files[("two", rank)], watchdog=status) for rank in (0, 1)},
            status=status, status_expected=True)
        assert differences(local["kind_checks"], view["kind_checks"], "kind_checks") == []
        assert differences(local["run_state"]["state"], view["run_state"]["state"], "run_state") == []
        assert view["judged_ranks"] == [0, 1]
    finally:
        assert served.stop() == 0, served.said()


def test_a_routing_entropy_collapse_and_its_not_checked_entry_read_back_from_the_server_as_build_evidence(tmp_path):
    """`routing_entropy_collapse` through the judge, the server's intake and `read_server_report`: a run that raises it
    with one router refused and an entry not judged (the kind `checked`, the `token_entropy` entry with
    `routers_read`), and a run whose only router was refused (the kind `unavailable`) read back from the store as
    `build_evidence` gives them on the files, and the all-ranks view takes each rank's value."""
    from _records import routing_entropy

    records = tmp_path / "records"
    records.mkdir()
    collapse = [{**r, "run_id": "entropy", "rank": 0} for r in routing_entropy()]
    refused = [{**r, "run_id": "entropy", "rank": 1} for r in routing_entropy()]
    for record in refused:
        record.pop("token_entropy")
    refused[0]["token_entropy_refused"] = {"a": "why a", "b": "why b"}
    files = {rank: _write(records, "entropy", rank, own) for rank, own in ((0, collapse), (1, refused))}
    lasts = {rank: _last(tensorquill.load_records(path, all_attempts=True)) for rank, path in files.items()}
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "entropy", lasts), "both ranks judged through their last step")
        assert [d for rank, path in files.items() for d in _rank_differences(served, "entropy", rank, path)] == []
        report = json.loads((served.store / "runs" / "entropy" / "rank=0" / "incidents.json").read_text())
        assert [i["kind"] for i in report["incidents"] if i["kind"] == "routing_entropy_collapse"] == [
            "routing_entropy_collapse"]
        assert [n["routers_read"] for n in report["not_checked"] if n["check"] == "token_entropy"] == [2]
        view = ev.all_ranks_evidence(served.store / "runs" / "entropy")
        check = view["kind_checks"]["routing_entropy_collapse"]
        assert check["value"] == "unavailable" and check["ranks"] == {"checked": [0], "unavailable": [1]}, check
    finally:
        assert served.stop() == 0, served.said()


def test_a_resume_that_replaces_judged_steps_is_one_rebuild_and_the_right_report(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    first = [{"schema_version": 1, "run_id": "resume", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
              "grad_norm": 1.0 + 0.01 * (s % 7), "loss": 2.0 - s / 100, "lr": [0.001]} for s in range(60)]
    path = _write(records, "resume", 0, first)
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "resume", {0: 59}), "attempt 1 judged")
        second = [{**r, "attempt": 2, "ts": 100.0 + r["step"], "lr": [0.002]} for r in first[30:]] + [
            {**first[0], "attempt": 2, "step": s, "ts": 100.0 + s, "lr": [0.002]} for s in range(60, 80)]
        _write(records, "resume", 0, second, mode="a")
        served.wait_for(lambda: judged(served.store, "resume", {0: 79}), "attempt 2 judged")
        report = json.loads((served.store / "runs" / "resume" / "rank=0" / "incidents.json").read_text())
        assert (report["attempt"], report["last_step"], report["rebuilds"], report["engine"]) == (2, 79, 1, "python")
        assert _rank_differences(served, "resume", 0, path) == []
        assert "resume_lr_change" in {i["kind"] for i in report["incidents"]}
    finally:
        assert served.stop() == 0, served.said()


def test_a_run_judged_before_a_restart_is_not_judged_again_and_a_rank_that_grows_is_judged_once(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    two = _two_ranks(100)
    files = [_write(records, "two", rank, own) for rank, own in two.items()]
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "two", {0: 99, 1: 99}), "both ranks judged")
        served.wait_for(lambda: _cross_written(served, "two", [0, 1]), "the cross-rank object in the status")
    finally:
        assert served.stop() == 0, served.said()
    parts = {rank: len(ev._parquet_parts(served.store / "runs" / "two" / f"rank={rank}", rank)) for rank in (0, 1)}
    again = Served(tmp_path, records, tmp_path / "store")
    try:
        time.sleep(3)  # ten looks
        assert again.part_reads() == [], again.part_reads()
        assert judged(again.store, "two", {0: 99, 1: 99})
        assert _cross_differences(again, "two", files) == []
        # Rank 0 grows: it is judged from its first part once, and rank 1's parts are read for the cross-rank
        # object only, once each.
        more = [{**r, "step": r["step"] + 100, "ts": r["ts"] + 100.0} for r in two[0][:20]]
        for r in more:
            r.pop("replica", None)
            r["data"] = {**r["data"], "batch_hash": f"v2:0-{r['step']}"}
        _write(records, "two", 0, more, mode="a")
        again.wait_for(lambda: judged(again.store, "two", {0: 119, 1: 99}), "rank 0 judged through its new step")
        again.wait_for(lambda: _cross_differences(again, "two", files) == [], "the cross-rank object of both ranks")
        time.sleep(1)
        reads = again.part_reads()
        by_part = {}
        for read in reads:
            by_part[(read["rank"], read["part"])] = by_part.get((read["rank"], read["part"]), 0) + 1
        assert max(by_part.values()) == 1, by_part
        assert {rank for rank, _ in by_part} == {0, 1}
        assert sum(1 for rank, _ in by_part if rank == 1) == parts[1]
        report = json.loads((again.store / "runs" / "two" / "rank=0" / "incidents.json").read_text())
        assert report["rebuilds"] == 0
        assert _rank_differences(again, "two", 0, files[0]) == []
    finally:
        assert again.stop() == 0, again.said()


def test_a_report_judged_by_other_thresholds_is_judged_again_at_a_start(tmp_path):
    """J4 asks whether a stored report is current with the thresholds this judge applies: one judged by others is
    not, so the rank is judged again from its first part, and its report lists the thresholds now applied."""
    records = tmp_path / "records"
    records.mkdir()
    _write(records, "two", 0, _two_ranks(60)[0])
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "two", {0: 59}), "the rank judged")
    finally:
        assert served.stop() == 0, served.said()
    again = Served(tmp_path, records, tmp_path / "store", "--thresholds", '{"starve_window": 7}')
    try:
        folder = again.store / "runs" / "two" / "rank=0"
        again.wait_for(lambda: ev.read_server_report(folder, starve_window=7)["state"] == "current",
                       "the rank judged again with the thresholds given")
        assert {read["part"] for read in again.part_reads()} == {p.name for p in ev._parquet_parts(folder, 0)}
    finally:
        assert again.stop() == 0, again.said()


def test_a_stop_once_the_reports_are_current_never_loses_the_cross_rank_object(tmp_path):
    """With the real command: two ranks of 2,000 steps (a batch drawn
    twice at step 40, a drift at step 60), SIGINT as soon as rank 1's report reads current, before the object can
    have been handed over. Restarted, the command makes the object, and it is the Python functions' on the files."""
    records = tmp_path / "records"
    records.mkdir()
    files = [_write(records, "two", rank, own) for rank, own in _two_ranks(2000).items()]
    served = Served(tmp_path, records, tmp_path / "store")
    served.wait_for(lambda: judged(served.store, "two", {1: 1999}), "rank 1 judged", timeout=180)
    assert served.stop(signal.SIGINT) == 0, served.said()
    again = Served(tmp_path, records, tmp_path / "store")
    try:
        again.wait_for(lambda: _cross_differences(again, "two", files) == [], "the run's cross-rank object",
                       timeout=180, said=lambda: _cross_differences(again, "two", files)[:4])
        status = json.loads((again.store / "runs" / "two" / "watchdog.json").read_text(encoding="utf-8"))
        assert status["duplicate_batches"]["step"] == 40 and status["ranks_compared"] == [0, 1]
        assert any(i.get("step") == 60 for i in status["replica"]["replica_drift"])
    finally:
        assert again.stop() == 0, again.said()


def test_a_finished_run_judged_after_it_settled_is_read_once_and_not_again(tmp_path):
    """The covers rule on a run the server holds as finished (its ranks' end markers read): stored and settled with
    no judge running, then served three times. The first start judges it and hands over the object, which lands in
    the settled run's status with its covers; the next two starts read no part."""
    import secrets

    from _judge_harness import BINARY, serve_env

    records = tmp_path / "records"
    records.mkdir()
    files = []
    for rank, own in _two_ranks(100).items():
        path = _write(records, "two", rank, own)
        files.append(path)
        marker = {"marker": "tensorquill_run_end", "version": 1, "run_id": "two", "rank": rank, "attempt": 1,
                  "closed_at": 0.0, "records_bytes": path.stat().st_size, "outcome": "closed"}
        (records / f"two.rank{rank}.end.json").write_text(json.dumps(marker), encoding="utf-8")
    store = tmp_path / "store"
    bare = subprocess.Popen([str(BINARY), "--records", str(records), "--store", str(store),
                             "--http-listen", "127.0.0.1:0", "--watchdog-seconds", "0.3", "--flush-seconds", "0.2"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=serve_env(tmp_path, TENSORQUILL_JUDGE_TOKEN=secrets.token_urlsafe(32)))
    status_file = store / "runs" / "two" / "watchdog.json"
    deadline = time.monotonic() + 60
    while not (status_file.exists() and json.loads(status_file.read_text()).get("summary") == "finished"):
        assert time.monotonic() < deadline, "the run did not settle"
        time.sleep(0.1)
    bare.send_signal(signal.SIGTERM)
    assert bare.wait(60) == 0
    assert json.loads(status_file.read_text()).get("replica") is None
    for start in range(3):
        served = Served(tmp_path, records, store)
        try:
            served.wait_for(lambda: judged(store, "two", {0: 99, 1: 99}) and _cross_differences(served, "two", files) == [],
                            "the run judged and its object in its status")
            time.sleep(1)  # three looks
            reads = served.part_reads()
            assert (len(reads) > 0) == (start == 0), (start, reads)
        finally:
            assert served.stop() == 0, served.said()


def _tolerance_differences(served: Served, files: list[Path], tolerance: float) -> list[str]:
    """Where the status's replica object differs from `compare_replicas` on the files at this tolerance."""
    try:
        status = json.loads((served.store / "runs" / "two" / "watchdog.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["no status yet"]
    replica = dict(status.get("replica") or {})
    for key in ("covers", "made_with", "waiting"):
        replica.pop(key, None)
    records = [r for path in files for r in tensorquill.load_records(path, all_attempts=True)]
    expected = ev._replica_object(ev.compare_replicas(records, tolerance=tolerance), tolerance)
    if "legacy" in expected:
        expected["legacy"] = sorted(expected["legacy"], key=lambda e: (e["step"], e["rank"]))
    return differences(expected, replica, "replica")


@pytest.mark.parametrize("first,then", [(0.01, 1e-6), (1e-6, 0.01)])
def test_a_change_of_drift_tolerance_with_a_stop_before_the_object_is_made_good_at_the_next_start(tmp_path, first, then):
    """A change of drift tolerance with the real command: two finished ranks of 3,000 steps, rank 1 off by
    1e-3 at step 60. Served at `first`; served at `then` and stopped (SIGINT) as soon as both reports show `then`,
    before the object can follow; served at `then` again: the object is made again, `compare_replicas`' at
    `then` (one drift at 1e-6, none at 0.01), though its covers matched the reports."""
    from test_judge_cross_and_bad_parts import _plain

    records = tmp_path / "records"
    records.mkdir()
    files = []
    for rank, own in _plain(3000, drift=1e-3).items():
        path = _write(records, "two", rank, own)
        files.append(path)
        marker = {"marker": "tensorquill_run_end", "version": 1, "run_id": "two", "rank": rank, "attempt": 1,
                  "closed_at": 0.0, "records_bytes": path.stat().st_size, "outcome": "closed"}
        (records / f"two.rank{rank}.end.json").write_text(json.dumps(marker), encoding="utf-8")
    store = tmp_path / "store"

    def at(tolerance):
        return ("--thresholds", json.dumps({"drift_tolerance": tolerance}))

    def tolerances():
        found = []
        for rank in (0, 1):
            try:
                found.append(json.loads((store / "runs" / "two" / f"rank={rank}" / "incidents.json").read_text())
                             ["thresholds"]["drift_tolerance"])
            except (OSError, ValueError, KeyError):
                found.append(None)
        return found

    one = Served(tmp_path, records, store, *at(first))
    try:
        one.wait_for(lambda: _tolerance_differences(one, files, first) == [], "the object at the first tolerance",
                     timeout=180)
    finally:
        assert one.stop() == 0, one.said()
    two = Served(tmp_path, records, store, *at(then))
    two.wait_for(lambda: tolerances() == [then, then], "both reports at the new tolerance", timeout=180)
    assert two.stop(signal.SIGINT) == 0, two.said()
    three = Served(tmp_path, records, store, *at(then))
    try:
        three.wait_for(lambda: _tolerance_differences(three, files, then) == [], "the object made again",
                       timeout=180, said=lambda: _tolerance_differences(three, files, then)[:4])
        replica = json.loads((store / "runs" / "two" / "watchdog.json").read_text())["replica"]
        assert replica["made_with"]["drift_tolerance"] == then
        assert len([i for i in replica["replica_drift"] if i["source"] == "replica"]) == (1 if then < 1e-3 else 0)
    finally:
        assert three.stop() == 0, three.said()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFO on this system")
def test_a_fifo_in_a_parts_place_with_the_real_command_is_waited_at_and_sigterm_stops_it(tmp_path):
    """A FIFO named as rank 0's next part, under the real command. The judge says one line and waits
    at it while rank 1 goes on, and SIGTERM stops the command within its limits."""
    records = tmp_path / "records"
    records.mkdir()
    for rank, own in _two_ranks(60).items():
        _write(records, "two", rank, own)
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "two", {0: 59, 1: 59}), "both ranks judged")
        folder = served.store / "runs" / "two" / "rank=0"
        attempt = next(folder.glob("attempt=*"))
        os.mkfifo(attempt / "part-00000060-00000069.parquet")
        served.wait_for(lambda: any("is not a regular file" in line for line in served.err), "the judge's line")
        time.sleep(1)
        assert len([line for line in served.err if "is not a regular file" in line]) == 1, served.said()
        began = time.monotonic()
        assert served.stop(timeout=90) == 0, served.said()
        assert time.monotonic() - began < 70
    finally:
        if served.process.poll() is None:
            served.kill()


class _Writer:
    """Two ranks' files written at about 20 steps a second each, as a training job writes them."""

    def __init__(self, folder: Path, steps: int) -> None:
        self.records = _two_ranks(steps, run="live")
        self.paths = [folder / f"live.rank{rank}.jsonl" for rank in (0, 1)]
        self.written = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        outs = [path.open("w", encoding="utf-8") for path in self.paths]
        try:
            for index in range(len(self.records[0])):
                for rank, out in enumerate(outs):
                    out.write(json.dumps(self.records[rank][index]) + "\n")
                    out.flush()
                self.written = index + 1
                time.sleep(0.05)
        finally:
            for out in outs:
                out.close()

    def wait(self, steps: int) -> None:
        deadline = time.monotonic() + 60
        while self.written < steps:
            assert time.monotonic() < deadline
            time.sleep(0.05)


def _settled(served: Served, writer: _Writer) -> None:
    writer.thread.join(60)
    last = len(writer.records[0]) - 1
    served.wait_for(lambda: judged(served.store, "live", {0: last, 1: last}), "both ranks judged through the end")
    served.wait_for(lambda: _cross_differences(served, "live", writer.paths) == [], "the run's cross-rank object",
                    said=lambda: _cross_differences(served, "live", writer.paths)[:5])
    for rank in (0, 1):
        rows = stored_rows(served.store, "live", rank)
        assert len(rows) == len(set(rows)) == last + 1, f"rank {rank}: {len(rows)} rows, {len(set(rows))} distinct"
        assert _rank_differences(served, "live", rank, writer.paths[rank]) == []


@pytest.mark.parametrize("killed", ["both", "server", "judge"])
def test_a_kill_while_the_run_writes_loses_nothing_and_stores_no_step_twice(tmp_path, killed):
    """`both`: the command and its server at once (a machine's crash). `server`: the server alone, and the command
    ends non-zero saying so. `judge`: the command alone (SIGKILL, which it cannot catch), and its server, started
    with --exit-with-parent, stops within seconds, which leaves the store free for the next start."""
    records = tmp_path / "records"
    records.mkdir()
    writer = _Writer(records, 200)
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        writer.wait(60)
        if killed == "both":
            served.kill()
        elif killed == "server":
            server = served.server_pid
            os.kill(server, signal.SIGKILL)
            code = served.process.wait(30)
            assert code != 0
            assert any("tensorquill-server stopped while the judge ran" in line for line in served.err), served.said()
        else:
            server = served.server_pid
            os.kill(served.process.pid, signal.SIGKILL)
            served.process.wait(30)
            deadline = time.monotonic() + 15
            while alive(server):
                assert time.monotonic() < deadline, "the server outlived its judge"
                time.sleep(0.1)
        again = Served(tmp_path, records, tmp_path / "store")
        try:
            _settled(again, writer)
        finally:
            assert again.stop() == 0, again.said()
    finally:
        if served.process.poll() is None:
            served.kill()
