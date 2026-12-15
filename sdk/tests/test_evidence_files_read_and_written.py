"""Evidence and state files as they are written and read: strict JSON for a non-finite reading, the
compact file and the trigger's payload, a torn line in the middle of a capture, and two writers of one
file.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

import tensorquill
from tensorquill import compact, mcp_server
from tensorquill import evidence as ev
from tensorquill.identity import MalformedRecordError
from tensorquill.trigger import Trigger


def _strict_loads(text: str):
    """`json.loads` as a strict JSON reader takes it: no NaN, Infinity or -Infinity."""

    def refuse(constant: str):
        raise ValueError(f"not JSON: {constant}")

    return json.loads(text, parse_constant=refuse)


# --- 4. Evidence a strict JSON reader takes ------------------------------------------------------


def _nonfinite_records() -> list[dict]:
    """A replica fingerprint the capture wrote as "nan" and as "inf", and a NaN loss."""
    rows = [{"run_id": "r", "rank": 0, "step": s, "grad_norm": 1.0, "scalars": {"loss": 2.0}} for s in range(4)]
    rows[1]["replica_spread"] = {"w": ["nan", 0.0, 0.0], "v": ["inf", "-inf", 0.0]}
    rows[2]["scalars"] = {"loss": float("nan")}
    rows[3]["grad_norm"] = float("inf")
    return rows


def test_a_nonfinite_reading_is_written_as_the_capture_writes_it_and_read_back_whole(tmp_path):
    evidence = tensorquill.build_evidence(_nonfinite_records())
    [drift] = [i for i in evidence["incidents"] if i["kind"] == "replica_drift"]
    assert drift["parameters"]["w"]["non_finite"] is True  # the finding itself is kept
    path = ev.write_evidence(evidence, tmp_path / "r.rank0.evidence.json")
    text = path.read_text()
    written = _strict_loads(text)  # main: "not JSON: NaN"
    assert "NaN" not in text and "Infinity" not in text
    parameters = [i for i in written["incidents"] if i["kind"] == "replica_drift"][0]["parameters"]
    assert parameters["w"] == {"norm_spread": "nan", "sum_spread": 0.0, "projection_spread": 0.0, "non_finite": True}
    assert parameters["v"]["norm_spread"] == "inf" and parameters["v"]["sum_spread"] == "-inf"
    # In memory the evidence keeps its floats: only what is written changes.
    assert isinstance(drift["parameters"]["w"]["norm_spread"], float)
    # And the file read back serves every reader: the summary, MCP and the trigger.
    assert "Replicas diverged at step 1" in tensorquill.incident_summary(written)
    listed = mcp_server.list_incidents(mcp_server.Source(path), {})
    assert {"replica_drift", "non_finite"} <= {entry["kind"] for entry in listed["incidents"]}
    for entry in listed["incidents"]:
        detail = mcp_server.get_incident(mcp_server.Source(path), {"id": entry["id"]})
        mcp_server._line({"result": detail})  # the reply itself is strict JSON
    sink = tmp_path / "payload.json"
    trigger = Trigger(f"cat > '{sink}'", state_path=tmp_path / "fired.json", log=lambda _: None)
    trigger.look(written, path, rank=0)
    trigger.close(wait=10)
    assert _strict_loads(sink.read_text())["kind"] in ("replica_drift", "non_finite")
    _strict_loads((tmp_path / "fired.json").read_text())


def test_the_compact_file_and_the_triggers_payload_are_strict_too(tmp_path):
    evidence = tensorquill.build_evidence(_nonfinite_records())
    handed = compact.write_compact(evidence, tmp_path / "r.evidence.json")
    assert _strict_loads(handed.read_text())["incidents"]
    sink = tmp_path / "payload.json"
    trigger = Trigger(f"cat > '{sink}'", log=lambda _: None)
    trigger.look(evidence, ev.write_evidence(evidence, tmp_path / "r.evidence.json"), rank=0)  # the dict in memory
    trigger.close(wait=10)
    body = _strict_loads(sink.read_text())
    assert body["kind"] == "non_finite"  # the first that fires
    assert body["incident"]["step"] == 3
    drift = [i for i in evidence["incidents"] if i["kind"] == "replica_drift"][0]
    payload = trigger._payload({"id": "x", "ranks": [0], "command": {"attempts": 1}},
                               {"ranks": [0], "kind": "replica_drift", "class": "invariant", "step": 1,
                                "assessment": None, "summary": "", "incident": drift}, "command")
    assert payload["incident"]["parameters"]["v"]["sum_spread"] == "-inf"  # main: None


# --- 6. A torn line in the middle of a capture ---------------------------------------------------


def _torn_capture(path: Path) -> Path:
    """Step 0, the fragment a killed writer left (on a line of its own once the restarted writer
    appended after it), then steps 1 and 2, step 2 with a nonfinite gradient."""
    whole = [json.dumps({"run_id": "r", "rank": 0, "step": s, "grad_norm": "nan" if s == 2 else 1.0}) for s in range(3)]
    path.write_text(f'{whole[0]}\n{{"run_id": "r", "rank": 0, "st\n{whole[1]}\n{whole[2]}\n', encoding="utf-8")
    return path


def test_a_torn_line_in_the_middle_is_skipped_counted_and_said(tmp_path, monkeypatch, capsys):
    capture = _torn_capture(tmp_path / "r.rank0.jsonl")
    records, left_out = ev.read_jsonl(capture)
    assert [r["step"] for r in records] == [0, 1, 2] and left_out == 1
    evidence = tensorquill.build_evidence(capture)  # main: JSONDecodeError, no evidence
    assert [(i["kind"], i["step"]) for i in evidence["incidents"]] == [("non_finite", 2)]
    assert evidence["lines_left_out"] == 1
    assert "Lines left out: 1 line of the capture is not a whole JSON record" in tensorquill.incident_summary(evidence)

    # The command line's one read.
    out = tmp_path / "one.evidence.json"
    monkeypatch.setattr("sys.argv", ["tensorquill", str(capture), "-o", str(out)])
    ev.main()
    assert json.loads(out.read_text())["lines_left_out"] == 1 and "Lines left out" in capsys.readouterr().out

    # The watcher's tail, which skipped it without a word.
    watched = tmp_path / "watched.evidence.json"
    ev.watch(capture, watched, polls=1, interval=0.0, server_reports=False)
    written = json.loads(watched.read_text())
    assert written["lines_left_out"] == 1 and [(i["kind"], i["step"]) for i in written["incidents"]] == [("non_finite", 2)]

    # MCP already read whole lines and said how many it left out.
    listed = mcp_server.list_incidents(mcp_server.Source(capture), {})
    assert listed["source"]["lines_left_out"] == 1 and [i["kind"] for i in listed["incidents"]] == ["non_finite"]


def test_load_records_reads_past_a_line_that_is_not_a_json_object_as_read_jsonl_does(tmp_path):
    """Until Dec 2, 2026 `load_records` raised ValueError on the first such line anywhere in the file;
    its callers caught it and read the file again, and `scalar_series` and a script calling it did not."""
    whole = [json.dumps({"run_id": "r", "rank": 0, "step": s, "grad_norm": 1.0}) for s in range(5)]
    capture = tmp_path / "r.rank0.jsonl"
    capture.write_bytes("\n".join([whole[0], '{"run_id": "r", "st', whole[1], "5", whole[2], "[1, 2]", whole[3]]).encode()
                        + b"\n\xff\xfe not text\n" + whole[4].encode() + b'\n{"run_id": "r", "rank": 0, "st')
    records, left_out = ev.read_jsonl(capture)
    assert [r["step"] for r in records] == [0, 1, 2, 3, 4] and left_out == 5
    assert ev.load_records(capture, all_attempts=True) == records
    assert ev.load_records(capture) == records
    assert ev.load_records(capture, rank=1) == []
    # A whole record whose identity is not valid still refuses the file, with its line.
    capture.write_text(whole[0] + '\n{"run_id": "r", "rank": 0, "step": -1}\n', encoding="utf-8")
    with pytest.raises(MalformedRecordError, match="line 2"):
        ev.load_records(capture)


def test_a_last_line_being_written_is_counted_and_a_whole_one_without_newline_is_read(tmp_path):
    whole = json.dumps({"run_id": "r", "step": 0, "grad_norm": 1.0})
    finished = tmp_path / "finished.jsonl"
    finished.write_text(whole, encoding="utf-8")  # no newline, as a hand-made file may end
    assert ev.read_jsonl(finished) == ([json.loads(whole)], 0)
    live = tmp_path / "live.jsonl"
    live.write_text(whole + '\n{"run_id": "r", "st', encoding="utf-8")
    assert ev.read_jsonl(live) == ([json.loads(whole)], 1)
    assert tensorquill.build_evidence(live)["lines_left_out"] == 1


# --- 7. Three small ones -------------------------------------------------------------------------


def _held_at_the_rename(monkeypatch, writers: int = 2) -> None:
    """Every writer waits for the others just before its rename, as two watchers can."""
    barrier, real = threading.Barrier(writers), os.replace

    def replace(source, destination):
        barrier.wait(timeout=10)
        return real(source, destination)

    monkeypatch.setattr(os, "replace", replace)


def _together(*calls) -> list[BaseException]:
    failed: list[BaseException] = []

    def run(call):
        try:
            call()
        except BaseException as error:  # noqa: BLE001 - the test counts every failure
            failed.append(error)

    threads = [threading.Thread(target=run, args=(call,)) for call in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    return failed


def test_two_writers_of_one_evidence_file_do_not_take_each_others_temporary_file(tmp_path, monkeypatch):
    out = tmp_path / "run.evidence.json"
    _held_at_the_rename(monkeypatch)
    failed = _together(lambda: ev.write_evidence({"incidents": [], "n": 1}, out),
                       lambda: ev.write_evidence({"incidents": [], "n": 2}, out))
    assert failed == []  # main: FileNotFoundError from the second rename of `<path>.tmp`
    assert json.loads(out.read_text())["n"] in (1, 2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.evidence.json"]  # no temporary file left
    assert (out.stat().st_mode & 0o777) == (0o666 & ~_umask())  # the usual mode, not a private one


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def test_two_triggers_saving_one_state_file_do_not_fail(tmp_path, monkeypatch):
    out = tmp_path / "run.evidence.json"
    triggers = [Trigger("true", state_path=tmp_path / "fired.json", log=lambda _: None) for _ in range(2)]
    for trigger in triggers:
        trigger._evidence_path = out
    logs: list[str] = []
    for trigger in triggers:
        trigger._log = logs.append
        trigger._deliveries = [{"id": f"r/rank0/x/{id(trigger)}", "kind": "x", "step": 0, "ranks": [0]}]
    _held_at_the_rename(monkeypatch)
    failed = _together(*(trigger._save for trigger in triggers))
    assert failed == [] and not [line for line in logs if "could not be written" in line]  # main: logged a failed save
    assert json.loads((tmp_path / "fired.json").read_text())["version"] == 1


# --- -o never names a records file (AUDIT.md A-1, Dec 6, 2026) -------------------------------------


def test_o_naming_a_records_file_is_refused_and_the_records_are_left_alone(tmp_path, monkeypatch, capsys):
    """Until Dec 6, 2026 `-o` over the records file it read replaced the 50 lines with the evidence:
    the file that is the source of truth, which a live capture goes on appending to."""
    capture = tmp_path / "g.rank0.jsonl"
    capture.write_text("".join(json.dumps({"run_id": "g", "rank": 0, "step": s, "grad_norm": 1.0}) + "\n"
                               for s in range(50)), encoding="utf-8")
    before = capture.read_bytes()
    other = tmp_path / "h.rank0.jsonl"
    for out in (capture, other, tmp_path / "h.rank0.jsonl.gz"):
        monkeypatch.setattr("sys.argv", ["tensorquill", str(capture), "-o", str(out)])
        with pytest.raises(SystemExit) as stopped:
            ev.main()
        assert stopped.value.code == 2 and "records file" in capsys.readouterr().err
    assert capture.read_bytes() == before and not other.exists()



def test_a_run_id_that_names_another_folder_is_not_the_default_output_path(tmp_path):
    """A run ID read from a part became the default output path whole until Dec 6, 2026: "../../escaped" gave
    ../../escaped.evidence.json (AUDIT.md B-17). Such an ID gives the folder's own name."""
    folder = tmp_path / "store" / "runs" / "r" / "rank=0"
    folder.mkdir(parents=True)
    for run_id in ("../../escaped", "a/b", "..", "/abs"):
        assert ev.default_evidence_path(folder, [{"run_id": run_id}]) == Path("rank=0.evidence.json"), run_id
    assert ev.default_evidence_path(folder, [{"run_id": "run-1"}]) == Path("run-1.evidence.json")



def test_o_beside_a_records_file_not_written_yet_is_watched(tmp_path, monkeypatch):
    """The check that -o is not the input asks only of an input that is there: --watch on a records file a job has not
    written yet, with -o naming an evidence file already there, is watched as before."""
    out = tmp_path / "run.evidence.json"
    out.write_text("{}", encoding="utf-8")
    from tensorquill import evidence_watch

    watched = []
    monkeypatch.setattr(evidence_watch, "watch", lambda source, output, **options: watched.append((source, output)))
    monkeypatch.setattr("sys.argv", ["tensorquill", str(tmp_path / "run.rank0.jsonl"), "--watch", "-o", str(out)])
    ev.main()
    assert watched == [(tmp_path / "run.rank0.jsonl", out)]
