"""Lane Y2's tests (Nov 20, 2026), L15, the evidence half: `read_server_report` refuses the
thresholds the detectors refuse, and evidence built from a server's report carries the report's
`head_trends`.

The reports of the last two tests are the judge's: records streamed to a server started through
`python -m tensorquill serve`, whose judge writes each rank's `incidents.json`. Those two need
`pyarrow` and the server binary (`TENSORQUILL_SERVER_BIN`, or one built in `server/target`) and are
skipped without them.
"""

from __future__ import annotations

import json
import math

import pytest

import tensorquill
from tensorquill import evidence as ev

try:
    import pyarrow  # noqa: F401

    from test_flight_e2e import BINARY
except ImportError:  # pragma: no cover - the `flight` extra is not installed
    BINARY = None

needs_server = pytest.mark.skipif(BINARY is None, reason="pyarrow or tensorquill-server is not here")


# --- L15: a server report's thresholds and head trends ---------------------------------------

@pytest.mark.parametrize("bad", [
    {"overload_threshold": -0.1}, {"drift_tolerance": math.nan}, {"starve_ratio": math.inf},
    {"starve_window": 0}, {"update_window": 2.5}, {"top_k": 0}, {"top_k": True}, {"starve_window": True},
    {"top_k": {"router": 0}}, {"overload_threshold": "0.5"},
])
def test_l15_read_server_report_refuses_the_thresholds_the_detectors_refuse(tmp_path, bad):
    folder = tmp_path / "store" / "runs" / "r" / "rank=0"
    with pytest.raises(ValueError, match="the detectors refuse these thresholds") as error:
        ev.read_server_report(folder, **bad)
    # The words build_evidence uses for the same value.
    with pytest.raises(ValueError) as same:
        tensorquill.build_evidence([], **bad)
    assert str(error.value) == str(same.value)


def test_l15_read_server_report_takes_none_as_not_given(tmp_path):
    folder = tmp_path / "store" / "runs" / "r" / "rank=0"
    assert ev.read_server_report(folder)["state"] == "nothing_stored"
    given = dict.fromkeys(ev.THRESHOLD_NAMES)
    assert ev.read_server_report(folder, **given)["state"] == "nothing_stored"
    assert ev.read_server_report(folder, starve_window=10, top_k={"router": 2})["state"] == "nothing_stored"


HEAD = {"module": "lm_head", "positions": 8, "nonfinite_positions": 0, "vocab": 32, "calls": 1,
        "input_dtype": "float32", "weight_dtype": "float32"}


def _probed_run(run: str) -> list[dict]:
    """Two attempts of one rank: attempt 2 resumes at step 30, so attempt 1's probes from there
    on were rolled back. Among the probes: one that did not read the head, one that failed, one
    whose numbers include a bool and a whole number, and two that counted overflowing positions."""
    def row(step: int, attempt: int, probe: dict | None = None) -> dict:
        out = {"schema_version": 1, "run_id": run, "rank": 0, "attempt": attempt, "step": step,
               "ts": float(step), "grad_norm": 1.0}
        return {**out, "probe": probe} if probe is not None else out

    def head(step: int, **more) -> dict:
        return {"head": {**HEAD, "norm": 4.0 + step / 10, "mean": 0.1 - step / 1000, "log_z": 3.0,
                         "gap": 0.01 * (1 + step % 3), "gap_relative": 0.002, **more}}

    probes = {
        0: head(0),
        5: head(5, overflow_positions=2),
        10: {"head": {**HEAD, "positions": 0, "not_read": "no position had finite FP32 logits",
                      "overflow_positions": 3}},
        15: {"error": "the probe raised"},
        20: head(20, gap=True, log_z=7),
        35: head(35, module="model.lm_head"),  # rolled back by attempt 2
    }
    first = [row(step, 1, probes.get(step)) for step in range(40)]
    later = {30: head(30, norm=9.0), 45: head(45, overflow_positions=1)}
    second = [row(step, 2, later.get(step)) for step in range(30, 50)]
    return first + second


@needs_server
def test_l15_evidence_from_a_servers_report_carries_head_trends(tmp_path):
    from test_streamed_record_sets import FAST, Stream

    run = "y2-heads"
    records = _probed_run(run)
    python = tensorquill.build_evidence(records)["head_trends"]
    assert python["probes"] == 6 and python["read"] == 5 and python["module"] == "lm_head"
    assert python["overflow_positions"]["positions"] == 6 and python["latest_step"] == 45
    stream = Stream(tmp_path, *FAST, run=run)
    try:
        stream.send([r for r in records if r["attempt"] == 1])
        document = stream.send([r for r in records if r["attempt"] == 2])
    finally:
        assert stream.server.terminate() == 0
    assert document["head_trends"] == python
    folder = stream.incidents_file.parent
    assert ev.read_server_report(folder)["state"] == "current"
    out = ev.watch(folder, tmp_path / "live.json", interval=0.0, polls=1)
    evidence = json.loads(out.read_text())
    assert evidence["detection"]["source"] == "server"
    assert evidence["head_trends"] == python
    # The same as the evidence the server's store gives when its records are judged here.
    assert tensorquill.build_evidence(folder)["head_trends"] == python


@needs_server
def test_l15_a_report_with_no_probe_head_gives_no_head_trends(tmp_path):
    from test_streamed_record_sets import FAST, Stream

    run = "y2-no-heads"
    records = [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": s, "ts": float(s),
                "grad_norm": 1.0} for s in range(10)]
    stream = Stream(tmp_path, *FAST, run=run)
    try:
        document = stream.send(records)
    finally:
        assert stream.server.terminate() == 0
    assert document["head_trends"] is None
    out = ev.watch(stream.incidents_file.parent, tmp_path / "live.json", interval=0.0, polls=1)
    evidence = json.loads(out.read_text())
    assert evidence["detection"]["source"] == "server" and "head_trends" not in evidence
    assert "head_trends" not in tensorquill.build_evidence(records)


# --- True and false are not whole numbers in a report -------------------------------------------


def _report_folder(tmp_path, *, attempt=1, top_k=1):
    """A rank folder of a store holding one part (named, never read here) and a report current through it."""
    from tensorquill.judge import report_from_evidence

    folder = tmp_path / "store" / "runs" / "r" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1" / "part-00000000-00000040.parquet").write_bytes(b"not read by these tests")
    records = [{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "loss": 1.0}
               for step in range(41)]
    report = report_from_evidence(ev.build_evidence(records), attempt=1, last_step=40, steps=41)
    report["attempt"] = attempt
    report["thresholds"]["top_k"] = top_k
    (folder / "incidents.json").write_text(json.dumps(report), encoding="utf-8")
    return folder


def test_a_report_whose_attempt_or_top_k_is_true_is_not_read_as_1(tmp_path):
    """A report's attempt of true is not attempt 1: the report is unusable. A report that applied a top_k of true
    did not apply a top_k of 1: the judge's first look judges such a rank again, where it leaves alone one whose
    report applied 1."""
    from tensorquill.judge import Judge

    assert ev.read_server_report(_report_folder(tmp_path / "a"))["state"] == "current"
    assert ev.read_server_report(_report_folder(tmp_path / "b", attempt=True))["state"] == "unusable"
    assert ev.read_server_report(_report_folder(tmp_path / "c"), top_k=1)["state"] == "current"
    assert ev.read_server_report(_report_folder(tmp_path / "d", top_k=True), top_k=1)["state"] == "other_thresholds"
    assert not ev._same_threshold({"router": 1}, {"router": True})

    def first_look(folder, top_k):
        judge = Judge(folder.parents[2], "127.0.0.1:1", "token", thresholds={"top_k": top_k}, log=lambda line: None)
        judge._rank("r", 0, folder)
        return judge.ranks[("r", 0)].skipped

    assert first_look(_report_folder(tmp_path / "e"), 1) == {"attempt=1/part-00000000-00000040.parquet"}
    assert first_look(_report_folder(tmp_path / "f", top_k=True), 1) is None



@pytest.mark.parametrize("key, value", [("checked", 5), ("checked", True), ("thresholds", [1]), ("thresholds", "x")])
def test_a_report_whose_checked_or_thresholds_has_another_type_is_unusable(tmp_path, key, value):
    """A wrong-typed `checked` or `thresholds` raised TypeError or AttributeError out of the reader, which promises
    `unusable` for a report it cannot read, until Dec 6, 2026 (AUDIT.md B-12)."""
    folder = _report_folder(tmp_path)
    report = json.loads((folder / "incidents.json").read_text(encoding="utf-8"))
    report[key] = value
    (folder / "incidents.json").write_text(json.dumps(report), encoding="utf-8")
    assert ev.read_server_report(folder)["state"] == "unusable"



# --- Reports with incidents this version cannot read whole (AUDIT.md B-17, Dec 6, 2026) ----------


@pytest.mark.parametrize("incidents", [[{"kind": "grad_spike", "step": 3}], [{"step": 3}]], ids=["no-parameters", "no-kind"])
def test_an_incident_lacking_a_key_is_listed_and_ends_no_reader(tmp_path, incidents):
    """A stored incident lacking a key its sentence reads ended the watcher and the summaries with KeyError until
    Dec 6, 2026; it is listed with the plain line, as `judge.incident_sentence` already gave it."""
    folder = _report_folder(tmp_path)
    report = json.loads((folder / "incidents.json").read_text(encoding="utf-8"))
    report["incidents"] = incidents
    (folder / "incidents.json").write_text(json.dumps(report), encoding="utf-8")
    (folder.parent / "watchdog.json").write_text(json.dumps({  # a run incident lacking its ranks
        "schema_version": 1, "run_id": "r", "summary": "stalled", "missing_ranks": [],
        "ranks": [{"rank": 0, "attempt": 1, "state": "stalled", "last_step": 40}], "incidents": [{"kind": "job_stalled"}]}))
    one = ev.watch(folder, tmp_path / "one.json", polls=1, interval=0.0)
    assert ev.incident_summary(json.loads(one.read_text()))
    every = ev.watch(folder.parent, tmp_path / "all.json", polls=1, interval=0.0, rank=ev.ALL_RANKS)
    assert ev.incident_summary(json.loads(every.read_text()))
    if "kind" in incidents[0]:
        assert "Incident at step 3: grad_spike" in ev.incident_summary(json.loads(one.read_text()))


@pytest.mark.parametrize("odd", ["x", 5, None], ids=["text", "number", "null"])
def test_an_element_of_a_reports_incidents_that_is_not_an_object_is_passed_over(tmp_path, odd):
    """The single-rank watcher raised on it (ValueError, TypeError) until Dec 6, 2026, where the all-ranks view
    passed it over; now both do."""
    folder = _report_folder(tmp_path)
    report = json.loads((folder / "incidents.json").read_text(encoding="utf-8"))
    report["incidents"] = [*report["incidents"], odd]
    (folder / "incidents.json").write_text(json.dumps(report), encoding="utf-8")
    written = json.loads(ev.watch(folder, tmp_path / "one.json", polls=1, interval=0.0).read_text())
    assert all(isinstance(incident, dict) for incident in written["incidents"])
