"""Which files `python -m tensorquill send` tells the end of, and which it declares as an end not known
(`send.send_one`, `send._end_options`): held here branch by branch, after a review of Dec 5, 2026 found that only
two of them were held by a test, and that a marker whose end is not told left the line reading as a finished run.
Each case makes the real sender against an endpoint nothing listens on and reads what it was made with and what
its close was given; nothing is sent. Run on an Apple M1 Pro, Dec 2026."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow.flight")

from tensorquill import flight_sender, send  # noqa: E402
from tensorquill.sink import end_marker_path, write_end_marker, write_stop_notice  # noqa: E402

RUN = "ends"


def records(path: Path, steps: range, attempt: int | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as out:
        for step in steps:
            record = {"schema_version": 1, "run_id": RUN, "rank": 0, "step": step, "ts": 1.0, "grad_norm": 0.5}
            if attempt is not None:
                record["attempt"] = attempt
            out.write(json.dumps(record) + "\n")


def sent(monkeypatch, path: Path, newest: int | None) -> tuple[dict, dict, dict]:
    """`send_one` on `path`: the keyword arguments its sender was made with, what its close was given, and its result."""
    made: dict = {}
    closed: dict = {}

    class Recorded(flight_sender.FlightSender):
        def __init__(self, *args, **kwargs):
            made.update(kwargs)
            super().__init__(*args, **kwargs)

        def close(self, timeout=5.0, **kwargs):
            closed.update(kwargs, attempt=self.attempt)
            return super().close(0.2, **kwargs)

    monkeypatch.setattr(flight_sender, "FlightSender", Recorded)
    file = send._File(path, RUN, 0, "send")
    send._scan(file)
    result = send.send_one(file, "grpc://127.0.0.1:9", 0.2, None, newest)
    return made, closed, result


def told_nothing(made: dict, closed: dict) -> bool:
    return made.get("end_unknown") is True and "sends_end" not in made and "end" not in closed


def test_a_closed_marker_of_the_newest_attempt_is_told_with_its_attempt(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    assert write_end_marker(path, run_id=RUN, rank=0, attempt=1000)
    made, closed, result = sent(monkeypatch, path, 1000)
    assert made.get("sends_end") is True and made.get("await_attempt") is True and "end_unknown" not in made
    assert closed["end"] == {"state": "closed", "outcome": "closed"} and closed["attempt"] == 1000
    assert not any("not told" in note for note in result["notes"])


def test_a_stop_notice_of_the_newest_attempt_is_told_as_capture_stopped(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    assert write_stop_notice(path, run_id=RUN, rank=0, attempt=1000, reason="queue_full", step=4)
    made, closed, _ = sent(monkeypatch, path, 1000)
    assert made.get("sends_end") is True and "end_unknown" not in made
    assert closed["end"] == {"state": "capture_stopped", "reason": "queue_full", "step": 4}


def test_no_marker_is_an_end_not_known(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    made, closed, result = sent(monkeypatch, path, 1000)
    assert told_nothing(made, closed)
    assert result["end"]["state"] == "not_closed" and "does not look finished" in send._end_note(result["end"])


def test_a_marker_that_cannot_be_read_is_an_end_not_known(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    end_marker_path(path).write_text("{not json", encoding="utf-8")
    made, closed, result = sent(monkeypatch, path, 1000)
    assert told_nothing(made, closed)
    assert result["end"]["state"] == "unreadable" and "cannot be read" in send._end_note(result["end"])


def test_a_file_written_after_its_close_is_an_end_not_known(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    assert write_end_marker(path, run_id=RUN, rank=0, attempt=1000)
    records(path, range(5, 7), 1000)
    made, closed, result = sent(monkeypatch, path, 1000)
    assert told_nothing(made, closed)
    assert result["end"]["state"] == "written_after_close" and "after its session closed" in send._end_note(result["end"])


def test_an_earlier_attempts_marker_is_not_told_and_the_line_says_so(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    assert write_end_marker(path, run_id=RUN, rank=0, attempt=1000)
    made, closed, result = sent(monkeypatch, path, 2000)  # another file of the rank holds attempt 2000
    assert told_nothing(made, closed)
    note = [n for n in result["notes"] if "not told" in n]
    assert len(note) == 1 and "attempt 1000" in note[0] and "2000" in note[0] and "without notice" in note[0]


def test_a_closed_marker_beside_records_that_name_no_attempt_is_not_told_and_the_line_says_so(tmp_path, monkeypatch):
    """The review's case: the marker reads closed, so the line added nothing, while the file was sent with its end
    not known and the server showed the rank ended without notice. The end is still not told (the server would be
    told an attempt no record of the file names); the line now says so."""
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), None)
    assert write_end_marker(path, run_id=RUN, rank=0, attempt=1000)
    made, closed, result = sent(monkeypatch, path, None)
    assert told_nothing(made, closed)
    assert send._end_note(result["end"]) is None  # the marker itself reads as a session closed as usual
    note = [n for n in result["notes"] if "not told" in n]
    assert len(note) == 1 and "name no attempt" in note[0] and "without notice" in note[0]
