"""A later line whose identity is not valid, under `--watch`: the evidence says nothing from it on is judged.

A single look (`python -m tensorquill <file>`, `build_evidence`) refuses an input that holds a record whose
`schema_version`, `rank`, `attempt` or `step` is not valid (`MalformedRecordError`): it ends with status 2 and
one line, and writes no evidence file. The watcher refused the same way at the look that met such a line, so the
evidence file its earlier looks wrote was left as it was, and read healthy, with every kind checked, over a line
that could not be read.

Since Dec 4, 2026 the watcher that has written an evidence file replaces it, at the look that meets such a line,
with the evidence of the records before that line, whose `not_checked` holds a `records` entry with the refusal's
own words, every kind judged from a rank's records `unavailable`, and the run `degraded`; then it ends as a single
look does, with the same error (the command: status 2 and the same one line). A first look that meets the line
writes nothing, as a single look.
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence as ev
from tensorquill import evidence_all_ranks, evidence_records, evidence_status
from tensorquill.identity import MalformedRecordError

SRC = Path(__file__).parents[1] / "src"
RECORD_KINDS = [kind for kind in ev.INCIDENT_CLASSES if kind in ev.KIND_INPUTS]


def _record(step) -> dict:
    return {"schema_version": 1, "run_id": "m", "rank": 0, "attempt": 1, "step": step, "ts": float(step) if
            isinstance(step, int) else 0.0, "grad_norm": 0.9 + (step * 37 % 21) / 100 if isinstance(step, int) else 1.0}


def _lines(records) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in records).encode()


BEFORE = [_record(step) for step in range(30)]
APPENDED = [_record(step) for step in range(30, 33)] + [_record("x")] + [_record(step) for step in range(34, 37)]
BAD_LINE = 34  # the line of the record whose step is "x"


def _append(path: Path, data: bytes) -> None:
    if path.suffix == ".gz":
        with gzip.open(path, "ab") as file:  # a member of its own, as the sink's gzip form writes
            file.write(data)
    else:
        with path.open("ab") as file:
            file.write(data)


def _watch(path: Path, out: Path) -> tuple[list[dict], BaseException | None]:
    """The watcher over `path`, its 30 records, with `APPENDED` written after its first look's write."""
    path.write_bytes(b"")
    _append(path, _lines(BEFORE))
    seen: list[dict] = []

    def grow(evidence, written):
        seen.append(json.loads(Path(written).read_text()))
        if len(seen) == 1:
            _append(path, _lines(APPENDED))

    try:
        ev.watch(path, out, interval=0.0, polls=4, on_update=grow)
    except MalformedRecordError as error:
        return seen, error
    return seen, None


def _single_look_error(path: Path) -> str:
    with pytest.raises(MalformedRecordError) as raised:
        tensorquill.build_evidence(path)
    return str(raised.value)


def _reads_not_checked_from_the_line(evidence: dict, said: str) -> None:
    (entry,) = [item for item in evidence["not_checked"] if item["check"] == "records"]
    assert entry == {"check": "records", "kinds": RECORD_KINDS, "reason": f"{said}; nothing from that record on is judged"}
    assert f"line {BAD_LINE}:" in entry["reason"], entry
    for kind in RECORD_KINDS:
        check = evidence["kind_checks"][kind]
        assert (check["value"], check["check"], check["reason"]) == ("unavailable", "records", entry["reason"]), kind
    assert evidence["run_state"]["state"] == "degraded", evidence["run_state"]
    assert "not_checked" in [reason["code"] for reason in evidence["run_state"]["reasons"]]
    # The records before the line are judged, and none after it.
    assert evidence["kind_checks"]["repeated_steps"]["records"] == len(BEFORE) + 3


@pytest.mark.parametrize("name", ["m.rank0.jsonl", "m.rank0.jsonl.gz"])
def test_a_later_look_that_meets_the_line_writes_not_checked_and_ends_as_a_single_look(tmp_path, name):
    path = tmp_path / name
    seen, error = _watch(path, tmp_path / "out.json")
    assert error is not None, "the watcher went on past a record it could not read"
    assert len(seen) == 2, [e["run_state"] for e in seen]
    assert seen[0]["run_state"]["state"] == "healthy" and "not_checked" not in seen[0]
    left = json.loads((tmp_path / "out.json").read_text())
    assert left == seen[1]
    said = _single_look_error(path)
    assert str(error) == said  # the same refusal a single look of the whole file gives
    _reads_not_checked_from_the_line(left, said)


def _parts(folder: Path, monkeypatch) -> None:
    """A store's rank folder whose parts are read from JSON lines (`_read_part` replaced), so that no Parquet reader
    is needed; each part's rows are checked as a store's are (`_checked_part`)."""
    for module in (ev, evidence_records, evidence_status, evidence_all_ranks):
        monkeypatch.setattr(module, "_read_part", lambda part: [json.loads(line) for line in part.read_text().splitlines()])


def _part(folder: Path, first: int, records: list[dict]) -> None:
    (folder / f"part-{first:08d}-{first + len(records) - 1:08d}.parquet").write_bytes(_lines(records))


def test_a_store_part_that_holds_a_bad_row_ends_the_parts_read_there(tmp_path, monkeypatch):
    """The parts before the bad one are judged, and none after it: the watcher never steps past a part it could not
    read. Its evidence says nothing from that row on is judged, and it ends with the same refusal."""
    _parts(tmp_path, monkeypatch)
    folder = tmp_path / "runs" / "m" / "rank=0" / "attempt=1"
    folder.mkdir(parents=True)
    _part(folder, 0, BEFORE[:10])
    _part(folder, 10, BEFORE[10:20])
    seen: list[dict] = []

    def grow(evidence, written):
        seen.append(json.loads(Path(written).read_text()))
        if len(seen) == 1:
            _part(folder, 20, [_record(20), _record("x")])
            _part(folder, 30, [_record(step) for step in range(30, 40)])

    with pytest.raises(MalformedRecordError) as raised:
        ev.watch(folder.parent, tmp_path / "out.json", interval=0.0, polls=4, on_update=grow, server_reports=False)
    assert raised.value.field == "step" and "part-00000020-00000021.parquet" in str(raised.value), str(raised.value)
    assert len(seen) == 2
    (entry,) = [item for item in seen[1]["not_checked"] if item["check"] == "records"]
    assert entry["reason"] == f"{raised.value}; nothing from that record on is judged"
    assert seen[1]["run_state"]["state"] == "degraded"
    # The two whole parts before it are judged: the part with the bad row, and every part after it, are not.
    assert seen[1]["kind_checks"]["repeated_steps"]["records"] == 20


def test_a_first_look_that_meets_the_line_writes_nothing_as_a_single_look(tmp_path):
    path = tmp_path / "m.rank0.jsonl"
    path.write_bytes(_lines(BEFORE + APPENDED))
    out = tmp_path / "out.json"
    with pytest.raises(MalformedRecordError) as raised:
        ev.watch(path, out, interval=0.0, polls=2)
    assert str(raised.value) == _single_look_error(path)
    assert not out.exists()


def test_the_command_writes_not_checked_and_ends_with_the_single_look_s_status_and_line(tmp_path):
    path = tmp_path / "m.rank0.jsonl"
    out = tmp_path / "watched.json"
    path.write_bytes(_lines(BEFORE))
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    job = subprocess.Popen([sys.executable, "-m", "tensorquill", str(path), "--watch", "--interval", "0.05", "-o", str(out)],
                           cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert job.stdout is not None
        for line in job.stdout:
            if line.startswith("updated "):
                _append(path, _lines(APPENDED))
                break
        status = job.wait(60)
        said = job.stderr.read() if job.stderr is not None else ""
    finally:
        if job.poll() is None:
            job.kill()
            job.wait()
        for stream in (job.stdout, job.stderr):
            if stream is not None:
                stream.close()
    once = subprocess.run([sys.executable, "-m", "tensorquill", str(path), "-o", str(tmp_path / "once.json")],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    # The command's own lines: an interpreter without NumPy has torch say so on stderr first.
    ours = [[line for line in text.splitlines() if line.startswith("tensorquill:")] for text in (said, once.stderr)]
    assert "Traceback" not in said and "Traceback" not in once.stderr
    assert (status, ours[0]) == (once.returncode, ours[1]) == (2, [f"tensorquill: error: {_single_look_error(path)}"])
    assert not (tmp_path / "once.json").exists()
    _reads_not_checked_from_the_line(json.loads(out.read_text()), _single_look_error(path))
