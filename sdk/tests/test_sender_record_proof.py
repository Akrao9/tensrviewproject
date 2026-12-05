"""The sender's side of the upload proof (the wave-1 contract of Dec 4, 2026, points 1 to 4 and 7), held against
the in-process stand-in `flight_fake_server.ProofServer`: the five columns and the batch metadata on the wire (version
3, `source_id`, `skipped`), batches that tile their byte range for plain and gzip files with blank, torn and cut
lines, the acknowledgement's `verdicts` counted, kept in the offset file across a restart, said once and turning
`close()` and `send_file` False, an answer without verdicts, a resumed sender, a server too old for the proof,
and the read-back of a stored part that holds the new columns. Added by lane P of wave 1; no server binary is
needed except by the one test of the real base binary's refusal, which skips without it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("pyarrow.flight")
pq = pytest.importorskip("pyarrow.parquet")

import conftest  # noqa: E402
from flight_fake_server import ProofServer, tiling_problem  # noqa: E402
from tensorquill import flight, sink  # noqa: E402

RUN = "r"
BIG = 1 << 30


def step(n: int, value: float = 0.5) -> bytes:
    return b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":%r}\n' % (n, value)


def _sender(path: Path, endpoint: str, **more) -> flight.FlightSender:
    options = dict(batch_seconds=0.05, poll_seconds=0.02, backoff_base=0.01, backoff_cap=0.05, keepalive_seconds=0)
    options.update(more)
    return flight.FlightSender(path, endpoint, RUN, 0, **options)


class _Serving:
    def __init__(self, server: ProofServer) -> None:
        self.server = server
        self.thread = threading.Thread(target=server.serve, daemon=True)

    def __enter__(self) -> ProofServer:
        self.thread.start()
        return self.server

    def __exit__(self, *_) -> None:
        self.server.shutdown()
        self.thread.join(10)


def _data_batches(server: ProofServer) -> list[tuple[dict, list[dict]]]:
    return [(m, r) for m, r in server.batches if "start_byte_offset" in m]


def _check_wire(server: ProofServer, path: Path, data: bytes) -> list[tuple[dict, list[dict]]]:
    """Every data batch is version 3, names the file's source, tiles its range, and the batches cover the whole
    file from byte 0 with no hole; every row's hash is the one of its line."""
    batches = _data_batches(server)
    assert batches and server.problems == []
    assert all(schema == flight.sent_schema() for schema in server.schemas)
    at = 0
    for metadata, rows in batches:
        assert metadata["schema_version"] == 3
        assert metadata["source_id"] == flight.source_id_of(path)
        assert isinstance(metadata["skipped"], list)
        assert tiling_problem(metadata, rows) is None
        assert metadata["start_byte_offset"] == at
        at = metadata["end_byte_offset"]
    assert at == len(data)
    return batches


# --- the columns and the metadata ---------------------------------------------------------------------------------


def test_the_schema_sent_is_the_stored_one_and_five_columns(tmp_path):
    schema = flight.sent_schema()
    base = flight.flight_schema()
    assert schema.names[:len(base.names)] == base.names
    assert [(f.name, f.type, f.nullable) for f in schema][len(base.names):] == [
        ("record_sha256", pa.binary(32), True), ("source_start", pa.int64(), True), ("source_end", pa.int64(), True),
        ("source_line", pa.int32(), True), ("source_lines", pa.int32(), True)]
    assert flight.SCHEMA_VERSION == 3 and flight.ROW_VERSION == 2
    assert flight.VERDICTS == ("stored", "replayed", "conflict", "gap", "late", "unproven")
    assert flight.NOT_PROVEN == ("conflict", "gap", "late", "unproven")


def test_a_plain_file_with_blank_torn_and_other_lines_reaches_the_server_with_its_proof(tmp_path):
    lines = [step(0), b"\n", step(1), b'{"run_id":"r","rank":0,"att\n', step(2),
             b'{"run_id":"other","rank":0,"attempt":1,"step":1}\n', b"[1, 2]\n", step(3)]
    data = b"".join(lines)
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(data)
    with _Serving(ProofServer()) as server:
        sender = _sender(path, server.endpoint, batch_steps=3)
        assert sender.close(timeout=20) is True
    batches = _check_wire(server, path, data)
    assert len(batches) == 3
    rows = [row for _, batch in batches for row in batch]
    assert [r["step"] for r in rows] == [0, 1, 2, 3]
    at, places = 0, []
    for line in lines:
        places.append((at, at + len(line), hashlib.sha256(line[:-1]).digest()))
        at += len(line)
    wanted = [places[i] for i in (0, 2, 4, 7)]
    assert [(r["source_start"], r["source_end"], r["record_sha256"]) for r in rows] == wanted
    assert all((r["source_line"], r["source_lines"]) == (0, 1) for r in rows)
    skipped = [entry for metadata, _ in batches for entry in metadata["skipped"]]
    assert skipped == [list(places[i][:2]) for i in (1, 3, 5, 6)]
    assert flight.source_id_of(path) == hashlib.sha256(step(0)).hexdigest()
    assert json.loads(flight.offset_path(path).read_text())["source_id"] == flight.source_id_of(path)
    assert sender.verdicts["stored"] == 4


def test_a_gzip_file_with_a_cut_member_and_an_empty_one_tiles_and_names_the_cut_member_whole(tmp_path):
    first = sink.gzip_member(step(0) + step(1))
    cut = sink.gzip_member(step(2))[:30]
    empty = sink.gzip_member(b"")
    last = sink.gzip_member(step(3) + b"\n" + step(4))
    data = first + cut + empty + last
    path = tmp_path / "r.rank0.jsonl.gz"
    path.write_bytes(data)
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint, batch_steps=1).close(timeout=20) is True
    batches = _check_wire(server, path, data)
    rows = [row for _, batch in batches for row in batch]
    a, b, c = len(first), len(first) + len(cut), len(first) + len(cut) + len(empty)
    assert [(r["step"], r["source_start"], r["source_end"], r["source_line"], r["source_lines"]) for r in rows] == [
        (0, 0, a, 0, 2), (1, 0, a, 1, 2), (3, c, len(data), 0, 3), (4, c, len(data), 2, 3)]
    assert [r["record_sha256"] for r in rows] == [hashlib.sha256(s(n)[:-1]).digest() for s, n in
                                                  ((step, 0), (step, 1), (step, 3), (step, 4))]
    skipped = [entry for metadata, _ in batches for entry in metadata["skipped"]]
    assert skipped == [[a, b], [b, c], [c, len(data), 1]]
    assert flight.source_id_of(path) == hashlib.sha256(first).hexdigest()


def test_lines_the_sender_leaves_out_for_a_key_are_named_as_skipped():
    """A line of the run that the sender's own check leaves out (a negative step, a step past Int64) is a unit not
    sent: it is in `skipped`, so the batch still tiles."""
    lines = [step(0), b'{"run_id":"r","rank":0,"attempt":1,"step":-1}', step(1),
             b'{"run_id":"r","rank":0,"attempt":1,"step":%d}' % 2**70, step(2)]
    units, at = [], 100
    for line in lines:
        text = line.rstrip(b"\n")
        units.append(flight.Unit(at, at + len(text) + 1, [text]))
        at += len(text) + 1
    proof = flight.prove_batch(units, RUN)
    assert proof.unstorable == 2
    rows = proof.batch.to_pylist()
    assert [r["step"] for r in rows] == [0, 1, 2]
    assert proof.skipped_units == [[units[1].start, units[1].end], [units[3].start, units[3].end]]
    assert tiling_problem({"start_byte_offset": 100, "end_byte_offset": at, "skipped": proof.skipped_units},
                          rows) is None


# The cases read with the reader's own bound on a member's text (`sink.MEMBER_MOST_BYTES`): the sender reads with no
# other, so a case made with a smaller one (`over_the_bound`) is not the sender's to read.
GZ_CASES = json.loads((Path(__file__).parent / "fixtures" / "gz_members" / "cases.json").read_text(encoding="utf-8"))
GZ_CASES["cases"] = [case for case in GZ_CASES["cases"] if case["most"] == sink.MEMBER_MOST_BYTES]


@pytest.mark.parametrize("case", GZ_CASES["cases"], ids=lambda case: case["name"])
@pytest.mark.parametrize("most_lines", [1, 3, BIG])
def test_every_gzip_members_case_is_sent_in_batches_that_tile(tmp_path, case, most_lines):
    path = tmp_path / "r.rank0.jsonl.gz"
    path.write_bytes(base64.b64decode(case["bytes"]))
    want_end, want_text = case["live"]["end"], base64.b64decode(case["live"]["text"])
    at, text = 0, b""
    while at < want_end:
        units, end, raw = flight.read_units(path, at, most_lines, BIG)
        assert end > at and len(raw) == end - at
        proof = flight.prove_batch(units, RUN)
        metadata = {"start_byte_offset": at, "end_byte_offset": end, "skipped": proof.skipped_units}
        assert tiling_problem(metadata, proof.batch.to_pylist()) is None, (case["name"], at)
        text += b"".join(line + b"\n" for unit in units for line in unit.lines)
        at = end
    assert at == want_end and text == want_text


# --- verdicts -----------------------------------------------------------------------------------------------------


def _said(err: str, kind: str) -> list[str]:
    return [line for line in err.splitlines() if line.startswith("tensorquill:") and f"({kind})" in line]


@pytest.mark.parametrize("kind", ("conflict", "gap", "late", "unproven"))
def test_a_verdict_that_is_not_stored_or_replayed_is_counted_kept_said_once_and_closes_false(tmp_path, capfd, kind):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(n) for n in range(4)))
    with _Serving(ProofServer()) as server:
        server.extra_verdicts = lambda metadata, rows: {kind: len(rows)}
        sender = _sender(path, server.endpoint, batch_steps=2)
        assert sender.close(timeout=20) is False
        assert len(_data_batches(server)) == 2
        assert sender.verdicts[kind] == 4 and sender.verdicts["stored"] == 4
        assert sender.verdicts_in_file == {kind: 4}
        assert sender.acked_offset == path.stat().st_size  # the offset moves as before
        saved = json.loads(flight.offset_path(path).read_text())
        assert saved["verdicts"] == {kind: 4} and saved["offset"] == path.stat().st_size
        err = capfd.readouterr().err
        assert len(_said(err, kind)) == 1, err
        # A later sender of the same file starts from the count kept, and says it once at its close.
        again = _sender(path, server.endpoint)
        assert again.close(timeout=20) is False
        assert again.verdicts_in_file == {kind: 4}
        err = capfd.readouterr().err
        assert len([line for line in err.splitlines() if "earlier send" in line and kind in line]) == 1, err
        assert flight.send_file(path, server.endpoint, RUN, 0, timeout=20) is False


def test_a_changed_line_sent_again_from_byte_0_is_a_conflict(tmp_path, capfd):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(n) for n in range(5)))
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint).close(timeout=20) is True
        flight.offset_path(path).unlink()
        path.write_bytes(b"".join(step(n, 0.25 if n == 2 else 0.5) for n in range(5)))
        sender = _sender(path, server.endpoint)
        assert sender.close(timeout=20) is False
    assert (sender.verdicts["replayed"], sender.verdicts["conflict"]) == (4, 1)
    assert sender.verdicts_in_file == {"conflict": 1}
    assert len(_said(capfd.readouterr().err, "conflict")) == 1


def test_an_answer_without_verdicts_changes_nothing(tmp_path, capfd):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(n) for n in range(4)))
    with _Serving(ProofServer(with_verdicts=False)) as server:
        sender = _sender(path, server.endpoint, batch_steps=2)
        assert sender.close(timeout=20) is True
    assert sender.verdicts == dict.fromkeys(flight.VERDICTS, 0) and sender.verdicts_in_file == {}
    assert sender.last_ledger is None
    assert "verdicts" not in json.loads(flight.offset_path(path).read_text())
    assert "tensorquill:" not in capfd.readouterr().err


def test_verdicts_that_cannot_be_read_are_passed_over(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0))
    with _Serving(ProofServer()) as server:
        server.extra_verdicts = lambda metadata, rows: {"conflict": True, "gap": -3, "late": "x", "nothing": 5}
        sender = _sender(path, server.endpoint)
        assert sender.close(timeout=20) is True
    assert sender.verdicts_in_file == {} and sender.last_ledger == 1


# --- a resumed sender ---------------------------------------------------------------------------------------------


def test_a_resumed_sender_starts_at_its_offset_with_the_same_source_id(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(n) for n in range(3)))
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint).close(timeout=20) is True
        saved = json.loads(flight.offset_path(path).read_text())
        assert saved["source_id"] == hashlib.sha256(step(0)).hexdigest()
        with path.open("ab") as file:
            file.write(step(3) + step(4))
        assert _sender(path, server.endpoint).close(timeout=20) is True
        batches = _data_batches(server)
    assert server.questions == 1  # the second stream asked for the store first, as before
    assert batches[-1][0]["start_byte_offset"] == saved["offset"]
    assert {m["source_id"] for m, _ in batches} == {saved["source_id"]}
    assert server.problems == []


def test_a_first_line_longer_than_the_head_window_is_named_from_the_offset_file(tmp_path):
    """The source ID of a file whose first unit is past the identity window (64 KiB) comes from the offset file;
    one the window holds is worked out from the window, so the two always agree."""
    first = b'{"run_id":"r","rank":0,"attempt":1,"step":0,"pad":"' + b"x" * (flight.HEAD_BYTES + 10) + b'"}\n'
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(first + step(1))
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint).close(timeout=20) is True
        with path.open("ab") as file:
            file.write(step(2))
        assert _sender(path, server.endpoint).close(timeout=20) is True
    assert {m["source_id"] for m, _ in _data_batches(server)} == {hashlib.sha256(first).hexdigest()}


# --- a server too old for the proof -------------------------------------------------------------------------------


def test_a_server_that_reads_versions_1_and_2_is_refused_in_one_line_and_never_sent_an_older_version(tmp_path, capfd):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(n) for n in range(3)))
    with _Serving(ProofServer(reads=(1, 2))) as server:
        sender = _sender(path, server.endpoint)
        deadline = time.monotonic() + 10
        while len(server.refused_versions) < 3:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert sender.close(timeout=0.3) is False
    assert set(server.refused_versions) == {3} and server.batches == []
    assert isinstance(sender.last_error, flight.OlderServer)
    text = str(sender.last_error)
    assert "reads batch schema_versions 1 and 2" in text and "sends version 3" in text
    said = [line for line in capfd.readouterr().err.splitlines()
            if line.startswith("tensorquill: the server at") and "speaks an older protocol" in line]
    assert len(said) == 1


BINARY = conftest.built_server_binary() if not os.environ.get(conftest.SERVER_BIN_ENV) else Path(
    os.environ[conftest.SERVER_BIN_ENV])


@pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")
def test_the_base_server_binary_refuses_version_3_and_the_sender_says_it_is_older(tmp_path, capfd):
    env = {k: v for k, v in os.environ.items() if k not in ("TENSORQUILL_TOKEN", "TENSORQUILL_JUDGE_TOKEN")}
    process = subprocess.Popen([str(BINARY), "--listen", "127.0.0.1:0", "--store", str(tmp_path / "store")],
                               stdout=subprocess.PIPE, text=True, env=env)
    try:
        line = process.stdout.readline()
        endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"
        path = tmp_path / "r.rank0.jsonl"
        path.write_bytes(b"".join(step(n) for n in range(3)))
        sender = _sender(path, endpoint)
        deadline = time.monotonic() + 15
        while not isinstance(sender.last_error, flight.OlderServer):
            assert time.monotonic() < deadline, sender.last_error
            time.sleep(0.05)
        assert sender.close(timeout=0.3) is False
    finally:
        process.terminate()
        process.wait(20)
        process.stdout.close()
    assert "sends version 3" in str(sender.last_error)
    assert "reads batch schema_versions 1 and 2" in str(sender.last_error)
    assert len([line for line in capfd.readouterr().err.splitlines()
                if line.startswith("tensorquill: the server at") and "speaks an older protocol" in line]) == 1


# --- reading a stored part back -----------------------------------------------------------------------------------


def test_a_part_holding_the_proof_columns_reads_back_as_the_records_written(tmp_path):
    """The five columns are transport columns: a part that holds them (a third row layout) gives every reader of
    parts the records written, through `row_to_record`, the judge's `_read_records` and the evidence reader."""
    from tensorquill import evidence, judge

    records = [{"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": n, "ts": 1.0, "grad_norm": 0.5,
                "loss": 0.25 * n, "layers": {"a": {"std": 1.0}}} for n in range(4)]
    records.append({"schema_version": 2, "record": "scalars", "run_id": RUN, "rank": 0, "attempt": 1, "step": 3,
                    "seq": 0, "scalars": {"x": 1.5}})
    data = b"".join(json.dumps(r, separators=(",", ":")).encode() + b"\n" for r in records)
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(data)
    units, _, _ = flight.read_units(path, 0, BIG, BIG)
    batch = flight.prove_batch(units, RUN).batch
    folder = tmp_path / "store" / "runs" / RUN / "rank=0" / "attempt=1"
    folder.mkdir(parents=True)
    part = folder / "part-00000000000000000000.parquet"
    pq.write_table(pa.Table.from_batches([batch]), part, compression="zstd")
    table = pq.read_table(part, partitioning=None)
    assert set(flight.PROOF_COLUMNS) <= set(table.column_names)
    assert [flight.row_to_record(row) for row in table.to_pylist()] == records
    assert judge._read_records(part) == records
    assert evidence._read_part(part) == records
