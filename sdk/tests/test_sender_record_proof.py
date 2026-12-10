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
import threading
import time
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pa_flight = pytest.importorskip("pyarrow.flight")
pq = pytest.importorskip("pyarrow.parquet")

from flight_fake_server import ProofServer, tiling_problem  # noqa: E402
from tensorquill import flight, flight_sender, sink  # noqa: E402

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
    assert flight.VERDICTS == ("stored", "replayed", "conflict", "gap", "late", "unproven", "dropped")
    assert flight.NOT_PROVEN == ("conflict", "gap", "late", "unproven", "dropped")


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


@pytest.mark.parametrize("kind", ("conflict", "gap", "late", "unproven", "dropped"))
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
    # Step 2's line is a byte longer, so steps 3 and 4 sit a byte later: the same hash at another place is a
    # conflict too (the stand-in judges as the server of the proof was built, Dec 5, 2026).
    assert (sender.verdicts["replayed"], sender.verdicts["conflict"]) == (2, 3)
    assert sender.verdicts_in_file == {"conflict": 3}
    assert len(_said(capfd.readouterr().err, "conflict")) == 1


def test_an_answer_without_verdicts_leaves_the_rows_unaccounted(tmp_path, capfd):
    """Changed on Dec 5, 2026 (the coordinator's decision after the review of e6309675): an acknowledgement on a
    version-3 stream that says nothing of its rows no longer counts as a whole file."""
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(n) for n in range(4)))
    with _Serving(ProofServer(with_verdicts=False)) as server:
        sender = _sender(path, server.endpoint, batch_steps=2)
        assert sender.close(timeout=20) is False
    assert sender.verdicts == dict.fromkeys(flight.VERDICTS, 0) and sender.verdicts_in_file == {}
    assert sender.last_ledger is None and sender.acked_offset == path.stat().st_size
    assert "verdicts" not in json.loads(flight.offset_path(path).read_text())
    err = capfd.readouterr().err
    assert "acknowledged 4 records without saying what it did with them" in err


def test_verdicts_that_cannot_be_read_leave_the_rows_unaccounted(tmp_path):
    """Changed on Dec 5, 2026, as above: counts that cannot be read are not counted, and close() is False."""
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0))
    with _Serving(ProofServer()) as server:
        server.extra_verdicts = lambda metadata, rows: {"stored": True, "gap": -3, "late": "x"}
        sender = _sender(path, server.endpoint)
        assert sender.close(timeout=20) is False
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
        # close() waits 0.3 s for the sender's thread; a call still open then ends after it, and is waited for here,
        # with the server up, so what is read below is the thread's last word (CI, Dec 8, 2026: read after the shutdown
        # below, it was the closed connection's).
        sender._thread.join(10)
        assert not sender._thread.is_alive()
    assert set(server.refused_versions) == {3} and server.batches == []
    assert isinstance(sender.last_error, flight.OlderServer)
    text = str(sender.last_error)
    assert "reads batch schema_versions 1 and 2" in text and "sends version 3" in text
    said = [line for line in capfd.readouterr().err.splitlines()
            if line.startswith("tensorquill: the server at") and "speaks an older protocol" in line]
    assert len(said) == 1


class _HeldAfterThreeRefusals(ProofServer):
    """Reads versions 1 and 2, as `ProofServer(reads=(1, 2))`, and holds each call after the third refusal before it
    reads a batch, until `let_go` is set: an older server slow to answer when the sender's close runs out."""

    def __init__(self) -> None:
        super().__init__(reads=(1, 2))
        self.holding = threading.Event()
        self.let_go = threading.Event()

    def do_put(self, context, descriptor, reader, writer):
        with self.lock:
            refused = len(self.refused_versions)
        if refused >= 3:
            self.holding.set()
            self.let_go.wait(30)
        return super().do_put(context, descriptor, reader, writer)

    def shutdown(self):
        self.let_go.set()
        super().shutdown()


def test_a_call_an_older_server_still_holds_when_the_close_runs_out_leaves_the_reason_the_close_gave(tmp_path, capfd):
    """The sender lets go of a call the server has not answered by the close's deadline. That is no news about why
    the file was not confirmed: `last_error` stays what close() said (the older server), for every reader after the
    close (`tensorquill send` reads it then), instead of becoming "the server ended the stream before confirming every
    batch", which the server did not do (Dec 10, 2026; the flake of the test above, CI nightly of Dec 8, 2026)."""
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(n) for n in range(3)))
    with _Serving(_HeldAfterThreeRefusals()) as server:
        sender = _sender(path, server.endpoint)
        assert server.holding.wait(10)  # the fourth call is in the server, unanswered
        assert sender.close(timeout=0.3) is False
        sender._thread.join(10)  # the held call is let go at the close's deadline; the server still holds it
        assert not sender._thread.is_alive()
        assert isinstance(sender.last_error, flight.OlderServer), repr(sender.last_error)
    assert isinstance(sender.last_error, flight.OlderServer), repr(sender.last_error)
    err = capfd.readouterr().err
    not_confirmed = [line for line in err.splitlines() if "were not confirmed by" in line]
    assert len(not_confirmed) == 1 and "speaks an older protocol" in not_confirmed[0], err


# The base server's refusal of a version-3 batch (`batch_metadata` in `server/src/ingest.rs` at the base of the upload
# proof, Dec 4, 2026), as pyarrow's Flight client gives it: held here as text, so the test does not depend on which
# server is built. A live run against that binary gave the same `OlderServer` line on Dec 4, 2026.
BASE_REFUSAL = ("ArrowInvalid: Flight returned invalid argument error, with message: schema_version 3 is not supported; "
                "this server reads versions 1 and 2. gRPC client debug context: INVALID_ARGUMENT:schema_version 3 is not "
                "supported; this server reads versions 1 and 2. Client context: OK")


def test_the_base_servers_refusal_of_version_3_is_read_as_an_older_server():
    assert flight._older_server_reads(BASE_REFUSAL) == "1 and 2"
    assert flight._older_server_reads(BASE_REFUSAL, sent=2) is None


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


# --- lines the shared cases do not hold, and what the stand-in refuses ------------------------------------------------


def _places(data: bytes) -> list[tuple[int, int, bytes]]:
    """Each complete line of a plain file: its byte range, newline included, and the SHA-256 of its bytes without
    the final newline, worked out here from the file's bytes."""
    out, at = [], 0
    while True:
        cut = data.find(b"\n", at)
        if cut < 0:
            return out
        out.append((at, cut + 1, hashlib.sha256(data[at:cut]).digest()))
        at = cut + 1


def test_a_crlf_line_is_placed_with_its_carriage_return_and_hashed_with_it(tmp_path):
    data = step(0) + b'{"run_id":"r","rank":0,"attempt":1,"step":1,"loss":0.5}\r\n' + step(2)
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(data)
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint).close(timeout=20) is True
    rows = [row for _, batch in _check_wire(server, path, data) for row in batch]
    assert [(r["source_start"], r["source_end"], r["record_sha256"]) for r in rows] == _places(data)
    assert rows[1]["record_sha256"] != hashlib.sha256(data[rows[1]["source_start"]:rows[1]["source_end"] - 2]).digest()


def test_a_file_without_a_final_newline_sends_its_complete_lines_and_waits_on_the_last(tmp_path):
    data = step(0) + step(1) + b'{"run_id":"r","rank":0,"attempt":1,"step":2,"loss":0.5}'
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(data)
    with _Serving(ProofServer()) as server:
        sender = _sender(path, server.endpoint)
        assert sender.close(timeout=5) is False  # the last line is not complete, so not confirmed
        batches = _data_batches(server)
    rows = [row for _, batch in batches for row in batch]
    assert [(r["source_start"], r["source_end"], r["record_sha256"]) for r in rows] == _places(data)
    assert sender.acked_offset == len(step(0) + step(1)) and server.problems == []


def test_the_same_line_at_another_place_is_a_conflict(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0) + step(1))
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint).close(timeout=20) is True
        flight.offset_path(path).unlink()
        path.write_bytes(b"\n" + step(0) + step(1))  # the same lines, one byte later
        sender = _sender(path, server.endpoint)
        assert sender.close(timeout=20) is False
    assert sender.verdicts["conflict"] == 2


def test_a_batch_that_does_not_tile_is_refused_for_good_as_the_server_refuses_it(tmp_path, monkeypatch, capfd):
    real = flight.prove_batch

    def without_a_skipped_entry(units, run_id, schema=None):
        proof = real(units, run_id, schema)
        return proof._replace(skipped_units=proof.skipped_units[1:])

    monkeypatch.setattr(flight_sender, "prove_batch", without_a_skipped_entry)
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"\n" + step(0))
    with _Serving(ProofServer()) as server:
        sender = _sender(path, server.endpoint)
        assert sender.close(timeout=10) is False
    assert server.refused and server.refused[0].startswith(
        "the rows' places and the skipped units do not tile bytes 0 to %d of the source" % path.stat().st_size)
    assert sender.refused_batches == 1 and sender.acked_offset == path.stat().st_size


def _put(endpoint: str, metadata: dict, batch) -> str:
    client = pa_flight.FlightClient(endpoint)
    try:
        writer, reader = client.do_put(pa_flight.FlightDescriptor.for_path("runs", RUN, "rank=0"), batch.schema)
        writer.write_with_metadata(batch, pa.py_buffer(json.dumps(metadata).encode()))
        writer.done_writing()
        try:
            writer.close()
        except pa.ArrowException as error:
            return str(error)
        return ""
    finally:
        client.close()


def test_the_stand_in_refuses_a_version_3_batch_without_its_source_or_columns(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0))
    units, end, _ = flight.read_units(path, 0, BIG, BIG)
    proof = flight.prove_batch(units, RUN)
    base = {"schema_version": 3, "run_id": RUN, "rank": 0, "min_step": 0, "max_step": 0, "start_byte_offset": 0,
            "end_byte_offset": end, "skipped": []}
    with _Serving(ProofServer()) as server:
        assert "needs its source_id" in _put(server.endpoint, base, proof.batch)
        bare = pa.RecordBatch.from_arrays(proof.batch.columns[:len(flight.flight_schema())],
                                          schema=flight.flight_schema())
        assert "needs the columns" in _put(server.endpoint, {**base, "source_id": "0" * 64}, bare)
        assert _put(server.endpoint, {**base, "source_id": "0" * 64}, proof.batch) == ""


@pytest.mark.parametrize("base, most", [(0, 1_700_000), (9_000_000_000, 3_300_000)])
def test_how_large_skipped_gets_for_a_member_of_100000_lines_with_one_row_sent(base, most):
    """Measured on an Apple M1 Pro, Dec 5, 2026: a gzip member of 100,000 lines of which one is a record of the run
    gives 99,999 `[start, end, line]` entries: 1,688,890 bytes of metadata as JSON for a member at byte 0, 3,288,874
    for one at byte 9,000,000,000 (ten-digit offsets); 200,000 such lines gave 3,488,890 and 6,688,874. The server
    takes messages of up to 64 MiB (`server/src/server.rs`, `MAX_MESSAGE_BYTES`), which about two million such
    lines in one member would pass: a member's rows are never split across batches, so such a member (no writer of
    this package makes one) could not be sent. Left open, as said in lane P's report."""
    text = step(0) + b"x\n" * 99_999
    member = sink.gzip_member(text)
    units = [flight.Unit(base, base + len(member), text.split(b"\n")[:-1])]
    proof = flight.prove_batch(units, RUN)
    size = len(json.dumps({"skipped": proof.skipped_units}))
    assert len(proof.skipped_units) == 99_999
    assert most - 20_000 < size < most, size


def test_every_empty_batch_names_its_start_and_the_stand_in_refuses_one_that_names_none_first(tmp_path):
    """The server's second round (Dec 5, 2026): an empty version-3 batch that names no start takes its stream's last
    batch's end, and is refused as a stream's first. The sender names one on every batch: the store question and
    the end batch of a stream that sent no rows claim no bytes, start equal to end."""
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0))
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint).close(timeout=20) is True
        again = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                    keepalive_seconds=0, sends_end=True)
        assert again.close(timeout=20) is True
        ends = [m for m, _ in server.batches if "rank_end" in m]
        assert [(m["start_byte_offset"], m["end_byte_offset"]) for m in ends] == [(path.stat().st_size,) * 2]
        empty = pa.RecordBatch.from_pylist([], schema=flight.sent_schema())
        text = _put(server.endpoint, {"schema_version": 3, "run_id": RUN, "rank": 0, "min_step": None,
                                      "max_step": None, "end_byte_offset": 5, "rank_end": flight.CLOSED_END}, empty)
        assert "names no start_byte_offset" in text
    assert server.questions == 1


def test_an_empty_batch_as_a_streams_first_message_names_its_start(tmp_path):
    """Wire detail (a) of the server's second round (Dec 5, 2026): the store question that opens a resumed stream,
    and a keep-alive that opens a stream with nothing to send, each name start_byte_offset equal to their end."""
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0))
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint).close(timeout=20) is True
        assert _sender(path, server.endpoint).close(timeout=20) is True  # resumed: the question comes first
        empty = tmp_path / "empty"
        empty.mkdir()
        quiet = empty / "r.rank0.jsonl"
        quiet.write_bytes(b"")
        sender = _sender(quiet, server.endpoint, keepalive_seconds=1)
        deadline = time.monotonic() + 10
        while not server.keepalives:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        sender.close(timeout=5)
    assert [(m["start_byte_offset"], m["end_byte_offset"]) for m in server.asked] == [(0, 0)]
    assert (server.keepalives[0]["start_byte_offset"], server.keepalives[0]["end_byte_offset"]) == (0, 0)
