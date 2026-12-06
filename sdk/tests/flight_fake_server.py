"""A stand-in for `tensorquill-server`, run as a subprocess by `test_flight.py` so a test can
kill it mid-stream. Usage: `python flight_fake_server.py <store_dir> <port>`.

It follows the server's `DoPut` contract: rows whose step is not above the last one kept for
`(run_id, rank, attempt)` are dropped, and each batch is answered with its `end_byte_offset` and the store's ID
(`<store_dir>/store_id`, made at the first start, as the server keeps `store.json`). Kept
rows go to `<store_dir>/rows.jsonl` and one line per received batch to `batches.jsonl`, so
the store outlives a restart. While `<store_dir>/full` exists every batch is refused.

Since Dec 4, 2026 (the upload proof, the wave-1 contract's points 1 to 4) it also checks, on every data batch
of metadata version 3, that the rows' places and the batch's `skipped` entries tile the batch's byte range
(`tiling_problem`, written apart from the sender's own code), and writes what it found, one line a batch, to
`tiles.jsonl` (null when the batch tiles). A row's `record_sha256` is kept as hex text. `ProofServer` is an in-process stand-in for the
sender's tests of the proof: it judges each row against what it holds by step and hash, as the contract's table
does, answers `verdicts` and `ledger`, and answers a keep-alive.
"""

import json
import sys
import threading
import time
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.flight as flight

PROOF_COLUMNS = ("record_sha256", "source_start", "source_end", "source_line", "source_lines")


def tiling_problem(metadata, rows):
    """What is wrong with a version-3 data batch's places, or None when the rows' places and `skipped` tile
    `[start_byte_offset, end_byte_offset)` exactly. Written from the contract, not from the sender: a unit is a
    byte range; a range named whole (`[start, end]` in `skipped`) holds nothing else; a range named by lines (a
    row's `source_line` of `source_lines`, or `[start, end, line]` in `skipped`) has every line from 0 to its
    count named exactly once, the count given by a row; the ranges follow one another with no hole and no
    overlap."""
    start, end = metadata.get("start_byte_offset"), metadata.get("end_byte_offset")
    if not isinstance(start, int) or not isinstance(end, int):
        return "the batch states no start_byte_offset or end_byte_offset"
    whole, by_line, counts = {}, {}, {}
    for row in rows:
        place = tuple(row.get(name) for name in PROOF_COLUMNS[1:])
        if any(value is None for value in place) or row.get("record_sha256") is None:
            return f"a row has no place or hash: {place}"
        s, e, line, lines = place
        by_line.setdefault((s, e), []).append(line)
        if counts.setdefault((s, e), lines) != lines:
            return f"rows of {s}..{e} name {counts[(s, e)]} and {lines} lines"
    skipped = metadata.get("skipped", [])
    if not isinstance(skipped, list):
        return "skipped is not a list"
    for entry in skipped:
        if not isinstance(entry, list) or len(entry) not in (2, 3) or not all(
                isinstance(v, int) and not isinstance(v, bool) for v in entry):
            return f"a skipped entry is not [start, end] or [start, end, line]: {entry!r}"
        if len(entry) == 2:
            if tuple(entry) in whole:
                return f"{entry} is skipped twice"
            whole[tuple(entry)] = True
        else:
            by_line.setdefault((entry[0], entry[1]), []).append(entry[2])
    for key, lines in by_line.items():
        if key in whole:
            return f"{key} is skipped whole and named by line too"
        if key not in counts:
            return f"{key} is named by line with no row to give its count of lines"
        if sorted(lines) != list(range(counts[key])):
            return f"{key}: lines {sorted(lines)} named, of {counts[key]}"
    ranges = sorted([*whole, *by_line])
    at = start
    for s, e in ranges:
        if s != at:
            return f"a {'hole' if s > at else 'overlap'} at byte {at} (next range {s}..{e})"
        if e <= s:
            return f"an empty or reversed range {s}..{e}"
        at = e
    if at != end:
        return f"the ranges end at {at}, the batch at {end}"
    return None


def _jsonable(row):
    return {key: (value.hex() if isinstance(value, bytes) else value) for key, value in row.items()}


class FakeServer(flight.FlightServerBase):
    def __init__(self, store: Path, port: int) -> None:
        super().__init__(f"grpc://127.0.0.1:{port}")
        self.store = store
        named = store / "store_id"  # made once, so a restart on the same store names the same store
        if not named.exists():
            named.write_text(uuid.uuid4().hex)
        self.store_id = named.read_text()
        self.watermark: dict[tuple[str, int, int], int] = {}
        rows = store / "rows.jsonl"
        if rows.exists():
            for line in rows.read_text().splitlines():
                row = json.loads(line)
                key = (row["run_id"], row["rank"], row.get("attempt", 0))
                self.watermark[key] = max(row["step"], self.watermark.get(key, -1))

    def do_put(self, context, descriptor, reader, writer):
        _, run_id, rank = (part.decode() for part in descriptor.path)
        stream = (run_id, int(rank.removeprefix("rank=")))
        while True:
            try:
                chunk = reader.read_chunk()
            except StopIteration:
                return
            if (self.store / "full").exists():
                raise flight.FlightServerError("ingest buffer full")
            metadata = json.loads(chunk.app_metadata.to_pybytes())
            rows = chunk.data.to_pylist()
            kept = []
            for row in rows:
                key = (*stream, row.get("attempt", 0))
                if row["step"] > self.watermark.get(key, -1):
                    self.watermark[key] = row["step"]
                    kept.append(row)
            with (self.store / "rows.jsonl").open("a") as file:
                file.writelines(json.dumps(_jsonable(row)) + "\n" for row in kept)
            with (self.store / "batches.jsonl").open("a") as file:
                file.write(json.dumps({**metadata, "rows": len(rows)}) + "\n")
            if metadata.get("schema_version", 0) >= 3 and "start_byte_offset" in metadata:
                with (self.store / "tiles.jsonl").open("a") as file:
                    file.write(json.dumps(tiling_problem(metadata, rows)) + "\n")  # null: the batch tiles
            answer = {"end_byte_offset": metadata["end_byte_offset"], "store_id": self.store_id}
            if metadata.get("schema_version", 0) >= 3 and "start_byte_offset" in metadata:
                # Every row accounted for, as a server of the proof does: a row it keeps is stored, one at or below
                # its watermark a replay (this stand-in compares no hash).
                answer["verdicts"] = {"stored": len(kept), "replayed": len(rows) - len(kept), "conflict": 0, "gap": 0,
                                      "late": 0, "unproven": 0, "dropped": 0}
                answer["ledger"] = None
            writer.write(pa.py_buffer(json.dumps(answer).encode()))


class ProofServer(flight.FlightServerBase):
    """An in-process server of the proof for the sender's tests (`grpc://127.0.0.1:<port>`, port chosen by the
    system), answering as the server of the proof was built (lane S2, Dec 4, 2026) where the sender's tests need it.

    Each data batch's metadata and rows are kept (`batches`, as `(metadata, rows)`). A version-3 data batch with no
    `source_id` or without one of the proof's columns is refused (INVALID_ARGUMENT); one whose places and `skipped` do
    not tile its range is refused for good as the server refuses it: its range on the ack channel (`"refused"`), then
    INVALID_ARGUMENT with the server's words (`problems` keeps what was wrong). Rows are judged by `(attempt, step,
    seq)` against what it holds: a step above the attempt's highest is stored; one at or below it is replayed when the
    same hash and place are held, a conflict when another hash or place is, late when nothing is. Each answer has
    all seven counts and `ledger`. `extra_verdicts`, when set, is a callable of `(metadata, rows)` whose counts are
    added to the answer's (a count that is not an integer replaces the kind's).

    Modes: `answer_keepalive` "new" answers `{"keepalive": k, "store_id"}` with no offset, "old" answers it as the store
    question (a server before keep-alives), "none" does not answer; `with_verdicts=False` answers as a server before
    the proof (no `verdicts`, no `ledger`); `defer_replays` counts replayed rows on the next answer instead (the
    server's rows that replay rows still in its buffer), and on a last answer when the sender ends its side;
    `delay` seconds before each data answer (reading nothing meanwhile); `answer_data_after` seconds before each data
    answer, from a timer, while keep-alives are answered at once; `unavailable` ends each call with UNAVAILABLE at its first data batch;
    `hold_open` keeps a call open after the sender ends its side, until `release` is set (shutdown sets it).

    As the server's second round was built (Dec 5, 2026): an empty version-3 batch that names no start takes the end
    of its stream's last batch as its start, and is refused when its stream sent none before it; a refusal sends its
    range on the ack channel first, `{"end_byte_offset", "refused": {"start_byte_offset", "end_byte_offset", "column"},
    "store_id"}` (column `source_start` for a tiling failure, `source_id` or `start_byte_offset` for those keys), then
    INVALID_ARGUMENT; only a batch with no rows, nothing skipped and its start equal to its end skips the tiling check;
    and an answer's counts cover the batch it answers."""

    KINDS = ("stored", "replayed", "conflict", "gap", "late", "unproven", "dropped")
    UNTILED = "the rows' places and the skipped units do not tile bytes {start} to {end} of the source"

    def __init__(self, store_id="store-proof", answer_keepalive="new", with_verdicts=True, reads=(3,)):
        super().__init__("grpc://127.0.0.1:0")
        self.store_id = store_id
        self.answer_keepalive = answer_keepalive
        self.with_verdicts = with_verdicts
        self.reads = reads
        self.extra_verdicts = None
        self.defer_replays = False
        self.delay = 0.0
        self.unavailable = False
        self.hold_open = False
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.batches = []
        self.keepalives = []
        self.keepalive_streams = []  # the stream (1, 2, ...) each keep-alive came on
        self.keepalive_times = []  # when each came (time.monotonic())
        self.refused_versions = []
        self.refused = []  # what was refused, as text
        self.answer_data_after = 0.0
        self.answers = []  # (stream, time.monotonic()) of every answer sent but a refusal's
        self.questions = 0
        self.asked = []  # the store questions' metadata
        self.streams = 0
        self.problems = []
        self.held = {}
        self.highest = {}
        self.ledger = 0
        self.acked = 0
        self.deferred = 0
        self.schemas = []

    @property
    def endpoint(self):
        return f"grpc://127.0.0.1:{self.port}"

    def shutdown(self):
        self.release.set()
        super().shutdown()

    def _judge(self, rows):
        counts = dict.fromkeys(self.KINDS, 0)
        for row in rows:
            key = (row.get("attempt", 0), row["step"], row.get("seq"))
            seen = (row.get("record_sha256"), row.get("source_start"), row.get("source_end"), row.get("source_line"))
            highest = self.highest.get(row.get("attempt", 0), -1)
            if key in self.held or (row.get("seq") is None and row["step"] <= highest):
                if key not in self.held:
                    counts["late"] += 1
                elif self.held[key] == seen:
                    counts["replayed"] += 1
                else:
                    counts["conflict"] += 1
                continue
            self.held[key] = seen
            if row.get("seq") is None:
                self.highest[row.get("attempt", 0)] = row["step"]
            counts["stored"] += 1
        return counts

    def _refuse(self, text):
        with self.lock:
            self.refused.append(text)
        raise pa.ArrowInvalid(text)

    def _refuse_range(self, writer, start, end, column, text):
        """A refusal for good as the server of the proof sends it: the range on the ack channel first, then
        INVALID_ARGUMENT."""
        refusal = {"end_byte_offset": self.acked, "store_id": self.store_id,
                   "refused": {"start_byte_offset": start, "end_byte_offset": end, "column": column}}
        writer.write(pa.py_buffer(json.dumps(refusal).encode()))
        self._refuse(text)

    def do_put(self, context, descriptor, reader, writer):
        with self.lock:
            self.streams += 1
            number = self.streams
            self.schemas.append(reader.schema)
        last_end = None
        stream_end = None  # the end of this stream's last batch
        call_lock = threading.Lock()  # one writer of answers at a time on this call
        timers = []

        def send(answer):
            with call_lock:
                writer.write(pa.py_buffer(json.dumps(answer).encode()))
                with self.lock:
                    self.answers.append((number, time.monotonic()))

        while True:
            try:
                chunk = reader.read_chunk()
            except StopIteration:
                break
            metadata = json.loads(chunk.app_metadata.to_pybytes())
            if metadata.get("schema_version") not in self.reads:
                with self.lock:
                    self.refused_versions.append(metadata.get("schema_version"))
                raise pa.ArrowInvalid(f"schema_version {metadata.get('schema_version')} is not supported; this server "
                                      "reads versions 1 and 2")
            rows = chunk.data.to_pylist() if chunk.data is not None else []
            end = metadata["end_byte_offset"]
            if not rows and end == 0 and not metadata.get("skipped"):
                stream_end = 0
                if "keepalive" in metadata:
                    with self.lock:
                        self.keepalives.append(metadata)
                        self.keepalive_streams.append(number)
                        self.keepalive_times.append(time.monotonic())
                    if self.answer_keepalive == "none":
                        continue
                    if self.answer_keepalive == "new":  # the server of the proof's answer, as built (lane S2)
                        answer = {"keepalive": metadata["keepalive"], "store_id": self.store_id}
                    else:  # a server before keep-alives answers it as the store question
                        answer = {"end_byte_offset": 0, "store_id": self.store_id}
                else:
                    with self.lock:
                        self.questions += 1
                        self.asked.append(metadata)
                    answer = {"end_byte_offset": 0, "store_id": self.store_id}
                send(answer)
                continue
            if metadata.get("schema_version") == 3 and "start_byte_offset" not in metadata:
                # An empty batch naming no start takes its stream's last batch's end; with none before it, refused.
                if stream_end is None:
                    self._refuse_range(writer, 0, end, "start_byte_offset",
                                       "a version-3 batch names no start_byte_offset and its stream sent none before it")
                metadata["start_byte_offset"] = stream_end
            stream_end = end
            start = metadata.get("start_byte_offset")
            skipped = metadata.get("skipped") or []
            data = start is not None and (bool(rows) or bool(skipped) or start != end)
            if data and metadata.get("schema_version") == 3:
                names = set(chunk.data.schema.names) if chunk.data is not None else set()
                if not isinstance(metadata.get("source_id"), str):
                    self._refuse_range(writer, start, end, "source_id", "a version-3 batch needs its source_id")
                if not set(PROOF_COLUMNS) <= names:
                    self._refuse_range(writer, start, end, "source_start",
                                       "a version-3 batch needs the columns " + ", ".join(PROOF_COLUMNS))
                problem = tiling_problem(metadata, rows)
                if problem is not None:
                    with self.lock:
                        self.problems.append(problem)
                    self._refuse_range(writer, start, end, "source_start",
                                       self.UNTILED.format(start=start, end=end) + f": {problem}")
            if data and self.unavailable:
                raise flight.FlightUnavailableError("the stand-in is unavailable")
            if self.delay:
                time.sleep(self.delay)
            with self.lock:
                self.batches.append((metadata, rows))
                answer = {"end_byte_offset": end, "store_id": self.store_id}
                if data:
                    counts = self._judge(rows)
                    if self.defer_replays:
                        counts["replayed"], self.deferred = self.deferred, counts["replayed"]
                    if self.extra_verdicts is not None:
                        for kind, n in (self.extra_verdicts(metadata, rows) or {}).items():
                            whole = isinstance(n, int) and not isinstance(n, bool)
                            counts[kind] = counts.get(kind, 0) + n if whole else n
                    if self.with_verdicts:
                        self.ledger += 1
                        answer.update(verdicts=counts, ledger=self.ledger)
                    self.acked = max(self.acked, end)
                    last_end = end
            if data and self.answer_data_after:
                timer = threading.Timer(self.answer_data_after, send, args=(answer,))
                timers.append(timer)
                timer.start()
            else:
                send(answer)
        for timer in timers:
            timer.join()
        with self.lock:
            last = None
            if self.defer_replays and self.deferred and last_end is not None and self.with_verdicts:
                counts = dict.fromkeys(self.KINDS, 0)
                counts["replayed"], self.deferred = self.deferred, 0
                last = {"end_byte_offset": last_end, "store_id": self.store_id, "verdicts": counts, "ledger": None}
        if last is not None:
            writer.write(pa.py_buffer(json.dumps(last).encode()))
        if self.hold_open:
            self.release.wait(60)


if __name__ == "__main__":
    server = FakeServer(Path(sys.argv[1]), int(sys.argv[2]))
    print(server.port, flush=True)
    server.serve()
