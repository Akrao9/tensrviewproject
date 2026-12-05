"""Wave AL, step 1's seam (`WAVE_AL_CONTRACT.md` sections 3, 5 and 9): what no lane owned, and the
owner's answers to the lanes' decisions (Nov 24, 2026).

1. The protocol: `judge.PROTOCOL` and `PROTOCOL` in `server/src/main.rs` are both 8 since the upload proof
   (Dec 5, 2026; 7 and 6 from Nov 30, 5 from wave AL, D13), each side keeps its line saying what 5 changed, and this tree's binary
   prints the number. The pages give the number too.
2. One row-version list in the server: `ingest::SUPPORTED_ROW_VERSIONS` is what ingest stores (0, 1 and 2);
   live, a batch of metadata version 1 may hold 0 and 1 of them only (`ingest::ROW_VERSIONS`, the owner's
   decision of Nov 25, 2026).
3. One wording of the server's refusal of a batch metadata version, read by both sides from
   `fixtures/wave_al/refusal.json`: the sender recognises a protocol 4 server's, a protocol 5 to 7 server's and
   this server's.
4. A name Arrow cannot encode, through the Python reader: every layer of such a row is read back.
5. Lane AL-1's row-version rule, its limit closed by step 2 (row S1): a scalar-only record of version 2 is
   stored apart and read back; a version 2 record without the mark is stored and its part refused.
6. The README's passages on the versions, an older server, a downgrade and the probe's columns.

Every test here runs without pyarrow and without the server binary, but the ones that start the binary,
which skip without it. None needs git history."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import pytest

from tensorquill import flight, identity, judge

SDK = Path(__file__).resolve().parents[1]
REPO = SDK.parent
SERVER_SRC = REPO / "server" / "src"
README = (SDK / "README.md").read_text(encoding="utf-8")
GUIDE = (SDK / "RUN_ON_YOUR_JOB.md").read_text(encoding="utf-8")


def flat(text: str) -> str:
    return " ".join(text.split())


def server_source(name: str) -> str:
    path = SERVER_SRC / name
    if not path.exists():
        pytest.skip(f"no server/src/{name} in this checkout")
    return path.read_text(encoding="utf-8")


def _binary() -> str | None:
    path = judge.find_binary()
    return path if path and Path(path).is_file() else None


BINARY = _binary()
needs_binary = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built (TENSORQUILL_SERVER_BIN)")


# --- 1. The protocol ---------------------------------------------------------------------------


def test_the_sdk_and_the_server_source_speak_protocol_8():
    assert judge.PROTOCOL == 8
    [number] = re.findall(r"^const PROTOCOL: u32 = (\d+);$", server_source("main.rs"), re.M)
    assert int(number) == 8
    # The SDK's line for 6 says what changed: the detectors left the server.
    sdk = flat((SDK / "src" / "tensorquill" / "judge.py").read_text(encoding="utf-8").replace("\n# ", "\n"))
    six = sdk[sdk.index("6 (Nov 30, 2026"):][:400]
    assert "Rust detectors" in six and "Python" in six and "judge" in six, six
    # And the line for 7: the two kinds the server's class table gained.
    seven = sdk[sdk.index("7 (Nov 30, 2026"):][:400]
    assert "routing_entropy_collapse" in seven and "replica_activation_mismatch" in seven and "35 kinds" in seven, seven
    # And the line for 8: the upload proof.
    eight = sdk[sdk.index("8 since Dec 5, 2026"):][:400]
    assert "the upload proof" in eight and "batch metadata version 3" in eight and "seven" in eight, eight


def test_each_side_says_what_protocol_5_changed():
    """The SDK's history of the number has a line for 5 beside the lines for 3 and 4, naming what protocol 5's row
    layout is. (The server's own history beside `PROTOCOL` in main.rs is the server's to keep, and is not pinned
    here since the Rust detectors that line names left the server.)"""
    sdk = flat((SDK / "src" / "tensorquill" / "judge.py").read_text(encoding="utf-8").replace("\n# ", "\n"))
    line = sdk[sdk.index("5 (Nov 24, 2026):"):][:300]
    for words in ("protocol 5's row layout", "`layers` and `moe_stats`", "the probe split in three", "row version 2"):
        assert words in line, words


@needs_binary
def test_this_trees_binary_prints_protocol_8():
    done = subprocess.run([BINARY, "protocol"], capture_output=True, text=True, timeout=30)
    assert (done.returncode, done.stdout, done.stderr) == (0, "8\n", "")
    assert judge.binary_protocol(BINARY) == judge.PROTOCOL and judge.protocol_problem(BINARY) is None


def test_the_pages_give_protocol_8_and_quote_a_binary_of_protocol_7():
    readme, guide = flat(README), flat(GUIDE)
    assert "both speak protocol 8 since Dec 5, 2026, when the server began to prove uploads" in readme
    assert "7 from Nov 30, 2026, when the server's table of incident classes grew to 35 kinds" in readme
    assert "The SDK and `tensorquill-server` must be built from the same version (protocol 8)." in guide
    assert ("`python -m tensorquill serve: <binary> speaks protocol 7 and this tensorquill needs protocol 8: install"
            in readme)
    for page in (readme, guide):
        assert "needs protocol 7" not in page and "needs protocol 6" not in page and "needs protocol 5" not in page and "needs protocol 4" not in page
        assert "same version (protocol 5)" not in page  # history ("Since Nov 24, 2026 ... protocol 5") stays


# --- 2. One row-version list -------------------------------------------------------------------


def test_the_server_keeps_one_row_version_list_read_by_ingest():
    ingest = server_source("ingest.rs")
    assert "pub const SUPPORTED_ROW_VERSIONS: [i32; 3] = [0, 1, 2];" in ingest
    assert "STORED_ROW_VERSIONS" not in ingest
    # What ingest stores (RS10): the versions its batch's metadata version allows, from the one table
    # (the owner's decision of Nov 25, 2026: 0 and 1 under metadata 1, the whole list under 2).
    # Metadata 3 (the proof's, lane S2, Dec 2026) allows what 2 does.
    assert "pub const ROW_VERSIONS: [(i64, &[i32]); 3]" in ingest
    assert "(SCHEMA_VERSIONS[1], &SUPPORTED_ROW_VERSIONS)," in ingest
    assert "(SCHEMA_VERSIONS[2], &SUPPORTED_ROW_VERSIONS)," in ingest
    assert "!readable.contains(" in ingest


# --- 3. One wording for the server's refusal, read by both sides (the owner's seam note) ------------

REFUSAL = json.loads((Path(__file__).parent / "fixtures" / "wave_al" / "refusal.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("server", ["protocol_4_server", "protocols_5_to_7_server", "this_server"])
def test_the_sender_recognises_both_wordings_of_the_refusal_and_reads_the_versions(server):
    """A protocol 4 server's singular "reads version 1", the plural "reads versions 1 and 2" of a server of
    protocols 5 to 7, and this server's "reads versions 1, 2 and 3" (pinned on the server's side by
    server/tests/decode/protocol5_layout.rs) are each an older server to a sender of the refused version, and the
    versions it reads are read out of each."""
    case = REFUSAL[server]
    assert flight._older_server_reads(case["text"], case["sent"]) == case["reads"]
    wrapped = f"Flight returned invalid argument error, with message: {case['text']}. gRPC client debug context: x"
    assert flight._older_server_reads(wrapped, case["sent"]) == case["reads"]
    assert flight._older_server_reads(case["text"], case["sent"] + 1) is None  # another sender's version


def test_the_sender_of_this_package_says_an_older_server_reads_its_versions():
    from types import SimpleNamespace

    assert flight.SCHEMA_VERSION == 3
    assert REFUSAL["protocol_4_server"]["sent"] == REFUSAL["protocols_5_to_7_server"]["sent"] == flight.SCHEMA_VERSION
    stand_in = SimpleNamespace(endpoint="grpc://host:50051", path=Path("run.rank0.jsonl"), _life={})
    singular = str(flight.FlightSender._older(stand_in, ConnectionError(REFUSAL["protocol_4_server"]["text"])))
    assert "It reads batch schema_version 1 and this tensorquill sends version 3" in singular
    plural = str(flight.FlightSender._older(stand_in, ConnectionError(REFUSAL["protocols_5_to_7_server"]["text"])))
    assert "It reads batch schema_versions 1 and 2 and this tensorquill sends version 3" in plural
    assert "sends no older version" in plural
    # This server's refusal of a later sender's 4 is not an older server to this sender.
    assert flight.FlightSender._older(stand_in, ConnectionError(REFUSAL["this_server"]["text"])) is None


# --- 4. A name Arrow cannot encode, through the Python reader --------------------------------------
# The owner, Nov 24, 2026, on lane AL-3's decisions 3 and 4, pinned the known differences between the
# engines on such a name; the Rust detectors, which read no layer of such a row, were retired since.

CASES = json.loads((Path(__file__).parent / "fixtures" / "wave_al" / "cases.json").read_text(encoding="utf-8"))
SURROGATE_CASE = next(case for case in CASES["cases"] if case["name"] == "layers_name_arrow_cannot_encode")
ACTIVATION_KINDS = ("activation_spike", "activation_drift", "dead_activations")


def _protocol_4_row(record: dict) -> dict:
    """`record` as a protocol 4 sender's row: the layers as JSON text in `layers_json`, row version 1."""
    row = {key: record[key] for key in ("run_id", "rank", "attempt", "step", "schema_version", "ts", "grad_norm")}
    row.update(layers_json=json.dumps(record["layers"]), moe_stats_json=None, extra_json=None)
    return row


def _activation_checks(records) -> dict:
    from tensorquill import evidence

    checks = evidence.build_evidence(records)["kind_checks"]
    return {kind: checks[kind]["value"] for kind in ACTIVATION_KINDS}


def test_python_reads_every_layer_of_a_protocol_4_row_with_a_name_arrow_cannot_encode():
    """Python reads the row back to the record, every layer and the name included (the Rust detectors, since
    retired, read no layer of such a row)."""
    records = SURROGATE_CASE["records"]
    assert any("bad\ud800" in record["layers"] for record in records)
    rows = [_protocol_4_row(record) for record in records]
    assert "bad\\ud800" in rows[1]["layers_json"]  # the escape serde_json refuses
    back = [flight.row_to_record(row) for row in rows]
    assert back == records
    assert _activation_checks(back) == dict.fromkeys(ACTIVATION_KINDS, "checked")
    today = SURROGATE_CASE["today"]
    assert {kind: today["python"]["kind_checks"][kind] for kind in ACTIVATION_KINDS} == _activation_checks(back)


def test_python_names_a_non_finite_field_of_a_name_arrow_cannot_encode():
    """In protocol 5's layout the entry travels in `extra_json` (the lone surrogate's escape, which the Rust
    detectors, since retired, could not parse); Python reads the row back to the record and names the layer."""
    records = [{"schema_version": 1, "run_id": "s", "rank": 0, "attempt": 1, "step": step, "ts": float(step),
                "grad_norm": 1.0, "layers": {"model.layers.0": {"mean": 0.0, "std": 1.0, "abs_max": 3.0,
                                                                "zero_frac": 0.0}}} for step in range(3)]
    records[1]["layers"]["bad\ud800"] = {"p99": "nan"}
    rows = [flight.record_to_row(record) for record in records]
    assert json.loads(rows[1]["extra_json"]) == {"layers": {"bad\ud800": {"p99": "nan"}}}
    assert "bad\\ud800" in rows[1]["extra_json"]
    back = [flight.row_to_record(row) for row in rows]
    assert back == records
    from tensorquill import evidence

    found = [incident for incident in evidence.build_evidence(back)["incidents"] if incident["kind"] == "non_finite"]
    assert found and found[0]["step"] == 1 and "bad\ud800" in json.dumps(found[0], ensure_ascii=False), found


# --- 5. Lane AL-1's row-version rule and its limit, closed by step 2 (the owner, row S1) ---------------
# A record keeps its own version as its row's when no reader takes it (99 -> row 99, which a server drops
# and counts, RS10); the versions readers take, 0, 1 and 2, get row version 2. Step 1 left a limit: a record
# of version 2 was stored though no reader took it. Step 2 closes it: version 2 is the scalar-only record
# (`identity.is_scalar_record`), which a server stores apart and `load_records` reads; a version 2 record
# without the mark is still stored as a row, and `load_records` refuses the part holding it, naming why.

try:
    import pyarrow as pa
    import pyarrow.flight as pa_flight
    import pyarrow.parquet as pq
except ImportError:
    pa = pa_flight = pq = None

needs_server = pytest.mark.skipif(BINARY is None or pa is None,
                                  reason="needs the server binary and pyarrow (TENSORQUILL_SERVER_BIN)")


SCALAR = {"schema_version": 2, "record": "scalars", "run_id": "v2", "rank": 0, "attempt": 1, "step": 2, "seq": 0,
          "ts": 0.0, "scalars": {"x": 1.0}}
UNMARKED = 'schema version 2 is the scalar-only record, which has "record": "scalars"'


def test_a_scalar_only_record_gets_row_version_2_with_its_own_in_record_version_and_its_seq():
    row = flight.record_to_row(dict(SCALAR))  # identity.check takes it
    assert (row["schema_version"], row["record_version"], row["seq"], row["extra_json"]) == (flight.ROW_VERSION, 2, 0,
                                                                                            None) == (2, 2, 0, None)
    assert flight.row_to_record(row) == SCALAR
    row = flight._row({**SCALAR, "schema_version": 99})  # a version no reader takes: not a scalar-only record
    assert (row["schema_version"], row["record_version"], row["seq"]) == (99, 99, None)


def test_a_version_2_record_without_the_mark_is_refused_by_the_check_and_sent_as_a_row_of_version_2():
    record = {"schema_version": 2, "run_id": "v2", "rank": 0, "attempt": 1, "step": 2, "grad_norm": 1.0}
    with pytest.raises(identity.MalformedRecordError) as raised:
        flight.record_to_row(record)
    assert str(raised.value) == f"schema_version is 2: {UNMARKED}"
    row = flight._row(record)  # the sender's row, which `rows_to_send` builds without the identity check
    assert (row["schema_version"], row["record_version"], row["seq"]) == (2, 2, None)


class _Server:
    def __init__(self, store: Path) -> None:
        env = {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}
        self.process = subprocess.Popen([BINARY, "--listen", "127.0.0.1:0", "--store", str(store),
                                         "--watchdog-seconds", "0.5", "--flush-seconds", "0.2"],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        line = self.process.stdout.readline()
        assert "listening on" in line, line
        self.endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"

    def close(self) -> None:
        import signal

        self.process.send_signal(signal.SIGTERM)
        self.process.wait(30)
        self.process.stdout.close()
        self.process.stderr.close()


def _records(run_id: str, versions: dict[int, int]) -> list[dict]:
    return [{"schema_version": versions.get(step, 1), "run_id": run_id, "rank": 0, "attempt": 1, "step": step,
             "ts": float(step), "grad_norm": 1.0} for step in range(5)]


def _stored(store: Path, run_id: str) -> tuple[Path, list, list, dict]:
    """The run's one part, its row and record versions, and the rank's entry in `watchdog.json`."""
    [part] = sorted((store / "runs" / run_id).rglob("part-*.parquet"))
    table = pq.read_table(part, partitioning=None)
    assert set(table.column("seq").to_pylist()) == {None}  # a part never holds a scalar-only row (D8)
    status = json.loads((store / "runs" / run_id / "watchdog.json").read_text())
    [entry] = status["ranks"] if isinstance(status["ranks"], list) else status["ranks"].values()
    return part, table.column("schema_version").to_pylist(), table.column("record_version").to_pylist(), entry


def _refusal(store: Path, run_id: str) -> str:
    from tensorquill import evidence

    with pytest.raises(identity.MalformedRecordError) as raised:
        evidence.load_records(store / "runs" / run_id)
    return str(raised.value)


def _send(tmp_path: Path, run_id: str, records: list[dict]) -> Path:
    """`records` as the rank's `.jsonl`, sent whole with `send_file` to a server of this tree, which then
    stops; the store."""
    store = tmp_path / "store"
    path = tmp_path / f"{run_id}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    server = _Server(store)
    try:
        assert flight.send_file(path, server.endpoint, run_id, 0, timeout=60) is True  # every byte acknowledged
        time.sleep(1.5)  # a watchdog pass writes the rank's status
    finally:
        server.close()
    return store


@needs_server
def test_this_server_stores_a_scalar_only_record_apart_and_load_records_reads_it_back(tmp_path):
    from tensorquill import evidence

    run_id = "v2"
    steps = _records(run_id, {})
    scalar = {**SCALAR, "run_id": run_id, "step": 1000, "ts": 3.5, "scalars": {"eval/loss": 1.25}}
    store = _send(tmp_path, run_id, [*steps[:3], scalar, *steps[3:]])
    part, rows, records, entry = _stored(store, run_id)
    assert (rows, records) == ([2] * 5, [1] * 5)
    assert pq.read_table(part, partitioning=None).column("step").to_pylist() == [0, 1, 2, 3, 4]
    [object_] = sorted((store / "runs" / run_id).rglob("scalars-*.parquet"))
    assert object_.relative_to(store / "runs" / run_id).as_posix() == "rank=0/attempt=1/scalars-00000000-00000000.parquet"
    table = pq.read_table(object_, partitioning=None)
    assert (table.column("seq").to_pylist(), table.column("record_version").to_pylist(),
            table.column("step").to_pylist()) == ([0], [2], [1000])
    assert not {"dropped_rows", "dropped_row_keys", "scalars_not_newer"} & set(entry), entry  # nothing dropped
    assert entry.get("last_step") in (None, 4), entry  # a scalar-only row is never progress (D8)
    assert evidence.load_records(store / "runs" / run_id, scalars=True, all_attempts=True) == [*steps, scalar]
    assert evidence.load_records(store / "runs" / run_id, all_attempts=True) == steps


@needs_server
def test_this_sdk_does_not_send_a_version_2_record_without_the_mark_and_the_store_reads_back(tmp_path):
    """Wave AO, both sides of BUG-02 joined. The sender leaves the line out (lane AO-2): `send_file`
    says False and the offset file counts it (`left_out`, decision c), also when the file is sent
    again; nothing of it reaches the server, so its four training steps are stored and read back.
    What a server does with such a row sent by hand (dropped and counted under `seq`, lane AO-3) is
    pinned by `test_ingest_attempt_order.py` and `server/tests/ingest/attempt_order.rs`."""
    from tensorquill import evidence

    run_id = "v2u"
    store, path = tmp_path / "store", tmp_path / f"{run_id}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _records(run_id, {2: 2})))
    server = _Server(store)
    try:
        assert flight.send_file(path, server.endpoint, run_id, 0, timeout=60) is False
        binding = flight.read_binding(flight.offset_path(path))
        assert (binding["offset"], binding.get("left_out")) == (path.stat().st_size, 1)
        assert flight.send_file(path, server.endpoint, run_id, 0, timeout=60) is False  # the count is kept
        time.sleep(1.5)  # a watchdog pass writes the rank's status
    finally:
        server.close()
    part, rows, records, entry = _stored(store, run_id)
    assert (rows, records) == ([2] * 4, [1] * 4)
    assert not list((store / "runs" / run_id).rglob("scalars-*.parquet"))
    assert "dropped_rows" not in entry and "dropped_row_keys" not in entry, entry  # nothing reached the server
    assert [r["step"] for r in evidence.load_records(store / "runs" / run_id, all_attempts=True)] == [0, 1, 3, 4]


@needs_server
def test_load_records_refuses_a_part_holding_a_record_version_it_does_not_take_under_row_version_2(tmp_path):
    """The lane's reason for its rule, run: had a version 99 record been given row version 2, as the
    contract first had it, this server would store it and `load_records` would refuse the whole part."""
    store, run_id = tmp_path / "store", "v99"
    rows = [flight._row(record) for record in _records(run_id, {3: 99})]
    rows[3]["schema_version"] = 2
    assert rows[3]["record_version"] == 99
    batch = pa.RecordBatch.from_pylist(rows, schema=flight.flight_schema())
    server = _Server(store)
    try:
        client = pa_flight.FlightClient(server.endpoint)
        writer, reader = client.do_put(pa_flight.FlightDescriptor.for_path("runs", run_id, "rank=0"), batch.schema)
        # Metadata version 2 written as a literal: the test is about row versions, not the upload proof, and a
        # batch of version 3 (flight.SCHEMA_VERSION since Dec 5, 2026) must carry the proof's five columns, which
        # these hand-built rows do not have. The server still reads version 2.
        metadata = {"schema_version": 2, "run_id": run_id, "rank": 0, "min_step": 0,
                    "max_step": 4, "end_byte_offset": 5}
        writer.write_with_metadata(batch, pa.py_buffer(json.dumps(metadata).encode()))
        assert json.loads(reader.read().to_pybytes())["end_byte_offset"] == 5
        writer.done_writing()
        writer.close()
        client.close()
        time.sleep(1.5)
    finally:
        server.close()
    part, row_versions, records, entry = _stored(store, run_id)
    assert (row_versions, records) == ([2] * 5, [1, 1, 1, 99, 1])
    assert "dropped_row_keys" not in entry, entry
    assert _refusal(store, run_id) == f"schema_version is 99 at {part}, row 3: this tensorquill reads schema versions 0, 1 and 2"


@needs_server
def test_under_the_lane_s_rule_a_record_of_version_99_is_dropped_and_counted_and_the_rest_is_read(tmp_path, capfd):
    """The sender sends the version 99 record (row version 99, the record's own) with the rest; the server stores
    the four others and drops it, counted under `unsupported_schema_version` and in the acknowledgement's verdicts
    as `dropped`. Since the upload proof (Dec 5, 2026) a record the server dropped makes `send_file` False: the
    store does not hold the file whole. The offset file keeps the count, and the file reads sent to its end."""
    store, run_id = tmp_path / "store", "v99rule"
    path = tmp_path / f"{run_id}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _records(run_id, {3: 99})))
    server = _Server(store)
    try:
        assert flight.send_file(path, server.endpoint, run_id, 0, timeout=60) is False
        binding = flight.read_binding(flight.offset_path(path))
        assert (binding["offset"], binding.get("verdicts"), binding.get("left_out")) == (
            path.stat().st_size, {"dropped": 1}, None), binding
        said = capfd.readouterr().err
        assert said.count("could not store 1 record of") == 1 and "(dropped)" in said, said
        time.sleep(1.5)
    finally:
        server.close()
    _, row_versions, records, entry = _stored(store, run_id)
    assert (row_versions, records) == ([2] * 4, [1] * 4)
    assert entry["dropped_row_keys"] == {"unsupported_schema_version": 1}, entry
    from tensorquill import evidence

    assert [r["step"] for r in evidence.load_records(store / "runs" / run_id)] == [0, 1, 2, 4]


# --- 6. The README's passages on protocol 5 (section 9: the versions, an older server, the probe) ---


STREAMING = README[README.index("## Streaming to an ingest server\n"):README.index("\n## Detector benchmark on 64 ranks")]


def versions_passage() -> str:
    """From "**Protocol 5's versions.**" to the end of the streaming section."""
    return STREAMING[STREAMING.index("**Protocol 5's versions.**"):]


def version_table() -> dict[str, list[str]]:
    """The passage's table, by its first cell: the four numbers of section 3."""
    rows = [line for line in versions_passage().splitlines() if line.startswith("| ")]
    cells = [[cell.strip() for cell in row.strip().strip("|").split("|")] for row in rows]
    cells = [row for row in cells if set("".join(row)) != {"-"}]  # not the separator row
    assert cells[0] == ["Number", "Where", "Protocol 5 (before)", "What it gates"], cells[0]
    return {row[0]: row[1:] for row in cells[1:]}


def test_the_version_table_gives_section_3_s_four_numbers_as_the_code_has_them():
    table = version_table()
    assert list(table) == ["The protocol", "Batch metadata `schema_version`", "Row `schema_version`",
                           "Record `schema_version`"]
    protocol, metadata, row, record = table.values()
    assert "`judge.PROTOCOL`" in protocol[0] and protocol[1].startswith(
        f"{judge.PROTOCOL} (7 from Nov 30, 2026; 6 earlier that day; 5 from Nov 24; 4 before)")
    assert "`flight.SCHEMA_VERSION`" in metadata[0] and metadata[1].startswith(f"{flight.SCHEMA_VERSION} since Dec 5, 2026 (2 from Nov 24, 2026; 1 before)")
    assert "`flight.ROW_VERSION`" in row[0] and row[1].startswith(f"{flight.ROW_VERSION} (0 or 1: the record's own), with the record's own version in `record_version`")
    assert "`identity.SCHEMA_VERSIONS`" in record[0]
    # Step 2: a step record stays 0 or 1, and 2 is the scalar-only record (section 3, Q1 a).
    assert identity.SCHEMA_VERSIONS == (0, 1, 2) and identity.SCALAR_VERSION == 2
    assert record[1].startswith("0 or 1; 2 for a scalar-only record (0 or 1)")
    assert "of version 2 that is not a whole scalar-only record" in record[2]
    # What the server takes and stores, as `ingest.rs` has it.
    ingest = server_source("ingest.rs")
    # Since lane S2 (Dec 5, 2026) the server reads metadata version 3 too, the proof's, and the sender sends it.
    assert "pub const SCHEMA_VERSIONS: [i64; 3] = [1, 2, crate::proof::PROOF_SCHEMA_VERSION];" in ingest
    assert "the server takes 1, 2 and 3" in metadata[1]
    for words in ("1 is protocol 4's JSON-text columns", "2 is protocol 5's typed columns",
                  "3 is 2 plus each record's hash and place and the upload proof"):
        assert words in metadata[1], words
    assert "this server reads versions 1, 2 and 3" in ingest
    assert '"schema_version 4 is not supported; this server reads versions 1, 2 and 3"' in metadata[2]
    assert "the server stores 0, 1 and 2" in row[1]
    assert "`unsupported_schema_version`" in row[2] and "detect" not in row[2]


def test_the_older_server_message_the_readme_quotes_is_the_senders():
    from types import SimpleNamespace

    passage = flat(versions_passage())
    quoted = re.search(r"`(the server at <endpoint> speaks an older protocol[^`]*)`", passage).group(1)
    stand_in = SimpleNamespace(endpoint="grpc://host:50051", path=Path("run.rank0.jsonl"), _life={})
    refused = ConnectionError(f"INVALID_ARGUMENT: {REFUSAL['protocols_5_to_7_server']['text']}")
    said = str(flight.FlightSender._older(stand_in, refused))
    assert said == quoted.replace("<endpoint>", "grpc://host:50051").replace("<file>", "run.rank0.jsonl"), (said, quoted)
    for words in (f"`{REFUSAL['protocols_5_to_7_server']['text']}`", f"`{REFUSAL['protocol_4_server']['text']}`",
                  "stores nothing", "does not fall back to an older version",
                  "says once, on stderr and in `session._sink.sender.last_error`", "keeps every line",
                  "A sender older than protocol 5 streams to a protocol 5 server as before"):
        assert words in passage, words


def test_the_readme_says_a_downgrade_is_not_supported_and_how_it_shows():
    passage = flat(versions_passage())
    start = passage.index("**A downgrade is not supported.**")
    downgrade = passage[start:start + 900]
    for words in ("A protocol 4 server", "protocol 5 parts", "without a word", "no layers", "no MoE statistics",
                  "no attention maps",
                  # Corrected Nov 24 from the run across a real protocol 4 build (experiments/protocol-v5/
                  # cross_version.py, row 4): the old load_records and a read refuse such a store; its runs does not.
                  "`load_records` and a read of the run", "refuse a store that holds protocol 5 parts, naming the part and the row",
                  "its `runs` lists the run from the server's own reports"):
        assert words in downgrade, words


def test_the_columns_bullet_gives_protocol_5_s_columns_and_the_probe_split():
    [columns] = [line for line in STREAMING.splitlines() if line.startswith("- **Columns.**")]
    for words in ("`layers` and `moe_stats` are typed columns", "in the model's order", "`probe_maps`",
                  "`probe_histograms`", "`probe_json`", "The `.jsonl` file holds the whole probe",
                  "`layers_json` and `moe_stats_json`", "still read", "`extra_json`"):
        assert words in columns, words
    assert "`layers`, `moe_stats` and `probe` are JSON strings" not in columns


def test_the_identity_rules_name_the_row_versions_the_readers_take():
    identity_section = flat(README[README.index("**A record's identity fields.**"):
                                   README.index("**Several refused batches in a row.**")])
    assert ("| `schema_version` | read as 0, the legacy version | the integer 0 or 1, or 2 for a scalar-only record: "
            '`"record": "scalars"` and a `seq` that is an integer of 0 or more that Int64 holds |') in identity_section
    assert "a row the server stores carries row version 2, with the record's own in `record_version`" in identity_section
    assert "other than 0 or 1" not in identity_section
