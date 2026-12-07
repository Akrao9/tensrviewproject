"""Lane AL-2 of wave AL (`WAVE_AL_CONTRACT.md` sections 2.4, 3 and 5): the real server binary takes
protocol 5's layout and keeps the `layers` map's entry order across a restart.

- `layers_model_order` on a live server: the case's records in protocol 5's layout (typed `layers`,
  row version 2) under batch metadata 3 are stored with the model's entry order on the part; after a
  restart the server takes the next steps and drops the ones already stored, every part still holds
  that order, and the Python reader of the store reads every step once.
- A batch with protocol 4's JSON-text `layers_json` or `moe_stats_json` is refused naming the column, and
  nothing of it is stored (since Dec 6, 2026; until then it was stored, and the judge, which reads protocol 5's
  layout only, judged its rows with no layers and said nothing of it). The same records in protocol 5's layout
  are stored and judged.

The layout is built here from the contract's column definitions (sections 1.2 and 2.4), not from
`flight.py`.

Needs pyarrow and the server binary (`TENSORQUILL_SERVER_BIN`, or one beside the interpreter); skipped
without either, as on CI's plain jobs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from _layout_server import SKIPS, Server, flight, pa, pq
from conftest import ProofSource

pytestmark = SKIPS

CASES = json.loads((Path(__file__).parent / "fixtures" / "wave_al" / "cases.json").read_text())["cases"]
ORDER_CASE = next(case for case in CASES if case["name"] == "layers_model_order")
LAYER_FIELDS = ("mean", "std", "abs_max", "zero_frac")


def _base_fields() -> list:
    return [
        pa.field("schema_version", pa.int32()),
        pa.field("run_id", pa.string()),
        pa.field("rank", pa.int32()),
        pa.field("attempt", pa.int64()),
        pa.field("step", pa.int64()),
        pa.field("ts", pa.float64()),
        pa.field("grad_norm", pa.float64()),
    ]


def schema_v5():
    """Protocol 5's layout (sections 1.2, 2.4 and 3)."""
    f64, i64 = pa.float64(), pa.int64()
    layer = pa.struct([pa.field(name, f64) for name in LAYER_FIELDS])
    moe = pa.struct([pa.field("routed_tokens", i64), pa.field("entropy", f64), pa.field("diversity", f64),
                     pa.field("dead_experts", i64), pa.field("dead_frac", f64)])
    histogram = pa.struct([pa.field("lo", f64), pa.field("hi", f64), pa.field("counts", pa.list_(i64)),
                           pa.field("nonfinite", i64)])
    return pa.schema(_base_fields() + [
        pa.field("layers", pa.map_(pa.string(), layer)),
        pa.field("moe_stats", pa.map_(pa.string(), moe)),
        pa.field("probe_json", pa.string()),
        pa.field("probe_maps", pa.map_(pa.string(), pa.list_(pa.list_(pa.float32())))),
        pa.field("probe_histograms", pa.map_(pa.string(), histogram)),
        pa.field("seq", i64),
        pa.field("record_version", pa.int32()),
        pa.field("extra_json", pa.string()),
    ])


def _identity(record: dict, step: int) -> dict:
    return {"run_id": record["run_id"], "rank": record["rank"], "attempt": record["attempt"], "step": step,
            "ts": float(step), "grad_norm": record["grad_norm"]}


def batch_v5(records: list[dict]):
    rows = []
    for record in records:
        rows.append({
            "schema_version": 2, **_identity(record, record["step"]),
            "layers": [(name, {f: stats[f] for f in LAYER_FIELDS}) for name, stats in record["layers"].items()],
            "moe_stats": None, "probe_json": None, "probe_maps": None, "probe_histograms": None,
            "seq": None, "record_version": record["schema_version"], "extra_json": None,
        })
    return pa.RecordBatch.from_pylist(rows, schema=schema_v5())



def proven(run_id: str, batch, end: int):
    """`batch` as metadata version 3 sends it, each row its own line of the file (`ProofSource`): the lines are the
    case's records in order, so the batch's last row is line `end - 1` and a row sent again keeps its place."""
    first = end - batch.num_rows
    return ProofSource(run_id).prove(batch, end, places=[(at, at + 1) for at in range(first, end)])


def put(server, run_id: str, batch, end: int):
    """Sends `batch` on a stream of its own (metadata version 3, `proven`) and returns the acknowledgement's JSON,
    or the error that ended the stream (a refusal is `pa.ArrowInvalid`). The senders' token of a `serve` is
    presented (`bearer`)."""
    from _judge_harness import bearer

    batch, proof = proven(run_id, batch, end)
    client = flight.FlightClient(server.endpoint)
    try:
        descriptor = flight.FlightDescriptor.for_path("runs", run_id, "rank=0")
        writer, reader = client.do_put(descriptor, batch.schema, flight.FlightCallOptions(headers=bearer(server.endpoint)))
        steps = batch.column("step").to_pylist()
        metadata = {"schema_version": 3, "run_id": run_id, "rank": 0, "min_step": min(steps),
                    "max_step": max(steps), "end_byte_offset": end, **proof}
        try:
            writer.write_with_metadata(batch, pa.py_buffer(json.dumps(metadata).encode()))
            ack = reader.read()
            writer.done_writing()
            writer.close()
        except pa.ArrowException as error:
            return error
    finally:
        client.close()
    return json.loads(ack.to_pybytes())


def parts(store: Path, run_id: str) -> list[Path]:
    return sorted((store / "runs" / run_id).rglob("part-*.parquet"))


def layer_keys(path: Path) -> list[list[str]]:
    table = pq.read_table(path, partitioning=None)
    return [[name for name, _ in row] for row in table.column("layers").to_pylist()]


def stored_through(store: Path, run_id: str, last_step: int) -> dict:
    """The rank's entry in `watchdog.json` once it says the rank's last stored step is `last_step`."""
    path = store / "runs" / run_id / "watchdog.json"
    deadline = time.monotonic() + 20
    entry = None
    while time.monotonic() < deadline:
        try:
            entry = next(e for e in json.loads(path.read_text())["ranks"] if e["rank"] == 0)
        except (OSError, ValueError, KeyError, StopIteration):
            entry = None
        if entry and entry.get("last_step") == last_step:
            return entry
        time.sleep(0.05)
    raise AssertionError(f"the status never said step {last_step} was stored: {entry}")


def read_by_python(store: Path, run_id: str) -> list[int]:
    """The steps Python's reader of a store (`evidence.load_records`) reads from every part."""
    from tensorquill import evidence as ev

    return [int(r["step"]) for r in ev.load_records(store / "runs" / run_id)]


def test_layers_model_order_holds_on_the_part_and_across_a_restart(tmp_path):
    records = ORDER_CASE["records"]
    run_id = records[0]["run_id"]
    order = list(records[0]["layers"])
    assert order != sorted(order), "the case's order is a model's, not a sorted one"
    store = tmp_path / "store"
    server = Server(store)
    try:
        assert put(server, run_id, batch_v5(records[:25]), 25)["end_byte_offset"] == 25
        stored_through(store, run_id, 24)
    finally:
        server.close()
    stored = parts(store, run_id)
    assert len(stored) == 1
    assert pq.read_schema(stored[0]).equals(proven(run_id, batch_v5(records[:25]), 25)[0].schema, check_metadata=False)
    assert layer_keys(stored[0]) == [order] * 25
    # The restart: the next batch repeats steps 20 to 24, which are dropped (the watermark is read from
    # the part's name and footer), and the Python reader reads every part once.
    server = Server(store)
    try:
        assert put(server, run_id, batch_v5(records[20:]), 40)["end_byte_offset"] == 40
        stored_through(store, run_id, 39)
    finally:
        server.close()
    assert read_by_python(store, run_id) == list(range(40))
    stored = parts(store, run_id)
    assert len(stored) == 2
    assert pq.read_table(stored[1], partitioning=None).column("step").to_pylist() == list(range(25, 40))
    for part in stored:
        assert all(keys == order for keys in layer_keys(part)), part


def test_a_batch_with_protocol_4_s_json_columns_is_refused_and_the_same_records_in_protocol_5_s_are_judged(tmp_path):
    from _judge_harness import judged, start_server
    from tensorquill import evidence as ev

    records = ORDER_CASE["records"]
    run_id = records[0]["run_id"]
    last = records[-1]["step"]
    store = tmp_path / "store"
    server = start_server(store, "--flush-seconds", "0.2")
    try:
        for column in ("layers_json", "moe_stats_json"):
            # Protocol 4's layout: the statistics as JSON text (the case's layer spike is in `layers_json`).
            schema = pa.schema(_base_fields() + [pa.field(column, pa.string())])
            rows = [{"schema_version": 1, **_identity(record, record["step"]),
                     column: json.dumps(record["layers"]) if column == "layers_json" else None} for record in records]
            refused = put(server, run_id, pa.RecordBatch.from_pylist(rows, schema=schema), len(records))
            assert isinstance(refused, pa.ArrowInvalid), refused
            typed = column.removesuffix("_json")
            assert f"column `{column}`" in str(refused) and f"`{typed}`" in str(refused), refused
            assert parts(store, run_id) == [], "nothing of a refused batch is stored"
        assert put(server, run_id, batch_v5(records), len(records))["end_byte_offset"] == len(records)
        deadline = time.monotonic() + 30
        while not judged(store, run_id, {0: last}) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert judged(store, run_id, {0: last})
    finally:
        server.terminate()
    report = ev.read_server_report(store / "runs" / run_id / "rank=0")["report"]
    want = ORDER_CASE["expect"]["python"]
    assert [(i["kind"], i["step"]) for i in report["incidents"]] == [(i["kind"], i["step"]) for i in want["incidents"]]
    assert {k: report["kind_checks"][k]["value"] for k in want["kind_checks"] if k in report["kind_checks"]} == \
        {k: v for k, v in want["kind_checks"].items() if k in report["kind_checks"]}
    stored = parts(store, run_id)
    sent = proven(run_id, batch_v5(records), len(records))[0].schema
    assert len(stored) >= 1 and all(pq.read_schema(part).equals(sent, check_metadata=False) for part in stored)
