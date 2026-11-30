"""The store's part reader, as the Python judge will read a rank (contract J2): parts of both row layouts are read,
and a `scalars-*` object is never judged as a training step.

Lane 4H added this file on Nov 30, 2026. The server's Rust part reader held these rules for its detectors
(`storage.rs`, `protocol5_layout.rs`, `scalar_rows.rs`); for Python they were held only in part, by tests that wait
on the server's report. The store here is written by hand, as the server lays it out (`runs/<run_id>/rank=<n>/
attempt=<n>/`): a protocol 4 part (statistics as JSON text), a protocol 5 part (typed columns) and a `scalars-*`
object of scalar-only records at steps the parts also hold. Kept apart from the other holders because writing and
reading Parquet needs pyarrow: without it every test here is skipped; with it no server binary is needed.

Not held: that the reader leaves `probe_maps` and `probe_histograms` undecoded, as the Rust reader did
(`NOT_REPLAYED`). Python's reader decodes them back into `probe` at commit 9cf4507; whether the judge should skip
them is the judge's lane's to decide (J2).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from tensorquill import evidence, flight  # noqa: E402

RUN = "mixed"


def _records(steps, attempt: int = 1) -> list[dict]:
    layers = {"model.layers.2": {"mean": 0.0, "std": 1.0, "abs_max": 3.0, "zero_frac": 0.0},
              "model.layers.10": {"mean": 0.0, "std": 1.5, "abs_max": 4.0, "zero_frac": 0.0}}
    return [{"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": attempt, "step": s, "ts": float(s),
             "grad_norm": "nan" if s == 5 else 1.0, "lr": [0.01], "layers": copy.deepcopy(layers),
             "scalars": {"loss": 2.0 - s / 100}} for s in steps]


def _v4_schema():
    return pa.schema([pa.field("schema_version", pa.int32()), pa.field("run_id", pa.string()),
                      pa.field("rank", pa.int32()), pa.field("attempt", pa.int64()), pa.field("step", pa.int64()),
                      pa.field("ts", pa.float64()), pa.field("grad_norm", pa.float64()),
                      pa.field("layers_json", pa.string()), pa.field("moe_stats_json", pa.string()),
                      pa.field("probe_json", pa.string()), pa.field("extra_json", pa.string())])


def _v4_row(record: dict) -> dict:
    """Protocol 4's row: the statistics as JSON text, the rest in `extra_json`."""
    extra = {k: v for k, v in record.items()
             if k not in ("schema_version", "run_id", "rank", "attempt", "step", "ts", "grad_norm", "layers")}
    return {"schema_version": record["schema_version"], "run_id": record["run_id"], "rank": record["rank"],
            "attempt": record["attempt"], "step": record["step"], "ts": record["ts"], "grad_norm": record["grad_norm"],
            "layers_json": json.dumps(record["layers"], separators=(",", ":")), "moe_stats_json": None,
            "probe_json": None, "extra_json": json.dumps(extra, separators=(",", ":"))}


def _write(path: Path, rows: list[dict], schema) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_batches([pa.RecordBatch.from_pylist(rows, schema=schema)]), path)


@pytest.fixture()
def store(tmp_path: Path) -> tuple[Path, list[dict], list[dict]]:
    run = tmp_path / "runs" / RUN
    folder = run / "rank=0" / "attempt=1"
    old, new = _records(range(0, 4)), _records(range(4, 12))
    _write(folder / "part-00000000-00000003.parquet", [_v4_row(r) for r in old], _v4_schema())
    _write(folder / "part-00000004-00000011.parquet", [flight.record_to_row(r) for r in new], flight.flight_schema())
    scalar = [{"schema_version": 2, "run_id": RUN, "rank": 0, "attempt": 1, "step": step, "record": "scalars",
               "seq": seq, "scalars": {"eval/loss": 1.5 + seq}} for seq, step in enumerate((5, 6))]
    _write(folder / "scalars-00000000-00000001.parquet", [flight.record_to_row(r) for r in scalar], flight.flight_schema())
    return run, old + new, scalar


def test_parts_of_both_layouts_are_read_and_the_scalars_object_is_not_listed(store):
    run, training, _ = store
    listed = evidence._parquet_parts(run / "rank=0", rank=0)
    assert [p.name for p in listed] == ["part-00000000-00000003.parquet", "part-00000004-00000011.parquet"]
    assert evidence.load_records(run) == training


def test_the_scalars_object_is_read_only_by_a_reader_of_series(store):
    run, training, scalar = store
    listed = evidence._parquet_parts(run / "rank=0", rank=0, scalars=True)
    assert [p.name for p in listed][-1] == "scalars-00000000-00000001.parquet"
    mixed = evidence.load_records(run, scalars=True, all_attempts=True)
    kept, apart = evidence.set_apart_scalars(mixed)
    assert kept == training and [r["seq"] for r in apart] == [0, 1]
    # Handed to the detectors with the training records, they are set apart, not judged as steps 5 and 6 again.
    assert [(i["kind"], i["step"]) for i in evidence.build_evidence(mixed)["incidents"]] == [("non_finite", 5)]


def test_the_store_is_judged_as_its_training_records_alone(store):
    """No `repeated_steps` at steps 5 and 6, where the scalar-only records sit beside the training records: the
    one incident is the NaN gradient at step 5, read from the protocol 5 part."""
    run, training, _ = store
    from_store = evidence.build_evidence(run, rank=0)
    alone = evidence.build_evidence(training)
    assert [(i["kind"], i["step"]) for i in from_store["incidents"]] == [("non_finite", 5)]
    assert from_store["incidents"] == alone["incidents"] and from_store.get("not_checked") == alone.get("not_checked")
    # The kinds read from the parts are judged alike. The two read from the server's progress status are not: a
    # store without its watchdog.json has no status, which a store reads as unavailable.
    liveness = ("job_stalled", "rank_silent")
    assert {k: c for k, c in from_store["kind_checks"].items() if k not in liveness} == {
        k: c for k, c in alone["kind_checks"].items() if k not in liveness}
    assert {from_store["kind_checks"][k]["value"] for k in liveness} == {"unavailable"}
    assert {alone["kind_checks"][k]["value"] for k in liveness} == {"not_configured"}
