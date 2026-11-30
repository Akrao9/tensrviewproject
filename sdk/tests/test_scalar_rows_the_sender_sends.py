"""The sender's rows for `scalars` (AQ5-D7), through `rows_to_send`, which needs pyarrow.

Lane 4H added this file on Nov 30, 2026. The test below is copied unchanged from `test_incident_scalar_context.py`,
whose module is skipped without the server binary although this test does not run it. Kept apart from
`test_incident_scalar_context_in_python.py` because it needs pyarrow: without pyarrow it is skipped, and with
pyarrow it needs no server binary.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip("pyarrow")

from tensorquill.flight import _plain, flight_schema, row_to_record, rows_to_send  # noqa: E402

HUGE = 10**400


def _record(step: int, **fields: Any) -> dict[str, Any]:
    return {"schema_version": 1, "run_id": "ar1", "rank": 0, "attempt": 1, "step": step, **fields}


def _back(record: dict[str, Any]) -> dict[str, Any]:
    return {"ts": None, "grad_norm": None, **record}


def _pairs(column: Any) -> Any:
    return None if column is None else {k: _plain(v) for k, v in column}


def test_d7_an_overflow_and_a_name_arrow_refuses_are_counted_in_moved_and_a_text_is_not():
    records = [_record(1, scalars={"loss": HUGE, "acc": 0.5}), _record(2, scalars={"l\ud800": 1.0, "acc": 0.5}),
               _record(3, scalars={"loss": "text", "acc": 0.5})]
    moved: list = []
    batch, steps, skipped = rows_to_send(records, flight_schema(), moved)
    assert steps == [1, 2, 3] and skipped == 0
    assert moved == [(1, "scalars"), (2, "scalars")]
    rows = batch.to_pylist()
    assert [_pairs(r["scalars"]) for r in rows] == [{"acc": 0.5}] * 3
    assert [json.loads(r["extra_json"]) for r in rows] == [
        {"scalars": {"loss": HUGE}}, {"scalars": {"l\ud800": 1.0}}, {"scalars": {"loss": "text"}}]
    assert [row_to_record(r) for r in rows] == [_back(r) for r in records]
