"""Helpers that several reader test files share, each written once.

Records written as a records file (`write`, `_capture`), the one row of a run listing (`only_row`), a
router that collapses at step 60 (`moe_records`), Rerun replaced by a recorder (`_rerun_recorder`), an
MCP tool's answer as an agent gets it (`call`), and two ways of reading a page (`flat`, `section`).
Nothing here is a test; the files that use a helper import it by the name it had there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import tensorquill
from tensorquill import mcp_server


def write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _capture(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def only_row(folder: Path) -> dict[str, Any]:
    (found,) = tensorquill.list_runs(folder)
    return found


def moe_records(steps: int = 120) -> list[dict]:
    """One router that collapses at step 60: `moe_imbalance` and `starved_experts` at the defaults."""
    out = []
    for s in range(steps):
        counts = [30, 30, 30, 30] if s < 60 else [118, 1, 1, 0]
        out.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
                    "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "moe": {"router": counts},
                    "moe_top_k": {"router": 1}})
    return out


def _rerun_recorder(monkeypatch) -> list[tuple[int | None, str, object]]:
    """Rerun replaced by a recorder of `(step, entity, value)` for each `rr.log`; the entity path
    escaping is Rerun's own rule for the characters these tests use (a `/` in a part is `\\/`)."""
    pytest.importorskip("numpy")
    logged: list[tuple[int | None, str, object]] = []
    now: list[int | None] = [None]
    rr = mock.MagicMock(name="rerun")
    rr.escape_entity_path_part.side_effect = lambda part: part.replace("\\", "\\\\").replace("/", "\\/")
    rr.set_time.side_effect = lambda _timeline, sequence: now.__setitem__(0, sequence)
    rr.Scalars.side_effect = lambda value: ("scalars", value)
    rr.log.side_effect = lambda entity, value, **_: logged.append((now[0], entity, value))
    blueprint = mock.MagicMock(name="rerun.blueprint")
    rr.blueprint = blueprint
    monkeypatch.setitem(sys.modules, "rerun", rr)
    monkeypatch.setitem(sys.modules, "rerun.blueprint", blueprint)
    return logged


def call(where: Path, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    reply = mcp_server.call_tool(mcp_server.Source(where), 1, {"name": name, "arguments": arguments or {}})
    assert reply["result"]["isError"] is False, reply
    return json.loads(reply["result"]["content"][0]["text"])


def flat(text: str) -> str:
    return " ".join(text.split())


def section(text: str, title: str) -> str:
    """One `## ` section of a page, to its next `## ` heading."""
    start = text.index(f"## {title}\n")
    end = text.find("\n## ", start + 1)
    return text[start:end if end != -1 else None]
