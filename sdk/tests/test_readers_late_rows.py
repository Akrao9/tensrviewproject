"""Rows a server did not store because their step was not newer (L30): `rows_not_newer` and
`late_steps_confirmed` on a rank's entry of `watchdog.json`, in the evidence, the listing, `compare`
and the MCP answers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

import tensorquill
from tensorquill import evidence as ev
from tensorquill import mcp_server
from tensorquill import runs as runs_module


# --------------------------------------------------------------------------------------------------
# Lane AE8: the readers' side of WAVE_AE_CONTRACT.md, sections 5 and 6.
#
# Section 6, rows not stored because their step was not newer (L30). A rank's entry in
# `watchdog.json` carries `rows_not_newer` and `late_steps_confirmed`, each only when above zero
# (`server/src/watchdog.rs` of lane AE1). The statuses here are written by hand in that shape.
# --------------------------------------------------------------------------------------------------


def call(where: Path, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    reply = mcp_server.call_tool(mcp_server.Source(where), 1, {"name": name, "arguments": arguments or {}})
    assert reply["result"]["isError"] is False, reply
    return json.loads(reply["result"]["content"][0]["text"])


# --- Section 6: rows not stored because their step was not newer (L30) --------------------------

ROWS_0, LATE_0 = 60, 12  # rank 0: the page's 60-row part
ROWS_1 = 7  # rank 1: rows not newer, none confirmed late


def page_sentence(rows: int, late: int) -> str:
    """WAVE_AE_CONTRACT.md, section 6, "What a reader says", with N and M put in."""
    text = (f"The server received {rows} row(s) whose step was not above a step it had already kept for their attempt,"
            f" and did not store them. A row sent again is counted again, so {rows} is not a number of steps lost. ")
    if late:
        text += (f"{late} distinct step(s) among them are confirmed to have arrived out of order inside one stored part,"
                 f" and are not stored. {late} is a lower bound: a late step that crosses a part boundary is not in it,"
                 f" so the same rows can give another {late} when the parts are cut elsewhere. ")
    else:
        text += "None is confirmed as a step that arrived out of order. "
    return text.rstrip() if late >= rows else text + "The other rows are not told apart from rows sent again."


def store(source: Path, run: str, entries: dict[int, dict[str, Any]] | None = None, ranks: int = 3) -> Path:
    """A run folder in a store at `source`, `ranks` ranks with current reports; `entries` adds keys
    to a rank's status entry (as lane AB5's test writes it)."""
    folder = source / "runs" / run
    rows: list[dict[str, Any]] = [{"rank": r, "attempt": 1, "last_step": 9} for r in range(ranks)]
    for entry in rows:
        parts = folder / f"rank={entry['rank']}" / "attempt=1"
        parts.mkdir(parents=True)
        (parts / "part-00000000-00000009.parquet").write_bytes(b"")
        (parts.parent / "incidents.json").write_text(json.dumps({
            "schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": entry["rank"],
            "attempt": 1, "last_step": 9, "steps": 10, "incidents": [], "checked": list(ev.SERVER_KINDS),
            "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN},
        }))
        entry.update((entries or {}).get(entry["rank"], {}))
    keys = ("dropped_rows", "dropped_row_keys", "rows_not_newer", "late_steps_confirmed")
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run, "summary": "active", "server_running": True,
        "written_at_ms": int(time.time() * 1000), "world_size": ranks, "missing_ranks": [], "incidents": [],
        "ranks": [{"phase": "train", "state": "active", "severity": None, "stream": "open", **e} for e in rows],
        "pauses": {}, "recommended_silent_seconds": None,
        # The carry names the counts too; a reader that summed it as well would count twice.
        "restart": [{"rank": e["rank"], **{k: e[k] for k in keys if k in e}} for e in rows],
    }))
    return folder


def late_entries() -> dict[int, dict[str, Any]]:
    return {0: {"rows_not_newer": ROWS_0, "late_steps_confirmed": LATE_0, "dropped_rows": 3, "dropped_row_keys": {"step": 3}},
            1: {"rows_not_newer": ROWS_1}}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    found = tmp_path / "store"
    store(found, "base")
    store(found, "after", late_entries())
    return found


def test_the_block_carries_both_counts_and_the_pages_sentence():
    status = {"ranks": [{"rank": 0, **late_entries()[0]}, {"rank": 1, **late_entries()[1]}, {"rank": 2}]}
    found = runs_module.rows_not_newer(status)
    assert found == {"rows": ROWS_0 + ROWS_1, "late_steps_confirmed": LATE_0,
                     "ranks": [{"rank": 0, "rows": ROWS_0, "late_steps_confirmed": LATE_0}, {"rank": 1, "rows": ROWS_1}],
                     "includes_replays": True, "note": page_sentence(ROWS_0 + ROWS_1, LATE_0)}
    one = runs_module.rows_not_newer({"ranks": [{"rank": 1, "rows_not_newer": ROWS_1}]})
    assert one["note"] == page_sentence(ROWS_1, 0) and "late_steps_confirmed" not in one
    assert "None is confirmed as a step that arrived out of order." in one["note"]


@pytest.mark.parametrize("entry", [
    {}, {"rows_not_newer": 0}, {"rows_not_newer": True}, {"rows_not_newer": "3"}, {"rows_not_newer": 2.0},
    {"rows_not_newer": -1}, {"late_steps_confirmed": 4}, {"rows_not_newer": None, "late_steps_confirmed": 4},
])
def test_a_status_without_a_count_above_zero_gives_no_block_and_never_raises(entry):
    assert runs_module.rows_not_newer({"ranks": [{"rank": 0, **entry}]}) is None
    for status in (None, {}, {"ranks": None}, {"ranks": ["x", {"rank": "0", "rows_not_newer": 3}]}):
        assert runs_module.rows_not_newer(status) is None


@pytest.mark.parametrize("late", [0, True, "5", 2.0, -3])
def test_a_late_count_that_is_not_a_count_above_zero_is_left_out(late):
    found = runs_module.rows_not_newer({"ranks": [{"rank": 0, "rows_not_newer": 9, "late_steps_confirmed": late}]})
    assert "late_steps_confirmed" not in found and found["note"] == page_sentence(9, 0)


def test_the_listing_row_and_its_text(source):
    """Fails before: no reader said these rows."""
    rows = {row["run_id"]: row for row in runs_module.list_runs(source)}
    after = rows["after"]
    assert after["rows_not_newer"]["rows"] == ROWS_0 + ROWS_1
    assert after["rows_not_newer"]["late_steps_confirmed"] == LATE_0
    assert after["dropped_rows"]["rows"] == 3  # not added to the rows dropped
    assert "rows_not_newer" not in rows["base"]
    text = runs_module.listing_text([after], source)
    assert f"after: {page_sentence(ROWS_0 + ROWS_1, LATE_0)} (rank 0: 60, 12 confirmed late, rank 1: 7)" in text


def test_compare_carries_the_block_and_its_line(source):
    result = tensorquill.compare_runs("base", "after", source=source)
    base, after = result["runs"]
    assert "rows_not_newer" not in base
    assert after["rows_not_newer"]["rows"] == ROWS_0 + ROWS_1 and after["rows_not_newer"]["late_steps_confirmed"] == LATE_0
    assert after["dropped_rows"]["rows"] == 3
    (line,) = [line for line in result["summary"].splitlines() if "B: The server received" in line]
    assert page_sentence(ROWS_0 + ROWS_1, LATE_0) in line
    one = tensorquill.compare_runs("base", "after", source=source, rank=1)["runs"][1]["rows_not_newer"]
    assert one == {"rows": ROWS_1, "ranks": [{"rank": 1, "rows": ROWS_1}], "includes_replays": True,
                   "note": page_sentence(ROWS_1, 0)}
    assert "rows_not_newer" not in tensorquill.compare_runs("base", "after", source=source, rank=2)["runs"][1]


def test_the_mcp_answers_carry_both_keys(source):
    where = source / "runs" / "after"
    status = call(where, "get_all_ranks_status")
    assert status["rows_not_newer"]["rows"] == ROWS_0 + ROWS_1 and status["rows_not_newer"]["late_steps_confirmed"] == LATE_0
    assert status["rows_not_newer"]["note"] == page_sentence(ROWS_0 + ROWS_1, LATE_0)
    assert status["dropped_rows"]["rows"] == 3
    per_rank = {entry["rank"]: entry for entry in status["per_rank"]}
    assert (per_rank[0]["rows_not_newer"], per_rank[0]["late_steps_confirmed"]) == (ROWS_0, LATE_0)
    assert per_rank[1]["rows_not_newer"] == ROWS_1 and "late_steps_confirmed" not in per_rank[1]
    assert "rows_not_newer" not in per_rank[2] and "late_steps_confirmed" not in per_rank[2]
    one = call(where, "get_all_ranks_status", {"rank": 0})["rank"]["rows_not_newer"]
    assert one == {"rows": ROWS_0, "late_steps_confirmed": LATE_0, "note": page_sentence(ROWS_0, LATE_0)}
    listed = call(where, "list_incidents", {"rank": 1})["rank"]["rows_not_newer"]
    assert listed == {"rows": ROWS_1, "note": page_sentence(ROWS_1, 0)}
    assert "rows_not_newer" not in call(where, "list_incidents", {"rank": 2})["rank"]
    rows = {row["run_id"]: row for row in call(where, "list_runs")["runs"]}
    assert rows["after"]["rows_not_newer"]["late_steps_confirmed"] == LATE_0 and "rows_not_newer" not in rows["base"]
    compared = call(where, "compare_runs", {"runs": ["base", "after"]})["runs"]
    assert compared[1]["rows_not_newer"]["rows"] == ROWS_0 + ROWS_1 and "rows_not_newer" not in compared[0]


def test_the_mcp_answers_bound_the_ranks(tmp_path):
    source = tmp_path / "store"
    many = mcp_server.PER_RANK_ROWS + 5
    store(source, "base")
    store(source, "after", {r: {"rows_not_newer": 2, "late_steps_confirmed": 1} for r in range(many)}, ranks=many)
    status = call(source / "runs" / "after", "get_all_ranks_status")
    assert status["rows_not_newer"]["rows"] == 2 * many and status["rows_not_newer"]["late_steps_confirmed"] == many
    assert len(status["rows_not_newer"]["ranks"]) == mcp_server.PER_RANK_ROWS and status["rows_not_newer"]["ranks_omitted"] == 5
    for answer in (call(source / "runs" / "after", "list_runs")["runs"],
                   call(source / "runs" / "after", "compare_runs", {"runs": ["base", "after"]})["runs"]):
        (found,) = [row["rows_not_newer"] for row in answer if "rows_not_newer" in row]
        assert found["ranks_omitted"] == 5


def test_a_status_without_the_keys_reads_as_the_same_run_with_them_taken_out(source):
    """A control: the two keys change nothing but their own key and line."""
    plain = source.parent / "plain"
    store(plain, "base")
    store(plain, "after", {0: {k: v for k, v in late_entries()[0].items() if k.startswith("dropped")}})
    a = json.loads(json.dumps(tensorquill.compare_runs("base", "after", source=source)).replace(str(source), "<S>"))
    b = json.loads(json.dumps(tensorquill.compare_runs("base", "after", source=plain)).replace(str(plain), "<S>"))
    a["runs"][1].pop("rows_not_newer")
    assert [line for line in a["summary"].splitlines() if "The server received" not in line] == b["summary"].splitlines()
    for result in (a, b):
        result.pop("written_at_ms"), result.pop("summary")
    assert a == b
    for tool, arguments in (("get_all_ranks_status", {}), ("get_all_ranks_status", {"rank": 0}),
                            ("list_incidents", {"rank": 0}), ("list_runs", {})):
        with_keys = json.dumps(call(source / "runs" / "after", tool, arguments)).replace(str(source), "<S>")
        without = json.dumps(call(plain / "runs" / "after", tool, arguments)).replace(str(plain), "<S>")
        with_keys = json.loads(with_keys)
        _drop_late(with_keys)
        assert _without_times(with_keys) == _without_times(json.loads(without)), tool


def _drop_late(value: Any) -> None:
    if isinstance(value, dict):
        for key in ("rows_not_newer", "late_steps_confirmed"):
            value.pop(key, None)
        for item in value.values():
            _drop_late(item)
    elif isinstance(value, list):
        for item in value:
            _drop_late(item)


def _without_times(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_times(v) for k, v in value.items() if k not in ("written_at_ms", "age_seconds", "seconds")}
    if isinstance(value, list):
        return [_without_times(v) for v in value]
    return value


def test_each_tool_description_says_what_each_number_is_and_is_not():
    tools = {tool["name"]: tool["description"] for tool in mcp_server.TOOLS}
    for name in ("list_incidents", "get_all_ranks_status", "list_runs", "compare_runs"):
        said = tools[name]
        assert "rows_not_newer" in said and "late_steps_confirmed" in said, name
        assert "a row sent again is counted again, so it is not a number of steps lost" in said, name
        assert "It is a lower bound: a late step that crosses a part boundary is not in it" in said, name
        assert "The other rows, if any, are not told apart from rows sent again." in said, name
        assert "Neither count is added to `dropped_rows`." in said, name
    assert "several_run_ids" in tools["list_runs"]
