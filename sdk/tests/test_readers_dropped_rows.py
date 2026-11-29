"""The rows a server dropped (`dropped_rows` and `dropped_row_keys` on a rank's entry of `watchdog.json`):
in the listing's row and its printed notes and in the MCP tools, said to be an upper bound, and named
for why they were dropped (a null key, or a `schema_version` the server does not support).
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
from tensorquill import runs
from tensorquill import runs as runs_module


# --------------------------------------------------------------------------------------------------
# Lane Z5 (wave SDK-22): the run listing and the MCP server, one test or more for each row it
# fixes.
#
# - L22: the rows the server dropped for a null key (`dropped_rows`, `dropped_row_keys` on a rank's
#   entry of `watchdog.json`) are in the listing's row, its printed notes, and the MCP tools
#   `list_runs` and `get_all_ranks_status`, said to be an upper bound. A rank that dropped none
#   reads as before.
#   Fail before (on 89bef4e): the row, MCP and description tests failed on behaviour (`KeyError:
#   'dropped_rows'`, the printed note missing, the description without it); the six cases of
#   `test_l22_a_count_that_is_not_a_count_is_left_out` failed only because `runs.dropped_rows` did
#   not exist (`AttributeError`), not on behaviour, and the bounded-answer test was added after the
#   first run. The controls (`..._reads_as_before`, `..._dropped_none_...`) pass on both.
#
# The records and the store folders are built here (the status by hand, from the shape
# `server/src/watchdog.rs` writes near line 1363), so nothing depends on another lane's test file.
# --------------------------------------------------------------------------------------------------


def only_row(folder: Path) -> dict[str, Any]:
    (found,) = tensorquill.list_runs(folder)
    return found


# --- L22: the rows the server dropped -----------------------------------------------------------

STORE_RUN = "z5store"


def store(tmp_path: Path, drops: dict[int, Any] | None = None, run: str = STORE_RUN) -> Path:
    """A run folder in a store, two ranks with current reports. `drops` puts a rank's
    `dropped_row_keys` (a dict) on its status entry, with `dropped_rows` its total, as
    `watchdog.rs` writes them; a value that is not a dict is written as the total alone."""
    folder = tmp_path / "store" / "runs" / run
    entries = [{"rank": 0, "attempt": 1, "last_step": 9}, {"rank": 1, "attempt": 1, "last_step": 9}]
    for entry in entries:
        parts = folder / f"rank={entry['rank']}" / "attempt=1"
        parts.mkdir(parents=True)
        (parts / "part-00000000-00000009.parquet").write_bytes(b"")
        (parts.parent / "incidents.json").write_text(json.dumps({
            "schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": entry["rank"],
            "attempt": 1, "last_step": 9, "steps": 10, "incidents": [], "checked": list(ev.SERVER_KINDS),
            "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN},
        }))
        keys = (drops or {}).get(entry["rank"])
        if isinstance(keys, dict):
            entry["dropped_rows"] = sum(keys.values())
            entry["dropped_row_keys"] = keys
        elif keys is not None:
            entry["dropped_rows"] = keys
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run, "summary": "active", "server_running": True,
        "written_at_ms": int(time.time() * 1000), "world_size": 2, "missing_ranks": [], "incidents": [],
        "ranks": [{"phase": "train", "state": "active", "severity": None, "stream": "open", **e} for e in entries],
        "pauses": {}, "recommended_silent_seconds": None,
        # The carry state names the counts too; a reader that summed it as well would count twice.
        "restart": [{"rank": e["rank"], "dropped_rows": e.get("dropped_row_keys", {})} for e in entries],
    }))
    return folder


def test_l22_the_listing_row_has_the_dropped_rows_by_rank_and_key(tmp_path):
    store(tmp_path, {0: {"step": 2, "run_id": 1}, 1: {"step": 4}})
    found = only_row(tmp_path / "store")
    dropped = found["dropped_rows"]
    assert dropped["rows"] == 7
    assert dropped["by_key"] == {"run_id": 1, "step": 6}
    assert dropped["ranks"] == [{"rank": 0, "rows": 3, "by_key": {"run_id": 1, "step": 2}},
                                {"rank": 1, "rows": 4, "by_key": {"step": 4}}]
    assert dropped["upper_bound"] is True and "sent again" in dropped["note"]


def test_l22_the_printed_listing_says_the_count_is_an_upper_bound(tmp_path):
    store(tmp_path, {1: {"step": 4}})
    rows = tensorquill.list_runs(tmp_path / "store")
    text = runs_module.listing_text(rows, tmp_path / "store")
    (line,) = [line for line in text.splitlines() if "dropped" in line]
    assert line.startswith(f"{STORE_RUN}: ") and "at most 4 rows" in line and "rank 1: 4" in line
    assert "upper bound" in line and "sent again" in line


def test_l22_a_run_that_dropped_no_row_reads_as_before(tmp_path):
    clean = only_row(store(tmp_path / "a").parent.parent)
    assert "dropped_rows" not in clean
    text = runs_module.listing_text([clean], tmp_path)
    assert "dropped" not in text
    # One rank's drops change the row by that key alone.
    some = only_row(store(tmp_path / "b", {1: {"step": 4}}).parent.parent)
    assert {k: v for k, v in some.items() if k not in ("dropped_rows", "path")} == \
        {k: v for k, v in clean.items() if k != "path"}


@pytest.mark.parametrize("bad", ["3", -2, True, 0, None, 2.5])
def test_l22_a_count_that_is_not_a_count_is_left_out(tmp_path, bad):
    folder = store(tmp_path, {0: bad} if bad is not None else None)
    status = json.loads((folder / "watchdog.json").read_text())
    status["ranks"][1]["dropped_row_keys"] = {"step": bad, "x": "y"} if bad is not None else []
    (folder / "watchdog.json").write_text(json.dumps(status))
    assert "dropped_rows" not in only_row(tmp_path / "store")
    assert runs_module.dropped_rows(status) is None
    assert runs_module.dropped_rows({"ranks": "no"}) is None and runs_module.dropped_rows(None) is None


def test_l22_a_total_with_no_keys_is_still_counted(tmp_path):
    store(tmp_path, {0: 5})
    dropped = only_row(tmp_path / "store")["dropped_rows"]
    assert dropped["rows"] == 5 and dropped["ranks"] == [{"rank": 0, "rows": 5}] and "by_key" not in dropped


def test_l22_the_mcp_list_runs_row_has_the_count(tmp_path):
    store(tmp_path, {0: {"step": 2}})
    answer = mcp_server.list_runs(mcp_server.Source(tmp_path / "store" / "runs" / STORE_RUN), {})
    (listed,) = answer["runs"]
    assert listed["dropped_rows"]["rows"] == 2 and listed["dropped_rows"]["upper_bound"] is True


def test_l22_the_mcp_all_ranks_status_has_the_count_for_the_run_and_each_rank(tmp_path):
    folder = store(tmp_path, {0: {"step": 2, "run_id": 1}})
    source = mcp_server.Source(folder)
    answer = mcp_server.get_all_ranks_status(source, {})
    assert answer["dropped_rows"]["rows"] == 3 and "sent again" in answer["dropped_rows"]["note"]
    per_rank = {entry["rank"]: entry for entry in answer["per_rank"]}
    assert per_rank[0]["dropped_rows"] == 3 and "dropped_rows" not in per_rank[1]
    one = mcp_server.get_all_ranks_status(source, {"rank": 0})
    assert one["dropped_rows"]["rows"] == 3
    assert one["rank"]["dropped_rows"] == {"rows": 3, "by_key": {"run_id": 1, "step": 2}}
    assert "dropped_rows" not in mcp_server.get_all_ranks_status(source, {"rank": 1})["rank"]


def test_l22_the_mcp_list_incidents_of_one_rank_has_its_count(tmp_path):
    folder = store(tmp_path, {1: {"step": 4}})
    answer = mcp_server.list_incidents(mcp_server.Source(folder), {"rank": 1})
    assert answer["rank"]["dropped_rows"] == {"rows": 4, "by_key": {"step": 4}}
    assert "dropped_rows" not in mcp_server.list_incidents(mcp_server.Source(folder), {"rank": 0})["rank"]


def test_l22_the_mcp_answers_of_a_run_that_dropped_none_are_as_before(tmp_path):
    folder = store(tmp_path)
    source = mcp_server.Source(folder)
    status = mcp_server.get_all_ranks_status(source, {})
    assert "dropped_rows" not in status and all("dropped_rows" not in e for e in status["per_rank"])
    assert "dropped_rows" not in mcp_server.list_incidents(source, {"rank": 0})["rank"]
    assert "dropped_rows" not in mcp_server.list_runs(source, {})["runs"][0]


def test_l22_a_large_run_whose_every_rank_dropped_rows_has_a_bounded_answer(tmp_path):
    # A null key usually hits every rank: the answers list the ranks up to `PER_RANK_ROWS` and
    # count the rest, through the server's own path (`call_tool`, which cuts what does not fit).
    many = mcp_server.PER_RANK_ROWS + 36
    folder = tmp_path / "store" / "runs" / STORE_RUN
    folder.mkdir(parents=True)
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": STORE_RUN, "summary": "active", "written_at_ms": int(time.time() * 1000),
        "world_size": many, "missing_ranks": [], "incidents": [], "pauses": {},
        "ranks": [{"rank": r, "state": "active", "stream": "open", "attempt": 1, "last_step": 9,
                   "dropped_rows": 2, "dropped_row_keys": {"step": 2}} for r in range(many)],
    }))
    source = mcp_server.Source(folder)
    for tool, arguments in (("get_all_ranks_status", {}), ("list_runs", {})):
        reply = mcp_server.call_tool(source, 1, {"name": tool, "arguments": arguments})
        assert reply["result"]["isError"] is False, reply
        answer = json.loads(reply["result"]["content"][0]["text"])
        assert "truncated" not in answer, answer.get("truncated")
        dropped = answer["dropped_rows"] if tool == "get_all_ranks_status" else answer["runs"][0]["dropped_rows"]
        assert dropped["rows"] == 2 * many and dropped["by_key"] == {"step": 2 * many}
        assert len(dropped["ranks"]) == mcp_server.PER_RANK_ROWS and dropped["ranks_omitted"] == 36
    one = mcp_server.get_all_ranks_status(source, {"rank": many - 1})
    assert one["rank"]["dropped_rows"] == {"rows": 2, "by_key": {"step": 2}}


def test_l22_the_tool_descriptions_say_the_count_is_an_upper_bound():
    tools = {tool["name"]: tool["description"] for tool in mcp_server.TOOLS}
    for name in ("list_runs", "get_all_ranks_status"):
        assert "dropped_rows" in tools[name] and "upper bound" in tools[name], name


# --------------------------------------------------------------------------------------------------
# Where the lanes of wave AA meet, on the tree that holds all of them.
#
# Lane AA3's server now drops a row whose `schema_version` it does not support and counts it under
# `unsupported_schema_version`, beside the rows it drops for a null key. Lane Z5's reader of that
# count (`runs.dropped_rows`) said every dropped row had a null key, and neither lane could change the
# other's file.
#
# Fail before (the trial tree without the change in `runs.py`): the note and the listing's line say
# "null key" of rows that were dropped for their schema version.
# --------------------------------------------------------------------------------------------------


def _status(keys: dict) -> dict:
    return {"ranks": [{"rank": 0, "dropped_rows": sum(keys.values()), "dropped_row_keys": keys}]}


def test_rows_dropped_for_their_schema_version_are_not_called_null_keys():
    dropped = runs.dropped_rows(_status({"step": 2, "unsupported_schema_version": 3}))
    assert dropped["rows"] == 5 and dropped["by_key"] == {"step": 2, "unsupported_schema_version": 3}
    assert "schema version" in dropped["note"] and dropped["upper_bound"] is True
    text = runs._dropped_text(dropped)
    assert "with a null key or an unsupported schema version" in text
    assert "by reason: step 2, unsupported_schema_version 3" in text and "by null key" not in text


def test_a_run_that_dropped_rows_for_null_keys_alone_reads_as_before():
    dropped = runs.dropped_rows(_status({"step": 2}))
    assert dropped["note"] == runs.DROPPED_ROWS_NOTE
    text = runs._dropped_text(dropped)
    assert "with a null key and stored none of them" in text and "by null key: step 2" in text
    assert "schema version" not in text
