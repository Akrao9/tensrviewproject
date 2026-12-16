"""The whole values through a live server: two ranks' labelled records written to a records folder (the folder route),
stored by the binary, judged by the judge, and the run's cross-rank object taken in by the intake with
`replica.whole_norms` beside the replica comparison. Then every reader of the run folder: the all-ranks view and its
printed lines, MCP `get_all_ranks_status`, and MCP `get_series` with `whole`, which combines the stored records
itself. Skipped without the binary or pyarrow, which fails CI's server job.
"""

from __future__ import annotations

import json

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_status, evidence_whole
from tensorquill import mcp_server

from _judge_harness import HAS_BINARY, HAS_PYARROW
from test_judge_cross_and_bad_parts import RUN, _looks, _wait, server  # noqa: F401
from test_judge_worker import _write

pytestmark = [
    pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"),
    pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built"),
]

LAUNCH = "e" * 32


def _records(rank: int, steps: range) -> list[dict]:
    """Rank 0 holds 8 of w's 12 elements, rank 1 the other 4; at step s their slices' norms are 3(s+1) and 4(s+1), so
    the whole is 5(s+1). b is unsharded, 2.0 on each."""
    out = []
    for step in steps:
        value = (3.0, 4.0)[rank] * (step + 1)
        record = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": 100 + rank, "step": step,
                  "ts": float(step), "loss": 1.0, "grad_norms": {"w": value, "b": 2.0},
                  "grad_norm": (value * value + 4.0) ** 0.5}
        if step == 0:
            record["slices"] = {"v": 1, "launch": LAUNCH,
                                "params": {"w": {"local": (8, 4)[rank], "whole": 12, "ranks": [0, 1]}}}
        out.append(record)
    return out


def test_the_whole_values_go_through_the_intake_and_reach_every_reader_of_the_run_folder(server):  # noqa: F811
    _write(server.records, RUN, 0, _records(0, range(10)))
    _write(server.records, RUN, 1, _records(1, range(7)))
    server.start()
    _wait(lambda: server.stored_through(0, 9) and server.stored_through(1, 6), "both ranks stored")
    judge = server.judge()
    _looks(judge, lambda: (server.status().get("replica") or {}).get("whole_norms") is not None, "the whole values")
    block = server.status()["replica"]["whole_norms"]
    assert server.status()["replica"]["made_with"]["whole_norms"] == evidence_whole.WHOLE_VERSION
    (group,) = block["groups"]
    assert group["step"] == 6 and group["params"]["w"]["grad_norm"] == {"whole": 35.0, "by_rank": {"0": 21.0, "1": 28.0},
                                                                        "slice": True}
    assert group["grad_norm"]["whole"] == pytest.approx((35.0 ** 2 + 4.0) ** 0.5)
    assert [(e["why"], e["ranks"], e["through_step"]) for e in block["not_checked"]] == [("not_yet", [1], 6)]

    run = server.store / "runs" / RUN
    view = ev.all_ranks_evidence(run)
    assert view["whole_norms"] == block
    text = ev.incident_summary(view)
    assert "Whole norms (ranks 0, 1, slices combined): step 6, whole gradient norm" in text
    assert "Whole norms not checked at step 9 (rank 1):" in text
    assert mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["whole_norms"] == block

    # Each rank's stored report says its own norms are slices, and its evidence read from the store says so.
    look = ev.read_server_report(run / "rank=0")
    assert look["report"]["slices"]["ranks"] == [0, 1] and look["report"]["slices"]["parameters"] == 1
    rank_evidence = evidence_status._report_evidence(run / "rank=0", look, server.status())
    assert "Slices: the gradient and weight norms of the 1 sharded parameter here are each over this rank's slice" in \
        ev.incident_summary(rank_evidence)

    # A judge started again reads each rank from its first part, so the label (on the first record only) is still
    # read, and the block follows the steps written since.
    _write(server.records, RUN, 0, _records(0, range(10, 13)), mode="a")
    _write(server.records, RUN, 1, _records(1, range(7, 13)), mode="a")
    _wait(lambda: server.stored_through(0, 12) and server.stored_through(1, 12), "the new steps stored")
    again = server.judge()
    _looks(again, lambda: ((server.status().get("replica") or {}).get("whole_norms") or {"groups": [{}]})[
        "groups"][0].get("step") == 12, "the block at step 12")
    newer = server.status()["replica"]["whole_norms"]
    assert newer["not_checked"] == [] and newer["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 65.0

    series = mcp_server.get_series(mcp_server.Source(run), {"name": "w", "whole": True})
    (one,) = series["groups"]
    assert one["ranks"] == [0, 1] and one["steps"] == list(range(13))
    assert one["values"]["grad_norm"] == [5.0 * (s + 1) for s in range(13)]
    assert one["by_rank"] == {"0": [3.0 * (s + 1) for s in range(13)], "1": [4.0 * (s + 1) for s in range(13)]}
    assert series["not_checked"] == []
    total = mcp_server.get_series(mcp_server.Source(run / "rank=1"), {"name": "grad_norm", "whole": True})
    assert total["groups"][0]["values"]["grad_norm"][-1] == pytest.approx((65.0 ** 2 + 4.0) ** 0.5)
    assert json.dumps(series)


def test_whole_series_of_a_single_capture_file_is_refused_with_what_to_open(tmp_path):
    path = tmp_path / "solo.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _records(0, range(3))), encoding="utf-8")
    with pytest.raises(mcp_server.ToolError, match="run folder"):
        mcp_server.get_series(mcp_server.Source(path), {"name": "w", "whole": True})
