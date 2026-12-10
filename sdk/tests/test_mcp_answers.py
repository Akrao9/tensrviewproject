"""What the MCP tools answer, beside what the evidence holds: a capture's run manifest read at every call,
`head_trends`, one rank's answer from that rank's records, progress after a resume, the follow-up calls
of `get_incident`, the tool text's count of kinds and another rank read from a store.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

import tensorquill
from tensorquill import compact as compact_module
from tensorquill import compact, mcp_server
from tensorquill import evidence as ev
from tensorquill import mcp_server
from tensorquill import mcp_render
from tensorquill import mcp_source

from test_mcp_server import store  # noqa: F401  (a fixture: a run folder of two ranks, written by hand)

from _reader_helpers import _capture, write


# --------------------------------------------------------------------------------------------------
# Lane Y3 (wave Y): the run listing, `compare` and the MCP server, one test or more for each row
# it fixes.
#
# - XC7: the MCP server reads a capture's run manifest at every call, so one written or replaced
#   after the first query is seen.
# - L15, the MCP half: `list_incidents` gives the evidence's `head_trends` when it has them.
#
# The records are built here, so nothing depends on another lane's test file.
# --------------------------------------------------------------------------------------------------


RUN = "lane-y3"
PAD = "x" * 20_000  # a row of about 20 KB, so a few dozen rows pass the listing's last megabyte


def row(step: int, *, rank: int = 0, attempt: int = 1, run: str = RUN, ts: float | None = None,
        pad: bool = False, head: bool = False) -> dict[str, Any]:
    found: dict[str, Any] = {
        "schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step,
        "ts": 1_000.0 + step if ts is None else ts, "layers": {}, "grad_norm": 1.0, "grad_norms": {"w": 1.0},
        "lr": [0.1],
    }
    if head:
        found["probe"] = {"head": {"module": "lm_head", "norm": 10.0 + step, "mean": 0.1, "log_z": 3.0, "gap": 0.0,
                                   "gap_relative": 0.0, "positions": 8}}
    if pad:
        found["pad"] = PAD
    return found


def manifest(folder: Path, run: str = RUN, **fields: Any) -> Path:
    path = folder / f"{run}.run.json"
    path.write_text(json.dumps({"schema_version": 1, "run_id": run, "project": "p", "name": run,
                                "created_at": "2026-11-20T10:00:00Z", **fields}), encoding="utf-8")
    return path


# --- XC7 ----------------------------------------------------------------------------------------


def test_xc7_a_manifest_written_after_the_first_query_is_seen(tmp_path, monkeypatch):
    path = write(tmp_path / f"{RUN}.rank0.jsonl", [row(step) for step in range(10)])
    source = mcp_server.Source(path)
    assert source.open(None)["evidence"]["run"]["project"] == "uncategorized"
    built = []
    real = mcp_server.build_evidence
    monkeypatch.setattr(mcp_source, "build_evidence", lambda *a, **k: built.append(1) or real(*a, **k))
    stamp = path.stat()
    manifest(tmp_path, project="granite", name="baseline")
    assert source.open(None)["evidence"]["run"] == {"project": "granite", "name": "baseline", "run_id": RUN}
    # Replaced by a rename, as `write_manifest` writes it.
    scratch = tmp_path / "scratch.json"
    scratch.write_text(json.dumps({"run_id": RUN, "project": "llama", "name": "after"}), encoding="utf-8")
    os.replace(scratch, tmp_path / f"{RUN}.run.json")
    assert source.open(None)["evidence"]["run"]["project"] == "llama"
    assert source.capture_evidence(path, 0)["run"]["name"] == "after"
    (tmp_path / f"{RUN}.run.json").unlink()
    assert source.open(None)["evidence"]["run"]["project"] == "uncategorized"
    # The records did not change, so the detectors did not run again.
    assert (path.stat().st_mtime_ns, path.stat().st_size) == (stamp.st_mtime_ns, stamp.st_size)
    assert built == []


# --- L15 ----------------------------------------------------------------------------------------


def test_l15_list_incidents_gives_the_head_trends_of_a_capture(tmp_path):
    path = write(tmp_path / f"{RUN}.rank0.jsonl", [row(step, head=True) for step in range(10)])
    source = mcp_server.Source(path)
    answer = mcp_server.list_incidents(source, {})
    expected = ev.head_logit_trends(ev.load_records(path))
    assert expected is not None and answer["head_trends"] == expected
    # Through the protocol too, as an agent reads it.
    reply = mcp_server.call_tool(source, 1, {"name": "list_incidents", "arguments": {}})
    assert json.loads(reply["result"]["content"][0]["text"])["head_trends"] == expected


@pytest.mark.parametrize("compact", [False, True])
def test_l15_list_incidents_gives_the_head_trends_of_an_evidence_file(tmp_path, compact):
    path = write(tmp_path / f"{RUN}.rank0.jsonl", [row(step, head=True) for step in range(10)])
    evidence = ev.build_evidence(path)
    if compact:
        target = compact_module.write_compact(evidence, path.with_suffix(".evidence.compact.json"))
    else:
        target = ev.write_evidence(evidence, path.with_suffix(".evidence.json"))
    answer = mcp_server.list_incidents(mcp_server.Source(target), {})
    assert answer["head_trends"] == evidence["head_trends"]


def test_l15_no_head_trends_key_where_the_evidence_has_none(tmp_path):
    path = write(tmp_path / f"{RUN}.rank0.jsonl", [row(step) for step in range(10)])
    assert "head_trends" not in mcp_server.list_incidents(mcp_server.Source(path), {})


# --------------------------------------------------------------------------------------------------
# Lane U7 (Nov 19, 2026): the readers of `evidence.py`, `evidence_system.py`, `mcp_server.py`
# and `trigger.py` where the audit of the code found no report, a wrong report, or a report an
# agent cannot parse. Each test failed on `main` at 1767a4a and passes with the lane's fix.
#
# Only the tests marked with `RUST` need the server binary (`TENSORQUILL_SERVER_BIN`); the
# others run without it. Nothing here sends to a webhook or starts any command but a shell
# `printf` into a file in the test's own temporary folder.
# --------------------------------------------------------------------------------------------------


# --- 2. MCP answers a rank from that rank's records ---------------------------------------------

ROUTER = "blocks.0.router"


def _two_rank_capture(path: Path, steps: int = 3) -> Path:
    """Expert 1 gets every one of 100 assignments on rank 0 and none on rank 1."""
    rows = []
    for step in range(steps):
        rows.append({"run_id": "m", "rank": 0, "step": step, "moe": {ROUTER: [100, 0, 0, 0]}, "moe_top_k": {ROUTER: 1}})
        rows.append({"run_id": "m", "rank": 1, "step": step, "moe": {ROUTER: [0, 50, 25, 25]}, "moe_top_k": {ROUTER: 1}})
    return _capture(path, rows)


def test_every_evidence_file_says_which_rank_it_judged(tmp_path):
    capture = _two_rank_capture(tmp_path / "x.jsonl")
    assert tensorquill.build_evidence(capture, rank=1)["rank"] == 1
    assert tensorquill.build_evidence([{"step": 0, "grad_norm": 1.0}])["rank"] == 0
    assert tensorquill.build_evidence([], rank=3)["rank"] == 3
    # The compact file keeps it.
    written = compact.write_compact(tensorquill.build_evidence(capture, rank=1), tmp_path / "y.evidence.json")
    assert json.loads(written.read_text())["rank"] == 1


def test_rank_1_is_never_answered_with_rank_0s_saved_samples(tmp_path):
    capture = _two_rank_capture(tmp_path / "x.jsonl")
    rank0 = tensorquill.build_evidence(capture, rank=0)
    own = mcp_server.get_series(mcp_server.Source(capture), {"name": ROUTER, "rank": 1, "expert": 1})
    assert own["rank"] == 1 and own["values"]["expert_share"] == [0.0, 0.0, 0.0]

    full = ev.write_evidence(rank0, tmp_path / "x.evidence.json")
    beside = mcp_server.get_series(mcp_server.Source(full), {"name": ROUTER, "rank": 1, "expert": 1})
    # main: [1.0, 1.0, 1.0], labelled rank 1, from rank 0's samples in the file.
    assert beside["rank"] == 1 and beside["values"]["expert_share"] == [0.0, 0.0, 0.0]
    assert beside["values"] == own["values"] and "judged rank 0" in beside["evidence_file"]
    # Rank 0, the rank the file judged: its own samples, as before, with no note.
    zero = mcp_server.get_series(mcp_server.Source(full), {"name": ROUTER, "rank": 0, "expert": 1})
    assert zero["values"]["expert_share"] == [1.0, 1.0, 1.0] and "evidence_file" not in zero
    # Asked for no rank: the rank the file judged, not the lowest in the capture.
    rank1_file = ev.write_evidence(tensorquill.build_evidence(capture, rank=1), tmp_path / "x.evidence.json")
    unasked = mcp_server.get_series(mcp_server.Source(rank1_file), {"name": ROUTER, "expert": 1})
    assert unasked["rank"] == 1 and unasked["values"] == own["values"] and "evidence_file" not in unasked


def test_a_compact_files_flags_are_used_only_for_the_rank_it_judged(tmp_path):
    capture = _two_rank_capture(tmp_path / "x.jsonl", steps=6)
    rank0 = tensorquill.build_evidence(capture, rank=0)
    handed = compact.write_compact(rank0, capture.with_suffix(".evidence.json"), window=1)
    assert compact._omits(json.loads(handed.read_text())) is not None  # it left samples out
    own = mcp_server.get_series(mcp_server.Source(capture), {"name": ROUTER, "rank": 1})
    beside = mcp_server.get_series(mcp_server.Source(handed), {"name": ROUTER, "rank": 1})
    # main: rank 1's routing with rank 0's overloaded and dead counts at the steps the file kept.
    assert beside["values"] == own["values"] and "compact" not in beside
    assert "judged rank 0" in beside["evidence_file"]


def test_an_evidence_file_that_does_not_say_its_rank_is_not_taken_on_trust(tmp_path):
    capture = _two_rank_capture(tmp_path / "x.jsonl")
    older = tensorquill.build_evidence(capture, rank=0)
    del older["rank"]  # written before the key
    full = ev.write_evidence(older, tmp_path / "x.evidence.json")
    own = mcp_server.get_series(mcp_server.Source(capture), {"name": ROUTER, "rank": 1, "expert": 1})
    beside = mcp_server.get_series(mcp_server.Source(full), {"name": ROUTER, "rank": 1, "expert": 1})
    assert beside["values"] == own["values"] and "a rank it does not name" in beside["evidence_file"]
    # And another run's evidence for the same rank is not this run's either.
    other = {**tensorquill.build_evidence(capture, rank=1), "run_id": "another"}
    full = ev.write_evidence(other, tmp_path / "x.evidence.json")
    beside = mcp_server.get_series(mcp_server.Source(full), {"name": ROUTER, "rank": 1, "expert": 1})
    assert beside["values"] == own["values"] and "run 'another'" in beside["evidence_file"]


# --------------------------------------------------------------------------------------------------
# Lane V5 (Nov 19, 2026): the MCP server, the trigger's stall episodes and the TrainCheck
# import, where the two outside reviews found a wrong answer. Each test failed on `main` at
# 66b52d7 and passes with the lane's fix; the row it is for is in its name or docstring.
#
# Nothing here starts a process, opens a connection or sends anything. The tests that write
# Parquet parts need pyarrow and skip without it.
# --------------------------------------------------------------------------------------------------


def _row(step: int, *, rank: int = 0, attempt: int = 1, run: str = "r", **extra) -> dict:
    return {"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step,
            "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "scalars": {"loss": 2.0}, **extra}


def _write_parts(root: Path, records: list[dict], name: str | None = None) -> None:
    """Records as tensorquill-server lays them out: rank=<r>/attempt=<a>/part-<first>-<last>.parquet."""
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    from tensorquill.flight import records_to_batch

    groups: dict[tuple[int, int], list[dict]] = {}
    for record in records:
        groups.setdefault((record.get("rank", 0), record.get("attempt", 0)), []).append(record)
    for (rank, attempt), group in groups.items():
        directory = root / f"rank={rank}" / f"attempt={attempt}"
        directory.mkdir(parents=True, exist_ok=True)
        part = name or f"part-{group[0]['step']:08}-{group[-1]['step']:08}.parquet"
        pq.write_table(pa.Table.from_batches([records_to_batch(group)]), directory / part)


# --- E2 / CLI-07, the MCP half: progress after a resume is the run as it stands -------------------


def test_e2_mcp_progress_after_a_resume_is_the_resolved_records(tmp_path):
    """Steps 0, 1 and 10 of one attempt, then a new attempt resumed at step 1: the run as it
    stands is steps 0 and 1. main: `source.steps` said first 0, last 10, four records."""
    rows = [_row(0), _row(1), _row(10), _row(1, attempt=2)]
    capture = _capture(tmp_path / "r.jsonl", rows)
    listed = mcp_server.list_incidents(mcp_server.Source(capture), {})
    assert listed["source"]["steps"] == {"first": 0, "last": 1, "records": 2}
    # What was written before the resume is still said, apart and labelled as such.
    assert listed["source"]["steps_all_attempts"] == {"first": 0, "last": 10, "records": 4}
    # The same records resolve the same way for the detectors (`resolve_attempts`).
    assert [r["step"] for r in ev.resolve_attempts(rows)] == [0, 1]


def test_e2_a_run_with_one_attempt_says_no_more_than_before(tmp_path):
    capture = _capture(tmp_path / "r.jsonl", [_row(step) for step in range(5)])
    source = mcp_server.list_incidents(mcp_server.Source(capture), {})["source"]
    assert source["steps"] == {"first": 0, "last": 4, "records": 5} and "steps_all_attempts" not in source


# --- CLI-15: get_incident's follow-up calls name the rank -----------------------------------------


def test_cli15_look_next_names_the_rank_the_incidents_numbers_are_from(store):  # noqa: F811
    source = mcp_server.Source(store)
    found = mcp_server.get_incident(source, {"id": "grad_spike@40"})
    assert found["ranks"]["numbers_are_from_rank"] == 0
    assert all(call["arguments"].get("rank") == 0 for call in found["look_next"])  # main: no rank
    # Asked for rank 1, which shows the incident: its own series.
    asked = mcp_server.get_incident(source, {"id": "grad_spike@40", "rank": 1})
    assert all(call["arguments"].get("rank") == 1 for call in asked["look_next"])
    # Rank 1 alone has the non-finite layer, and its numbers are rank 1's.
    alone = mcp_server.get_incident(source, {"id": "non_finite@55"})
    assert all(call["arguments"].get("rank") == 1 for call in alone["look_next"])


def test_cli15_a_server_started_on_a_rank_folder_answers_get_incident_for_that_rank(store):  # noqa: F811
    found = mcp_server.get_incident(mcp_server.Source(store / "rank=1"), {"id": "grad_spike@40"})
    assert "rank 0's, not rank 1's" in found["ranks"]["note"]  # main: no note, as if no rank were asked
    assert all(call["arguments"].get("rank") == 1 for call in found["look_next"])


def test_cli15_on_a_capture_of_two_ranks_look_next_reads_the_rank_asked_for(tmp_path):
    rows = []
    for step in range(60):
        rows.append(_row(step, rank=0))
        rows.append(_row(step, rank=1, grad_norms={"w": 50.0 if step == 40 else 1.0}, grad_norm=50.0 if step == 40 else 1.0))
    capture = _capture(tmp_path / "r.jsonl", rows)
    source = mcp_server.Source(capture)
    listed = mcp_server.list_incidents(source, {"rank": 1})
    spike = next(i for i in listed["incidents"] if i["kind"] == "grad_spike")
    found = mcp_server.get_incident(source, {"id": spike["id"], "rank": 1})
    call = next(c for c in found["look_next"] if c["arguments"].get("kind") == "parameter")
    assert call["arguments"]["rank"] == 1
    # Followed as given, it reads rank 1's spike, not rank 0's flat series.
    series = mcp_server.get_series(source, call["arguments"])
    assert series["rank"] == 1 and series["over_range"]["grad_norm"]["max"] == 50.0


# --- CLI-24: the tool text's kind count is the registry's -----------------------------------------


def test_cli24_the_all_ranks_tool_text_counts_the_servers_kinds():
    text = next(t for t in mcp_server.TOOLS if t["name"] == "get_all_ranks_status")["description"]
    assert f"each rank's own {len(ev.SERVER_KINDS)} kinds" in text  # main: 25, with 26 kinds


def _moe_rows(rank: int, counts: list[int], steps: int = 3) -> list[dict]:
    return [{"schema_version": 1, "run_id": "m", "rank": rank, "attempt": 1, "step": step,
             "moe": {ROUTER: counts}, "moe_top_k": {ROUTER: 1}} for step in range(steps)]


def test_l8_another_ranks_router_is_read_from_the_store_with_no_flags(tmp_path):
    """Rank 0's evidence file, with `--records` naming the run folder: rank 1's router series is
    read from its own stored parts, and says that the file's samples and flags are not used."""
    folder = tmp_path / "store" / "runs" / "m"
    rank0, rank1 = _moe_rows(0, [100, 0, 0, 0]), _moe_rows(1, [0, 50, 25, 25])
    _write_parts(folder, rank0 + rank1)
    evidence = tensorquill.build_evidence(rank0, rank=0)
    assert any(s.get("router") == ROUTER for s in evidence["samples"])
    path = ev.write_evidence(evidence, tmp_path / "rank0.evidence.json")
    source = mcp_server.Source(path, records=folder)
    other = mcp_server.get_series(source, {"name": ROUTER, "rank": 1, "expert": 1})
    assert other["rank"] == 1 and other["values"]["expert_share"] == [0.0, 0.0, 0.0]
    assert "overloaded" not in other["values"] and "first_flagged_step" not in other
    assert "judged rank 0" in other["evidence_file"] and "with no flags" in other["evidence_file"]
    # Rank 0, the rank the file judged: its own samples and flags, with no note.
    own = mcp_server.get_series(source, {"name": ROUTER, "rank": 0, "expert": 1})
    assert own["values"]["expert_share"] == [1.0, 1.0, 1.0] and "evidence_file" not in own
    assert "overloaded" in own["values"]


OLDER_EVIDENCE = Path(__file__).resolve().parent / "fixtures" / "older_evidence"


def _list_incidents(path: Path) -> dict[str, Any]:
    return mcp_server.call_tool(mcp_server.Source(path), 1, {"name": "list_incidents", "arguments": {}})["result"]


@pytest.mark.parametrize("name", ["moe-edges.json", "update-size-left-out.json"])
def test_list_incidents_summarises_an_evidence_file_written_by_the_oldest_version(name):
    """The files in fixtures/older_evidence are evidence as the build of Nov 13, 2026 (9aaf88da, the package then
    named tensorlens) wrote it for two record sets of _cases.py, in the form its command line wrote: compact JSON,
    with no `run_state`, `kind_checks`, `not_checked` or `rank`. The summary reads them and is given.
    Measured Dec 10, 2026: the evidence, compact evidence and two-rank view written by the last commit of main on
    each day from Nov 13 to Dec 9, 2026, for every record set of _cases.py (5,180 documents), and every evidence
    document in the repository's history (apart from trimmed projections inside case files), are all summarised by today's `incident_summary` without an error; the Rust
    engine's `moe_imbalance` (last at 9cf4507) carried `overloaded` and `dead` as the summary reads them. So no
    older shape is excused, and an error of the summary is the server's failure (the next test)."""
    path = OLDER_EVIDENCE / name
    result = _list_incidents(path)
    assert result["isError"] is False
    answer = json.loads(result["content"][0]["text"])
    assert answer["incident_count"] >= 1
    assert answer["summary"] == ev.incident_summary(json.loads(path.read_text(encoding="utf-8")))


def test_an_error_of_the_summary_is_the_tools_failure_and_not_an_answer_without_a_summary(monkeypatch):
    """Until Dec 10, 2026 `mcp_render._summary` answered every error of `incident_summary` with no summary, so a bug
    in it on any evidence went unseen. An error now reaches `call_tool`'s failure path, which names it."""
    def planted(evidence):
        raise RuntimeError("a planted fault of the summary")

    monkeypatch.setattr(mcp_render, "incident_summary", planted)
    result = _list_incidents(OLDER_EVIDENCE / "update-size-left-out.json")
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "list_incidents failed inside the server" in text and "a planted fault of the summary" in text
