"""The rank a saved evidence file judged, read alike by every reader of the file.

`build_evidence` writes the rank at the top of one rank's evidence (`rank`); a file written before
that key, or a watcher's, may say it only in `detection.rank`. The comparison read only the nested
key, so two ordinary files of ranks 0 and 2 compared under `rank=0` were both taken, each with no
rank, while the MCP server read the same files as ranks 0 and 2 (Dec 11, 2026). Both readers now go
through `evidence_rank.judged_rank`: the top-level key first, the nested one for older files, a
sentence (`rank_note`) when the two name different ranks, and no rank at all when neither is said.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import compare as cmp
from tensorquill import mcp_source
from tensorquill import runs as runs_module
from tensorquill.compact import compact_evidence
from tensorquill.evidence import build_evidence, watch
from tensorquill.evidence_rank import judged_rank, rank_conflict

SHAPES = ("ordinary", "watched", "compact", "legacy")


def records(rank: int, steps: int = 20) -> list[dict]:
    return [{"run_id": "r", "rank": rank, "attempt": 0, "step": step, "scalars": {"loss": 1.0 + 0.01 * step}}
            for step in range(steps)]


def evidence_file(folder: Path, shape: str, rank: int) -> Path:
    """One rank's evidence as each writer leaves it on disk."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{shape}{rank}.evidence.json"
    if shape == "watched":
        capture = folder / f"{shape}{rank}.jsonl"
        capture.write_text("".join(json.dumps(r) + "\n" for r in records(rank)), encoding="utf-8")
        written = watch(capture, path, interval=0.05, polls=1)
        assert written == path
        return path
    document = build_evidence(records(rank))
    if shape == "compact":
        document = compact_evidence(document)
    elif shape == "legacy":
        document.pop("rank")
        document["detection"] = {"source": "python", "rank": rank}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def rewritten(path: Path, change) -> Path:
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    out = path.with_name("changed-" + path.name)
    out.write_text(json.dumps(document), encoding="utf-8")
    return out


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rank", (0, 2))
def test_each_shape_of_evidence_file_keeps_its_rank_in_the_comparison_and_the_mcp_server(tmp_path, shape, rank):
    path = evidence_file(tmp_path, shape, rank)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert judged_rank(document) == rank and rank_conflict(document) is None
    assert cmp.open_run(str(path))["read_from"]["rank"] == rank
    assert cmp.open_run(str(path), rank=rank)["read_from"]["rank"] == rank
    opened = mcp_source.Source(path).open(None)
    assert opened["source"]["rank"] == rank and "rank_note" not in opened["source"]
    assert mcp_source.Source(path).open(rank)["source"]["rank"] == rank


@pytest.mark.parametrize("shape", SHAPES)
def test_a_rank_two_file_is_refused_when_rank_zero_is_asked_for(tmp_path, shape):
    zero, two = evidence_file(tmp_path, shape, 0), evidence_file(tmp_path, shape, 2)
    with pytest.raises(runs_module.RunLookupError, match="is rank 2's evidence, not rank 0's"):
        cmp.open_run(str(two), rank=0)
    with pytest.raises(runs_module.RunLookupError, match="is rank 2's evidence, not rank 0's"):
        cmp.compare_runs(str(zero), str(two), rank=0)
    with pytest.raises(mcp_source.ToolError, match="is rank 2's evidence; it says nothing about rank 0"):
        mcp_source.Source(two).open(0)


@pytest.mark.parametrize("shape", SHAPES)
def test_two_files_of_one_rank_compare_on_that_rank_and_say_it(tmp_path, shape):
    first = evidence_file(tmp_path / "a", shape, 2)
    second = evidence_file(tmp_path / "b", shape, 2)
    result = cmp.compare_runs(str(first), str(second), rank=2)
    assert [run["read_from"]["rank"] for run in result["runs"]] == [2, 2]
    assert result["checked"]["ranks_read"] == {"A": 2, "B": 2}
    assert "(A rank 2, B rank 2)" in result["summary"]


def test_a_file_that_names_no_rank_stays_unassigned_in_every_reader(tmp_path):
    def drop(document):
        document.pop("rank", None)
        document.pop("detection", None)

    named = evidence_file(tmp_path, "ordinary", 0)
    unnamed = rewritten(named, drop)
    document = json.loads(unnamed.read_text(encoding="utf-8"))
    assert judged_rank(document) is None and rank_conflict(document) is None
    for asked in (None, 0, 2):
        assert cmp.open_run(str(unnamed), rank=asked)["read_from"]["rank"] is None
        assert "rank" not in mcp_source.Source(unnamed).open(asked)["source"]
    result = cmp.compare_runs(str(named), str(unnamed))
    assert result["checked"]["ranks_read"] == {"A": 0, "B": None}
    assert "(A rank 0, B one rank)" in result["summary"]


def test_a_file_whose_two_rank_keys_differ_is_read_on_its_top_level_rank_and_says_why(tmp_path):
    def nested_zero(document):
        document["detection"] = {"source": "python", "rank": 0}

    path = rewritten(evidence_file(tmp_path, "ordinary", 2), nested_zero)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert judged_rank(document) == 2
    note = rank_conflict(document)
    assert note == "the file's rank is 2 but its detection names rank 0: rank 2 is read"
    read = cmp.open_run(str(path))["read_from"]
    assert read["rank"] == 2 and read["rank_note"] == note
    source = mcp_source.Source(path).open(None)["source"]
    assert source["rank"] == 2 and source["rank_note"] == note
    with pytest.raises(runs_module.RunLookupError, match="is rank 2's evidence, not rank 0's"):
        cmp.open_run(str(path), rank=0)
    with pytest.raises(mcp_source.ToolError, match="is rank 2's evidence"):
        mcp_source.Source(path).open(0)


@pytest.mark.parametrize("value", (True, -1, 1.0, "2", None))
def test_a_rank_that_is_not_a_whole_number_is_not_a_rank(value):
    assert judged_rank({"rank": value}) is None
    assert judged_rank({"rank": value, "detection": {"rank": 3}}) == 3
    assert rank_conflict({"rank": value, "detection": {"rank": 3}}) is None
