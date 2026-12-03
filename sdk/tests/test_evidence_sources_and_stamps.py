"""Which records a reader takes from a source and what changes a watcher's stamp: a stray `rank=` folder,
a source without the default rank, and a Flight Recorder dump whose name holds the prefix.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import pytest

from tensorquill import evidence as ev

from _reader_helpers import moe_records


# --------------------------------------------------------------------------------------------------
# Lane V3 (wave V): the evidence core's open rows, each held by a test that failed before its fix.
#
# - DET-12: a watcher whose default rank has no record wrote nothing and said nothing.
# - DET-17: the folder name `rank=<n>` was read by two different rules.
# - DET-18: not a defect (the stamp matches Flight Recorder files as PyTorch's analyzer does); held.
#
# Most tests need neither `pyarrow` nor the server binary; those that run the Rust detectors are
# skipped without them.
# --------------------------------------------------------------------------------------------------


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


# --- DET-17: one reading of `rank=<n>` -----------------------------------------------------------


@pytest.mark.parametrize("stray", ["rank=²", "rank=--1", "rank=٣", "rank=+1", "rank= 1"])
def test_det17_a_stray_rank_folder_does_not_break_or_split_the_readers(tmp_path, stray):
    run = tmp_path / "runs" / "r"
    for name in ("rank=0", stray):
        (run / name / "attempt=1").mkdir(parents=True)
        (run / name / "attempt=1" / "part-00000000-00000004.parquet").write_bytes(b"")
    # Reading rank 0 enters no other rank's folder, and a name the server never writes is not a rank.
    found = ev._parquet_parts(run, rank=0)
    assert run / "rank=0" / "attempt=1" / "part-00000000-00000004.parquet" in found
    assert ev._discover_rank_folders(run) == {0: run / "rank=0"}
    # Every reader of the name gives the same answer.
    (run / "rank=17").mkdir()
    with os.scandir(run) as entries:
        for entry in entries:
            number = ev.rank_number(entry.name)
            assert number == ev._own_rank(Path(entry.path)), entry.name
            assert (number is not None and number != 0) == ev._other_rank_folder(entry, 0), entry.name
            assert number == {"rank=0": 0, "rank=17": 17}.get(entry.name), entry.name


# --- DET-18: the stamp matches Flight Recorder files as the analyzer reads them ---------------------


def test_det18_a_dump_with_the_prefix_inside_its_name_changes_the_stamp(tmp_path):
    # PyTorch's analyzer (torch/distributed/flight_recorder/components/loader.py, `read_dir`, since
    # pytorch#135158 in Sept 2024) reads every file whose name contains the prefix. A dump named
    # `host1_nccl_trace_rank_0` is read, so a change to it must change the stamp: `startswith`
    # would miss it.
    dumps = tmp_path / "dumps"
    dumps.mkdir()
    dump = dumps / "host1_nccl_trace_rank_0"
    dump.write_bytes(b"a")
    before = ev._other_sources_stamp(traincheck=None, flight_recorder=dumps, flight_recorder_prefix="nccl_trace_rank_")
    dump.write_bytes(b"ab")
    after = ev._other_sources_stamp(traincheck=None, flight_recorder=dumps, flight_recorder_prefix="nccl_trace_rank_")
    assert before != after


# --- DET-12: a default rank with no record is said, once ---------------------------------------------


def _ranks(records: list[dict], rank: int) -> list[dict]:
    return [{**r, "rank": rank} for r in records]


def test_det12_a_shared_file_without_the_default_rank_says_so_once(tmp_path):
    path = write_jsonl(tmp_path / "r.jsonl", _ranks(moe_records(5), 1) + _ranks(moe_records(5), 2))
    with pytest.warns(RuntimeWarning, match=r"rank 0 has no records here yet, and ranks 1-2 do") as said:
        written = ev.watch(path, tmp_path / "out.json", interval=0.0, polls=3, default_rank=0, detectors="python")
    assert written is None and not (tmp_path / "out.json").exists()  # nothing is judged for a rank with no step
    assert len([w for w in said if issubclass(w.category, RuntimeWarning)]) == 1


def test_det12_a_store_without_the_default_ranks_folder_says_so(tmp_path):
    run = tmp_path / "runs" / "r"
    for rank in (1, 2):
        (run / f"rank={rank}" / "attempt=1").mkdir(parents=True)
        (run / f"rank={rank}" / "attempt=1" / "part-00000000-00000004.parquet").write_bytes(b"")
    with pytest.warns(RuntimeWarning, match=r"rank 0 has no records here yet, and ranks 1-2 do"):
        assert ev.watch(run, tmp_path / "out.json", interval=0.0, polls=1, default_rank=0, detectors="python") is None


def test_det12_an_empty_source_stays_silent(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ev.watch(path, tmp_path / "out.json", interval=0.0, polls=2, default_rank=0, detectors="python") is None


@pytest.mark.parametrize("interval,polls", [(-1.0, 2), (float("nan"), 2), (float("inf"), 2), (True, 2), ("2", 2)])
def test_a_watcher_refuses_an_interval_it_cannot_wait_before_the_first_look(tmp_path, interval, polls):
    """Both watchers say before the first look that the interval is not a number of seconds they can wait between
    looks, where a negative, infinite or NaN one was raised by `time.sleep` after the first look. 0 is taken, as
    scripts and tests give it."""
    path = tmp_path / "r.rank0.jsonl"
    path.write_text(json.dumps({"run_id": "r", "rank": 0, "step": 0}) + "\n")
    looked: list = []
    for call in (lambda: ev.watch(path, tmp_path / "out.json", interval=interval, polls=polls,
                                  on_update=lambda *a: looked.append(a)),
                 lambda: ev.watch_all_ranks(tmp_path, tmp_path / "all.json", interval=interval, polls=polls)):
        with pytest.raises(ValueError, match="interval must be a finite number of seconds, 0 or more"):
            call()
    assert looked == [] and not (tmp_path / "out.json").exists()
    assert ev.watch(path, tmp_path / "out.json", interval=0, polls=1) == tmp_path / "out.json"
