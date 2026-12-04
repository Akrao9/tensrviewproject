"""A run ID is at most `manifest.RUN_ID_MAX_BYTES` bytes, so every file TensorQuill names for it fits.

Before Dec 4, 2026 a run ID had no length bound in the SDK: one of 240 bytes started a run whose manifest,
beat file and end marker could not be written, and one of 250 or more raised `OSError: File name too long`
out of `init`. The bound is counted in UTF-8 bytes and leaves room for the longest name built from the ID
(the comment above `RUN_ID_MAX_BYTES`). Over it, a run ID is handled as one holding a forbidden character
is: an explicit `run_id=` raises `ValueError` at `init` before anything is opened, and one from the
environment, a tracker or a launcher is made to fit (`conform_run_id`) with a warning.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from torch import nn

import tensorquill
from tensorquill import manifest
from tensorquill.beatfile import beat_file_path
from tensorquill.compact import compact_path
from tensorquill.evidence import default_evidence_path
from tensorquill.flight import offset_path
from tensorquill.identity import BOUNDS
from tensorquill.sink import end_marker_path, records_file_name, stop_notice_path
from tensorquill.tracker import generate_run_id
from tensorquill.trigger import state_path_for
from _said import nothing_said

BOUND = manifest.RUN_ID_MAX_BYTES
NAME_MAX = 255
# The widest values each part of a name can take: the rank a record holds, a 32-bit pid, a 64-bit thread.
RANK, PID, THREAD, HEX12 = BOUNDS["rank"][0], 2**31 - 1, 2**64 - 1, "f" * 12


def _names_of(run_id):
    """Every file name the SDK makes of `run_id` beside a records file, each with its scratch file's
    name as the code that writes it forms it."""
    names = []
    for pid in (None, PID):  # the first writer's records file, and a second writer's
        for compress in (None, "gzip"):
            records = Path(records_file_name(run_id, RANK, pid, compress=compress))
            names.append(records.name)
            # `sink._write_beside` (the stop notice, the beat file), `flight.write_offset`.
            for path in (stop_notice_path(records), beat_file_path(records), offset_path(records)):
                names += [path.name, f".{path.name}.{PID}.{THREAD}.tmp"]
            # `sink.write_end_marker`, `manifest.write_rank_settings`, `manifest.write_manifest`.
            for path in (end_marker_path(records), manifest.rank_settings_path(records, run_id, RANK),
                         manifest.local_manifest_path(records, run_id)):
                names += [path.name, f".{path.name}.{PID}.tmp"]
            # `evidence.replace_atomically`: the evidence file, its compact form and the trigger's state.
            evidence = default_evidence_path(records, [])
            for path in (evidence, compact_path(evidence), state_path_for(evidence)):
                names += [path.name, f"{path.name}.{PID}.{HEX12}.tmp"]
    return names


def _longest(run_id):
    return max(len(name.encode("utf-8")) for name in _names_of(run_id))


_AT_BOUND = pytest.mark.parametrize("run_id", ["a" * BOUND, "é" * (BOUND // 2) + "a" * (BOUND % 2)],
                                    ids=["ascii", "two_byte_characters"])


@_AT_BOUND
def test_every_name_made_of_a_run_id_at_the_bound_fits_in_255_bytes(tmp_path, run_id):
    assert len(run_id.encode("utf-8")) == BOUND and manifest.run_id_problem(run_id) is None
    assert _longest(run_id) == NAME_MAX  # the bound is the sum in its comment, with no byte to spare
    assert _longest(run_id + "a") == NAME_MAX + 1
    for name in _names_of(run_id):
        (tmp_path / name).write_bytes(b"")  # and this file system takes each of them


def _work_folder(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    for name in ("MLFLOW_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "SLURM_STEP_ID", "TENSORQUILL_PROJECT",
                 "TENSORQUILL_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    return work


def _files_under(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


_OVER = ["a" * (BOUND + 1), "é" * (BOUND // 2 + 1), "x" * 250, "y" * 1000]


@pytest.mark.parametrize("run_id", _OVER, ids=["one_over", "two_byte_characters", "250_bytes", "1000_bytes"])
def test_an_explicit_run_id_over_the_bound_is_refused_before_anything_is_opened(tmp_path, monkeypatch, run_id):
    _work_folder(tmp_path, monkeypatch)
    size = len(run_id.encode("utf-8"))
    with pytest.raises(ValueError, match=rf"^run_id .* cannot be used: it is {size} bytes long in UTF-8, over the "
                                         rf"{BOUND} that leave room"):
        tensorquill.init(nn.Linear(2, 2), run_id=run_id, project="p", heartbeat_seconds=None)
    assert _files_under(tmp_path) == []
    with pytest.raises(ValueError, match=r"^run_id .* cannot be used: "):
        tensorquill.init(nn.Linear(2, 2), run_id=run_id, sink=tensorquill.JsonlSink(tmp_path / "given.rank0.jsonl"),
                         heartbeat_seconds=None)
    assert [p for p in tmp_path.rglob("*") if p.is_file() and p.stat().st_size] == []


def test_an_id_over_the_bound_with_a_forbidden_character_is_told_both():
    problem = manifest.run_id_problem("a/" + "b" * BOUND)
    assert "'/'" in problem and f"{BOUND + 2} bytes long" in problem


@_AT_BOUND
def test_an_explicit_run_id_at_the_bound_writes_every_file(tmp_path, monkeypatch, run_id):
    work = _work_folder(tmp_path, monkeypatch)
    with nothing_said(RuntimeWarning):
        with tensorquill.init(nn.Linear(2, 2), run_id=run_id, project="p") as session:
            pass
    assert session.run.run_id == run_id
    out = work / "tensorquill-out"
    for ending in (".rank0.jsonl", ".rank0.end.json", ".rank0.beat.json", ".run.json"):
        assert (out / f"{run_id}{ending}").is_file(), ending


@pytest.mark.parametrize("variable, prefix", [("MLFLOW_RUN_ID", ""), ("TORCHELASTIC_RUN_ID", "run-")])
def test_a_long_run_id_from_the_environment_is_made_to_fit_with_a_warning(tmp_path, monkeypatch, variable, prefix):
    work = _work_folder(tmp_path, monkeypatch)
    value = "e" * 300
    monkeypatch.setenv(variable, value)
    with pytest.warns(RuntimeWarning, match=r"bytes long in UTF-8.*is recorded under"):
        with tensorquill.init(nn.Linear(2, 2), project="p") as session:
            pass
    fitted = session.run.run_id
    assert fitted == manifest.conform_run_id(prefix + value)
    assert len(fitted.encode("utf-8")) == BOUND and re.fullmatch(r"e+-[0-9a-f]{8}", fitted[len(prefix):])
    out = work / "tensorquill-out"
    for ending in (".rank0.jsonl", ".rank0.end.json", ".rank0.beat.json", ".run.json"):
        assert (out / f"{fitted}{ending}").is_file(), ending


def test_a_fitted_long_id_keeps_whole_characters_and_tells_long_ids_apart():
    lone_surrogate = chr(0xDCFF)  # what `os.environ` gives for a byte that is not UTF-8
    for long in ("é" * 200, "a" + "é" * 200, "€" * 100, "a/b" * 100, lone_surrogate * 200, "a" * 10_000):
        fitted = manifest.conform_run_id(long)
        assert manifest.run_id_problem(fitted) is None, long[:8]
        assert len(fitted.encode("utf-8", "surrogatepass")) <= BOUND
        assert manifest.conform_run_id(long) == fitted  # every rank makes the same ID of the same one
    shared = "s" * 400
    assert manifest.conform_run_id(shared + "1") != manifest.conform_run_id(shared + "2")
    assert manifest.conform_run_id("a" * BOUND) == "a" * BOUND  # one at the bound is taken as it is


def test_a_generated_run_id_is_within_the_bound():
    assert len(generate_run_id().encode("utf-8")) <= BOUND
