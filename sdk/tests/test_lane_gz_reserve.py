"""Lane GZ, part 2: the free-space reserve (taken into 0.1.0 by the owner on Nov 29, 2026, with its details the
coordinator's).

`init(min_free_bytes=...)`, 1 GiB by default: on the writer thread, once as it starts and before a write at most
once every `capture.RESERVE_CHECK_SECONDS` (10 s), the free space of the records folder's filesystem is read;
under the reserve, capture stops itself as when its sink fails (one `RuntimeWarning`, never raised under
`python -W error`; no later step written; training goes on; the stop notice and the beat file say
`disk_reserve`). Nothing is deleted. A read that fails stops nothing and is said once at INFO. None or 0 turns
the reserve off. The free space is read through `capture._free_bytes`, which these tests replace.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture, evidence, sink

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))


def _steps(model: nn.Module, n: int) -> int:
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    done = 0
    for _ in range(n):
        model(torch.randn(2, 4)).sum().backward()
        opt.step()
        opt.zero_grad()
        done += 1
    return done


class _Free:
    """A free-space reader that counts its calls and gives what `free` says now (a number, or an exception)."""

    def __init__(self, free):
        self.free = free
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, folder):
        with self.lock:
            self.calls.append((Path(folder), threading.current_thread().name))
        if isinstance(self.free, BaseException):
            raise self.free
        return self.free


def test_under_the_reserve_capture_stops_with_one_warning_and_training_goes_on(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    free = _Free(5_000)
    monkeypatch.setattr(capture, "_free_bytes", free)
    (tmp_path / "tensorquill-out").mkdir()
    keep = tmp_path / "tensorquill-out" / "checkpoint.pt"
    keep.write_bytes(b"x" * 100)
    model = _model()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, run_id="res", every=2, heartbeat_seconds=5.0)
        assert _steps(model, 9) == 9
        session.close()
    stops = [w for w in said if "stopped capturing" in str(w.message)]
    assert len(stops) == 1 and stops[0].category is RuntimeWarning
    assert "min_free_bytes" in str(stops[0].message)
    assert "nothing was deleted" in str(stops[0].message)
    assert isinstance(session.writer_error, capture.DiskReserveError)
    out = tmp_path / "tensorquill-out"
    notice = json.loads((out / "res.rank0.stop.json").read_text())
    assert notice["reason"] == "disk_reserve" and notice["step"] is None
    assert json.loads((out / "res.rank0.beat.json").read_text())["capture_stopped"] == "disk_reserve"
    assert not (out / "res.rank0.end.json").exists()
    assert (out / "res.rank0.jsonl").read_bytes() == b""  # no step written
    assert keep.read_bytes() == b"x" * 100  # nothing deleted
    assert {thread for _, thread in free.calls} == {"tensorquill-writer"}  # never on the training thread
    assert {folder for folder, _ in free.calls} == {Path("tensorquill-out")}
    end = sink.read_end_marker(out / "res.rank0.jsonl")
    assert (end["state"], end["reason"]) == ("capture_stopped", "disk_reserve")


def test_a_reserve_reached_during_the_run_keeps_the_steps_before_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    free = _Free(10 << 30)
    monkeypatch.setattr(capture, "_free_bytes", free)
    monkeypatch.setattr(capture, "RESERVE_CHECK_SECONDS", 0.0)
    model = _model()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, run_id="mid", every=2, heartbeat_seconds=None)
        _steps(model, 6)
        session.flush()
        # flush() hands the steps to the writer without waiting: the free space is lowered once they
        # are in the file, or the writer could find the reserve reached before writing them.
        path = tmp_path / "tensorquill-out" / "mid.rank0.jsonl"
        deadline = time.monotonic() + 30
        while len(path.read_bytes().splitlines()) < 6:
            assert time.monotonic() < deadline, "the flushed steps never reached the file"
            time.sleep(0.01)
        free.free = 1
        _steps(model, 6)
        session.close()
    assert len([w for w in said if "stopped capturing" in str(w.message)]) == 1
    records, _ = evidence.read_jsonl(path)
    steps = [r["step"] for r in records]
    assert steps and steps == list(range(len(steps))) and len(steps) < 12
    built = evidence.build_evidence(path)
    assert built["run_end"]["reason"] == "disk_reserve"
    assert built["run_state"]["state"] != "healthy"
    assert any(r.get("code") == "capture_stopped" for r in built["run_state"]["reasons"]), built["run_state"]


def test_the_reserve_off_reads_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    free = _Free(1)
    monkeypatch.setattr(capture, "_free_bytes", free)
    model = _model()
    for setting in (None, 0):
        session = tensorquill.init(model, run_id=f"off{setting}", every=2, heartbeat_seconds=None,
                                   min_free_bytes=setting)
        _steps(model, 5)
        session.close()
        assert session.writer_error is None
    assert free.calls == []


def test_the_default_reserve_is_one_gib_read_once_at_start_and_then_at_most_every_ten_seconds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert capture.DEFAULT_MIN_FREE_BYTES == 1 << 30 and capture.RESERVE_CHECK_SECONDS == 10.0
    free = _Free((1 << 30) + 1)
    monkeypatch.setattr(capture, "_free_bytes", free)
    model = _model()
    session = tensorquill.init(model, run_id="dflt", every=1, heartbeat_seconds=None)
    _steps(model, 30)
    session.close()
    assert session.writer_error is None
    assert len(free.calls) == 1  # the run took under 10 s: the look at the start alone


def test_a_free_space_that_cannot_be_read_stops_nothing_and_is_said_once_at_info(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(capture, "RESERVE_CHECK_SECONDS", 0.0)
    model = _model()
    for broken in (OSError("statvfs failed"), None, -3):
        free = _Free(broken)
        monkeypatch.setattr(capture, "_free_bytes", free)
        caplog.clear()
        with warnings.catch_warnings(record=True) as said, caplog.at_level(logging.INFO, logger="tensorquill"):
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id="unread", every=1, heartbeat_seconds=None)
            _steps(model, 4)
            session.close()
        assert session.writer_error is None, broken
        assert not [w for w in said if "stopped capturing" in str(w.message)]
        infos = [r for r in caplog.records if "min_free_bytes reserve is not judged" in r.getMessage()]
        assert len(infos) == 1 and infos[0].levelno == logging.INFO, broken
        assert len(free.calls) >= 2


def test_the_setting_is_checked_before_anything_is_opened(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for bad, error in ((-1, ValueError), (True, TypeError), (1.5, TypeError), ("1G", TypeError)):
        with pytest.raises(error):
            tensorquill.init(_model(), run_id="bad", min_free_bytes=bad)
    assert not (tmp_path / "tensorquill-out").exists()


def test_under_python_w_error_the_stop_is_never_raised(tmp_path):
    script = textwrap.dedent(f"""
        import sys, torch
        sys.path.insert(0, {str(SRC)!r})
        import tensorquill
        from tensorquill import capture
        capture._free_bytes = lambda folder: 7
        model = torch.nn.Linear(3, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        session = tensorquill.init(model, run_id="werr", every=2, heartbeat_seconds=None)
        for _ in range(8):
            model(torch.randn(2, 3)).sum().backward(); opt.step(); opt.zero_grad()
        session.close()
        print("trained 8 steps")
    """)
    # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which `-W error` would turn
    # into a failed import before TensorQuill runs. Only that message is let through; every other warning is an error.
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", script],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "trained 8 steps" in done.stdout
    assert "stopped capturing" in done.stderr  # logged on the tensorquill logger, as every such warning is
    notice = json.loads((tmp_path / "tensorquill-out" / "werr.rank0.stop.json").read_text())
    assert notice["reason"] == "disk_reserve"


def test_the_measured_cost_of_one_look_is_small_here():
    """`shutil.disk_usage` on this machine's local disk: printed, and held under 5 ms a call (it is one `statvfs`).
    A network filesystem was not measured."""
    import time

    start = time.perf_counter()
    for _ in range(200):
        capture._free_bytes(Path.cwd())
    each = (time.perf_counter() - start) / 200
    print(f"shutil.disk_usage: {each * 1e6:.1f} us a call")
    assert each < 0.005
