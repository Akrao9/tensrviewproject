"""How the judge reads a part: no thread of pyarrow's touches the open part or holds it once a read has returned. Handed the open file, pyarrow read it from its own I/O threads and often let go
of it after `read_table` had returned; a thread that takes the GIL to let go while the interpreter is finalizing
aborts the process on Linux before Python 3.14, and `python -m tensorquill serve` stopped by SIGTERM ended with
SIGABRT (status -6) once on a GitHub-hosted Linux runner on Dec 3, 2026. `judge._part_buffer` says what was
measured. Held through `_read_records` (each part the judge feeds, which pyarrow is handed as memory of its own) and
`_read_footer` (a rebuild's check, which reads the footer from the open file in the calling thread)."""

from __future__ import annotations

import io
import os
import threading
import weakref

import pytest

from tensorquill import evidence as ev
from tensorquill import judge as jd

from _judge_harness import HAS_PYARROW

pytestmark = pytest.mark.skipif(not HAS_PYARROW, reason="the Parquet reader the judge uses is not installed")


class _Watched(io.BufferedReader):
    """An open part that notes each call made on it, by name and thread."""

    def __init__(self, raw: io.FileIO, calls: list[tuple[str, int]]) -> None:
        super().__init__(raw)
        self.calls = calls

    def _note(self, name: str) -> None:
        self.calls.append((name, threading.get_ident()))

    def read(self, *args):
        self._note("read")
        return super().read(*args)

    def read1(self, *args):
        self._note("read1")
        return super().read1(*args)

    def readinto(self, *args):
        self._note("readinto")
        return super().readinto(*args)

    def seek(self, *args):
        self._note("seek")
        return super().seek(*args)

    def tell(self):
        self._note("tell")
        return super().tell()

    def fileno(self):
        self._note("fileno")
        return super().fileno()

    def close(self):
        self._note("close")
        return super().close()


def test_no_thread_of_pyarrows_touches_or_holds_a_part_once_its_read_returns(tmp_path, monkeypatch):
    """Each call on the open part comes from the thread that reads, and nothing holds the part once the read returns.
    The records' read reads the part into the buffer (`readinto`) and never as a bytes object (`read`): bytes handed
    to pyarrow are let go from its threads as the file was (`judge._part_buffer`)."""
    from test_watch_store_changes import records, write_part

    part = write_part(tmp_path / "runs" / "one", records(range(40)))
    real_open = jd._open_part
    opened: list[tuple[weakref.ref, list[tuple[str, int]]]] = []

    def watched_open(path):
        real = real_open(path)
        descriptor = os.dup(real.fileno())
        real.close()
        calls: list[tuple[str, int]] = []
        file = _Watched(io.FileIO(descriptor, "rb"), calls)
        opened.append((weakref.ref(file), calls))
        return file

    monkeypatch.setattr(jd, "_open_part", watched_open)
    caller = threading.get_ident()
    assert jd._read_records(part) == ev._checked_part(part)
    jd._read_footer(part)
    assert len(opened) == 2
    for held, calls in opened:
        assert calls and {thread for _, thread in calls} == {caller}, \
            f"a call on the open part came from another thread: {calls}"
        assert held() is None, "the open part is still held after the read returned"
    records_calls = {name for name, _ in opened[0][1]}
    assert "readinto" in records_calls and not records_calls & {"read", "read1"}, records_calls
