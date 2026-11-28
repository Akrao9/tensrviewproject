"""The beat file: `<stem>.beat.json` beside a rank's records file, rewritten from a thread of the
session's own, so a reader of the folder alone (`tensorquill-server --records`) can tell a rank
whose process is alive from one whose process is gone (`WAVE_AS_CONTRACT.md` section 5.2, the
owner's Q8 a).

What a beat holds: `{"marker": "tensorquill_beat", "version": 1, "run_id", "rank", "attempt",
"phase", "work", "beat", "interval_seconds"}`, and `capture_stopped` with `capture_stopped_step`
once capture has stopped, as the heartbeat carries them (`flight.Heartbeat`). `beat` counts the
writes from 1, so a reader sees a write even when nothing else changed. No wall time is written:
the server judges silence by its own clock, never by a time from another machine (D6). No stack.

The writer: a daemon thread named `tensorquill-beatfile-rank<N>` (`flight.thread_stacks` leaves
TensorQuill's own threads out), never the training thread. One write as it starts, one every
`interval` seconds (`init(heartbeat_seconds=...)`, 15 by default), one at once after a phase
change or a stop, each by a temporary file and a rename. A write that fails is said once on
stderr, never raised and never a warning: a warning from this thread would land in whatever
`warnings.catch_warnings` the training thread has open, and under `python -W error` it would be
an exception. The folder is never made: a folder that is gone is a failure of the write.

The calls the training thread makes (`set_phase`, `stop_capture`) only set a value and wake the
thread; a phase the file already has is not even that. Writes made for phase changes are at least
`MIN_WRITE_GAP_SECONDS` apart, the latest phase written last; a stop is written at once.
`close()` stops the thread, bounded by `CLOSE_JOIN_SECONDS` or less; a beat still owed (a phase
change or a stop not yet written) is written once more first. The work counter is the session's,
given as a function that holds the session only through a weak reference (`Session._install`), and
dropped at `close()`, so neither the thread nor this object keeps a closed session alive. A write
that would land after a newer session of this process has taken the records file is dropped
(`sink.take_turn`). The file stays with its last beat:
the end marker or the stop notice says how the session ended. In a process forked from the one
that made it, every call does nothing: the thread is the parent's, and so is the file.

Not measured: the cost of a rename every 15 s on a network filesystem, where the server does not
judge the beat file (D6) and it is written all the same.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .sink import LateWrite, _stem, _write_beside

BEAT_SUFFIX = ".beat.json"
BEAT_MARKER = "tensorquill_beat"
# How long `close()` waits for the thread at most, as `flight.Heartbeat.close` does (`Session.close`
# gives it less when its own budget has less left): the thread is a daemon and holds nothing, so a
# write stuck on a hung disk does not hold the process either.
CLOSE_JOIN_SECONDS = 2.0
# The least time between two writes made for a phase change: at most four a second, whatever the
# training loop does, and the state of the moment written last. A stop and the first write are not
# held back. Measured on Nov 28, 2026 (arm64 Mac, CPU, a 4x4 linear model, the phase set twice a
# step): see the lane's report.
MIN_WRITE_GAP_SECONDS = 0.25


def beat_file_path(records_file: str | Path) -> Path:
    """`<name>.beat.json` beside `<name>.jsonl`; `<run_id>.rank<N>.<pid>.beat.json` for a second writer's."""
    path = Path(records_file)
    return path.with_name(_stem(path) + BEAT_SUFFIX)


class BeatFile:
    """The beat file of one session (see the module's text). `counter` returns the work done so far
    (the session's steps committed and ticks); it is read on this thread only."""

    def __init__(
        self,
        records_file: str | Path,
        *,
        run_id: Any,
        rank: Any,
        attempt: Any,
        counter: Callable[[], Any],
        interval: float,
        phase: str = "train",
    ) -> None:
        self.path = beat_file_path(records_file)
        self.interval = float(interval)
        self.phase = str(phase)[:40] or "train"
        self.capture_stopped: str | None = None
        # Set before `capture_stopped`, so a write that reads the reason reads the step that goes with it.
        self.capture_stopped_step: int | None = None
        self.beats = 0  # writes made; the next write's `beat` is one more
        self.failed: BaseException | None = None  # the last write's failure, None after a write that worked
        self._said = False
        self._fixed = {"run_id": run_id, "rank": rank, "attempt": attempt}
        self._counter = counter
        self._pid = os.getpid()
        self._last_work: int | None = None  # the counter's last reading, kept once the counter is dropped
        self._records_file = Path(records_file)
        self._changed = threading.Event()
        self._urgent = threading.Event()  # a stop or the close: written without waiting out the gap
        self._stopping = threading.Event()
        self._owed = True  # a change not yet written: the first write is owed from the start
        self._thread = threading.Thread(target=self._run, name=f"tensorquill-beatfile-rank{rank}", daemon=True)

    def start(self) -> None:
        """Start the thread, which writes the first beat at once."""
        if os.getpid() == self._pid:
            self._thread.start()

    def set_phase(self, phase: str) -> None:
        """What the process is doing (`Session.set_phase`); written at once, off this thread."""
        if os.getpid() != self._pid:
            return
        phase = str(phase)[:40] or "train"
        if phase == self.phase:
            return  # nothing to say: no write, no wake
        self.phase = phase
        self._owed = True
        self._changed.set()

    def stop_capture(self, reason: str, step: int | None = None) -> None:
        """The session stopped capture (`Session._stop`): from now on every beat says so, with `reason`
        and `step` (the last step committed, None when none was; a value that is not a whole number of
        0 or more is written as None). The first stop is kept; written at once, off this thread."""
        if os.getpid() != self._pid or self.capture_stopped is not None:
            return
        ok = isinstance(step, int) and not isinstance(step, bool) and step >= 0
        self.capture_stopped_step = int(step) if ok else None
        self.capture_stopped = str(reason)[:40] or "unknown"
        self._owed = True
        self._urgent.set()
        self._changed.set()

    def close(self, timeout: float = CLOSE_JOIN_SECONDS) -> None:
        """Stop the thread, waiting `timeout` seconds at most (`CLOSE_JOIN_SECONDS` or less), after one last
        write when a beat is owed; then drop the counter. Never raises; nothing in a forked child."""
        if os.getpid() != self._pid:
            return
        self._stopping.set()
        self._urgent.set()
        self._changed.set()
        try:
            if self._thread.is_alive():
                self._thread.join(max(0.0, min(float(timeout), CLOSE_JOIN_SECONDS)))
        except Exception:  # noqa: BLE001  a thread that cannot be joined is a daemon: it does not hold the process
            pass
        self._counter = None  # the session's, through a weak reference; nothing of it is needed after this

    def document(self) -> dict[str, Any]:
        """The next beat as it would be written (the counter read now), `beat` one more than the last."""
        stopped, stopped_step = self.capture_stopped, self.capture_stopped_step
        counter = self._counter
        try:
            work = int(counter()) if counter is not None else self._last_work
        except Exception:  # noqa: BLE001  a beat with no work counted still says the process is alive
            work = self._last_work
        self._last_work = work
        found: dict[str, Any] = {"marker": BEAT_MARKER, "version": 1, **self._fixed, "phase": self.phase,
                                 "work": work, "beat": self.beats + 1, "interval_seconds": self.interval}
        if stopped is not None:
            found["capture_stopped"] = stopped
            found["capture_stopped_step"] = stopped_step
        return found

    # Everything below runs on the beat file's thread.

    def _run(self) -> None:
        try:
            last = -math.inf
            while not self._stopping.is_set():
                # Cleared first, so a change made during this write wakes the next wait.
                self._changed.clear()
                self._urgent.clear()
                self._owed = False
                self._write()
                last = time.monotonic()
                if self._changed.wait(self.interval) and not self._urgent.is_set():
                    # A phase change: held until the gap has passed, unless a stop or the close comes first;
                    # whatever the phase is then is what is written.
                    self._urgent.wait(max(0.0, MIN_WRITE_GAP_SECONDS - (time.monotonic() - last)))
            if self._owed:
                self._write()  # a phase change or a stop made just before close()
        except BaseException:  # noqa: BLE001  never into training, and a daemon thread has no one to tell
            pass

    def _write(self) -> None:
        try:
            _write_beside(self.path, self.document(), turn=(self._records_file, self._fixed["attempt"]))
            self.beats += 1
            self.failed = None
        except LateWrite:
            self._stopping.set()  # a newer session of this process has the file: this one has nothing more to say
        except Exception as error:  # noqa: BLE001  a missed beat is the reader's to notice
            self.failed = error
            if not self._said:
                self._said = True
                try:
                    print(f"tensorquill: the beat file {self.path} could not be written ({type(error).__name__}: "
                          f"{error}); training goes on, and a reader of the folder may take this rank for gone while "
                          "it fails. Said once.", file=sys.stderr)
                except Exception:  # noqa: BLE001  a closed stderr is not training's failure
                    pass
