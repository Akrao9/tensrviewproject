"""The heartbeat: `Heartbeat`, a thread of its own that tells the server a rank's process is alive, which phase and
attempt it is in and, once work has stood still, where its threads are (`thread_stacks`), with its timings. Moved out
of `flight.py`, which still exports every name defined here. It stays beside the package's other modules, not in a
folder of its own: `_PACKAGE` is this file's folder, which marks the frames of TensorQuill's own code.

Imports `flight_endpoint`, `flight_errors`, `flight_proxy`, `flight_auth` and `_flight_shutdown` (which follows this
thread at the interpreter's exit), never `flight_sender` or `flight`, which import it. `pyarrow` is imported only inside the functions that need it.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any

from . import _flight_shutdown
from .flight_endpoint import _location
from .flight_errors import ProxyUnusable, _close_quietly, _closed_at_once, _scrubbed, _without_traceback
from .flight_proxy import (
    _grpc_proxy_unusable, _proxy_channel_options, _say_proxy_unusable, _say_trace_with_proxy_credentials,
    proxy_unusable_words,
)
from .flight_auth import TOKEN_ENV, _read_tls_root_certs, _say_cleartext_token, served_token


HEARTBEAT_SECONDS = 15.0
BEAT_TIMEOUT_SECONDS = 10.0
LAST_BEAT_SECONDS = 1.5
FIRST_BEAT_HOLD_SECONDS = 2.0
STACK_SECONDS = 60.0
STACK_FRAMES = 40
STACK_OTHER_FRAMES = 4
STACK_THREADS = 8


_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep


def thread_stacks() -> list[dict[str, Any]]:
    """Where each Python thread of this process is now, the main thread first and the calling
    thread and TensorQuill's own left out: `{"name", "main", "frames"}` with frames innermost
    first as `{"file", "line", "function"}`, with `"own": True` on a frame of TensorQuill's
    own code. File names, line numbers and function names only:
    no source text is read (the file system may be what hangs) and no local values are taken."""
    main = threading.main_thread().ident
    names = {t.ident: t.name for t in threading.enumerate()}
    me = threading.get_ident()
    threads = []
    for ident, frame in sys._current_frames().items():
        name = names.get(ident, f"thread-{ident}")
        if ident == me or name.startswith("tensorquill-"):
            continue
        keep = STACK_FRAMES if ident == main else STACK_OTHER_FRAMES
        frames = []
        while frame is not None and len(frames) < keep:
            code = frame.f_code
            entry = {"file": code.co_filename[-200:], "line": frame.f_lineno, "function": code.co_name[:80]}
            if code.co_filename.startswith(_PACKAGE):
                entry["own"] = True
            frames.append(entry)
            frame = frame.f_back
        threads.append({"name": name[:80], "main": ident == main, "frames": frames})
    threads.sort(key=lambda t: (not t["main"], t["name"]))
    return threads[:STACK_THREADS]


class Heartbeat:
    """Tells the server, from a thread of its own, that this rank's process is alive and which
    phase it is in, whether or not it is stepping.

    That is what lets the server tell a rank that is evaluating or saving a checkpoint (its
    heartbeats go on, its phase is not `train`) from one that is stuck in training (its
    heartbeats go on, its phase is `train`, no step arrives) and from a frozen or vanished
    process (the heartbeats stop). The thread never raises into training. A failed beat is kept as
    `last_error` (None again once a beat is taken) and printed only when the server closed the connection
    as soon as it was accepted (`ConnectionClosedAtOnce`, its `--max-connections` cap), said once on stderr,
    since the stream may be taken while the heartbeat is not; any other failing connection is the sender's
    to report. A forked child does nothing.

    When the work counter has not moved for `stack_seconds`, each beat also carries where the
    process's threads are (`thread_stacks`) and for how long the main thread has been at that
    same place, so a silent rank is reported with the call it is stuck in. A main thread that
    hangs while holding the interpreter lock stops this thread too: that rank reads as
    `unresponsive` and has no stack.

    Each beat also carries the session's `attempt` (the one its records carry), from the moment
    the session hands over its work counter, and that beat goes at once. The first beat waits for
    it, `FIRST_BEAT_HOLD_SECONDS` at most, and the stream's first connection waits for the first
    beat (`first_sent`), so a new process names its attempt before its stream opens. So the server knows a
    job that was started again before the new attempt stores any step, and gives it a start
    window of its own (see `watchdog.rs`). It is read once, so a beat costs nothing more.

    After the session stops capture (`capture.Session._stop`; contract 3), every beat carries
    `"capture_stopped": <reason>`, a short word (`sink_error`, `writer_behind`, `close_timeout`, ...),
    and no `stack`: the work counter stands still while training goes on, so a stack would read as a
    stuck step that is not one. The stop sends a beat at once, and `close()` sends one last beat,
    bounded by `LAST_BEAT_SECONDS`, when no beat carrying the stop has been taken by the server yet.
    If every one of them is lost and the stream then closes cleanly, the server reads the rank as
    finished: the documented limit. A server built before this key ignores it.

    A beat the server refuses (a retryable UNAVAILABLE when it cannot write the attempt order,
    contract 1) is caught like any failed beat: the next beat, one interval later, names the same
    attempt. Nothing is printed or raised; it is `last_error` until a beat is taken."""

    def __init__(
        self,
        endpoint: str,
        run_id: str,
        rank: int,
        *,
        token: str | None = None,
        tls_root_certs: bytes | str | os.PathLike[str] | None = None,
        interval: float = HEARTBEAT_SECONDS,
        stack_seconds: float | None = STACK_SECONDS,
    ) -> None:
        import pyarrow.flight  # noqa: F401  fail at init, as the sender does, when pyarrow is missing

        self.interval = interval
        self.stack_seconds = stack_seconds
        self._work: int | None = None
        self._work_moved = time.monotonic()
        self._place: Any = None
        self._place_since = 0.0
        self.phase = "train"
        self.capture_stopped: str | None = None
        self.capture_stopped_step: int | None = None
        self._stop_told = False
        self._counter: Any = None
        self.attempt: int | None = None
        self._location = _location(endpoint)
        self._run_id = run_id
        self._rank = rank
        self._token = token if token is not None else os.environ.get(TOKEN_ENV)
        self._from_serve = token is None and not self._token
        _say_cleartext_token(self._location, self._token)
        self._tls_root_certs = (
            _read_tls_root_certs(tls_root_certs)
            if (tls_root_certs is not None or self._location.startswith("grpc+tls://"))
            else None
        )
        self._pid = os.getpid()
        self._changed = threading.Event()
        self._stopped = threading.Event()
        self._call_deadline: float | None = None
        self._sending_last = False
        self.first_sent = threading.Event()
        self.sent = 0
        self.last_error: BaseException | None = None
        self._said_closed = False
        self._thread = threading.Thread(target=self._run, name=f"tensorquill-heartbeat-rank{rank}", daemon=True)
        _flight_shutdown.track(self)
        self._thread.start()

    @property
    def counter(self) -> Any:
        return self._counter

    @counter.setter
    def counter(self, counter: Any) -> None:
        """Set by the session (`capture.py`) as it starts, just after it takes its attempt: the
        attempt is read here, and the next beat is sent now rather than after an interval."""
        self._counter = counter
        if counter is not None:
            self.attempt = self._take_attempt()
            self._changed.set()

    @staticmethod
    def _take_attempt() -> int | None:
        """The attempt of the session starting now: the one the session handing over its counter on
        this thread names as it does (`capture._attempt_handed_over`), so a session started at the
        same moment on another thread cannot lend its own. A counter set by other code gets the last
        attempt `capture` gave out in this process, as before."""
        try:
            from .capture import _attempt_handed_over, _last_attempt
        except Exception:  # noqa: BLE001  a beat without an attempt is a beat as before
            return None
        attempt = _attempt_handed_over()
        return attempt if attempt is not None else (_last_attempt or None)

    def set_phase(self, phase: str) -> None:
        """Name what the process is doing (`train`, `eval`, `checkpoint`, or any short word);
        the server is told at once, not at the next beat."""
        if os.getpid() != self._pid:
            return
        self.phase = str(phase)[:40] or "train"
        self._changed.set()

    def stop_capture(self, reason: str, step: int | None = None) -> None:
        """The session stopped capture (contract 3): from now on every beat says so, with `reason`,
        and the next beat goes at once. Each such beat also carries `capture_stopped_step`
        (detector rules contract, part 7): `step`, the last step the session committed before it
        stopped, or null when it committed none or the caller gives none. Step 0 is a step, not
        null. A value that is not a whole number of 0 or more (a bool among them) is sent as null."""
        if os.getpid() != self._pid or self.capture_stopped is not None:
            return
        ok = isinstance(step, int) and not isinstance(step, bool) and step >= 0
        self.capture_stopped_step = int(step) if ok else None
        self.capture_stopped = str(reason)[:40] or "unknown"
        self._changed.set()

    def exit_thread(self) -> threading.Thread | None:
        """This heartbeat's live worker thread in the owning process, or None."""
        if self._pid != os.getpid() or not self._thread.is_alive():
            return None
        return self._thread

    def stop_for_exit(self) -> None:
        """Signal the heartbeat thread to stop without waiting."""
        self._stopped.set()
        self._changed.set()

    def close(self) -> None:
        if os.getpid() != self._pid:
            return
        self.stop_for_exit()
        self._thread.join(2.0)

    def exit_wait(self, now: float) -> float | None:
        """Remaining seconds of an active heartbeat RPC at `now` (plus any pending last capture-stopped beat), or None."""
        deadline = self._call_deadline
        pending_last = self.capture_stopped is not None and not self._stop_told and not self._sending_last
        if deadline is None:
            return LAST_BEAT_SECONDS if pending_last else None
        remaining = max(0.0, deadline - now)
        return remaining + LAST_BEAT_SECONDS if pending_last else remaining

    def _run(self) -> None:
        import pyarrow.flight as flight

        headers = [(b"authorization", f"Bearer {self._token}".encode())] if self._token else []
        client = None
        if self._counter is None:
            self._changed.wait(FIRST_BEAT_HOLD_SECONDS)
        while not self._stopped.is_set():
            self._changed.clear()
            self._call_deadline = time.monotonic() + BEAT_TIMEOUT_SECONDS
            try:
                if self._stopped.is_set():
                    break
                client = self._beat(flight, client, headers, timeout=BEAT_TIMEOUT_SECONDS)
            finally:
                self._call_deadline = None
            self.first_sent.set()
            if self._stopped.is_set():
                break
            self._changed.wait(self.interval)
        if self.capture_stopped is not None and not self._stop_told:
            self._call_deadline = time.monotonic() + LAST_BEAT_SECONDS
            self._sending_last = True
            try:
                client = self._beat(flight, client, headers, timeout=LAST_BEAT_SECONDS)
            finally:
                self._call_deadline = None
                self._sending_last = False
        _close_quietly(client)

    def _beat(self, flight: Any, client: Any, headers: list[Any], timeout: float) -> Any:
        """Send one beat; the client to use next (None after a failure, so the next beat reconnects)."""
        try:
            if self._from_serve and client is None:
                self._token = served_token(self._location)
            if self._from_serve:
                headers = [(b"authorization", f"Bearer {self._token}".encode())] if self._token else []
            if client is None:
                unusable = _grpc_proxy_unusable(self._location)
                if unusable is not None:
                    self.last_error = ProxyUnusable(proxy_unusable_words(unusable))
                    _say_proxy_unusable(unusable)
                    self._stopped.set()
                    return None
                kwargs: dict[str, Any] = {}
                if self._tls_root_certs is not None:
                    kwargs["tls_root_certs"] = self._tls_root_certs
                if _proxy_channel_options(self._location):
                    kwargs["generic_options"] = _proxy_channel_options(self._location)
                _say_trace_with_proxy_credentials(self._location)
                client = flight.FlightClient(self._location, **kwargs)
            stopped = self.capture_stopped
            stopped_step = self.capture_stopped_step
            payload: dict[str, Any] = {"run_id": self._run_id, "rank": self._rank, "phase": self.phase,
                                       "interval_seconds": self.interval}
            if self.attempt is not None:
                payload["attempt"] = self.attempt
            if stopped is not None:
                payload["capture_stopped"] = stopped
                payload["capture_stopped_step"] = stopped_step
            if self.counter is not None:
                payload["work"] = int(self.counter())
                stack = None if stopped is not None else self._stalled_stack(payload["work"])
                if stack is not None:
                    payload["stack"] = stack
            body = json.dumps(payload).encode()
            for _ in client.do_action(
                flight.Action("heartbeat", body), flight.FlightCallOptions(headers=headers, timeout=timeout)
            ):
                pass
            self.sent += 1
            self.last_error = None
            if stopped is not None:
                self._stop_told = True
            return client
        except BaseException as error:  # noqa: BLE001  a missed beat is the server's to notice
            _close_quietly(client)
            self._failed(error)
            return None

    def _failed(self, error: BaseException) -> None:
        """Keep a failed beat's `error` as `last_error`, read as what it is, and say a connection the server closed
        at once (`ConnectionClosedAtOnce`) once: the stream's line names only the stream, and a stream that is taken
        says nothing, while the server cannot tell this rank alive from frozen. Never raises."""
        try:
            closed = _closed_at_once(self._location, f"{error}")
            self.last_error = closed or _scrubbed(_without_traceback(error), self._token)
            if closed is not None and not self._said_closed and not self._stopped.is_set():
                self._said_closed = True
                print(f"tensorquill: the heartbeat of rank {self._rank} of run {self._run_id!r} is not taken: {closed}. "
                      "Until a beat is taken the server cannot tell this rank alive from frozen. Training continues; "
                      f"a beat is tried again every {self.interval:g} s; said once.", file=sys.stderr)
        except Exception:  # noqa: BLE001  explaining a failure must never be one, and a closed stderr is not either
            pass


    def _stalled_stack(self, work: int) -> dict[str, Any] | None:
        """The threads' stacks once `work` has stood still for `stack_seconds`, else None."""
        now = time.monotonic()
        if work != self._work:
            self._work, self._work_moved, self._place = work, now, None
            return None
        still = now - self._work_moved
        if not self.stack_seconds or still < self.stack_seconds:
            return None
        try:
            threads = thread_stacks()
        except Exception:  # noqa: BLE001  a beat without a stack is still a beat
            return None
        place = next((t["frames"] for t in threads if t["main"]), None)
        if place != self._place:
            self._place, self._place_since = place, now
        return {
            "still_seconds": round(still, 1),
            "unchanged_seconds": round(now - self._place_since, 1),
            "threads": threads,
        }
