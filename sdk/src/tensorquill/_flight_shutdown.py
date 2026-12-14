"""Bound the final wait for Arrow workers, after the capture exit hook has flushed sessions."""

from __future__ import annotations

import atexit
import os
import threading
import time
import weakref
from typing import Any

_senders: weakref.WeakSet[Any] = weakref.WeakSet()
_helpers: weakref.WeakSet[threading.Thread] = weakref.WeakSet()
_beats: weakref.WeakSet[Any] = weakref.WeakSet()
CONNECT_SECONDS = 2
CONNECT_MAX_SECONDS = 20
EXIT_DRAIN_SECONDS = 2 * CONNECT_SECONDS + 1.0
_installed = False
_install_lock = threading.Lock()


def install() -> None:
    """Register before capture's session hook so sessions close first, even if streaming starts later."""
    global _installed
    with _install_lock:
        if not _installed:
            atexit.register(drain)
            _installed = True


def track(sender: Any) -> None:
    install()
    _senders.add(sender)


def track_beat(beat: Any) -> None:
    """Follow a heartbeat, whose thread makes Arrow calls of its own: a beat's call is given 10 seconds, and
    `Heartbeat.close()` waits 2 for the thread."""
    install()
    _beats.add(beat)


def start_helper(thread: threading.Thread) -> None:
    _helpers.add(thread)
    thread.start()


def drain() -> None:
    """Stop retries before Arrow tears down its memory pool. All joins share one deadline.

    A server can leave a native read or close blocked indefinitely. Neither that call nor a fork's
    inherited thread may hold process exit open. A sender can launch its closer while unwinding,
    so take the snapshot of the helpers after waiting for the senders.

    A heartbeat still alive is told to stop and waited for under the same deadline (since Dec 14, 2026), so a
    beat with less than the wait left ends inside it and no new beat starts. A beat blocked in its call for
    longer is left, as a sender's call is: against a listener that accepts and never answers, a beat's call runs
    its 10 seconds, and with 20 senders and one heartbeat the heartbeat's thread was still alive after the whole
    wait of 5 seconds (measured Dec 14, 2026, macOS, pyarrow 26.0.1).
    """
    deadline = time.monotonic() + EXIT_DRAIN_SECONDS
    senders = [s for s in list(_senders) if s._pid == os.getpid() and s._thread.is_alive()]
    beats = [b for b in list(_beats) if b._pid == os.getpid() and b._thread.is_alive()]
    for sender in senders:
        sender._stop_sending()
    for beat in beats:
        beat._stopped.set()
        beat._changed.set()
    for threads in ([s._thread for s in senders], [b._thread for b in beats], _helpers):
        for thread in list(threads):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if thread is not threading.current_thread() and thread.is_alive():
                thread.join(remaining)
