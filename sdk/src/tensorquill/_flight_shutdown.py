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
CONNECT_MAX_SECONDS = 8
EXIT_DRAIN_SECONDS = 2 * CONNECT_SECONDS + 1.0
EXIT_DRAIN_MAX_SECONDS = 2 * CONNECT_MAX_SECONDS + 1.0
EXIT_DRAIN_SLACK_SECONDS = 1.0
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


def _drain_budget(senders: list[Any], beats: list[Any], now: float) -> float:
    """Shared exit wait in seconds: at least `EXIT_DRAIN_SECONDS`, extended to cover the longest remaining active
    connection handshake or heartbeat RPC plus `EXIT_DRAIN_SLACK_SECONDS`, capped at `EXIT_DRAIN_MAX_SECONDS`."""
    budget = float(EXIT_DRAIN_SECONDS)
    cap = max(budget, float(EXIT_DRAIN_MAX_SECONDS))
    for worker in (*senders, *beats):
        active = worker._exit_deadline()
        if active is None:
            continue
        needed = active - now + EXIT_DRAIN_SLACK_SECONDS
        if needed > budget:
            budget = needed
    return min(budget, cap)


def drain() -> None:
    """Stop retries before Arrow tears down its memory pool. All joins share one deadline.

    A server can leave a native read or close blocked indefinitely. Neither that call nor a fork's
    inherited thread may hold process exit open. A sender can launch its closer while unwinding,
    so take the snapshot of the helpers after waiting for the senders.

    The shared deadline starts from `EXIT_DRAIN_SECONDS` (5 s) and extends to cover the remaining
    time of active connection handshakes (capped at `CONNECT_MAX_SECONDS`, 8 s, so DNS plus handshake
    is at most 16 s) and active heartbeat RPCs (10 s), plus `EXIT_DRAIN_SLACK_SECONDS` (1 s), capped
    at `EXIT_DRAIN_MAX_SECONDS` (17 s). All senders and heartbeats are told to stop before their
    active deadlines are read so no new call can start unseen. Healthy connections finish inside
    `close()` or return at once without extending the wait.
    """
    senders = [s for s in list(_senders) if s._pid == os.getpid() and s._thread.is_alive()]
    beats = [b for b in list(_beats) if b._pid == os.getpid() and b._thread.is_alive()]
    for sender in senders:
        sender._stop_sending()
    for beat in beats:
        beat._stopped.set()
        beat._changed.set()
    now = time.monotonic()
    deadline = now + _drain_budget(senders, beats, now)
    for threads in ([s._thread for s in senders], [b._thread for b in beats], _helpers):
        for thread in list(threads):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if thread is not threading.current_thread() and thread.is_alive():
                thread.join(remaining)
