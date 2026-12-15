"""Bound the final wait for Arrow workers, after the capture exit hook has flushed sessions."""

from __future__ import annotations

import atexit
import os
import threading
import time
import weakref
from typing import Any

_workers: weakref.WeakSet[Any] = weakref.WeakSet()
_helpers: weakref.WeakSet[threading.Thread] = weakref.WeakSet()
_registry_lock = threading.Lock()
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


def track(worker: Any) -> None:
    """Track a background worker implementing `exit_thread`, `stop_for_exit`, and `exit_wait`."""
    install()
    with _registry_lock:
        _workers.add(worker)


track_beat = track


def start_helper(thread: threading.Thread) -> None:
    with _registry_lock:
        _helpers.add(thread)
    thread.start()


def _drain_budget(workers: list[Any], now: float) -> float:
    """Shared exit wait in seconds: at least `EXIT_DRAIN_SECONDS`, extended to cover the longest remaining
    in-flight call reported by tracked workers (`worker.exit_wait(now)`) plus `EXIT_DRAIN_SLACK_SECONDS`,
    capped at `EXIT_DRAIN_MAX_SECONDS`."""
    budget = float(EXIT_DRAIN_SECONDS)
    cap = max(budget, float(EXIT_DRAIN_MAX_SECONDS))
    for worker in workers:
        wait = worker.exit_wait(now)
        if wait is None:
            continue
        needed = max(0.0, wait) + EXIT_DRAIN_SLACK_SECONDS
        if needed > budget:
            budget = needed
    return min(budget, cap)


def drain() -> None:
    """Stop retries before Arrow tears down its memory pool. All joins share one deadline.

    A server can leave a native read or close blocked indefinitely. Neither that call nor a fork's
    inherited thread may hold process exit open. A sender can launch its closer while unwinding,
    so take the snapshot of the helpers after waiting for the tracked workers.

    The shared deadline starts from `EXIT_DRAIN_SECONDS` (5 s) and extends to cover the longest remaining
    wait reported by active workers (`worker.exit_wait(now)`), plus `EXIT_DRAIN_SLACK_SECONDS` (1 s), capped
    at `EXIT_DRAIN_MAX_SECONDS` (17 s). All workers are told to stop before their waits are read so no new
    call can start unseen. Healthy connections finish inside `close()` or return at once without extending
    the wait.
    """
    with _registry_lock:
        tracked = list(_workers)
    active = [(worker, thread) for worker in tracked if (thread := worker.exit_thread()) is not None]
    workers = [worker for worker, _ in active]
    for worker in workers:
        worker.stop_for_exit()
    now = time.monotonic()
    deadline = now + _drain_budget(workers, now)
    for _, thread in active:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        if thread is not threading.current_thread() and thread.is_alive():
            thread.join(remaining)
    with _registry_lock:
        helpers = list(_helpers)
    for thread in helpers:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        if thread is not threading.current_thread() and thread.is_alive():
            thread.join(remaining)
