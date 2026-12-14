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
CONNECT_SECONDS = 2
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


def start_helper(thread: threading.Thread) -> None:
    _helpers.add(thread)
    thread.start()


def drain() -> None:
    """Stop retries before Arrow tears down its memory pool. All joins share one deadline.

    A server can leave a native read or close blocked indefinitely. Neither that call nor a fork's
    inherited thread may hold process exit open. A sender can launch its closer while unwinding,
    so take the snapshot of the helpers after waiting for the senders.
    """
    deadline = time.monotonic() + EXIT_DRAIN_SECONDS
    senders = [s for s in list(_senders) if s._pid == os.getpid() and s._thread.is_alive()]
    for sender in senders:
        sender._stop_sending()
    for threads in ([s._thread for s in senders], _helpers):
        for thread in list(threads):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if thread is not threading.current_thread() and thread.is_alive():
                thread.join(remaining)
