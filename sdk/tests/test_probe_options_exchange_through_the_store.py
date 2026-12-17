"""The comparison of probe options through the process group's store, in one process, with a store of its own.

The two-rank cases in test_probe_on_a_model_sharded_across_ranks.py hold what the ranks decide; this file holds how
long a rank can wait at `init` when the store hangs.
"""

from __future__ import annotations

import threading
import time
import types

import pytest

from tensorquill import probe_ranks


class HangingStore:
    """A store whose reads of other ranks' keys hang until `release` is set; this rank's own key is read and written
    at once."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.held: dict[str, str] = {}

    def check(self, keys):
        if all(key in self.held or key.endswith("/0/options") for key in keys):
            return all(key in self.held for key in keys)
        self.release.wait(30.0)
        raise RuntimeError("released")

    def get(self, key):
        return self.held[key]

    def set(self, key, value):
        self.held[key] = value

    def compare_set(self, key, expected, desired):
        self.release.wait(30.0)
        raise RuntimeError("released")


def test_a_store_that_hangs_on_every_other_rank_bounds_the_wait_at_init_whatever_the_world_size(monkeypatch) -> None:
    """Sixteen ranks, the other fifteen's keys hanging in the store: the wait runs out once for all of them, not once
    a rank, so `compare` answers within the wait, the verdict's grace and one store call, and answers on with the
    warning that this rank runs the probe on its own options."""
    store = HangingStore()
    dist = types.SimpleNamespace(
        get_rank=lambda: 0, get_world_size=lambda: 16,
        distributed_c10d=types.SimpleNamespace(_get_default_store=lambda: store),
    )
    monkeypatch.setitem(__import__("sys").modules, "torch.distributed", dist)
    monkeypatch.setattr(probe_ranks, "WAIT_SECONDS", 0.5)
    monkeypatch.setattr(probe_ranks, "_VERDICT_GRACE", 0.5)
    monkeypatch.setattr(probe_ranks, "_CALL_SECONDS", 0.2)
    try:
        started = time.monotonic()
        on, why, warning = probe_ranks.compare({"probe": True}, True)
        took = time.monotonic() - started
    finally:
        store.release.set()
    assert took < 0.5 + 0.5 + 0.2 + 1.0, took
    assert (on, why) == (True, None) and "runs the probe on its own options" in warning, (on, why, warning)
