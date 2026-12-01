"""The judge's activation compare does not grow with the run: a step's records are let go once the step is final, so
what a look costs (the steps made into entries, counted) and the memory kept are the same at 500 probe steps and at
32,000, while the result equals the whole-run function's.
"""

from __future__ import annotations

import gc
import tracemalloc

from tensorquill import activation_compare as ac


def _record(rank: int, step: int, ranks: int, blocks: int, params: int, differ: bool = False) -> dict:
    return {"schema_version": 1, "run_id": "long", "rank": rank, "attempt": 1, "step": step,
            "replica": {"v": 1, "launch": "L", "group": list(range(ranks)),
                        "params": {f"p{i}": {"sig": str(step * 1000 + i)} for i in range(params)}},
            "replica_probe": {"v": 1, "launch": "L", "group": list(range(ranks)), "device": "cpu", "device_name": None,
                              "threads": 4, "signature": "fold64-v1", "seed": 0, "input": {"sig": "3"},
                              "parameters": {"count": params, "not_observed": 0}, "buffers": {"sig": "5", "count": 2},
                              "blocks": {f"blocks.{b}": {"shape": [8, 128, 1024], "dtype": "float32",
                                                         "sig": str(step + b + (7 if differ and rank == 1 else 0)),
                                                         "std": 0.5, "abs_max": 1.0, "nonfinite": 0}
                                         for b in range(blocks)}}}


class _Run:
    """A run fed to a compare a probe step at a time, rank 0 one step behind the others, a look after each."""

    def __init__(self, ranks: int = 8, blocks: int = 4, params: int = 8) -> None:
        self.ranks, self.blocks, self.params = ranks, blocks, params
        self.compare = ac.ProbeCompare()
        self.newest = {rank: -1 for rank in range(ranks)}
        self.step = 0

    def past(self, rank: int, launch: object, step: int) -> bool:
        return self.newest[rank] > step

    def advance(self, steps: int = 1) -> None:
        for _ in range(steps):
            for rank in range(self.ranks):
                if rank == 0 and self.step == 0:
                    continue
                given = self.step - 1 if rank == 0 else self.step
                self.compare.take(rank, [ac.probe_part(_record(rank, given, self.ranks, self.blocks, self.params,
                                                               differ=given % 97 == 5))])
                self.newest[rank] = given
            self.step += 1
            self.compare.finalize(self.past)


def test_a_look_costs_the_same_at_500_and_32000_probe_steps() -> None:
    run = _run = _Run()
    costs = {}
    for size in (500, 32_000):
        run.advance(size - run.step)
        before = run.compare.work
        run.advance(1)
        found = run.compare.result()
        costs[size] = (run.compare.work - before, len(run.compare.cells))
    assert costs[500] == costs[32_000], costs
    assert costs[32_000][1] <= 2  # the steps a rank may still give
    assert found["steps"]["count"] == 32_001 and found["differ"]["count"] == len([s for s in range(32_001) if s % 97 == 5])
    assert len(found["differ"]["entries"]) == ac.FULL and found["incidents_total"] == found["differ"]["count"]


def test_the_result_at_every_look_is_the_whole_run_function_s() -> None:
    run = _Run(ranks=3, blocks=3, params=4)
    given: list[dict] = []
    for _ in range(300):
        run.advance(1)
        given = [_record(rank, step, 3, 3, 4, differ=step % 97 == 5)
                 for step in range(run.step) for rank in range(3) if rank != 0 or step < run.step - 1]
        if run.step % 37 == 0:
            assert run.compare.result() == ac.compare_probes(given)
    assert run.compare.result() == ac.compare_probes(given)


def _kept_bytes(steps: int) -> int:
    gc.collect()
    tracemalloc.start()
    run = _Run(ranks=8, blocks=4, params=16)
    run.advance(steps)
    run.compare.result()
    gc.collect()
    held, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return held


def test_the_memory_kept_does_not_grow_with_the_steps() -> None:
    """At 8 ranks, 4 blocks and 16 parameters: what the compare keeps after 2,000 probe steps and after 8,000 is the
    same within 64 KB, once its kept lists are full (the README gives the figures at 48 blocks, 4,000 and 65,000)."""
    small, large = _kept_bytes(2_000), _kept_bytes(8_000)
    assert large < small + 64_000, (small, large)
