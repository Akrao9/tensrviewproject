"""The probe on a model FSDP2 shards across two ranks: a coordinated pass that every rank runs at the same step.

Each case is real processes over Gloo on the CPU (`fsdp_probe_worker.py`, run by `_probe_ranks_harness.py` under a
deadline that ends every process), with rank 1's sink healthy unless a case says otherwise. FSDP2 on the CPU needs
PyTorch 2.7, so every case here skips on 2.6.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import _probe_ranks_harness as harness
from _probe_ranks_harness import DEADLINE, needs_cpu_fsdp2, probes, where

pytestmark = needs_cpu_fsdp2

STEPS, PROBE_EVERY = 16, 4
SCHEDULED = list(range(PROBE_EVERY - 1, STEPS, PROBE_EVERY))
HEALTHY = ("--stop-at", "-1")


def _ended_together(run: dict, steps: int = STEPS) -> None:
    assert all(r["in_time"] for r in run["ranks"]), f"a rank did not finish in {DEADLINE:.0f} s: {where(run)}"
    assert [r["code"] for r in run["ranks"]] == [0] * len(run["ranks"]), where(run)
    assert [r["steps"] for r in run["ranks"]] == [steps] * len(run["ranks"]), where(run)


@pytest.fixture(scope="module")
def without_probe(tmp_path_factory: pytest.TempPathFactory) -> dict:
    run = harness.run("fsdp2", tmp_path_factory.mktemp("without") / "run", *HEALTHY, "--no-probe", "--save", steps=STEPS)
    _ended_together(run)
    return run


def _same_parameters(run: dict, without: dict) -> None:
    for rank, (r, w) in enumerate(zip(run["ranks"], without["ranks"])):
        assert r["params"].keys() == w["params"].keys()
        for name in r["params"]:
            assert torch.equal(r["params"][name], w["params"][name]), f"rank {rank}'s {name} moved"
        assert torch.equal(r["rng"]["torch"], w["rng"]["torch"]) and r["rng"]["python"] == w["rng"]["python"], rank


@pytest.mark.parametrize("place", ["before", "inside", "after"])
def test_a_probe_that_raises_on_one_rank_leaves_every_rank_training_and_the_run_unchanged(
    place: str, tmp_path: Path, without_probe: dict
) -> None:
    """Rank 1's probe raises at its second probe step (step 7), before, inside or after the model's forward: both
    ranks train every step inside the deadline, rank 1's record of that step holds the error, rank 0's the results,
    and the parameters and random streams at the end are those of the run without a probe, bit for bit."""
    run = harness.run("fsdp2", tmp_path / place, *HEALTHY, "--raise", place, "--save", steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert [zero["entered"], one["entered"]] == [len(SCHEDULED)] * 2, where(run)
    assert [step for step, _ in probes(zero["records"])] == SCHEDULED
    assert all("error" not in p and p["histograms"] for _, p in probes(zero["records"]))
    found = dict(probes(one["records"]))
    assert sorted(found) == SCHEDULED
    assert f"raises {place} the forward" in found[7].get("error", ""), found[7]
    assert all("error" not in found[s] and found[s]["histograms"] for s in SCHEDULED if s != 7), found
    _same_parameters(run, without_probe)
