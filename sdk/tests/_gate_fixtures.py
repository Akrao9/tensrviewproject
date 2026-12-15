"""Gate 1's practice fixture, `seeded`: a synthetic MoE run with one planted routing failure.

Sixty layers of 128 experts; from step 1850 layer 31 sends 36% of its tokens to expert 42 and none to experts 1 to
14. The records have the shape `tensorquill.init` writes, and the tests pass them through the SDK's own writer and
reader. `answer` is what the detectors must report, written out here and never read back from their output.

The code is moved, unchanged, from the MoE bake-off experiment's generator, which left the repository on Dec 14, 2026
with Gate 1's six held-out fixtures; `seeded` is the one fixture that experiment showed. `FIXTURES` and `BY_NAME`
hold it as the generator did, and `GATE_FIXTURES` its records by name. Not a test module.
"""

import math
import random
from dataclasses import dataclass, field
from typing import Callable

from tensorquill.capture import SCHEMA_VERSION, _router_stats

# `attempt` is the time `tensorquill.init` ran, in milliseconds; `ts` is each record's time.
START_MS = 1_700_000_000_000
SECONDS_PER_STEP = 0.5


@dataclass(frozen=True)
class Event:
    """An MoE failure that starts at `step` in `layer` and lasts until `until` (or the end).

    `hot` maps an expert to its share of the router's assignments, `dead` lists experts that
    receive none. With `flagged=False` it is a decoy that the detector must leave alone.
    """

    step: int
    layer: int
    hot: dict[int, float] = field(default_factory=dict)
    dead: tuple[int, ...] = ()
    until: int | None = None
    flagged: bool = True

    def active(self, step: int, layer: int) -> bool:
        return layer == self.layer and step >= self.step and (self.until is None or step <= self.until)


@dataclass(frozen=True)
class Fixture:
    """One synthetic run: its step records, and the failure planted in it.

    `answer` is what the detectors must report, written out here and never read back from
    their output: the incident `kind` and `step`, plus the layer and expert IDs, or the
    parameter or module. `events` lists the MoE samples that carry a planted failure, so a
    check can compare every flagged sample, not only the first.
    """

    name: str
    description: str
    answer: dict
    records: Callable[[], list[dict]]
    steps: tuple[int, ...]
    events: tuple[Event, ...] = ()
    top_k: int = 1

    def flagged_samples(self) -> set[tuple[int, int]]:
        """The (step, layer) pairs a correct detector flags, from the planted events alone."""
        return {
            (step, event.layer)
            for event in self.events if event.flagged
            for step in self.steps if event.active(step, event.layer)
        }


def base_record(run_id: str, step: int) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "rank": 0,
        "attempt": START_MS,
        "step": step,
        "ts": START_MS / 1000 + step * SECONDS_PER_STEP,
        "layers": {},
        "grad_norm": None,
        "grad_norms": {},
    }


def distribute(total: int, weights: list[float]) -> list[int]:
    """Whole numbers in proportion to `weights` that add up to `total` (largest remainder)."""
    scale = sum(weights)
    exact = [total * weight / scale for weight in weights]
    counts = [int(value) for value in exact]
    by_remainder = sorted(range(len(counts)), key=lambda i: (counts[i] - exact[i], i))
    for i in by_remainder[: total - sum(counts)]:
        counts[i] += 1
    return counts


# --- MoE fixtures ----------------------------------------------------------------------


def router_name(layer: int) -> str:
    # The evidence numbers routers from 1 in the order they were captured; the name carries
    # the same number so that "layer 31" means one thing everywhere in this experiment.
    return f"layers.{layer:02}.router"


def routing_counts(
    fixture: str, step: int, layer: int, *, experts: int, tokens: int, top_k: int,
    events: tuple[Event, ...], pinned: dict[int, float], skew: float, noise: float,
) -> list[int]:
    """One router's tokens-per-expert counts at one step, summing to `tokens * top_k`.

    Healthy experts share the assignments in proportion to a per-layer weight (spread by
    `skew`), plus sampling noise of `noise` times a multinomial's. `pinned` experts hold a
    fixed share all the time, as the always-picked experts of a trained model do.
    """
    total = tokens * top_k
    shares = dict(pinned)
    dead: set[int] = set()
    for event in events:
        if event.active(step, layer):
            shares.update(event.hot)
            dead.update(event.dead)
    fixed = {expert: round(share * total) for expert, share in shares.items()}
    free = [expert for expert in range(1, experts + 1) if expert not in fixed and expert not in dead]
    remaining = total - sum(fixed.values())
    layer_rng = random.Random(f"{fixture}/layer/{layer}")
    base = [math.exp(skew * layer_rng.gauss(0, 1)) for _ in range(experts)]
    scale = sum(base[expert - 1] for expert in free)
    step_rng = random.Random(f"{fixture}/step/{step}/layer/{layer}")
    weights = [0.0] * experts
    for expert in free:
        expected = remaining * base[expert - 1] / scale
        jitter = noise * step_rng.gauss(0, 1) / math.sqrt(expected)
        weights[expert - 1] = base[expert - 1] * max(0.0, 1.0 + jitter)
    counts = distribute(remaining, weights)
    for expert, count in fixed.items():
        counts[expert - 1] = count
    assert sum(counts) == total and max(counts) <= tokens
    return counts


def moe_records(
    name: str, *, steps: tuple[int, ...], layers: int, experts: int, tokens: int,
    top_k: int = 1, events: tuple[Event, ...] = (), pinned: dict[int, float] | None = None,
    skew: float = 0.15, noise: float = 1.0,
) -> Callable[[], list[dict]]:
    def build() -> list[dict]:
        records = []
        for step in steps:
            counts = {
                router_name(layer): routing_counts(
                    name, step, layer, experts=experts, tokens=tokens, top_k=top_k,
                    events=events, pinned=pinned or {}, skew=skew, noise=noise,
                )
                for layer in range(1, layers + 1)
            }
            records.append({
                **base_record(name, step),
                "moe": counts,
                "moe_top_k": {router: top_k for router in counts},
                "moe_stats": {router: _router_stats(row) for router, row in counts.items()},
            })
        return records

    return build


SEEDED_STEPS = (1750, 1800, 1850, 1900)
SEEDED_EVENTS = (Event(step=1850, layer=31, hot={42: 0.36}, dead=tuple(range(1, 15))),)

FIXTURES = (
    Fixture(
        "seeded",
        "MoE, 60 layers x 128 experts. From step 1850 layer 31 sends 36% of tokens to expert 42"
        " and none to experts 1-14.",
        {"kind": "moe_imbalance", "step": 1850, "layer": 31, "overloaded": [42], "dead": list(range(1, 15))},
        moe_records("seeded", steps=SEEDED_STEPS, layers=60, experts=128, tokens=128_000,
                    events=SEEDED_EVENTS, skew=0.0, noise=0.0),
        SEEDED_STEPS, SEEDED_EVENTS,
    ),
)
BY_NAME = {fixture.name: fixture for fixture in FIXTURES}
GATE_FIXTURES = {name: fixture.records() for name, fixture in BY_NAME.items()}
