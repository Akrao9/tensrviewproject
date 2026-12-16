"""Whether the ranks of a model sharded across ranks run the probe: their probe options, compared once at `init`
through the default process group's store.

On such a model the probe's forward gathers each sharded unit's parameters from every rank, so a probe is run by every
rank at the same step or by none. Which steps are probe steps follows from the count of steps the session has ended
and `probe_every`, so ranks that start with the same options agree on every probe step without a word between them;
`compare` checks at `init` that they did start with the same options, and only then is the probe on.

Each rank whose model FSDP2 shards across ranks puts its options under a key of its own, whether or not it has a
probe. A rank with a probe then waits, at most `WAIT_SECONDS` (less when the store's own timeout is shorter), for
every rank's key, and proposes a verdict: on when every rank's options are the same, off with the reason when they
differ or a rank's key did not come in time. The first verdict proposed is the one kept (`compare_set`), and every
rank takes that one, so a rank whose wait ran out and a late rank that found every key still agree. A rank
reads the store once before it puts its own key in: a rank that cannot read it, or cannot put its own key in, turns
its probe off without giving its options, and the others, missing its key, turn theirs off when their wait runs out.
A rank whose store fails after that, once its key is in, cannot know what the others chose: it runs the probe on its
own options, which is what they chose unless their options differ or another rank's key was missing too; that one
case, a store that fails part-way through the exchange, can leave ranks apart, and the warning names it.

Nothing here runs on the training thread after `init`, and nothing is a collective of the process group.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from typing import Any

from . import tracker

#: Seconds a rank with a probe waits at `init` for every rank's probe options, at most.
WAIT_SECONDS = 60.0

_KEY = "tensorquill/probe/{}/{}/{}"
_exchanges = itertools.count()


def _wait_seconds(store: Any) -> float:
    try:
        wait = max(float(WAIT_SECONDS), 0.0)
    except (TypeError, ValueError):
        wait = 60.0
    try:
        own = store.timeout.total_seconds()
    except Exception:  # noqa: BLE001  a store with no timeout of its own
        own = 0.0
    return own if 0 < own < wait else wait


def _differences(found: dict[int, dict[str, Any]]) -> str:
    """The first ranks whose options differ from the lowest rank's, in words."""
    first = min(found)
    said = []
    for rank in sorted(found):
        if rank == first or found[rank] == found[first]:
            continue
        for name in sorted(set(found[rank]) | set(found[first])):
            if found[rank].get(name) != found[first].get(name):
                said.append(f"rank {rank} has {name}={found[rank].get(name)!r} where rank {first} has "
                            f"{found[first].get(name)!r}")
        if len(said) >= 3:
            break
    return "; ".join(said[:3])


def compare(options: dict[str, Any], wants_probe: bool) -> tuple[bool, str | None, str | None]:
    """Compare this rank's probe `options` with every other rank's: (on, why it is off, a warning to give).

    Off with a reason when they differ, when a rank's options did not come in time, or when this rank could not read
    the store or put its own in. On, with a warning, when the store failed after this rank put its options in (see
    the module's docstring). A rank without a probe only puts its options in, so the others turn theirs off; its own
    answer is off with no reason. Never raises."""
    dist = sys.modules.get("torch.distributed")
    try:
        rank, world = int(dist.get_rank()), int(dist.get_world_size())
        scope = f"{tracker._generation(world) or 0}/{next(_exchanges)}"
        store = dist.distributed_c10d._get_default_store()
        wait = _wait_seconds(store)
        mine = json.dumps(options, sort_keys=True, default=str)
        own = _KEY.format(scope, rank, "options")
    except Exception as error:  # noqa: BLE001
        return False, (f"this rank could not reach the process group's store ({tracker._brief(error)}), so the "
                       "other ranks cannot know it runs the probe"), None
    try:
        tracker._call_bounded(lambda: store.check([own]), wait)
    except Exception as error:  # noqa: BLE001
        return False, (f"this rank could not read the process group's store ({tracker._brief(error)}), so it "
                       "cannot know whether the other ranks run the probe; it gave them no probe options, so they "
                       "turn theirs off too"), None
    try:
        tracker._call_bounded(lambda: store.set(own, mine), wait)
    except Exception as error:  # noqa: BLE001
        return False, (f"this rank could not put its probe options in the process group's store "
                       f"({tracker._brief(error)}), so the other ranks cannot know it runs the probe"), None
    if not wants_probe:
        return False, None, None
    keys = {r: _KEY.format(scope, r, "options") for r in range(world)}
    deadline = time.monotonic() + wait

    def gather() -> tuple[dict[int, dict[str, Any]], list[int]]:
        pause = 0.01
        while True:
            missing = [r for r, key in keys.items() if not store.check([key])]
            if not missing or time.monotonic() >= deadline:
                break
            time.sleep(min(pause, max(deadline - time.monotonic(), 0.0)))
            pause = min(pause * 2, 0.5)
        found = {r: json.loads(store.get(key)) for r, key in keys.items() if r not in missing}
        return found, missing

    try:
        found, missing = tracker._call_bounded(gather, wait + 5.0)
        if missing:
            shown = ", ".join(str(r) for r in missing[:5]) + (" and more" if len(missing) > 5 else "")
            proposed = {"on": False, "why": (
                f"rank{'s' if len(missing) > 1 else ''} {shown} of {world} did not give {'their' if len(missing) > 1 else 'its'}"
                f" probe options through the process group's store within {wait:g} s of this rank's init (call "
                "tensorquill.init on every rank, with the same probe options)")}
        else:
            differ = _differences(found)
            proposed = ({"on": True, "why": None} if not differ else {"on": False, "why": (
                f"the ranks' probe options differ ({differ}), and every rank must run the probe at the same steps")})
        kept = tracker._call_bounded(
            lambda: store.compare_set(_KEY.format(scope, "all", "verdict"), "", json.dumps(proposed)), wait)
        verdict = json.loads(kept)
        return bool(verdict["on"]), (None if verdict["on"] else str(verdict["why"])), None
    except Exception as error:  # noqa: BLE001
        return True, None, (
            f"TensorQuill could not read the other ranks' probe options through the process group's store "
            f"({tracker._brief(error)}) after giving its own, so this rank runs the probe on its own options. The "
            "other ranks run it at the same steps when their options are the same as this rank's and every rank gave "
            "its options; if not, this rank's probe forward waits for ranks that do not run it.")
