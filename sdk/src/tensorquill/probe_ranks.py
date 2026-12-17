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
rank takes that one, so a rank whose wait ran out and a late rank that found every key still agree. Every store call
that fails is tried again until the wait runs out, and the verdict a few seconds past it, so a store that fails for a
while costs nothing.

A rank reads the store once before it puts its own key in: a rank that cannot read it turns its probe off without
giving its options, and the others, missing its key, turn theirs off when their wait runs out. A rank whose write of
its key fails or times out puts the verdict off before it answers off, since a write that timed out can still land
and a rank that then found every key would otherwise run the probe; it takes whatever verdict is kept, so when
another rank's on came first (its key did land) it runs the probe with them. A rank that formed an off verdict and
could not write it answers off, as the others do on the same keys.

What no exchange through the store alone can close: a store that fails for good on a rank once its key is in, so
that it can read neither the keys nor the verdict. It cannot know what the others chose, and the last word between
ranks can always be lost; a collective would close it but hangs on a rank that never calls `init`. That rank runs
the probe on its own options, which is what the others chose unless their options differ or a rank's key was
missing, and the warning names it. Its write of the off verdict failing too, after its own write timed out and then
landed, is the same case.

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


#: Seconds past the wait a rank goes on trying to put or read the verdict in the store.
_VERDICT_GRACE = 5.0
#: Seconds one store call is given at least, also when the wait has run out.
_CALL_SECONDS = 1.0


def _wait_seconds(store: Any) -> float:
    wait = WAIT_SECONDS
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
    the store or put its own in. On, with a warning, when the store failed after this rank put its options in and
    no verdict could be read (see the module's docstring). A rank without a probe only puts its options in, so the
    others turn theirs off; its own answer is off with no reason. Each store call that fails is tried again until the
    wait runs out (`_retried`). Never raises."""
    dist = sys.modules.get("torch.distributed")
    try:
        rank, world = int(dist.get_rank()), int(dist.get_world_size())
        scope = f"{tracker.restart_generation(world) or 0}/{next(_exchanges)}"
        store = dist.distributed_c10d._get_default_store()
        wait = _wait_seconds(store)
        mine = json.dumps(options, sort_keys=True, default=str)
        own = _KEY.format(scope, rank, "options")
        verdict_key = _KEY.format(scope, "all", "verdict")
    except Exception as error:  # noqa: BLE001
        return False, (f"this rank could not reach the process group's store ({tracker._brief(error)}), so the "
                       "other ranks cannot know it runs the probe"), None
    deadline = time.monotonic() + wait

    def settle(proposed: dict[str, Any]) -> dict[str, Any]:
        """The verdict kept in the store: `proposed` unless another rank's came first (`compare_set`)."""
        return json.loads(_retried(
            lambda: store.compare_set(verdict_key, "", json.dumps(proposed)), deadline + _VERDICT_GRACE))

    try:
        _retried(lambda: store.check([own]), deadline)
    except Exception as error:  # noqa: BLE001
        return False, (f"this rank could not read the process group's store ({tracker._brief(error)}), so it "
                       "cannot know whether the other ranks run the probe; it gave them no probe options, so they "
                       "turn theirs off too"), None
    try:
        _retried(lambda: store.set(own, mine), deadline)
    except Exception as error:  # noqa: BLE001
        why = (f"this rank could not put its probe options in the process group's store ({tracker._brief(error)}), "
               "so the other ranks cannot know it runs the probe")
        try:
            verdict = settle({"on": False, "why": why})
        except Exception:  # noqa: BLE001  the write may still land and a rank find it: the case left open
            return False, why, None
        return wants_probe and bool(verdict["on"]), (None if verdict["on"] else str(verdict["why"])), None
    if not wants_probe:
        return False, None, None
    keys = {r: _KEY.format(scope, r, "options") for r in range(world)}
    found: dict[int, dict[str, Any]] = {}
    failed: BaseException | None = None
    pause = 0.01
    while True:
        tried, failing = False, None
        for r, key in keys.items():
            if r in found:
                continue
            if time.monotonic() >= deadline:
                break
            tried = True
            try:
                if tracker.call_bounded(lambda key=key: store.check([key]), _bound(deadline)):
                    found[r] = json.loads(tracker.call_bounded(lambda key=key: store.get(key), _bound(deadline)))
            except Exception as error:  # noqa: BLE001  tried again until the wait runs out
                failing = error
        if tried:
            failed = failing  # the last round that read anything says whether the store still fails
        if len(found) == world or time.monotonic() >= deadline:
            break
        time.sleep(min(pause, max(deadline - time.monotonic(), 0.0)))
        pause = min(pause * 2, 0.5)
    missing = [r for r in keys if r not in found]
    proposed: dict[str, Any] | None = None
    if missing and failed is None:
        shown = ", ".join(str(r) for r in missing[:5]) + (" and more" if len(missing) > 5 else "")
        proposed = {"on": False, "why": (
            f"rank{'s' if len(missing) > 1 else ''} {shown} of {world} did not give {'their' if len(missing) > 1 else 'its'}"
            f" probe options through the process group's store within {wait:g} s of this rank's init (call "
            "tensorquill.init on every rank, with the same probe options)")}
    elif not missing:
        differ = _differences(found)
        proposed = ({"on": True, "why": None} if not differ else {"on": False, "why": (
            f"the ranks' probe options differ ({differ}), and every rank must run the probe at the same steps")})
    try:
        if proposed is None:
            verdict = json.loads(_retried(lambda: store.get(verdict_key) if store.check([verdict_key]) else _raise(
                failed), deadline + _VERDICT_GRACE))
        else:
            verdict = settle(proposed)
        return bool(verdict["on"]), (None if verdict["on"] else str(verdict["why"])), None
    except Exception as error:  # noqa: BLE001
        if proposed is not None and not proposed["on"]:
            return False, str(proposed["why"]), None
        return True, None, (
            f"TensorQuill could not read the other ranks' probe options through the process group's store "
            f"({tracker._brief(failed or error)}) after giving its own, so this rank runs the probe on its own options. The "
            "other ranks run it at the same steps when their options are the same as this rank's and every rank gave "
            "its options; if not, this rank's probe forward waits for ranks that do not run it.")


def _raise(error: BaseException | None) -> Any:
    raise error if error is not None else RuntimeError("no verdict in the store yet")


def _bound(deadline: float) -> float:
    """How long one store call may take: the time left to `deadline`, and at least `_CALL_SECONDS`."""
    return max(deadline - time.monotonic(), _CALL_SECONDS)


def _retried(call: Any, deadline: float) -> Any:
    """`call()`, bounded by the time left to `deadline` and tried again after a failure until then; the last
    failure is raised. A call that timed out may still land in the store after this gave up on it."""
    pause = 0.01
    while True:
        try:
            return tracker.call_bounded(call, _bound(deadline))
        except Exception:  # noqa: BLE001
            if time.monotonic() >= deadline:
                raise
        time.sleep(min(pause, max(deadline - time.monotonic(), 0.0)))
        pause = min(pause * 2, 0.5)
