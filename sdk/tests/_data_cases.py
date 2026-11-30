"""The data and checkpoint record sets of `test_data_server.py`, which the golden files are made from.

Moved here from `test_data_server.py` by lane 1 of the one-engine work on Nov 30, 2026, unchanged, so that
`_cases.CASES` (and the tests that judge the golden record sets in Python alone) can be built without
`pyarrow`, which `test_data_server.py` needs for its own tests. `test_data_server.py` imports every name back.
"""

from __future__ import annotations

import hashlib

from _records import record


def hx(tag: object) -> str:
    return hashlib.blake2b(str(tag).encode(), digest_size=8).hexdigest()


ORDERS = ["a", "b", "b", "c", "d", "e", "f", "g", "h", "i", "j"]  # epoch 2 repeats epoch 1's order
FULL = {"model": {"tensors": 4}, "optimizer": {"entries": 2, "step": 25}, "scheduler": {"last_epoch": 25},
        "scaler": {"scale": 65536.0}, "rng": {}, "data": {}}


def tag(step: int) -> str:
    return f"{ORDERS[step // 10]}-{step % 10}"


def row(step, attempt, drawn, *, scale=None, **extra):
    data = {"batches": 0} if drawn is None else {
        "batches": 1, "batch_hash": hx(drawn), "epoch": step // 10, "sampler_epoch": 0, "shuffle": True}
    values = {"data": data, "scalars": {"train/loss": 2.0 - step / 1000 + attempt / 100},
              "lr": [1e-3 * min(1.0, (step + 1) / 20)], **extra}
    if scale is not None:
        values["grad_scale"] = scale
    return record(step, attempt, **values)


def attempts() -> list[tuple[str, list[dict]]]:
    """One rank over five attempts, with every data and checkpoint kind among things that must
    not confuse them."""
    first = []
    for step in range(60):
        r = row(step, 1, None if 30 <= step <= 32 else tag(step), scale=65536.0 if step < 40 else 32768.0)
        if step == 24:
            r["checkpoint"] = {"save": {"components": FULL, "after_step": 24}}
        if step == 49:
            r["checkpoint"] = {"save": {"components": {k: v for k, v in FULL.items() if k != "rng"}, "after_step": 49}}
        first.append(r)
    # Resumed at 50 from the save after 49 and replays the batches of five steps before, with a
    # partial checkpoint, a fresh optimizer and the scaler at its initial value.
    second = [row(s, 2, tag(s - 5), scale=65536.0) for s in range(50, 80)]
    second[0]["checkpoint"] = {
        "load": {"components": {"model": {}, "optimizer": {"entries": 2}, "data": {}}},
        "optimizer": {"entries_before": 0, "entries_after": 2, "step_after": 1},
    }
    second[19]["checkpoint"] = {"save": {"components": {**FULL, "scheduler": {"last_epoch": 70}}, "after_step": 69}}
    # Resumed at 70 from attempt 2's save after 69 (no load manifest): a good resume.
    third = [row(s, 3, tag(s - 5), scale=65536.0) for s in range(70, 90)]
    third[0]["checkpoint"] = {"optimizer": {"entries_before": 2, "entries_after": 2, "step_after": 71}}
    # Resumed at 95, past attempt 3's end: draws the batch attempt 3 drew at 85. It records
    # nothing about its state, so the last save (after 69) is assumed: its scheduler is far behind.
    fourth = [row(s, 4, tag(s - 15)) for s in range(95, 100)]
    # Resumed at 100 with batches never drawn: cannot be told from a correct resume.
    fifth = [row(s, 5, f"new-{s}") for s in range(100, 110)]
    return [
        ("before the repeat", first[:12]), ("the repeated epoch", first[12:23]), ("into the stall", first[23:31]),
        ("the rest of attempt 1", first[31:]), ("the first row of a bad resume", second[:1]),
        ("the bad resume goes on", second[1:]), ("a good resume", third), ("a resume past the end", fourth),
        ("a resume with new batches", fifth),
    ]


def edges() -> dict[str, list[dict]]:
    """Short runs for the rules' edges, each judged the same by both."""
    def run(name, tags, **fields):
        out = []
        for step, (epoch, drawn) in enumerate(tags):
            data = {"batches": 0} if drawn is None else {"batches": 1, "batch_hash": hx(drawn), "epoch": epoch, **fields}
            out.append(record(step, run=name, data=data))
        return out

    def passes(orders, length, **fields):
        return [(e, f"{o}-{p}") for e, o in enumerate(orders) for p in range(length)]

    return {
        "same-batch": run("same-batch", [(0, 1), (0, 2), (0, 2), (0, 2), (0, 2), (0, 3)]),
        "two-only": run("two-only", [(0, 1), (0, None), (0, None), (0, 2), (0, 3)]),
        "kept-order": run("kept-order", passes("aa", 4), shuffle=False),
        "short-epochs": run("short-epochs", passes("ab", 2) + [(2, "b-0"), (2, "b-1")], shuffle=True),
        "one-batch-epochs": run("one-batch-epochs", passes("aaa", 1), shuffle=True),
        "starts-alike": run("starts-alike", passes("a", 5) + [(1, "a-0"), (1, "a-1"), (1, "z-2")], shuffle=True),
        "unknown-shuffle": run("unknown-shuffle", passes("cc", 3)),
        # Epochs 0 and 2 in one order, with no epoch 1 recorded: not consecutive, not compared.
        "skipped-epoch": run("skipped-epoch", [(0, "a-0"), (0, "a-1"), (2, "a-0"), (2, "a-1")], shuffle=True),
    }
