"""The records the writer thread decodes from a block of steps, held against a plain reference (Dec 11, 2026).

`Session._decode` takes whole columns out of the block's tensors and zips a step's dictionaries from them,
and `Session._moved_without_grad` keeps its names from those columns, instead of reading every row in
Python. Held here: for sessions with layers watched and none, gradients read every step and every third
step, weight checks inside a block and across blocks, updates, a router, logged values, a parameter that
is frozen, one unused in the forward, a gradient that is not finite, a weight changed by the job's own code
and one whose `main_grad` reads zero, every record holds what a plain reading of each row of the same
block gives for `layers`, `grad_norms`, `grad_norm`, `weight_norms`, `weights_unchanged`, `update_rms`,
`update_not_read` and `grads_not_read`: the same keys in the same order and the same float bits. A block
built by hand adds a seen flag that is NaN (seen, as the truth of a Python float has it), one that is -0.0
(not seen), a weight check at a step whose gradients were not read, and norms whose sum of squares depends
on its order, so that `grad_norm` holds Python's `sum` over the norms in dictionary order on every
interpreter. The update flag column is not a seen flag: since the update readers (Dec 14, 2026) it holds a
code (`capture_updates`): 1 is measured, 2, 3 and 4 are said under `update_not_read` (refused on the
device, stale, shared; each kind once for an optimizer class, at most three), and any other value, -0.0, NaN
and infinity among them, is not measured and not said, row by row whatever else the block holds.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture_updates as cu
from tensorquill.capture import _Block
from tensorquill.capture_stats import _SEEN, STATS

QUIET = dict(heartbeat_seconds=None, stack_seconds=None, quiet=True)
WIDTH = 8
NAN = float("nan")


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(WIDTH, WIDTH)
        self.b = nn.Linear(WIDTH, WIDTH)
        self.n = nn.LayerNorm(WIDTH)
        self.s = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.s * self.b(torch.relu(self.a(self.n(x))))


class Router(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(WIDTH, 4)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.proj(h)
        return logits, logits.argmax(dim=-1)


class Net(nn.Module):
    def __init__(self, blocks: int = 6) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(blocks))
        self.router = Router()
        self.frozen = nn.Parameter(torch.ones(3), requires_grad=False)
        self.unused = nn.Parameter(torch.ones(3))
        self.moved = nn.Parameter(torch.ones(3))
        self.mainz = nn.Parameter(torch.ones(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        logits, choice = self.router(x)
        return x.mean() + logits.softmax(-1).mean() * 0.0 + choice.float().mean() * 0.0


def _run(steps: int = 45, held_moved: bool = True, by_hand: bool = False, **options):
    """A session over `Net`, its `_decode` calls caught: each block's arguments, copied before the call,
    with the names already said as gradients not read, and the records the call gave."""
    torch.manual_seed(0)
    model = Net()
    params = [p for name, p in model.named_parameters() if p.requires_grad and (held_moved or name != "moved")]
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    caught = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=10, **QUIET, **options)
        real = session._decode

        def catching(block):
            saved = _Block(**{field.name: copy.deepcopy(getattr(block, field.name))
                              for field in dataclasses.fields(block)})
            written = set(session._grad_why_written)
            records = copy.deepcopy(real(block))
            caught.append({"block": saved, "written": written, "records": records})
            return records

        session._decode = catching
        x = torch.randn(4, WIDTH)
        for i in range(steps):
            optimizer.zero_grad(set_to_none=True)
            model(x).backward()
            if i % 7 == 3:
                model.blocks[1].a.weight.grad[0, 0] = float("inf")
            if i % 11 == 5:
                model.blocks[2].b.bias.grad[0] = NAN
            with torch.no_grad():
                model.moved.add_(0.01)
                model.mainz.add_(0.01)
            model.mainz.main_grad = torch.zeros(3)
            session.log({"train/loss": float(i)})
            optimizer.step()
            if by_hand:
                session.step()
        session.close()
    return session, [block for block in caught if block["block"].steps]


def _moved(session, names, steps, grad, grad_seen, weight_seen, state, written):
    """Which weights moved with no gradient read, by record, read row by row as the rule in
    `Session._moved_without_grad` states it: the reason's first words, naming the steps between checks."""
    found = {}
    for i, step in enumerate(steps):
        if grad is None or not grad_seen[i]:
            state["every"] = False
            continue
        for name, row in zip(names, grad[i]):
            if row[1]:
                state["had"].add(name)
                if row[0] != 0:
                    state["nonzero"].add(name)
        if not weight_seen[i] or len(grad[i][0]) < 4:
            continue
        seen = weight_seen[i] if isinstance(weight_seen[i], dict) else {}
        if state["every"] and state["since"] is not None:
            ownership = seen.get("held") or seen.get("ownership") or {}
            exempt = set()
            if ownership.get("state") == "known":
                exempt = set((seen.get("read_at_step") or frozenset()) & state["read_at_step"])
                if not seen.get("foreign", True):
                    exempt |= set(ownership.get("unheld") or ())
            stretch = f"at steps {state['since'] + 1} to {step}"
            moved = {}
            for name, row in zip(names, grad[i]):
                if (row[3] == 0 and name not in state["had"] and name not in state["said"]
                        and name not in written and name not in exempt):
                    moved[name] = "weight changed, but no gradient was there when gradients were read " + stretch
            for name, row in zip(names, grad[i]):
                if (row[3] == 0 and name in (seen.get("from_main") or ()) and name in state["had"]
                        and name not in state["nonzero"] and name not in state["said"] and name not in written):
                    moved[name] = "weight changed, but its main_grad was all zero at every read " + stretch
            if moved:
                state["said"].update(moved)
                found[i] = moved
        state["had"], state["every"], state["since"], state["nonzero"] = set(), True, step, set()
        state["read_at_step"] = seen.get("read_at_step") or frozenset()
    return found


def _fresh_state():
    return {"had": set(), "every": True, "since": None, "said": set(), "nonzero": set(), "read_at_step": frozenset(),
            "update_said": {}}


def _expected(session, block, state):
    """The touched keys of each of the block's records, read from its arguments one row at a time."""
    decoded = block["block"]
    steps, floats = decoded.steps, decoded.floats
    names = session.param_names if decoded.param_names is None else decoded.param_names
    n, n_layers, n_params = len(steps), len(session.layer_names), len(names)
    split = n * n_layers * (_SEEN + 1) if n_layers > 0 and floats is not None else 0
    act = floats[:split].reshape(n, n_layers, _SEEN + 1).tolist() if n_layers > 0 and floats is not None else None
    grad_seen, weight_seen = decoded.grad_seen, decoded.weight_seen
    grad = None
    if any(grad_seen) and n_params > 0 and floats is not None and floats.numel() > split:
        grad = floats[split:].reshape(n, n_params, -1).tolist()
    updates, update_seen = decoded.updates, decoded.update_seen
    update = updates.reshape(n, n_params, 2).tolist() if updates is not None and n_params > 0 else None
    kinds = {2.0: "refused_value", 3.0: "stale", 4.0: "shared"}
    records = []
    for i in range(n):
        layers = {}
        if act is not None:
            for name, row in zip(session.layer_names, act[i]):
                if row[_SEEN]:
                    layers[name] = {stat: row[k] for k, stat in enumerate(STATS)}
        norms = {}
        if grad is not None and grad_seen[i]:
            for name, row in zip(names, grad[i]):
                if row[1]:
                    norms[name] = row[0]
        record = {
            "layers": layers,
            "grad_norm": math.sqrt(sum([v * v for v in norms.values()])) if norms else None,
            "grad_norms": norms,
        }
        if grad is not None and weight_seen[i]:
            record["weight_norms"] = {name: row[2] for name, row in zip(names, grad[i])}
            if any(row[3] >= 0 for row in grad[i]):
                record["weights_unchanged"] = [name for name, row in zip(names, grad[i]) if row[3] > 0]
        if update is not None and update_seen and update_seen[i]:
            measured = {name: row[0] for name, row in zip(names, update[i]) if row[1] == 1.0}
            said = [(index, kinds[row[1]]) for index, row in enumerate(update[i]) if row[1] in kinds]
            if measured:
                record["update_rms"] = measured
            for index, kind in said:
                owner = session._updates_tracker._owner.get(index, "")
                kept = state["update_said"].setdefault(owner, [])
                if len(kept) < 3 and kind not in [k for k, _, _ in kept]:
                    kept.append((kind, cu.REASONS[kind].format(name=names[index]), steps[i]))
                    text = kept[0][1] + "".join(f"; and from step {s}: {t}" for _, t, s in kept[1:])
                    record["update_not_read"] = {**record.get("update_not_read", {}), owner: text}
        records.append(record)
    if decoded.update_why:
        records[0]["update_not_read"] = {**decoded.update_why, **records[0].get("update_not_read", {})}
    if decoded.grad_why:
        records[0]["grads_not_read"] = dict(decoded.grad_why)
    for i, moved in _moved(session, names, steps, grad, grad_seen, weight_seen, state, block["written"]).items():
        records[i]["grads_not_read"] = {**records[i].get("grads_not_read", {}), **moved}
    return records


TOUCHED = ("layers", "grad_norm", "grad_norms", "weight_norms", "weights_unchanged", "update_rms")


def _held(session, blocks):
    """Every caught record against the reference, block after block with the reference's state carried
    across them; what was compared, to show the case was reached."""
    state = _fresh_state()
    reached = {key: 0 for key in (*TOUCHED, "grads_not_read", "unseen", "update_not_read")}
    for block in blocks:
        expected = _expected(session, block, state)
        records = block["records"][: len(expected)]
        assert [r["step"] for r in records] == block["block"].steps
        for want, got in zip(expected, records):
            assert list(got)[:9] == ["schema_version", "run_id", "rank", "attempt", "step", "ts", *TOUCHED[:3]]
            order = [key for key in got if key in TOUCHED[3:]]
            assert order == [key for key in TOUCHED[3:] if key in got]
            for key in TOUCHED:
                assert (key in want) == (key in got), key
                if key in want:
                    assert json.dumps(got[key]) == json.dumps(want[key]), key
                    assert repr(got[key]) == repr(want[key]), key
                    reached[key] += bool(want[key])
            assert got.get("update_not_read") == want.get("update_not_read")
            reached["update_not_read"] += "update_not_read" in want
            unread = got.get("grads_not_read", {})
            assert list(unread) == list(want.get("grads_not_read", {}))
            for name, why in want.get("grads_not_read", {}).items():
                if name in (block["block"].grad_why or {}):
                    assert unread[name] == why
                else:
                    assert unread[name].startswith(why), (name, unread[name], why)
            reached["grads_not_read"] += bool(unread)
            reached["unseen"] += bool(want["grad_norms"]) and len(want["grad_norms"]) < len(session.param_names)
    return reached


CASES = {
    "layers, weight checks, updates, router": dict(layers="blocks", weights=3, updates=True, routers={"router": 4}),
    "no layers": dict(layers=[], weights=3, updates=True, routers={"router": 4}),
    "gradients every third step": dict(layers="blocks", grads=3, weights=3),
    "no optimizer ownership": dict(layers="blocks", weights=3, auto_step=False, by_hand=True),
    "a moved weight no optimizer holds": dict(layers="blocks", weights=2, held_moved=False),
    "default capture": dict(layers="blocks"),
    "no weight checks, two columns a parameter": dict(layers="blocks", weights=False, updates=True),
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_session_s_records_equal_the_row_by_row_reading(case):
    session, blocks = _run(**CASES[case])
    assert len(blocks) >= 3
    reached = _held(session, blocks)
    assert reached["layers"] or "layers" in CASES[case] and CASES[case]["layers"] == []
    assert reached["grad_norms"] and reached["unseen"]
    if CASES[case].get("weights"):
        assert reached["weight_norms"]
    if CASES[case].get("updates"):
        assert reached["update_rms"]
    if case in ("layers, weight checks, updates, router", "no optimizer ownership"):
        assert reached["grads_not_read"]
    if "routers" in CASES[case]:
        assert any("moe" in r for block in blocks for r in block["records"])
    assert any("scalars" in r for block in blocks for r in block["records"])


def _order_matters() -> list[list[float]]:
    """Norms whose `grad_norm` has other bits when their squares are summed in reverse or by `math.fsum`:
    the first under the compensated `sum` of Python 3.12 and later, the second under the plain one of
    Python 3.11, each found by a search on such an interpreter (CPython 3.12.3 and 3.9.6, Dec 11, 2026)."""
    vectors = [[7516192768.0, 3.5762786865234375e-07, 7340032.0, 832.0, 6.556510925292969e-07],
               [3072.0, 393216.0, 0.00079345703125, 0.125, 0.02734375, 8.940696716308594e-07]]
    squares = [[v * v for v in vector] for vector in vectors]
    root = math.sqrt
    assert any(root(sum(s)) != root(sum(s[::-1])) and root(sum(s)) != root(math.fsum(s)) for s in squares)
    return vectors


def _by_hand():
    torch.manual_seed(0)
    model = Net(blocks=2)
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), layers="blocks", auto_step=False, **QUIET)
    return session, list(session.param_names), len(session.layer_names)


def _hand_block(names, n_layers, steps, layer_seen, grad_cols, weight_seen, grad_seen, update_cols=None):
    n, n_params = len(steps), len(names)
    act = torch.zeros(n, n_layers, _SEEN + 1, dtype=torch.float64)
    for i, flags in enumerate(layer_seen):
        act[i, :, :_SEEN] = torch.arange(n_layers * _SEEN, dtype=torch.float64).reshape(n_layers, _SEEN) + i
        act[i, :, _SEEN] = torch.tensor(flags, dtype=torch.float64)
    grad = torch.zeros(n, n_params, 4, dtype=torch.float64)
    for i, (norms, seen, weight, unchanged) in enumerate(grad_cols):
        for k, column in enumerate((norms, seen, weight, unchanged)):
            grad[i, :, k] = torch.tensor(column, dtype=torch.float64)
    updates = update_seen = None
    if update_cols is not None:
        updates = torch.zeros(n, n_params, 2, dtype=torch.float64)
        for i, (rms, seen) in enumerate(update_cols):
            updates[i, :, 0] = torch.tensor(rms, dtype=torch.float64)
            updates[i, :, 1] = torch.tensor(seen, dtype=torch.float64)
        updates, update_seen = updates.reshape(-1), [True] * n
    return _Block(
        steps=steps, lrs=[None] * n, floats=torch.cat([act.reshape(-1), grad.reshape(-1)]),
        counts=None, spreads=None, clips=None, clip_seen=[False] * n, grad_seen=grad_seen,
        weight_seen=weight_seen, spread_seen=[False] * n, updates=updates, update_seen=update_seen,
    )


def _check(names: list[str]) -> dict:
    return {"ownership": {"state": "unknown", "reason": "given by the test"}, "dtypes": {"float64": len(names)},
            "from_main": frozenset(names[6:7])}


def test_a_block_built_by_hand_equals_the_row_by_row_reading():
    session, names, n_layers = _by_hand()
    try:
        n_params = len(names)
        first, second = _order_matters()
        pad = [0.0] * (n_params - 4)
        first, second = first + [0.0] * (n_params - len(first)), second + [0.0] * (n_params - len(second))
        ones = [1.0] * n_params
        partial_seen = [1.0, NAN, 0.0, -0.0, float("inf"), 1.0, 1.0] + [0.0] * (n_params - 7)
        codes = [1.0, 2.0, 3.0, 4.0, NAN, -0.0, float("inf"), 0.5, 1.0, 2.0] + [0.0] * (n_params - 10)
        changed = [0.0] * n_params
        first_block = _hand_block(
            names, n_layers, [1, 2, 3, 4],
            layer_seen=[[1.0] * n_layers, [NAN, -0.0] + [0.0] * (n_layers - 2), [0.0] * n_layers, [-1.0] * n_layers],
            grad_cols=[
                (first, ones, ones, [-1.0] * n_params),
                (second, ones, ones, [-1.0] * n_params),
                ([0.5, 2.0, 3.0, 4.0, 5.0, NAN, 0.0] + pad[3:], partial_seen, ones, ones),
                ([0.0] * n_params, [0.0] * n_params, [2.0] * n_params, [1.0, NAN, -0.0, -1.0] + [0.0] * (n_params - 4)),
            ],
            weight_seen=[_check(names), False, False, _check(names)],
            grad_seen=[True, True, True, False],
            update_cols=[(ones, partial_seen), (first, codes), (ones, [0.0] * n_params), (ones, [2.0, 3.0] + [NAN] * (n_params - 2))],
        )
        later = _hand_block(
            names, n_layers, [5, 6],
            layer_seen=[[1.0] * n_layers, [1.0] * n_layers],
            grad_cols=[
                ([1.0] * n_params, [0.0, NAN, 1.0] + [0.0] * (n_params - 3), ones, ones),
                ([1.0] * n_params, [0.0] * n_params, [3.0] * n_params, changed),
            ],
            weight_seen=[False, _check(names)],
            grad_seen=[True, True],
        )
        settled = _hand_block(
            names, n_layers, [7, 8],
            layer_seen=[[1.0] * n_layers, [1.0] * n_layers],
            grad_cols=[
                ([0.0] * n_params, [0.0, NAN, 1.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * (n_params - 7), ones, ones),
                ([0.0] * n_params, [0.0] * n_params, [4.0] * n_params, changed),
            ],
            weight_seen=[False, _check(names)],
            grad_seen=[True, True],
        )
        blocks = []
        for decoded in (first_block, later, settled):
            written = set(session._grad_why_written)
            blocks.append({"block": decoded, "written": written, "records": session._decode(decoded)})
        reached = _held(session, blocks)
        assert reached["unseen"] and reached["weight_norms"] and reached["weights_unchanged"]
        records = [r for b in blocks for r in b["records"]]
        assert "blocks.0" in records[1]["layers"] and "blocks.1" not in records[1]["layers"]
        assert records[3]["layers"] and "weight_norms" in records[3] and records[3]["grad_norms"] == {}
        assert list(records[2]["grad_norms"]) == [names[0], names[1], names[4], names[5], names[6]]
        assert list(records[0]["update_rms"]) == [names[0], names[5], names[6]]
        assert list(records[1]["update_rms"]) == [names[0], names[8]]
        assert records[1]["update_not_read"] == {"": (
            f"{cu.REASONS['refused_value'].format(name=names[1])}; and from step 2: "
            f"{cu.REASONS['stale'].format(name=names[2])}; and from step 2: {cu.REASONS['shared'].format(name=names[3])}")}
        assert "update_rms" not in records[2] and "update_not_read" not in records[2]
        assert "update_rms" not in records[3] and "update_not_read" not in records[3]
        assert reached["update_rms"] and reached["update_not_read"]
        assert records[3]["weights_unchanged"] == [names[0]] and "weights_unchanged" not in records[0]
        assert "grads_not_read" not in records[5]
        unread = records[7]["grads_not_read"]
        assert names[1] not in unread and names[2] not in unread and names[0] in unread
        assert list(unread)[-1] == names[6] and "main_grad was all zero" in unread[names[6]]
        for record, vector in zip(records[:2], (first, second)):
            assert record["grad_norm"] == math.sqrt(sum([v * v for v in vector]))
    finally:
        session.close()
