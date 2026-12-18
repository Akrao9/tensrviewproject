"""Blocks compiled one by one (`Module.compile` on each block, as a training framework's compile step does) run as
compiled under capture as without it.

Without TensorQuill PyTorch compiles a stack of identical blocks compiled one by one into two entries of the
block's forward, whatever the number of blocks: one for the first block, whose input needs no gradient, and one for
the rest. Before this was held, capture gave every block an entry of its own and PyTorch stopped at its limit of 8:
with the hook on the block (the default) PyTorch compiles the hook as a function of its own beside the forward and
gave up on the hook; with hooks on the layers inside a block (every layer watched) they are traced inside the
forward and it gave up on the forward. The guard that failed was the statistics hook's row, a Python integer the
hook closed over; on PyTorch 2.6 also each router's own buffers, marked for CUDA graphs with 2.6's default guard on
which tensor they are, and the `indices=` and `logits=` objects `routers="auto"` made for each router.

Compiled entries, measured on the CPU on Dec 16, 2026 with the aot_eager backend, three training steps, PyTorch
2.6.0 (Linux, Python 3.11) and 2.15.0 (macOS, Python 3.12) alike, the same for 12, 24 and 30 blocks:

    capture                    block's forward   hook as its own function   limit hit
    none                       2                 -                          no
    blocks, before             2                 8                          yes, in the hook
    every layer, before        8                 - (traced in the forward)  yes, in the forward
    blocks, now                2                 1                          no
    every layer, now           2                 -                          no

With 2 blocks the forward and the hook already had 2 entries each before, so 2 blocks prove nothing.

What each hook closes over (`INVENTORY`), and what PyTorch guards of it, read from its guards in the same runs
(a tensor's "metadata" is its dtype, shape, strides, device and gradient flag, not which tensor it is):

    statistics hook   buf, stat_idx (shared)      metadata on both
                      phase (shared)              its type and `on` on both
                      index (the row, own)        metadata on both
                      row (the integer, own)      nothing: held only by `kept_eager` and `write_eager`, which
                                                  are never traced (in `read`, 2.6 guarded it by value)
                      held (own)                  its type on 2.6 where the hook is traced inside a forward
                      problems, traced (own)      nothing where an output is read; where it is refused,
                                                  `refuse` is traced too and the blocks still share
                                                  (`test_blocks_whose_output_is_refused_share_entries_`
                                                  `and_are_each_named`)
    router hook       counts, entropy (own)       metadata on both (marked static, not guarded by identity)
                      the seven small constant    metadata on 2.6; on 2.15 the one the path taken reads
                      tensors (own)
                      spec (own)                  its type; n_experts and top_k by value on both; scoring by
                                                  value and indices and logits by identity on 2.6; on 2.15
                                                  indices and logits not by identity
                      experts, sigmoid (same)     by value on 2.6; sigmoid alone on 2.15
                      phase (shared)              its type and `on` on both
                      held, traced (own)          held's type on 2.6; traced nothing

So routers given by hand an `indices=` or `logits=` object of their own each still get a compiled entry each on 2.6,
up to the limit of 8 (with one such object for each router in the `routers="auto"` form, the forward had 8 entries
at 12 and at 30 blocks, against 2 without capture); one object shared by the routers does not. That is the user's
object, left as it is given.

The probe's hooks (`probe=`), a pre-hook and a hook on each block, close over the session's one `ProbeState` and
hold the block's name as a default argument; while no probe runs they return before reading anything, and the probe
runs each block's forward without the compiler (`torch.compiler.set_stance("force_eager")`, which PyTorch 2.6.0
has too). With a probe every second step, on 12 and 30 blocks in both positions, the block's forward keeps the
entries it has without the probe (2), none is added after the first step, the statistics hook's own entries and the
graphs compiled in all are those of the run without the probe, no graph is compiled and no compiled call is made
while the probe runs, every step's statistics equal the run's without the probe, and no hook is added to or
removed from any module after `init`, at a probe or at `close()`. Measured on PyTorch 2.15.0 (macOS) and 2.6.0
(Linux container), Dec 16, 2026. The same holds with an attention reader (`attention_readers=`) that puts a kernel
calling `scaled_dot_product_attention` in each block's `kernel` for the probe's pass and the very kernel back after
it, on 12 blocks (PyTorch 2.15.0 and 2.11.0 on macOS, 2.6.0 with Python 3.11 in a Linux container, Dec 18, 2026); with the eager stance taken out its 2 rows fail, and
a reader that puts back a new kernel of the same type in place of the block's own still adds no entry.

Not equal to the run without capture: with every layer watched, a model called without gradients in training mode
as well as in evaluation mode gets one entry more, for any number of blocks
(`test_every_layer_watched_adds_one_entry_for_forwards_without_gradients_in_both_training_modes`).

Each test was broken on purpose and the break taken out again, on both versions unless said (53 tests):
- the row a closed-over integer again (the previous statistics hook): 36 fail on 2.6 and 33 on 2.15, among them the
  hook's fixed count on default capture and the forward's count with every layer watched; the refused-output tests
  fail on 2.6 alone;
- the integer read in `read` again in eager mode, the compiled path unchanged: on 2.6 9 fail (the hook's fixed
  count, two kinds of block with every layer watched, forwards between steps, refused outputs, the inventory), on
  2.15 the inventory alone;
- two blocks' rows swapped: the 4 per-block statistics tests fail, both positions, eager and aot_eager backends;
- two routers' counts buffers swapped: all 24 router tests fail; their entropy buffers swapped: the 12 router tests
  with token entropy fail;
- the buffers marked with a guard on which tensor they are: 25 fail (the 24 router tests and the inventory);
- the buffers not marked at all (the mark raising inside `_mark_static`): the inventory fails;
- one `_AutoIndices` and `_AutoLogits` for each router in `routers="auto"`: on 2.6 the 12 router tests of that
  form and the inventory fail, on 2.15 the inventory alone;
- PyTorch's limit raised at `init`: the 3 settings tests fail;
- the probe sent through the blocks' compiled calls (the eager stance taken out of `probe._open_probe`): the 4 rows
  of the probe's entry test fail on the forward's count, 3 entries against 2 (2.15.0, Dec 16, 2026);
- the probe's hooks put on the blocks at the first probe instead of at `init`: the 2 rows of the hook test fail, and
  the entry test passes, since a hook added after the first compiled call does not run in it (2.15.0, Dec 16, 2026).

Not run here: CUDA graphs, BF16 and a GPU (the buffers are still marked static for CUDA graphs; what PyTorch's
CUDA graph trees do with an unguarded static buffer that differs between blocks is for a GPU run).
"""

from __future__ import annotations

import inspect
import io
import json
import logging
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

import tensorquill
from tensorquill.capture import Router
from tensorquill import router_registry as _router_registry
from tensorquill.capture_options import _auto_routers

from _attention_kernels import KernelReader, OwnKernel

WIDTH = 16
SIZES = (2, 12, 24, 30)
POSITIONS = ("blocks", "all")


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(WIDTH, WIDTH)
        self.b = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        return x + self.b(torch.relu(self.a(x)))


class Stack(nn.Module):
    """Blocks in one `ModuleList`, each called on its input scaled by a factor of its own, so no two blocks
    see the same values."""

    def __init__(self, blocks) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(WIDTH, 1)
        self.scales = [0.5 + i / len(self.blocks) for i in range(len(self.blocks))]

    def forward(self, x):
        for scale, block in zip(self.scales, self.blocks):
            x = block(x * scale)
        return self.head(x)


def _entries(fn) -> int:
    return len(_debug_get_cache_entry_list(fn.__code__))


def _limit() -> tuple[str, int]:
    """PyTorch's limit of compiled entries for one function, under the name this version has: `recompile_limit`
    (2.15.0, which also answers to the older name) or `cache_size_limit` (2.6.0). Read, never set."""
    config = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(config, name):
            return name, getattr(config, name)
    raise AssertionError("this PyTorch names its limit of compiled entries neither way")


class _DynamoLog:
    """What `torch._dynamo` logs while it is open, where PyTorch says it hit its limit."""

    def __enter__(self):
        self.stream = io.StringIO()
        self.handler = logging.StreamHandler(self.stream)
        logging.getLogger("torch._dynamo").addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        logging.getLogger("torch._dynamo").removeHandler(self.handler)

    def limit_hits(self) -> list[str]:
        return [line for line in self.stream.getvalue().splitlines() if "hit config." in line]


def _version() -> tuple[int, int]:
    return tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])  # type: ignore[return-value]


MEASURED = _version() in {(2, 6), (2, 15)}
"""Whether this PyTorch is one the stated numbers below were measured on. On another version the tests hold what
holds on any (the same count for every number of blocks, below the limit, as without capture) and not the
numbers themselves."""

FORWARD_ENTRIES = 2
"""Compiled entries of this file's block's forward without capture, for any number of blocks: one for the first
block, whose input needs no gradient, and one for the rest."""

EXTRA_EVERY_LAYER = 1
"""Entries of the block's forward added with every layer watched when the model is called without gradients in
both training modes (the every-layer test of forwards without gradients below)."""

HOOK_ENTRIES = {"steps": 1, "_evaluate": 2, "_every_mode": 3}
"""Compiled entries of the statistics hook on a block compiled on its own, which PyTorch compiles as a function of
its own beside the block's forward, for any number of blocks: 1 for training steps alone, 2 with an evaluation
forward between them (`_evaluate`), 3 with the model called under both gradient modes and both training modes
between them (`_every_mode`). The same on PyTorch 2.6.0 (Linux, Python 3.11) and 2.15.0 (macOS, Python 3.12),
measured on the CPU on Dec 16, 2026."""


def _hook_function(module: nn.Module):
    """The statistics hook on `module`, the one forward hook capture puts there besides the probe's (`post`)."""
    hooks = [hook for hook in module._forward_hooks.values() if hook.__name__ != "post"]
    assert len(hooks) == 1
    return hooks[0]


def _run(n: int, capture: str | None, *, steps: int = 3, blocks=None, backend: str | None = "aot_eager", between=None,
         stack=Stack, tokens: int = 4, **init):
    """Train a stack of `n` blocks, each compiled on its own before its first call, for `steps` steps from one
    seed on batches of `tokens` rows, calling `between` with the model after each step; with `capture` a session
    started before the first call, watching the blocks (`"blocks"`), every layer (`"all"`) or the routers alone
    (`"routers"`). Returns what was counted."""
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    torch.manual_seed(0)
    model = stack(blocks() if blocks else [Block() for _ in range(n)])
    for block in model.blocks if backend is not None else ():
        block.compile(backend=backend)
    sink = tensorquill.MemorySink()
    session = None
    if capture is not None:
        watch = {"capture": "routers"} if capture == "routers" else {"capture": "full", "layers": capture}
        session = tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, **watch, **init)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    forwards = sorted({type(b).forward for b in model.blocks}, key=lambda f: f.__qualname__)
    after_first = None
    with _DynamoLog() as log:
        for step in range(steps):
            opt.zero_grad()
            model(torch.randn(tokens, WIDTH)).sum().backward()
            opt.step()
            if step == 0:
                after_first = [_entries(f) for f in forwards]
            if between is not None:
                between(model)
    hook = None
    if session is not None:
        if capture != "routers":
            hook = _hook_function(model.blocks[0] if capture == "blocks" else model.blocks[0].a)
        session.close()
    counters = torch._dynamo.utils.counters
    return {
        "forward": [_entries(f) for f in forwards],
        "forward_after_first_step": after_first,
        "hook": _entries(hook) if hook is not None else None,
        "limit_hits": log.limit_hits(),
        "graph_breaks": dict(counters["graph_break"]),
        "records": sink.records,
    }


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("n", SIZES)
def test_the_block_forward_compiles_as_often_under_capture_as_without(n, position):
    plain = _run(n, None)
    watched = _run(n, position)
    if MEASURED:
        assert plain["forward"] == [FORWARD_ENTRIES]
    assert watched["forward"] == plain["forward"]
    assert watched["forward_after_first_step"] == plain["forward_after_first_step"]
    assert watched["limit_hits"] == [] and plain["limit_hits"] == []
    assert watched["graph_breaks"] == {} and plain["graph_breaks"] == {}
    assert len(watched["records"]) == 3


def test_the_hook_on_a_compiled_block_has_a_fixed_number_of_entries():
    hooks = set()
    for n in SIZES:
        watched = _run(n, "blocks")
        assert watched["limit_hits"] == [], n
        hooks.add(watched["hook"])
    assert len(hooks) == 1
    assert 1 <= min(hooks) and max(hooks) < _limit()[1]
    if MEASURED:
        assert hooks == {HOOK_ENTRIES["steps"]}


def _reference(n: int, names, *, steps: int = 3):
    """Each named module's output statistics at each step of the same training, uncompiled and without TensorQuill,
    computed here from the outputs themselves: the source of truth the records are held to."""
    torch.manual_seed(0)
    model = Stack([Block() for _ in range(n)])
    modules = dict(model.named_modules())
    seen: dict[str, dict[str, float]] = {}

    def keep(name):
        def hook(module, args, output):
            x = output.detach().float()
            std, mean = torch.std_mean(x)
            seen[name] = {"mean": mean.item(), "std": std.item(), "abs_max": x.abs().amax().item(),
                          "zero_frac": (x == 0).float().mean().item()}
        return hook

    handles = [modules[name].register_forward_hook(keep(name)) for name in names]
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    steps_seen = []
    for _ in range(steps):
        opt.zero_grad()
        model(torch.randn(4, WIDTH)).sum().backward()
        opt.step()
        steps_seen.append(dict(seen))
    for handle in handles:
        handle.remove()
    return steps_seen


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("position", POSITIONS)
def test_each_compiled_block_writes_its_own_row(position, backend):
    n = 12
    watched = _run(n, position, backend=backend)
    names = list(watched["records"][0]["layers"])
    assert len(names) == (n if position == "blocks" else 2 * n + 1)
    expected = _reference(n, names)
    for record, want in zip(watched["records"], expected, strict=True):
        assert set(record["layers"]) == set(want)
        for name in names:
            assert record["layers"][name] == pytest.approx(want[name], rel=1e-5, abs=1e-6), (record["step"], name)


class DictStack(nn.Module):
    """`Stack` with its blocks as the values of a `ModuleDict` keyed "0", "1", ..., as OLMo-core's
    `Transformer.blocks` holds them; `blocks` gives them as a list, for `_run`."""

    def __init__(self, blocks) -> None:
        super().__init__()
        self.layers = nn.ModuleDict({str(i): block for i, block in enumerate(blocks)})
        self.head = nn.Linear(WIDTH, 1)
        self.scales = [0.5 + i / len(self.layers) for i in range(len(self.layers))]

    @property
    def blocks(self) -> list[nn.Module]:
        return list(self.layers.values())

    def forward(self, x):
        for scale, block in zip(self.scales, self.layers.values()):
            x = block(x * scale)
        return self.head(x)


@pytest.mark.parametrize("n", SIZES)
def test_blocks_held_in_a_moduledict_share_entries_under_default_capture(n):
    """As a list's blocks do: the hook on each block (the default selection, which takes a `ModuleDict`'s values
    as it takes a `ModuleList`'s items) leaves the block's forward with the uncaptured run's entries, and the hook's
    own function with a fixed number for any number of blocks."""
    plain = _run(n, None, stack=DictStack)
    watched = _run(n, "blocks", stack=DictStack)
    if MEASURED:
        assert plain["forward"] == [FORWARD_ENTRIES]
    assert watched["forward"] == plain["forward"]
    assert watched["forward_after_first_step"] == plain["forward_after_first_step"]
    assert watched["limit_hits"] == [] and watched["graph_breaks"] == {}
    assert 1 <= watched["hook"] < _limit()[1]
    if MEASURED:
        assert watched["hook"] == HOOK_ENTRIES["steps"]
    assert [list(r["layers"]) for r in watched["records"]] == [[f"layers.{i}" for i in range(n)]] * 3


@pytest.mark.parametrize(("where", "stack"), [("model", Stack), ("model", DictStack), ("blocks", DictStack)],
                         ids=["model-list", "model-dict", "blocks-dict"])
def test_init_after_module_compile_and_before_the_first_call_records_every_block(where, stack):
    """`init`'s rule: before the model's first compiled call. `Module.compile()` compiles a module in place and
    PyTorch traces it at its first call, so capture started after `Module.compile()` on the whole model, or on
    each block, and before the first call records every block, with the statistics of the same training
    uncompiled. Blocks in a list compiled one by one are held by `test_each_compiled_block_writes_its_own_row`;
    a wrapper made by `torch.compile(model)` is still refused (`test_capture.py`)."""
    n = 4
    runs, entries = [], 0
    for compiled in (False, True):
        torch._dynamo.reset()
        torch.manual_seed(0)
        model = stack([Block() for _ in range(n)])
        if compiled:
            for module in [model] if where == "model" else model.blocks:
                module.compile(backend="aot_eager")
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(4, WIDTH)).sum().backward()
            opt.step()
        session.close()
        runs.append(sink.records)
        entries = _entries(type(model).forward if where == "model" else Block.forward)
    assert entries >= 1
    names = [f"{'blocks' if stack is Stack else 'layers'}.{i}" for i in range(n)]
    eager, compiled = runs
    for plain, record in zip(eager, compiled, strict=True):
        assert list(record["layers"]) == names
        for name in names:
            assert record["layers"][name] == pytest.approx(plain["layers"][name], rel=1e-5, abs=1e-6), name


EXPERTS = 8


class Gate(nn.Module):
    """A router's gate, on its input normalised, so that a router deep in the stack still spreads its tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Linear(WIDTH, EXPERTS, bias=False)

    def forward(self, x):
        return self.w(nn.functional.layer_norm(x, x.shape[-1:]))


class RoutedBlock(nn.Module):
    """A block whose router's logits weigh its output: the router hook is traced inside the block's forward."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(WIDTH, WIDTH)
        self.router = Gate()

    def forward(self, x):
        weights = self.router(x).softmax(-1)
        return x + self.a(x) * weights[..., :1]


class IdsGate(nn.Module):
    """A router of the form Transformers 5.x gives: its logits first, then the chosen expert ids and the weights."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Linear(WIDTH, EXPERTS, bias=False)

    def forward(self, x):
        logits = self.w(nn.functional.layer_norm(x, x.shape[-1:]))
        return logits, logits.topk(1, dim=-1).indices, logits.softmax(-1)


class IdsBlock(RoutedBlock):
    def __init__(self) -> None:
        super().__init__()
        self.router = IdsGate()

    def forward(self, x):
        return x + self.a(x) * self.router(x)[2][..., :1]


ROUTED_TOKENS = 64
"""Rows in each batch the router tests train on: enough that no two of the routers count alike."""


class RoutedStack(Stack):
    """The blocks with routers called on their inputs as they are: a growing scale would make every token alike deep
    in the stack, and the routers there would route them all to one expert."""

    def __init__(self, blocks) -> None:
        super().__init__(blocks)
        self.scales = [1.0] * len(self.blocks)


def _routers(n: int, form: str = "logits") -> dict[str, Router]:
    """The routers of `n` blocks: a gate read by its logits, or (`"ids"`) the `Router`s `routers="auto"` makes for
    routers of the Transformers 5.x form, which it reads through functions of the router's output."""
    if form == "logits":
        return {f"blocks.{i}.router": Router(EXPERTS, 1) for i in range(n)}
    found = SimpleNamespace(entry=SimpleNamespace(family="test", scoring="softmax"),
                            routers={f"blocks.{i}.router": (EXPERTS, 1, _router_registry.INDICES) for i in range(n)})
    return _auto_routers(found)


def _router_reference(n: int, kind, *, steps: int = 3):
    """Each router's expert counts and token entropy at each step of the same training, uncompiled and without
    TensorQuill, computed here from the routers' logits: the source of truth the records are held to."""
    torch.manual_seed(0)
    model = RoutedStack([kind() for _ in range(n)])
    seen: dict[str, tuple[list[int], dict[str, float]]] = {}

    def keep(name):
        def hook(module, args, output):
            logits = (output[0] if isinstance(output, tuple) else output).detach().double().reshape(-1, EXPERTS)
            counts = torch.bincount(logits.argmax(-1), minlength=EXPERTS).tolist()
            p = logits.softmax(-1)
            entropy = -(p * p.clamp_min(1e-300).log()).sum(-1)
            seen[name] = (counts, {"mean": entropy.mean().item(), "tokens": logits.shape[0],
                                   "max_abs_logit": logits.abs().max().item()})
        return hook

    for i, block in enumerate(model.blocks):
        block.router.register_forward_hook(keep(f"blocks.{i}.router"))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    steps_seen = []
    for _ in range(steps):
        opt.zero_grad()
        model(torch.randn(ROUTED_TOKENS, WIDTH)).sum().backward()
        opt.step()
        steps_seen.append(dict(seen))
    return steps_seen


@pytest.mark.parametrize("form", ["logits", "ids"])
@pytest.mark.parametrize("token_entropy", [False, True])
@pytest.mark.parametrize("capture", ["routers", "blocks", "all"])
@pytest.mark.parametrize("n", (12, 30))
def test_routers_inside_compiled_blocks_share_entries(n, capture, token_entropy, form):
    """Routers in blocks compiled one by one share the blocks' entries, and each router's counts and token entropy
    land in its own record entry: no two routers count alike at any step, and each router's counts and entropy equal
    those computed from its logits in the same training run uncompiled and without TensorQuill."""
    kind = RoutedBlock if form == "logits" else IdsBlock
    blocks = lambda: [kind() for _ in range(n)]  # noqa: E731
    plain = _run(n, None, blocks=blocks, tokens=ROUTED_TOKENS, stack=RoutedStack)
    watched = _run(n, capture, blocks=blocks, routers=_routers(n, form), token_entropy=token_entropy,
                   tokens=ROUTED_TOKENS, stack=RoutedStack)
    if MEASURED:
        assert plain["forward"] == [FORWARD_ENTRIES]
    assert watched["forward"] == plain["forward"]
    assert watched["forward_after_first_step"] == plain["forward_after_first_step"]
    assert watched["limit_hits"] == [] and watched["graph_breaks"] == {}
    names = list(_routers(n))
    expected = _router_reference(n, kind)
    for record, want in zip(watched["records"], expected, strict=True):
        assert len({tuple(want[name][0]) for name in names}) == n, record["step"]
        assert record["moe"] == {name: want[name][0] for name in names}, record["step"]
        if token_entropy:
            assert set(record["token_entropy"]) == set(names)
            for name in names:
                got = {key: record["token_entropy"][name][key] for key in want[name][1]}
                assert got == pytest.approx(want[name][1], rel=1e-5), (record["step"], name)
    if not token_entropy:
        assert all("token_entropy" not in r for r in watched["records"])


class Recurrent(nn.Module):
    """A second kind of block, as a recurrent block beside attention blocks: a gated update of its input."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Linear(WIDTH, WIDTH)
        self.update = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        return x + torch.sigmoid(self.gate(x)) * torch.tanh(self.update(x))


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("n", (12, 30))
def test_two_kinds_of_block_keep_one_set_of_entries_each(n, position):
    blocks = lambda: [Block() if i % 2 == 0 else Recurrent() for i in range(n)]  # noqa: E731
    plain = _run(n, None, blocks=blocks)
    watched = _run(n, position, blocks=blocks)
    assert len(plain["forward"]) == 2
    assert watched["forward"] == plain["forward"]
    assert watched["forward_after_first_step"] == plain["forward_after_first_step"]
    assert watched["limit_hits"] == [] and watched["graph_breaks"] == {}
    assert len(watched["records"][0]["layers"]) == (n if position == "blocks" else 2 * n + 1)


def _evaluate(model):
    model.eval()
    with torch.no_grad():
        model(torch.randn(4, WIDTH))
    model.train()


def _every_mode(model):
    """The model called under both gradient modes and both training modes between two steps."""
    for training in (False, True):
        model.train(training)
        for grad in (False, True):
            with torch.set_grad_enabled(grad):
                model(torch.randn(4, WIDTH))
    model.train()


@pytest.mark.parametrize(("position", "between"), [("blocks", _evaluate), ("blocks", _every_mode), ("all", _evaluate)],
                         ids=["blocks-evaluation", "blocks-every_mode", "all-evaluation"])
def test_forwards_between_steps_add_no_entries_under_capture(position, between):
    """An evaluation forward (evaluation mode, no gradients) between steps adds no entry of the block's forward under
    capture, nor does calling the model under both gradient modes and both training modes with the hook on the
    block; the hook's own function keeps a fixed count (`HOOK_ENTRIES`), the same for any number of blocks."""
    hooks = set()
    for n in SIZES:
        plain = _run(n, None, between=between)
        watched = _run(n, position, between=between)
        assert watched["forward"] == plain["forward"], n
        assert watched["forward_after_first_step"] == plain["forward_after_first_step"], n
        assert watched["limit_hits"] == [] and watched["graph_breaks"] == {}, n
        assert len(watched["records"]) == 3
        hooks.add(watched["hook"])
    if position == "all":
        assert hooks == {0}
        return
    assert len(hooks) == 1
    assert max(hooks) < _limit()[1]
    if MEASURED:
        assert hooks == {HOOK_ENTRIES[between.__name__]}


def test_every_layer_watched_adds_one_entry_for_forwards_without_gradients_in_both_training_modes():
    """Not the uncaptured run's count: with every layer watched, a model called without gradients in training mode
    as well as in evaluation mode gets one entry of the block's forward more than without capture, the same one for
    every number of blocks. A hook inside the block reads the layer's `training` when gradients are off, to tell an
    evaluation from the first forward of reentrant activation checkpointing (`_evaluating`), and PyTorch guards it
    (`self._modules['a'].training`, by value on 2.15.0 and by identity on 2.6.0); this block's own forward reads
    nothing that depends on it. It was so before blocks shared their entries: at 2 blocks the forward had 5 entries
    under capture against 3 without."""
    extra = set()
    for n in SIZES:
        plain = _run(n, None, between=_every_mode)
        watched = _run(n, "all", between=_every_mode)
        assert len(watched["forward"]) == len(plain["forward"]) == 1, n
        extra.add(watched["forward"][0] - plain["forward"][0])
        assert watched["forward_after_first_step"] == plain["forward_after_first_step"], n
        assert watched["limit_hits"] == [] and watched["graph_breaks"] == {}, n
    assert len(extra) == 1 and extra <= {0, 1}
    if MEASURED:
        assert extra == {EXTRA_EVERY_LAYER}


def _compiler_settings() -> dict[str, dict]:
    import torch._functorch.config
    import torch._inductor.config

    return {
        "dynamo": torch._dynamo.config.get_config_copy(),
        "functorch": torch._functorch.config.get_config_copy(),
        "inductor": torch._inductor.config.get_config_copy(),
    }


def _changed(before: dict[str, dict], after: dict[str, dict]) -> list[str]:
    return sorted(f"{part}.{name}" for part in before for name in before[part]
                  if after[part].get(name, before[part][name]) != before[part][name] or name not in after[part])


def _settings_run(capture: str) -> None:
    """In a fresh process, so that no earlier session's change is already in place: print the compiler settings
    a session changed at `init`, during training and at `close`, as JSON."""
    n = 12
    torch.manual_seed(0)
    model = Stack([RoutedBlock() for _ in range(n)])
    for block in model.blocks:
        block.compile(backend="aot_eager")
    before = _compiler_settings()
    watch = {"capture": "routers"} if capture == "routers" else {"capture": "full", "layers": capture}
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                               routers=_routers(n), token_entropy=True, **watch)
    after_init = _compiler_settings()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(3):
        opt.zero_grad()
        model(torch.randn(4, WIDTH)).sum().backward()
        opt.step()
    after_training = _compiler_settings()
    session.close()
    print(json.dumps([_changed(before, after_init), _changed(before, after_training),
                      _changed(before, _compiler_settings())]))


@pytest.mark.parametrize("capture", ["blocks", "all", "routers"])
def test_compiler_settings_are_left_as_they_were(capture):
    code = f"import test_per_block_compile as t; t._settings_run({capture!r})"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300,
                          cwd=os.path.dirname(__file__))
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [[], [], []]


def _rank_worker(rank, store_path, out_dir):
    import torch.distributed as dist

    dist.init_process_group("gloo", store=dist.FileStore(store_path, 2), rank=rank, world_size=2)
    try:
        counted = {position: _run(12, position) for position in POSITIONS}
        with open(f"{out_dir}/rank{rank}.json", "w") as f:
            json.dump({position: [run["forward"], run["hook"], run["limit_hits"], [r["rank"] for r in run["records"]]]
                       for position, run in counted.items()}, f)
    finally:
        dist.destroy_process_group()


def test_each_rank_compiles_as_one_rank_alone(tmp_path):
    """Two ranks in one process group: each compiles its blocks for itself, and the entries on each are those of a
    single rank."""
    if not torch.distributed.is_available():
        pytest.skip("needs torch.distributed")
    import torch.multiprocessing as mp

    alone = {position: _run(12, position) for position in POSITIONS}
    context = mp.start_processes(_rank_worker, args=(str(tmp_path / "store"), str(tmp_path)), nprocs=2, join=False,
                                 start_method="spawn")
    deadline = time.monotonic() + 180
    try:
        while not context.join(timeout=0.5) and time.monotonic() < deadline:
            pass
    finally:
        alive = [p for p in context.processes if p.is_alive()]
        for process in alive:
            process.terminate()
    assert alive == [], "a rank had not finished 180 s after the spawn"
    for rank in (0, 1):
        got = json.loads((tmp_path / f"rank{rank}.json").read_text())
        for position in POSITIONS:
            assert got[position] == [alone[position]["forward"], alone[position]["hook"], [], [rank] * 3]


SHARED, OWN, SAME = "one for all hooks", "one for each hook", "a number or flag, the same in every hook"
EAGER = "a number of each hook's own, held only by functions never traced"

INVENTORY = {
    "statistics": {
        "buf": SHARED, "stat_idx": SHARED, "phase": SHARED,
        "index": OWN, "held": OWN, "problems": OWN, "traced": OWN, "row": EAGER,
    },
    "router": {
        "phase": SHARED,
        "counts": OWN, "entropy": OWN, "spec": OWN, "held": OWN, "traced": OWN, "experts": SAME, "sigmoid": SAME,
        "ids_start": OWN, "ids_start32": OWN, "scores_start": OWN, "scores_start32": OWN, "no_ids": OWN,
        "map_checked": OWN, "unchecked_map": OWN,
    },
}
"""Every value the two kinds of forward hook close over, followed through the functions they close over, and
whether the hooks of different blocks hold one object or each its own. What PyTorch guards of each is in the
module docstring."""


BUFFERS = {"buf", "stat_idx", "counts", "entropy"}
"""The buffers the hooks write or read, marked as held at a fixed address for CUDA graphs, with no guard on which
tensor they are."""


def _closed_over(fn, seen=None, holders=None) -> dict[str, object]:
    """Every value `fn` closes over, by name, following the functions it closes over; `holders` gathers the names
    of the functions that hold each."""
    seen = set() if seen is None else seen
    seen.add(fn.__code__)
    found: dict[str, object] = {}
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
        value = cell.cell_contents
        if inspect.isfunction(value):
            if value.__code__ not in seen:
                found.update(_closed_over(value, seen, holders))
        else:
            found[name] = value
            if holders is not None:
                holders.setdefault(name, set()).add(fn.__name__)
    return found


def _sharing(name, value, others, holders) -> str:
    if isinstance(value, (bool, int, float, str)):
        if all(_closed_over(o)[name] == value for o in others):
            return SAME
        return EAGER if all(holder.endswith("_eager") for holder in holders[name]) else OWN
    return SHARED if all(_closed_over(o)[name] is value for o in others) else OWN


def test_every_value_a_hook_closes_over_is_inventoried_and_splits_no_block():
    """The inventory holds every closed-over value of both hook kinds. Of those each hook holds for itself, a tensor
    is not marked for a guard on which tensor it is, a number or flag is the same in every block unless only the
    functions of the eager path (named `*_eager`) hold it, and a router's
    `Router` reads the same, down to the same `indices=` and `logits=` objects: so none of them makes PyTorch
    compile a block's hook or forward again."""
    n = 3
    torch.manual_seed(0)
    model = Stack([IdsBlock() for _ in range(n)])
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None, capture="full",
                               routers=_routers(n, "ids"), token_entropy=True)
    try:
        hooks = {
            "statistics": [_hook_function(block) for block in model.blocks],
            "router": [_hook_function(block.router) for block in model.blocks],
        }
        for kind, (first, *others) in hooks.items():
            holders: dict[str, set[str]] = {}
            mine = _closed_over(first, holders=holders)
            assert {name: _sharing(name, value, others, holders) for name, value in mine.items()} == INVENTORY[kind]
            for other in others:
                theirs = _closed_over(other)
                assert set(theirs) == set(mine)
                for name, value in mine.items():
                    if name in BUFFERS:
                        assert getattr(value, "_dynamo_static_input_type", None) == "unguarded", (kind, name)
                        assert getattr(theirs[name], "_dynamo_static_input_type", None) == "unguarded", (kind, name)
                    if isinstance(value, torch.Tensor):
                        assert getattr(theirs[name], "_dynamo_static_input_type", None) != "guarded", (kind, name)
                        assert (value.dtype, value.shape, value.device) == (
                            theirs[name].dtype, theirs[name].shape, theirs[name].device), (kind, name)
                    elif isinstance(value, (bool, int, float, str)):
                        assert theirs[name] == value or INVENTORY[kind][name] == EAGER, (kind, name)
                    elif isinstance(value, Router):
                        assert theirs[name] == value and theirs[name].indices is value.indices, (kind, name)
                        assert theirs[name].logits is value.logits, (kind, name)
                    else:
                        assert type(theirs[name]) is type(value), (kind, name)
    finally:
        session.close()


class NestedBlock(Block):
    """A block whose output the statistics hook refuses, compiled or not: a dict holding a dict."""

    def forward(self, x):
        return {"h": {"x": super().forward(x)}}


class NestedStack(Stack):
    def forward(self, x):
        for scale, block in zip(self.scales, self.blocks):
            x = block(x * scale)["h"]["x"]
        return self.head(x)


@pytest.mark.parametrize("n", (2, 12, 30))
def test_blocks_whose_output_is_refused_share_entries_and_are_each_named(n):
    """The hook's refusal under `torch.compile` writes to the hook's own `traced` and is traced with `refuse`, which
    closes over the hook's own `problems`: the blocks still share their entries, and every block is named as not
    read."""
    blocks = lambda: [NestedBlock() for _ in range(n)]  # noqa: E731
    plain = _run(n, None, blocks=blocks, stack=NestedStack)
    watched = _run(n, "blocks", blocks=blocks, stack=NestedStack)
    assert watched["forward"] == plain["forward"]
    assert watched["hook"] < _limit()[1]
    if MEASURED:
        assert watched["hook"] == HOOK_ENTRIES["steps"]
    assert watched["limit_hits"] == [] and watched["graph_breaks"] == {}
    assert [len(r.get("layers", {})) for r in watched["records"]] == [0, 0, 0]
    assert sorted(watched["records"][0]["layers_not_read"]) == sorted(f"blocks.{i}" for i in range(n))


PROBE_ROWS = 3
"""The probe batch's rows, other than the training batch's, so a probe that went through a block's compiled call
would need an entry of its own whatever PyTorch guards."""


def _counting(backend: str):
    """`backend` with a count of the graphs it compiled and of the calls made into what it compiled."""
    from torch._dynamo.backends.registry import lookup_backend

    inner = lookup_backend(backend)
    count = {"graphs": 0, "calls": 0}

    def compile_graph(gm, example_inputs):
        count["graphs"] += 1
        run = inner(gm, example_inputs)

        def call(*args):
            count["calls"] += 1
            return run(*args)

        return call

    return compile_graph, count


def _hooks(model: nn.Module) -> dict[str, tuple]:
    """Every hook on every module of `model`, by module name: which hook objects each of PyTorch's hook tables
    holds, in order."""
    tables = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks",
              "_forward_pre_hooks_with_kwargs", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
              "_state_dict_hooks", "_state_dict_pre_hooks", "_load_state_dict_pre_hooks",
              "_load_state_dict_post_hooks")
    return {
        name: tuple((table, tuple((key, id(value)) for key, value in getattr(module, table, {}).items()))
                    for table in tables)
        for name, module in model.named_modules()
    }


def _probe_run(n: int, position: str, *, probe: bool, steps: int = 4, backend: str | None = "aot_eager",
               probe_every: int = 2, block_type: type = Block, **init):
    """Train a stack of `n` blocks, each compiled on its own on a counting `backend` before its first call, for
    `steps` steps under capture watching `position`, with a probe of `PROBE_ROWS` rows every `probe_every`
    steps when `probe`. Returns the entries of the block's forward after the first step and at the end, the graphs
    compiled and the compiled calls made while a probe ran, the records, and every module's hooks after `init`,
    after the first step, after each probe and after `close()`."""
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    torch.manual_seed(0)
    model = Stack([block_type() for _ in range(n)])
    count = None
    if backend is not None:
        compile_graph, count = _counting(backend)
        for block in model.blocks:
            block.compile(backend=compile_graph)
    during: list[tuple[int, int]] = []
    batch = torch.randn(PROBE_ROWS, WIDTH, generator=torch.Generator().manual_seed(7))
    hooks: dict[str, dict[str, tuple]] = {}

    def run_probe(m):
        before = (count["graphs"], count["calls"]) if count else (0, 0)
        out = m(batch)
        after = (count["graphs"], count["calls"]) if count else (0, 0)
        during.append((after[0] - before[0], after[1] - before[1]))
        return out

    options = {"probe": run_probe, "probe_every": probe_every} if probe else {}
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                               capture="full", layers=position, **options, **init)
    hooks["init"] = _hooks(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    after_first = None
    with _DynamoLog() as log:
        for step in range(steps):
            opt.zero_grad()
            model(torch.randn(4, WIDTH)).sum().backward()
            opt.step()
            if step == 0:
                after_first = _entries(block_type.forward)
                hooks["first step"] = _hooks(model)
            if probe and step % probe_every == probe_every - 1:
                hooks[f"probe at step {step}"] = _hooks(model)
    records = session._sink.records
    hook = _hook_function(model.blocks[0]) if position == "blocks" else None
    block = model.blocks[0]
    probe_hooks = [h for h in (*block._forward_pre_hooks.values(), *block._forward_hooks.values())
                   if h.__name__ in ("pre", "post")]
    session.close()
    hooks["close"] = _hooks(model)
    return {
        "forward": _entries(block_type.forward), "forward_after_first_step": after_first, "during_probes": during,
        "hook": _entries(hook) if hook is not None else None, "graphs": count["graphs"] if count else None,
        "probe_hooks": {h.__name__: _entries(h) for h in probe_hooks},
        "limit_hits": log.limit_hits(), "graph_breaks": dict(torch._dynamo.utils.counters["graph_break"]),
        "records": records, "hooks": hooks,
    }


def _statistics(records) -> str:
    """Each record's step, layer statistics, gradient norms and rates, as text, so that NaN equals NaN: a stack of
    30 blocks overflows within a few steps."""
    return json.dumps([{key: r[key] for key in ("step", "layers", "grad_norm", "grad_norms", "lr") if key in r}
                       for r in records])


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("n", (12, 30))
def test_a_probe_on_blocks_compiled_one_by_one_adds_no_entry_and_does_not_enter_the_compiler(n, position):
    """The probe runs each block's forward without the compiler: no graph is compiled and no compiled call is made
    while it runs, the block's forward has the entries it has without the probe, none is added after the first
    step, and every step's statistics equal those of the same run without the probe. The probe's two hooks on a
    block are read by the compiler once, at the first training forward (PyTorch's compile metrics list them), and
    hold no compiled entry, since outside a probe they make no tensor call."""
    plain = _probe_run(n, position, probe=False)
    probed = _probe_run(n, position, probe=True)
    assert probed["forward"] == probed["forward_after_first_step"] == plain["forward"]
    if MEASURED:
        assert probed["forward"] == FORWARD_ENTRIES
    assert probed["hook"] == plain["hook"] and probed["graphs"] == plain["graphs"]
    assert probed["probe_hooks"] == {"pre": 0, "post": 0} and plain["probe_hooks"] == {}
    assert probed["during_probes"] == [(0, 0), (0, 0)]
    assert probed["limit_hits"] == [] and probed["graph_breaks"] == {}
    assert _statistics(probed["records"]) == _statistics(plain["records"])
    probes = [(r["step"], r["probe"]) for r in probed["records"] if "probe" in r]
    assert [step for step, _ in probes] == [1, 3]
    assert all(set(p["histograms"]) == {f"blocks.{i}" for i in range(n)} and "error" not in p for _, p in probes)


class KernelBlock(Block):
    """A block whose attention, over its rows as one sequence of two heads, goes through a kernel of the tests' own
    that never calls `scaled_dot_product_attention` (`_attention_kernels.OwnKernel`)."""

    def __init__(self) -> None:
        super().__init__()
        self.kernel = OwnKernel()

    def forward(self, x):
        q, k, v = (t.view(1, x.shape[0], 2, WIDTH // 2).transpose(1, 2) for t in (self.a(x), self.b(x), x))
        return x + self.kernel(q, k, v).transpose(1, 2).reshape(x.shape)


@pytest.mark.parametrize("position", POSITIONS)
def test_a_probe_with_an_attention_reader_on_blocks_compiled_one_by_one_adds_no_entry_and_does_not_enter_the_compiler(
        position):
    """As the test above, with an attention reader switching each block's kernel to one that calls
    `scaled_dot_product_attention` for the probe's pass and putting the very kernel back after it: the block's
    forward and the statistics hook keep the entries and graphs of the same run without the probe, none is added
    after the first step, nothing is compiled or called compiled while the probes run, every step's statistics are
    the same, and the probe reads each block's attention."""
    plain = _probe_run(12, position, probe=False, block_type=KernelBlock)
    probed = _probe_run(12, position, probe=True, block_type=KernelBlock, attention_readers=[KernelReader()])
    assert probed["forward"] == probed["forward_after_first_step"] == plain["forward"]
    assert probed["hook"] == plain["hook"] and probed["graphs"] == plain["graphs"]
    assert probed["probe_hooks"] == {"pre": 0, "post": 0}
    assert probed["during_probes"] == [(0, 0), (0, 0)]
    assert probed["limit_hits"] == [] and probed["graph_breaks"] == {}
    assert _statistics(probed["records"]) == _statistics(plain["records"])
    probes = [r["probe"] for r in probed["records"] if "probe" in r]
    assert len(probes) == 2
    for probe in probes:
        assert set(probe["attention"]) == {f"blocks.{i}" for i in range(12)}, probe.get("attention_not_read")
        assert probe["attention_note"] == KernelReader.note and "error" not in probe


def test_a_probe_on_blocks_compiled_one_by_one_reads_what_it_reads_on_the_blocks_uncompiled():
    compiled = _probe_run(12, "blocks", probe=True)
    eager = _probe_run(12, "blocks", probe=True, backend=None)
    for got, want in zip((r["probe"] for r in compiled["records"] if "probe" in r),
                         (r["probe"] for r in eager["records"] if "probe" in r)):
        assert set(got["histograms"]) == set(want["histograms"])
        for name, hist in want["histograms"].items():
            assert got["histograms"][name]["counts"] == hist["counts"], name
            assert got["histograms"][name]["lo"] == pytest.approx(hist["lo"], rel=1e-6), name
            assert got["histograms"][name]["hi"] == pytest.approx(hist["hi"], rel=1e-6), name


@pytest.mark.parametrize("position", POSITIONS)
def test_no_hook_is_added_to_or_removed_from_a_module_after_the_first_compiled_call(position):
    """The probe's hooks are put on the blocks at `init`, with the statistics hooks, before the first compiled
    call; after it no module's hooks change, not at a probe and not at `close()`."""
    probed = _probe_run(12, position, probe=True)
    first, *later = probed["hooks"].items()
    assert [name for name, _ in later] == ["first step", "probe at step 1", "probe at step 3", "close"]
    for name, hooks in later:
        assert hooks == first[1], f"the hooks differ {name} from init's"
    on_block = dict(probed["hooks"]["init"]["blocks.0"])
    assert len(on_block["_forward_pre_hooks"]) == 1
    assert len(on_block["_forward_hooks"]) == (2 if position == "blocks" else 1)


class NoisyBlock(Block):
    def forward(self, x):
        return super().forward(x) + torch.rand_like(x)


@pytest.fixture
def one_rank():
    import torch.distributed as dist

    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed and no process group yet")
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def test_the_probes_streams_on_blocks_compiled_one_by_one(one_rank):
    """As on a model run eagerly (`test_probe.py`, `test_probe_and_loader_leave_training_alone.py` and the seeded
    tests of `test_replica_probe_capture.py`): the draws the probe makes, its callable's and its blocks', leave
    torch's, Python's and NumPy's streams as they were, and with the activation compare on, the blocks draw the same
    numbers from any state of the training streams."""
    import random

    numpy = _numpy()
    batch = torch.randn(PROBE_ROWS, WIDTH, generator=torch.Generator().manual_seed(7))

    def probe(m):
        torch.rand(5)
        random.random()
        if numpy:
            numpy.random.rand(3)
        return m(batch)

    def streams():
        return torch.get_rng_state(), random.getstate(), numpy.random.get_state() if numpy else None

    signatures = []
    for seed in (1, 2):
        torch._dynamo.reset()
        torch.manual_seed(0)
        model = Stack([NoisyBlock() for _ in range(12)])
        for block in model.blocks:
            block.compile(backend="aot_eager")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                                   stack_seconds=None, probe=probe, probe_every=1, replica_group=one_rank,
                                   replica_probe=True)
        try:
            model(torch.randn(4, WIDTH)).sum().backward()
            torch.manual_seed(seed)
            random.seed(seed)
            if numpy:
                numpy.random.seed(seed)
            before = streams()
            result = session._probe()
            after = streams()
            assert torch.equal(after[0], before[0]) and after[1] == before[1]
            assert numpy is None or (after[2][0] == before[2][0] and (after[2][1] == before[2][1]).all()
                                     and after[2][2:] == before[2][2:])
            compared = result["replica_probe"]
            assert compared["unread"] == {} and len(compared["blocks"]) == 12, compared
            signatures.append({name: block["sig"] for name, block in compared["blocks"].items()})
        finally:
            session.close()
    assert signatures[0] == signatures[1]
    assert _entries(NoisyBlock.forward) <= FORWARD_ENTRIES


def _numpy():
    try:  # the core SDK does not need NumPy, and CI's CPU jobs do not install it
        import numpy
    except ImportError:
        return None
    return numpy


def test_the_probe_hooks_close_over_one_shared_state_and_hold_their_block_s_name():
    """The probe's two hooks on each block close over the session's one `ProbeState` and nothing else; each holds
    its block's name as a default argument, read only while a probe runs. In compiled code the state's `active` is
    False, so a hook returns before it reads the name, and the blocks share their entries (the test above)."""
    model = Stack([Block() for _ in range(3)])
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                               probe=torch.zeros(PROBE_ROWS, WIDTH))
    try:
        pres = [list(block._forward_pre_hooks.values()) for block in model.blocks]
        posts = [[h for h in block._forward_hooks.values() if h.__name__ == "post"] for block in model.blocks]
        assert [len(p) for p in pres] == [1, 1, 1] and [len(p) for p in posts] == [1, 1, 1]
        for kind in (pres, posts):
            hooks = [found[0] for found in kind]
            closed = [_closed_over(hook) for hook in hooks]
            assert [set(c) for c in closed] == [{"state"}] * 3
            assert all(c["state"] is closed[0]["state"] for c in closed)
            assert [hook.__defaults__ for hook in hooks] == [(f"blocks.{i}",) for i in range(3)]
    finally:
        session.close()
