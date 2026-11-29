"""Which modules a session watches by default: every outermost `ModuleList` of composite blocks
(lane Y1, SDK-23), and a model that is one leaf module, under its class name (lane V1, C24).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.capture import _block_layers


# ==== Lane Y1 (capture): SDK-23 ===================================================================
# SDK-23: the default blocks were the children of the one `ModuleList` with the most parameters whose
# composite children share one class. A stack that mixes two block classes (a hybrid of attention and
# state-space layers) was skipped for a smaller list inside one of its blocks, and an encoder-decoder
# kept only its larger stack. Now every outermost `ModuleList` of composite blocks is watched, each
# block once; a list inside a block already watched is not, and a plain single-class stack is
# watched as before.


# --- SDK-23: which blocks are watched by default -------------------------------------------------


class Expert(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.up, self.down = nn.Linear(width, 2 * width), nn.Linear(2 * width, width)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class Attn(nn.Module):
    def __init__(self, experts: int = 4) -> None:
        super().__init__()
        self.qkv = nn.Linear(8, 8)
        self.experts = nn.ModuleList([Expert() for _ in range(experts)])

    def forward(self, x):
        h = self.qkv(x)
        return x + sum(e(h) for e in self.experts)


class Mamba(nn.Module):
    def __init__(self, experts: int = 4) -> None:
        super().__init__()
        self.inp = nn.Linear(8, 8)
        self.experts = nn.ModuleList([Expert() for _ in range(experts)])

    def forward(self, x):
        h = torch.tanh(self.inp(x))
        return x + sum(e(h) for e in self.experts)


class Hybrid(nn.Module):
    """Lane T6's case: attention and state-space layers in one `ModuleList`, each with experts."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8)
        self.layers = nn.ModuleList([Attn(), Mamba(), Attn(), Mamba()])
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h).pow(2).mean()


class EncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn, self.mlp = nn.Linear(8, 8), nn.Linear(8, 8)

    def forward(self, x):
        return x + self.mlp(torch.relu(self.attn(x)))


class DecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn, self.cross, self.mlp = nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 8)

    def forward(self, x, memory):
        return x + self.mlp(torch.relu(self.attn(x) + self.cross(memory)))


class Stack(nn.Module):
    def __init__(self, layer: type[nn.Module], n: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([layer() for _ in range(n)])


class EncoderDecoder(nn.Module):
    """Two stacks of different layer classes; the decoder's is the larger."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8)
        self.encoder = Stack(EncoderLayer, 2)
        self.decoder = Stack(DecoderLayer, 3)
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        memory = self.embed(x)
        for layer in self.encoder.layers:
            memory = layer(memory)
        h = self.embed(x)
        for layer in self.decoder.layers:
            h = layer(h, memory)
        return self.head(h).pow(2).mean()


class Plain(nn.Module):
    def __init__(self, n: int = 3) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8)
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(n)])
        self.heads = nn.ModuleList([nn.Linear(8, 1) for _ in range(2)])  # leaf modules: not blocks
        self.out = nn.Linear(8, 1)


class MoEStack(nn.Module):
    """One layer class, each layer holding a list of experts: the layers are the blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Attn(experts=6) for _ in range(3)])


class Stage(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([EncoderLayer() for _ in range(2)])


class Staged(nn.Module):
    """Swin-like: a list of stages, each a list of blocks. The stages are the outermost list."""

    def __init__(self) -> None:
        super().__init__()
        self.stages = nn.ModuleList([Stage() for _ in range(3)])


def _names(model):
    return [name for name, _ in _block_layers(model)]


def test_sdk23_a_stack_of_two_block_classes_is_watched_block_by_block():
    assert _names(Hybrid()) == ["layers.0", "layers.1", "layers.2", "layers.3"]


def test_sdk23_both_stacks_of_an_encoder_decoder_are_watched():
    assert _names(EncoderDecoder()) == [
        "encoder.layers.0", "encoder.layers.1", "decoder.layers.0", "decoder.layers.1", "decoder.layers.2",
    ]


def test_sdk23_a_block_in_two_lists_is_watched_once():
    class Shared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = Stack(EncoderLayer, 2)
            self.decoder = nn.ModuleList([self.encoder.layers[0], DecoderLayer(), DecoderLayer()])

    model = Shared()
    blocks = _block_layers(model)
    assert [name for name, _ in blocks] == ["encoder.layers.0", "encoder.layers.1", "decoder.1", "decoder.2"]
    assert len({id(module) for _, module in blocks}) == len(blocks)


def test_sdk23_a_list_inside_a_watched_block_is_not_watched_as_well():
    # Without the expert lists left out, every expert of every layer would be watched beside it.
    assert _names(MoEStack()) == ["layers.0", "layers.1", "layers.2"]
    assert _names(Staged()) == ["stages.0", "stages.1", "stages.2"]


@pytest.mark.parametrize(
    ("make", "names"),
    [
        (Plain, ["layers.0", "layers.1", "layers.2"]),
        (MoEStack, ["layers.0", "layers.1", "layers.2"]),
        (Staged, ["stages.0", "stages.1", "stages.2"]),
        (lambda: nn.ModuleList([EncoderLayer() for _ in range(3)]), ["0", "1", "2"]),
        (lambda: Stack(EncoderLayer, 1), []),  # one block is no repeated block
        (lambda: nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 1)), []),
    ],
    ids=["plain", "experts-inside", "stages", "root-list", "one-block", "no-list"],
)
def test_sdk23_a_single_class_stack_is_watched_as_before(make, names):
    assert _names(make()) == names


def test_sdk23_a_list_mixing_blocks_and_leaf_modules_is_not_taken_for_blocks():
    class Mixed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([EncoderLayer(), nn.LayerNorm(8), EncoderLayer()])

    assert _names(Mixed()) == []


@pytest.mark.parametrize(
    ("make", "names"),
    [
        (Hybrid, ["layers.0", "layers.1", "layers.2", "layers.3"]),
        (EncoderDecoder, ["encoder.layers.0", "encoder.layers.1", "decoder.layers.0", "decoder.layers.1", "decoder.layers.2"]),
    ],
    ids=["hybrid", "encoder-decoder"],
)
def test_sdk23_a_session_records_each_block_once(tmp_path, make, names):
    torch.manual_seed(0)
    model = make()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id="blocks", sink=sink, every=1)
    assert session.layer_names == names
    # One forward hook a block, and nothing hooked on a module inside one.
    hooked = [name for name, module in model.named_modules() if module._forward_hooks]
    assert hooked == names
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        model(torch.randn(4, 8)).backward()
        optimizer.step()
    session.close()
    assert sink.records and all(list(r["layers"]) == names for r in sink.records)
    assert all(r["layers"][name]["std"] > 0 for r in sink.records for name in names)


# ==== Lane V1 (wave V): C24 =======================================================================
# C24: a model that is one leaf module with parameters is observed, under its class name. Each
# test failed on `main` at 66b52d7, except the guard: a model with children adds no root layer.


def _steps(records: list[dict]) -> list[dict]:
    return [r for r in records if "step" in r]


# --- C24: what is observed, and what an end marker says -------------------------------------------


def test_a_model_that_is_one_leaf_module_is_observed_under_its_class_name():
    model = nn.Linear(2, 1)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    opt.zero_grad()
    model(torch.ones(4, 2)).sum().backward()
    opt.step()
    session.close()
    assert session.layer_names == ["Linear"]
    (record,) = _steps(sink.records)
    assert set(record["layers"]) == {"Linear"}


@pytest.mark.parametrize("layers", ["blocks", "all"])
def test_a_root_leaf_is_named_for_both_default_layer_choices(layers):
    session = tensorquill.init(nn.Linear(2, 1), sink=tensorquill.MemorySink(), every=1, layers=layers)
    session.close()
    assert session.layer_names == ["Linear"]


def test_a_compiled_root_leaf_gives_the_eager_statistics_without_recompiling():
    from torch._dynamo.testing import CompileCounter

    results, frames = [], None
    for compile_it in (False, True):
        torch._dynamo.reset()
        torch.manual_seed(0)
        model = nn.Linear(4, 3)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, sink=sink, every=1, auto_step=False)
        counter = CompileCounter()
        run = torch.compile(model, backend=counter) if compile_it else model
        for _ in range(3):
            run(torch.randn(8, 4)).sum().backward()
            session.step()
        session.close()
        results.append([r["layers"] for r in _steps(sink.records)])
        frames = counter.frame_count
    eager, compiled = results
    assert set(eager[0]) == {"Linear"}
    for e, c in zip(eager, compiled):
        assert c["Linear"] == pytest.approx(e["Linear"], rel=1e-5, abs=1e-7)
    assert frames == 1


def test_a_model_with_children_does_not_add_its_root():
    session = tensorquill.init(nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1)), sink=tensorquill.MemorySink(),
                               every=1, layers="all")
    session.close()
    assert session.layer_names == ["0", "1"]
