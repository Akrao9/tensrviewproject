"""The pass the probe runs on a model FSDP2 shards across ranks (`run_probe(..., across_ranks=True)`), held on one
process: every unit is gathered before anything else the pass sets up, each gather tried on its own, nothing gathers
again while the probe's own code runs, and FSDP2's own casts of a unit's inputs and outputs under a mixed-precision
policy are kept.

Each case is one Gloo process over a mesh of one, which runs the same code as a rank of a larger mesh: the gathers
are counted where FSDP2 makes them. FSDP2 on the CPU needs PyTorch 2.7.
"""

from __future__ import annotations

import contextlib

import pytest
import torch
from torch import nn

from tensorquill import probe as probe_module
from tensorquill.probe import ProbeState, probe_callable, run_probe

pytestmark = pytest.mark.skipif(
    not hasattr(getattr(getattr(torch, "cpu", None), "Stream", None), "record_event"),
    reason="FSDP2 on the CPU needs PyTorch 2.7 or later",
)


@pytest.fixture
def one_rank():
    import torch.distributed as dist

    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed and no process group yet")
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(16, 32)
        self.middle = nn.Linear(32, 32)
        self.last = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.last(torch.relu(self.middle(torch.relu(self.first(x)))))


def _sharded(mixed: bool = False) -> Net:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    torch.manual_seed(0)
    model = Net()
    mesh = init_device_mesh("cpu", (1,))
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, output_dtype=torch.float32) if mixed else None
    options = {"mesh": mesh, **({"mp_policy": policy} if policy is not None else {})}
    for layer in (model.first, model.middle, model.last):
        fully_shard(layer, **options)
    fully_shard(model, **options)
    model(torch.randn(8, 16)).sum().backward()
    model.zero_grad()
    return model


@contextlib.contextmanager
def _counted_gathers(monkeypatch: pytest.MonkeyPatch):
    """Each gather FSDP2 makes of a unit's parameters: an `FSDPParamGroup.unshard` of a group not yet gathered, which
    on a mesh of more than one rank is an all-gather (on a mesh of one FSDP2 copies instead)."""
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

    made: list[str] = []
    unshard = FSDPParamGroup.unshard

    def counted(self, *args, **kwargs):
        if not self.is_unsharded and getattr(self, "_all_gather_result", None) is None:
            made.append("gather")
        return unshard(self, *args, **kwargs)

    monkeypatch.setattr(FSDPParamGroup, "unshard", counted)
    yield made


FIXED = torch.randn(4, 16, generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("raises", [False, True], ids=["returns", "raises-inside"])
def test_nothing_gathers_while_the_probes_own_code_runs_however_often_it_calls_the_model(
    one_rank, monkeypatch, raises
) -> None:
    model = _sharded()
    inside: list[int] = []

    def probe(m: Net) -> torch.Tensor:
        before = len(made)
        try:
            m(FIXED)
            m.middle(torch.randn(4, 32))
            m.middle(torch.randn(4, 32))
            if raises:
                m.first(torch.randn(4, 3))
            return m(FIXED)
        finally:
            inside.append(len(made) - before)

    with _counted_gathers(monkeypatch) as made:
        with pytest.raises(RuntimeError) if raises else contextlib.nullcontext():
            run_probe(model, probe, ProbeState(), [torch.device("cpu")], across_ranks=True)
    assert inside == [0]
    assert len(made) == 3  # each unit that holds parameters gathered once, before the probe's own code (the root holds none)


@pytest.mark.parametrize("form", ["tensor", "mapping", "callable"])
def test_a_held_pass_keeps_fsdp2s_casts_under_a_bf16_policy(one_rank, monkeypatch, form) -> None:
    """Under `MixedPrecisionPolicy(param_dtype=torch.bfloat16, output_dtype=torch.float32)` the probe's float inputs are
    cast to BF16 at each unit and its output to float32, as in FSDP2's own forward: the output equals that forward's,
    bit for bit, with nothing gathered inside the probe."""
    model = _sharded(mixed=True)
    with torch.no_grad():
        model.eval()
        want = model(FIXED)
        model.train()
    got: list[torch.Tensor] = []
    probe = {"tensor": FIXED, "mapping": {"x": FIXED}, "callable": lambda m: m(FIXED)}[form]
    fn = probe_callable(probe)

    def keep(m: Net) -> torch.Tensor:
        out = fn(m)
        got.append(out)
        return out

    with _counted_gathers(monkeypatch) as made:
        run_probe(model, keep, ProbeState(), [torch.device("cpu")], across_ranks=True)
    assert len(made) == 3
    assert got[0].dtype == want.dtype == torch.float32
    assert torch.equal(got[0], want)


def _spied(model: Net, calls: list[str], broken: str | None = None) -> None:
    names = {id(m): name or "(root)" for name, m in model.named_modules()}
    for unit in probe_module.fsdp_units(model):
        gather = unit.unshard

        def spy(*args, unit=unit, gather=gather, **kwargs):
            calls.append(names[id(unit)])
            if names[id(unit)] == broken:
                raise RuntimeError("planted: this unit's gather fails")
            return gather(*args, **kwargs)

        unit.unshard = spy


def test_a_unit_whose_gather_raises_leaves_every_other_unit_gathered_and_the_probes_code_unrun(one_rank) -> None:
    """The units' gathers are the pass's collectives, and the peers make all of them: one that raises on this rank
    leaves the others still tried, in the same order, and the probe's own code is not run, since a unit left
    sharded would gather inside it on this rank alone. The pass raises with the unit's name, and every unit is
    sharded again."""
    model = _sharded()
    calls: list[str] = []
    entered: list[int] = []
    _spied(model, calls, broken="middle")
    with pytest.raises(RuntimeError, match="middle"):
        run_probe(model, lambda m: entered.append(1), ProbeState(), [torch.device("cpu")], across_ranks=True)
    assert calls == ["(root)", "first", "middle", "last"]
    assert entered == []
    assert all(type(p).__name__ == "DTensor" for p in model.parameters())


@pytest.mark.parametrize("fails", ["streams", "attention", "opening"])
def test_the_gathers_come_before_anything_else_the_pass_sets_up_that_can_raise(one_rank, monkeypatch, fails) -> None:
    """The random streams' fork, the attention switch and the probe's own opening can each raise; the gathers come
    first, so every unit is gathered on this rank as on its peers whichever one raises."""
    model = _sharded()
    calls: list[str] = []
    _spied(model, calls)

    def raising(*args, **kwargs):
        raise RuntimeError(f"planted: the {fails} fail")

    target = {"streams": (torch.random, "fork_rng"), "attention": (probe_module, "_sdpa_instead_of_flash"),
              "opening": (probe_module, "_open_probe")}[fails]
    monkeypatch.setattr(*target, raising)
    with pytest.raises(RuntimeError, match="planted"):
        run_probe(model, lambda m: m(FIXED), ProbeState(), [torch.device("cpu")], across_ranks=True)
    assert calls == ["(root)", "first", "middle", "last"]
    assert all(type(p).__name__ == "DTensor" for p in model.parameters())
