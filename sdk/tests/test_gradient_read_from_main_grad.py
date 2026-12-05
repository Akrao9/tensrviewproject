"""A gradient kept in `main_grad` where `.grad` is None is read from there.

Megatron-LM's data-parallel wrapper adds each parameter's `.grad` into `param.main_grad`, a view of one
flat buffer, after backward and sets `.grad` to None; its optimizer steps from `main_grad` and the
buffer is zeroed at the start of the next iteration (`megatron/core/distributed/distributed_data_parallel.py`
and `megatron/core/optimizer/optimizer.py` at `4b11b8168`, read, not run: it needs CUDA). Before this,
those parameters had no gradient norm and, from the second weight check, were named under
`grads_not_read` with the run degraded. Now the norm is read from `main_grad` as from `.grad`, a
`main_grad` that cannot be read is named with why, a `.grad` that is there is still the one read, and
how many parameters were read from `main_grad` is said once a session. The stand-in here does what the
wrapper does, on the CPU: a post-accumulate hook adds `.grad` into a view of one flat buffer and sets
`.grad` to None, the optimizer steps from `main_grad`, and the buffer is zeroed after the step.
"""

from __future__ import annotations

import logging
import math
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.evidence import build_evidence

STEPS = 16  # weight checks at steps 3, 7, 11 and 15 with weights=4: the moved-weight rule judges from 7
SAID = "from main_grad, where .grad was None"


class MainGradSGD(torch.optim.Optimizer):
    """Plain SGD on `.grad`, or on `main_grad` where `.grad` is None, as Megatron's optimizer reads it."""

    def __init__(self, params, lr: float = 1e-2) -> None:
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):  # noqa: ANN001
        for group in self.param_groups:
            for p in group["params"]:
                source = p.grad if p.grad is not None else getattr(p, "buffer_grad", None)
                if source is not None:
                    p.add_(source.to(p.dtype), alpha=-group["lr"])


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b, self.c = nn.Linear(4, 8), nn.Linear(8, 8), nn.Linear(8, 2)
        self.unused = nn.Linear(2, 2)  # never called in forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c(torch.relu(self.b(torch.relu(self.a(x)))))


def _add_into_buffer(param: torch.Tensor) -> None:
    param.buffer_grad.add_(param.grad)
    param.grad = None


def _megatron_buffer(params, dtype: torch.dtype | None = None, main_grad=None) -> torch.Tensor:  # noqa: ANN001
    """One flat buffer; each parameter's `buffer_grad` is its view, which the hook adds `.grad` into.
    `main_grad` is that view unless `main_grad(param, view)` gives another value to set."""
    params = list(params)
    flat = torch.zeros(sum(p.numel() for p in params), dtype=dtype or params[0].dtype)
    offset = 0
    for p in params:
        view = flat[offset:offset + p.numel()].view(p.shape)
        offset += p.numel()
        p.buffer_grad = view
        p.main_grad = view if main_grad is None else main_grad(p, view)
        p.register_post_accumulate_grad_hook(_add_into_buffer)
    return flat


def _train(model: nn.Module, flat: torch.Tensor | None, *, auto_step: bool = True, runner=None,
           poison: tuple[int, str] | None = None, **kwargs) -> tuple[list[dict], list[str]]:
    """Train STEPS steps; the records with a step, and the warnings said that name main_grad."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = MainGradSGD(params)
    sink = tensorquill.MemorySink()
    named = dict(model.named_parameters())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, auto_step=auto_step,
                                   heartbeat_seconds=None, **kwargs)
        torch.manual_seed(1)
        dtype = next(model.parameters()).dtype
        for step in range(STEPS):
            (model if runner is None else runner)(torch.randn(8, 4, dtype=dtype)).pow(2).mean().backward()
            if poison is not None and poison[0] == step:
                p = named[poison[1]]
                target = p.grad if p.grad is not None else p.buffer_grad
                target.view(-1)[0] = math.inf
            opt.step()
            if not auto_step:
                session.step()  # after the step, before the buffer is zeroed
            opt.zero_grad()
            if flat is not None:
                flat.zero_()  # zero_grad_buffer()
        session.close()
    said = [str(w.message) for w in caught if "main_grad" in str(w.message)]
    return [r for r in sink.records if "step" in r], said


def _net(dtype: torch.dtype = torch.float32) -> Net:
    torch.manual_seed(0)
    return Net().to(dtype)


TRAINED = ["a.weight", "a.bias", "b.weight", "b.bias", "c.weight", "c.bias"]
UNUSED = ["unused.weight", "unused.bias"]


def _reference(dtype: torch.dtype = torch.float32, **kwargs) -> list[dict]:
    """The same run with `.grad` left where it is."""
    return _train(_net(dtype), None, **kwargs)[0]


def _healthy(records: list[dict]) -> None:
    evidence = build_evidence(records)
    checks = evidence["kind_checks"]
    assert checks["grad_spike"]["value"] == "checked"
    assert checks["stalled_weights"]["value"] == "checked"
    assert evidence["run_state"]["state"] == "healthy"
    assert not any(r.get("grads_not_read") for r in records)


@pytest.mark.parametrize("auto_step", [True, False])
def test_every_gradient_in_main_grad_is_read(auto_step):
    model = _net()
    flat = _megatron_buffer(model.parameters())
    records, said = _train(model, flat, auto_step=auto_step)
    reference = _reference(auto_step=auto_step)
    for got, want in zip(records, reference):
        assert {k: got["grad_norms"][k] for k in TRAINED} == want["grad_norms"]
        assert got["grad_norm"] == pytest.approx(want["grad_norm"], rel=1e-6)
        # An unused parameter's main_grad is a zero view of the buffer: read as 0, where .grad is skipped.
        assert {k: got["grad_norms"][k] for k in UNUSED} == {"unused.weight": 0.0, "unused.bias": 0.0}
    _healthy(records)
    assert len(said) == 1  # once a session
    assert said[0].startswith(f"TensorQuill read the gradient norms of 8 parameters {SAID}")


def test_some_gradients_in_main_grad_are_read():
    model = _net()
    flat = _megatron_buffer(model.b.parameters())
    records, said = _train(model, flat)
    reference = _reference()
    for got, want in zip(records, reference):
        assert got["grad_norms"] == want["grad_norms"]
    _healthy(records)
    assert len(said) == 1 and f"of 2 parameters {SAID}" in said[0]


def test_float32_main_grad_of_a_bfloat16_weight_is_read_in_float32():
    model = _net(torch.bfloat16)
    flat = _megatron_buffer(model.parameters(), dtype=torch.float32)
    records, _ = _train(model, flat)
    reference = _reference(torch.bfloat16)
    for got, want in zip(records, reference):
        for name in TRAINED:
            assert got["grad_norms"][name] == pytest.approx(want["grad_norms"][name], rel=1e-6)
    _healthy(records)


@pytest.mark.parametrize("weight_decay", [0.0, 0.01])
def test_updates_are_checked_with_gradients_from_main_grad(weight_decay):
    # As Megatron's float32 optimizer: the step reads .grad = main_grad (optimizer.py:1651), here set only
    # after record_grads read main_grad, and cleared again before session.step().
    model = _net()
    flat = _megatron_buffer(model.parameters())
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=weight_decay)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, auto_step=False,
                               heartbeat_seconds=None, updates=True)
    torch.manual_seed(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(STEPS):
            model(torch.randn(8, 4)).pow(2).mean().backward()
            session.record_grads()
            for p in params:
                p.grad = p.main_grad
            opt.step()
            session.record_updates(opt)
            opt.zero_grad()
            session.step()
            flat.zero_()
        session.close()
    records = [r for r in sink.records if "step" in r]
    assert set(records[-1]["grad_norms"]) == set(TRAINED + UNUSED)
    if weight_decay:
        # The false alarm of the zero main_grad rule: the unused layer's main_grad is truly zero, and AdamW's
        # weight decay still moves it, so it is named as if read after the buffer was zeroed.
        named = {name for r in records for name in (r.get("grads_not_read") or {})}
        assert named == set(UNUSED)
        return
    _healthy(records)
    assert build_evidence(records)["kind_checks"]["update_spike"]["value"] == "checked"


def _sharded(p, view):  # noqa: ANN001
    p.main_param_sharded = True
    return view


@pytest.mark.parametrize(("make", "why"), [
    (lambda p, view: view.reshape(1, -1), "its main_grad has shape [1, {n}], the weight {shape}"),
    (lambda p, view: torch.zeros(p.shape, dtype=torch.int32), "its main_grad is int32, not floating point"),
    (lambda p, view: torch.empty(p.shape, device="meta"), "its main_grad is on meta, the weight on cpu"),
    (lambda p, view: view.to_sparse(), "its main_grad is a sparse_coo tensor, not a dense one"),
    (_sharded, "its gradient is in main_grad, which Megatron-LM's distributed optimizer reduces only in "
               "this rank's shard"),
], ids=["shape", "integer", "device", "sparse", "distributed_optimizer"])
def test_a_main_grad_not_read_is_named_with_why(make, why):
    model = _net()
    flat = _megatron_buffer(model.b.parameters(), main_grad=make)
    records, said = _train(model, flat)
    assert set(records[-1]["grad_norms"]) == {"a.weight", "a.bias", "c.weight", "c.bias"}
    named = {name: (r["step"], text) for r in records for name, text in (r.get("grads_not_read") or {}).items()}
    shapes = {"b.weight": [8, 8], "b.bias": [8]}
    assert named == {name: (0, why.format(n=math.prod(shape), shape=shape)) for name, shape in shapes.items()}
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert evidence["run_state"]["state"] == "degraded"
    assert said == []


def test_a_grad_that_is_there_is_read_before_main_grad():
    model = _net()
    for name, p in model.named_parameters():
        if name in TRAINED:  # each has a .grad at every step
            p.main_grad = torch.full_like(p, 7.0)  # never what .grad holds
    records, said = _train(model, None)
    reference = _reference()
    assert [r["grad_norms"] for r in records] == [r["grad_norms"] for r in reference]
    assert said == []


@pytest.mark.parametrize("value", [None, 1.5, "main", [0.0]])
def test_a_main_grad_that_is_no_tensor_is_passed_over(value):
    # .grad is kept, so the run is the reference one; an attribute of that name changes nothing.
    model = _net()
    for p in model.parameters():
        p.main_grad = value
    records, said = _train(model, None)
    assert [r["grad_norms"] for r in records] == [r["grad_norms"] for r in _reference()]
    _healthy(records)
    assert said == []


def test_a_non_finite_main_grad_raises_non_finite_as_a_grad_does():
    def incident(records):  # noqa: ANN001, ANN202
        found = [i for i in build_evidence(records)["incidents"] if i["kind"] == "non_finite"]
        assert len(found) == 1
        return found[0]["step"], records[found[0]["step"]]["grad_norms"]["b.weight"]

    model = _net()
    flat = _megatron_buffer(model.parameters())
    from_main, _ = _train(model, flat, poison=(9, "b.weight"))
    from_grad = _reference(poison=(9, "b.weight"))
    assert incident(from_main) == incident(from_grad) == (9, math.inf)


def test_grads_read_every_second_step_from_main_grad():
    model = _net()
    flat = _megatron_buffer(model.parameters())
    records, _ = _train(model, flat, grads=2)
    reference = _reference(grads=2)
    read = [r for r in records if r["grad_norms"]]
    assert [r["step"] for r in read] == [r["step"] for r in reference if r["grad_norms"]]
    assert len(read) < len(records)
    for got, want in zip(records, reference):
        assert {k: v for k, v in got["grad_norms"].items() if k in TRAINED} == want["grad_norms"]
    assert not any(r.get("grads_not_read") for r in records)


def test_main_grad_under_torch_compile_with_no_recompile():
    model = _net()
    flat = _megatron_buffer(model.parameters())
    compiled = torch.compile(model, backend="aot_eager")
    torch._dynamo.utils.counters.clear()
    with torch._dynamo.config.patch(error_on_recompile=True):
        records, said = _train(model, flat, runner=compiled)
    assert dict(torch._dynamo.utils.counters["graph_break"]) == {}
    assert torch._dynamo.utils.counters["frames"]["ok"] >= 1
    reference = _reference()
    for got, want in zip(records, reference):
        for name in TRAINED:
            assert got["grad_norms"][name] == pytest.approx(want["grad_norms"][name], rel=1e-5)
    _healthy(records)
    assert len(said) == 1


def test_main_grad_read_under_warnings_as_errors(caplog):
    model = _net()
    flat = _megatron_buffer(model.parameters())
    params = list(model.parameters())
    opt = MainGradSGD(params)
    sink = tensorquill.MemorySink()
    with caplog.at_level(logging.WARNING, logger="tensorquill"), warnings.catch_warnings():
        warnings.simplefilter("error")
        session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None,
                                   quiet=True)
        torch.manual_seed(1)
        for _ in range(STEPS):
            model(torch.randn(8, 4)).pow(2).mean().backward()
            opt.step()
            flat.zero_()
        session.close()
    records = [r for r in sink.records if "step" in r]
    assert all(set(r["grad_norms"]) == set(TRAINED + UNUSED) for r in records)
    lines = [r.getMessage() for r in caplog.records if SAID in r.getMessage()]
    assert len(lines) == 1


def test_a_main_grad_read_after_the_buffer_is_zeroed_is_named():
    # session.step() after zero_grad_buffer(): every norm reads 0 while the weights move. Each trained weight is
    # named; the unused layer, whose main_grad is truly zero and which plain SGD leaves alone, is not.
    model = _net()
    flat = _megatron_buffer(model.parameters())
    opt = MainGradSGD(list(model.parameters()))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, auto_step=False,
                               heartbeat_seconds=None)
    torch.manual_seed(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(STEPS):
            model(torch.randn(8, 4)).pow(2).mean().backward()
            opt.step()
            flat.zero_()
            session.step()  # too late: the buffer is zeroed
        session.close()
    records = [r for r in sink.records if "step" in r]
    assert all(set(r["grad_norms"].values()) == {0.0} for r in records)
    named = {name: (r["step"], why) for r in records for name, why in (r.get("grads_not_read") or {}).items()}
    why = ("weight changed, but its main_grad was all zero at every read at steps 4 to 7, as when it is read after "
           "the buffer is zeroed (call session.step() after optimizer.step() and before the next zero_grad_buffer())")
    assert named == {name: (7, why) for name in TRAINED}
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert evidence["run_state"]["state"] == "degraded"


def test_a_zero_grad_not_from_main_grad_is_not_named_so():
    # The zero rule reads only gradients read from main_grad: a .grad that is exactly zero (a layer scaled by
    # zero in the forward) on a weight AdamW decays is read as 0 and not named.
    class Gated(Net):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x) + 0.0 * self.unused(x[:, :2])

    torch.manual_seed(0)
    model = Gated()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    for _ in range(STEPS):
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    session.close()
    records = [r for r in sink.records if "step" in r]
    assert records[-1]["grad_norms"]["unused.weight"] == 0.0
    _healthy(records)


# ---- Megatron-LM's distributed optimizer (Dec 5, 2026) -----------------------------------------------------------
# Under `--use-distributed-optimizer` the gradient sync is a reduce-scatter: only this rank's shard of the buffer is
# reduced, the rest is this rank's own gradient (`param_and_grad_buffer.py` lines 772-786 at `4b11b8168`). Megatron's
# own gradient norm is taken over each rank's reduced shard and summed across the ranks of the optimizer
# (`get_grad_stats_parallel_group` in `distrib_optimizer.py`): a per-parameter norm would need that collective. The
# optimizer marks only 16-bit weights `main_param_sharded` (lines 620 and 965); a float32 weight carries no mark, and
# its `main_grad` was read as if it were the gradient. Now, where the distributed optimizer is known to be in use
# (the model given to `init` is the wrapper whose `ddp_config.use_distributed_optimizer` is True, or any weight of
# the session is marked), no weight's `main_grad` is read: each is named with why. Not run on Megatron (CUDA).

MIXED = ("its gradient is in main_grad, and Megatron-LM's distributed optimizer is in use, whose gradient sync "
         "reduces only this rank's shard of the buffer: main_grad mixes reduced gradients and this rank's own, so "
         "its norm is not the gradient's")


class Wrapped(nn.Module):
    """A stand-in for Megatron's DistributedDataParallel: the model under `module`, and its `ddp_config`."""

    def __init__(self, module: nn.Module, distributed: bool) -> None:
        super().__init__()
        self.module = module
        self.ddp_config = type("Config", (), {"use_distributed_optimizer": distributed})()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


def test_float32_weights_under_the_distributed_optimizer_are_named_not_read():
    model = Wrapped(_net(), distributed=True)
    flat = _megatron_buffer(model.parameters())
    records, said = _train(model, flat)
    assert all(r["grad_norms"] == {} and r["grad_norm"] is None for r in records)
    named = {name: (r["step"], why) for r in records for name, why in (r.get("grads_not_read") or {}).items()}
    assert named == {f"module.{name}": (0, MIXED) for name in TRAINED + UNUSED}
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert evidence["run_state"]["state"] == "degraded"
    assert said == []


def test_a_float32_weight_beside_a_marked_one_is_named_not_read():
    # b is marked (a 16-bit weight there); a and c carry no mark, as float32 weights do: none is read.
    model = _net()
    flat = _megatron_buffer(model.parameters(), main_grad=lambda p, view: view)
    for p in model.b.parameters():
        p.main_param_sharded = True
    records, said = _train(model, flat)
    assert all(r["grad_norms"] == {} for r in records)
    named = {name: why for r in records for name, why in (r.get("grads_not_read") or {}).items()}
    sharded = ("its gradient is in main_grad, which Megatron-LM's distributed optimizer reduces only in this rank's "
               "shard")
    assert named == {**{name: MIXED for name in TRAINED + UNUSED if not name.startswith("b.")},
                     "b.weight": sharded, "b.bias": sharded}
    assert build_evidence(records)["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert said == []


def test_the_wrapper_without_the_distributed_optimizer_is_read_as_before():
    model = Wrapped(_net(), distributed=False)
    flat = _megatron_buffer(model.parameters())
    records, said = _train(model, flat)
    reference = _reference()
    for got, want in zip(records, reference):
        assert {k.removeprefix("module."): v for k, v in got["grad_norms"].items() if k[7:] in TRAINED} == want["grad_norms"]
    _healthy(records)
    assert len(said) == 1


def test_a_grad_that_is_there_is_still_read_under_the_distributed_optimizer():
    # Only main_grad is refused: a .grad left where it is (no wrapper hook) is the gradient, read as before.
    model = Wrapped(_net(), distributed=True)
    for p in model.parameters():
        p.main_grad = torch.zeros_like(p)
    records, said = _train(model, None)
    reference = _reference()
    for got, want in zip(records, reference):
        assert {k[7:]: v for k, v in got["grad_norms"].items()} == want["grad_norms"]
    # The unused layer has no .grad, and its main_grad is not read.
    named = {name: why for r in records for name, why in (r.get("grads_not_read") or {}).items()}
    assert named == {f"module.{name}": MIXED for name in UNUSED}


def test_every_reader_gives_the_distributed_optimizers_reason(tmp_path, monkeypatch, capsys):
    # build_evidence, a RankJudge fed in pieces, and the report a judge writes read back from the store: one entry,
    # the same reason for each weight.
    from tensorquill import evidence as ev
    from test_judge_report import _read_back

    model = Wrapped(_net(), distributed=True)
    flat = _megatron_buffer(model.parameters())
    records, _ = _train(model, flat)
    want = [i for i in build_evidence(records).get("not_checked", []) if i["check"] == "gradients"]
    assert len(want) == 1 and want[0]["reason"].count(MIXED) == len(TRAINED + UNUSED)
    judge = ev.RankJudge(samples=False)
    for i in range(0, len(records), 3):
        assert judge.feed(records[i:i + 3]) == "ok"
    assert [i for i in judge.evidence().get("not_checked", []) if i["check"] == "gradients"] == want
    got, built, _ = _read_back(tmp_path / "store", records)
    assert [i for i in got.get("not_checked", []) if i["check"] == "gradients"] == want
    assert got["kind_checks"]["grad_spike"]["value"] == built["kind_checks"]["grad_spike"]["value"] == "unavailable"
    # The command line on the records file, its evidence file, and the MCP server's view of the same file.
    import json
    import sys

    from tensorquill import mcp_server

    path = tmp_path / "run.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    out = tmp_path / "evidence.json"
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(path), "-o", str(out)])
    ev.main()
    printed = capsys.readouterr().out
    cli = json.loads(out.read_text(encoding="utf-8"))
    assert [i for i in cli.get("not_checked", []) if i["check"] == "gradients"] == want
    assert "grad_spike" in printed or "gradient" in printed
    mcp = mcp_server.Source(path).open(None)["evidence"]
    assert [i for i in mcp.get("not_checked", []) if i["check"] == "gradients"] == want
    assert mcp["kind_checks"]["grad_spike"]["value"] == "unavailable"


def _shard_run(model: nn.Module, *, copies: bool) -> list[dict]:
    """auto_step=False, as the guide's Megatron block: an inner torch optimizer that holds, for each weight, either
    a view of a part of the weight's own storage (the distributed optimizer's float32 shard,
    `model_param.detach().view(-1)[start:end]` at `distrib_optimizer.py` line 629) or a float32 copy of it (the
    mixed-precision optimizer's main parameter), its gradient taken from main_grad as Megatron copies it."""
    params = list(model.parameters())
    flat = _megatron_buffer(params)
    held = [p.detach().clone() if copies else p.detach().view(-1)[: max(1, p.numel() // 2)] for p in params]
    opt = torch.optim.SGD(held, lr=1e-2)
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, auto_step=False,
                                   heartbeat_seconds=None)
        torch.manual_seed(1)
        for _ in range(STEPS):
            model(torch.randn(8, 4)).pow(2).mean().backward()
            for p, h in zip(params, held):
                h.grad = p.main_grad.reshape(-1)[: h.numel()].reshape(h.shape).clone()
            opt.step()
            if copies:
                with torch.no_grad():
                    for p, h in zip(params, held):
                        p.copy_(h)
            session.step()
            opt.zero_grad()
            flat.zero_()
        session.close()
    return [r for r in sink.records if "step" in r]


def test_an_optimizer_holding_shards_of_the_weights_is_found_without_the_wrapper():
    # A model of float32 weights given to init without Megatron's wrapper carries no mark and no ddp_config. The
    # optimizer that steps holds views of parts of the weights' own storage, as the distributed optimizer's float32
    # shards are: the global optimizer hook sees it step, and no main_grad is read.
    records = _shard_run(_net(), copies=False)
    assert all(r["grad_norms"] == {} for r in records)
    named = {name: why for r in records for name, why in (r.get("grads_not_read") or {}).items()}
    assert named == {name: MIXED for name in TRAINED + UNUSED}
    assert build_evidence(records)["kind_checks"]["grad_spike"]["value"] == "unavailable"


def test_an_optimizer_holding_copies_of_the_weights_is_read_as_before():
    # The mixed-precision optimizer's float32 copies share no storage with the weights: main_grad is read.
    records = _shard_run(_net(), copies=True)
    assert all(set(r["grad_norms"]) == set(TRAINED + UNUSED) for r in records)
    assert not any(r.get("grads_not_read") for r in records)



def test_under_an_all_reduce_wrapper_a_marked_weight_is_read_too():
    # ddp_config decides where it is visible (Dec 5, 2026, round 2): use_distributed_optimizer False is an all-reduce
    # (param_and_grad_buffer.py line 772), so main_grad is the whole reduced gradient, marked weight or not (Megatron's
    # LayerWiseDistributedOptimizer marks 16-bit weights while DDP all-reduces).
    inner = _net()
    model = Wrapped(inner, distributed=False)
    flat = _megatron_buffer(model.parameters())
    for p in inner.b.parameters():
        p.main_param_sharded = True
    records, _ = _train(model, flat)
    for got, want in zip(records, _reference()):
        assert {k.removeprefix("module."): v for k, v in got["grad_norms"].items() if k[7:] in TRAINED} == want["grad_norms"]
    assert not any(r.get("grads_not_read") for r in records)
