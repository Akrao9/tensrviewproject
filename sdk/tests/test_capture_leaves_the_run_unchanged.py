"""TensorQuill does not change the run it watches. The same small model is trained from one seed without
TensorQuill and under capture, and the two must be the same run: every parameter, buffer and optimizer state
tensor bit for bit at the end, every parameter's gradient bit for bit at every step (read in a hook of the
optimizer that runs last before its step, after any read of capture's own), and the torch, Python `random` and NumPy streams (CUDA's where there is a GPU) in the same state
at the end.

A plain PyTorch loop makes every call here. The model has dropout and batch statistics, the data order is a
seeded shuffle and the loop draws from each stream between steps, so a draw TensorQuill made would move the run
and not only a counter.

Crossed (`test_capture_leaves_parameters_gradients_and_streams_as_the_uncaptured_run_has_them`): the ways capture is switched on (`CAPTURE`), automatic and manual steps, and eager, whole-model compiled
and block-by-block compiled execution (`aot_eager`, which needs no C++ compiler). Run once each on default
capture in eager mode (`test_capture_leaves_the_run_unchanged_in_each_way_a_loop_drives_it`, `CASES`):
accumulation with a flush between the first backward and the optimizer step, clipping, a gradient scaler, an evaluation forward between steps,
and a resume in a second attempt through the optimizer's own `load_state_dict` and through
`torch.distributed.checkpoint`. Every run is compared with an uncaptured run that was first shown equal to a
second uncaptured run (`_reference`); a resume hands each run its own copy of the saved state, because PyTorch's
restore keeps the saved tensors and a later run would train on state an earlier one moved.

With manual steps the loop calls `record_grads()` before clipping, as an adapter does. The `threads` row writes to
a file so that the heartbeat thread runs beside the writer; what the system readings add on a GPU (the NVML thread,
which needs the `nvml` extra installed) and the CUDA rows run only where there is one.

Each thing held was broken on purpose in TensorQuill's source, the failing tests counted, and the break taken
out again (Dec 15, 2026, macOS, CPU, PyTorch 2.15.0, Python 3.12). The tests that fail are rows of the two
tests named above, 39 rows in all on a CPU; the rows are named below by their capture, steps and execution:

- a `torch.rand` draw in the statistics hook, its value used: 33 fail, every one but the six router rows,
  which watch no layer. With the value unused only 19 fail, because PyTorch drops an unused draw from a
  compiled graph and the compiled hooks then draw nothing;
- a `torch.rand` draw in the router hook: the four router rows that run it eagerly fail (eager and block by
  block; the draw is unused, so the whole-model compiled rows drop it);
- a Python `random` draw on the writer thread: all 39 fail;
- a NumPy draw at the flush: all 39 fail;
- one gradient scaled in place where its norm is read: 36 fail, every one but the three router rows with
  automatic steps, where no gradient is read;
- one parameter scaled in place at the flush: all 39 fail.

A probe (`probe=` every second step, a callable that draws from torch's and Python's streams before its forward) has
rows of its own: on blocks compiled one by one, and on the model sharded by FSDP2 on a mesh of one rank in a process
group of one (from PyTorch 2.7, which FSDP2 on the CPU needs), each by automatic and manual steps, against the
uncaptured run of the same execution. With the training flags not put back after the probe all 4 fail, and with the
probe's fork of the streams taken out all 4 fail (Dec 16, 2026, PyTorch 2.15.0).

The CPU tests also pass on the declared floors: Python 3.11.18 with PyTorch 2.6.0 in a Linux container (arm64),
the same day. Nothing here has run on a GPU."""

from __future__ import annotations

import contextlib
import copy
import functools
import importlib.util
import random

import pytest
import torch
import torch.distributed.checkpoint.state_dict as checkpoint_state
from torch import nn

import tensorquill
from conftest import Router

DIM, EXPERTS, BATCH, SAMPLES, STEPS, RESUME_AT = 8, 4, 4, 64, 6, 3
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

CAPTURE = {
    "default": {},
    "full": {"capture": "full"},
    "every_layer": {"layers": "all"},
    "routers": {"routers": {"router": EXPERTS}},
    "threads": {"system": True, "heartbeat_seconds": 0.01},
}
EXECUTIONS = ["eager", "whole", "blocks"]
CASES = ["accumulation", "clipping", "scaler", "evaluation", "resume_plain", "resume_checkpoint"]
MANUAL_CASES = ["accumulation", "resume_plain", "resume_checkpoint"]


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(DIM, DIM)
        self.norm = nn.BatchNorm1d(DIM)
        self.drop = nn.Dropout(0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(torch.relu(self.norm(self.lin(x))))


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(_Block() for _ in range(3))
        self.router = Router(DIM, EXPERTS)
        self.experts = nn.ModuleList(nn.Linear(DIM, DIM) for _ in range(EXPERTS))
        self.out = nn.Linear(DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        logits, choice = self.router(x)
        stacked = torch.stack([expert(x) for expert in self.experts], dim=1)
        picked = stacked.gather(1, choice[:, None, None].expand(-1, 1, x.shape[-1])).squeeze(1)
        return self.out(picked) + 0.01 * logits.logsumexp(dim=-1, keepdim=True)


def _numpy_random():
    import numpy

    return numpy.random


def _attempt(capture, steps_by, execution, case, device, out, start, stop, saved, grads):
    """One training attempt of steps `start` to `stop`, under capture when `capture` is not None, resumed from
    `saved` when that is given. Returns the model, the optimizer and the state a resume would load."""
    model = _Model().to(device)
    if execution == "sharded":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh(device, (1,))
        for block in model.blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scaler = torch.amp.GradScaler(device) if case == "scaler" else None
    if execution == "blocks":
        for block in model.blocks:
            block.compile(backend="aot_eager")
    session = None
    if capture is not None:
        options = {"heartbeat_seconds": None, **capture}
        to_file = options["heartbeat_seconds"] is not None
        sink = tensorquill.JsonlSink(out / "records.jsonl") if to_file else tensorquill.MemorySink()
        if scaler is not None:
            options["scaler"] = scaler
        session = tensorquill.init(model, run_id="unchanged", sink=sink, every=2, auto_step=steps_by == "auto",
                                   start_step=start, **options)
    runner = torch.compile(model, backend="aot_eager") if execution == "whole" else model
    if saved is not None:
        model.load_state_dict(saved["model"])
        if case == "resume_checkpoint":
            checkpoint_state.set_optimizer_state_dict(model, optimizer, optim_state_dict=saved["optimizer"])
        else:
            optimizer.load_state_dict(saved["optimizer"])
    optimizer.register_step_pre_hook(
        lambda *_: grads.append({name: _local(p.grad) for name, p in model.named_parameters()}))
    data = torch.randn(SAMPLES, DIM).to(device)
    order = torch.randperm(SAMPLES).to(device)
    microbatches = 2 if case == "accumulation" else 1
    if case == "warm_up" and start == 0:
        with session.not_a_step() if session is not None else contextlib.nullcontext():
            runner(data[:BATCH] * 3).float().pow(2).mean().backward()
        optimizer.zero_grad()
    for step in range(start, stop):
        optimizer.zero_grad()
        for micro in range(microbatches):
            at = ((step * microbatches + micro) * BATCH) % SAMPLES
            scale = 1.0 + 0.1 * random.random() + (0.1 * float(_numpy_random().rand()) if HAS_NUMPY else 0.0)
            x = data[order[at:at + BATCH]] * scale + 0.1 * torch.rand(())
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = runner(x).float().pow(2).mean() / microbatches
            (scaler.scale(loss) if scaler is not None else loss).backward()
            if session is not None and case == "accumulation" and micro == 0:
                session.flush()
        if session is not None and steps_by == "manual":
            session.record_grads()
        if case == "clipping":
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if session is not None and steps_by == "manual":
            session.step()
        if case == "evaluation":
            model.eval()
            with torch.no_grad():
                runner(data[:BATCH])
            model.train()
    if case == "resume_checkpoint":
        kept = checkpoint_state.get_optimizer_state_dict(model, optimizer)
    else:
        kept = optimizer.state_dict()
    state = copy.deepcopy({"model": model.state_dict(), "optimizer": kept})
    if session is not None:
        session.close()
    return model, optimizer, state


def _run(capture=None, *, steps_by="auto", execution="eager", case=None, device="cpu", out=None):
    """One whole run from the seed, in one attempt or, for a resume case, in two. What it returns is all that is
    compared: the final tensors, each step's gradients and where each stream ended."""
    torch.manual_seed(0)
    random.seed(0)
    if HAS_NUMPY:
        _numpy_random().seed(0)
    grads: list[dict[str, torch.Tensor]] = []
    resumes = case in ("resume_plain", "resume_checkpoint")
    first_stop = RESUME_AT if resumes else STEPS
    model, optimizer, state = _attempt(capture, steps_by, execution, case, device, out, 0, first_stop, None, grads)
    if resumes:
        model, optimizer, _ = _attempt(capture, steps_by, execution, case, device, out, first_stop, STEPS, state,
                                       grads)
    tensors = {f"model {name}": _local(value) for name, value in model.state_dict().items()}
    for index, held in enumerate(optimizer.state_dict()["state"].values()):
        for name, value in held.items():
            tensors[f"optimizer state {index} {name}"] = _local(torch.as_tensor(value))
    streams = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if HAS_NUMPY:
        streams["numpy"] = _numpy_random().get_state()
    if device == "cuda":
        streams["cuda"] = torch.cuda.get_rng_state_all()
    return {"tensors": tensors, "grads": grads, "streams": streams}


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """A copy of `tensor`, or of this rank's part of a DTensor (on one rank, all of it)."""
    local = getattr(tensor, "to_local", None)
    return (local() if callable(local) else tensor).detach().clone()


def _same(a, b) -> bool:
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if hasattr(a, "tolist"):
        return a.tolist() == b.tolist()
    return a == b


def _differences(run, reference) -> list[str]:
    """What `run` has that the reference has differently, by name; empty when they are the same run."""
    found = [name for name, value in reference["tensors"].items() if not _same(run["tensors"][name], value)]
    if len(run["grads"]) != len(reference["grads"]):
        found.append(f"{len(run['grads'])} steps against {len(reference['grads'])}")
    for step, (ours, theirs) in enumerate(zip(run["grads"], reference["grads"])):
        found += [f"gradient of {name} at step {step}" for name, value in theirs.items()
                  if not _same(ours[name], value)]
    found += [f"{name} stream" for name, state in reference["streams"].items()
              if not _same(run["streams"][name], state)]
    return found


@functools.cache
def _reference(execution="eager", case=None, device="cpu"):
    """The uncaptured run, returned only once a second uncaptured run has equalled it: a run that differs from
    itself is no reference, and says so here, not as a failure blamed on capture."""
    first = _run(execution=execution, case=case, device=device)
    second = _run(execution=execution, case=case, device=device)
    differing = _differences(second, first)
    assert differing == [], f"two runs without TensorQuill differ, so nothing can be compared with them: {differing}"
    return first


@pytest.mark.parametrize("execution", EXECUTIONS)
def test_two_runs_without_tensorquill_are_the_same_run(execution):
    reference = _reference(execution)
    assert len(reference["grads"]) == STEPS
    assert set(reference["streams"]) == ({"torch", "python", "numpy"} if HAS_NUMPY else {"torch", "python"})


def test_a_run_that_draws_once_more_or_moves_one_value_is_seen_to_differ():
    """The comparison itself can fail: one more draw from a stream, or the last bit of one value, is named."""
    reference = _reference()
    drawn = copy.deepcopy(reference)
    generator = random.Random()
    generator.setstate(drawn["streams"]["python"])
    generator.random()
    drawn["streams"]["python"] = generator.getstate()
    assert _differences(drawn, reference) == ["python stream"]
    moved = copy.deepcopy(reference)
    weight = moved["tensors"]["model out.weight"]
    weight[0, 0] = torch.nextafter(weight[0, 0], torch.tensor(float("inf")))
    grad = moved["grads"][2]["blocks.1.lin.bias"]
    grad[0] = torch.nextafter(grad[0], torch.tensor(float("inf")))
    assert _differences(moved, reference) == ["model out.weight", "gradient of blocks.1.lin.bias at step 2"]


@pytest.mark.parametrize("execution", EXECUTIONS)
@pytest.mark.parametrize("steps_by", ["auto", "manual"])
@pytest.mark.parametrize("capture", list(CAPTURE))
def test_capture_leaves_parameters_gradients_and_streams_as_the_uncaptured_run_has_them(
        capture, steps_by, execution, tmp_path):
    run = _run(CAPTURE[capture], steps_by=steps_by, execution=execution, out=tmp_path)
    assert _differences(run, _reference(execution)) == []
    if capture == "threads":
        assert (tmp_path / "records.beat.json").exists(), "the heartbeat thread wrote no beat during the run"


@pytest.mark.parametrize("case,steps_by", [(case, "auto") for case in CASES]
                         + [(case, "manual") for case in MANUAL_CASES])
def test_capture_leaves_the_run_unchanged_in_each_way_a_loop_drives_it(case, steps_by):
    run = _run(CAPTURE["default"], steps_by=steps_by, case=case)
    assert _differences(run, _reference(case=case)) == []


@pytest.mark.parametrize("execution", EXECUTIONS)
@pytest.mark.parametrize("steps_by", ["auto", "manual"])
@pytest.mark.parametrize("capture", ["default", "full", "routers"])
def test_a_warm_up_inside_not_a_step_leaves_the_run_unchanged(capture, steps_by, execution):
    """A forward and backward before the first step, inside `session.not_a_step()` (the first compiled call where the
    model is compiled), then its gradients cleared: the run is the uncaptured run that makes the same warm-up."""
    run = _run(CAPTURE[capture], steps_by=steps_by, execution=execution, case="warm_up")
    assert _differences(run, _reference(execution, case="warm_up")) == []


PROBE_BATCH = torch.randn(BATCH, DIM, generator=torch.Generator().manual_seed(11))


def _probe_options(calls: list) -> dict:
    """`probe=` every second step, a callable that draws from torch's and Python's streams before the forward, as a
    probe may: what it draws and what the forward does must leave the run as it was."""

    def probe(model):
        calls.append(model.training)
        torch.rand(1)
        random.random()
        return model(PROBE_BATCH)

    return {"probe": probe, "probe_every": 2}


@pytest.fixture
def one_rank():
    import torch.distributed as dist

    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed and no process group yet")
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("steps_by", ["auto", "manual"])
def test_a_probe_on_blocks_compiled_one_by_one_leaves_the_run_unchanged(steps_by):
    calls: list = []
    run = _run(_probe_options(calls), steps_by=steps_by, execution="blocks")
    assert calls == [False] * (STEPS // 2)
    assert _differences(run, _reference("blocks")) == []


@pytest.mark.skipif(tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7),
                    reason="FSDP2 on the CPU needs PyTorch 2.7 or later")
@pytest.mark.parametrize("steps_by", ["auto", "manual"])
def test_a_probe_on_a_model_sharded_on_one_rank_leaves_the_run_unchanged(one_rank, steps_by):
    calls: list = []
    run = _run(_probe_options(calls), steps_by=steps_by, execution="sharded")
    assert calls == [False] * (STEPS // 2)
    assert _differences(run, _reference("sharded")) == []


def test_the_numpy_stream_is_among_those_compared():
    pytest.importorskip("numpy", reason="NumPy is not installed, so its stream is not drawn from or compared")
    assert "numpy" in _reference()["streams"]


@needs_gpu
@pytest.mark.parametrize("execution", ["eager", "blocks"])
@pytest.mark.parametrize("steps_by", ["auto", "manual"])
@pytest.mark.parametrize("capture", ["default", "full", "threads"])
def test_on_cuda_under_bf16_capture_leaves_the_run_and_the_cuda_stream_unchanged(
        capture, steps_by, execution, tmp_path):
    run = _run(CAPTURE[capture], steps_by=steps_by, execution=execution, device="cuda", out=tmp_path)
    reference = _reference(execution, device="cuda")
    assert "cuda" in reference["streams"]
    assert _differences(run, reference) == []
