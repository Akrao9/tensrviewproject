"""Can TensorQuill measure `update_rms` for nanochat's `MuonAdamW`, on one rank?

`update_rms` is, for each parameter, the RMS of the learning-rate-scaled optimizer direction before storage rounding,
without a separately applied decoupled decay term. In `MuonAdamW` that is `lr * g` in the Muon branch, taken before
the cautious weight decay is added to it (`lr` being the group's rate times `max(1, rows / cols) ** 0.5`), and
`lr / bias1 * exp_avg / denom` in float32 in the AdamW branch, before the decoupled decay that is applied first and
before the parameter is written back to its storage dtype.

nanochat is never copied into this repository and never edited. It is imported from the clone given by
`--nanochat` (or `NANOCHAT_PATH`, or the first folder named `nanochat` beside one of this file's parents). The
stock kernels `adamw_step_fused` and `muon_step_fused` return nothing: the direction is a value inside one compiled
graph and is gone when the step ends. `instrumented_module` therefore builds, at run time, a copy of nanochat's
`optim.py` with one line added at the end of each kernel (`PATCHES`: return the direction's RMS, one value per
stacked matrix in the Muon branch) and wraps the two compiled kernels so that the copy's `MuonAdamW` keeps what they
return. Nothing else changes: the step's arithmetic is the stock one, and no second orthogonalization is run.
`required_change` prints that change as a diff against the clone; it is the change nanochat would need to make
the measurement available without a copy. A reader that runs after the stock step cannot get the direction back:
recomputing it needs a second Polar Express pass over every matrix, and the change of the parameter equals the
direction only when the Muon weight decay is 0 and the parameter is stored in float32 (`base_train.py` uses a
weight decay of 0.28, and nanochat stores the embeddings in bfloat16 when it computes in bfloat16).

`update_rms(optimizer)` is the measurement: a plain function from the instrumented optimizer to one detached
0-dimensional tensor per parameter, on the parameter's device, read from what the last step kept, with no host read.
It is given to TensorQuill as the optimizer's update reader in `test_nanochat_muon_reader.py`.

Commands (CPU here, CUDA unchanged; single rank only, it refuses a process group of more than one rank):

    python experiments/optimizer_updates/nanochat_muon.py diff                     the change the stock optimizer needs
    python experiments/optimizer_updates/nanochat_muon.py report  [--device cpu]   reference, parity, spike, capture
    python experiments/optimizer_updates/nanochat_muon.py compile --capture off|on [--backend inductor]
    python experiments/optimizer_updates/nanochat_muon.py timing  [--rounds 7 --steps 10]

Each prints one JSON object. The tests beside this file (`test_nanochat_muon.py`) hold what they claim.

Results, run on the CPU only (Dec 14, 2026, Apple M-series macOS, PyTorch 2.15.0 and the tests also on 2.6.0,
nanochat at 92d63d4, float32 compute, a two-layer model of width 128 with 21 parameters in 6 AdamW and 4 Muon groups):

- The measured optimizer trains to the same bits as the stock one (6 steps, every parameter).
- Against the float64 reference the worst relative error of the measured RMS was 1.6e-6 (AdamW) and 4.3e-7 (Muon)
  over 6 steps; the parameters after each step were within 3.4e-5 and 8.3e-5 of the step's size, with 75 of
  2,507,076 element-steps at the cautious mask's edge left out of that comparison.
- Each Muon matrix is reduced on its own: in one stack a zero gradient measured 0 and a NaN gradient measured NaN for
  that matrix alone, while one reduction over the stack would have been NaN for all three.
- A Muon direction's RMS is pinned to `lr * max(1, rows / cols) ** 0.5 / sqrt(max(rows, cols))` (within 5.2e-7 on
  every nonzero direction): Muon+ sets the Frobenius norm and the variance reduction keeps it. So a seeded learning
  rate spike of 30 times showed as 30 times on all 21 parameters, while a seeded gradient spike (loss times 1000)
  left every Muon parameter's RMS unchanged (ratio 1 within 1e-6) and moved the AdamW ones by 0.88 to 2.1 times.
  A dense and a rank-one gradient of one norm at one rate (`rank_steps`, four shapes, six steps) gave the same level
  within 1.1e-6. This is nanochat's step, not every orthogonalised one: `torch.optim.Muon`'s update follows the
  gradient's singular values, 0.10 to 0.26 times for rank-one against dense (`test_torch_muon_rank.py`).
  `update_spike`'s verdict on these series, read through an update reader, is held in `test_nanochat_muon_reader.py`:
  no incident on the healthy run, one at its step for the rate spike, none for the gradient spike.
- For a bfloat16 parameter in an AdamW group the measured RMS was within 1.3e-6 of the reference, while the stored
  change (what a reader after the step sees) was off by up to 1.3% at a rate of 0.01 and 0.16% at 0.2.
- TensorQuill on and off (`updates=True`, every step) gave the same final parameters and gradients, steps 0 to 5,
  and `update_not_read` = `{"MuonAdamW": "MuonAdamW is not Adam or AdamW: ..."}`. The recorded `lr` is each
  group's `lr`; the Muon groups of tall matrices apply `lr * sqrt(rows / cols)` (twice it for `c_fc`, 512 by 128).
- Compiled as `base_train.py` compiles (aot_eager and inductor on the CPU): no graph break in either arm, the same
  10 frames compiled, nanochat's two kernels compiled 4 times each (once per shape) with and without capture.
- Step time on the CPU (6 threads), medians of 70 interleaved steps of the eager model, in two runs: capture 1.00 and
  1.03, measured optimizer 1.06 and 1.05, post-step copy reader 1.10 and 1.06 times the stock step (15.5 to 17.0
  ms). No figure on a GPU, and nothing here says anything about more than one rank.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
VOCAB, SEQ, BATCH, WIDTH = 64, 16, 2, 128
MUON_WEIGHT_DECAY = 0.28

PATCHES = (
    ("adamw_step_fused", "    exp_avg_sq.copy_(exp_avg_sq32)\n",
     "    return (exp_avg32 / denom * step_size).square().mean().sqrt()\n"),
    ("muon_step_fused", "    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)\n",
     "    return (lr * g).float().square().mean(dim=(-2, -1)).sqrt()\n"),
)
"""Per kernel: the last line of its body, exactly as nanochat writes it, and the line added after it. The added line
returns the direction's RMS, computed from values the kernel already holds, after the parameter was written."""


def find_nanochat(given: str | os.PathLike | None = None) -> Path | None:
    """The nanochat clone: `given`, else `NANOCHAT_PATH`, else the first `nanochat` folder beside one of this file's
    parents that holds `nanochat/optim.py`. None when there is none."""
    for candidate in (given, os.environ.get("NANOCHAT_PATH")):
        if candidate:
            path = Path(candidate).expanduser().resolve()
            return path if (path / "nanochat" / "optim.py").is_file() else None
    for parent in HERE.parents:
        path = parent / "nanochat"
        if (path / "nanochat" / "optim.py").is_file():
            return path
    return None


def load(path: str | os.PathLike) -> types.SimpleNamespace:
    """nanochat's `optim` and `gpt` modules, imported from the clone at `path` (put first on `sys.path`).

    Dynamo's recompile limit is raised to 64 for the process: nanochat's kernels compile once for each parameter
    shape and dtype, and this harness steps more of them in one process than one model has (on PyTorch 2.6 the
    default of 8 was reached and, under `fullgraph=True`, raised)."""
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, max(64, getattr(torch._dynamo.config, name)))
    root = Path(path).resolve()
    loaded = sys.modules.get("nanochat")
    if loaded is not None and Path(loaded.__file__).resolve().parent.parent != root:
        raise RuntimeError(f"nanochat is already imported from {loaded.__file__}, not from {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import nanochat.common as common
    import nanochat.gpt as gpt
    import nanochat.optim as optim
    return types.SimpleNamespace(root=root, optim=optim, gpt=gpt, common=common)


def patched_source(source: str) -> str:
    """nanochat's `optim.py` with `PATCHES` applied. Raises when an anchor is not found exactly once, so a changed
    nanochat is refused by name rather than measured wrongly."""
    for kernel, anchor, added in PATCHES:
        if source.count(anchor) != 1:
            raise RuntimeError(f"nanochat's optim.py changed: the last line of {kernel} ({anchor.strip()!r}) "
                               f"was found {source.count(anchor)} times, not once")
        source = source.replace(anchor, anchor + added)
    return source


def required_change(nano: types.SimpleNamespace) -> str:
    """The change to nanochat's `optim.py` that makes the direction available, as a unified diff."""
    path = Path(nano.optim.__file__)
    stock = path.read_text()
    return "".join(difflib.unified_diff(stock.splitlines(True), patched_source(stock).splitlines(True),
                                        "a/nanochat/optim.py", "b/nanochat/optim.py"))


def _single_rank() -> None:
    dist = torch.distributed
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        raise RuntimeError("the measured MuonAdamW is checked on one rank only")


def instrumented_module(nano: types.SimpleNamespace) -> types.ModuleType:
    """A module built from a patched copy of nanochat's `optim.py`, with `MeasuredMuonAdamW`: `MuonAdamW` whose two
    compiled kernels return the direction's RMS, kept per parameter for `update_rms`. The copy's `MuonAdamW` looks
    its kernels up in the copy's globals, so wrapping them there changes nothing in the imported nanochat."""
    cached = getattr(nano, "measured", None)
    if cached is not None:
        return cached
    module = types.ModuleType("nanochat_optim_measured")
    module.__dict__["__file__"] = str(Path(nano.optim.__file__))
    sys.modules[module.__name__] = module
    code = compile(patched_source(Path(nano.optim.__file__).read_text()), "<measured nanochat/optim.py>", "exec")
    exec(code, module.__dict__)
    adamw_kernel, muon_kernel = module.adamw_step_fused, module.muon_step_fused
    module.active = None

    def adamw_step_fused(*args: Any) -> None:
        rms = adamw_kernel(*args)
        module.active._keep("adamw", [args[0]], rms.reshape(1))

    def muon_step_fused(*args: Any) -> None:
        rms = muon_kernel(*args)
        group = module.active._tensorquill_group
        module.active._keep("muon", group["params"][: rms.numel()], rms)

    module.adamw_step_fused = adamw_step_fused
    module.muon_step_fused = muon_step_fused

    class MeasuredMuonAdamW(module.MuonAdamW):
        """nanochat's `MuonAdamW`, stepping exactly as it does, that keeps each parameter's direction RMS of the
        last step: `_tensorquill_found` maps a parameter to its group kind and its 0-dimensional RMS."""

        def __init__(self, param_groups: list[dict]) -> None:
            super().__init__(param_groups)
            self._tensorquill_found: dict[torch.Tensor, tuple[str, torch.Tensor]] = {}
            self._tensorquill_group: dict | None = None

        def _keep(self, kind: str, params: list[torch.Tensor], rms: torch.Tensor) -> None:
            for param, value in zip(params, rms.detach().unbind(0)):
                self._tensorquill_found[param] = (kind, value)

        def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int) -> None:
            self._tensorquill_group = group
            super()._compute_muon(group, info, gather_list, rank)

        @torch.no_grad()
        def step(self) -> None:
            _single_rank()
            self._tensorquill_found = {}
            module.active = self
            try:
                super().step()
            finally:
                module.active = None
                self._tensorquill_group = None

    module.MeasuredMuonAdamW = MeasuredMuonAdamW
    nano.measured = module
    return module


def update_rms(optimizer: Any) -> dict[torch.Tensor, torch.Tensor]:
    """The `update_rms` of each parameter the last step of `optimizer` moved: a detached 0-dimensional tensor on the
    parameter's device, with no host read. Only a `MeasuredMuonAdamW` can be read: the stock optimizer keeps no
    direction, and the parameter's change is not the direction (cautious decay, storage rounding)."""
    found = getattr(optimizer, "_tensorquill_found", None)
    if found is None:
        raise TypeError(f"{type(optimizer).__name__} keeps no direction: build it from instrumented_module()")
    return {param: value for param, (_, value) in found.items()}


def update_kinds(optimizer: Any) -> dict[torch.Tensor, str]:
    """Which branch, `adamw` or `muon`, moved each parameter in the last step."""
    return {param: kind for param, (kind, _) in optimizer._tensorquill_found.items()}


def _lerp(start: torch.Tensor, end: torch.Tensor, weight: float) -> torch.Tensor:
    return start + (end - start) * weight


def reference_adamw(param: torch.Tensor, grad: torch.Tensor, state: dict, group: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """nanochat's AdamW step in float64 for one parameter: the learning-rate-scaled direction (before the decoupled
    decay and storage rounding) and the parameter after the step."""
    f64 = torch.float64
    p, g = param.detach().to(f64), grad.detach().to(f64)
    first = state["exp_avg"].to(f64) if state else torch.zeros_like(p)
    second = state["exp_avg_sq"].to(f64) if state else torch.zeros_like(p)
    step = (state["step"] if state else 0) + 1
    beta1, beta2 = group["betas"]
    lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
    first, second = _lerp(first, g, 1 - beta1), _lerp(second, g * g, 1 - beta2)
    direction = lr / (1 - beta1 ** step) * first / ((second / (1 - beta2 ** step)).sqrt() + eps)
    return direction, p * (1 - lr * wd) - direction


def reference_muon(params: list[torch.Tensor], state: dict, group: dict, coefficients: list) -> tuple[torch.Tensor, torch.Tensor]:
    """nanochat's Muon step in float64 for one stack of same-shape matrices, each reduced on its own: the
    learning-rate-scaled direction of each (before cautious decay) and the stack after the step."""
    f64 = torch.float64
    stack = torch.stack([p.detach() for p in params]).to(f64)
    grads = torch.stack([p.grad.detach() for p in params]).to(f64)
    rows, cols = stack.shape[-2:]
    momentum, beta2 = group["momentum"], group["beta2"]
    buffer = state["momentum_buffer"].to(f64) if "momentum_buffer" in state else torch.zeros_like(stack)
    shape = (len(params), rows, 1) if rows >= cols else (len(params), 1, cols)
    variance = state["second_momentum_buffer"].to(f64) if "second_momentum_buffer" in state else stack.new_zeros(shape)
    reduce = -1 if rows >= cols else -2
    buffer = _lerp(buffer, grads, 1 - momentum)
    x = _lerp(grads, buffer, momentum)
    frob = (-2, -1)
    target = x.norm(dim=frob, keepdim=True) / rows ** 0.5
    x = x * (target / x.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    x = x / (x.norm(dim=frob, keepdim=True) * 1.01 + 1e-6)
    for a, b, c in coefficients[: group["ns_steps"]]:
        if rows > cols:
            gram = x.mT @ x
            x = a * x + x @ (b * gram + c * gram @ gram)
        else:
            gram = x @ x.mT
            x = a * x + (b * gram + c * gram @ gram) @ x
    x = x * (min(rows, cols) ** 0.5 / x.norm(dim=frob, keepdim=True).clamp_min(1e-6))
    mean = x.square().mean(dim=reduce, keepdim=True)
    size = x.size(reduce)
    norm = (mean.sum(dim=frob, keepdim=True) * size).sqrt()
    variance = _lerp(variance, mean, 1 - beta2)
    scale = variance.clamp_min(1e-10).rsqrt()
    scaled = ((mean * size) * scale.square()).sum(dim=frob, keepdim=True).sqrt()
    x = x * (scale * (norm / scaled.clamp_min(1e-10)))
    lr = group["lr"] * max(1.0, rows / cols) ** 0.5
    direction = lr * x
    mask = (x * stack) >= 0
    return direction, stack - (direction + lr * group["weight_decay"] * stack * mask)


def reference_step(optimizer: Any, coefficients: list) -> dict[torch.Tensor, dict[str, Any]]:
    """The float64 reference of the step `optimizer` is about to take, from its state and gradients now: for each
    parameter its kind, its direction RMS and its value after the step."""
    out: dict[torch.Tensor, dict[str, Any]] = {}
    for group in optimizer.param_groups:
        params = group["params"]
        if group["kind"] == "adamw":
            for p in params:
                direction, after = reference_adamw(p, p.grad, optimizer.state.get(p, {}), group)
                out[p] = dict(kind="adamw", rms=direction.square().mean().sqrt(), after=after, direction=direction)
        else:
            direction, after = reference_muon(params, optimizer.state.get(params[0], {}), group, coefficients)
            rms = direction.square().mean(dim=(-2, -1)).sqrt()
            for k, p in enumerate(params):
                out[p] = dict(kind="muon", rms=rms[k], after=after[k], direction=direction[k])
    return out


def tiny_model(nano: types.SimpleNamespace, seed: int = 0, device: str = "cpu") -> torch.nn.Module:
    """A two-layer nanochat GPT (width 128 in two heads of 64, vocabulary 64), built as `base_train.py` builds one."""
    config = nano.gpt.GPTConfig(sequence_len=SEQ, vocab_size=VOCAB, n_layer=2, n_head=2, n_kv_head=2, n_embd=WIDTH,
                                window_pattern="L")
    with torch.device("meta"):
        model = nano.gpt.GPT(config)
    model.to_empty(device=device)
    torch.manual_seed(seed)
    model.init_weights()
    return model


def make_optimizer(nano: types.SimpleNamespace, model: torch.nn.Module, measured: bool = False) -> Any:
    """`model.setup_optimizer` with the Muon weight decay of `base_train.py`, or the measured copy over the same
    groups."""
    optimizer = model.setup_optimizer(weight_decay=MUON_WEIGHT_DECAY)
    if not measured:
        return optimizer
    return instrumented_module(nano).MeasuredMuonAdamW([dict(group) for group in optimizer.param_groups])


def batches(steps: int, seed: int = 1, device: str = "cpu") -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        tokens = torch.randint(0, VOCAB, (BATCH, SEQ + 1), generator=generator).to(device)
        out.append((tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()))
    return out


def schedule(step: int, steps: int) -> float:
    """nanochat's shape of schedule: constant, then a linear warmdown over the last third to a tenth."""
    start = steps - steps // 3
    return 1.0 if step < start else 1.0 - 0.9 * (step - start + 1) / (steps - start)


def train(model: torch.nn.Module, optimizer: Any, steps: int, *, runner: Any = None, lr_spike: tuple[int, float] | None = None,
          grad_spike: tuple[int, float] | None = None, measure: bool = False) -> dict[str, Any]:
    """Train `steps` steps on fixed batches with nanochat's learning-rate pattern (`initial_lr` times the schedule).
    `lr_spike` multiplies every group's rate by a factor at one step; `grad_spike` multiplies the loss. Returns the
    learning rates set, each parameter's gradient norm before each step and, with `measure`, the measured series
    (tensors, read to the host after the run)."""
    runner = model if runner is None else runner
    names = {p: name for name, p in model.named_parameters()}
    rates, norms, series = [], [], []
    for step, (x, y) in enumerate(batches(steps, device=next(model.parameters()).device.type)):
        factor = lr_spike[1] if lr_spike and lr_spike[0] == step else 1.0
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * schedule(step, steps) * factor
        rates.append([group["lr"] for group in optimizer.param_groups])
        loss = runner(x, y)
        if grad_spike and grad_spike[0] == step:
            loss = loss * grad_spike[1]
        loss.backward()
        norms.append({names[p]: torch.linalg.vector_norm(p.grad.detach().float()) for p in names if p.grad is not None})
        optimizer.step()
        if measure:
            series.append({names[p]: value for p, value in update_rms(optimizer).items()})
        model.zero_grad(set_to_none=True)
    return dict(rates=rates, norms=[{k: float(v) for k, v in row.items()} for row in norms],
                series=[{k: float(v) for k, v in row.items()} for row in series])


def snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def compare_reference(nano: types.SimpleNamespace, steps: int = 6, device: str = "cpu") -> dict[str, Any]:
    """Step the measured optimizer on the tiny model and compare, at every step, each parameter's measured RMS with the
    float64 reference, and each parameter after the step with the reference's. The worst relative errors, by kind.

    The parameters after the step are compared away from the cautious mask's edge: where the reference direction is
    under 1e-5 of the matrix's largest, float32 and float64 can give it opposite signs, so the decay is applied in
    one and not the other (seen on dead ReLU-squared rows of `c_fc`). Those elements are counted in `edge`; the
    measured RMS is compared over every element."""
    module = instrumented_module(nano)
    model = tiny_model(nano, device=device)
    optimizer = make_optimizer(nano, model, measured=True)
    names = {p: name for name, p in model.named_parameters()}
    worst: dict[str, dict[str, float]] = {}
    rows = []
    edge = 0
    for step, (x, y) in enumerate(batches(steps, device=device)):
        model(x, y).backward()
        expected = reference_step(optimizer, module.polar_express_coeffs)
        before = {p: p.detach().double() for p in expected}
        optimizer.step()
        measured, kinds = update_rms(optimizer), update_kinds(optimizer)
        for p, ref in expected.items():
            got = float(measured[p])
            want = float(ref["rms"])
            error = abs(got - want) / want if want else abs(got)
            size = ref["direction"].abs()
            away = size > 1e-5 * size.max() if ref["kind"] == "muon" and size.max() > 0 else torch.ones_like(size, dtype=torch.bool)
            edge += int((~away).sum())
            moved = (p.detach().double() - ref["after"])[away].abs().max().item() if away.any() else 0.0
            change = (before[p] - ref["after"]).abs().max().item()
            entry = worst.setdefault(ref["kind"], dict(rms=0.0, after=0.0))
            entry["rms"] = max(entry["rms"], error)
            entry["after"] = max(entry["after"], moved / change if change else moved)
            if kinds[p] != ref["kind"]:
                raise AssertionError(f"{names[p]} measured as {kinds[p]}, stepped as {ref['kind']}")
            rows.append(dict(step=step, name=names[p], kind=ref["kind"], measured=got, reference=want))
        model.zero_grad(set_to_none=True)
    return dict(worst=worst, rows=rows, parameters=len(names), edge=edge,
                elements=steps * sum(p.numel() for p in model.parameters()))


def stock_and_measured_agree(nano: types.SimpleNamespace, steps: int = 6, device: str = "cpu") -> dict[str, Any]:
    """Train the tiny model with the stock and with the measured optimizer; the parameters that differ after it."""
    finals = []
    for measured in (False, True):
        model = tiny_model(nano, device=device)
        train(model, make_optimizer(nano, model, measured=measured), steps)
        finals.append(snapshot(model))
    stock, measured = finals
    return dict(differ=sorted(n for n in stock if not torch.equal(stock[n], measured[n])), parameters=len(stock))


def seeded_spike(nano: types.SimpleNamespace, steps: int = 16, at: int = 10, factor: float = 30.0,
                 grad_factor: float = 1000.0, device: str = "cpu") -> dict[str, Any]:
    """The measured series of a healthy run, of the same run with every rate times `factor` at step `at`, and of
    the same run with the loss times `grad_factor` at `at`. Per parameter, the ratio of each spiked series to the
    healthy one at `at`, and whether the series agree bit for bit before it."""
    runs = {}
    for name, kwargs in (("healthy", {}), ("lr", dict(lr_spike=(at, factor))), ("grad", dict(grad_spike=(at, grad_factor)))):
        model = tiny_model(nano, device=device)
        optimizer = make_optimizer(nano, model, measured=True)
        runs[name] = dict(run=train(model, optimizer, steps, measure=True, **kwargs),
                          kinds={n: update_kinds(optimizer)[p] for n, p in model.named_parameters()})
    healthy = runs["healthy"]["run"]["series"]
    kinds = runs["healthy"]["kinds"]
    out: dict[str, Any] = dict(at=at, factor=factor, grad_factor=grad_factor, kinds=kinds, healthy=healthy)
    for name in ("lr", "grad"):
        series = runs[name]["run"]["series"]
        out[name] = dict(
            same_before=all(series[s] == healthy[s] for s in range(at)),
            ratio={n: series[at][n] / healthy[at][n] for n in healthy[at] if healthy[at][n] > 0},
            series=series,
        )
    return out


def capture_parity(nano: types.SimpleNamespace, steps: int = 6, device: str = "cpu") -> dict[str, Any]:
    """The tiny model trained with the stock optimizer with TensorQuill off and on (`updates=True`, every step).
    Returns what differs and what the records hold."""
    import tensorquill
    out: dict[str, Any] = {}
    finals, runs = [], []
    for on in (False, True):
        model = tiny_model(nano, device=device)
        optimizer = make_optimizer(nano, model)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, sink=sink, run_id="nanochat-parity", every=1, updates=True,
                                   heartbeat_seconds=None, stack_seconds=None) if on else None
        try:
            runs.append(train(model, optimizer, steps))
        finally:
            if session is not None:
                session.close()
        finals.append(snapshot(model))
        if on:
            out["records"] = sink.records
    off, on_ = finals
    out["params_differ"] = sorted(n for n in off if not torch.equal(off[n], on_[n]))
    out["grads_differ"] = [s for s in range(steps) if runs[0]["norms"][s] != runs[1]["norms"][s]]
    out["rates"] = runs[1]["rates"]
    out["norms"] = runs[1]["norms"]
    return out


def compilation(nano: types.SimpleNamespace, capture: bool, steps: int = 6, backend: str = "inductor",
                device: str = "cpu") -> dict[str, Any]:
    """One arm of the compilation check, meant for a fresh process: the tiny model compiled as `base_train.py`
    compiles it (`dynamic=False`), TensorQuill's hooks registered first when `capture`, and Dynamo's counts after
    `steps` steps: graph breaks by reason, frames compiled, and the code objects compiled more than once with how
    many times (nanochat's own kernels compile once for each parameter shape, with or without capture)."""
    import tensorquill
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    model = tiny_model(nano, device=device)
    optimizer = make_optimizer(nano, model)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, run_id="nanochat-compile", every=1, updates=True,
                               heartbeat_seconds=None, stack_seconds=None) if capture else None
    compiled = torch.compile(model, dynamic=False, backend=backend)
    try:
        run = train(model, optimizer, steps, runner=compiled)
    finally:
        if session is not None:
            session.close()
    counters = torch._dynamo.utils.counters
    frames = Counter()
    for metric in torch._dynamo.utils.get_compilation_metrics():
        frames[(getattr(metric, "co_name", None), getattr(metric, "co_filename", None))] += 1
    return dict(
        capture=capture, backend=backend, steps=[r["step"] for r in sink.records] if capture else None,
        graph_breaks=dict(counters["graph_break"]), frames_ok=counters["frames"]["ok"],
        unique_graphs=counters["stats"]["unique_graphs"],
        compiled_more_than_once={f"{name}": count for (name, _), count in sorted(frames.items(), key=str) if count > 1},
        frames_compiled=sum(frames.values()), loss_steps=len(run["rates"]),
        layers_recorded=bool(sink.records and sink.records[-1].get("layers")) if capture else None,
    )


def _time_steps(model: torch.nn.Module, optimizer: Any, data: list, before: Any = None) -> list[float]:
    times = []
    for x, y in data:
        start = time.perf_counter()
        held = before(model) if before else None
        model(x, y).backward()
        optimizer.step()
        if held is not None:
            for name, p in model.named_parameters():
                (p.detach() - held[name]).float().square().mean().sqrt()
        model.zero_grad(set_to_none=True)
        times.append(time.perf_counter() - start)
    return times


def timing(nano: types.SimpleNamespace, rounds: int = 7, steps: int = 10, device: str = "cpu") -> dict[str, Any]:
    """Median step time of four arms, interleaved round by round after a warm-up that compiles every kernel: the stock
    optimizer, the stock optimizer with TensorQuill on (`updates=True`, every step), the measured optimizer, and the
    stock optimizer with a post-step reader that copies every parameter before the step and takes the RMS of the
    change after it. CPU figures say nothing about a GPU."""
    import tensorquill
    arms: dict[str, tuple] = {}
    sessions = []
    for arm in ("stock", "capture", "measured", "post_step_copy"):
        model = tiny_model(nano, device=device)
        optimizer = make_optimizer(nano, model, measured=arm == "measured")
        if arm == "capture":
            sessions.append(tensorquill.init(model, sink=tensorquill.MemorySink(), run_id="nanochat-timing", every=1,
                                             updates=True, heartbeat_seconds=None, stack_seconds=None))
        arms[arm] = (model, optimizer, snapshot if arm == "post_step_copy" else None)
    data = batches(steps, device=device)
    for model, optimizer, before in arms.values():
        _time_steps(model, optimizer, data[:3], before)
    times: dict[str, list[float]] = {arm: [] for arm in arms}
    try:
        for _ in range(rounds):
            for arm, (model, optimizer, before) in arms.items():
                times[arm] += _time_steps(model, optimizer, data, before)
    finally:
        for session in sessions:
            session.close()
    median = {arm: statistics.median(t) for arm, t in times.items()}
    return dict(device=device, steps_timed=rounds * steps, median_seconds=median,
                relative_to_stock={arm: median[arm] / median["stock"] for arm in median},
                torch=torch.__version__, threads=torch.get_num_threads())


def stack_mapping(nano: types.SimpleNamespace, device: str = "cpu") -> dict[str, Any]:
    """One step of the measured optimizer on loose parameters, as nanochat's own optimizer tests group them: two AdamW
    groups (48 and 1024 by 4) and two Muon stacks (three 32 by 64, two 64 by 32), Muon weight decay 0.28. In the
    wide stack the first matrix's gradient is all zeros and the second's holds a NaN. Returns, per parameter, its
    group kind, measured RMS and float64 reference, and the RMS one reduction over the whole stack would give."""
    module = instrumented_module(nano)
    generator = torch.Generator().manual_seed(1337)
    shapes = [(48,), (1024, 4)] + [(32, 64)] * 3 + [(64, 32)] * 2
    params = [torch.nn.Parameter((torch.randn(s, generator=generator) * 0.05).to(device)) for s in shapes]
    groups = [
        dict(kind="adamw", params=params[0:1], lr=0.02, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.01),
        dict(kind="adamw", params=params[1:2], lr=0.02, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.0),
        dict(kind="muon", params=params[2:5], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=MUON_WEIGHT_DECAY),
        dict(kind="muon", params=params[5:7], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=MUON_WEIGHT_DECAY),
    ]
    for p in params:
        p.grad = (torch.randn(p.shape, generator=generator) * 0.01).to(device)
    params[2].grad.zero_()
    params[3].grad[0, 0] = float("nan")
    optimizer = module.MeasuredMuonAdamW(groups)
    expected = reference_step(optimizer, module.polar_express_coeffs)
    optimizer.step()
    measured, kinds = update_rms(optimizer), update_kinds(optimizer)
    wide = torch.stack([p.detach() for p in params[2:5]])
    return dict(
        names=[f"{k}:{tuple(p.shape)}#{i}" for i, (k, p) in enumerate(zip(["adamw"] * 2 + ["muon"] * 5, params))],
        kinds=[kinds.get(p) for p in params],
        measured=[float(measured[p]) if p in measured else None for p in params],
        reference=[float(expected[p]["rms"]) for p in params],
        devices=[str(measured[p].device) for p in params],
        dims=[measured[p].dim() for p in params],
        whole_stack_finite=bool(torch.isfinite(wide.square().mean()).item()),
        level=[muon_level(*p.shape, 0.02) if p.dim() == 2 and i >= 2 else None for i, p in enumerate(params)],
    )


def storage_rounding(nano: types.SimpleNamespace, lr: float = 0.2, steps: int = 3, device: str = "cpu") -> dict[str, Any]:
    """An AdamW group over a bfloat16 parameter, as nanochat stores its embeddings when it computes in bfloat16 (on CPU
    it computes in float32, so the tiny model never rounds). Per step: the measured RMS, the float64 reference and the
    RMS of the stored change after the decoupled decay is taken out, which is what a reader after the step sees."""
    module = instrumented_module(nano)
    generator = torch.Generator().manual_seed(5)
    param = torch.nn.Parameter((torch.randn(64, 32, generator=generator) * 0.8).to(device=device, dtype=torch.bfloat16))
    twin = torch.nn.Parameter(param.detach().clone())
    group = dict(kind="adamw", params=[param], lr=lr, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001)
    optimizer = module.MeasuredMuonAdamW([group])
    stock = nano.optim.MuonAdamW([dict(group, params=[twin])])
    rows = []
    for _ in range(steps):
        param.grad = torch.randn(64, 32, generator=generator).to(device=device, dtype=torch.bfloat16)
        twin.grad = param.grad.clone()
        stock.step()
        expected = reference_step(optimizer, module.polar_express_coeffs)[param]
        before = param.detach().double()
        optimizer.step()
        stored = before * (1 - group["lr"] * group["weight_decay"]) - param.detach().double()
        rows.append(dict(measured=float(update_rms(optimizer)[param]), reference=float(expected["rms"]),
                         stored_change=float(stored.square().mean().sqrt())))
    return dict(dtype=str(param.dtype), lr=lr, rows=rows, same_as_stock=torch.equal(param.detach(), twin.detach()))


def rank_steps(nano: types.SimpleNamespace, shape: tuple[int, int], steps: int = 1, lr: float = 0.01,
               device: str = "cpu") -> dict[str, Any]:
    """Two fresh stock `MuonAdamW`, each with one Muon group over a zero float32 matrix of `shape` (momentum 0.95, five
    steps of Polar Express, beta2 0.9, no decay), one given a dense gradient and one a rank-one gradient of the same norm
    on each of `steps` steps (`torch.manual_seed(3)`, `torch.randn`, and every element equal, scaled to that norm: the
    construction `torch_muon.rank_gradients` makes). Per optimizer and step the RMS of the parameter's change, which is
    the direction at a decay of 0 for a float32 parameter."""
    torch.manual_seed(3)
    dense = torch.randn(*shape)
    gradients = dict(dense=dense, rank_one=torch.ones_like(dense) * dense.norm() / math.sqrt(dense.numel()))
    out: dict[str, Any] = {"shape": list(shape), "lr": lr}
    for name, grad in gradients.items():
        param = torch.nn.Parameter(torch.zeros(shape, device=device))
        optimizer = nano.optim.MuonAdamW([dict(kind="muon", params=[param], lr=lr, momentum=0.95, ns_steps=5, beta2=0.9,
                                               weight_decay=0.0)])
        change = []
        for _ in range(steps):
            before = param.detach().clone()
            param.grad = grad.to(device).clone()
            optimizer.step()
            change.append(float((param.detach() - before).square().mean().sqrt()))
        out[name] = dict(change=change, norm=float(grad.norm()))
    return out


def muon_level(rows: int, cols: int, lr: float) -> float:
    """The RMS nanochat's Muon direction of a nonzero gradient comes to, whatever the gradient's rank: its step sets the
    Frobenius norm to `sqrt(min(rows, cols))` and the variance reduction keeps it, so the RMS is the adjusted rate over
    `sqrt(max(rows, cols))`. `torch.optim.Muon` sets no such norm."""
    return lr * max(1.0, rows / cols) ** 0.5 * math.sqrt(min(rows, cols) / (rows * cols))


def report(nano: types.SimpleNamespace, device: str = "cpu") -> dict[str, Any]:
    reference = compare_reference(nano, device=device)
    spike = seeded_spike(nano, device=device)
    parity = capture_parity(nano, device=device)
    records = parity.pop("records")
    model = tiny_model(nano, device=device)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    groups = [group["kind"] for group in make_optimizer(nano, model).param_groups]
    muon_names = [n for n, kind in spike["kinds"].items() if kind == "muon"]
    pinned = 0.0
    for step, row in enumerate(spike["healthy"]):
        rate = 0.02 * schedule(step, len(spike["healthy"]))
        for name in muon_names:
            if row[name] > 0:
                pinned = max(pinned, abs(row[name] / muon_level(*shapes[name], rate) - 1))
    return dict(
        nanochat=str(nano.root), compute_dtype=str(nano.common.COMPUTE_DTYPE), device=device, torch=torch.__version__,
        reference_worst=reference["worst"], stock_and_measured=stock_and_measured_agree(nano, device=device),
        lr_spike_ratio=spike["lr"]["ratio"], grad_spike_ratio=spike["grad"]["ratio"],
        spike_same_before=[spike["lr"]["same_before"], spike["grad"]["same_before"]],
        muon_pinned_max_deviation=pinned, group_kinds=groups,
        stack_mapping=stack_mapping(nano, device=device),
        storage_rounding=[storage_rounding(nano, lr=lr, device=device) for lr in (0.2, 0.01)],
        capture=dict(params_differ=parity["params_differ"], grads_differ=parity["grads_differ"],
                     steps=[r["step"] for r in records], update_not_read=records[0].get("update_not_read"),
                     update_rms_recorded=any("update_rms" in r for r in records),
                     lr_recorded=[r.get("lr") for r in records], lr_set=parity["rates"]),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["diff", "report", "compile", "timing"])
    parser.add_argument("--nanochat", default=None, help="the nanochat clone (default: NANOCHAT_PATH, or beside the project)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", choices=["off", "on"], default="off")
    parser.add_argument("--backend", default="inductor")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args(argv)
    root = find_nanochat(args.nanochat)
    if root is None:
        print(f"no nanochat clone found (given {args.nanochat!r}; set --nanochat or NANOCHAT_PATH)", file=sys.stderr)
        return 2
    nano = load(root)
    if args.command == "diff":
        sys.stdout.write(required_change(nano))
        return 0
    if args.command == "report":
        result = report(nano, device=args.device)
    elif args.command == "compile":
        result = compilation(nano, args.capture == "on", steps=args.steps or 6, backend=args.backend, device=args.device)
    else:
        result = timing(nano, rounds=args.rounds, steps=args.steps or 10, device=args.device)
    print(json.dumps(_plain(result), default=str, allow_nan=False))
    return 0


def _plain(value: Any) -> Any:
    """`value` with every float that is not finite written as its name (`"nan"`, `"inf"`), so the output is JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def run_arm(capture: bool, backend: str, steps: int = 6, nanochat: str | None = None, env: dict | None = None,
            device: str = "cpu") -> dict[str, Any]:
    """`compilation` in a fresh interpreter (Dynamo's caches and the kernels' compiled code are per process)."""
    command = [sys.executable, str(Path(__file__)), "compile", "--capture", "on" if capture else "off",
               "--backend", backend, "--steps", str(steps), "--device", device]
    if nanochat:
        command += ["--nanochat", str(nanochat)]
    done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=1200)
    if done.returncode != 0:
        raise RuntimeError(f"compile arm failed ({done.returncode}): {done.stderr[-4000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    sys.exit(main())
