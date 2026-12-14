"""`update_rms` for PyTorch's own `torch.optim.Muon` (tested apart from nanochat), on one rank.

`torch.optim.Muon` applies, for each 2-D parameter, the decoupled decay `p *= 1 - lr * weight_decay` and then
`p -= adjusted_lr * O`, where `O` is the Newton-Schulz orthogonalization of the Nesterov momentum, computed in
bfloat16 by `torch.optim._muon._zeropower_via_newtonschulz`, and `adjusted_lr` is `lr` times the factor
`_adjust_lr` gives for the shape. `update_rms` is the RMS of `adjusted_lr * O` in float32, the value added to
the parameter, without the decay. The optimizer returns nothing and keeps only the momentum buffer, so `O` is gone
after the step: the parameter's change equals the direction only at a weight decay of 0 (PyTorch's default is 0.1),
and recomputing `O` would be a second orthogonalization.

`attach(optimizer)` keeps `O` without a second one: an instance pre-hook puts a wrapper in place of the module's
`_zeropower_via_newtonschulz` (which `_single_tensor_muon` looks up at call time), the wrapper keeps each result as
it is returned, and the post-hook puts the original back and maps the results to the parameters, in the order the
step visits them (each group's parameters that have a gradient). The step itself is untouched. This reads a private
module of PyTorch; a version that renames it is refused by `attach`. `update_rms(optimizer)` then gives one
detached 0-dimensional tensor per parameter on its device, with no host read.

`torch.optim.Muon` is not in PyTorch 2.6, the declared floor; `has_muon()` says whether this PyTorch has it.

    python experiments/optimizer_updates/torch_muon.py      one JSON object: reference, parity, spike, capture (CPU)

Results, run on the CPU only (Dec 14, 2026, PyTorch 2.15.0, three bias-free layers: 32 by 16, 32 by 32, 4 by 32,
weight decay 0.1): the kept direction's RMS equalled the RMS of the parameter's change with the decay taken out
within 3.3e-7, and the float64 reference within 5.3%; PyTorch's own bfloat16 orthogonalization run again on the
same input gave the measured value exactly, so the 5.3% is bfloat16's, not the measurement's; keeping it left training
bit-identical; a seeded learning-rate spike of 30 times showed as 30 times, and a seeded gradient spike (loss times
1000) did not raise any parameter's RMS (0.56 to 1.0 times): the orthogonalization divides by the norm, so the
gradient's size does not set the update's size, but its singular values do, and the update still moved; with
TensorQuill on and off the parameters and gradients were the same and `update_not_read` was
`{"Muon": "Muon is not Adam or AdamW: ..."}`. Not run on a GPU or on more than one rank.

The size is not fixed by the rate and the matrix's shape. `rank_gradients` makes two gradients of one norm, dense and
rank-one, and `rank_steps` and `rank_switch` step `torch.optim.Muon` on them at one rate: rank-one over dense was
0.248 for 8 by 32 (0.00042969 against 0.00173220 at a rate of 0.01, as the repository's owner measured), 0.143 for 32 by
32, 0.0995 for 64 by 64 and 0.265 for 32 by 8, the same over six steps of momentum (CPU, Dec 14, 2026, PyTorch 2.15.0).
`test_torch_muon_rank.py` holds these and what TensorQuill records and judges for a switch of rank mid-run, with this
module's `update_rms` given as the optimizer's update reader.
"""
from __future__ import annotations

import json
import math
import sys
from typing import Any

import torch
from torch import nn

FOUND = "_tensorquill_found"


def has_muon() -> bool:
    return hasattr(torch.optim, "Muon")


def _module() -> Any:
    from torch.optim import _muon
    if not callable(getattr(_muon, "_zeropower_via_newtonschulz", None)) or not callable(getattr(_muon, "_adjust_lr", None)):
        raise RuntimeError("this PyTorch's torch.optim._muon has no _zeropower_via_newtonschulz or _adjust_lr")
    return _muon


def attach(optimizer: Any) -> tuple[Any, Any]:
    """Keep each parameter's direction RMS of `optimizer`'s steps (see the module's docstring). Returns the two hook
    handles; removing them stops it."""
    if type(optimizer) is not torch.optim.Muon:
        raise TypeError(f"attach reads torch.optim.Muon itself, not {type(optimizer).__name__}")
    muon = _module()
    original = muon._zeropower_via_newtonschulz
    held: list[torch.Tensor] = []

    def kept(grad: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        out = original(grad, *args, **kwargs)
        held.append(out)
        return out

    def before(opt: Any, args: Any, kwargs: Any) -> None:
        held.clear()
        muon._zeropower_via_newtonschulz = kept

    def after(opt: Any, args: Any, kwargs: Any) -> None:
        muon._zeropower_via_newtonschulz = original
        visited = [(group, p) for group in opt.param_groups for p in group["params"] if p.grad is not None]
        if len(visited) != len(held):
            setattr(opt, FOUND, {})
            raise RuntimeError(f"{len(held)} orthogonalizations for {len(visited)} parameters with a gradient")
        found = {}
        for (group, p), ortho in zip(visited, held):
            rate = muon._adjust_lr(float(group["lr"]), group["adjust_lr_fn"], p.shape)
            found[p] = (ortho.float() * rate).square().mean().sqrt().detach()
        setattr(opt, FOUND, found)
        held.clear()

    setattr(optimizer, FOUND, {})
    return optimizer.register_step_pre_hook(before), optimizer.register_step_post_hook(after)


def update_rms(optimizer: Any) -> dict[torch.Tensor, torch.Tensor]:
    """Each parameter's `update_rms` of the last step, for an optimizer given to `attach`."""
    found = getattr(optimizer, FOUND, None)
    if found is None:
        raise TypeError("this optimizer keeps no direction: call attach(optimizer) before stepping")
    return dict(found)


def reference(optimizer: Any) -> dict[torch.Tensor, dict[str, torch.Tensor]]:
    """The step `optimizer` is about to take, in float64 from its state and gradients now (Newton-Schulz in float64,
    where PyTorch runs it in bfloat16): per parameter the direction RMS and the value after the step. `same_precision`
    is the RMS from PyTorch's own bfloat16 Newton-Schulz run again on the same input, which tells the error of
    bfloat16 apart from an error of the measurement (a second orthogonalization, made only for this check). That input
    is built as the step builds it, by the same two float32 `lerp` calls on a copy of the momentum buffer, so it is
    the step's input to the bit. Built in float64 and cast back, as it was until Dec 14, 2026, it differed from the
    step's in about 70% of the float32 elements (5,917 of 8,320 over five steps in an x86-64 Linux container, 6,027 on
    an Apple M-series CPU, PyTorch 2.15.0), and in one element of the 8,320 after the cast to bfloat16 on each. On
    the Apple CPU that element left all 15 results equal; in the container it moved one result by 0.1%, and on a
    Linux x86-64 CI runner the check read 0.00454509 against the 0.00456383 measured (0.4%) for one parameter."""
    muon = _module()
    out = {}
    for group in optimizer.param_groups:
        a, b, c = group["ns_coefficients"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad.detach().double()
            state = optimizer.state.get(p, {})
            buf = state["momentum_buffer"].double() if "momentum_buffer" in state else torch.zeros_like(g)
            buf = buf + (g - buf) * (1 - group["momentum"])
            x = g + (buf - g) * group["momentum"] if group["nesterov"] else buf
            tall = x.size(0) > x.size(1)
            x = x.T if tall else x
            x = x / x.norm().clamp(min=group["eps"])
            for _ in range(group["ns_steps"]):
                gram = x @ x.T
                x = a * x + (b * gram + c * gram @ gram) @ x
            x = x.T if tall else x
            rate = muon._adjust_lr(float(group["lr"]), group["adjust_lr_fn"], p.shape)
            direction = rate * x
            after = p.detach().double() * (1 - float(group["lr"]) * group["weight_decay"]) - direction
            own = state["momentum_buffer"].clone() if "momentum_buffer" in state else torch.zeros_like(p.grad)
            own.lerp_(p.grad, 1 - group["momentum"])
            update = p.grad.lerp(own, group["momentum"]) if group["nesterov"] else own
            same = muon._zeropower_via_newtonschulz(update, group["ns_coefficients"], group["ns_steps"], group["eps"])
            out[p] = dict(rms=direction.square().mean().sqrt(), after=after,
                          same_precision=(same.float() * rate).square().mean().sqrt())
    return out


def tiny_model(seed: int = 0, device: str = "cpu") -> nn.Module:
    """Three bias-free linear layers (16 to 32, 32 to 32, 32 to 4): tall, square and wide matrices, all 2-D."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(16, 32, bias=False), nn.ReLU(), nn.Linear(32, 32, bias=False), nn.ReLU(),
                         nn.Linear(32, 4, bias=False)).to(device)


def data(steps: int, seed: int = 1, device: str = "cpu") -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    return [(torch.randn(8, 16, generator=generator).to(device), torch.randn(8, 4, generator=generator).to(device))
            for _ in range(steps)]


def train(model: nn.Module, optimizer: Any, steps: int, *, lr_spike: tuple[int, float] | None = None,
          grad_spike: tuple[int, float] | None = None, measure: bool = False) -> dict[str, Any]:
    """Train on fixed data; `lr_spike` multiplies the rate at one step, `grad_spike` the loss. Returns the rates set,
    the gradient norms before each step and, with `measure`, the measured series read after the run."""
    names = {p: n for n, p in model.named_parameters()}
    base = [group["lr"] for group in optimizer.param_groups]
    rates, norms, series = [], [], []
    for step, (x, y) in enumerate(data(steps, device=next(model.parameters()).device.type)):
        factor = lr_spike[1] if lr_spike and lr_spike[0] == step else 1.0
        for group, rate in zip(optimizer.param_groups, base):
            group["lr"] = rate * factor
        rates.append([group["lr"] for group in optimizer.param_groups])
        loss = (model(x) - y).square().mean()
        if grad_spike and grad_spike[0] == step:
            loss = loss * grad_spike[1]
        loss.backward()
        norms.append({names[p]: torch.linalg.vector_norm(p.grad.detach()) for p in names})
        optimizer.step()
        if measure:
            series.append({names[p]: v for p, v in update_rms(optimizer).items()})
        optimizer.zero_grad(set_to_none=True)
    for group, rate in zip(optimizer.param_groups, base):
        group["lr"] = rate
    return dict(rates=rates, norms=[{k: float(v) for k, v in r.items()} for r in norms],
                series=[{k: float(v) for k, v in r.items()} for r in series])


def make(model: nn.Module, weight_decay: float = 0.1, measured: bool = True) -> Any:
    optimizer = torch.optim.Muon(model.parameters(), lr=0.02, weight_decay=weight_decay)
    if measured:
        attach(optimizer)
    return optimizer


def compare_reference(steps: int = 5, weight_decay: float = 0.1, device: str = "cpu") -> dict[str, Any]:
    """Per step and parameter: measured RMS, float64 reference RMS, and the RMS of the parameter's change with the
    decay taken out (which equals the direction up to float32 rounding)."""
    model = tiny_model(device=device)
    optimizer = make(model, weight_decay=weight_decay)
    names = {p: n for n, p in model.named_parameters()}
    rows = []
    for step, (x, y) in enumerate(data(steps, device=device)):
        (model(x) - y).square().mean().backward()
        expected = reference(optimizer)
        before = {p: p.detach().double().clone() for p in names}
        optimizer.step()
        measured = update_rms(optimizer)
        group = optimizer.param_groups[0]
        for p, name in names.items():
            change = before[p] * (1 - group["lr"] * group["weight_decay"]) - p.detach().double()
            rows.append(dict(step=step, name=name, measured=float(measured[p]), reference=float(expected[p]["rms"]),
                             same_precision=float(expected[p]["same_precision"]),
                             change=float(change.square().mean().sqrt()), device=str(measured[p].device),
                             dim=measured[p].dim()))
        optimizer.zero_grad(set_to_none=True)
    return dict(rows=rows)


def measured_and_plain_agree(steps: int = 6, device: str = "cpu") -> list[str]:
    """Parameters that differ between a run with `attach` and one without."""
    finals = []
    for measured in (False, True):
        model = tiny_model(device=device)
        train(model, make(model, measured=measured), steps)
        finals.append({n: p.detach().clone() for n, p in model.named_parameters()})
    return sorted(n for n in finals[0] if not torch.equal(finals[0][n], finals[1][n]))


def seeded_spike(steps: int = 12, at: int = 8, factor: float = 30.0, grad_factor: float = 1000.0,
                 device: str = "cpu") -> dict[str, Any]:
    runs = {}
    for name, kwargs in (("healthy", {}), ("lr", dict(lr_spike=(at, factor))), ("grad", dict(grad_spike=(at, grad_factor)))):
        model = tiny_model(device=device)
        runs[name] = train(model, make(model), steps, measure=True, **kwargs)["series"]
    healthy = runs["healthy"]
    return dict(at=at, factor=factor, healthy=healthy, **{
        name: dict(same_before=all(runs[name][s] == healthy[s] for s in range(at)),
                   ratio={n: runs[name][at][n] / healthy[at][n] for n in healthy[at]}, series=runs[name])
        for name in ("lr", "grad")})


def capture_parity(steps: int = 6, device: str = "cpu") -> dict[str, Any]:
    """Plain `torch.optim.Muon` with TensorQuill off and on (`updates=True`, every step)."""
    import tensorquill
    finals, runs, records = [], [], []
    for on in (False, True):
        model = tiny_model(device=device)
        optimizer = make(model, measured=False)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, sink=sink, run_id="torch-muon-parity", every=1, updates=True,
                                   heartbeat_seconds=None, stack_seconds=None) if on else None
        try:
            runs.append(train(model, optimizer, steps))
        finally:
            if session is not None:
                session.close()
        finals.append({n: p.detach().clone() for n, p in model.named_parameters()})
        records = sink.records
    return dict(params_differ=sorted(n for n in finals[0] if not torch.equal(finals[0][n], finals[1][n])),
                grads_differ=[s for s in range(steps) if runs[0]["norms"][s] != runs[1]["norms"][s]],
                records=records, rates=runs[1]["rates"], norms=runs[1]["norms"])


SHAPES = ((8, 32), (32, 32), (64, 64), (32, 8))
"""The matrix shapes the rank cases are measured on: wide, square, larger square and tall."""


def rank_gradients(shape: tuple[int, int], seed: int = 3, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Two gradients of one norm for a matrix of `shape`: `dense`, seeded normal values (`torch.manual_seed(seed)`,
    `torch.randn`), and `rank_one`, every element equal, scaled to the dense one's norm, so one singular value holds
    all of it. The construction the repository's owner measured on Dec 14, 2026 (8 by 32, seed 3)."""
    torch.manual_seed(seed)
    dense = torch.randn(*shape)
    rank_one = torch.ones_like(dense) * dense.norm() / math.sqrt(dense.numel())
    return dict(dense=dense.to(device), rank_one=rank_one.to(device))


def rank_steps(shape: tuple[int, int], steps: int = 1, lr: float = 0.01, device: str = "cpu") -> dict[str, Any]:
    """Two fresh `torch.optim.Muon` (no decay, PyTorch's other defaults) on a zero float32 matrix of `shape`, one given
    the `dense` gradient and one the `rank_one` gradient of `rank_gradients` on each of `steps` steps, at one rate.
    Per optimizer and step: `kept`, the direction's RMS read by `attach`, and `change`, the RMS of the parameter's
    change (equal to it at a decay of 0)."""
    out: dict[str, Any] = {"shape": list(shape), "lr": lr}
    for name, grad in rank_gradients(shape, device=device).items():
        param = torch.nn.Parameter(torch.zeros(shape, device=device))
        optimizer = torch.optim.Muon([param], lr=lr, weight_decay=0.0)
        attach(optimizer)
        kept, change = [], []
        for _ in range(steps):
            before = param.detach().clone()
            param.grad = grad.clone()
            optimizer.step()
            kept.append(float(update_rms(optimizer)[param]))
            change.append(float((param.detach() - before).square().mean().sqrt()))
        out[name] = dict(kept=kept, change=change, norm=float(grad.norm()))
    return out


def rank_switch(shape: tuple[int, int], first: str, then: str, steps: int, switch: int, lr: float = 0.02,
                capture: bool = True, device: str = "cpu") -> dict[str, Any]:
    """A bias-free linear layer whose weight (`shape`, zero at the start) is trained by `torch.optim.Muon` (no decay)
    at one rate for `steps` steps on the gradient `first` of `rank_gradients` before step `switch` and `then` from it
    on, the loss being the weight times the gradient summed, so the gradient is that tensor exactly. With `capture`,
    TensorQuill records it (`updates=True`, the direction read by `update_rms` given as the optimizer's reader), and
    `records` and `evidence` (`build_evidence` on them) are returned. `kept` is the direction's RMS at each step,
    read by `attach` whether TensorQuill is on or off."""
    import tensorquill
    grads = rank_gradients(shape, device=device)
    model = nn.Linear(shape[1], shape[0], bias=False).to(device)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.Muon(model.parameters(), lr=lr, weight_decay=0.0)
    attach(optimizer)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, run_id="torch-muon-rank", every=4, updates=True, weights=False,
                               update_adapters={optimizer: update_rms}, heartbeat_seconds=None,
                               stack_seconds=None) if capture else None
    kept = []
    try:
        for step in range(steps):
            grad = grads[first if step < switch else then]
            optimizer.zero_grad(set_to_none=True)
            (model.weight * grad).sum().backward()
            optimizer.step()
            kept.append(float(update_rms(optimizer)[model.weight]))
    finally:
        if session is not None:
            session.close()
    out: dict[str, Any] = dict(kept=kept, norms={name: float(g.norm()) for name, g in grads.items()})
    if capture:
        out.update(records=sink.records, evidence=tensorquill.build_evidence(sink.records))
    return out


def main() -> int:
    if not has_muon():
        print(f"PyTorch {torch.__version__} has no torch.optim.Muon", file=sys.stderr)
        return 2
    parity = capture_parity()
    records = parity.pop("records")
    spike = seeded_spike()
    rows = compare_reference()["rows"]
    print(json.dumps(dict(
        torch=torch.__version__,
        reference_worst=max(abs(r["measured"] / r["reference"] - 1) for r in rows),
        same_precision_worst=max(abs(r["measured"] / r["same_precision"] - 1) for r in rows),
        change_worst=max(abs(r["measured"] / r["change"] - 1) for r in rows),
        measured_and_plain_differ=measured_and_plain_agree(),
        lr_spike_ratio=spike["lr"]["ratio"], grad_spike_ratio=spike["grad"]["ratio"],
        capture=dict(params_differ=parity["params_differ"], grads_differ=parity["grads_differ"],
                     steps=[r["step"] for r in records], update_not_read=records[0].get("update_not_read"),
                     update_rms_recorded=any("update_rms" in r for r in records)),
    )))
    return 0


if __name__ == "__main__":
    sys.exit(main())
