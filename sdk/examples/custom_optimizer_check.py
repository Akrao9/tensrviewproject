"""A custom optimizer's update size through TensorQuill's update readers (checklist item 8): its own method, an
external adapter, and a class with no reader.

The optimizer is Lion (Chen et al., 2023, "Symbolic Discovery of Optimization Algorithms"): `c = beta1 * m + (1 - beta1)
* g`, the update `lr * sign(c)` (with a decoupled decay beside it, left out of the field), then `m = beta2 * m + (1 -
beta2) * g`. Its direction is gone once the step has updated `m`, so it is read in one of two ways:

- `LionWithReader` writes each parameter's update size into a 0-d buffer of its own during the step and gives the
  buffers from `tensorquill_updates()` (the optimizer's own method, the buffer written during the step consumed after);
- `Lion`, which knows nothing of TensorQuill, is read by `SignReader`, an external `UpdateReader` given in
  `update_adapters`, that works `c` out before the step from the gradient and `m` as they are then;
- `Lion` with no reader given is the control: `update_not_read` says why, and the kind reads `unavailable`.

`check()` fails unless: training is bit for bit the same with capture off and on, for each way; each recorded
`update_rms` equals the parameter's actual change (`lr * sqrt(nonzero / n)`, decay off) to 1e-5; a healthy run of
`2 * UPDATE_WINDOW + 8` steps has no `update_spike`; the rate of the second parameter group times 30 after warm-up is an
`update_spike` at its step that names a parameter of that group first; the automatic path (the optimizer hooks) and
the manual one (`auto_step=False` and `session.record_updates(optimizer)`) record the same sizes for the method; and
the external reader, which reads before the step, is refused by name on the manual path.

    python examples/custom_optimizer_check.py            runs on the CPU (measured here, Dec 14, 2026)
    python examples/custom_optimizer_check.py --device cuda

Prints one JSON object and exits 0 when every check passed, 1 when one failed. The CUDA case is written, not run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

import torch

import tensorquill as tq
from tensorquill import evidence as ev
from tensorquill.capture_updates import UpdateReader

LR, SPIKE = 1e-3, 30.0


class Lion(torch.optim.Optimizer):
    """Lion as its paper states it, with a decoupled decay."""

    def __init__(self, params: Any, lr: float = LR, betas: tuple[float, float] = (0.9, 0.99), weight_decay: float = 0.0):
        super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})

    def _direction(self, group: dict, p: torch.Tensor) -> torch.Tensor:
        m = self.state[p].get("exp_avg")
        beta1 = group["betas"][0]
        return p.grad.mul(1 - beta1) if m is None else m.mul(beta1).add(p.grad, alpha=1 - beta1)

    @torch.no_grad()
    def step(self, closure: Any = None) -> None:
        for group in self.param_groups:
            beta2 = group["betas"][1]
            for p in group["params"]:
                if p.grad is None:
                    continue
                update = self._direction(group, p).sign_()
                self._wrote(p, update, group["lr"])
                p.mul_(1 - group["lr"] * group["weight_decay"]).add_(update, alpha=-group["lr"])
                m = self.state[p].setdefault("exp_avg", torch.zeros_like(p))
                m.mul_(beta2).add_(p.grad, alpha=1 - beta2)

    def _wrote(self, p: torch.Tensor, update: torch.Tensor, lr: float) -> None:
        pass


class LionWithReader(Lion):
    """Lion that keeps each parameter's update size of its last step in a 0-d buffer and gives the buffers."""

    def _wrote(self, p: torch.Tensor, update: torch.Tensor, lr: float) -> None:
        size = torch.linalg.vector_norm(update.float()) * (lr / math.sqrt(p.numel()))
        self.state[p].setdefault("update_rms", torch.zeros((), device=p.device)).copy_(size)

    def tensorquill_updates(self) -> dict[torch.Tensor, torch.Tensor]:
        return {p: self.state[p]["update_rms"] for group in self.param_groups for p in group["params"]
                if "update_rms" in self.state[p]}


class SignReader(UpdateReader):
    """An external reader of `Lion`: `c` is worked out before the step, from the gradient and `m` as they are then, and
    its update size handed to `after` (one 0-d tensor per parameter, on its device)."""

    reads_before_step = True

    @torch.no_grad()
    def before(self, optimizer: Lion) -> dict[torch.Tensor, torch.Tensor]:
        return {p: torch.linalg.vector_norm(optimizer._direction(group, p).sign().float()) / math.sqrt(p.numel())
                for group in optimizer.param_groups for p in group["params"] if p.grad is not None}

    def after(self, optimizer: Lion, before: Any) -> dict[torch.Tensor, torch.Tensor]:
        lrs = {p: group["lr"] for group in optimizer.param_groups for p in group["params"]}
        return {p: size * lrs[p] for p, size in (before or {}).items()}


def model_for(device: str) -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)).to(device)


def groups(model: torch.nn.Module) -> list[dict]:
    return [{"params": list(model[0].parameters())}, {"params": list(model[2].parameters())}]


WAYS = {
    "method": (LionWithReader, None),
    "adapter": (Lion, lambda optimizer: {optimizer: SignReader()}),
    "no reader": (Lion, None),
}


def run(way: str, device: str, steps: int, *, capture: bool = True, spike_at: int | None = None,
        manual: bool = False) -> dict[str, Any]:
    """Train `steps` steps of the toy with `way`; the records, the actual change of each parameter at each step, and
    the parameters at the end."""
    make, adapters = WAYS[way]
    model = model_for(device)
    optimizer = make(groups(model))
    names = {p: name for name, p in model.named_parameters()}
    sink = tq.MemorySink()
    options: dict[str, Any] = dict(sink=sink, run_id=f"custom-{way}", every=8, updates=True, weights=False,
                                   layers=(), heartbeat_seconds=None, stack_seconds=None)
    if adapters is not None:
        options["update_adapters"] = adapters(optimizer)
    if manual:
        options.update(auto_step=False, optimizers=[optimizer])
    session = tq.init(model, **options) if capture else None
    generator = torch.Generator().manual_seed(1)
    applied = []
    try:
        for step in range(steps):
            optimizer.param_groups[1]["lr"] = LR * (SPIKE if step == spike_at else 1.0)
            optimizer.zero_grad()
            x = torch.randn(16, 8, generator=generator).to(device)
            model(x).pow(2).mean().backward()
            before = {p: p.detach().clone() for p in names}
            optimizer.step()
            applied.append({names[p]: (torch.linalg.vector_norm((before[p] - p.detach()).double())
                                       / math.sqrt(p.numel())).item() for p in names})
            if manual and session is not None:
                session.record_updates(optimizer)
                session.step()
    finally:
        if session is not None:
            session.close()
    return dict(records=sink.records, applied=applied, final={n: p.detach().cpu() for p, n in names.items()},
                group_two=[names[p] for p in optimizer.param_groups[1]["params"]])


def _close(record: dict, sizes: dict, rel: float = 1e-5) -> bool:
    got = record.get("update_rms", {})
    return set(got) == set(sizes) and all(abs(got[n] - sizes[n]) <= rel * max(abs(sizes[n]), 1e-30) for n in sizes)


def check(device: str = "cpu") -> dict[str, Any]:
    failures: list[str] = []
    out: dict[str, Any] = {"device": device, "failures": failures}
    short, long_ = 12, 2 * ev.UPDATE_WINDOW + 8
    at = long_ - 4
    for way in WAYS:
        on, off = run(way, device, short), run(way, device, short, capture=False)
        if any(not torch.equal(on["final"][n], off["final"][n]) for n in on["final"]):
            failures.append(f"{way}: capture changed training")
        records = on["records"]
        if way == "no reader":
            said = records[0].get("update_not_read", {}) if records else {}
            out["no reader"] = said
            if "Lion" not in said or any("update_rms" in r for r in records):
                failures.append("no reader: update_not_read missing, or update_rms recorded")
            continue
        wrong = [r["step"] for r, sizes in zip(records, on["applied"]) if not _close(r, sizes)]
        if wrong or len(records) != short:
            failures.append(f"{way}: update_rms differs from the parameter's change at steps {wrong}")
        healthy = tq.build_evidence(run(way, device, long_)["records"])
        spiked_run = run(way, device, long_, spike_at=at)
        spiked = tq.build_evidence(spiked_run["records"])
        found = [i for i in healthy["incidents"] if i["kind"] == "update_spike"]
        seeded = [i for i in spiked["incidents"] if i["kind"] == "update_spike"]
        out[way] = dict(healthy_check=healthy["kind_checks"]["update_spike"]["value"], healthy_spikes=len(found),
                        seeded=[(i["step"], i["parameters"][0]["name"]) for i in seeded])
        if found or healthy["kind_checks"]["update_spike"]["value"] != "checked":
            failures.append(f"{way}: the healthy run reads {out[way]['healthy_check']} with {len(found)} update_spike")
        if [i["step"] for i in seeded] != [at] or seeded[0]["parameters"][0]["name"] not in spiked_run["group_two"]:
            failures.append(f"{way}: the seeded rate spike at {at} was read as {out[way]['seeded']}")
    auto, manual = run("method", device, short), run("method", device, short, manual=True)
    if [r.get("update_rms") for r in auto["records"]] != [r.get("update_rms") for r in manual["records"]]:
        failures.append("method: the manual path recorded other sizes than the automatic one")
    refused = run("adapter", device, 3, manual=True)["records"]
    out["adapter, manual"] = refused[0].get("update_not_read", {}) if refused else {}
    if "reads before the step" not in out["adapter, manual"].get("Lion", ""):
        failures.append("adapter: the manual path did not refuse a reader that reads before the step")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    result = check(args.device)
    print(json.dumps(result, indent=2, default=str))
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
