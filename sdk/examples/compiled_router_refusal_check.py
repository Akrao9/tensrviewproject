"""Check a router TensorQuill must refuse inside a compiled model: compiled once, no graph break, the refusal said
once with its reason, and the router beside it counted.

A small MoE model of two blocks: block 0's router returns its logits and the chosen expert ids (read and counted);
block 1's router returns the per-expert token counts first, as nanoMoE's router does, so the first integer tensor of
its output is no expert id a token and the capture refuses it by name (the shape check of the counting, which needs no
value from the device). Both are named in `routers=`. The model is trained `--steps` steps, flushed every `--every`,
compiled with `torch.compile` (on CUDA: Inductor with `mode="reduce-overhead"`, the CUDA-graph setting
`gpu_check.py` uses; on the CPU: `aot_eager`, the backend `gpu_check.py` falls back to there), under
`torch._dynamo.config.patch(error_on_recompile=True)`. Each check prints one PASS or FAIL line:

- no recompile on any step (a recompile raises there), and the model was traced;
- no graph break: `torch._dynamo.utils.counters["graph_break"]` empty, as `gpu_check.py` reads it, and one graph traced
  (`counters["stats"]["unique_graphs"]`);
- on CUDA with Inductor, no CUDA-graph skip (`counters["inductor"]["cudagraph_skips"]`); on another backend this
  line reads NOT RUN, since there is nothing to skip;
- the refused router is named under `moe_refused` on the first record only, with the reason an eager run of the same
  model gives, said once in a warning, and has no entry in `moe`, `moe_top_k` or `moe_stats`;
- the counted router's `moe` equals a direct calculation of the same step's routing on every step, and it is named
  in no refusal.

`--control` runs the script against a model made to fail one check, to show on the machine at hand that the check
can fail: `recompile` (the batch's size changes at a step past the first flush), `graph-break` (a
`torch._dynamo.graph_break()` in the model's forward) and `readable` (block 1's router returns its ids first, so
nothing is refused). Each must end in FAIL (exit 1).

What a CPU run shows: the script, the refusal and the counting through `aot_eager` (the README states that refusals
under compile were run on `eager` and `aot_eager` only). What only a CUDA run shows: the same under Inductor and
CUDA graphs, where the README has made no claim.

    python examples/compiled_router_refusal_check.py --out runs/router-refusal           # CUDA: Inductor
    python examples/compiled_router_refusal_check.py --cpu --out runs/router-refusal-cpu
    python examples/compiled_router_refusal_check.py --cpu --control recompile --out runs/router-refusal-control

Writes, under `--out`: `eager.jsonl` and `compiled.jsonl` (the two runs' records) and `verdict.json`.
Exit status: 0 PASS, 1 FAIL, 2 bad arguments or this machine cannot run the form asked for.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tensorquill  # noqa: E402

EXIT_PASS, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
N_EXPERTS = 8
COUNTED, REFUSED = "blocks.0.router", "blocks.1.router"
CONTROLS = ("none", "recompile", "graph-break", "readable")


class IdsRouter(nn.Module):
    """Returns its logits and each token's chosen expert: the ids are the first integer tensor, one a token."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, N_EXPERTS)

    def forward(self, h):
        logits = self.proj(h)
        return logits, logits.argmax(dim=-1)


class CountsFirstRouter(nn.Module):
    """Returns the tokens each expert got first, then the chosen ids: the first integer tensor holds one number an
    expert, not an id a token, so it cannot be read as the chosen experts."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, N_EXPERTS)

    def forward(self, h):
        chosen = self.proj(h).argmax(dim=-1)
        counts = F.one_hot(chosen, N_EXPERTS).sum(dim=0)
        return counts, chosen


class Block(nn.Module):
    def __init__(self, dim: int, router: nn.Module) -> None:
        super().__init__()
        self.router = router
        self.experts = nn.ModuleList(nn.Linear(dim, dim) for _ in range(N_EXPERTS))

    def forward(self, h):
        choice = self.router(h)[-1]
        stacked = torch.stack([expert(h) for expert in self.experts], dim=1)
        index = choice[:, None, None].expand(-1, 1, h.shape[-1])
        return h + torch.relu(stacked.gather(1, index).squeeze(1))


class MoE(nn.Module):
    def __init__(self, dim: int, control: str) -> None:
        super().__init__()
        second = IdsRouter(dim) if control == "readable" else CountsFirstRouter(dim)
        self.blocks = nn.ModuleList([Block(dim, IdsRouter(dim)), Block(dim, second)])
        self.out = nn.Linear(dim, 1)
        self.graph_break = control == "graph-break"

    def forward(self, x):
        x = self.blocks[0](x)
        if self.graph_break:
            torch._dynamo.graph_break()
        x = self.blocks[1](x)
        return self.out(x)


def _batch_size(args: argparse.Namespace, step: int) -> int:
    if args.control == "recompile" and step >= args.every + 1:
        return args.batch // 2  # a new shape past the first flush: compiled again
    return args.batch


def _train(args: argparse.Namespace, device: torch.device, compiled_run: bool, path: Path) -> dict:
    """One run of the model with capture on; compiled or eager. What it saw: records, the routing a direct calculation
    gives on each step, the refusal warnings, the compiler's counters, and a recompile's step and error if one came."""
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    torch.manual_seed(0)
    model = MoE(args.dim, args.control).to(device)
    spec = {COUNTED: tensorquill.Router(N_EXPERTS, 1), REFUSED: tensorquill.Router(N_EXPERTS, 1)}
    proj = model.blocks[0].router.proj
    expected: list[list[int]] = []
    recompiled = raised = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, run_id="compiled-router-refusal", every=args.every, routers=spec,
                                   sink=tensorquill.JsonlSink(path), heartbeat_seconds=None, stack_seconds=None)
        try:
            if compiled_run:
                stepped = (torch.compile(model, mode=args.mode) if args.backend == "inductor"
                           else torch.compile(model, backend=args.backend))
            else:
                stepped = model
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
            data = torch.Generator().manual_seed(1)
            with torch._dynamo.config.patch(error_on_recompile=True):
                for step in range(args.steps):
                    x = torch.randn(_batch_size(args, step), args.dim, generator=data).to(device)
                    with torch.no_grad():
                        # Computed without calling the router, so its hook does not fire.
                        choice = F.linear(x, proj.weight, proj.bias).argmax(dim=-1)
                        expected.append(torch.bincount(choice, minlength=N_EXPERTS).tolist())
                    try:
                        loss = (stepped(x) - x.sum(dim=1, keepdim=True)).pow(2).mean()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    except torch._dynamo.exc.RecompileError as error:
                        recompiled = {"step": step, "error": str(error).splitlines()[0][:400]}
                        break
                    except Exception as error:  # noqa: BLE001  a compiler or capture fault: judged, not a traceback
                        raised = {"step": step, "error": f"{type(error).__name__}: {str(error)[:400]}"}
                        break
        finally:
            session.close()
    counters = torch._dynamo.utils.counters
    said = [str(w.message) for w in caught if "not counting the router" in str(w.message)]
    return {
        "records": tensorquill.load_records(path) if path.exists() else [],
        "expected": expected,
        "said": said,
        "graph_breaks": {str(k): v for k, v in counters["graph_break"].items()},
        "graphs": counters["stats"]["unique_graphs"],
        "frames_ok": counters["frames"]["ok"],
        "cudagraph_skips": counters["inductor"]["cudagraph_skips"],
        "recompiled": recompiled,
        "raised": raised,
    }


def judge(args: argparse.Namespace, device: torch.device, eager: dict, compiled: dict) -> tuple[list[str], list[str]]:
    """The PASS, FAIL and NOT RUN lines, and the failures."""
    lines: list[str] = []
    failures: list[str] = []

    def check(ok: bool, text: str) -> None:
        lines.append(f"{'PASS' if ok else 'FAIL'}: {text}")
        if not ok:
            failures.append(text)

    records = [r for r in compiled["records"] if r.get("record") != "scalars"]
    for name, run in (("eager", eager), ("compiled", compiled)):
        check(run["raised"] is None, f"the {name} run trained every step without raising"
              + (f" (raised at step {run['raised']['step']}: {run['raised']['error']})" if run["raised"] else ""))
    recompiled = compiled["recompiled"]
    check(recompiled is None and compiled["frames_ok"] >= 1,
          "no recompile on any of the " + str(args.steps) + " steps, the model traced" if recompiled is None and
          compiled["frames_ok"] >= 1 else
          (f"recompiled at step {recompiled['step']}: {recompiled['error']}" if recompiled
           else "the model was never traced by the compiler"))
    check(not compiled["graph_breaks"] and compiled["graphs"] == 1,
          f"no graph break: one graph for the forward ({compiled['graphs']} traced; graph_break counters: "
          f"{compiled['graph_breaks'] or 'none'})")
    if device.type == "cuda" and args.backend == "inductor":
        check(not compiled["cudagraph_skips"], f"no CUDA-graph skip ({compiled['cudagraph_skips']} counted; "
              "TORCH_LOGS=cudagraphs gives the reason)")
    else:
        lines.append(f"NOT RUN: CUDA-graph skips (backend {args.backend} on {device.type} records none)")

    eager_said = {name: why for r in eager["records"] for name, why in (r.get("moe_refused") or {}).items()}
    why = eager_said.get(REFUSED)
    refusals = [(r["step"], r["moe_refused"]) for r in records if r.get("moe_refused")]
    entries = [r["step"] for r in records for key in ("moe", "moe_top_k", "moe_stats") if REFUSED in (r.get(key) or {})]
    check(why is not None and refusals == [(records[0]["step"] if records else 0, {REFUSED: why})]
          and len(compiled["said"]) == 1 and REFUSED in compiled["said"][0] and not entries,
          f"{REFUSED} refused by name on the first record only, with the reason eager mode gives, said once, and in no "
          f"moe, moe_top_k or moe_stats (refusals at steps {[s for s, _ in refusals] or 'none'}, naming "
          f"{sorted({n for _, said in refusals for n in said}) or 'none'}; the same reason as eager's: "
          f"{bool(refusals) and refusals[0][1].get(REFUSED) == why}; warnings: {len(compiled['said'])}; entries at "
          f"steps {sorted(set(entries)) or 'none'}; eager's reason: {why!r})")
    steps = [r["step"] for r in records]
    wrong = [r["step"] for r, want in zip(records, compiled["expected"]) if (r.get("moe") or {}).get(COUNTED) != want]
    named = any(COUNTED in (r.get("moe_refused") or {}) for r in records)
    check(steps == list(range(args.steps)) and not wrong and not named,
          f"{COUNTED} counted on every step, equal to a direct calculation of its routing (steps recorded "
          f"{steps[0] if steps else '-'}..{steps[-1] if steps else '-'} of 0..{args.steps - 1}; differing at "
          f"{wrong or 'none'}; refused: {named})")
    return lines, failures


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="new directory for the run")
    p.add_argument("--cpu", action="store_true", help="run on the CPU (backend aot_eager unless --backend is given)")
    p.add_argument("--backend", help="torch.compile backend (default: inductor on CUDA, aot_eager on the CPU)")
    p.add_argument("--mode", default="reduce-overhead", help="torch.compile mode for Inductor")
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--every", type=int, default=4, help="steps between transfers to the CPU")
    p.add_argument("--control", choices=CONTROLS, default="none",
                   help="a model made to fail one check, to show the check can fail here (must end in FAIL)")
    return p


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    if args.steps < 2 * args.every + 2:
        p.print_usage(sys.stderr)
        print(f"{Path(__file__).name}: error: --steps must reach past two flushes (at least 2 * --every + 2)",
              file=sys.stderr)
        return EXIT_USAGE
    if not args.cpu and not torch.cuda.is_available():
        p.print_usage(sys.stderr)
        print(f"{Path(__file__).name}: error: no CUDA device; use --cpu to check the script on the CPU", file=sys.stderr)
        return EXIT_USAGE
    if args.out.exists() and any(args.out.iterdir()):
        print(f"{Path(__file__).name}: error: {args.out} is not empty; choose a new --out", file=sys.stderr)
        return EXIT_USAGE
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.cpu else "cuda")
    args.backend = args.backend or ("aot_eager" if args.cpu else "inductor")
    where = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    mode = f', mode="{args.mode}"' if args.backend == "inductor" else ""
    print(f"torch {torch.__version__} · {where} · backend={args.backend}{mode} · control={args.control}", flush=True)

    eager = _train(args, device, False, args.out / "eager.jsonl")
    compiled = _train(args, device, True, args.out / "compiled.jsonl")
    lines, failures = judge(args, device, eager, compiled)
    for line in lines:
        print(line, flush=True)
    status = "FAIL" if failures else "PASS"
    verdict = {
        "check": "compiled_router_refusal", "status": status, "torch": torch.__version__, "device": where,
        "backend": args.backend, "mode": args.mode if args.backend == "inductor" else None, "control": args.control,
        "steps": args.steps, "every": args.every, "lines": lines, "failures": failures,
        "graph_breaks": compiled["graph_breaks"], "graphs": compiled["graphs"], "cudagraph_skips": compiled["cudagraph_skips"],
        "recompiled": compiled["recompiled"], "raised": {"eager": eager["raised"], "compiled": compiled["raised"]},
        "said": compiled["said"],
    }
    scratch = args.out / ".verdict.json.tmp"
    scratch.write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    os.replace(scratch, args.out / "verdict.json")
    print(f"\n{status}: {args.out / 'verdict.json'}", flush=True)
    return EXIT_FAIL if failures else EXIT_PASS


if __name__ == "__main__":
    sys.exit(main())
