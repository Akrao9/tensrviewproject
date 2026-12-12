"""The frozen-parameter check (`init(frozen_check=True)`, the kind `frozen_weights_changed`) end to end, on the CPU or a GPU.

    python examples/frozen_weights_check.py --out runs/frozen                       # CPU, eager
    python examples/frozen_weights_check.py --out runs/frozen --compile aot_eager   # CPU, compiled
    python examples/frozen_weights_check.py --out runs/frozen-gpu --device cuda --dtype bfloat16 \
        --compile inductor --pinned-flush --sync-debug                              # one GPU

Three cases, each in this process with its own model and records file: `healthy` (a frozen backbone and a
trainable head; the kind must read checked with no incident), `detected` (one frozen weight changed in place under
`torch.no_grad` after step 4; one incident naming it, dated after step 3 and by step 5) and `unavailable` (the
model said to be sharded, as FSDP would make it: the kind must read unavailable and the run degraded, never clean).
Weight checks run every 2 steps (`weights=2`).

`--compile` compiles the model after `init` (`aot_eager` or `inductor`); then the frame's recompiles and graph
breaks are counted from `torch._dynamo.utils.counters` and any is a failure. `--sync-debug` (CUDA only) sets
`torch.cuda.set_sync_debug_mode("warn")` over the training steps and `close()`, keeps every warning with the
thread that raised it, and fails on any raised by the training thread; it needs `--pinned-flush`, since the
blocking flush synchronises by design.

Writes `<out>/verdict.json`. Exit 0 when every case passed, 1 when one failed, 2 on bad arguments or no CUDA for
`--device cuda`. Runs on the CPU in under a minute; its GPU line was written on Dec 12, 2026 and not run here.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import warnings
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tensorquill  # noqa: E402
from tensorquill import capture_options  # noqa: E402

KIND = "frozen_weights_changed"


class Backbone(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.head = nn.Linear(dim, 1)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).float().pow(2).mean()


def run_case(name: str, args: argparse.Namespace, out: Path) -> dict:
    torch.manual_seed(0)
    dtype = getattr(torch, args.dtype)
    model = Backbone(args.dim).to(device=args.device, dtype=dtype)
    path = out / f"{name}.jsonl"
    patched = None
    if name == "unavailable":
        patched = capture_options._sharded
        capture_options._sharded = lambda module: "FSDP2"
    try:
        session = tensorquill.init(model, run_id=f"frozen-{name}", capture="full", every=4, weights=2,
                                   frozen_check=True, pinned_flush=args.pinned_flush,
                                   sink=tensorquill.JsonlSink(path))
    finally:
        if patched is not None:
            capture_options._sharded = patched
    run = torch.compile(model, backend=args.compile) if args.compile != "none" else model
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    g = torch.Generator(device=args.device).manual_seed(0)
    syncs: list[str] = []
    shown = warnings.showwarning

    def keep(message, category, filename, lineno, file=None, line=None):
        if threading.current_thread() is threading.main_thread():
            syncs.append(str(message)[:200])

    if args.sync_debug:
        warnings.showwarning = keep
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
    try:
        for step in range(args.steps):
            x = torch.randn(args.batch, args.dim, generator=g, device=args.device, dtype=dtype)
            optimizer.zero_grad()
            run(x).backward()
            optimizer.step()
            if name == "detected" and step == 4:
                with torch.no_grad():
                    model.backbone[0].weight.view(-1)[: args.dim].add_(1e-2)
        session.close()
    finally:
        if args.sync_debug:
            torch.cuda.set_sync_debug_mode(0)
            warnings.showwarning = shown
    records = tensorquill.load_records(path)
    evidence = tensorquill.build_evidence(records)
    check = evidence["kind_checks"][KIND]
    found = [i for i in evidence["incidents"] if i["kind"] == KIND]
    state = evidence["run_state"]["state"]
    if name == "healthy":
        ok = check["value"] == "checked" and not found
    elif name == "detected":
        ok = (len(found) == 1 and found[0]["parameters"] == ["backbone.0.weight"]
              and (found[0]["since_step"], found[0]["step"]) == (3, 5))
    else:
        ok = check["value"] == "unavailable" and state == "degraded" and not found
    if args.sync_debug and syncs:
        ok = False
    return {"case": name, "ok": ok, "kind": check["value"], "run_state": state,
            "incident": found[0] if found else None, "coverage": check.get("coverage"),
            "training_thread_syncs": syncs[:20], "records": len(records)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--compile", default="none", choices=("none", "aot_eager", "inductor"))
    parser.add_argument("--pinned-flush", action="store_true")
    parser.add_argument("--sync-debug", action="store_true")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("--device cuda needs CUDA", file=sys.stderr)
        return 2
    if args.sync_debug and not (args.device.startswith("cuda") and args.pinned_flush):
        print("--sync-debug needs --device cuda and --pinned-flush", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    counters = None
    if args.compile != "none":
        from torch._dynamo.utils import counters
    cases = []
    for name in ("healthy", "detected", "unavailable"):
        cases.append(run_case(name, args, args.out))
    verdict = {"device": args.device, "dtype": args.dtype, "compile": args.compile,
               "pinned_flush": args.pinned_flush, "torch": torch.__version__, "cases": cases}
    if counters is not None:
        verdict["recompiles"] = sum(counters["recompiles"].values()) if "recompiles" in counters else 0
        verdict["graph_breaks"] = sum(counters["graph_break"].values())
        if verdict["recompiles"] or verdict["graph_breaks"]:
            for case in cases:
                case["ok"] = False
    (args.out / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str), encoding="utf-8")
    for case in cases:
        print(f"{case['case']}: {'ok' if case['ok'] else 'FAILED'} (kind {case['kind']}, run {case['run_state']})")
    return 0 if all(case["ok"] for case in cases) else 1


if __name__ == "__main__":
    sys.exit(main())
