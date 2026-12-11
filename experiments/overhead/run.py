"""Capture's added step time on each supported configuration: one run of the overhead harness for each, one summary.

    python experiments/overhead/run.py --out runs/overhead                         # dense, lora and moe, on the GPU
    python experiments/overhead/run.py --out runs/overhead --configs lora -- --rounds 60
    python experiments/overhead/run.py --out runs/overhead --resume                # finish a run that stopped
    python experiments/overhead/run.py --out runs/overhead-toy --toy -- --rounds 1 --steps 50 --compile none

**What is measured.** For each configuration, `sdk/examples/overhead_harness.py` times the same training steps with
capture off and with the default capture (`tensorquill.init(model)`, plus the model's routers where it has them), each
arm in a fresh process, in paired rounds, and judges the median difference against the limit (`--limit`, 3% unless
given): met, not met, or cannot tell. The harness's own page says how a round runs, how the interval is made and when
a verdict is withheld (a shared GPU, identical arms that disagree, fewer than six rounds). Everything after `--` goes
to every harness run as written (`--rounds`, `--steps`, `--warmup`, `--compile`, `--device`, `--seed`).

**The configurations.**

- `dense`: every weight of SmolLM2-360M trains.
- `lora`: a rank-16 `peft` adapter on SmolLM2-360M; the model's own weights do not train.
- `moe`: Granite, with its routers read.
- `rl`: not built. No RL setup is recorded, so there is nothing to time; the summary lists it as not measured.

`--toy` swaps each model for a small one made on the spot (a two-layer Llama written to `--out`, and the harness's
toy MoE) and runs on the CPU with no download. A toy run shows that the script runs; the harness scores no limit off a
CUDA GPU, so its status is `dry_run` and it says nothing of the overhead.

**The tree measured** is the one this file sits in: `sdk/src` goes first on the harness's import path.

**Files** in `--out`: one folder for each configuration, as the harness writes it (`result.json`, `verdict.json`,
`table.txt`, every arm's raw times), then `summary.json` and `summary.txt`.

**Exit status**, as the harness's: 0 when every configuration asked for is met (or the run is a dry run), 1 when one
is not met or an arm failed, 2 for bad arguments or a missing package, 3 when one cannot be told. A configuration that
is not built is never counted as met: the summary's `not_measured` names it whatever the exit status.

**Measured so far:** nothing on a GPU. On Dec 10, 2026 the toy run of all three configurations passed on an Apple
M-series CPU with PyTorch 2.15.0.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HARNESS = REPO / "sdk" / "examples" / "overhead_harness.py"
SRC = REPO / "sdk" / "src"
LIMIT = 0.03
ARM = "default"
DENSE_MODEL = "HuggingFaceTB/SmolLM2-360M"
LORA_RANK = 16
TOY_LORA_RANK = 4
TOY_SHAPE = ("--batch-size", "2", "--seq-len", "32")
EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_PROVEN = 0, 1, 2, 3
CONFIGS: dict[str, dict[str, Any]] = {
    "dense": {"what": f"dense SFT: every weight of {DENSE_MODEL} trains", "model": DENSE_MODEL, "lora": 0},
    "lora": {"what": f"LoRA: a rank-{LORA_RANK} peft adapter on {DENSE_MODEL}, whose own weights do not train",
             "model": DENSE_MODEL, "lora": LORA_RANK, "needs": "peft"},
    "moe": {"what": "MoE: Granite with its routers read", "model": "granite", "lora": 0},
}
NOT_BUILT = {"rl": "no RL setup is recorded yet, so there is nothing to time"}
OWN_OPTIONS = ("--out", "--model", "--lora", "--arm", "--arm-set", "--arms-file", "--limit", "--resume", "--extend")


def toy_dense(folder: Path) -> Path:
    """A two-layer Llama with random weights, saved where `from_pretrained` can read it: SmolLM2's class, no download."""
    import torch
    import transformers

    if not (folder / "config.json").exists():
        torch.manual_seed(0)
        config = transformers.LlamaConfig(
            vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=2, max_position_embeddings=64)
        transformers.LlamaForCausalLM(config).save_pretrained(folder)
    return folder


def harness_command(name: str, out: Path, *, toy: bool, limit: float, resume: bool, rest: list[str]) -> list[str]:
    """The harness's command line for one configuration: no arm set of its own, one arm with the default capture."""
    config = CONFIGS[name]
    model, lora, extra = config["model"], config["lora"], []
    if toy:
        extra = ["--device", "cpu"]
        if name == "moe":
            model = "toy"
        else:
            model, lora, extra = str(toy_dense(out / "toy-dense")), TOY_LORA_RANK if lora else 0, extra + list(TOY_SHAPE)
    target = out / name
    command = [sys.executable, str(HARNESS), "--out", str(target), "--model", model, "--arm-set", "none",
               "--arm", f"{ARM}=" + json.dumps({"init": {}, "limit": limit}), "--limit", str(limit)]
    if lora:
        command += ["--lora", str(lora)]
    if resume and (target / "plan.json").exists():
        command.append("--resume")
    return command + extra + rest


def read_run(folder: Path) -> dict[str, Any]:
    """What one harness run decided, from its `verdict.json` and `result.json`; an unreadable run says why."""
    try:
        verdict = json.loads((folder / "verdict.json").read_text())
        result = json.loads((folder / "result.json").read_text())
    except (OSError, ValueError) as error:
        return {"status": "no_result", "why": f"{type(error).__name__}: {error}"}
    arm = (verdict.get("arms") or {}).get(ARM) or {}
    sizes = [r for key, r in (result.get("rounds") or {}).items() if key.startswith(f"{ARM}-r")]
    return {
        "status": verdict.get("status"), "reasons": verdict.get("reasons") or [], "gpu_check": verdict.get("gpu_check"),
        "median": arm.get("median"), "interval": arm.get("interval"), "limit": arm.get("limit"),
        "verdict": arm.get("verdict"), "why": arm.get("why"), "rounds": arm.get("rounds"),
        "identical_arms": ((verdict.get("arms") or {}).get("off-again") or {}).get("verdict"),
        "device": result.get("device"), "torch": sizes[0].get("torch") if sizes else None,
        "parameters": sizes[0].get("parameters") if sizes else None,
        "trainable": sizes[0].get("trainable") if sizes else None,
    }


def summarize(runs: dict[str, dict[str, Any]], *, limit: float, toy: bool) -> dict[str, Any]:
    """The summary and the exit status from every configuration's run: the worst of them decides, and a dry run or a
    configuration that is not built is never read as met."""
    codes = [run.get("exit") for run in runs.values()]
    statuses = [run.get("status") for run in runs.values()]
    if not runs or any(code == EXIT_USAGE for code in codes):
        code, status = EXIT_USAGE, "not_run"
    elif any(code not in (EXIT_PASS, EXIT_NOT_PROVEN) for code in codes) or "no_result" in statuses:
        code, status = EXIT_FAIL, "failed"
    elif any(code == EXIT_NOT_PROVEN for code in codes):
        code, status = EXIT_NOT_PROVEN, "not_proven"
    elif all(s == "dry_run" for s in statuses):
        code, status = EXIT_PASS, "dry_run"
    elif all(run.get("verdict") == "met" for run in runs.values()):
        code, status = EXIT_PASS, "met"
    else:
        code, status = EXIT_NOT_PROVEN, "not_proven"
    return {"status": status, "code": code, "limit": limit, "toy": toy, "arm": ARM,
            "configurations": {name: {"what": CONFIGS[name]["what"], **run} for name, run in runs.items()},
            "not_measured": {**NOT_BUILT, **{n: "not asked for in this run" for n in CONFIGS if n not in runs}}}


def _pct(value: Any) -> str:
    return "none" if not isinstance(value, (int, float)) else f"{value * 100:+.2f}%"


def table(summary: dict[str, Any]) -> str:
    lines = [f"Capture overhead, default capture against capture off; limit {summary['limit'] * 100:g}%"
             + (" (toy models on the CPU: a dry run, nothing is judged)" if summary["toy"] else ""), ""]
    for name, run in summary["configurations"].items():
        interval = run.get("interval")
        span = "none" if not interval else f"[{_pct(interval[0])}, {_pct(interval[1])}]"
        sizes = "" if not run.get("parameters") else f"; trains {run['trainable']:,} of {run['parameters']:,} parameters"
        lines.append(f"{name:6} {str(run.get('verdict') or run.get('status')):12} median {_pct(run.get('median'))}, "
                     f"range {span}, {run.get('rounds') or 0} rounds{sizes}")
        said = ([run["why"]] if run.get("why") else []) + list(run.get("reasons") or [])
        lines += [f"       {reason}" for reason in dict.fromkeys(said)]
    lines.append("")
    lines += [f"Not measured: {name}: {why}" for name, why in summary["not_measured"].items()]
    lines.append(f"Status: {summary['status']} (exit {summary['code']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    rest: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, rest = argv[:cut], argv[cut + 1:]
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True, help="a new folder (or one to --resume)")
    parser.add_argument("--configs", default=",".join(CONFIGS), help=f"some of {', '.join(CONFIGS)}, comma-separated")
    parser.add_argument("--limit", type=float, default=LIMIT, help="the overhead allowed, as a fraction (0.03)")
    parser.add_argument("--toy", action="store_true", help="small models made here, on the CPU: a dry run")
    parser.add_argument("--resume", action="store_true", help="finish the configurations of a run that stopped")
    args = parser.parse_args(argv)
    names = [name for name in args.configs.split(",") if name]
    unknown = [name for name in names if name not in CONFIGS]
    if unknown or not names:
        why = NOT_BUILT.get(unknown[0]) if unknown else "none given"
        print(f"run.py: --configs {args.configs!r}: " + (f"{unknown[0]}: {why}" if why else f"one or more of {', '.join(CONFIGS)}"),
              file=sys.stderr)
        return EXIT_USAGE
    taken = [option for option in rest if option.split("=", 1)[0] in OWN_OPTIONS]
    if taken:
        print(f"run.py: {taken[0]} is set by this script for every configuration; it cannot follow --", file=sys.stderr)
        return EXIT_USAGE
    wanted = ["torch"] + (["transformers"] if set(names) - {"moe"} or not args.toy else [])
    wanted += [CONFIGS[name]["needs"] for name in names if CONFIGS[name].get("needs")]
    missing = [package for package in dict.fromkeys(wanted) if importlib.util.find_spec(package) is None]
    if missing:
        print(f"run.py: not installed here: {', '.join(missing)}", file=sys.stderr)
        return EXIT_USAGE
    if args.out.exists() and not args.resume:
        print(f"run.py: {args.out} exists (use --resume to finish it)", file=sys.stderr)
        return EXIT_USAGE
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    runs: dict[str, dict[str, Any]] = {}
    for name in names:
        command = harness_command(name, args.out, toy=args.toy, limit=args.limit, resume=args.resume, rest=rest)
        print(f"\n== {name}: {CONFIGS[name]['what']}\n   {' '.join(command[1:])}", flush=True)
        done = subprocess.run(command, env=env)
        runs[name] = {"exit": done.returncode, "command": command[1:], **read_run(args.out / name)}
    summary = summarize(runs, limit=args.limit, toy=args.toy)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    text = table(summary)
    (args.out / "summary.txt").write_text(text + "\n")
    print("\n" + text + f"\n\nSummary: {args.out / 'summary.json'}")
    return summary["code"]


if __name__ == "__main__":
    sys.exit(main())
