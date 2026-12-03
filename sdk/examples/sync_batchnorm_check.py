"""What TensorQuill does with a model whose BatchNorm layers were converted by `nn.SyncBatchNorm.convert_sync_batchnorm`,
under `DistributedDataParallel`, beside the same model with plain BatchNorm.

The README ("Cross-rank activation compare") states: under DDP a model with BatchNorm running statistics cannot be
compared, since each rank's statistics are its own at the probe (each step reads `not_compared`, `buffers_differ`,
nothing is raised, and the kind reads `unavailable` with that reason), and that `SyncBatchNorm` (GPUs) is one of
the things that make such a model comparable: its running statistics come from every rank's batch, so they are the
same on every rank. This script checks both statements on real ranks, with `activation_compare_check.py`'s ranks and
model (three blocks of a linear layer, the norm and tanh; `--norm batch` and `--norm sync`), a launch with no probe
and one with `probe=` and `replica_probe=True` for each:

- training is unharmed: every rank trains every step, and each step's loss (bitwise), its collectives and the state
  after the step that follows the first probe are those of the launch with no probe (`activation_compare_check.py`'s
  (c), with its NOT PROVEN when two launches with no probe differ too);
- no collective is added in the step: none inside `optimizer.step()`, where the probe runs, on any step of any rank.
  The probe runs the model in eval mode, where SyncBatchNorm does not synchronise; the counter is shown to see
  SyncBatchNorm's own collectives, so this is not passed for want of counting them: a training step under
  SyncBatchNorm must count more collectives than one under BatchNorm;
- capture: every step recorded on every rank with its watched blocks' statistics, and each probe signs every buffer
  of the model (each norm's running statistics and count);
- the compare: BatchNorm reads `buffers_differ` at every probe step, by name, with the reason, nothing raised;
  SyncBatchNorm is compared at every probe step on every rank and raises nothing, and whether the ranks' block
  signatures were bitwise equal is printed as a FINDING (on a GPU the kind reads `unavailable`: not measured there).

SyncBatchNorm needs CUDA: `DistributedDataParallel` refuses to wrap a CPU module that holds SyncBatchNorm layers
(`ValueError: SyncBatchNorm layers only work with GPU modules`, PyTorch 2.6 and 2.15), and SyncBatchNorm's own
synchronising forward raises for a CPU input. So the CPU form (`--cpu`) checks the BatchNorm side in full, checks
that PyTorch refuses SyncBatchNorm on the CPU on every rank, and prints a NOT RUN line for each SyncBatchNorm check;
it then ends NOT PROVEN (exit 3) when nothing failed. Should a later PyTorch train it on the CPU, the CPU form runs every
check instead.

    python examples/sync_batchnorm_check.py --nproc 2 --out runs/syncbn-2
    python examples/sync_batchnorm_check.py --nproc 8 --out runs/syncbn-8
    python examples/sync_batchnorm_check.py --cpu --nproc 2 --out runs/syncbn-cpu   # Gloo: BatchNorm only

`--control collective` puts an all-reduce in each probe launch's probe forward, which the collective check must catch
(exit 1). Writes, under `--out`, a folder for each launch (as `activation_compare_check.py` does) and `verdict.json`.
Exit status: 0 PASS, 1 FAIL, 2 bad arguments or this machine cannot run the form asked for, 3 NOT PROVEN (the CPU
form, or training not repeatable).
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import activation_compare_check as acc  # noqa: E402

EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_PROVEN = acc.EXIT_PASS, acc.EXIT_FAIL, acc.EXIT_USAGE, acc.EXIT_NOT_PROVEN
# PyTorch's words: DDP's for a CPU module holding SyncBatchNorm layers (2.6 and 2.15), SyncBatchNorm's own for a CPU input.
CPU_REFUSALS = ("SyncBatchNorm layers only work with GPU modules", "SyncBatchNorm expected input tensor to be on GPU")
NAMES = {"batch": "BatchNorm", "sync": "SyncBatchNorm"}


def expected_buffers(args: Any, norm: str) -> int:
    """How many buffers the model of `norm` holds, converted as the ranks convert it."""
    net: nn.Module = acc.Net(args.width, args.blocks, norm)
    if norm == "sync":
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
    return sum(1 for _ in net.buffers())


def per_step_collectives(launch: dict) -> float | None:
    counted = [s["collectives"] for r in launch["ranks"].values() if r["saved"] for s in r["saved"]["steps"]]
    return statistics.median(counted) if counted else None


def judge_capture(args: Any, norm: str, on: dict, lines: acc.Lines) -> None:
    wanted = acc.probe_steps(args)
    buffers = expected_buffers(args, norm)
    problems = []
    for r, rank in on["ranks"].items():
        records = rank["records"]
        if [x.get("step") for x in records] != list(range(args.steps)):
            problems.append(f"rank {r} recorded steps {[x.get('step') for x in records]}")
            continue
        blocks = {f"module.blocks.{i}" for i in range(args.blocks)}
        thin = [x["step"] for x in records if not blocks <= set(x.get("layers") or {})]
        if thin:
            problems.append(f"rank {r}: steps {thin[:5]} lack a watched block's statistics")
        for x in records:
            if x["step"] in wanted:
                probe = x.get("replica_probe") or {}
                counted = (probe.get("buffers") or {}).get("count")
                if "error" in probe or counted != buffers:
                    problems.append(f"rank {r} step {x['step']}: replica_probe "
                                    f"{probe.get('error') or f'signed {counted} buffers'}")
    lines.check(not problems, f"capture: every step recorded on every rank with each watched block, and each probe "
                              f"signed all {buffers} buffers of the model ({problems[:4] or 'as said'})")


def judge_compare_batch(args: Any, on: dict, lines: acc.Lines) -> None:
    from tensorquill import activation_compare as ac

    records = acc.records_of(on)
    entries = {e["step"]: e for e in ac.step_entries(records)}
    wanted = acc.probe_steps(args)
    whys = {s: (entries.get(s, {}).get("result"), entries.get(s, {}).get("why")) for s in wanted}
    found = ac.compare_probes(records)
    check = ac.kind_check(found)[0]
    lines.check(all(w == ("not_compared", "buffers_differ") for w in whys.values()) and not found["incidents"]
                and check["value"] == "unavailable" and str(check.get("reason", "")).endswith(ac.BUFFERS_WORDS),
                f"compare: every probe step reads not_compared (buffers_differ), nothing is raised, and the kind reads "
                f"unavailable with that reason, as the README states (steps: {whys}; incidents: "
                f"{len(found['incidents'])}; kind: {check['value']})")


def run_norm(args: Any, script: Path, norm: str, lines: acc.Lines, on_cpu: bool) -> dict:
    """Both launches of one norm and their checks; what it measured, for the verdict."""
    lines.prefix = f"{NAMES[norm]}: "
    on = acc.run_launch(script, args, f"{norm}-on", f"{args.run_id}-{norm}-on", norm=norm, control=args.control,
                        arm="healthy")
    if norm == "sync" and on_cpu and not acc.ended(on, args.steps):
        refused = [r for r, x in on["ranks"].items() if any(words in x["log"] for words in CPU_REFUSALS)]
        said = next((line.strip() for x in on["ranks"].values() for line in x["log"].splitlines()
                     if any(words in line for words in CPU_REFUSALS)), None)
        lines.check(len(refused) == args.nproc, f"PyTorch refuses SyncBatchNorm on the CPU under DDP, on every rank "
                                                f"({said or acc.where(on)})")
        for what in ("training unharmed and no collective added in the step", "capture of every step and buffer",
                     "the compare reads every probe step compared"):
            lines.say("NOT RUN", f"{what}: SyncBatchNorm needs CUDA")
        return {"cpu_refused": said}
    off = acc.run_launch(script, args, f"{norm}-off", f"{args.run_id}-{norm}-off", norm=norm, arm="off")
    for launch in (off, on):
        if not lines.check(acc.ended(launch, args.steps), f"launch {launch['name']}: every rank trained all "
                                                           f"{args.steps} steps and ended ({acc.where(launch)})"):
            return {}
    judge_capture(args, norm, on, lines)
    acc.judge_training(args, script, off, on, lines)
    measured: dict[str, Any] = {"collectives_per_step": per_step_collectives(off)}
    if norm == "batch":
        judge_compare_batch(args, on, lines)
    else:
        measured["healthy"] = acc.judge_healthy(args, on, lines, on_cpu)
    return measured


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = acc.parser(__doc__)
    args = p.parse_args(argv)
    if args.worker:
        return acc.worker(args)
    if args.endpoint:
        return acc._usage(p, "--endpoint is not taken here: the rank files are read")
    problem = acc.validate(p, args)
    if problem is not None:
        return problem
    args.out.mkdir(parents=True, exist_ok=True)
    on_cpu = bool(args.cpu)
    lines = acc.Lines()
    script = Path(__file__)
    measured = {norm: run_norm(args, script, norm, lines, on_cpu) for norm in ("batch", "sync")}
    lines.prefix = ""
    batch, sync = (measured[n].get("collectives_per_step") for n in ("batch", "sync"))
    if batch is not None and sync is not None:
        lines.check(sync > batch, f"the counter sees SyncBatchNorm's own collectives: {sync:g} a training step under "
                                  f"SyncBatchNorm against {batch:g} under BatchNorm (median)")
    document = {"check": "sync_batchnorm", "world_size": args.nproc, "torch": torch.__version__, "cpu": on_cpu,
                "steps": args.steps, "probe_every": args.probe_every, "control": args.control, "measured": measured}
    return acc._finish(args.out, document, lines)


if __name__ == "__main__":
    sys.exit(main())
