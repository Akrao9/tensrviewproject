"""Check the cross-rank activation compare (`replica_probe=True`) on data-parallel ranks: N ranks of one small model
under `DistributedDataParallel`, each on its own data, the same probe batch on every rank.

The driver starts the ranks three times under `torch.distributed.run` (`fsdp_check.launch`), each launch a run of
its own: `off` (no probe), `healthy` (`probe=` a fixed batch and `replica_probe=True`, the world as the replica
group) and `planted` (the same, with rank `--plant-rank`'s block `--plant-block` adding `--plant-size` to its output
in forwards made without gradients only, the probe's: its weights and its training are untouched). It then judges from
the rank files, with `tensorquill.activation_compare`:

- (a) healthy: every probe step is compared on every rank and raises nothing. Whether the ranks' block signatures were
  bitwise equal is printed as a FINDING, not judged: on the CPU a difference there is a FAIL (it would be raised), on
  a GPU it is the measurement the README says is owed (with the spread of `std` and `abs_max` across ranks, which a
  tolerance would be set from, and the time a probe step's `optimizer.step()` took beside the others'). The kind
  must read `checked` on the CPU and `unavailable` (not measured on GPUs) elsewhere, as the README states.
- (b) planted: every probe step differs from the planted block on, `inconclusive` (`two_ranks`) with two ranks and
  the planted rank named with three or more; `replica_drift` stays quiet, the weights being equal. On the CPU it is
  one `replica_activation_mismatch` over every probe step; on a GPU nothing is raised and every entry is
  `evidence_only`. On a GPU whose healthy ranks already differed, (b) is NOT PROVEN.
- (c) the probe leaves training alone: on every rank each step's loss (bitwise), its collectives and those inside
  `optimizer.step()` (where the probe runs: none) are those of the run with no probe, and after the ordinary step that
  follows the first probe every parameter, buffer, gradient, optimizer state and the CPU and `random` generators'
  states are bitwise those of the run with no probe. When they are not, `off` is run again: if two runs with no probe
  differ too, training is not bitwise repeatable on this machine and (c) is NOT PROVEN, else it is a FAIL. On a GPU
  `torch.use_deterministic_algorithms(True, warn_only=True)` is set and `CUBLAS_WORKSPACE_CONFIG` given.

Collectives are counted in each rank: the Python-level calls of `torch.distributed` and each gradient bucket's
all-reduce, through a DDP communication hook that does the default all-reduce.

With `--endpoint` and `--store` (a server started with `python -m tensorquill serve`, as for `replica_check.py`'s
server mode), every launch also streams, and the result the server's judge wrote under `replica.probe` in the run's
`watchdog.json` must hold what the files give: the same steps compared, the same counts, the same incidents and the
same reading of the kind.

What this adds to `replica_check.py`, which plants into the weights and reads `replica_drift`: a fault in one
rank's forward with its weights equal, the kind that compare cannot see, and whether healthy GPU ranks give bitwise
equal block outputs. `tests/test_replica_probe_ranks.py` and `tests/test_replica_probe_ddp.py` hold the same rules on
Gloo ranks of the CPU; this is their form for NCCL ranks on GPUs, with the server's reading beside the files'.

    python examples/activation_compare_check.py --nproc 2 --out runs/activation-compare-2
    python examples/activation_compare_check.py --nproc 3 --out runs/activation-compare-3
    python examples/activation_compare_check.py --cpu --nproc 3 --out runs/activation-compare-cpu   # Gloo, CPU

Server mode, with the server and its judge in another shell:

    python -m tensorquill serve --listen 127.0.0.1:50051 --store runs/store --watchdog-seconds 0.5 \\
        --flush-seconds 0.3 --judge-interval 0.2
    python examples/activation_compare_check.py --nproc 3 --out runs/activation-compare-server \\
        --endpoint grpc://127.0.0.1:50051 --store runs/store

Writes, under `--out`, a folder for each launch (`<run_id>.rank<r>.jsonl`, `rank<r>.pt` and `facts.rank<r>.json`
with each step's loss and collectives, `rank<r>.log`, `launcher.log`) and `verdict.json`. `--plant-size 0` plants
nothing, and (b) must fail. Exit status: 0 PASS, 1 FAIL, 2 bad arguments or this machine cannot run the form asked
for, 3 NOT PROVEN.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fsdp_check  # noqa: E402

EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_PROVEN = 0, 1, 2, 3
NORMS = ("layer", "none", "batch", "sync")
COUNTED = ("all_reduce", "broadcast", "all_gather", "all_gather_into_tensor", "all_gather_single", "all_gather_object",
           "barrier", "broadcast_object_list", "reduce_scatter", "reduce_scatter_tensor", "all_to_all",
           "all_to_all_single", "gather", "scatter", "reduce", "send", "recv", "isend", "irecv", "_broadcast_coalesced")


# ---- the model ------------------------------------------------------------------------------------


def norm_layer(kind: str, width: int) -> nn.Module:
    if kind == "layer":
        return nn.LayerNorm(width)
    if kind in ("batch", "sync"):
        return nn.BatchNorm1d(width)  # "sync": converted by convert_sync_batchnorm after the model is built
    return nn.Identity()


class Net(nn.Module):
    def __init__(self, width: int, blocks: int, norm: str) -> None:
        super().__init__()
        self.inp = nn.Linear(8, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(width, width), norm_layer(norm, width), nn.Tanh())
                                    for _ in range(blocks))
        self.out = nn.Linear(width, 4)
        # A buffer no forward changes: equal on every rank, and DDP broadcasts it before each training forward, so a
        # probe made through the wrapper (a collective, which changes the next step) would be counted.
        self.register_buffer("scale", torch.full((width,), 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inp(x) * self.scale
        for block in self.blocks:
            x = block(x)
        return self.out(x)


# ---- one rank -------------------------------------------------------------------------------------


def _cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    return value


def _write_json(path: Path, document: dict) -> None:
    scratch = path.with_name(f".{path.name}.tmp")
    scratch.write_text(json.dumps(document), encoding="utf-8")
    os.replace(scratch, path)


def worker(args: argparse.Namespace) -> int:
    import torch.distributed as dist

    import tensorquill

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    out: Path = args.out
    (out / f"pid.rank{rank}").write_text(str(os.getpid()))
    log = (out / f"rank{rank}.log").open("a", buffering=1)
    os.dup2(log.fileno(), 2)
    sys.stderr = log
    if args.cpu:
        device, device_ids = torch.device("cpu"), None
        dist.init_process_group("gloo")
    else:
        device, device_ids = torch.device("cuda", local_rank), [local_rank]
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        dist.init_process_group("nccl", device_id=device)
    try:
        counts = {"all": 0}

        def counting(original):  # noqa: ANN001, ANN202
            def call(*a, **k):  # noqa: ANN002, ANN003, ANN202
                counts["all"] += 1
                return original(*a, **k)
            return call

        for name in COUNTED:
            if hasattr(dist, name):
                setattr(dist, name, counting(getattr(dist, name)))
        torch.manual_seed(0)
        random.seed(0)
        net = Net(args.width, args.blocks, args.norm)
        if args.arm == "planted" and rank == args.plant_rank:
            def plant(_module, _inputs, output):  # noqa: ANN001, ANN202
                return output if torch.is_grad_enabled() else output + args.plant_size
            net.blocks[args.plant_block].register_forward_hook(plant)  # before init, as a fault in the forward is
        if args.control == "collective":
            def gather(_module, _inputs):  # noqa: ANN001, ANN202
                if not torch.is_grad_enabled():  # the probe's forward: a collective where none may be
                    dist.all_reduce(torch.zeros(1, device=device))
            net.register_forward_pre_hook(gather)
        if args.norm == "sync":
            net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
        net = net.to(device)
        model = nn.parallel.DistributedDataParallel(net, device_ids=device_ids)
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

        def hook(state, bucket):  # noqa: ANN001, ANN202
            counts["all"] += 1
            return allreduce_hook(state, bucket)

        model.register_comm_hook(None, hook)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        fixed = torch.randn(args.batch, 8, generator=torch.Generator().manual_seed(1)).to(device)
        options: dict[str, Any] = {}
        if args.arm != "off":
            options = {"probe": fixed, "probe_every": args.probe_every, "replica_group": dist.group.WORLD,
                       "replica_probe": True}
        if args.endpoint:
            options["endpoint"] = args.endpoint
        session = tensorquill.init(model, run_id=args.run_id, sink=tensorquill.JsonlSink(out / f"{args.run_id}.rank{rank}.jsonl"),
                                   every=args.every, heartbeat_seconds=None, stack_seconds=None, **options)
        data = torch.Generator().manual_seed(100 + rank)
        steps: list[dict] = []
        state = None
        for step in range(args.steps):
            x = torch.randn(args.batch, 8, generator=data).to(device)
            y = torch.randn(args.batch, 4, generator=data).to(device)
            before = counts["all"]
            loss = ((model(x) - y) ** 2).mean()
            loss.backward()
            at = counts["all"]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started
            steps.append({"loss": float(loss.item()).hex(), "collectives": counts["all"] - before,
                          "in_optimizer_step": counts["all"] - at, "optimizer_step_seconds": seconds})
            if step == args.probe_every:  # the ordinary step after the first probe (step probe_every - 1)
                state = {
                    "parameters": {n: _cpu(p) for n, p in model.named_parameters()},
                    "buffers": {n: _cpu(b) for n, b in model.named_buffers()},
                    "grads": {n: _cpu(p.grad) for n, p in model.named_parameters() if p.grad is not None},
                    "optimizer": {str(i): _cpu(s) for i, s in enumerate(optimizer.state.values())},
                    "torch_rng": torch.get_rng_state(),
                    "random": repr(random.getstate()),
                }
            optimizer.zero_grad()
            launch_read = getattr(session, "_launch_read", None)
            if step == 0 and launch_read is not None:
                # The launch is read on a thread of its own from the end of the first step, and records carry null
                # until it returns, which the compare reads as not compared: wait for it (training is not touched).
                launch_read.done.wait(120)
        session.close()
        torch.save({"steps": steps, "state": state}, out / f"rank{rank}.pt")
        _write_json(out / f"facts.rank{rank}.json", {"rank": rank, "world_size": world, "arm": args.arm,
                                                     "device": str(device), "torch": torch.__version__,
                                                     "steps_taken": len(steps)})
        dist.barrier()
    finally:
        dist.destroy_process_group()
    return EXIT_PASS


# ---- the launches ---------------------------------------------------------------------------------


def worker_argv(args: argparse.Namespace, arm: str, out: Path, run_id: str, norm: str | None = None,
                control: str = "none") -> list[str]:
    argv = ["--out", str(out), "--arm", arm, "--run-id", run_id, "--norm", norm or args.norm, "--control", control,
            "--width", str(args.width), "--blocks", str(args.blocks), "--batch", str(args.batch),
            "--steps", str(args.steps), "--every", str(args.every), "--probe-every", str(args.probe_every),
            "--plant-rank", str(args.plant_rank), "--plant-block", str(args.plant_block),
            "--plant-size", repr(args.plant_size)]
    if args.cpu:
        argv.append("--cpu")
    if args.endpoint:
        argv += ["--endpoint", args.endpoint]
    return argv


def run_launch(script: Path, args: argparse.Namespace, name: str, run_id: str, norm: str | None = None,
               control: str = "none", arm: str | None = None) -> dict:
    """One launch of every rank into `--out`/`name`, and what it left: the launcher's status, each rank's facts, saved
    steps and state, and records."""
    import tensorquill

    out = args.out / name
    launcher = argparse.Namespace(out=out, nproc=args.nproc, timeout=args.timeout, cpu=args.cpu)
    status, left, text = fsdp_check.launch(script, launcher, worker_argv(args, arm or name, out, run_id, norm, control))
    ranks: dict[int, dict] = {}
    for r in range(args.nproc):
        saved = out / f"rank{r}.pt"
        path = out / f"{run_id}.rank{r}.jsonl"
        log = out / f"rank{r}.log"
        facts = out / f"facts.rank{r}.json"
        ranks[r] = {
            "saved": torch.load(saved, weights_only=False) if saved.exists() else None,
            "records": [x for x in tensorquill.load_records(path) if x.get("record") != "scalars"] if path.exists() else [],
            "facts": json.loads(facts.read_text(encoding="utf-8")) if facts.exists() else None,
            "log": log.read_text(errors="replace") if log.exists() else "",
        }
    return {"name": name, "run_id": run_id, "norm": norm or args.norm, "status": status, "left": left, "launcher": text,
            "ranks": ranks}


def ended(launch: dict, steps: int) -> bool:
    return launch["status"] == 0 and not launch["left"] and all(
        (r["facts"] or {}).get("steps_taken") == steps for r in launch["ranks"].values())


def where(launch: dict) -> str:
    tails = [f"rank {r}: {' / '.join(x['log'].strip().splitlines()[-3:])[-400:]}" for r, x in launch["ranks"].items()
             if x["log"].strip()]
    return (f"launch {launch['name']}: {'exit ' + str(launch['status']) if launch['status'] is not None else 'timed out'}"
            + ("; " + "; ".join(tails) if tails else ""))


def records_of(launch: dict) -> list[dict]:
    return [x for r in sorted(launch["ranks"]) for x in launch["ranks"][r]["records"]]


def differences(a: Any, b: Any, path: str = "") -> list[str]:
    """Where two saved states differ, bitwise."""
    if isinstance(a, torch.Tensor):
        same = (isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a.view(torch.uint8) if a.is_floating_point() else a,
                                b.view(torch.uint8) if b.is_floating_point() else b))
        return [] if same else [path]
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return [path]
        return [p for k in a for p in differences(a[k], b[k], f"{path}.{k}")]
    return [] if a == b else [path]


def training_differences(one: dict, other: dict) -> list[str]:
    """Where two launches' training differs on any rank: each step's loss and collectives, and the saved state."""
    found = []
    for r in sorted(one["ranks"]):
        a, b = one["ranks"][r]["saved"], other["ranks"][r]["saved"]
        if a is None or b is None:
            found.append(f"rank {r}: no saved steps")
            continue
        keep = ("loss", "collectives", "in_optimizer_step")
        steps = [i for i, (x, y) in enumerate(zip(a["steps"], b["steps"])) if any(x[k] != y[k] for k in keep)]
        if steps or len(a["steps"]) != len(b["steps"]):
            found.append(f"rank {r}: steps {steps[:5]} differ (loss or collectives)")
        state = differences(a["state"], b["state"])
        if state:
            found.append(f"rank {r}: the state after the step that follows the first probe differs at {state[:5]}")
    return found


# ---- the judgement --------------------------------------------------------------------------------


class Lines:
    """The PASS, FAIL, NOT PROVEN, NOT RUN and FINDING lines, printed as they come; `prefix` begins each text."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.failures: list[str] = []
        self.not_proven: list[str] = []
        self.prefix = ""

    def say(self, kind: str, text: str) -> None:
        text = self.prefix + text
        self.lines.append(f"{kind}: {text}")
        print(self.lines[-1], flush=True)
        if kind == "FAIL":
            self.failures.append(text)
        elif kind in ("NOT PROVEN", "NOT RUN"):  # either makes the run's status NOT PROVEN (exit 3)
            self.not_proven.append(text)

    def check(self, ok: bool, text: str) -> bool:
        self.say("PASS" if ok else "FAIL", text)
        return ok


def probe_steps(args: argparse.Namespace) -> list[int]:
    return list(range(args.probe_every - 1, args.steps, args.probe_every))


def spread(records: list[dict], step: int) -> dict[str, dict[str, float]]:
    """For each block at one probe step, the ranks' largest relative difference of `std` and of `abs_max`."""
    rows: dict[str, list[dict]] = {}
    for record in records:
        if record.get("step") == step and isinstance((record.get("replica_probe") or {}).get("blocks"), dict):
            for name, block in record["replica_probe"]["blocks"].items():
                rows.setdefault(name, []).append(block)
    out = {}
    for name, blocks in rows.items():
        out[name] = {}
        for key in ("std", "abs_max"):
            values = [float(b[key]) for b in blocks if isinstance(b.get(key), (int, float))]
            if len(values) >= 2:
                out[name][key] = (max(values) - min(values)) / max(abs(statistics.fmean(values)), 1e-300)
    return out


def judge_healthy(args: argparse.Namespace, launch: dict, lines: Lines, on_cpu: bool) -> dict:
    """(a): returns what the GPU run measures (also written into the verdict)."""
    from tensorquill import activation_compare as ac

    records = records_of(launch)
    entries = {e["step"]: e for e in ac.step_entries(records)}
    wanted = probe_steps(args)
    world = list(range(args.nproc))
    compared = [s for s in wanted if entries.get(s, {}).get("result") in ("agree", "differ")
                and entries[s].get("compared") == world]
    not_compared = {s: entries.get(s, {}).get("why", "no entry") for s in wanted if s not in compared}
    lines.check(not not_compared, f"healthy: every probe step {wanted} compared on ranks {world} "
                                  f"(not compared: {not_compared or 'none'})")
    found = ac.compare_probes(records)
    agree = [s for s in compared if entries[s]["result"] == "agree"]
    differ = {s: entries[s].get("blocks_differ") for s in compared if entries[s]["result"] == "differ"}
    lines.check(not found["incidents"], f"healthy: nothing raised ({len(found['incidents'])} incidents)")
    device = next((e.get("device") for e in entries.values() if e.get("device")), None)
    name = next((x.get("replica_probe", {}).get("device_name") for x in records if x.get("replica_probe")), None)
    lines.say("FINDING", f"healthy ranks' block signatures were bitwise equal at {len(agree)} of {len(compared)} "
                         f"compared probe steps, on {device}{f' ({name})' if name else ''}"
                         + (f"; differing blocks by step: {differ}" if differ else ""))
    spreads = {s: spread(records, s) for s in differ}
    for s, by_block in spreads.items():
        lines.say("FINDING", f"healthy step {s}: the ranks' largest relative difference of std and abs_max by block: "
                             + ", ".join(f"{b} std {v.get('std', 0):.3g} abs_max {v.get('abs_max', 0):.3g}"
                                         for b, v in by_block.items()))
    if on_cpu:
        lines.check(not differ, f"healthy on the CPU: no block differs (a difference here would be raised)")
    check = ac.kind_check(found)[0]
    want = "checked" if on_cpu else "unavailable"
    lines.check(check["value"] == want and (on_cpu or ac.NOT_MEASURED_WORDS in str(check.get("reason", ""))),
                f"healthy: the kind reads {want}"
                + ("" if on_cpu else " with the reason that bitwise equality on GPUs is not measured")
                + f" (reads {check['value']}{': ' + str(check.get('reason')) if check.get('reason') else ''})")
    timing: dict[str, Any] = {}
    for r, rank in launch["ranks"].items():
        if rank["saved"]:
            seconds = [s["optimizer_step_seconds"] for s in rank["saved"]["steps"]]
            probe = [seconds[s] for s in wanted if s < len(seconds)]
            other = [x for i, x in enumerate(seconds) if i not in wanted and i > 0]
            if probe and other:
                timing[str(r)] = {"probe_step_ms": statistics.median(probe) * 1e3,
                                  "other_step_ms": statistics.median(other) * 1e3}
    if timing:
        lines.say("FINDING", "optimizer.step() on a probe step against the others (median, ms): " + ", ".join(
            f"rank {r} {t['probe_step_ms']:.2f} against {t['other_step_ms']:.2f}" for r, t in timing.items()))
    return {"agree": agree, "differ": differ, "spread": spreads, "device": device, "device_name": name,
            "timing": timing, "kind": check}


def judge_planted(args: argparse.Namespace, launch: dict, lines: Lines, on_cpu: bool, healthy_differed: bool) -> None:
    """(b)."""
    from tensorquill import activation_compare as ac
    from tensorquill import evidence as ev

    records = records_of(launch)
    entries = {e["step"]: e for e in ac.step_entries(records)}
    wanted = probe_steps(args)
    planted = f"module.blocks.{args.plant_block}"
    expected = ({"verdict": "inconclusive", "why": "two_ranks"} if args.nproc == 2
                else {"verdict": "attributed", "outliers": [args.plant_rank]})
    wrong = {}
    for s in wanted:
        e = entries.get(s, {})
        named = e.get("blocks_differ") or []
        before = [f"module.blocks.{i}" for i in range(args.plant_block)]
        if (e.get("result") != "differ" or not named or named[0] != planted or any(b in named for b in before)
                or e.get("attribution") != expected):
            wrong[s] = {k: e.get(k) for k in ("result", "why", "blocks_differ", "attribution")}
    text = (f"planted: every probe step {wanted} differs from {planted} on, with attribution {expected}"
            f" (rank {args.plant_rank}, {args.plant_size:g} added to its block's output in the probe's forward only;"
            f" wrong: {wrong or 'none'})")
    if wrong and healthy_differed and not on_cpu:
        lines.say("NOT PROVEN", text + "; the healthy ranks already differed here")
    else:
        lines.check(not wrong, text)
    found = ac.compare_probes(records)
    incidents = found["incidents"]
    if on_cpu:
        got = [(i.get("kind"), i.get("step"), i.get("last_step"), i.get("steps"), i.get("attribution")) for i in incidents]
        want = [(ac.KIND, wanted[0], wanted[-1], len(wanted), expected)]
        lines.check(got == want, f"planted on the CPU: one {ac.KIND} over the probe steps (got {got})")
    else:
        only = all(entries.get(s, {}).get("evidence_only") for s in wanted)
        lines.check(not incidents and only, f"planted on {entries.get(wanted[0], {}).get('device')}: nothing raised "
                                            f"({len(incidents)} incidents) and every entry kept as evidence only ({only})")
    drift = ev.compare_replicas(records)["replica_drift"]
    lines.check(drift == [], f"planted: replica_drift raises nothing, the weights being equal ({len(drift)} incidents)")


def judge_training(args: argparse.Namespace, script: Path, off: dict, healthy: dict, lines: Lines) -> None:
    """(c), running `off` again when the first pair differs."""
    in_step = {r: [s["in_optimizer_step"] for s in x["saved"]["steps"]] for r, x in healthy["ranks"].items()
               if x["saved"]}
    there = ", ".join(f"rank {r}: {sum(v)}" for r, v in in_step.items())
    lines.check(len(in_step) == args.nproc and all(not any(v) for v in in_step.values()),
                f"probe: no collective inside optimizer.step(), where the probe runs, on any step of any rank "
                f"(collectives there, by rank: {there})")
    found = training_differences(off, healthy)
    if not found:
        lines.check(True, "probe: every step's loss (bitwise) and collectives on every rank, and the state after the step "
                          "that follows the first probe, are those of the run with no probe")
        return
    again = run_launch(script, args, f"{off['name']}-again", off["run_id"] + "-again", norm=off.get("norm"), arm="off")
    if not ended(again, args.steps):
        lines.check(False, f"probe: the second run with no probe did not end: {where(again)}")
        return
    repeat = training_differences(off, again)
    text = f"probe: training with the probe differs from training without it: {found[:4]}"
    if repeat:
        lines.say("NOT PROVEN", text + f"; but two runs with no probe differ too ({repeat[:4]}): training is not "
                                       "bitwise repeatable here")
    else:
        lines.check(False, text + "; two runs with no probe are equal")


def judge_server(args: argparse.Namespace, launch: dict, lines: Lines) -> None:
    """The judge's `replica.probe` in the store against the files' result for one launch."""
    from tensorquill import activation_compare as ac
    from tensorquill import evidence as ev

    local = ac.status_section(ac.compare_probes(records_of(launch)))
    path = args.store / "runs" / launch["run_id"] / "watchdog.json"
    deadline = time.monotonic() + args.server_wait
    got = None

    def steps(found: dict) -> Any:
        return (found.get("steps") or {}).get("count")

    while time.monotonic() < deadline:
        got = ((ev.read_watchdog(path) or {}).get("replica") or {}).get("probe")
        if isinstance(got, dict) and steps(got) == steps(local):
            break
        time.sleep(0.2)

    def summary(found: Any) -> dict:
        if not isinstance(found, dict):
            return {"probe": found}
        return {
            "steps": steps(found),
            "agree": (found.get("agree") or {}).get("count"),
            "differ": (found.get("differ") or {}).get("count"),
            "not_compared": (found.get("not_compared") or {}).get("count"),
            "incidents": [(i.get("kind"), i.get("step"), i.get("steps"), i.get("attribution"))
                          for i in found.get("incidents") or []],
            "kind": ac.kind_check(found)[0]["value"],
        }

    ours, theirs = summary(local), summary(got)
    lines.check(ours == theirs, f"server, launch {launch['name']}: the judge's replica.probe in {path} holds what the "
                                f"files give ({theirs} against {ours})")


def judge(args: argparse.Namespace, script: Path, launches: dict[str, dict]) -> int:
    lines = Lines()
    on_cpu = bool(args.cpu)
    document: dict[str, Any] = {"check": "activation_compare", "world_size": args.nproc, "torch": torch.__version__,
                                "cpu": on_cpu, "norm": args.norm, "steps": args.steps, "probe_every": args.probe_every,
                                "plant": {"rank": args.plant_rank, "block": args.plant_block, "size": args.plant_size},
                                "launches": {n: x["run_id"] for n, x in launches.items()}}
    for name, launch in launches.items():
        if not lines.check(ended(launch, args.steps), f"launch {name}: every rank trained all {args.steps} steps and "
                                                      f"ended ({where(launch)})"):
            return _finish(args.out, document, lines)
    measured = judge_healthy(args, launches["healthy"], lines, on_cpu)
    document["healthy"] = measured
    judge_planted(args, launches["planted"], lines, on_cpu, bool(measured["differ"]))
    judge_training(args, script, launches["off"], launches["healthy"], lines)
    if args.endpoint:
        for name in ("healthy", "planted"):
            judge_server(args, launches[name], lines)
    return _finish(args.out, document, lines)


def _finish(out: Path, document: dict, lines: Lines) -> int:
    return fsdp_check._finish(out, document, lines.lines, lines.failures, lines.not_proven)


# ---- arguments ------------------------------------------------------------------------------------


def parser(description: str = __doc__) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="new directory for the run")
    p.add_argument("--nproc", type=int, default=2, help="ranks the driver starts (one per GPU)")
    p.add_argument("--cpu", action="store_true", help="Gloo ranks on the CPU")
    p.add_argument("--norm", choices=NORMS, default="layer", help="the layer inside each block")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--every", type=int, default=4, help="steps between transfers to the CPU")
    p.add_argument("--probe-every", type=int, default=4)
    p.add_argument("--plant-rank", type=int, help="the rank whose block output is changed (default: the last)")
    p.add_argument("--plant-block", type=int, default=1)
    p.add_argument("--plant-size", type=float, default=1e-3, help="added to that block's output in the probe's forward")
    p.add_argument("--run-id", help="the runs' ID prefix (default: a new one)")
    p.add_argument("--endpoint", help="a server's Flight endpoint: every launch also streams, and the judge's result "
                                      "is checked (needs --store)")
    p.add_argument("--store", type=Path, help="that server's store")
    p.add_argument("--server-wait", type=float, default=120.0, help="seconds to wait for the judge's result")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds the driver waits for each launch's ranks")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--arm", choices=("off", "healthy", "planted"), default="healthy", help=argparse.SUPPRESS)
    p.add_argument("--control", choices=("none", "collective"), default="none",
                   help="collective: an all-reduce in the healthy launch's probe forward, which the probe checks must "
                        "catch (must end in FAIL)")
    return p


def _usage(p: argparse.ArgumentParser, text: str) -> int:
    p.print_usage(sys.stderr)
    print(f"{Path(sys.argv[0]).name}: error: {text}", file=sys.stderr)
    return EXIT_USAGE


def validate(p: argparse.ArgumentParser, args: argparse.Namespace) -> int | None:
    """Exit status 2 with the reason when the arguments or this machine cannot run the form asked for, else None."""
    if args.nproc < 2:
        return _usage(p, "--nproc must be 2 or more: one rank has no peer to compare with")
    if args.plant_rank is None:
        args.plant_rank = args.nproc - 1
    if not 0 <= args.plant_rank < args.nproc:
        return _usage(p, "--plant-rank must name one of the --nproc ranks")
    if not 0 <= args.plant_block < args.blocks:
        return _usage(p, "--plant-block must name a block below --blocks")
    if not args.probe_every < args.steps:
        return _usage(p, "--probe-every must be below --steps: the state is saved after the first probe's next step")
    if bool(args.endpoint) != bool(args.store):
        return _usage(p, "--endpoint and --store go together")
    if not args.cpu and torch.cuda.device_count() < args.nproc:
        return _usage(p, f"{args.nproc} CUDA GPUs are needed ({torch.cuda.device_count()} found); use --cpu for Gloo "
                         "ranks on the CPU")
    if args.out.exists() and any(args.out.iterdir()):
        return _usage(p, f"{args.out} is not empty; choose a new --out")
    if not args.cpu:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # for use_deterministic_algorithms on the ranks
    args.run_id = args.run_id or f"activation-compare-{secrets.token_hex(4)}"
    return None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = parser()
    args = p.parse_args(argv)
    if args.worker:
        return worker(args)
    problem = validate(p, args)
    if problem is not None:
        return problem
    args.out.mkdir(parents=True, exist_ok=True)
    script = Path(__file__)
    # `--control collective` (for the script's own tests) makes the healthy launch's probe forward a collective.
    launches = {name: run_launch(script, args, name, f"{args.run_id}-{name}",
                                 control=args.control if name == "healthy" else "none")
                for name in ("off", "healthy", "planted")}
    return judge(args, script, launches)


if __name__ == "__main__":
    sys.exit(main())
