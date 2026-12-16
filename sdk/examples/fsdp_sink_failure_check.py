"""What happens on FSDP when one rank's sink fails part way, with `probe=` set: under FSDP2 every rank runs the probe at
the same steps, the rank whose capture stopped too (it records nothing), and under FSDP1 the probe is off, so its
callback is never entered on any rank; either way the rank whose capture stopped cannot leave a collective unmatched.

Every rank trains `fsdp_check.py`'s residual model, sharded the way `fsdp_check.py` shards it (`--arm fsdp2`:
`fully_shard` per block; `--arm fsdp1`: `FullyShardedDataParallel(use_orig_params=True)`, one unit per block), under a
session with `probe=` a callable and `tensorquill.JsonlSink`'s own file. On `--fail-rank` the sink raises an
`OSError` once it is handed a record of step `--fail-step` or later. Python's RuntimeWarnings are errors on every
rank, so a warning of the capture that raised into training would stop that rank. It fails unless:

- under FSDP2, the probe callback was entered at every `--probe-every`-th step on every rank, the failed one too;
  otherwise it was never entered, on any rank (it leaves a marker file and raises if it is);
- the launcher (`torch.distributed.run`, which ends nonzero when any rank does) ended with status 0 inside
  `--timeout`, and every rank reached the last thing it does (it writes `ended.rank<r>.json`);
- every rank trained all `--steps` steps and closed its session;
- each healthy rank's file holds steps 0 to `--steps` - 1, with its end marker (`<file>.end.json`, outcome
  `closed`, the file's size), and, under FSDP2, the probe's results at each of those steps; under FSDP1 its first
  record says the probe is off because the model is sharded;
- the failed rank's file holds no record of `--fail-step` or later and has no end marker but its stop notice
  (`<file>.stop.json`), and its own stderr says `TensorQuill stopped capturing` exactly once.

`tests/test_fsdp_probe_guard.py` holds the same rule on two Gloo ranks of the CPU with a sink of its own that has no
file; this adds the end markers (`JsonlSink`), a rank count, failure step and failed rank to choose, and NCCL ranks on
GPUs, which no run has tried. `--arm ddp` is the control: the same model under `DistributedDataParallel`, where the
probe runs on the module inside the wrapper, so the first check must fail (exit 1). The probe on every rank of a model
FSDP2 shards, and its off-switch under FSDP1, are the things this shows on GPUs; what a CPU run shows is the script and
the rule over Gloo.

    python examples/fsdp_sink_failure_check.py --nproc 2 --arm fsdp2 --out runs/fsdp-sink-2
    python examples/fsdp_sink_failure_check.py --nproc 8 --arm fsdp1 --fail-rank 5 --out runs/fsdp-sink-8
    python examples/fsdp_sink_failure_check.py --cpu --nproc 2 --arm fsdp1 --out runs/fsdp-sink-cpu   # Gloo, CPU

Writes, under `--out`: `fsdp-sink-failure.rank<r>.jsonl` and its end marker, `rank<r>.log` (each rank's stderr),
`facts.rank<r>.json`, `ended.rank<r>.json`, `launcher.log` and `verdict.json`. The driver must be run itself, not
under `torchrun`: it reads the launcher's status, which no rank can. Exit status: 0 PASS, 1 FAIL, 2 bad arguments or a missing
requirement.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fsdp_check  # noqa: E402

EXIT_PASS, EXIT_FAIL, EXIT_USAGE = fsdp_check.EXIT_PASS, fsdp_check.EXIT_FAIL, fsdp_check.EXIT_USAGE
RUN_ID = "fsdp-sink-failure"
ARMS = ("fsdp2", "fsdp1", "ddp")
STOPPED = "TensorQuill stopped capturing"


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
    # This rank's stderr, warnings among it, in a file of its own: torchrun's log mixes the ranks.
    log = (out / f"rank{rank}.log").open("a", buffering=1)
    os.dup2(log.fileno(), 2)
    sys.stderr = log
    warnings.filterwarnings("error", category=RuntimeWarning)
    if args.cpu:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    else:
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    try:
        torch.manual_seed(0)  # the same weights on every rank
        model: nn.Module = fsdp_check.Net(args.dim, args.blocks).to(device)
        if args.arm == "ddp":
            model = nn.parallel.DistributedDataParallel(model, device_ids=None if args.cpu else [local_rank])
        else:
            model = fsdp_check._shard(model, args.arm, device, world)
        fixed = torch.randn(args.batch, args.seq, args.dim, generator=torch.Generator().manual_seed(7)).to(device)
        entered = {"n": 0}
        marker = out / f"probe-entered.rank{rank}"

        def probe(m: nn.Module) -> torch.Tensor:
            entered["n"] += 1
            with marker.open("a") as f:
                f.write("entered\n")
            if args.arm == "fsdp1":
                raise AssertionError("the probe callback was entered on a model FSDP1 shards")
            return m(fixed)

        class FailingSink(tensorquill.JsonlSink):
            """`JsonlSink`, whose write raises on the failing rank once a record of the failure step comes."""

            def write(self, records: list) -> None:
                if rank == args.fail_rank and any(r.get("step", -1) >= args.fail_step for r in records):
                    raise OSError(f"planted: the sink of rank {rank} fails from step {args.fail_step}")
                super().write(records)

        jsonl = out / f"{RUN_ID}.rank{rank}.jsonl"
        session = tensorquill.init(model, run_id=RUN_ID, sink=FailingSink(jsonl), every=args.every, probe=probe,
                                   probe_every=args.probe_every, heartbeat_seconds=None, stack_seconds=None)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        data = torch.Generator().manual_seed(100 + rank)
        steps_taken = 0
        for _ in range(args.steps):
            x = torch.randn(args.batch, args.seq, args.dim, generator=data).to(device)
            y = torch.randn(args.batch, args.seq, args.dim, generator=data).to(device)
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            steps_taken += 1
        session.close()
        _write_json(out / f"facts.rank{rank}.json", {
            "rank": rank, "world_size": world, "arm": args.arm, "device": str(device), "torch": torch.__version__,
            "steps_taken": steps_taken, "probe_entered": entered["n"], "closed": True, "at": time.time(),
        })
        dist.barrier()
    finally:
        dist.destroy_process_group()
    # The last thing this rank does: the driver reads it beside the launcher's status, which is where an exit after
    # this (a nonzero one included) shows.
    _write_json(out / f"ended.rank{rank}.json", {"rank": rank, "at": time.time()})
    if args.end_with and args.end_with[0] == rank:
        os._exit(args.end_with[1])  # for the script's own tests: a rank that ends nonzero after training
    return EXIT_PASS


def judge(args: argparse.Namespace, world: int, status: int | None, left: list[int]) -> int:
    """The verdict from the files the ranks wrote, with the launcher's exit status (None when it was ended at
    `--timeout`) and the processes still alive after it was ended."""
    import tensorquill
    from tensorquill.sink import END_MARKER, end_marker_path, stop_notice_path

    out: Path = args.out
    lines: list[str] = []
    failures: list[str] = []

    def check(ok: bool, text: str) -> bool:
        lines.append(f"{'PASS' if ok else 'FAIL'}: {text}")
        print(lines[-1], flush=True)
        if not ok:
            failures.append(text)
        return ok

    facts: dict[int, dict] = {}
    for r in range(world):
        try:
            facts[r] = json.loads((out / f"facts.rank{r}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    entered = {r: len((out / f"probe-entered.rank{r}").read_text().splitlines())
               if (out / f"probe-entered.rank{r}").exists() else 0 for r in range(world)}
    due = len(range(args.probe_every - 1, args.steps, args.probe_every))
    logs = {r: (out / f"rank{r}.log").read_text(errors="replace") if (out / f"rank{r}.log").exists() else ""
            for r in range(world)}
    document: dict = {"check": "fsdp_sink_failure", "arm": args.arm, "world_size": world, "steps": args.steps,
                      "fail_rank": args.fail_rank, "fail_step": args.fail_step, "torch": torch.__version__,
                      "cpu": bool(args.cpu), "ranks": {}}

    ended = [r for r in range(world) if (out / f"ended.rank{r}.json").exists()]
    check(status == 0 and not left and ended == list(range(world)),
          f"the launcher and every rank ended with status 0 inside {args.timeout:g} s (launcher: "
          f"{'timed out' if status is None else f'status {status}'}{f', left running: {left}' if left else ''}; "
          f"ranks that reached their end: {ended})")
    if args.arm == "fsdp2":
        check(all(n == due for n in entered.values()),
              f"the probe callback was entered at each of the {due} probe steps on every rank (times by rank: {entered})")
    else:
        check(not any(entered.values()) and all(f.get("probe_entered") == 0 for f in facts.values()),
              f"the probe callback was never entered (entered on ranks {[r for r, e in entered.items() if e] or 'none'})")
    taken = {r: facts[r]["steps_taken"] if r in facts else None for r in range(world)}
    check(all(t == args.steps for t in taken.values()),
          f"every rank trained all {args.steps} steps and closed its session (steps by rank: {taken})")
    for r in range(world):
        path = out / f"{RUN_ID}.rank{r}.jsonl"
        records = [x for x in tensorquill.load_records(path) if x.get("record") != "scalars"] if path.exists() else []
        steps = [x.get("step") for x in records]
        marker_path = end_marker_path(path)
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            marker = None
        said = logs[r].count(STOPPED)
        document["ranks"][str(r)] = {"steps": steps, "end_marker": marker, "stopped_said": said,
                                     "first_probe_note": (records[0].get("probe") if records else None),
                                     "probe_steps": [x.get("step") for x in records if "probe" in x],
                                     "probe_entered": entered[r]}
        if r == args.fail_rank:
            late = [s for s in steps if isinstance(s, int) and s >= args.fail_step]
            stopped = stop_notice_path(path).exists()
            check(marker is None and stopped and not late and said == 1,
                  f"rank {r}, whose sink failed: no end marker ({'none' if marker is None else 'one is there'}) and its "
                  f"stop notice there ({stopped}), no record of step {args.fail_step} or later ({late or 'none'}; steps "
                  f"written {steps}), and '{STOPPED}' said once on its stderr (said {said})")
        else:
            note = (records[0].get("probe") or {}).get("not_run", "") if records else ""
            whole = (marker is not None and marker.get("marker") == END_MARKER and marker.get("outcome") == "closed"
                     and marker.get("records_bytes") == path.stat().st_size)
            ran = [x.get("step") for x in records if "probe" in x and not {"not_run", "error"} & set(x["probe"])]
            probed = ran == list(range(args.probe_every - 1, args.steps, args.probe_every))
            sharded = "shard" in note
            asked = ("" if args.arm == "ddp" else
                     f", and the probe's results at steps {ran}" if args.arm == "fsdp2" else
                     f", and its first record says the probe is off on a sharded model ({note!r})")
            probe_ok = args.arm == "ddp" or (probed if args.arm == "fsdp2" else sharded)
            check(steps == list(range(args.steps)) and whole and said == 0 and probe_ok,
                  f"rank {r}: steps 0..{args.steps - 1} written ({len(steps)} records), its end marker closed and "
                  f"of the file's size ({'yes' if whole else marker}), nothing said of a stop ({said}){asked}")
    if failures:
        for r in range(world):
            tail = " / ".join(logs[r].strip().splitlines()[-4:])[-600:]
            if tail:
                print(f"  rank {r} stderr tail: {tail}", flush=True)
    return fsdp_check._finish(out, document, lines, failures, [])


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="new directory for the run")
    p.add_argument("--arm", choices=ARMS, default="fsdp2", help="ddp is the control: the probe is entered there")
    p.add_argument("--nproc", type=int, default=2, help="ranks the driver starts (one per GPU)")
    p.add_argument("--cpu", action="store_true", help="Gloo ranks on the CPU, for checking the script")
    p.add_argument("--fail-rank", type=int, default=1)
    p.add_argument("--fail-step", type=int, default=5, help="the failing rank's sink raises from this step's record on")
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=4)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--every", type=int, default=2, help="steps between transfers to the CPU")
    p.add_argument("--probe-every", type=int, default=4)
    p.add_argument("--timeout", type=float, default=300.0, help="seconds the driver waits for the ranks")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--end-with", type=lambda text: tuple(int(x) for x in text.split(":", 1)), help=argparse.SUPPRESS)
    return p


def _usage(p: argparse.ArgumentParser, text: str) -> int:
    p.print_usage(sys.stderr)
    print(f"{Path(__file__).name}: error: {text}", file=sys.stderr)
    return EXIT_USAGE


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = parser()
    args = p.parse_args(argv)
    if not 0 < args.fail_step < args.steps:
        return _usage(p, "--fail-step must be after step 0 and before --steps")
    if args.probe_every > args.fail_step:
        return _usage(p, "--probe-every must not be past --fail-step: a probe is due before the sink fails")
    if args.worker:
        return worker(args)
    if "WORLD_SIZE" in os.environ:
        return _usage(p, "run the driver itself, not under torchrun: it starts the ranks and reads every rank's exit "
                         "status, which a rank cannot")
    if args.nproc < 2:
        return _usage(p, "--nproc must be 2 or more")
    if not 0 <= args.fail_rank < args.nproc:
        return _usage(p, "--fail-rank must name one of the --nproc ranks")
    if not args.cpu and torch.cuda.device_count() < args.nproc:
        return _usage(p, f"{args.nproc} CUDA GPUs are needed ({torch.cuda.device_count()} found); use --cpu for Gloo "
                         "ranks on the CPU")
    if args.cpu and args.arm == "fsdp2":
        stream = getattr(getattr(torch, "cpu", None), "Stream", None)
        if stream is None or not hasattr(stream, "record_event"):
            return _usage(p, f"FSDP2 on the CPU needs PyTorch 2.7 or later (torch.cpu.Stream.record_event); this is "
                             f"{torch.__version__}")
    if args.out.exists() and any(args.out.iterdir()):
        return _usage(p, f"{args.out} is not empty; choose a new --out")
    # Not `fsdp_check.drive`, which fails only a launch that timed out: here the launcher's status is judged too.
    status, left, _ = fsdp_check.launch(Path(__file__), args, argv)
    return judge(args, args.nproc, status, left)


if __name__ == "__main__":
    sys.exit(main())
