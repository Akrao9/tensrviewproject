"""One rank of the two-rank probe tests (`test_fsdp_probe_guard.py`, `test_probe_on_a_model_sharded_across_ranks.py`):
a small model, sharded or not, trained over Gloo on the CPU with `probe=` set, and by default on rank 1 a sink that fails
from step 5.

    RANK=0 WORLD_SIZE=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=... \
        python fsdp_probe_worker.py --flavor fsdp2|fsdp1|fsdp1-inner|none|global --out DIR [options]

It leaves, in DIR: `rank<r>.trace` (one line per stage, so the test can say where a rank was), `rank<r>.jsonl` (the
records its sink was handed), `probe-entered.rank<r>` (a line each time the probe callback is entered),
`rank<r>.phases` (each phase the session gave its heartbeat, with the time, and each probe's start and end),
`rank<r>.params.pt` (the whole parameters at the end, with `--save`) and `rank<r>.rng.pt` (a draw from each random
stream at the end). Under FSDP1 the callback raises: the probe stays off there, and a probe entered there is the
failure the test is about. `--flavor global` is one process (WORLD_SIZE 1) training the unsharded model on both ranks'
batches at once, the one-rank run the sharded probes are compared with.

Exit status 77 with one line on stderr when this PyTorch cannot shard the model, or run one forward and backward of
it, on the CPU (tried before TensorQuill is started).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

import tensorquill

EVERY = 2


def shard(model: nn.Module, flavor: str, mixed: bool = False) -> nn.Module:
    if flavor == "fsdp2":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mesh = init_device_mesh("cpu", (dist.get_world_size(),))  # the default mesh picks MPS on a Mac
        options = {"mesh": mesh}
        if mixed:
            options["mp_policy"] = MixedPrecisionPolicy(param_dtype=torch.bfloat16, output_dtype=torch.float32)
        for layer in model:
            if isinstance(layer, nn.Linear):
                fully_shard(layer, **options)
        fully_shard(model, **options)
        return model
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.wrap import ModuleWrapPolicy

    if flavor == "fsdp1-inner":
        # One wrapper around the whole model, and TensorQuill is given the module inside it: what
        # Lightning's FSDP strategy does with no wrap policy (the wrapper is outside the
        # LightningModule its callback passes to `init`).
        return FSDP(model, device_id=torch.device("cpu"), use_orig_params=True)

    # A unit per layer inside the root's: nested FSDP wrappers, as Lightning's wrap of the blocks makes.
    return FSDP(model, device_id=torch.device("cpu"), use_orig_params=True, auto_wrap_policy=ModuleWrapPolicy({nn.Linear}))


class FailingStore:
    """The process group's store as rank 1 sees it, by `mode`: every call raises (`fails`), every read
    (`reads-fail`), every read after the first (`reads-fail-later`), the reads after the first for one second and
    then none (`reads-fail-for-a-while`), only `compare_set` (`verdict-fails`), or each `set` lands two seconds
    late (`set-lands-late`, which a bounded wait shorter than that gives up on before it lands)."""

    READS = ("get", "wait", "check", "compare_set", "add", "multi_get")

    def __init__(self, inner, mode: str) -> None:
        self.inner, self.mode, self.reads, self.since = inner, mode, 0, None

    def __getattr__(self, name):
        real = getattr(self.inner, name)
        if not callable(real):
            return real

        def call(*args, **kwargs):
            keys = args[0] if args and isinstance(args[0], list) else args[:1]
            if not any(str(key).startswith("tensorquill/probe/") for key in keys):
                return real(*args, **kwargs)  # only the probe's exchange is planted, not the run's own keys
            if self.mode == "fails":
                raise RuntimeError("planted: the store cannot be reached")
            if name in self.READS:
                self.reads += 1
                if self.reads == 2:
                    self.since = time.monotonic()
                failing = {"reads-fail": True, "reads-fail-later": self.reads > 1,
                           "reads-fail-for-a-while": self.reads > 1 and time.monotonic() - self.since < 1.0,
                           "verdict-fails": name == "compare_set"}.get(self.mode, False)
                if failing:
                    raise RuntimeError("planted: the store cannot be read")
            if name == "set" and self.mode == "set-lands-late":
                time.sleep(2.0)
            return real(*args, **kwargs)
        return call


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flavor", choices=["fsdp2", "fsdp1", "fsdp1-inner", "none", "global"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--probe-every", type=int, default=4)
    parser.add_argument("--stop-at", type=int, default=5, help="rank 1's sink fails from this step; -1: never")
    parser.add_argument("--replica-probe", action="store_true", help="also replica_probe=True, the world as the replica group")
    parser.add_argument("--no-probe", action="store_true", help="run without probe= on every rank")
    parser.add_argument("--rank1-probe-every", type=int, default=None, help="another probe_every on rank 1")
    parser.add_argument("--rank1-no-probe", action="store_true", help="no probe= on rank 1")
    parser.add_argument("--rank1-no-init", action="store_true", help="rank 1 never calls tensorquill.init")
    parser.add_argument("--rank1-store", default=None, choices=[
        "fails", "reads-fail", "reads-fail-later", "reads-fail-for-a-while", "verdict-fails", "set-lands-late"])
    parser.add_argument("--rank1-wait", type=float, default=None, help="another wait at init on rank 1, in seconds")
    parser.add_argument("--rank1-init-raises", action="store_true",
                        help="rank 1's init raises at the end of making its session, before it returns")
    parser.add_argument("--raise", dest="raise_where", choices=["before", "inside", "after"], default=None,
                        help="rank 1's probe raises at its second probe step, before, inside or after the model's forward")
    parser.add_argument("--rank1-slow", type=float, default=0.0, help="rank 1 sleeps this long before each probe step's optimizer step")
    parser.add_argument("--eval-and-save", action="store_true", help="an evaluation forward and a state_dict() right after each probe step")
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--stepping", choices=("auto", "manual", "record", "scaler", "two"), default="auto",
                        help="automatic steps, session.step(), session.record_step(), a GradScaler, or two optimizers")
    parser.add_argument("--rank1-start-step", type=int, default=None, help="another start_step on rank 1")
    parser.add_argument("--slow-sink", type=float, default=0.0, help="each sink write sleeps this long first")
    parser.add_argument("--rank1-sink-fails-in-probe", action="store_true",
                        help="rank 1's sink fails on a write made while its first probe runs, which waits 1 s for one")
    parser.add_argument("--rank1-commit-raises-at", type=int, default=None,
                        help="on rank 1 the session's step end raises at this step, before it counts it")
    parser.add_argument("--wait", type=float, default=None, help="the probe options' wait at init, in seconds")
    parser.add_argument("--bf16", action="store_true",
                        help="FSDP2 with MixedPrecisionPolicy(param_dtype=bfloat16, output_dtype=float32)")
    parser.add_argument("--probe-form", choices=("callable", "tensor", "mapping"), default="callable",
                        help="probe= as the callable, the fixed batch, or a mapping of it by keyword")
    parser.add_argument("--rank1-stop-in-probe", action="store_true",
                        help="rank 1's probe callable stops capture with session.stop(error) in its first probe")
    parser.add_argument("--rank1-nonfinite-at", type=int, default=None,
                        help="rank 1's batch holds an inf at this step, so a GradScaler skips that update")
    parser.add_argument("--rank1-own-error-at", type=int, default=None,
                        help="rank 1's own code raises at this step and it stops capture with session.stop(error)")
    parser.add_argument("--rank1-close-at", type=int, default=None,
                        help="rank 1 closes its session at the start of this step and trains on")
    parser.add_argument("--reopen-at", type=int, default=None,
                        help="every rank closes its session at the start of this step and opens a new one on the model")
    parser.add_argument("--rank1-reopen-raises", action="store_true",
                        help="rank 1's init of the new session raises at the end of making it, and rank 1 trains on")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--attention-reader", action="store_true",
                        help="a last layer of attention through a kernel of the tests' own, and an attention reader")
    parser.add_argument("--rank1-reader-refuses", action="store_true", help="rank 1's attention reader cannot switch")
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    trace = (args.out / f"rank{rank}.trace").open("a", buffering=1)
    phases = (args.out / f"rank{rank}.phases").open("a", buffering=1)

    def say(text: str) -> None:
        trace.write(f"{time.time():.3f} {text}\n")

    dist.init_process_group("gloo")
    torch.manual_seed(0)
    random.seed(0)
    model: nn.Module = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))
    readers = {}
    if args.attention_reader:
        from _attention_kernels import KernelReader, OwnKernel

        class RowAttention(nn.Module):
            """Each row as a sequence of its own, of one head over its four values as four tokens, through `OwnKernel`;
            no row attends to another, so the model's output for a row does not depend on the batch it is in."""

            def __init__(self) -> None:
                super().__init__()
                self.kernel = OwnKernel()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                tokens = x.view(x.shape[0], 1, x.shape[1], 1)
                return x + self.kernel(tokens, tokens, tokens).reshape(x.shape)

        class Refusing(KernelReader):
            def switch(self, module, unread):
                raise RuntimeError("planted: rank 1's reader cannot switch")

        model.append(RowAttention())
        readers = {"attention_readers": [Refusing() if rank == 1 and args.rank1_reader_refuses else KernelReader()]}
    if args.flavor not in ("none", "global"):
        try:
            model = shard(model, args.flavor, mixed=args.bf16)
            # One training forward and backward before TensorQuill is there, the same on every rank:
            # PyTorch 2.6's FSDP2 raises in its first forward on the CPU (its CPU stream has no
            # `record_event`), which is PyTorch's and not what this test is about. Its gradients are dropped.
            model(torch.zeros(2, 16)).sum().backward()
            model.zero_grad()
        except Exception as error:  # noqa: BLE001
            print(f"cannot train a sharded model on the CPU with {args.flavor} on PyTorch {torch.__version__}: {error!r}", file=sys.stderr)
            return 77
    say(f"model ready ({args.flavor})")
    params = list(model.parameters())
    optimizers = ([torch.optim.SGD(params[: len(params) // 2], lr=0.01), torch.optim.SGD(params[len(params) // 2:], lr=0.01)]
                  if args.stepping == "two" else [torch.optim.SGD(params, lr=0.01)])
    scaler = torch.amp.GradScaler("cpu", init_scale=1.0) if args.stepping == "scaler" else None

    in_probe, written_in_probe = [False], [False]

    class Heartbeat:
        def set_phase(self, phase: str) -> None:
            phases.write(f"{time.time():.6f} phase {phase}\n")

        def stop_capture(self, reason: str, step=None) -> None:
            phases.write(f"{time.time():.6f} stopped {reason}\n")

        def close(self) -> None:
            pass

    class Sink:
        """Writes what it is handed; on rank 1 it raises once a record of step `--stop-at` or later comes."""

        def __init__(self, mode: str = "w") -> None:
            self.file = (args.out / f"rank{rank}.jsonl").open(mode, buffering=1)
            self.heartbeat = Heartbeat()

        def write(self, records: list[dict]) -> None:
            time.sleep(args.slow_sink)
            if rank == 1 and in_probe[0]:
                written_in_probe[0] = True
                raise OSError("planted: the sink fails on rank 1 while its probe runs")
            if rank == 1 and args.stop_at >= 0 and any(r.get("step", -1) >= args.stop_at for r in records):
                raise OSError("planted: the sink fails on rank 1")
            for record in records:
                self.file.write(json.dumps(record, default=str) + "\n")

        def close(self) -> None:
            self.file.close()

    fixed = torch.randn(4, 16, generator=torch.Generator().manual_seed(1))
    probes = [0]

    def probe(m: nn.Module) -> torch.Tensor:
        with (args.out / f"probe-entered.rank{rank}").open("a") as marker:
            marker.write("entered\n")
        if args.flavor in ("fsdp1", "fsdp1-inner"):
            raise AssertionError("the probe callback was entered on a model FSDP1 shards")
        probes[0] += 1
        phases.write(f"{time.time():.6f} probe {probes[0]} start\n")
        planted = rank == 1 and probes[0] == 2 and args.raise_where is not None
        if rank == 1 and probes[0] == 1 and args.rank1_stop_in_probe:
            session.stop(RuntimeError("planted: rank 1 stops capture from inside its probe"))
            phases.write(f"{time.time():.6f} stopped in probe\n")
        if rank == 1 and probes[0] == 1 and args.rank1_sink_fails_in_probe:
            in_probe[0] = True
            waited = time.monotonic()
            while not written_in_probe[0] and time.monotonic() - waited < 1.0:
                time.sleep(0.01)
            in_probe[0] = False
            phases.write(f"{time.time():.6f} sink failed in probe {written_in_probe[0]}\n")
        try:
            if planted and args.raise_where == "before":
                raise RuntimeError("planted: the probe raises before the forward")
            if planted and args.raise_where == "inside":
                def boom(_module, _inputs):
                    raise RuntimeError("planted: the probe raises inside the forward")
                handle = m[2].register_forward_pre_hook(boom)
                try:
                    return m(fixed)
                finally:
                    handle.remove()
            out = m(fixed)
            if args.bf16:
                phases.write(f"{time.time():.6f} probe {probes[0]} output {str(out.dtype).removeprefix('torch.')}\n")
            if planted and args.raise_where == "after":
                raise RuntimeError("planted: the probe raises after the forward")
            return out
        finally:
            phases.write(f"{time.time():.6f} probe {probes[0]} end\n")

    has_probe = not args.no_probe and not (rank == 1 and args.rank1_no_probe)
    probe_every = args.rank1_probe_every if rank == 1 and args.rank1_probe_every is not None else args.probe_every
    wait = args.rank1_wait if rank == 1 and args.rank1_wait is not None else args.wait
    if wait is not None:
        from tensorquill import probe_ranks
        probe_ranks.WAIT_SECONDS = wait
    if rank == 1 and args.rank1_store is not None:
        from torch.distributed import distributed_c10d
        inner = distributed_c10d._get_default_store()
        distributed_c10d._get_default_store = lambda: FailingStore(inner, args.rank1_store)
    if rank == 1 and args.rank1_init_raises:
        from tensorquill import capture

        def raising(_session):
            raise RuntimeError("planted: rank 1's init raises")

        capture._close_at_exit = raising
    if rank == 1 and args.rank1_commit_raises_at is not None:
        from tensorquill import capture_step

        commit = capture_step._StepAccount.commit

        def raising(self, step, *more, **kwargs):
            if self.session._next_step == args.rank1_commit_raises_at:
                raise RuntimeError("planted: the step end raises on rank 1")
            return commit(self, step, *more, **kwargs)

        capture_step._StepAccount.commit = raising
    start_step = args.rank1_start_step if rank == 1 and args.rank1_start_step is not None else args.start_step
    def open_session(mode: str = "w", raises: bool = False):
        try:
            return tensorquill.init(
                model.module if args.flavor == "fsdp1-inner" else model, sink=Sink(mode), every=EVERY,
                run_id=f"fsdp-probe-{args.flavor}", probe_every=probe_every,
                probe=None if not has_probe else {"callable": probe, "tensor": fixed, "mapping": {"input": fixed}}[args.probe_form],
                start_step=start_step, heartbeat_seconds=None, stack_seconds=None,
                auto_step=args.stepping not in ("manual", "record"), **({"scaler": scaler} if scaler is not None else {}),
                **({"replica_probe": True, "replica_group": dist.group.WORLD} if args.replica_probe else {}),
                **(readers if has_probe else {}),
            )
        except RuntimeError as error:
            if not raises:
                raise
            say(f"init raised: {error}")
            return None

    session = None
    if not (rank == 1 and args.rank1_no_init):
        session = open_session(raises=args.rank1_init_raises)
    say("session started")
    gens = [torch.Generator().manual_seed(100 + r) for r in (range(2) if args.flavor == "global" else [rank])]
    for step in range(args.steps):
        if rank == 1 and step == args.rank1_own_error_at and session is not None:
            try:
                raise RuntimeError("planted: rank 1's own code around TensorQuill raised")
            except RuntimeError as error:
                session.stop(error)
        if rank == 1 and step == args.rank1_close_at and session is not None:
            session.close()
            say("session closed")
        if step == args.reopen_at and session is not None:
            session.close()
            planted = rank == 1 and args.rank1_reopen_raises
            if planted:
                from tensorquill import capture

                kept = capture._close_at_exit

                def raising(_session):
                    raise RuntimeError("planted: rank 1's new init raises")

                capture._close_at_exit = raising
            try:
                session = open_session("a", raises=planted)
            finally:
                if planted:
                    capture._close_at_exit = kept
            say("session reopened" if session is not None else "session not reopened")
        batches = [(torch.randn(8, 16, generator=g), torch.randn(8, 4, generator=g)) for g in gens]
        x, y = torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches])
        if rank == 1 and step == args.rank1_nonfinite_at:
            x[0, 0] = float("inf")
            say(f"step {step} batch holds an inf")
        say(f"step {step} forward")
        loss = ((model(x) - y) ** 2).mean()
        (scaler.scale(loss) if scaler is not None else loss).backward()
        due = (step + 1) % args.probe_every == 0
        if rank == 1 and due and args.rank1_slow:
            time.sleep(args.rank1_slow)
        say(f"step {step} optimizer")
        for optimizer in optimizers:
            if scaler is not None:
                scaler.step(optimizer)
            else:
                optimizer.step()
        if scaler is not None:
            scaler.update()
        if session is not None and args.stepping == "manual":
            session.step()
        elif session is not None and args.stepping == "record":
            session.record_step(loss=loss.detach())
        for optimizer in optimizers:
            optimizer.zero_grad()
        if due and args.eval_and_save:
            model.eval()
            with torch.no_grad():
                model(torch.zeros(2, 16))
            model.train()
            model.state_dict()
        say(f"step {step} done")
    say("training finished")
    if session is not None:
        session.close()
    rng = {"torch": torch.rand(4), "python": random.random()}
    torch.save(rng, args.out / f"rank{rank}.rng.pt")
    if args.save:
        whole = {n: (p.full_tensor() if hasattr(p, "full_tensor") else p).detach().clone() for n, p in model.named_parameters()}
        torch.save(whole, args.out / f"rank{rank}.params.pt")
    dist.destroy_process_group()
    say("exit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
