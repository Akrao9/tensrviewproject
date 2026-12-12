"""A resume whose training configuration differs from the one its checkpoint was saved with, caught across a real
process restart, beside a resume that keeps it and one whose saved configuration cannot be read.

Each case runs two processes, the way a job restarted by its scheduler does: the first trains a small model with
AdamW and a cosine schedule for 8 optimizer steps of 2 accumulated microbatches, saves a checkpoint with
`torch.save` after step 7 and records it with `session.checkpoint(state, path=..., resume_config=...)`, which writes
the effective configuration to a TensorQuill sidecar beside the checkpoint file; then it exits. The second process
starts with `start_step=8`, loads the checkpoint with `torch.load(weights_only=True, map_location="cpu")` into a new model,
optimizer and scheduler (the CPU generator's state must stay a CPU tensor for `torch.set_rng_state`; each
`load_state_dict` moves the rest to the model's device), records the load with `resume_config=` read after the load, trains 4 more steps and closes. Then
`build_evidence` reads both attempts.

- `--case healthy`: the resume uses the saved configuration. `resume_config_mismatch` reads `checked` with no
  incident. In every case the checkpoint is complete (model, optimizer, scheduler, RNG state, data position), so no
  other resume kind may be raised: the case fails if one is.
- `--case detected`: the resume accumulates 4 microbatches a step instead of 2 (the effective batch changes from
  16 to 32 samples). The incident is at step 8, attempt 2, and names `grad_accum` (2 -> 4) and
  `global_batch_size` (16 -> 32).
- `--case unavailable`: the sidecar is removed before the resume (a checkpoint saved by another tool, or without
  `resume_config=`). The kind reads `unavailable` with the reason, never `checked`, and nothing is raised.

`--device cuda` trains on the GPU under bf16 autocast (the precision field reads `bf16_mixed` on both sides); the
default is the CPU in fp32. Prints a PASS or FAIL line per case and a JSON summary, and exits 1 if any case fails.

    python examples/resume_config_check.py --case all --out runs/resume-config
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

KIND = "resume_config_mismatch"
CASES = ("healthy", "detected", "unavailable")
SAVE_AFTER = 7
RESUMED_STEPS = 4
MICRO = 8


def _settings(accum: int, device: str) -> dict[str, Any]:
    return {"grad_accum": accum, "micro_batch_size": MICRO, "data_parallel_size": 1,
            "precision": "bf16-mixed" if device == "cuda" else "fp32", "seq_length": 16, "max_grad_norm": 1.0}


def _phase(phase: str, case: str, out: Path, device: str) -> int:
    import torch

    import tensorquill

    torch.manual_seed(0 if phase == "train" else 1)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=SAVE_AFTER + 1 + RESUMED_STEPS)
    start = 0 if phase == "train" else SAVE_AFTER + 1
    session = tensorquill.init(model, run_id=f"resume-config-{case}", start_step=start, heartbeat_seconds=None,
                               sink=tensorquill.JsonlSink(out / f"resume-config-{case}.rank0.jsonl"))
    accum = 4 if phase == "resume" and case == "detected" else 2
    checkpoint = out / f"{case}.pt"
    if phase == "resume":
        if case == "unavailable":
            for sidecar in out.glob(f"{case}.pt.tensorquill-config.rank*.json"):
                sidecar.unlink()
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        session.checkpoint(state, event="load", path=checkpoint, resume_config=tensorquill.training_config(
            optimizer, scheduler, model, **_settings(accum, device)))
    generator = torch.Generator().manual_seed(start)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else None
    for _ in range(SAVE_AFTER + 1 if phase == "train" else RESUMED_STEPS):
        for _ in range(accum):
            x = torch.randn(MICRO, 16, generator=generator).to(device)
            y = x[:, :1].sin()
            if autocast is not None:
                with autocast:
                    loss = (model(x).float() - y).pow(2).mean() / accum
            else:
                loss = (model(x) - y).pow(2).mean() / accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
    if phase == "train":
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state(),
                 "sampler": {"position": SAVE_AFTER + 1}}
        torch.save(state, checkpoint)
        session.checkpoint(state, event="save", path=checkpoint, resume_config=tensorquill.training_config(
            optimizer, scheduler, model, **_settings(accum, device)))
    session.close()
    return 0


def _judge(case: str, out: Path) -> dict[str, Any]:
    import tensorquill
    from tensorquill import evidence as ev

    evidence = tensorquill.build_evidence(ev.load_records(out / f"resume-config-{case}.rank0.jsonl"))
    incident = next((i for i in evidence["incidents"] if i["kind"] == KIND), None)
    check = evidence["kind_checks"][KIND]
    found: dict[str, Any] = {"case": case, "kind_check": check["value"], "incident": incident is not None}
    others = sorted(i["kind"] for i in evidence["incidents"] if i["kind"].startswith("resume_") and i["kind"] != KIND)
    problems = [f"other resume kinds raised: {others}"] if others else []
    if case == "healthy":
        if incident is not None or check["value"] != "checked":
            problems.append("expected checked and no incident")
    elif case == "detected":
        change = incident["changes"][0] if incident else {}
        fields = [d["field"] for d in change.get("differences", ())]
        found.update(step=incident and incident["step"], fields=fields)
        if (incident is None or incident["step"] != SAVE_AFTER + 1 or fields != ["grad_accum", "global_batch_size"]
                or change.get("checkpoint", {}).get("after_step") != SAVE_AFTER or check["value"] != "checked"):
            problems.append("expected the incident at step 8 naming grad_accum and global_batch_size")
        else:
            accum = change["differences"][0]
            if (accum["saved"], accum["current"]) != (2, 4) or change["effective_batch"] != "changed":
                problems.append("expected grad_accum 2 -> 4 and the effective batch changed")
    else:
        found["reason"] = check.get("reason")
        if incident is not None or check["value"] != "unavailable" or "sidecar" not in str(check.get("reason")):
            problems.append("expected unavailable with the missing sidecar named, and no incident")
    found["problems"] = problems
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=(*CASES, "all"), default="all")
    parser.add_argument("--out", type=Path, default=Path("runs/resume-config"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--phase", choices=("train", "resume"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase is not None:
        return _phase(args.phase, args.case, args.out, args.device)
    results = []
    for case in CASES if args.case == "all" else (args.case,):
        (args.out / f"resume-config-{case}.rank0.jsonl").unlink(missing_ok=True)
        for phase in ("train", "resume"):
            done = subprocess.run([sys.executable, __file__, "--phase", phase, "--case", case, "--out", str(args.out),
                                   "--device", args.device], timeout=600, check=False)
            if done.returncode != 0:
                results.append({"case": case, "problems": [f"the {phase} process exited {done.returncode}"]})
                break
        else:
            results.append(_judge(case, args.out))
        result = results[-1]
        print(f"{'PASS' if not result['problems'] else 'FAIL'} {case}: {result}")
    print(json.dumps({"kind": KIND, "device": args.device, "results": results}, sort_keys=True))
    return 1 if any(r["problems"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
