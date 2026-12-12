"""Seeded runs for incident kinds that no check script had planted in a real training run: each case plants one
fault at a known step (in the model, the data, the optimizer, the loss, the loop or the device's memory), judges
what `build_evidence` reports on the file the capture wrote, and trains the same run again with nothing planted as
its control. Written Dec 12, 2026.

    python examples/seeded_kinds.py --case all --out runs/seeded-kinds              # CUDA: SmolLM2-360M, BF16
    python examples/seeded_kinds.py --case non_finite --out runs/non-finite
    python examples/seeded_kinds.py --toy --case all --out runs/seeded-kinds-cpu    # CPU allowed: tiny models

A case passes when both hold:

1. the planted arm's evidence reports the kind inside the window its rule allows (each case below says which and
   why), naming the planted layer, parameter, router or microbatch where the kind names one;
2. the control arm, the same training on the same batches with the same `init` options and nothing planted, has
   the kind `checked` with enough history in `kind_checks` and reports no incident of that kind.

It fails when the planted arm misses the kind or the window, or the control arm reports it. It is NOT PROVEN when
either arm could not check the kind: a control whose rule never looked proves nothing. On the CPU the three memory
kinds read `unavailable` (the CUDA allocator has no readings there), and nothing is planted in device memory.

The dense cases train SmolLM2-360M in BF16 on WikiText-2 (`dense_outlier_check.py`'s model and batches) with AdamW
at a learning rate of 1e-5; `--toy` uses that script's tiny random Llama on random tokens. The seeded block is the
middle one unless `--layer` names another. Hooks that plant a fault in a module's output are registered before
`tensorquill.init`, so the capture's own hook on that module reads the output as planted.

- `non_finite`: from `--seed-step` (60) the gradient of the middle block's `self_attn.k_proj.weight` is multiplied by
  infinity with a tensor hook (an overflowing gradient). The rule dates the incident at the first record with a
  gradient norm that is not finite, so the window is the seeded step alone, and the incident must name the parameter.
- `dead_activations`: from `--seed-step` (70) a structured pruning mask zeroes half the output units of the middle
  block's `mlp.up_proj` on every forward; that module is captured beside the blocks. The rule compares the median
  `zero_frac` of the module's last ACT_RECENT (10) records with its median over its first ACT_WINDOW (50), and needs a
  rise of ACT_DEAD_RISE (0.25): half the units zeroed moves the recent median once about half of those 10 records are
  masked, so the window is the seeded step to ACT_RECENT - 1 steps after it, naming that module.
- `activation_drift`: from `--seed-step` (150) the output of the middle block's `mlp.down_proj` (captured beside the
  blocks), or with `--drift-at block` the middle block's whole output, is multiplied by `--factor` (4: above
  ACT_DRIFT_FACTOR, 3, and below ACT_SPIKE_FACTOR, 5, so it is a shift and not a spike) by a forward hook, as a wrong
  output scale would. The rule compares the median of the last ACT_RECENT (10) records of `std`, or of `abs_max / std`,
  with the median of the ACT_WINDOW (50) before them and judges a module from its ACT_DRIFT_NEEDS-th (110) record, so
  the seed comes after that and the window is the seeded step to ACT_RECENT - 1 after it, naming the seeded module.
  The incident lists the modules that crossed at its first step only. With `--drift-at block` on SmolLM2 (RTX PRO
  6000, Dec 12, 2026) the seeded block 16's `std` went from 33 to 132 and would cross at the sixth scaled record, but
  the last block's `abs_max / std` went from 57 to about 526 and crossed at the fifth, so the incident named block 31
  alone and the case fails; the `mlp.down_proj` plant keeps the shift inside one module.
- `attention_collapse`, `attention_logit_growth`, `attention_uniform`: `init(probe=<one fixed sequence>,
  probe_every=--probe-every)` (10; 5 with `--toy`); at `--seed-step` (60; 30 with `--toy`) the middle block's
  `self_attn.q_proj.weight` is multiplied by `--factor`: 8 for collapse (every query sharper, the entropy share falls
  under ATTN_COLLAPSE_RATIO, 0.5, of its baseline), 3 for logit growth (the largest logit at least ATTN_LOGIT_FACTOR, 2,
  times its baseline) and 0 for uniform (every score 0, so every row attends evenly: a share of 1). The rules need
  ATTN_SUSTAIN (2) probes in a row and date the incident at the first of them, so the window is the first probe step at
  or after the seed, naming the seeded block's attention call (the probe names it by its block). With `--toy` every
  `q_proj` and `k_proj` of the random Llama is scaled by TOY_SHARPEN (10) at build, in both arms, because random weights attend nearly
  evenly and leave no structure for the rules to compare against.
- `loss_scale_trouble`: the model in float32 under `torch.autocast` in float16 (on the CPU: no autocast) with a
  `torch.amp.GradScaler` given to `init(scaler=)`; from `--seed-step` (40) the k_proj gradient is multiplied by
  infinity on every step, so the scaler skips every update and halves its scale. The rule needs SCALE_SKIP_RUN (10)
  scaler-confirmed skips in a row and dates the incident at the last of them: the seeded step plus 9, reason `skips`
  (the scale starts at 65536 and is still 64 after 10 halvings, above SCALE_FLOOR).
- `loss_mask_empty`: a `DataLoader` of input ids and labels, two microbatches a step (gradient accumulation), read
  through `session.watch_loader(batch_stats=True)`; the loss is each microbatch's mean over its own targets. At
  `--seed-step` (60) the second microbatch's labels are all -100, as for an SFT example whose prompt fills the
  window. The rule reads each step's microbatches, so the window is the seeded step, naming microbatch 1.
- `resume_lr_change` and `repeated_steps`: a warmup schedule (LambdaLR, 20 steps); the first attempt saves the
  model, optimizer and scheduler after step `--seed-step` - 1 (60), runs 20 steps past it and stops, and a second
  `init` on the same file resumes from the save. The control restores everything and passes `start_step`.
  `resume_lr_change` plants a resume that loads the weights only (a fresh optimizer and scheduler, so warmup starts
  over); the rule compares the resumed attempt's first step with the history at that step, so the window is the
  resume step. `repeated_steps` plants a resume that restores everything and leaves out `start_step`, so the
  numbering starts at 0 again; the incident is dated at the first repeated step number, 0, and counts every step of
  the second attempt.
- `data_stalled`: a `DataLoader` without shuffling through `session.watch_loader`; from `--seed-step` (60) the loop
  calls `next(iter(loader))` each step, so it trains on the first batch again and again. The rule dates the incident
  at the first of DATA_STALL_STEPS (3) steps that drew the batch the step before drew: the seeded step plus 1 (the
  seeded step itself draws the first batch, a change from the step before), reason `same_batch`.
- `input_starvation`: `init(data_wait=True)`; from `--seed-step` (40) the dataset sleeps before each sample (a slow
  decode on the training thread), twice the median step time measured on the steps before. The rule reads the median
  share of `data_wait` in `step_time` over INPUT_WINDOW (20) steps, so the window is the seeded step to 19 after it.
- `starved_experts`: `seeded_failures.RoutedToy` (8 experts, 2 a token) with `routers={"gate": Router(8, 2)}`; at
  `--seed-step` (100) the gate's bias for expert 4 (1-based, as the rule numbers them) is lowered by `--factor`
  (4), so it gets a trickle of tokens. The rule needs that expert's share over STARVE_WINDOW (50) records under
  STARVE_RATIO (0.1) of an even share, so the window is the seeded step to 50 after it, naming the gate and expert 4.
- `memory_growth`, `memory_pressure`, `allocator_retries`: `init(system=True, every=--every-system)` (10), whose
  CUDA allocator readings come at each flush. `memory_growth`: from `--seed-step` (50) the loop keeps each step's
  logits on the device (a metric buffer never cleared, about 200 MB a step on SmolLM2); the rule needs
  MEMORY_GROWTH_READINGS (6) readings in a row rising, so the window is the seeded step to 6 flushes after it. The run
  of rising readings may start before the seed: a reading that rose by any amount counts (on the GPU run of Dec 12,
  2026 the reading before the seed was 2,560 bytes above the one before it, so the run started there).
  `memory_pressure`: at `--seed-step` (50) a buffer is allocated that takes the reserved memory to 97% of the device
  (sized from `torch.cuda.mem_get_info`, freed at the end); the window is the seeded step to the next flush.
  `allocator_retries`: at `--seed-step` (50) the loop tries an evaluation forward on a batch too large for the device
  and catches the out-of-memory error, as a batch-size search does; the window is the seeded step to the next flush.

Each case prints a PASS, FAIL or NOT PROVEN line with the numbers behind it and writes `<case>-planted.jsonl`,
`<case>-control.jsonl`, their evidence and `<case>.verdict.json` into `--out`. Exit status: 0 when every case
passed, 1 when one failed, 2 for bad arguments or a missing requirement (CUDA without `--toy`, `transformers`), 3
when none failed and one was not proven. `starved_experts` alone needs no `transformers`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

import tensorquill
from tensorquill.data_checks import DATA_STALL_STEPS
from tensorquill.evidence import default_evidence_path, write_evidence
from tensorquill.evidence_common import (
    ACT_DRIFT_FACTOR, ACT_DRIFT_NEEDS, ACT_RECENT, ACT_SPIKE_FACTOR, ACT_WINDOW, ATTN_SUSTAIN, SCALE_SKIP_RUN,
    STARVE_WINDOW,
)
from tensorquill.evidence_system import INPUT_WINDOW, MEMORY_GROWTH_READINGS, MEMORY_RESERVED_FRACTION

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dense_outlier_check import FLUSH_EVERY, MODEL, build_models  # noqa: E402
from seeded_failures import GradientScale, RoutedToy, check_said, make_batches  # noqa: E402

PROJECT = "seeded-kinds"
PASS, FAIL, NOT_PROVEN = "PASS", "FAIL", "NOT PROVEN"
EXIT = {PASS: 0, FAIL: 1, NOT_PROVEN: 3}
TOY_SHARPEN = 10.0
WARMUP = 20
RESUME_PAST = 20
STARVED_EXPERT = 3
PRESSURE_TARGET = 0.97
DEVICE_MARGIN = 768 * 2**20
CUDA_KINDS = ("memory_growth", "memory_pressure", "allocator_retries")
ATTENTION_FACTORS = {"attention_collapse": 8.0, "attention_logit_growth": 3.0, "attention_uniform": 0.0}
SEED_STEPS = {
    "non_finite": 60, "dead_activations": ACT_WINDOW + ACT_RECENT + 10, "activation_drift": ACT_DRIFT_NEEDS + 40,
    "attention_collapse": 60, "attention_logit_growth": 60, "attention_uniform": 60, "loss_scale_trouble": 40,
    "loss_mask_empty": 60, "resume_lr_change": 60, "repeated_steps": 60, "data_stalled": 60,
    "input_starvation": 2 * INPUT_WINDOW, "starved_experts": 100, "memory_growth": 50, "memory_pressure": 50,
    "allocator_retries": 50,
}
TOY_SEED_STEPS = {"attention_collapse": 30, "attention_logit_growth": 30, "attention_uniform": 30}
CASES = tuple(SEED_STEPS)
BATCHES = 200


@dataclass
class Verdict:
    case: str
    state: str
    summary: str
    notes: list[str] = field(default_factory=list)


@dataclass
class Arm:
    path: Path
    records: list[dict[str, Any]]
    evidence: dict[str, Any]
    facts: dict[str, Any] = field(default_factory=dict)


def judged(path: Path, facts: dict[str, Any] | None = None) -> Arm:
    """The arm's records, every attempt as written (as the command line reads a capture), `build_evidence` on them with
    the default options, and that evidence written beside them."""
    records = tensorquill.load_records(path, all_attempts=True)
    evidence = tensorquill.build_evidence(records)
    write_evidence(evidence, default_evidence_path(path, records))
    return Arm(path, records, evidence, facts or {})


def incident_of(evidence: dict[str, Any], kind: str) -> dict[str, Any] | None:
    return next((i for i in evidence.get("incidents", []) if i.get("kind") == kind), None)


def looked(check: Any) -> bool:
    """Whether a kind check says the rule looked with enough history: an absent incident means something only then."""
    return isinstance(check, dict) and check.get("value") == "checked" and check.get("enough_history") is not False


def said(check: Any) -> str:
    if not isinstance(check, dict):
        return "no kind check in the evidence"
    return check_said(check) + (f" ({check['reason']})" if check.get("reason") else "")


def decide(kind: str, planted: Arm, control: Arm, found: tuple[bool, str], notes: list[str]) -> Verdict:
    """The case's verdict from both arms: NOT PROVEN when the control's rule did not look, or the planted arm's did
    not look and found nothing; FAIL when the control reports the kind or the planted arm's finding is not the
    seeded one (`found`); PASS otherwise."""
    planted_check = planted.evidence.get("kind_checks", {}).get(kind)
    control_check = control.evidence.get("kind_checks", {}).get(kind)
    notes = [f"planted arm {kind}: {said(planted_check)}", f"control arm {kind}: {said(control_check)}", *notes]
    hit = incident_of(control.evidence, kind)
    if hit is not None:
        return Verdict(kind, FAIL, f"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: "
                       + json.dumps(hit, default=str)[:400], notes)
    if not looked(control_check):
        return Verdict(kind, NOT_PROVEN, f"the control arm's {kind} check reads {said(control_check)}: an absent "
                       "incident there proves nothing", notes)
    ok, text = found
    if not ok and incident_of(planted.evidence, kind) is None and not looked(planted_check):
        return Verdict(kind, NOT_PROVEN, f"the planted arm's {kind} check reads {said(planted_check)}; {text}", notes)
    return Verdict(kind, PASS if ok else FAIL, text, notes)


def release(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def dense_model(args, device: torch.device) -> torch.nn.Module:
    """One dense model in training mode: the toy Llama of `dense_outlier_check`, or `--model` in BF16 with SDPA."""
    if args.toy:
        models, _ = build_models(args, device)
        model = models[0]
        del models
        return model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    return model.to(device).train()


def middle_block(model: torch.nn.Module, args) -> str:
    blocks = [name for name, _ in tensorquill.capture._select_layers(model, "blocks")]
    layer = args.layer if args.layer is not None else len(blocks) // 2
    if not 0 <= layer < len(blocks):
        raise SystemExit(f"--layer must be 0 to {len(blocks) - 1}")
    return blocks[layer]


def block_names(model: torch.nn.Module) -> list[str]:
    return [name for name, _ in tensorquill.capture._select_layers(model, "blocks")]


def adamw(model: torch.nn.Module, args, device: torch.device) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")


def lm_step(model, optimizer, batch, session=None):
    """One step on a batch of token ids, labels the ids themselves; the model's output is returned."""
    optimizer.zero_grad(set_to_none=True)
    out = model(input_ids=batch, labels=batch, use_cache=False)
    out.loss.backward()
    if session is not None:
        session.log({"train/loss": out.loss})
    optimizer.step()
    return out


def open_session(model, case: str, arm: str, out: Path, config: dict[str, Any], **options):
    """`tensorquill.init` for one arm, writing `<case>-<arm>.jsonl` in `out`; the heartbeat threads are off."""
    path = out / f"{case}-{arm}.jsonl"
    options.setdefault("every", FLUSH_EVERY)
    session = tensorquill.init(
        model, run_id=f"seeded-{case}-{arm}", project=PROJECT, name=f"{case}-{arm}",
        config={"case": case, "arm": arm, **config}, sink=tensorquill.JsonlSink(path),
        heartbeat_seconds=None, stack_seconds=None, **options,
    )
    return path, session


class OutputHook:
    """A forward hook that changes a module's output once `on` is set: `fn` takes the output's first tensor and
    returns the planted one. Registered before `tensorquill.init`, so the capture's hook reads the planted output."""

    def __init__(self, module: torch.nn.Module, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.fn = fn
        self.on = False
        self.handle = module.register_forward_hook(self)

    def __call__(self, module, args, output):
        if not self.on:
            return None
        if isinstance(output, tuple):
            return (self.fn(output[0]), *output[1:])
        return self.fn(output)

    def remove(self) -> None:
        self.handle.remove()


def half_units_zeroed(output: torch.Tensor) -> torch.Tensor:
    """A structured pruning mask: the first half of the last dimension's units set to 0."""
    mask = torch.ones(output.shape[-1], dtype=output.dtype, device=output.device)
    mask[: output.shape[-1] // 2] = 0
    return output * mask


def seed_step(args, case: str) -> int:
    if args.seed_step is not None:
        return args.seed_step
    return (TOY_SEED_STEPS if args.toy else {}).get(case, SEED_STEPS[case])


def factor(args, default: float) -> float:
    return args.factor if args.factor is not None else default


def case_non_finite(args, device, batches, out) -> Verdict:
    kind, seed = "non_finite", seed_step(args, "non_finite")
    steps = seed + 10

    def arm(planted: bool) -> Arm:
        model = dense_model(args, device)
        name = f"{middle_block(model, args)}.self_attn.k_proj.weight"
        scale = GradientScale(dict(model.named_parameters())[name], math.inf)
        optimizer = adamw(model, args, device)
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"parameter": name, "seed_step": seed, "planted": planted}, capture="full")
        with session:
            for step in range(steps):
                scale.on = planted and step >= seed
                lm_step(model, optimizer, batches[step], session)
        scale.remove()
        del model, optimizer
        release(device)
        return judged(path, {"parameter": name})

    control, planted = arm(False), arm(True)
    name = planted.facts["parameter"]
    hit = incident_of(planted.evidence, kind)
    if hit is None:
        found = (False, f"no {kind} incident (gradient of {name} times infinity from step {seed})")
    elif hit["step"] != seed or name not in hit.get("gradients", []):
        found = (False, f"{kind} at step {hit['step']} naming gradients {hit.get('gradients')} and layers "
                        f"{hit.get('layers')}, seeded at step {seed} on {name}")
    else:
        found = (True, f"{kind} at step {hit['step']}, the seeded step, naming the gradient of {name}"
                       f" ({len(hit['gradients'])} gradient(s), {len(hit.get('layers', []))} layer(s) listed)")
    return decide(kind, planted, control, found, [])


def case_dead_activations(args, device, batches, out) -> Verdict:
    kind, seed = "dead_activations", seed_step(args, "dead_activations")
    steps = seed + ACT_RECENT + 5

    def arm(planted: bool) -> Arm:
        model = dense_model(args, device)
        target = f"{middle_block(model, args)}.mlp.up_proj"
        mask = OutputHook(model.get_submodule(target), half_units_zeroed)
        optimizer = adamw(model, args, device)
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"module": target, "seed_step": seed, "planted": planted}, capture="full",
                                     layers=[*block_names(model), target])
        with session:
            for step in range(steps):
                mask.on = planted and step >= seed
                lm_step(model, optimizer, batches[step], session)
        mask.remove()
        del model, optimizer
        release(device)
        return judged(path, {"module": target})

    control, planted = arm(False), arm(True)
    target = planted.facts["module"]
    zeros = [((r.get("layers") or {}).get(target) or {}).get("zero_frac") for r in planted.records
             if r["step"] in (seed - 1, seed)]
    notes = [f"{target} zero_frac at steps {seed - 1} and {seed}: {zeros}"]
    hit = incident_of(planted.evidence, kind)
    window = (seed, seed + ACT_RECENT - 1)
    if hit is None:
        found = (False, f"no {kind} incident (half of {target}'s units zeroed from step {seed})")
    else:
        names = [m["module"] for m in hit["modules"]]
        if not window[0] <= hit["step"] <= window[1] or target not in names:
            found = (False, f"{kind} at step {hit['step']} naming {names}, seeded at step {seed} on {target} "
                            f"(window {window[0]} to {window[1]})")
        else:
            own = hit["modules"][names.index(target)]
            found = (True, f"{kind} at step {hit['step']} (window {window[0]} to {window[1]}), naming {target}: "
                           f"zero_frac {own['baseline']:.3g} -> {own['recent']:.3g}; {len(names)} module(s) listed")
    return decide(kind, planted, control, found, notes)


def case_activation_drift(args, device, batches, out) -> Verdict:
    kind, seed = "activation_drift", seed_step(args, "activation_drift")
    times = factor(args, 4.0)
    steps = seed + ACT_RECENT + 10

    def arm(planted: bool) -> Arm:
        model = dense_model(args, device)
        block = middle_block(model, args)
        target = block if args.drift_at == "block" else f"{block}.mlp.down_proj"
        scale = OutputHook(model.get_submodule(target), lambda x: x * times)
        optimizer = adamw(model, args, device)
        layers = block_names(model) + ([] if target == block else [target])
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"module": target, "seed_step": seed, "factor": times, "planted": planted},
                                     capture="full", layers=layers)
        with session:
            for step in range(steps):
                scale.on = planted and step >= seed
                lm_step(model, optimizer, batches[step], session)
        scale.remove()
        del model, optimizer
        release(device)
        return judged(path, {"module": target})

    control, planted = arm(False), arm(True)
    block = planted.facts["module"]
    notes = [f"factor x{times:g}: the drift rule fires at x{ACT_DRIFT_FACTOR:g}, the spike rule at x{ACT_SPIKE_FACTOR:g}"]
    for step in (seed - 1, seed):
        stats = next((r.get("layers") or {}).get(block) or {} for r in planted.records if r["step"] == step)
        notes.append(f"{block} at step {step}: std {stats.get('std')}, abs_max {stats.get('abs_max')}")
    spike = incident_of(planted.evidence, "activation_spike")
    if spike is not None:
        notes.append(f"the planted arm also reports activation_spike at step {spike['step']} on "
                     f"{[m['module'] for m in spike['modules'][:3]]}")
    hit = incident_of(planted.evidence, kind)
    window = (seed, seed + ACT_RECENT - 1)
    if hit is None:
        found = (False, f"no {kind} incident ({block}'s output x{times:g} from step {seed})")
    else:
        names = [m["module"] for m in hit["modules"]]
        if not window[0] <= hit["step"] <= window[1] or block not in names:
            found = (False, f"{kind} at step {hit['step']} naming {names[:4]}, seeded at step {seed} on {block} "
                            f"(window {window[0]} to {window[1]})")
        else:
            own = hit["modules"][names.index(block)]
            found = (True, f"{kind} at step {hit['step']} (window {window[0]} to {window[1]}), naming {block}: "
                           f"{own['stat']} {own['baseline']:.4g} -> {own['recent']:.4g} (x{own['ratio']:.2f}); "
                           f"{hit['affected']} module(s) at that step: {names[:4]}")
    return decide(kind, planted, control, found, notes)


def case_attention(kind: str, args, device, batches, out) -> Verdict:
    seed = seed_step(args, kind)
    times = factor(args, ATTENTION_FACTORS[kind])
    every = args.probe_every or (5 if args.toy else 10)
    steps = seed + every * (ATTN_SUSTAIN + 1)

    def arm(planted: bool) -> Arm:
        model = dense_model(args, device)
        block = middle_block(model, args)
        if args.toy:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name.endswith(("self_attn.q_proj.weight", "self_attn.k_proj.weight")):
                        parameter.mul_(TOY_SHARPEN)
        weight = model.get_submodule(f"{block}.self_attn.q_proj").weight
        optimizer = adamw(model, args, device)
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"block": block, "seed_step": seed, "factor": times, "planted": planted},
                                     capture="full", probe=batches[0][:1], probe_every=every)
        with session:
            for step in range(steps):
                if planted and step == seed:
                    with torch.no_grad():
                        weight.mul_(times)
                lm_step(model, optimizer, batches[step], session)
        del model, optimizer
        release(device)
        return judged(path, {"block": block})

    control, planted = arm(False), arm(True)
    block = planted.facts["block"]
    probes = [r["step"] for r in planted.records
              if isinstance(r.get("probe"), dict) and isinstance(r["probe"].get("attention"), dict) and r["probe"]["attention"]]
    due = next((p for p in probes if p >= seed), None)
    stat = "max_logit" if kind == "attention_logit_growth" else "entropy_share"
    shown = []
    for step in probes:
        if seed - 2 * every <= step <= seed + every:
            stats = next(r for r in planted.records if r["step"] == step)["probe"]["attention"].get(block) or {}
            values = [v for v in stats.get(stat) or [] if isinstance(v, (int, float)) and math.isfinite(v)]
            if values:
                shown.append(f"{step}: {stat} {'max' if stat == 'max_logit' else 'mean'} "
                             f"{(max(values) if stat == 'max_logit' else statistics.fmean(values)):.4g}")
    notes = [f"q_proj of {block} x{times:g} at step {seed}; probes every {every} steps at {probes[:12]}",
             f"{block}'s probe readings: " + "; ".join(shown)]
    hit = incident_of(planted.evidence, kind)
    if hit is None:
        found = (False, f"no {kind} incident (q_proj of {block} x{times:g} at step {seed})")
    else:
        names = [m["module"] for m in hit["modules"]]
        if hit["step"] != due or not names or names[0] != block:
            found = (False, f"{kind} at step {hit['step']} (confirmed {hit.get('confirmed_step')}) naming {names[:4]}; "
                            f"seeded at step {seed} on {block}, first probe after it {due}")
        else:
            first = hit["modules"][0]
            change = (f"rise {first['rise']:.3g}" if "rise" in first else f"ratio {first['ratio']:.3g}")
            found = (True, f"{kind} at step {hit['step']}, the first probe at or after the seed, confirmed at step "
                           f"{hit['confirmed_step']}, {block} first: {first['baseline']:.4g} -> {first['value']:.4g} "
                           f"({change}); {hit['affected']} module(s)")
    return decide(kind, planted, control, found, notes)


def case_loss_scale_trouble(args, device, batches, out) -> Verdict:
    kind, seed = "loss_scale_trouble", seed_step(args, "loss_scale_trouble")
    steps = seed + SCALE_SKIP_RUN + 10
    cuda = device.type == "cuda"

    def arm(planted: bool) -> Arm:
        model = dense_model(args, device).float()
        name = f"{middle_block(model, args)}.self_attn.k_proj.weight"
        scale = GradientScale(dict(model.named_parameters())[name], math.inf)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scaler = torch.amp.GradScaler(device.type)
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"parameter": name, "seed_step": seed, "planted": planted}, capture="full",
                                     scaler=scaler)
        scales = {}
        with session:
            for step in range(steps):
                scale.on = planted and step >= seed
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                    loss = model(input_ids=batches[step], labels=batches[step], use_cache=False).loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scales[step] = scaler.get_scale()
        scale.remove()
        del model, optimizer
        release(device)
        return judged(path, {"parameter": name, "scales": scales})

    control, planted = arm(False), arm(True)
    name = planted.facts["parameter"]
    due = seed + SCALE_SKIP_RUN - 1
    scales = planted.facts["scales"]
    skipped = [r["step"] for r in control.records if r.get("step_skipped")]
    notes = [f"loss scale after steps {seed - 1}, {seed}, {due}: {scales.get(seed - 1)}, {scales.get(seed)}, "
             f"{scales.get(due)}", f"control arm: {len(skipped)} skipped step(s), first {skipped[:6]}"]
    hit = incident_of(planted.evidence, kind)
    if hit is None:
        found = (False, f"no {kind} incident (gradient of {name} times infinity from step {seed})")
    elif hit["step"] != due or hit.get("reason") != "skips":
        found = (False, f"{kind} at step {hit['step']} ({hit.get('reason')}, {hit.get('consecutive_skips')} skips in a "
                        f"row), expected step {due} ({SCALE_SKIP_RUN} skips from step {seed})")
    else:
        found = (True, f"{kind} at step {hit['step']}, the {SCALE_SKIP_RUN}th skip in a row from the seeded step "
                       f"{seed}: {hit['consecutive_skips']} skips, loss scale {hit.get('grad_scale')}, "
                       f"{hit.get('skipped_steps')} of {hit.get('recorded_steps')} recorded steps skipped")
    return decide(kind, planted, control, found, notes)


class TokenRows(torch.utils.data.Dataset):
    """Rows of token ids on the CPU, each with its labels: the ids themselves, or all -100 for an index in
    `masked`. `delay` seconds of sleep before each row from index `slow_from` on (a slow decode)."""

    def __init__(self, rows: torch.Tensor, masked: set[int] | None = None) -> None:
        self.rows = rows
        self.masked = masked or set()
        self.delay = 0.0
        self.slow_from = len(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index >= self.slow_from and self.delay > 0:
            time.sleep(self.delay)
        ids = self.rows[index]
        labels = torch.full_like(ids, -100) if index in self.masked else ids.clone()
        return {"input_ids": ids, "labels": labels}


def rows_of(batches: torch.Tensor) -> torch.Tensor:
    return batches.reshape(-1, batches.shape[-1]).cpu()


def case_loss_mask_empty(args, device, batches, out) -> Verdict:
    kind, seed = "loss_mask_empty", seed_step(args, "loss_mask_empty")
    steps = seed + 10
    size = max(1, batches.shape[1] // 2)

    def arm(planted: bool) -> Arm:
        model = dense_model(args, device)
        optimizer = adamw(model, args, device)
        masked = set(range((2 * seed + 1) * size, (2 * seed + 2) * size)) if planted else set()
        loader = torch.utils.data.DataLoader(TokenRows(rows_of(batches), masked), batch_size=size, shuffle=False)
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"seed_step": seed, "microbatch": 1, "planted": planted}, capture="full")
        with session:
            fetched = iter(session.watch_loader(loader, batch_stats=True))
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                for _micro in range(2):
                    batch = next(fetched)
                    labels = batch["labels"]
                    count = int((labels[:, 1:] != -100).sum())
                    ids, labels = batch["input_ids"].to(device), labels.to(device)
                    logits = model(input_ids=ids, use_cache=False).logits
                    loss = torch.nn.functional.cross_entropy(
                        logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].flatten(), ignore_index=-100,
                        reduction="sum") / max(count, 1) / 2
                    loss.backward()
                optimizer.step()
        del model, optimizer
        release(device)
        return judged(path)

    control, planted = arm(False), arm(True)
    hit = incident_of(planted.evidence, kind)
    if hit is None:
        found = (False, f"no {kind} incident (microbatch 1 of step {seed} with every label -100)")
    else:
        mbs = [m.get("mb") for m in hit.get("microbatches", [])]
        if hit["step"] != seed or 1 not in mbs:
            found = (False, f"{kind} at step {hit['step']} naming microbatches {mbs}, seeded at step {seed} microbatch 1")
        else:
            found = (True, f"{kind} at step {hit['step']}, the seeded step, naming microbatch 1 "
                           f"({hit.get('step_loss_tokens')} loss tokens left in the step)")
    return decide(kind, planted, control, found, [])


def warmup(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: min(1.0, (t + 1) / WARMUP))


def resume_run(args, device, batches, out, case: str, variant: str) -> Arm:
    """Two attempts on one file: the first saves after step `seed - 1`, runs RESUME_PAST steps past it and stops; the
    second resumes from the save. `variant`: `control` (everything restored, `start_step` given), `weights_only`
    (a fresh optimizer and scheduler) or `no_start_step` (everything restored, the numbering from 0)."""
    seed = seed_step(args, case)
    arm_name = "control" if variant == "control" else "planted"
    config = {"seed_step": seed, "variant": variant}
    model = dense_model(args, device)
    optimizer = adamw(model, args, device)
    schedule = warmup(optimizer)
    saved = None
    path, session = open_session(model, case, arm_name, out, config, capture="full")
    with session:
        for step in range(seed + RESUME_PAST):
            lm_step(model, optimizer, batches[step], session)
            schedule.step()
            if step == seed - 1:
                saved = copy.deepcopy({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "scheduler": schedule.state_dict()})
    del model, optimizer, schedule
    release(device)
    model = dense_model(args, device)
    model.load_state_dict(saved["model"])
    optimizer = adamw(model, args, device)
    schedule = warmup(optimizer)
    if variant != "weights_only":
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["scheduler"])
    first_lr = optimizer.param_groups[0]["lr"]
    del saved
    start = 0 if variant == "no_start_step" else seed
    _, session = open_session(model, case, arm_name, out, config, capture="full", start_step=start)
    with session:
        for index in range(RESUME_PAST):
            lm_step(model, optimizer, batches[seed + index], session)
            schedule.step()
    del model, optimizer, schedule
    release(device)
    return judged(path, {"resumed_lr": first_lr, "start_step": start})


def case_resume_lr_change(args, device, batches, out) -> Verdict:
    kind, seed = "resume_lr_change", seed_step(args, "resume_lr_change")
    control = resume_run(args, device, batches, out, kind, "control")
    planted = resume_run(args, device, batches, out, kind, "weights_only")
    notes = [f"learning rate at the resume step {seed}: control {control.facts['resumed_lr']:.4g}, planted "
             f"{planted.facts['resumed_lr']:.4g} (warmup's first value is {args.lr / WARMUP:.4g})"]
    hit = incident_of(planted.evidence, kind)
    if hit is None:
        found = (False, f"no {kind} incident (resumed at step {seed} with a fresh optimizer and scheduler)")
    else:
        change = hit["changes"][0]
        if hit["step"] != seed or change.get("basis") != "same_step":
            found = (False, f"{kind} at step {hit['step']} on basis {change.get('basis')}, resumed at step {seed}")
        else:
            found = (True, f"{kind} at step {hit['step']}, the resume step, basis same_step: expected "
                           f"{change['expected_lr']}, resumed {change['resumed_lr']}, equals the first lr: "
                           f"{change['equals_first_lr']}")
    return decide(kind, planted, control, found, notes)


def case_repeated_steps(args, device, batches, out) -> Verdict:
    kind, seed = "repeated_steps", seed_step(args, "repeated_steps")
    control = resume_run(args, device, batches, out, kind, "control")
    planted = resume_run(args, device, batches, out, kind, "no_start_step")
    hit = incident_of(planted.evidence, kind)
    if hit is None:
        found = (False, f"no {kind} incident (the resumed attempt numbered its steps from 0, not {seed})")
    elif hit["step"] != 0 or hit["repeated"] != RESUME_PAST:
        found = (False, f"{kind} at step {hit['step']} with {hit['repeated']} repeated step(s); the resumed attempt wrote "
                        f"steps 0 to {RESUME_PAST - 1} again")
    else:
        found = (True, f"{kind} at step 0, the resumed attempt's first step number, {hit['repeated']} step numbers "
                       f"written twice (every step of the second attempt), first {hit['steps'][:5]}")
    return decide(kind, planted, control, found, [])


def case_data_stalled(args, device, batches, out) -> Verdict:
    kind, seed = "data_stalled", seed_step(args, "data_stalled")
    steps = seed + DATA_STALL_STEPS + 5
    size = batches.shape[1]

    def arm(planted: bool) -> Arm:
        model = dense_model(args, device)
        optimizer = adamw(model, args, device)
        loader = torch.utils.data.DataLoader(TokenRows(rows_of(batches)), batch_size=size, shuffle=False)
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"seed_step": seed, "planted": planted}, capture="full")
        with session:
            watched = session.watch_loader(loader)
            fetched = iter(watched)
            for step in range(steps):
                batch = next(iter(watched)) if planted and step >= seed else next(fetched)
                lm_step(model, optimizer, batch["input_ids"].to(device), session)
        del model, optimizer
        release(device)
        return judged(path)

    control, planted = arm(False), arm(True)
    hit = incident_of(planted.evidence, kind)
    due = seed + 1
    if hit is None:
        found = (False, f"no {kind} incident (next(iter(loader)) from step {seed})")
    elif hit["step"] != due or hit.get("reason") != "same_batch":
        found = (False, f"{kind} at step {hit['step']} ({hit.get('reason')}), expected step {due} (same_batch)")
    else:
        found = (True, f"{kind} at step {hit['step']} through {hit['through_step']}, reason same_batch: the first step "
                       f"that drew the batch the step before drew (the seeded step {seed} drew the first batch)")
    return decide(kind, planted, control, found, [])


def case_input_starvation(args, device, batches, out) -> Verdict:
    kind, seed = "input_starvation", seed_step(args, "input_starvation")
    steps = seed + INPUT_WINDOW + 10
    size = batches.shape[1]

    def arm(planted: bool) -> Arm:
        model = dense_model(args, device)
        optimizer = adamw(model, args, device)
        rows = TokenRows(rows_of(batches))
        loader = torch.utils.data.DataLoader(rows, batch_size=size, shuffle=False)
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"seed_step": seed, "planted": planted}, capture="full", data_wait=True)
        ends: list[float] = []
        with session:
            fetched = iter(loader)
            for step in range(steps):
                if planted and step == seed:
                    took = statistics.median(b - a for a, b in zip(ends[4:], ends[5:]))
                    rows.delay, rows.slow_from = 2 * took / size, seed * size
                batch = next(fetched)
                lm_step(model, optimizer, batch["input_ids"].to(device), session)
                ends.append(time.perf_counter())
        del model, optimizer
        release(device)
        return judged(path, {"delay_per_batch": rows.delay * size})

    control, planted = arm(False), arm(True)
    hit = incident_of(planted.evidence, kind)
    window = (seed, seed + INPUT_WINDOW - 1)
    shares = [r["data_wait"] / r["step_time"] for r in control.records
              if isinstance(r.get("data_wait"), (int, float)) and isinstance(r.get("step_time"), (int, float)) and r["step_time"] > 0]
    notes = [f"planted sleep {planted.facts['delay_per_batch'] * 1000:.1f} ms a batch from step {seed}",
             f"control arm median data_wait share {statistics.median(shares) if shares else None}"]
    if hit is None:
        found = (False, f"no {kind} incident (the loader sleeps from step {seed})")
    elif not window[0] <= hit["step"] <= window[1]:
        found = (False, f"{kind} at step {hit['step']} ({hit['rule']}), outside {window[0]} to {window[1]}")
    else:
        found = (True, f"{kind} at step {hit['step']} (window {window[0]} to {window[1]}), rule {hit['rule']}: median "
                       f"share {hit['median_share']:.3g} against a first window of {hit['baseline_share']:.3g}, median "
                       f"wait {hit['median_data_wait'] * 1000:.1f} ms of {hit['median_step_time'] * 1000:.1f} ms")
    return decide(kind, planted, control, found, notes)


def case_starved_experts(args, device, batches, out) -> Verdict:
    kind, seed = "starved_experts", seed_step(args, "starved_experts")
    shift = factor(args, 4.0)
    steps = seed + STARVE_WINDOW + 20
    tokens = torch.randint(0, 128, (steps, 8, 32), generator=torch.Generator().manual_seed(0)).to(device)

    def arm(planted: bool) -> Arm:
        torch.manual_seed(0)
        model = RoutedToy().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"router": "gate", "expert": STARVED_EXPERT + 1, "seed_step": seed, "shift": shift,
                                      "planted": planted}, routers={"gate": tensorquill.Router(8, 2)})
        with session:
            for step in range(steps):
                if planted and step == seed:
                    with torch.no_grad():
                        model.gate.bias[STARVED_EXPERT] -= shift
                optimizer.zero_grad(set_to_none=True)
                model(tokens[step]).backward()
                optimizer.step()
        del model, optimizer
        release(device)
        return judged(path)

    control, planted = arm(False), arm(True)
    expert = STARVED_EXPERT + 1
    counts = [((r.get("moe") or {}).get("gate")) for r in planted.records if r["step"] in (seed - 1, seed + 10)]
    notes = [f"gate counts at steps {seed - 1} and {seed + 10}: {counts}"]
    hit = incident_of(planted.evidence, kind)
    window = (seed, seed + STARVE_WINDOW)
    if hit is None:
        found = (False, f"no {kind} incident (expert {expert}'s gate bias lowered by {shift:g} at step {seed})")
    else:
        mine = next((e for e in hit["experts"] if e.get("router") == "gate" and e["expert"] == expert), None)
        others = [(e.get("router"), e["expert"]) for e in hit["experts"] if e is not mine]
        if mine is None or not window[0] <= mine["step"] <= window[1]:
            found = (False, f"{kind} at step {hit['step']} naming {[(e.get('router'), e['expert'], e['step']) for e in hit['experts']]}; "
                            f"seeded expert {expert} at step {seed} (window {window[0]} to {window[1]})")
        else:
            found = (True, f"{kind} at step {mine['step']} (window {window[0]} to {window[1]}) naming the gate's expert "
                           f"{expert}, {mine['window_share']:.4g} of the tokens over the window"
                           + (f"; also {others}" if others else ""))
    return decide(kind, planted, control, found, notes)


def system_readings(records: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    return [(r["step"], r["system"]["cuda"]) for r in records
            if isinstance(r.get("system"), dict) and isinstance(r["system"].get("cuda"), dict)]


def memory_case(kind: str, args, device, batches, out, plant: Callable[..., dict[str, Any]], tail: int) -> tuple[Arm, Arm]:
    seed = seed_step(args, kind)
    every = args.every_system
    steps = seed + tail

    def arm(planted: bool) -> Arm:
        model = dense_model(args, device)
        optimizer = adamw(model, args, device)
        path, session = open_session(model, kind, "planted" if planted else "control", out,
                                     {"seed_step": seed, "planted": planted}, capture="full", system=True, every=every)
        held: dict[str, Any] = {"facts": {}}
        with session:
            for step in range(steps):
                if planted:
                    plant(step, seed, model, batches[step], held)
                output = lm_step(model, optimizer, batches[step], session)
                if planted and held.get("keep") is not None and step >= seed:
                    held["keep"].append(output.logits.detach())
                del output
        facts = held["facts"]
        held.clear()
        del model, optimizer
        release(device)
        return judged(path, facts)

    return arm(False), arm(True)


def plant_growth(step, seed, model, batch, held) -> None:
    if step == seed:
        held["keep"] = []


def plant_pressure(step, seed, model, batch, held) -> None:
    if step != seed or not torch.cuda.is_available() or batch.device.type != "cuda":
        if step == seed:
            held["facts"]["planted"] = "nothing: no CUDA device"
        return
    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    size = min(int(PRESSURE_TARGET * total) - reserved, free - DEVICE_MARGIN)
    if size > 0:
        held["ballast"] = torch.empty(size, dtype=torch.uint8, device=batch.device)
    held["facts"].update(planted_bytes=max(size, 0), free_before=free, total=total, reserved_before=reserved,
                         reserved_after=torch.cuda.memory_reserved())


def plant_oom(step, seed, model, batch, held) -> None:
    if step != seed or batch.device.type != "cuda":
        if step == seed:
            held["facts"]["planted"] = "nothing: no CUDA device"
        return
    total = torch.cuda.get_device_properties(batch.device).total_memory
    vocab = model.get_output_embeddings().out_features
    copies = math.ceil(2 * total / (batch.shape[-1] * vocab * 2 * batch.shape[0]))
    try:
        with torch.no_grad():
            model(input_ids=batch.repeat(copies, 1), use_cache=False)
        held["facts"]["oom"] = False
    except torch.cuda.OutOfMemoryError as error:
        held["facts"]["oom"] = str(error).split(".")[0][:200]
    held["facts"]["eval_batch"] = copies * batch.shape[0]
    release(batch.device)


def case_memory_growth(args, device, batches, out) -> Verdict:
    kind, seed, every = "memory_growth", seed_step(args, "memory_growth"), args.every_system
    control, planted = memory_case(kind, args, device, batches, out, plant_growth, (MEMORY_GROWTH_READINGS + 2) * every)
    readings = [(s, c.get("allocated")) for s, c in system_readings(planted.records)]
    notes = [f"planted arm allocated bytes at each flush: {readings}"]
    hit = incident_of(planted.evidence, kind)
    window = (seed, seed + MEMORY_GROWTH_READINGS * every)
    if hit is None:
        found = (False, f"no {kind} incident (each step's logits kept on the device from step {seed})")
    elif not window[0] <= hit["step"] <= window[1]:
        found = (False, f"{kind} at step {hit['step']} from step {hit['first_step']}, seeded at step {seed} "
                        f"(window {window[0]} to {window[1]})")
    else:
        found = (True, f"{kind} at step {hit['step']} (window {window[0]} to {window[1]}), rising from step "
                       f"{hit['first_step']}: {hit['allocated_first'] / 2**30:.2f} GiB to {hit['allocated'] / 2**30:.2f} "
                       f"GiB, {hit['bytes_per_step'] / 2**20:.0f} MiB a step")
    return decide(kind, planted, control, found, notes)


def case_memory_pressure(args, device, batches, out) -> Verdict:
    kind, seed, every = "memory_pressure", seed_step(args, "memory_pressure"), args.every_system
    control, planted = memory_case(kind, args, device, batches, out, plant_pressure, 3 * every)
    notes = [f"planted: {planted.facts}",
             f"control arm largest reserved fraction: {max((c['reserved'] / c['total'] for _, c in system_readings(control.records) if c.get('reserved') and c.get('total')), default=None)}"]
    hit = incident_of(planted.evidence, kind)
    window = (seed, seed + every)
    if hit is None:
        found = (False, f"no {kind} incident (reserved memory taken to {PRESSURE_TARGET:.0%} of the device at step {seed})")
    elif not window[0] <= hit["step"] <= window[1]:
        found = (False, f"{kind} at step {hit['step']}, seeded at step {seed} (window {window[0]} to {window[1]})")
    else:
        found = (True, f"{kind} at step {hit['step']} (window {window[0]} to {window[1]}): {hit['fraction']:.1%} of the "
                       f"device reserved (rule: {MEMORY_RESERVED_FRACTION:.0%})")
    return decide(kind, planted, control, found, notes)


def case_allocator_retries(args, device, batches, out) -> Verdict:
    kind, seed, every = "allocator_retries", seed_step(args, "allocator_retries"), args.every_system
    control, planted = memory_case(kind, args, device, batches, out, plant_oom, 3 * every)
    notes = [f"planted: {planted.facts}"]
    hit = incident_of(planted.evidence, kind)
    window = (seed, seed + every)
    if hit is None:
        found = (False, f"no {kind} incident (an out-of-memory evaluation forward caught at step {seed})")
    elif not window[0] <= hit["step"] <= window[1]:
        found = (False, f"{kind} at step {hit['step']}, seeded at step {seed} (window {window[0]} to {window[1]})")
    else:
        found = (True, f"{kind} at step {hit['step']} (window {window[0]} to {window[1]}): {hit.get('alloc_retries')} "
                       f"allocation retries and {hit.get('ooms')} out-of-memory errors since the session started")
    return decide(kind, planted, control, found, notes)


RUNNERS: dict[str, Callable[..., Verdict]] = {
    "non_finite": case_non_finite,
    "dead_activations": case_dead_activations,
    "activation_drift": case_activation_drift,
    **{kind: (lambda kind: lambda *a: case_attention(kind, *a))(kind) for kind in ATTENTION_FACTORS},
    "loss_scale_trouble": case_loss_scale_trouble,
    "loss_mask_empty": case_loss_mask_empty,
    "resume_lr_change": case_resume_lr_change,
    "repeated_steps": case_repeated_steps,
    "data_stalled": case_data_stalled,
    "input_starvation": case_input_starvation,
    "starved_experts": case_starved_experts,
    "memory_growth": case_memory_growth,
    "memory_pressure": case_memory_pressure,
    "allocator_retries": case_allocator_retries,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=[*CASES, "all"], required=True, action="append",
                        help="a kind to seed (may be given more than once), or all of them")
    parser.add_argument("--out", type=Path, required=True, help="new directory; every arm writes its capture in it")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--layer", type=int, help="block to seed (default: the middle one)")
    parser.add_argument("--seed-step", type=int, help="the step the fault is planted at (default: each case's own)")
    parser.add_argument("--factor", type=float, help="the planted factor or shift (default: each case's own)")
    parser.add_argument("--probe-every", type=int, help="attention cases: steps between probes (default 10, toy 5)")
    parser.add_argument("--every-system", type=int, default=10, help="memory cases: steps between flushes")
    parser.add_argument("--drift-at", choices=("mlp", "block"), default="mlp",
                        help="activation_drift: scale the middle block's mlp.down_proj output, or the whole block's")
    parser.add_argument("--toy", action="store_true", help="tiny models on random tokens, CPU allowed")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cases = list(CASES) if "all" in args.case else list(dict.fromkeys(args.case))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.toy and device.type != "cuda":
        parser.error("a CUDA GPU is required; use --toy to check the script on CPU")
    if args.every_system < 1 or (args.probe_every is not None and args.probe_every < 1):
        parser.error("--every-system and --probe-every must be at least 1")
    dense = any(case != "starved_experts" for case in cases)
    if dense:
        try:
            import transformers  # noqa: F401
        except ImportError:
            print("transformers is required for the dense models (pip install transformers)", file=sys.stderr)
            return 2
    args.out.mkdir(parents=True)
    batches = make_batches(args, device, BATCHES) if dense else None
    name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    print(f"{torch.__version__} on {name} | {'toy Llama' if args.toy else args.model} | eager\n", flush=True)
    verdicts = []
    for case in cases:
        print(f"--- {case} ---", flush=True)
        verdict = RUNNERS[case](args, device, batches, args.out)
        verdicts.append(verdict)
        for note in verdict.notes:
            print(f"  {note}")
        print(f"{verdict.state}: {case}: {verdict.summary}\n", flush=True)
        (args.out / f"{case}.verdict.json").write_text(json.dumps(asdict(verdict), indent=1, default=str))
    states = [v.state for v in verdicts]
    for verdict in verdicts:
        print(f"{verdict.state:10} {verdict.case}")
    if FAIL in states:
        return EXIT[FAIL]
    if NOT_PROVEN in states:
        return EXIT[NOT_PROVEN]
    return EXIT[PASS]


if __name__ == "__main__":
    sys.exit(main())
