"""Paged and 8-bit AdamW from bitsandbytes under a LoRA fine-tune: training, capture and a restart.

A tiny Llama (built from a config, nothing downloaded) gets a `peft` LoRA adapter on the projections the TRL
Nemotron 3 example adapts (q, k, v, o, up and down) and a trainable copy of `lm_head` (`modules_to_save`). The
optimizer is made exactly as the Hugging Face `Trainer` makes it, by `Trainer.get_optimizer_cls_and_kwargs` for
`TrainingArguments(optim=...)`: `adamw_bnb_8bit` and `adamw_8bit` give `bitsandbytes.optim.AdamW(optim_bits=8,
is_paged=False)`, `paged_adamw_32bit` gives `optim_bits=32, is_paged=True`, `paged_adamw_8bit` gives
`optim_bits=8, is_paged=True` (`_get_bitsandbytes_optimizer` in transformers' `trainer_optimizer.py`), and
`adamw_torch` gives `torch.optim.AdamW`, the stand-in that runs without CUDA.

Sizes are chosen against bitsandbytes' thresholds, read from its source on GitHub (main, Dec 14, 2026) and not
checked against an installed copy: a tensor under `min_8bit_size` (4096 elements) keeps 32-bit state even in an
8-bit optimizer, and a paged optimizer pages only the state of a tensor of at least 1e5 elements. No LoRA
matrix is under 4096 elements (they hold 4096, 8192 or 16384), and the `lm_head` copy holds 131072, so the 8-bit
variants quantize the adapter's state and the paged ones page the head's. A tiny LoRA alone (the usual test model) would pass with no quantized and
no paged state at all, which is why `check` asserts what the state is: `state1` of dtype `uint8` for an 8-bit
variant, `state1.is_paged` for a paged one. The dtype is required before and after the restart.

A paged variant is not restarted (`restarted` in the result is False and `paged_after_restart` None): bitsandbytes
0.51.0 ends the process at the first step after a paged optimizer's `load_state_dict`, printing "Error invalid
argument at line 609 in file /src/csrc/pythonInterface.cpp" and exiting 1, with no exception to catch. That is so
with TensorQuill off and with it not imported, for both paged variants and for a checkpoint read with
`weights_only` True or False (measured Dec 14, 2026: RTX PRO 6000, PyTorch 2.15.0 with CUDA 13.2); the same
optimizers took three steps without a load. Its capture arm and its arm without capture each run the six steps in
one piece.

Each variant runs three times from the same seed: four steps, a checkpoint (adapter, optimizer and scheduler state)
written with `torch.save`, a fresh model and optimizer loading it, and two steps more, once with TensorQuill off and
once on (`updates=True`, every step, `start_step=4` after the restart, the load recorded with
`session.checkpoint`); and six steps without a restart. `check` fails unless the frozen base weights are unchanged
bit for bit, the restarted run ends equal to the uninterrupted one, capture on ends equal to capture off, the
records read steps 0 to 5 with the scheduler's learning rate, the gradient norms of the trainable tensors after
clipping (and nothing frozen), the total `clip_grad_norm_` returned and the load at step 4, and `update_rms` is recorded
only for `torch.optim.AdamW`: for a bitsandbytes optimizer the record must say `update_not_read` until a compatible
direction is exposed and verified.

    python examples/quantized_adamw_lora_check.py --optim adamw_torch --device cpu           runs here
    python examples/quantized_adamw_lora_check.py --optim paged_adamw_8bit --device cuda     needs CUDA and bitsandbytes

Prints one JSON object and exits 0 when every check passed, 1 when one failed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

import tensorquill as tq

BITSANDBYTES = ("adamw_bnb_8bit", "adamw_8bit", "paged_adamw_32bit", "paged_adamw_8bit")
VARIANTS = ("adamw_torch",) + BITSANDBYTES
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
SAVE, END = 4, 6
MIN_8BIT_SIZE, MIN_PAGED_SIZE = 4096, 100_000


def eight_bit(variant: str) -> bool:
    return "8bit" in variant


def paged(variant: str) -> bool:
    return "paged" in variant


def tiny_lora(device: str) -> torch.nn.Module:
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(7)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=256, hidden_size=512, intermediate_size=1024, num_hidden_layers=2, num_attention_heads=8,
        num_key_value_heads=4, max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0,
        use_cache=False))
    torch.manual_seed(8)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0,
                                             target_modules=TARGETS, modules_to_save=["lm_head"], init_lora_weights=False))
    return model.to(device)


def optimizer_for(variant: str, model: torch.nn.Module, folder: Path, device: str) -> Any:
    """The optimizer `Trainer` would build for `optim=variant`, over the trainable parameters."""
    from transformers import Trainer, TrainingArguments

    args = TrainingArguments(output_dir=str(folder), optim=variant, learning_rate=1e-3, weight_decay=0.0,
                             use_cpu=device == "cpu", report_to=[])
    cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)
    return cls([p for p in model.parameters() if p.requires_grad], **kwargs)


def scheduler_for(optimizer: Any) -> Any:
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / 3))


def batch(step: int, device: str) -> torch.Tensor:
    generator = torch.Generator().manual_seed(100 + step)
    return torch.randint(3, 256, (2, 24), generator=generator).to(device)


def trainable_names(model: torch.nn.Module) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def state_kinds(model: torch.nn.Module, optimizer: Any) -> dict[str, dict[str, Any]]:
    """For each trainable tensor: elements, and its first state tensor's dtype and whether it is paged."""
    out = {}
    for name, p in model.named_parameters():
        state = optimizer.state.get(p) if p.requires_grad else None
        if not state:
            continue
        first = state.get("state1", state.get("exp_avg"))
        out[name] = dict(numel=p.numel(), dtype=str(first.dtype), paged=bool(getattr(first, "is_paged", False)))
    return out


def run(variant: str, device: str, folder: Path, *, capture: bool, restart: bool) -> dict[str, Any]:
    """Train six steps, restarting from a checkpoint after four when `restart`. Returns the final trainable and
    frozen tensors, the records, what each step was given and the optimizer state seen before and after the restart."""
    sink = tq.MemorySink() if capture else None
    out: dict[str, Any] = dict(rates=[], norms=[], clipped=[], after_clip=[], kinds=[], frozen_changed=[], reloaded=None)
    spans = [(0, SAVE), (SAVE, END)] if restart else [(0, END)]
    checkpoint = folder / f"{variant}-{'on' if capture else 'off'}.pt"
    for start, stop in spans:
        model = tiny_lora(device)
        frozen = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if not p.requires_grad}
        optimizer = optimizer_for(variant, model, folder, device)
        scheduler = scheduler_for(optimizer)
        state = None
        if start:
            state = torch.load(checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(state["model"], strict=False)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            out["reloaded"] = state_kinds(model, optimizer)
        session = tq.init(model, sink=sink, run_id=f"lora-{variant}", every=1, updates=True, start_step=start,
                          heartbeat_seconds=None, stack_seconds=None) if capture else None
        try:
            if session is not None and state is not None:
                session.checkpoint(state, event="load", model_state=state["model"])
            names = {p: n for n, p in model.named_parameters() if p.requires_grad}
            for step in range(start, stop):
                tokens = batch(step, device)
                loss = model(input_ids=tokens, labels=tokens).loss
                loss.backward()
                out["norms"].append({names[p]: float(torch.linalg.vector_norm(p.grad.detach().float())) for p in names})
                out["clipped"].append(float(torch.nn.utils.clip_grad_norm_(list(names), 1.0)))
                out["after_clip"].append({names[p]: float(torch.linalg.vector_norm(p.grad.detach().float())) for p in names})
                out["rates"].append([group["lr"] for group in optimizer.param_groups])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if step == start:
                    out["kinds"].append(state_kinds(model, optimizer))
        finally:
            if session is not None:
                session.close()
        out["frozen_changed"] += [f"{n} (steps {start} to {stop - 1})" for n, p in model.named_parameters()
                                  if not p.requires_grad and not torch.equal(frozen[n], p.detach().cpu())]
        if stop == SAVE:
            torch.save(dict(model={n: p.detach() for n, p in model.named_parameters() if p.requires_grad},
                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), step=SAVE), checkpoint)
    out["trainable"] = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    out["optimizer"] = type(optimizer)
    out["records"] = sink.records if sink is not None else []
    return out


def check(variant: str, device: str = "cpu", folder: str | Path | None = None) -> dict[str, Any]:
    """Run the three arms of `variant` and return what failed (`failures`, empty when all passed) with what was
    seen."""
    with tempfile.TemporaryDirectory() as scratch:
        where = Path(folder) if folder else Path(scratch)
        where.mkdir(parents=True, exist_ok=True)
        restart = not paged(variant)
        off = run(variant, device, where, capture=False, restart=restart)
        on = run(variant, device, where, capture=True, restart=restart)
        whole = run(variant, device, where, capture=False, restart=False)
    failures: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    names = list(off["trainable"])
    require(bool(names) and all("lora_" in n or "modules_to_save" in n for n in names), f"unexpected trainable tensors {names}")
    require(any("lm_head" in n and "modules_to_save" in n for n in names), "no trainable lm_head copy")
    sizes = {n: t.numel() for n, t in off["trainable"].items()}
    require(any(s >= MIN_8BIT_SIZE and "lora_" in n for n, s in sizes.items()), "no LoRA tensor reaches min_8bit_size")
    require(any(s >= MIN_PAGED_SIZE for s in sizes.values()), "no trainable tensor is large enough to be paged")
    for arm in (off, on, whole):
        require(not arm["frozen_changed"], f"frozen tensors changed: {arm['frozen_changed']}")
    for n in names:
        require(torch.equal(off["trainable"][n], whole["trainable"][n]), f"restart changed {n}")
        require(torch.equal(off["trainable"][n], on["trainable"][n]), f"capture changed {n}")
    require(off["norms"] == on["norms"] and off["norms"] == whole["norms"], "gradients differ between arms")
    for when, kinds in zip(("after step 0", "after the restart's first step"), on["kinds"]):
        if eight_bit(variant):
            require(any(k["dtype"] == "torch.uint8" for n, k in kinds.items() if "lora_" in n), f"{when}: no LoRA tensor has 8-bit state")
            require(all(k["dtype"] == "torch.uint8" for k in kinds.values() if k["numel"] >= MIN_8BIT_SIZE),
                    f"{when}: a tensor over min_8bit_size kept 32-bit state: {kinds}")
        else:
            require(all(k["dtype"] == "torch.float32" for k in kinds.values()), f"{when}: unexpected state dtype: {kinds}")
    require(len(on["kinds"]) == 1 + restart, f"state read {len(on['kinds'])} times, not {1 + restart}")
    require(any(k["paged"] for k in on["kinds"][0].values()) == paged(variant), f"after step 0: paged state is not as {variant} says")
    records = on["records"]
    require([r["step"] for r in records] == list(range(END)), f"steps {[r['step'] for r in records]}")
    for i, record in enumerate(records):
        require(record.get("lr") == on["rates"][i], f"step {i}: lr {record.get('lr')} is not {on['rates'][i]}")
        norms = record.get("grad_norms", {})
        require(set(norms) == set(names), f"step {i}: gradient norms of {sorted(set(norms) ^ set(names))}")
        require(all(math.isclose(norms[n], on["after_clip"][i][n], rel_tol=1e-5, abs_tol=1e-12) for n in names if n in norms),
                f"step {i}: gradient norms differ from the clipped gradients")
        require(math.isclose(record.get("clip_grad_norm", -1.0), on["clipped"][i], rel_tol=1e-5), f"step {i}: clip_grad_norm")
    loads = [r["step"] for r in records if "load" in (r.get("checkpoint") or {})]
    require(loads == ([SAVE] if restart else []), f"checkpoint loads recorded at {loads}")
    measured = [r for r in records if "update_rms" in r]
    reasons = {k: v for r in records for k, v in (r.get("update_not_read") or {}).items()}
    if on["optimizer"] is torch.optim.AdamW:
        require(len(measured) == END and all(set(r["update_rms"]) == set(names) for r in measured), "update_rms not read")
        require(reasons == {}, f"update_not_read {reasons}")
    else:
        require(measured == [], "update_rms recorded for a bitsandbytes optimizer")
        require(on["optimizer"].__name__ in reasons, f"update_not_read {reasons}")
    return dict(variant=variant, device=device, optimizer=f"{on['optimizer'].__module__}.{on['optimizer'].__name__}",
                failures=failures, state=on["kinds"], reloaded=on["reloaded"], restarted=restart,
                paged_after_restart=any(k["paged"] for k in on["kinds"][-1].values()) if restart and on["kinds"] else None,
                update_not_read=reasons, steps=[r["step"] for r in records],
                torch=torch.__version__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--optim", choices=VARIANTS, default="adamw_torch")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None, help="a folder for the checkpoints (default: a temporary one)")
    args = parser.parse_args(argv)
    result = check(args.optim, args.device, args.out)
    print(json.dumps(result, default=str))
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
