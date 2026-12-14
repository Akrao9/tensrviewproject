"""Offline framework checks with tiny, randomly initialized models.

Run one case per process. For multi-rank checks use torchrun on one node with a
shared output directory. Each rank validates its own data and writes its own result.
See FRAMEWORK_CHECKS.md for the release matrix and the commands.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from collections import Counter
from pathlib import Path

import torch
from torch import nn

import tensorquill as tq


SAVE, END, ACCUM = 4, 6, 2


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def capture_options(sink, case):
    return dict(sink=sink, run_id=case, every=1, heartbeat_seconds=None, stack_seconds=None)


def state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters()}


def tiny_lm():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(17)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, use_cache=False,
    ))


def sft_inputs():
    """The tokenizer, dataset and LoRA settings of the TRL case. The chat template gives exactly three targets per
    example: two answer tokens and the assistant terminator."""
    from datasets import Dataset
    from peft import LoraConfig
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2, "user": 3, "assistant": 4, "q": 5, "a": 6, "b": 7}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                         eos_token="<eos>", unk_token="<unk>")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] + ' ' }}"
        "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] + ' ' + eos_token }}"
        "{% endgeneration %}{% else %}{{ m['content'] }}{% endif %}{{ ' ' }}{% endfor %}"
    )
    messages = [{"role": "user", "content": "q q"}, {"role": "assistant", "content": "a b"}]
    return dict(processing_class=tokenizer, train_dataset=Dataset.from_dict({"messages": [messages] * 64}),
                peft_config=LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))


def huggingface(args, folder, sink):
    from transformers import Trainer, TrainingArguments
    from tensorquill.huggingface import TensorQuillCallback

    sft = args.case == "trl"
    if sft:
        from trl import SFTConfig, SFTTrainer
    for start, stop in [(0, SAVE), (SAVE, END)]:
        if args.compile:
            from trainer_ddp_check import recompiled_frames, reset_compile_state, split_breaks
            reset_compile_state()
        model = tiny_lm()
        sample = dict(input_ids=[3, 5, 4, 6, 7, 2], labels=[-100, -100, -100, 6, 7, 2])
        inputs = sft_inputs() if sft else dict(train_dataset=[sample] * 64)
        config = (SFTConfig if sft else TrainingArguments)(
            output_dir=str(folder), use_cpu=args.device == "cpu", max_steps=stop, save_steps=SAVE,
            per_device_train_batch_size=1, gradient_accumulation_steps=ACCUM, lr_scheduler_type="constant",
            logging_steps=1, report_to=[], disable_tqdm=True, dataloader_pin_memory=False,
            bf16=args.precision == "bf16", fp16=args.precision == "fp16", torch_compile=args.compile,
            torch_compile_backend="aot_eager" if args.compile and args.device == "cpu" else None,
            **(dict(assistant_only_loss=True, max_length=32, gradient_checkpointing=False) if sft else {}),
        )
        callbacks = [] if sink is None else [TensorQuillCallback(
            **capture_options(sink, args.case), batch_stats=True, shift_labels=True)]
        trainer = (SFTTrainer if sft else Trainer)(model=model, args=config, callbacks=callbacks, **inputs)
        require(trainer.args.device.type == args.device, "Trainer device mismatch")
        before = state(trainer.model)
        if sft:
            trainable = {n for n, p in trainer.model.named_parameters() if p.requires_grad}
            require(trainable and all("lora_" in n for n in trainable), "expected only LoRA weights to train")
        trainer.train(resume_from_checkpoint=str(folder / f"checkpoint-{start}") if start else None)
        require(trainer.state.global_step == stop, f"Trainer stopped at {trainer.state.global_step}")
        if args.compile:
            compiled, repeated = recompiled_frames(torch._dynamo.utils.get_compilation_metrics())
            wrapper, other = split_breaks(torch._dynamo.utils.counters["graph_break"])
            args.graphs.append(dict(capture=sink is not None, start=start, compiled=compiled,
                                    recompiled=repeated, wrapper_breaks=wrapper, other_breaks=other))
            require(compiled > 0 and not repeated, f"unexpected compilation: {args.graphs[-1]}")
            if sink is not None:
                control = next(g for g in args.graphs if not g["capture"] and g["start"] == start)
                for category in ("wrapper_breaks", "other_breaks"):
                    added = Counter(args.graphs[-1][category]) - Counter(control[category])
                    require(not added, f"capture added graph breaks at step {start}: {added}")
        after = state(trainer.model)
        if sft:
            changed = {n for n in before if not torch.equal(before[n], after[n])}
            require(changed and changed <= trainable, f"expected only adapter updates, got {changed}")
    if sink is not None:
        for row in sink.records:
            data = row["data"]
            require(data["batches_counted"] == ACCUM and data["loss_tokens"] == 3 * ACCUM,
                    f"incorrect shifted target count at {row['step']}: {data}")
            if sft:
                norms = row["grad_norms"]
                require(norms and all("lora_" in name for name in norms), "unexpected LoRA gradient coverage")
    return after


def accelerate_loop(args, folder, sink):
    """A standalone Accelerate loop with clipping, accumulation and a resume. The records are read after both sessions
    have closed, because `flush()` only enqueues."""
    from accelerate import Accelerator
    from tensorquill.accelerator import watch_accelerator

    expected = []
    accelerator = Accelerator(cpu=args.device == "cpu", gradient_accumulation_steps=ACCUM,
                              mixed_precision="no" if args.precision == "fp32" else args.precision)
    require(accelerator.num_processes == args.world, "Accelerate world size mismatch")
    require(accelerator.device.type == args.device, "Accelerate device mismatch")
    for start, stop in [(0, SAVE), (SAVE, END)]:
        torch.manual_seed(11)
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        model, opt = accelerator.prepare(model, opt)
        with tq.init(model, **capture_options(sink, args.case), scaler=accelerator.scaler,
                     enabled=sink is not None, start_step=start) as session:
            if sink is not None:
                watch_accelerator(session)
            if start:
                accelerator.load_state(str(folder))
            for step in range(start, stop):
                losses = []
                for micro in range(ACCUM):
                    with accelerator.accumulate(model):
                        x = torch.full((2, 8), (step + micro + 1) / 10, device=accelerator.device)
                        with accelerator.autocast():
                            loss = model(x).float().square().mean()
                        accelerator.backward(loss)
                        losses.append(float(loss.detach()))
                        require(accelerator.sync_gradients == (micro == ACCUM - 1), "wrong accumulation boundary")
                        if accelerator.sync_gradients:
                            norm = accelerator.clip_grad_norm_(model.parameters(), 0.05)
                        opt.step()
                        opt.zero_grad()
                expected.append((sum(losses) / ACCUM, float(norm), opt.step_was_skipped))
            if not start:
                accelerator.save_state(str(folder))
        final = state(accelerator.unwrap_model(model))
        accelerator.free_memory()
    if sink is not None:
        for row, (loss, norm, skipped) in zip(sink.records, expected, strict=True):
            require(math.isclose(row["scalars"]["train/loss"], loss, rel_tol=1e-5), "wrong accumulated loss")
            require(math.isclose(row["clip_grad_norm"], norm, rel_tol=1e-5), "wrong pre-clip norm")
            if accelerator.scaler is not None:
                require(row["step_skipped"] == skipped and "grad_scale" in row, "wrong GradScaler outcome")
    return final


def lightning(args, folder, sink):
    import lightning.pytorch as L
    from tensorquill.lightning import TensorQuillCallback

    class LateRestore(L.strategies.SingleDeviceStrategy):
        @property
        def restore_checkpoint_after_setup(self):
            return True

    class Module(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))

        def training_step(self, batch, batch_idx):
            return self.net(batch).float().square().mean()

        def train_dataloader(self):
            return torch.utils.data.DataLoader(torch.ones(SAVE * ACCUM * 2 * args.world, 8), batch_size=2)

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=0.001)

    precision = {"bf16": "bf16-mixed", "fp16": "16-mixed", "fp32": "32-true"}[args.precision]
    checkpoint = folder / "four.ckpt"
    for start, stop in [(0, SAVE), (SAVE, END)]:
        torch.manual_seed(11)
        model = Module()
        callbacks = [] if sink is None else [TensorQuillCallback(**capture_options(sink, args.case))]
        saver = L.callbacks.ModelCheckpoint(dirpath=folder, filename="four", every_n_train_steps=SAVE,
                                             save_top_k=-1, save_on_train_epoch_end=False)
        strategy = LateRestore(args.device) if args.world == 1 else "ddp"
        if args.fsdp:
            strategy = L.strategies.FSDPStrategy(auto_wrap_policy={nn.Linear}, state_dict_type="full")
        trainer = L.Trainer(default_root_dir=folder, max_steps=stop, logger=False, callbacks=[*callbacks, saver],
                            accelerator=args.device, devices=args.world, strategy=strategy, precision=precision,
                            accumulate_grad_batches=ACCUM, enable_model_summary=False, enable_progress_bar=False)
        trainer.fit(model, ckpt_path=checkpoint if start else None)
        require(trainer.global_step == stop, "wrong Lightning global_step")
    return state(model)


def deepspeed_loop(args, folder, sink):
    """DeepSpeed ZeRO-2 with steps recorded by hand. ZeRO-2 runs the optimizer on flattened partitions, so the check
    observes the engine's own updates."""
    import deepspeed

    config = dict(train_micro_batch_size_per_gpu=2, gradient_accumulation_steps=ACCUM,
                  zero_optimization=dict(stage=2), gradient_clipping=1.0,
                  fp16=dict(enabled=args.precision == "fp16", initial_scale_power=8),
                  bf16=dict(enabled=args.precision == "bf16"))
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    outcomes = []
    for start, stop in [(0, SAVE), (SAVE, END)]:
        torch.manual_seed(11)
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=opt, config=config)
        require(engine.device.type == args.device, "DeepSpeed device mismatch")
        if start:
            path, _ = engine.load_checkpoint(str(folder), tag="four")
            require(path and engine.global_steps == start, "DeepSpeed failed to restore the step")
        with tq.init(engine.module, **capture_options(sink, args.case), enabled=sink is not None,
                     auto_step=False, start_step=engine.global_steps, grads=False, weights=False) as session:
            x = torch.ones((2, 8), dtype=dtype, device=engine.device)
            for step in range(start, stop):
                for micro in range(ACCUM):
                    loss = engine(x).float().square().mean()
                    overflow = args.precision == "fp16" and step == 2
                    engine.backward(loss * float("inf") if overflow else loss)
                    boundary = engine.is_gradient_accumulation_boundary()
                    require(boundary == (micro == ACCUM - 1), "bad accumulation boundary")
                    rates = engine.get_lr()
                    engine.step()
                    if boundary:
                        applied = engine.was_step_applied()
                        require(engine.global_steps == step + 1 and applied != overflow, "incorrect update outcome")
                        outcomes.append(not applied)
                        if sink is not None:
                            session.record_step(step=engine.global_steps - 1, loss=loss, lr=rates,
                                                grad_norm=engine.get_global_grad_norm(), update_successful=applied)
            if not start:
                engine.save_checkpoint(str(folder), tag="four")
        final = state(engine.module)
        engine.destroy()
    if sink is not None:
        require([r["step_skipped"] for r in sink.records] == outcomes, "wrong skipped steps")
        require(all(r.get("clip_grad_norm") is not None for r in sink.records if not r["step_skipped"]),
                "no global norm on applied step")
    return final


def main():
    """Run one case with capture off and on and compare them. The rank's output folder must be new: an existing one
    raises, so earlier attempts are not read and another invocation's evidence is not overwritten."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["accelerate", "trainer", "trl", "lightning", "deepspeed"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--fsdp", action="store_true", help="Lightning FSDP on two or more GPUs")
    parser.add_argument("--compile", action="store_true", help="Trainer with Inductor on CUDA or aot_eager on CPU")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.graphs = []
    args.rank = int(os.environ.get("RANK", 0))
    args.world = int(os.environ.get("WORLD_SIZE", 1))
    if args.device == "cuda":
        require(torch.cuda.is_available(), "CUDA requested but unavailable")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        if args.precision == "bf16":
            require(torch.cuda.is_bf16_supported(), "BF16 unavailable")
    elif args.precision == "fp16":
        parser.error("use CUDA for FP16")
    if args.fsdp and (args.case != "lightning" or args.device != "cuda" or args.world < 2):
        parser.error("--fsdp requires Lightning on at least two CUDA ranks")
    if args.compile and args.case != "trainer":
        parser.error("--compile is for Trainer")
    if args.case == "deepspeed" and "LOCAL_RANK" not in os.environ:
        parser.error("launch DeepSpeed with torchrun, including on one device")
    out = args.out / f"rank-{args.rank}"
    out.mkdir(parents=True)
    run = {"trainer": huggingface, "trl": huggingface, "accelerate": accelerate_loop,
           "lightning": lightning, "deepspeed": deepspeed_loop}[args.case]
    reference = run(args, args.out / "off", None)
    sink = tq.MemorySink()
    measured = run(args, args.out / "on", sink)
    rows = sink.records
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    require([r["step"] for r in rows] == list(range(END)), "missing or repeated steps")
    require(all(r["rank"] == args.rank for r in rows), "rank mismatch")
    if args.case != "deepspeed":
        loads = [r["step"] for r in rows if "load" in r.get("checkpoint", {})]
        require(loads == [SAVE], f"expected a single load at {SAVE}, got {loads}")
    require(all(math.isfinite(r["scalars"]["train/loss"]) for r in rows), "nonfinite loss")
    require(measured.keys() == reference.keys() and measured, "inconsistent final parameter names")
    for name, value in measured.items():
        require(torch.isfinite(value).all(), f"nonfinite final parameter {name}")
        torch.testing.assert_close(value, reference[name], rtol=0, atol=0, msg=f"capture changed {name}")
    evidence = tq.build_evidence(rows)
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2))
    require(not evidence["incidents"], f"unexpected incidents: {evidence['incidents']}")
    packages = {"accelerate": ["accelerate"], "trainer": ["transformers", "accelerate"],
                "trl": ["transformers", "accelerate", "trl", "peft", "datasets"],
                "lightning": ["lightning"], "deepspeed": ["deepspeed"]}
    versions = {p: importlib.metadata.version(p) for p in packages[args.case]}
    unchecked = [item["check"] for item in evidence.get("not_checked", [])]
    require(set(unchecked) <= ({"resume_data"} if args.case in ("trainer", "trl") else set()),
            f"unexpected coverage gaps: {unchecked}")
    result = dict(case=args.case, torch=torch.__version__, packages=versions, device=args.device, precision=args.precision,
                  rank=args.rank, world_size=args.world, steps=len(rows), fsdp=args.fsdp, compiled=args.compile,
                  graphs=args.graphs, health=evidence["run_state"]["state"], not_checked=unchecked, passed=True)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print("PASS", {key: value for key, value in result.items() if key != "graphs"})


if __name__ == "__main__":
    main()
