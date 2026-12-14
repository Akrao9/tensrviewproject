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
from tensorquill.evidence import resolve_attempts


SAVE, END, ACCUM = 4, 6, 2
ROWS, ORDER_SEED, OFFSET = 64, 5, 100
FAULTS = ("none", "repeat", "skip", "new", "second", "text")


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


def text_of(attempt, fault, index):
    """The text the dataset holds at row `index` in attempt `attempt` (0 or 1). The `text` fault gives the resumed
    attempt's rows other texts at the same indices (row i holds text i ^ 1), as a dataset changed between restarts."""
    return index ^ 1 if fault == "text" and attempt == 1 else index


def text_tokens(text):
    """The two prompt tokens that spell text `text` (0 to 63), so every example differs and its text is read back from
    `input_ids` (`read_text`)."""
    return [8 + text // 8, 16 + text % 8]


def read_text(input_ids):
    """The text an example was made from: the inverse of `text_tokens` at positions 1 and 2 of `input_ids`."""
    return (input_ids[1] - 8) * 8 + input_ids[2] - 16


def groups_for(world):
    """The base data order: a fixed permutation of the rows in groups of `world`, one group for each microbatch
    position, rank r reading the r-th row of each group (Accelerate's `BatchSamplerShard` over a batch size of 1)."""
    order = torch.randperm(ROWS, generator=torch.Generator().manual_seed(ORDER_SEED)).tolist()
    return [order[g * world:(g + 1) * world] for g in range(ROWS // world)]


def resumed_groups(groups, fault):
    """The data order the resumed attempt is given. The `Trainer` skips the first `SAVE * ACCUM` positions on resume, so
    positions 8 and 9 are step 4's two microbatches: `repeat` puts step 1's there, `skip` step 5's, `new` two groups
    no step of the run drew, `second` changes only the second microbatch; `none` and `text` keep the order."""
    head, at = groups[:SAVE * ACCUM], SAVE * ACCUM
    if fault == "repeat":
        return head + groups[2:4] + groups[at + 2:]
    if fault == "skip":
        return head + groups[at + 2:] + groups[at:at + 2]
    if fault == "new":
        return head + groups[-2:] + groups[at + 2:-2] + groups[at:at + 2]
    if fault == "second":
        return head + [groups[at], groups[-1]] + groups[at + 2:-1] + [groups[at + 1]]
    return list(groups)


def expected_resume(overlap, fault):
    """What the evidence must say of the data at the resumed step: None when the resumed batch is the one the run drew
    there, `"unavailable"` when no earlier attempt reached the step and the batch was drawn nowhere before, else the
    finding, its basis and the step it matched."""
    if not overlap:
        if fault == "repeat":
            return dict(finding="repeated", basis="lookup", matched_step=1)
        return "unavailable"
    return {"none": None, "text": None,
            "repeat": dict(finding="repeated", basis="same_step", matched_step=1),
            "skip": dict(finding="skipped", basis="same_step", matched_step=SAVE + 1),
            "new": dict(finding="differs", basis="same_step", matched_step=None),
            "second": dict(finding="differs", basis="same_step", matched_step=None)}[fault]


class FixedOrder(torch.utils.data.Sampler):
    """A sampler that yields the rows of `groups` in order, the same on every rank and in both arms."""

    def __init__(self, groups):
        self.order = [index for group in groups for index in group]

    def __iter__(self):
        return iter(self.order)

    def __len__(self):
        return len(self.order)


def ordered(base):
    """`base` (`Trainer` or `SFTTrainer`) with its sampler replaced by `FixedOrder` over `tq_groups`, and each
    microbatch's texts, read from the `input_ids` `training_step` is given, kept in `tq_seen` with the step."""

    class Ordered(base):
        def _get_train_sampler(self, train_dataset=None):
            return FixedOrder(self.tq_groups)

        def training_step(self, model, inputs, *args, **kwargs):
            self.tq_seen.append((self.state.global_step, [read_text(row) for row in inputs["input_ids"].tolist()]))
            return super().training_step(model, inputs, *args, **kwargs)

    return Ordered


def sft_inputs(texts):
    """The tokenizer, dataset and LoRA settings of the TRL case, one example for each of `texts`. The chat template gives
    exactly three targets per example: two answer tokens and the assistant terminator."""
    from datasets import Dataset
    from peft import LoraConfig
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2, "user": 3, "assistant": 4, "q": 5, "a": 6, "b": 7,
             **{f"w{k}": 8 + k for k in range(16)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                         eos_token="<eos>", unk_token="<unk>")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] + ' ' }}"
        "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] + ' ' + eos_token }}"
        "{% endgeneration %}{% else %}{{ m['content'] }}{% endif %}{{ ' ' }}{% endfor %}"
    )
    messages = [[{"role": "user", "content": " ".join(f"w{t - 8}" for t in text_tokens(text))},
                 {"role": "assistant", "content": "a b"}] for text in texts]
    return dict(processing_class=tokenizer, train_dataset=Dataset.from_dict({"messages": messages}),
                peft_config=LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))


def huggingface(args, folder, sink):
    """Trainer or TRL over distinct examples in an injected order (`ordered`). Without `--overlap` the first attempt
    stops at the save after step 3; with it, it goes on through steps 4 and 5 before the step-4 checkpoint is loaded, so
    the run's history holds the batches the resumed attempt replays. The texts each microbatch trained on are kept in
    `args.seen[arm]` as `(attempt, step, microbatch, texts)`."""
    from transformers import Trainer, TrainingArguments
    from tensorquill.huggingface import TensorQuillCallback

    sft = args.case == "trl"
    if sft:
        from trl import SFTConfig, SFTTrainer
    seen = args.seen.setdefault("off" if sink is None else "on", [])
    base = groups_for(args.world)
    for attempt, (start, stop) in enumerate([(0, END if args.overlap else SAVE), (SAVE, END)]):
        if args.compile:
            from trainer_ddp_check import recompiled_frames, reset_compile_state, split_breaks
            reset_compile_state()
        model = tiny_lm()
        texts = [text_of(attempt, args.fault, index) for index in range(ROWS)]
        examples = [dict(input_ids=[3, *text_tokens(text), 4, 6, 7, 2], labels=[-100] * 4 + [6, 7, 2]) for text in texts]
        inputs = sft_inputs(texts) if sft else dict(train_dataset=examples)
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
        trainer = ordered(SFTTrainer if sft else Trainer)(model=model, args=config, callbacks=callbacks, **inputs)
        trainer.tq_groups = resumed_groups(base, args.fault) if attempt else base
        trainer.tq_seen = []
        require(trainer.args.device.type == args.device, "Trainer device mismatch")
        before = state(trainer.model)
        if sft:
            trainable = {n for n, p in trainer.model.named_parameters() if p.requires_grad}
            require(trainable and all("lora_" in n for n in trainable), "expected only LoRA weights to train")
        trainer.train(resume_from_checkpoint=str(folder / f"checkpoint-{start}") if start else None)
        require(trainer.state.global_step == stop, f"Trainer stopped at {trainer.state.global_step}")
        steps = [step for step, _ in trainer.tq_seen]
        seen.extend((attempt, step, steps[:index].count(step), texts) for index, (step, texts) in enumerate(trainer.tq_seen))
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


def expected_seen(args):
    """The `(attempt, step, microbatch, texts)` this rank must train on, from the injected orders: rank r reads the r-th
    row of the group at position `step * ACCUM + microbatch`, the resumed attempt after the positions it skips."""
    base = groups_for(args.world)
    plan = [(0, END if args.overlap else SAVE), (SAVE, END)]
    return [(attempt, step, micro, [text_of(attempt, args.fault, groups[step * ACCUM + micro][args.rank])])
            for attempt, (start, stop) in enumerate(plan)
            for groups in [resumed_groups(base, args.fault) if attempt else base]
            for step in range(start, stop) for micro in range(ACCUM)]


def continuity_failures(args, rows, evidence, seen_off, seen_on):
    """What breaks batch continuity across the resume, as sentences (none when it holds). The control and capture arms
    trained on the same texts, as the injected orders say; each attempt's recorded `batch_hash` is the hash of the
    sample indices that attempt actually trained on at that step, both microbatches; the rolled-back history holds the
    first attempt's steps before `SAVE` and the resumed attempt's from it; and the evidence says at step `SAVE` what
    `expected_resume` says. With the `text` fault the recorded identity cannot change, since it hashes indices and the
    indices are the same: that limit is held as such."""
    from tensorquill.data import batch_hash

    failures = []
    if seen_on != seen_off:
        failures.append("the control and capture arms trained on different texts")
    if seen_on != expected_seen(args):
        failures.append(f"the texts trained on are not the injected order: {seen_on}")
    attempts = list(dict.fromkeys(r["attempt"] for r in rows))
    plan = [range(0, END if args.overlap else SAVE), range(SAVE, END)]
    if len(attempts) != 2:
        return failures + [f"expected two attempts, got {len(attempts)}"]
    trained = {}
    for attempt, step, _, texts in seen_on:
        indices = [text_of(attempt, args.fault, text) for text in texts]
        trained.setdefault((attempt, step), []).append(indices)
    hashes = {}
    for number, (attempt, steps) in enumerate(zip(attempts, plan)):
        mine = [r for r in rows if r["attempt"] == attempt]
        if [r["step"] for r in mine] != list(steps):
            failures.append(f"attempt {number} recorded steps {[r['step'] for r in mine]}, not {list(steps)}")
        for r in mine:
            hashes[number, r["step"]] = r["data"].get("batch_hash")
            wanted = batch_hash(*trained.get((number, r["step"]), []))
            if r["data"].get("batch_hash") != wanted:
                failures.append(f"attempt {number} step {r['step']}: recorded {r['data'].get('batch_hash')}, trained on"
                                f" {trained.get((number, r['step']))} ({wanted})")
    history = resolve_attempts(rows)
    if [(r["step"], r["attempt"]) for r in history] != [(s, attempts[int(s >= SAVE)]) for s in range(END)]:
        failures.append(f"rolled-back history {[(r['step'], r['attempt']) for r in history]}")
    for r in history:
        if r["data"].get("batch_hash") != hashes.get((int(r["step"] >= SAVE), r["step"])):
            failures.append(f"rolled-back history step {r['step']} holds another attempt's batch")
    if args.overlap and args.fault == "text":
        if hashes.get((1, SAVE)) != hashes.get((0, SAVE)):
            failures.append("the same indices with other texts changed the recorded identity")
        if [s[3] for s in seen_on if s[:2] == (0, SAVE)] == [s[3] for s in seen_on if s[:2] == (1, SAVE)]:
            failures.append("the text fault did not change the texts trained on")
    found = [i for i in evidence["incidents"] if i["kind"] == "resume_data_mismatch"]
    listed = [n for n in evidence.get("not_checked", []) if n["check"] == "resume_data"]
    wanted = expected_resume(args.overlap, args.fault)
    if wanted is None and (found or listed):
        failures.append(f"a matching resume read {found or listed}")
    elif wanted == "unavailable":
        if found or [n["step"] for n in listed] != [SAVE] or "drew the resumed batch nowhere" not in listed[0]["reason"]:
            failures.append(f"a resume with no reference read {found or listed}")
        elif evidence["kind_checks"]["resume_data_mismatch"]["value"] != "unavailable":
            failures.append(f"resume_data_mismatch reads {evidence['kind_checks']['resume_data_mismatch']['value']}")
    elif isinstance(wanted, dict):
        change = found[0]["changes"][0] if found and found[0].get("changes") else {}
        got = {key: change.get(key) for key in (*wanted, "step", "attempt", "previous_attempt", "resumed_hash")}
        want = {**wanted, "step": SAVE, "attempt": attempts[1], "previous_attempt": attempts[0],
                "resumed_hash": hashes.get((1, SAVE))}
        if len(found) != 1 or found[0]["step"] != SAVE or got != want or listed:
            failures.append(f"expected {want} at step {SAVE}, got {found or listed}")
    return failures


def unexpected_gaps(case, precision, expected, not_checked):
    """The checks among a run's `not_checked` entries that the run may not list. `resume_data` may be listed where the
    resume has no batch to compare with (`expected` is "unavailable"). The FP16 ZeRO-2 case may list `resume_lr` once,
    at step `SAVE`: read by the updates applied, its history before the resume is too short for the rule to follow
    (`deepspeed_loop`); listed at another step, twice, or under another case or precision it is a gap like any other."""
    allowed = {"resume_data"} if expected == "unavailable" else set()
    bent = [item.get("step") for item in not_checked if item["check"] == "resume_lr"]
    if case == "deepspeed" and precision == "fp16" and bent == [SAVE]:
        allowed.add("resume_lr")
    return [item["check"] for item in not_checked if item["check"] not in allowed]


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


def lightning(args, folder, sink, base=None):
    """Lightning with a late restore on one device (the order FSDP gives) or DDP and FSDP on several. With `base`, each
    attempt's callback is given an explicit `start_step` (`base` and `base + SAVE`), which must win over the step the
    trainer restores."""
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
        explicit = {} if base is None else dict(start_step=base + start)
        callbacks = [] if sink is None else [TensorQuillCallback(**capture_options(sink, args.case), **explicit)]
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


def lightning_offset(args, reference):
    """A third Lightning arm whose callbacks are given an explicit `start_step` of `OFFSET` and `OFFSET + SAVE`: its
    records must read steps `OFFSET` to `OFFSET + 5` with the load on `OFFSET + SAVE`, and its final parameters must equal
    the control's. Returns the steps it recorded."""
    sink = tq.MemorySink()
    final = lightning(args, args.out / "offset", sink, base=OFFSET)
    rows = sink.records
    (args.out / f"rank-{args.rank}" / "records-offset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    steps = [r["step"] for r in rows]
    require(steps == [OFFSET + s for s in range(END)], f"an explicit start_step gave steps {steps}")
    loads = [r["step"] for r in rows if "load" in r.get("checkpoint", {})]
    require(loads == [OFFSET + SAVE], f"an explicit start_step put the load at {loads}")
    require(final.keys() == reference.keys(), "inconsistent final parameter names")
    for name, value in final.items():
        torch.testing.assert_close(value, reference[name], rtol=0, atol=0, msg=f"capture changed {name}")
    return steps


WARMUP = dict(warmup_min_lr=1e-4, warmup_max_lr=1e-3, warmup_num_steps=10, warmup_type="linear")


def zero_rate(applied):
    """The learning rate DeepSpeed's linear `WarmupLR` (`WARMUP`) sets before an update when `applied` updates were
    applied before it: the scheduler starts at iteration -1, which gives the minimum, and `_take_model_step` steps it
    once for each applied update and not on an overflow, so a skipped step leaves the rate where it was."""
    iteration = applied - 1
    low, high = WARMUP["warmup_min_lr"], WARMUP["warmup_max_lr"]
    if iteration < 0:
        return low
    return low + (high - low) * min(1.0, iteration / max(2, WARMUP["warmup_num_steps"]))


def deepspeed_loop(args, folder, sink):
    """DeepSpeed ZeRO-2 with steps recorded by hand. ZeRO-2 runs the optimizer on flattened partitions, so the check
    observes the engine's own updates. A linear warmup moves the learning rate on each applied update, so the rates the
    records hold are checked step by step against the ZeRO optimizer's own groups, against `zero_rate` across the
    resume, and against the control arm's. `engine.get_lr()` reads the same groups, so the warmup and the control are
    the comparisons that can disagree.

    Under FP16 the overflow at step 2 leaves the scheduler where it was. `resume_lr` reads such a history by the
    updates applied where the records show the scheduler held on a skip, as step 3's rate, equal to step 2's, does
    here (since Dec 14, 2026). Read so, the rates before the resume are WarmupLR's minimum twice and one step up, the
    history of an FP32 run resumed at step 3, whose resumed rate the rule's straight line from the first rate does not
    reach either: records built with these rates list `resume_lr` under `not_checked` at step 4, as the FP32 ones
    resumed at 3 do (`test_zero2_fp16_skip_before_the_resume_leaves_resume_lr_unchecked`), so an FP16 run may list it
    there, once (`unexpected_gaps`). The skip is not the cause: resumed one step later, the same records continue the
    run with nothing listed. That is worked out from the rule, not seen: FP16 needs a GPU, and no FP16 ZeRO-2 run has
    been made."""
    import deepspeed

    config = dict(train_micro_batch_size_per_gpu=2, gradient_accumulation_steps=ACCUM,
                  zero_optimization=dict(stage=2), gradient_clipping=1.0,
                  scheduler=dict(type="WarmupLR", params=WARMUP),
                  fp16=dict(enabled=args.precision == "fp16", initial_scale_power=8),
                  bf16=dict(enabled=args.precision == "bf16"))
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    outcomes, expected = [], []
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
                    zero = [group["lr"] for group in engine.optimizer.param_groups]
                    engine.step()
                    if boundary:
                        applied = engine.was_step_applied()
                        require(engine.global_steps == step + 1 and applied != overflow, "incorrect update outcome")
                        expected.append((rates, zero, zero_rate(outcomes.count(False))))
                        outcomes.append(not applied)
                        if sink is not None:
                            session.record_step(step=engine.global_steps - 1, loss=loss, lr=rates,
                                                grad_norm=engine.get_global_grad_norm(), update_successful=applied)
            if not start:
                engine.save_checkpoint(str(folder), tag="four")
        final = state(engine.module)
        engine.destroy()
    args.rates["off" if sink is None else "on"] = [rates for rates, _, _ in expected]
    if sink is not None:
        require(args.rates["on"] == args.rates["off"], f"learning rates differ from the control: {args.rates}")
        for row, (rates, zero, rate) in zip(sink.records, expected, strict=True):
            require(row["lr"] == rates == zero and all(math.isclose(r, rate, rel_tol=1e-6) for r in rates),
                    f"step {row['step']}: recorded lr {row['lr']}, engine {rates}, ZeRO groups {zero}, warmup {rate}")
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
    parser.add_argument("--overlap", action="store_true",
                        help="Trainer and TRL: train through steps 4 and 5 before reloading the step-4 checkpoint")
    parser.add_argument("--fault", choices=FAULTS, default="none",
                        help="Trainer and TRL: the data order or texts the resumed attempt is given")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.graphs = []
    args.seen, args.rates = {}, {}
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
    if (args.overlap or args.fault != "none") and args.case not in ("trainer", "trl"):
        parser.error("--overlap and --fault are for Trainer and TRL")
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
    hf = args.case in ("trainer", "trl")
    if not args.overlap:
        require([r["step"] for r in rows] == list(range(END)), "missing or repeated steps")
    history = resolve_attempts(rows)
    require([r["step"] for r in history] == list(range(END)), "missing or repeated steps after the rollback")
    require(all(r["rank"] == args.rank for r in rows), "rank mismatch")
    if args.case != "deepspeed":
        loads = [r["step"] for r in history if "load" in r.get("checkpoint", {})]
        require(loads == [SAVE], f"expected a single load at {SAVE}, got {loads}")
    require(all(math.isfinite(r["scalars"]["train/loss"]) for r in rows), "nonfinite loss")
    require(measured.keys() == reference.keys() and measured, "inconsistent final parameter names")
    for name, value in measured.items():
        require(torch.isfinite(value).all(), f"nonfinite final parameter {name}")
        torch.testing.assert_close(value, reference[name], rtol=0, atol=0, msg=f"capture changed {name}")
    evidence = tq.build_evidence(rows)
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2))
    expected = expected_resume(args.overlap, args.fault) if hf else None
    others = [i for i in evidence["incidents"] if not (i["kind"] == "resume_data_mismatch" and isinstance(expected, dict))]
    require(not others, f"unexpected incidents: {others}")
    offset = lightning_offset(args, reference) if args.case == "lightning" else None
    if hf:
        failures = continuity_failures(args, rows, evidence, args.seen["off"], args.seen["on"])
        (out / "seen.json").write_text(json.dumps(args.seen["on"]))
        require(not failures, "batch continuity: " + "; ".join(failures))
    packages = {"accelerate": ["accelerate"], "trainer": ["transformers", "accelerate"],
                "trl": ["transformers", "accelerate", "trl", "peft", "datasets"],
                "lightning": ["lightning"], "deepspeed": ["deepspeed"]}
    versions = {p: importlib.metadata.version(p) for p in packages[args.case]}
    unchecked = [item["check"] for item in evidence.get("not_checked", [])]
    gaps = unexpected_gaps(args.case, args.precision, expected, evidence.get("not_checked", []))
    require(not gaps, f"unexpected coverage gaps: {gaps} of {evidence.get('not_checked', [])}")
    result = dict(case=args.case, torch=torch.__version__, packages=versions, device=args.device, precision=args.precision,
                  rank=args.rank, world_size=args.world, steps=len(history), fsdp=args.fsdp, compiled=args.compile,
                  overlap=args.overlap, fault=args.fault, resume_data=expected, offset_steps=offset,
                  graphs=args.graphs, health=evidence["run_state"]["state"], not_checked=unchecked, passed=True)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print("PASS", {key: value for key, value in result.items() if key != "graphs"})


if __name__ == "__main__":
    main()
