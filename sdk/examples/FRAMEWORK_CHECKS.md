# Framework checks for TensorQuill 0.1.0

Run [framework_check.py](framework_check.py) from the `sdk` directory in an environment with TensorQuill and the selected framework installed. Models, tokens and training data are generated locally. Use a fresh output directory per command. Each run writes per-rank `records.jsonl`, `evidence.json` and `result.json`, plus separate checkpoint directories for the control and capture runs. A failed assertion exits nonzero. Require a passing result for every rank.

Each arm trains for four optimizer steps, rebuilds the model and trainer or engine, restores a checkpoint, and runs two more steps. Each update accumulates two microbatches. The script checks step IDs 0 through 5, rank identity, finite logged losses and exact final parameter equality between capture off and on. For automatic integrations, it requires exactly one checkpoint load on step 4. The DeepSpeed recipe checks the engine's restored counter directly. All arms run in the same launch. These checks measure correctness on tiny models. They do not measure throughput or test recovery from a process crash.

## Local evidence from Dec 14, 2026

These CPU checks used PyTorch 2.15.0 on macOS. Two-rank tests used Gloo. The framework versions in the table are the versions actually executed.

| Path | Passed locally | Additional checks |
| --- | --- | --- |
| TRL 1.19.0, PEFT 0.22.0, Transformers 5.23.0, Datasets 5.2.0 | Single rank, FP32 and BF16 | Real `SFTTrainer`, LoRA on query and value projections, frozen base weights, only adapter gradients recorded, six assistant targets per update including both terminators |
| Transformers 5.23.0 Trainer | Two ranks, FP32, eager and compiled with `aot_eager` | Zero repeated forward compilations. The control and capture each had three graph breaks per training phase, including one in the DDP reducer. The check compares the break reasons and counts separately for each phase. |
| Accelerate 1.16.0 | One rank in FP32 and BF16, two ranks in FP32 | Mean accumulated loss, pre-clip gradient norm and checkpoint load |
| Lightning 2.6.6 | Late restoration on a single CPU in FP32 and BF16, two-rank DDP in FP32 | The single-device strategy selects the same checkpoint callback order as FSDP. Actual FSDP requires GPUs. |
| DeepSpeed 0.20.1+892ed83e4 | Two ranks, ZeRO-2, FP32 | Accumulation boundaries, update outcomes, global gradient norm, learning rates and manual step numbering across resume |

**Coverage matters.** Trainer and TRL reported `degraded` for `resume_data`. The first attempt ends before the resumed step, so the reader lacks an overlapping batch for the comparison. The checks allow this gap and fail on unexpected incidents or other missing checks. A passing result does not certify sample order across a restart.

## GPU runs still needed

Use Python 3.11 or later and CUDA PyTorch. Install the SDK's `huggingface`, `lightning` and `dev` extras as needed. The TRL case also uses `trl`, `datasets` and `peft`. Run the manual ZeRO-2 case in a DeepSpeed environment. GPU results must be recorded separately from the CPU table.

```bash
# Two GPUs. Lightning uses full-state checkpoints and wraps the two linear layers.
torchrun --standalone --nproc-per-node=2 examples/framework_check.py --case lightning --fsdp --device cuda --precision bf16 --out runs/lightning-fsdp
torchrun --standalone --nproc-per-node=2 examples/framework_check.py --case trainer --compile --device cuda --precision bf16 --out runs/trainer-ddp
torchrun --standalone --nproc-per-node=2 examples/framework_check.py --case accelerate --device cuda --precision bf16 --out runs/accelerate-ddp
torchrun --standalone --nproc-per-node=2 examples/framework_check.py --case deepspeed --device cuda --precision fp16 --out runs/zero2

# One GPU. The FP16 Accelerate run compares the scaler's skips with the optimizer.
CUDA_VISIBLE_DEVICES=0 python examples/framework_check.py --case accelerate --device cuda --precision fp16 --out runs/accelerate-fp16
CUDA_VISIBLE_DEVICES=0 python examples/framework_check.py --case trl --device cuda --precision bf16 --out runs/trl-lora

# Require eight CUDA passes. Skips are missing evidence.
CUDA_VISIBLE_DEVICES=0 python -m pytest -q -rs -k cuda tests/test_update_spike_flat_history.py tests/test_stalled_weights_zero_lr.py tests/test_loss_scale_low_start.py
```

The ZeRO-2 FP16 case deliberately overflows at step 2 and checks that the engine and the recorded skip agree. The Trainer run uses Inductor on CUDA. Keep the [existing GPU checks](../../GPU_RUN_SHEET.md) for full-model behavior, seeded incidents, compilation and overhead.

## Implementation references

The examples use installed packages. The following source paths are relative to the sibling checkouts used during implementation.

| Checkout | What to inspect |
| --- | --- |
| `peft` at `44614352` | `src/peft/mapping_func.py` and `src/peft/tuners/tuners_utils.py` for model wrapping and trainable adapter selection |
| `trl` at `88640499` | `trl/trainer/sft_trainer.py` for generation spans, assistant masks and labels |
| `transformers` at `3a134bc37f` | `src/transformers/trainer.py` for checkpoint selection and global step restoration |
| `accelerate` at `0aca80e5` | `src/accelerate/accelerator.py` and `optimizer.py` for synchronized updates, clipping, scaler skips and save/load |
| `pytorch-lightning` at `84df182f5` | `src/lightning/pytorch/trainer/trainer.py` and `strategies/fsdp.py` for late checkpoint restoration |
| `deepspeed` at `892ed83e4` | `deepspeed/runtime/engine.py` for accumulation, counters and the result of an update. The local run used this checkout directly. |
| `pytorch` at `7c84e46a525` | `torch/amp/grad_scaler.py` for float32 scale initialization and overflow handling |
