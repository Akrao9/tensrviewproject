# GPU run sheet for step 5 of the v1 plan

Written Nov 22, 2026 against the harness wave's code commit `3490c42` (wave AI's harnesses at `5f6c11b`, and wave AJ's detector fixes on top, gated on `3490c42`: the bug list's section 15; wave AI; the bug list's section 14), with the author's terms of that day for the run: smoke the first-use branches first; measure the loader delay with capture off and on before any fix; the fault-injection pass rule; the DDP wrapper's graph breaks shown in a control run and an instrumented one; the Granite gate scored by its original criteria. **Nothing here had run on a GPU when it was written.** Every command was read from the scripts on that commit, and the three lanes that wrote the new harnesses gave their own lines (`lane-ai1.md`, `lane-ai2.md`, `lane-ai3.md` in the side-session notes).

**The single-GPU part was revised on Dec 2, 2026, against `aef6c34`** (every option named below was compared with its script's `--help`; the two- and eight-GPU sections were not revised, apart from the protocol number). Since the first writing the single-GPU set ran once on an A100; "What has already run on one GPU" below has the results. **Pin the session to one commit:** a result counts for the commit it ran on, so fixes to the capture or the judge land first.

**Section 10, written Dec 3, 2026 against `d14380b`, is the sheet for a session on one machine with two GPUs and then one machine with eight.** It takes again, checked against each script's `--help` and run in its CPU form where one exists, the lines of sections 0 and 3 to 5 that such a session needs, adds the scripts those sections did not name, and lists what has no script yet. Sections 0 to 9 are left as they were written.

**Revised on Dec 7, 2026, against `8234dd42`: no command changed, and one re-check is now owed first.** Every `python` line of this sheet (25 scripts and commands) was compared again with its script's `--help`, and `serve`'s flags with the built binary's: every option is still there. What a GPU session meets that it did not at `d14380b`:

- **The capture code was divided on Dec 7, 2026, and has not run on a GPU since.** The hooks and their statistics moved from `capture.py` to `capture_stats.py` and `capture_routers.py`, and the pinned-copy path to `capture_transfer.py`, each definition unchanged. No result below covers these modules: every one is for the commit it ran on. So on `8234dd42` or later run first, before anything scored, `compile-gate-toy` (cell 5; `recheck-compile-gate` in cell M1), which is the check for graph breaks, recompiles and CUDA-graph skips, and the two `pinned-flush` lines, which are the check of the moved copy path. If either fails, stop and report: nothing else on the sheet means anything until they pass. **Run on Dec 7, 2026 at `8786e96c`: all three passed (section 1).** A later commit that changes the capture path owes them again.
- **The server binary must be built from the same commit as the SDK** (sections 3 and 10, every `serve` line). Since Dec 6, 2026 the server takes batch metadata version 3 alone and refuses the older row layout, and a sender of this SDK is refused by an older binary and does not fall back. The protocol number is still 8, so `serve`'s check of it does not tell an older build of protocol 8 from this one: build it in cell M0 from the pinned commit, and do not reuse a binary or a wheel from an earlier session.
- **Options that left the SDK on Dec 6, 2026** (`detectors=`, `JsonlSink`'s `level=` and `lock=`, three more `detect_*` functions) are used by no script named here.

The "CPU" column says what was done on this Mac (macOS, CPU, PyTorch 2.15, offline): *dry-run* means the same script ran to its stated exit status with `--toy`, `--cpu` or a stand-in in place of the real model, router or NCCL; *refused* means the script stopped as it should without a GPU; *never run* means that branch of the script has executed nowhere. A CPU dry run shows that a harness starts, makes its checks and writes its files. Only the GPU run establishes the claim.

The GPU proofs run on the revision that passes Linux CI, not on this one if a fix moves it. Write that revision at the top of the results.

**Exit statuses**, the same for the replica driver and every new harness: 0 PASS, 1 FAIL, 2 bad arguments or a missing requirement, 3 NOT PROVEN (a part could not be checked: that is a result to record, not a failure of the harness).

## What the GPU machine needs that this Mac did not provide

| Needed | From | For |
|---|---|---|
| The repository at the CI-green revision | the remote (public since Nov 24, 2026) | everything |
| 1 CUDA GPU for the single-GPU set; at least 2 for the two-GPU set; 8 on one node for sections 3 and 6 | | |
| Rust toolchain, to build `tensorquill-server` | rustup, or a server wheel from CI | section 3 |
| `torch` with CUDA and NCCL, `pyarrow`, `transformers`, `accelerate`, `huggingface_hub` | pip, per `sdk/pyproject.toml` extras | sections 1 to 4 |
| **`transformers` 5.13 or later** in the main environment (5.22.1 on the A100; 5.21 or later was asked before Dec 10, 2026): `moe_dogfood.py` reads Granite's routers as `routers="auto"` does, on every layout the registry reads (5.13 to 5.20 included, held with stand-ins on CPU), and the SDK + `overhead_harness.py` now compute Granite router logits directly for `token_entropy=True`, `max_abs_logit` and `z_loss`, so no second `transformers<5.13` environment is needed | pip | sections 1 and 2, all Granite lines including token entropy |
| nanochat: the clone at `../nanochat`, with its own data and tokenizer steps | sibling clone | section 2b |
| `lightning` (2.6.6 was used here) | pip, the `lightning` extra | section 4 |
| `ibm-granite/granite-3.0-1b-a400m-base` | Hugging Face | sections 1 and 2 |
| `HuggingFaceTB/SmolLM2-360M` | Hugging Face | sections 1 and 4 |
| `Salesforce/wikitext`, `wikitext-2-raw-v1` train parquet | Hugging Face | sections 1, 2 and 4 |
| `wandb` (offline mode: no account, no network for the run) | pip | section 2, the `wandb.watch` arm |
| NeuralDBG: the clone at `../NeuralDBG` (1.5.0 ran here), or `pip install neuraldbg` | sibling clone or pip | section 2, the NeuralDBG arm |
| `nvidia-ml-py` and `nvidia-smi` on the path | pip, the `nvml` extra; the driver | section 1, the system check |
| `megatron-core` (needs `triton`, which comes with CUDA torch), or a Megatron-LM clone | pip or `../Megatron-LM` | section 4, Megatron |
| **A second environment with PyTorch 2.10 to 2.13**, `pip install -e <lm-resiliency>`, TensorQuill installed in it | `../lm-resiliency` | section 6 only: it pins `torch>=2.10,<2.14` |

Neither model is in this Mac's cache, so no real-model line was dry-run on it. Installing and downloading on the GPU machine is the author's step. A missing package, model or dataset makes each new script print one line saying what to install and exit 2.

## Where each part runs

The author, Nov 22: "Run the single-GPU checks in Colab. Reserve the two- and eight-GPU NCCL proofs for a runtime with that many GPUs on one node."

| Set | Lines | Runtime |
|---|---|---|
| **Single GPU** | Section 0: `smoke-wandb-toy`, `smoke-gate-granite`, `smoke-load-granite`, `smoke-load-smollm2`, the `nvidia-smi` and NVML lines, `smoke-megatron`, `smoke-loader-delay`. `smoke-overhead`, `smoke-pinned-flush`. Section 1, all of it, with `loader-delay`. Section 2 and 2b. Section 4: the two `megatron-*` lines only | Colab, one GPU |
| **Two GPUs, one node** | Section 0: `smoke-nccl-2`, `smoke-fr-nccl`, `smoke-lightning-fsdp`, `smoke-trainer-ddp`, `smoke-trainer-ddp-control`. Section 3's `replica-2-files`. Section 4: Lightning and the `Trainer` under DDP, with the control lines. Section 5 | reserved: not Colab |
| **Eight GPUs, one node** | Section 3's eight-rank lines, through files and a live server. Section 6, with its second environment and its smoke lines | reserved: not Colab |

Nothing in the single-GPU set starts a process group or needs the server binary (only `replica_check.py` and the Flight Recorder check do), so the Colab run needs no Rust toolchain.

## Colab, one GPU: the cells

Nothing can run in Colab until the candidate is on the remote. The order is: the author approves the exact SHA; it is pushed; Linux CI runs on it; **the smoke cells may run while CI runs, the scored cells only once CI is green on that SHA.** Cloning the repository, installing packages and downloading the two models and WikiText-2 are the author's steps in the notebook.

**The runtime is the author's choice.** On Nov 22 it was an RTX PRO 6000, the GPU of the earlier Granite and SmolLM2 runs; on Nov 23 the author ran the set on an A100-SXM4-80GB, so an A100 is what the recorded results compare with. Either has the BF16 autocast the Granite lines need. On the A100 (compute capability 8.0) Granite under `reduce-overhead` cannot be recorded with capture off either: `torch._grouped_mm` takes PyTorch's fallback path there, which copies the group offsets to the host (read in the PyTorch source at `v2.14.0` and at its head). Granite's CUDA-graph recording failed on the RTX PRO 6000 too, which no record explains. The gate stops after capture off fails in round 1 and reads not proven, exit 3; the `granite-gate-4arm-nocg` line then gives the other criteria. A shell function does not last from one cell to the next, so the `run` wrapper is a file, and each cell calls it.

```python
# cell 1: the revision. Clone the repository to /content/tensrviewproject, then:
%cd /content/tensrviewproject
!git checkout <the CI-green SHA> && git rev-parse HEAD && git status --porcelain   # no line after the SHA
```

```python
# cell 2: packages. --no-deps because the SDK names tensorquill-server, which is not on PyPI yet and is not needed here
!pip install --no-deps -e sdk
!pip install pyarrow "transformers>=5.21" accelerate huggingface_hub nvidia-ml-py wandb neuraldbg megatron-core
```

*(The old `cell 2b` second environment `/content/te-env` with `transformers<5.13` is no longer needed: TensorQuill and `overhead_harness.py` now read Granite 5.13+ router logits directly in the main environment.)*

```python
# cell 3: where results go, the environment record, and the run wrapper as a file
import os, subprocess
sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
os.environ["OUT"] = f"/content/tensrviewproject/tensorquill-out/v1-gpu-{sha}"
os.makedirs(os.environ["OUT"] + "/smoke", exist_ok=True)
open("/content/run.sh", "w").write('''#!/bin/bash
name=$1; shift
echo "$ $*" > $OUT/$name.log
"$@" >> $OUT/$name.log 2>&1
code=$?
echo "$name: exit $code" | tee -a $OUT/RESULTS.txt
tail -n 15 $OUT/$name.log
exit $code
''')
!(git rev-parse HEAD; python -c "import torch, sys; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.get_device_name(0))"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; pip freeze | grep -i -E "^(torch|transformers|accelerate|wandb|neuraldbg|megatron|nvidia-ml-py|pyarrow)") | tee $OUT/ENVIRONMENT.txt
%cd /content/tensrviewproject/sdk
```

```python
# cell 4: smoke, never scored (may run while CI runs). Cheapest first.
!nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,enforced.power.limit,memory.total,memory.used,ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.volatile.total --format=csv,noheader,nounits | tee $OUT/smoke/nvidia-smi-fields.txt
!python -c "import pynvml; pynvml.nvmlInit(); print(pynvml.nvmlSystemGetDriverVersion())" | tee $OUT/smoke/nvml.txt
!bash /content/run.sh smoke-loader-delay python examples/loader_delay_check.py --out $OUT/smoke/loader-delay --rounds 1
!bash /content/run.sh smoke-megatron python examples/megatron_routing_check.py --out $OUT/smoke/megatron
!bash /content/run.sh smoke-wandb-toy python examples/granite_compiler_gate.py --out $OUT/smoke/wandb-toy --toy --arms off,tensorquill,wandb --rounds 1 --warmup 50 --steps 50
!bash /content/run.sh smoke-load-smollm2 python examples/gpu_probe_coverage.py --out $OUT/smoke/load-smollm2 --steps 50 --probe-every 50
!bash /content/run.sh smoke-load-granite python examples/gpu_probe_coverage.py --out $OUT/smoke/load-granite --model ibm-granite/granite-3.0-1b-a400m-base --steps 50 --probe-every 50
!bash /content/run.sh smoke-gate-granite python examples/granite_compiler_gate.py --out $OUT/smoke/gate-granite --arms off,tensorquill,wandb,neuraldbg --rounds 1 --warmup 50 --steps 50 --mode default
!bash /content/run.sh smoke-overhead python examples/overhead_harness.py --out $OUT/smoke/overhead --model toy --rounds 2 --warmup 50 --steps 50
!bash /content/run.sh smoke-pinned-flush python examples/pinned_flush_check.py --out $OUT/smoke/pinned-flush --rounds 1
!bash /content/run.sh smoke-token-entropy python examples/overhead_harness.py --out $OUT/smoke/token-entropy --model granite --arm-set token_entropy --rounds 1 --warmup 50 --steps 50
```

```bash
%%bash
# cell 5a: required prerequisite checks first (only on the CI-green SHA).
# Any non-zero exit stops this cell and halts scoring before cell 5b runs.
set -e
TORCH_LOGS="graph_breaks,recompiles,cudagraphs" bash /content/run.sh compile-gate-toy python examples/gpu_check.py --auto-routers
bash /content/run.sh pinned-flush python examples/pinned_flush_check.py --out "$OUT/pinned-flush"
bash /content/run.sh pinned-flush-large python examples/pinned_flush_check.py --out "$OUT/pinned-flush-large" --dim 2048 --blocks 12 --batch 8192
```

```python
# cell 5b: remaining scored lines, only after cell 5a exits 0
!bash /content/run.sh loader-delay python examples/loader_delay_check.py --out $OUT/loader-delay
!bash /content/run.sh system-check python examples/gpu_system_check.py --out $OUT/system-check
!bash /content/run.sh seeded-both python examples/seeded_failures.py --case both --out $OUT/seeded
!bash /content/run.sh seeded-fp32 python examples/seeded_failures.py --case stalled_weights --dtype float32 --out $OUT/seeded-fp32
!bash /content/run.sh seeded-spike python examples/seeded_failures.py --case grad_spike --factor 100 --out $OUT/seeded-spike
!bash /content/run.sh seeded-healthy python examples/seeded_failures.py --case healthy --out $OUT/seeded-healthy
!bash /content/run.sh update-spike python examples/seeded_failures.py --case update_spike --out $OUT/update-spike
!bash /content/run.sh paired-dtype python examples/seeded_failures.py --case paired_dtype --out $OUT/paired-dtype
!bash /content/run.sh routing-entropy python examples/seeded_failures.py --case routing_entropy_collapse --out $OUT/routing-entropy
!bash /content/run.sh data-checkpoint python examples/data_checkpoint_check.py --out $OUT/data-check
!bash /content/run.sh probe-coverage python examples/gpu_probe_coverage.py --out $OUT/probe-coverage
!bash /content/run.sh probe-coverage-granite python examples/gpu_probe_coverage.py --out $OUT/probe-coverage-granite --model ibm-granite/granite-3.0-1b-a400m-base
!bash /content/run.sh megatron-routing python examples/megatron_routing_check.py --out $OUT/megatron-routing
!bash /content/run.sh megatron-position python examples/megatron_routing_check.py --out $OUT/megatron-routing-position --drop-policy position
```

```python
# cell 6: scored, the longer ones
!bash /content/run.sh dense-outlier python examples/dense_outlier_check.py --out $OUT/dense-outlier
!bash /content/run.sh trainer-fp16 python examples/trainer_check.py --out $OUT/trainer-fp16 --precision fp16
!bash /content/run.sh trainer-bf16 python examples/trainer_check.py --out $OUT/trainer-bf16 --precision bf16
!bash /content/run.sh trainer-fp32 python examples/trainer_check.py --out $OUT/trainer-fp32 --precision fp32
!bash /content/run.sh granite-collapse python examples/moe_dogfood.py --out $OUT/granite-collapse --collapse-layer 12
!TORCH_LOGS="graph_breaks,recompiles,cudagraphs" bash /content/run.sh granite-gate-4arm python examples/granite_compiler_gate.py --out $OUT/granite-gate-4arm
# every compile mode the harness handles (the author, Nov 22: "how about running in every mode of graph"); see the note below
!TORCH_LOGS="graph_breaks,recompiles" bash /content/run.sh granite-gate-default python examples/granite_compiler_gate.py --out $OUT/granite-gate-default --mode default
!TORCH_LOGS="graph_breaks,recompiles" bash /content/run.sh granite-gate-autotune-nocg python examples/granite_compiler_gate.py --out $OUT/granite-gate-autotune-nocg --mode max-autotune-no-cudagraphs
!bash /content/run.sh granite-gate-eager python examples/granite_compiler_gate.py --out $OUT/granite-gate-eager --eager
!bash /content/run.sh profile-routers python examples/profile_overhead.py --out $OUT/profile --capture routers --steps 200 --warmup 50 --rounds 3
```

```python
# cell 6b: the overhead verdicts (section 2). Pilots first; N comes from each pilot's result, is written in ENVIRONMENT.txt, then is not changed
!bash /content/run.sh overhead-pilot python examples/overhead_harness.py --out $OUT/overhead-pilot --model granite --rounds 6
!bash /content/run.sh entropy-pilot python examples/overhead_harness.py --out $OUT/entropy-pilot --model granite --arm-set token_entropy --rounds 6
```

```python
# cell 6c: after the pilots: put the rounds they give in N and N_TE. They are put in the environment: a `!` line that
# names $OUT, which Python does not hold, reaches the shell with no Python variable filled in, so `$N` set only in
# Python arrives empty (Dec 3, 2026, on Colab: `--rounds` got no number and overhead-routers exited 2 before any round)
import os
N, N_TE = 0, 0
assert N and N_TE
os.environ["N"], os.environ["N_TE"] = str(N), str(N_TE)
!echo "overhead rounds $N, token-entropy rounds $N_TE" >> $OUT/ENVIRONMENT.txt
!bash /content/run.sh overhead-routers python examples/overhead_harness.py --out $OUT/overhead-routers --model granite --rounds $N
!bash /content/run.sh overhead-entropy python examples/overhead_harness.py --out $OUT/overhead-entropy --model granite --arm-set token_entropy --rounds $N_TE
!bash /content/run.sh overhead-grads python examples/overhead_harness.py --out $OUT/overhead-grads --model granite --arm-set grads --rounds 6
```

```python
# cell 7: after every cell that matters, pack the results; the session's disk goes with the session
!cd /content/tensrviewproject && tar czf /content/v1-gpu-results.tgz tensorquill-out && ls -la /content/v1-gpu-results.tgz
```

- **Run once, in an earlier form:** the cells pinned to `a2e652d` (Nov 23). **Run for the first time on Dec 2 and 3, 2026** (section 1 has the results): cells 2b, 6b and 6c, the `smoke-overhead`, `smoke-pinned-flush` and `smoke-token-entropy` lines, and `routing-entropy` and the `pinned-flush` lines of cell 5. **Of cell 6c, `overhead-entropy` was not run:** its pilot needs 2,435 rounds. They are the lines of sections 0 to 2 with the wrapper as a file. `--collapse-layer 12` is the layer of the earlier Colab runs.
- **`smoke-gate-granite` takes `--mode default`** because at `a2e652d` it exited 1 on this model's CUDA-graph recording, capture off included; the scored `granite-gate-4arm` line keeps `reduce-overhead`.
- **The compile modes.** `granite-gate-4arm` (`reduce-overhead`, CUDA graphs) is the preregistered gate: all four criteria. `granite-gate-default` and `granite-gate-autotune-nocg` (Inductor without CUDA graphs) are judged on overhead, graph breaks and recompiles, with the CUDA-graph line "not checked", so their status is `not_proven` at best, never `pass`. `granite-gate-eager` has no compiler: its overhead is measured and written, and its status is `dry_run`. Each mode's result names its mode; a figure from one mode is never quoted as another's. **Not run: `max-autotune` with CUDA graphs.** The harness counts CUDA-graph skips for `reduce-overhead` only, so that mode would need a change to the script and another gate. `max-autotune-no-cudagraphs` can take long to compile: raise `--arm-timeout` if an arm passes an hour.
- **NeuralDBG:** the cells take it from pip; with a clone instead, add `--neuraldbg-path <clone>` to the two gate lines. If neither is there the arm reads `not_run`, which is recorded and never passed.
- **`pip install` and the downloads are the author's steps.** A missing package makes each new script print one line and exit 2.
- Download `/content/v1-gpu-results.tgz` (or copy it where the author keeps results) before the session ends.

## Before anything (a machine with the server built: the two- and eight-GPU sets)

```bash
git rev-parse HEAD                      # must be the CI-green revision
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
(cd server && cargo build --release) && export TENSORQUILL_SERVER_BIN=$PWD/server/target/release/tensorquill-server
$TENSORQUILL_SERVER_BIN protocol        # must print 8
export OUT=$PWD/tensorquill-out/v1-gpu-$(git rev-parse --short HEAD) && mkdir -p $OUT
cd sdk
```

Every command below is run from `sdk/` through this, which keeps its output and propagates its exit status:

```bash
run() { name=$1; shift; echo "$ $*" > $OUT/$name.log; "$@" >> $OUT/$name.log 2>&1; code=$?; echo "$name: exit $code" | tee -a $OUT/RESULTS.txt; return $code; }
```

## Where results go

`$OUT/` (`tensorquill-out/v1-gpu-<revision>/` at the repository root; `.gitignore` has `tensorquill-out/`) on the GPU machine: one `<name>.log` and one folder per name below, `RESULTS.txt` with each name's exit status, and a first file `ENVIRONMENT.txt` holding the output of the "Before anything" lines. Each new harness also writes a small result file under its `--out` (`gate.json`, `paired_dtype.json`, `coverage.json`, `system.json`, `result.json`, `tensorquill_comparison.json`). The folder is copied back whole. Nothing is entered in the bug list or the benchmarks file except from it. Each claim made from it carries: command, hardware, PyTorch and CUDA versions, the raw capture, the expected outcome, the observed outcome.

## 0. Smoke first: each branch before its scored run

Before anything expensive. Results go to `$OUT/smoke/` and are **never scored**: a smoke line shows only that a branch starts, loads what it needs and writes its files on this machine. If one stops, fix the environment (or report the harness) before the scored runs; do not read a result from it. None of these branches could run on the Mac without installing, downloading or CUDA. On the A100 at `a2e652d`, five of the six single-GPU smoke lines that ran exited 0; `smoke-gate-granite` exited 1 (every arm, capture off too, stopped in CUDA-graph recording). The multi-GPU lines of groups 3, 5 and 6 have their own records or none (the bug list's section 18 for the two-GPU set).

```bash
mkdir -p $OUT/smoke
# 1. the wandb.watch arm: first on the toy, then on Granite (one round, 50 + 50 steps)
run smoke-wandb-toy     python examples/granite_compiler_gate.py --out $OUT/smoke/wandb-toy --toy --arms off,tensorquill,wandb --rounds 1 --warmup 50 --steps 50
run smoke-gate-granite  python examples/granite_compiler_gate.py --out $OUT/smoke/gate-granite --arms off,tensorquill,wandb,neuraldbg --rounds 1 --warmup 50 --steps 50 --mode default --neuraldbg-path ../../NeuralDBG
# 2. both real models and the dataset load (Granite and WikiText-2 are loaded by the line above too)
run smoke-load-granite  python examples/gpu_probe_coverage.py --out $OUT/smoke/load-granite --model ibm-granite/granite-3.0-1b-a400m-base --steps 50 --probe-every 50
run smoke-load-smollm2  python examples/gpu_probe_coverage.py --out $OUT/smoke/load-smollm2 --steps 50 --probe-every 50
# 3. the NCCL environment: two GPUs, then the Flight Recorder variables with NCCL's dump on timeout
run smoke-nccl-2        python -m torch.distributed.run --nproc-per-node=2 examples/replica_check.py --out $OUT/smoke/nccl-2
run smoke-fr-nccl       python examples/flight_recorder_hang_check.py --out $OUT/smoke/fr-nccl --nproc 2 --skip-rank 1
# 4. the nvidia-smi field names the system check asks for, and nvidia-ml-py
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,enforced.power.limit,memory.total,memory.used,ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.volatile.total --format=csv,noheader,nounits | tee $OUT/smoke/nvidia-smi-fields.txt
python -c "import pynvml; pynvml.nvmlInit(); print(pynvml.nvmlSystemGetDriverVersion())" | tee $OUT/smoke/nvml.txt
# 5. in the second environment (PyTorch 2.10 to 2.13): the campaign's imports and TensorQuill on that PyTorch
python -c "import torch, tensorquill, lm_resiliency; print(torch.__version__, torch.version.cuda, tensorquill.__file__)" | tee $OUT/smoke/fault-injection-env.txt
run smoke-fi-seeded     python examples/seeded_failures.py --case both --out $OUT/smoke/fi-seeded
python -c "import sys; sys.path.insert(0, 'examples'); import fault_injection_check_entry as e, json; print(json.dumps(e.environment(), indent=1))" | tee $OUT/smoke/fault-injection-environment.txt
# 6. back in the first environment: the framework branches, short (Lightning FSDP and the `Trainer` under DDP ran on two L40S at `ec089de`)
run smoke-lightning-fsdp python examples/lightning_check.py --out $OUT/smoke/lightning-fsdp --devices 2 --strategy fsdp --fsdp-wrap blocks --steps 100 --seed-step 60
run smoke-trainer-ddp    torchrun --nproc-per-node 2 --master-port 29551 examples/trainer_ddp_check.py --out $OUT/smoke/trainer-ddp --steps 120 --seed-step 60 --log-every 10 --probe-every 40
run smoke-trainer-ddp-control torchrun --nproc-per-node 2 --master-port 29552 examples/trainer_ddp_check.py --out $OUT/smoke/trainer-ddp-control --steps 120 --seed-step 60 --log-every 10 --probe-every 40 --control
run smoke-megatron       python examples/megatron_routing_check.py --out $OUT/smoke/megatron
run smoke-loader-delay   python examples/loader_delay_check.py --out $OUT/smoke/loader-delay --rounds 1
# 7. one GPU, new since Nov 22 (first run on a GPU on Dec 2 and 3, 2026: see "Colab, one GPU: the cells"); all in the main environment
run smoke-overhead       python examples/overhead_harness.py --out $OUT/smoke/overhead --model toy --rounds 2 --warmup 50 --steps 50
run smoke-pinned-flush   python examples/pinned_flush_check.py --out $OUT/smoke/pinned-flush --rounds 1
run smoke-token-entropy  python examples/overhead_harness.py --out $OUT/smoke/token-entropy --model granite --arm-set token_entropy --rounds 1 --warmup 50 --steps 50
```

- **What to look for:** `smoke-wandb-toy` and `smoke-gate-granite`: the `wandb` arm's state is `measured` (offline mode: no account, no network), not `not_run` or `error`; NeuralDBG on Granite finishes inside the arm timeout. The two load lines: exit 0, which needs the checkpoints and WikiText-2 in the cache. `smoke-nccl-2`: exit 0. `smoke-fr-nccl`: **a dump from every rank, the sleeping one too**; exit 3 with "no dump" here means the scored Flight Recorder run will be not proven, so settle the NCCL variables first. The `nvidia-smi` line: a row of values, no "Field ... is not a valid field". `smoke-fi-seeded`, run in the second environment: TensorQuill's seeded cases pass on that PyTorch, which has never been tried. The `environment()` line prints the versions the campaign will record; it runs at the campaign's start on rank 0, so an error here would stop the eight-GPU campaign. Group 6: Lightning FSDP records steps and gradients at all; the `Trainer` under DDP gets through fp16 and Inductor, with and without TensorQuill; Megatron's own `TopKRouter` imports and routes; the loader measurement's loop runs with the device synchronized. The short step counts are the CPU tests' (the `Trainer` lines) or untried (Lightning): a failed spike check in a smoke is not a result.
- A smoke that fails is entered in `RESULTS.txt` like any line and reported; it is not rerun silently.
- Group 7: `smoke-overhead` and `smoke-token-entropy` exit 3 ("cannot tell") when the GPU cannot be shown to be unshared or the interval is too short for two rounds; that is expected. `smoke-token-entropy` must not exit 1 or say that no record carries a router's token entropy.

## 1. One GPU

**What has already run on one GPU** (A100-SXM4-80GB, PyTorch 2.14.1+cu130, transformers 5.22.1; the bug list's section 17 and its archive; `tensorquill-out/v1-gpu-a2e652d/`, `v1-gpu-ec089de/`). At `a2e652d`, 19 of 24 scored lines exited 0.

| Result at `a2e652d` (and Granite again at `ec089de`) | State now |
|---|---|
| Passed: the seeded cases but `seeded-healthy`, `paired-dtype`, `compile-gate-toy`, `data-checkpoint`, `probe-coverage` (SmolLM2 and Granite), the two `megatron-*` lines (Megatron's own router), `dense-outlier`, the three `trainer-*` lines, `granite-collapse`, `granite-gate-eager`, `profile-routers`, `loader-delay` | Evidence for that commit only. Run them again on the pinned commit |
| `seeded-healthy` failed: 28 layer-norm weights' stalls under BF16 | The rule changed (Dec 1, 2026): a stall of a 16-bit weight an optimizer holds is shown under `below_precision` and is no incident. Passed on the A100 at `89a1884` (below) |
| `system-check` failed 3 of 74 checks (two power readings, the data wait) | The script's two tolerances changed on Nov 27; 70 of 70 checks held on the A100 at `89a1884` (below) |
| `granite-gate-4arm` (`reduce-overhead`) not measurable: capture off fails in CUDA-graph recording | Reads not proven, exit 3, since the Nov 26 amendment |
| `granite-gate-default` and `granite-gate-autotune-nocg` failed on overhead: +4.84% and +5.34% at `a2e652d`; +2.06% and +2.90% at `ec089de` (router counts in int32) | The overhead line is now scored by `overhead_harness.py` (section 2). No breaks or recompiles of TensorQuill's in either run |

**Run again on Dec 2 and 3, 2026** (the bug list's section 48; `tensorquill-out/v1-gpu-89a1884/`, `v1-gpu-87dbd39/`; A100-SXM4-80GB, PyTorch 2.14.1+cu130, transformers 5.23.0, and 5.12.1 in the second environment; the 83 rounds on an A100-SXM4-40GB). Evidence for those two commits only.

| Cells | Result |
|---|---|
| Cell 5 at `89a1884` | 17 of 17 lines exit 0. `seeded-healthy` and `system-check` (70 of 70 checks) pass now. First GPU runs: `routing-entropy` (collapse found at step 250, where it was seeded), the two `pinned-flush` lines (flush steps 116 ms pinned against 195 ms blocking; 1,191 against 1,894 ms on the large model; records equal), and in `compile-gate-toy` the token entropy and `routers="auto"` checks under `reduce-overhead` with no break, recompile or CUDA-graph skip |
| Cell 6 at `87dbd39` | 7 lines exit 0. `granite-gate-4arm` exit 3 as before (capture off fails in CUDA-graph recording); `granite-gate-default` and `granite-gate-autotune-nocg` exit 3, `not_proven`, with 0 graph breaks and 0 recompiles; `granite-collapse` full capture +3.80% |
| `overhead-pilot` (6 rounds) | routers +1.95% [-0.36%, +3.00%], cannot tell; paired SD 1.12%; **N = 83** |
| **`overhead-routers` (83 rounds, A100 40GB)** | **Exit 1: routers +1.53% [+1.29%, +1.87%] against the 1% limit, not met.** The two capture-off arms agree (-0.13% [-0.32%, +0.01%]); GPU exclusive |
| `overhead-grads` (6 rounds) | Exit 3: `grads-50` +2.13% [+0.21%, +2.69%]; this noise needs 43 rounds |
| `entropy-pilot` (6 rounds, second environment) | Cannot tell; paired SD 3.04%, so 2,435 rounds for the 0.5% limit. **`overhead-entropy` was not run and cannot be as written.** On transformers 5.12.1 Granite's own code breaks the graph 6 times in every arm, capture off included |

**Run again on Dec 7, 2026 at `8786e96c`, the first run since the capture code was divided** (`v1-gpu-8786e96c-20261207T185047.429066Z`; a JupyterLab container, NVIDIA RTX PRO 6000 Blackwell Server Edition with 97,887 MiB, driver 580.173.02, Python 3.13.18, PyTorch 2.11.0+cu128, transformers 5.27.0, and 5.12.1 in the second environment). 39 lines: 30 exit 0, 9 exit 3, none exit 1. Evidence for that commit only, and for another GPU, PyTorch and Python than the rows above, so its figures do not compare with theirs.

| Cells | Result |
|---|---|
| Cell 4 (smoke) at `8786e96c` | 6 of 9 lines exit 0. `smoke-gate-granite` exit 3 (CUDA graphs off; all four arms measured), `smoke-overhead` exit 3 (2 rounds, too few for an interval), `smoke-token-entropy` exit 3 (the second environment: last row) |
| `compile-gate-toy`, the check owed since the division | Exit 0 under `reduce-overhead`: no graph break, recompile or CUDA-graph skip; router counts exact on all 16 steps, token entropy equal to a direct calculation on all 24, `routers="auto"` found every router. Its toy overhead figure: +1.30% (31.325 to 31.731 ms a step) |
| `pinned-flush`, `pinned-flush-large`, the check of the moved copy path | Exit 0: in every round of both the two arms' records are equal (520), the pinned path was used to the end, and 0 sync calls came from the training thread. On the large model the flush steps' median was 405 ms pinned against 545 ms blocking |
| The other 14 lines of cell 5 at `8786e96c` | All exit 0 (17 of 17 with the three above): `loader-delay`, `system-check` (70 of 70 checks), `seeded-both`, `seeded-fp32`, `seeded-spike` (the seeded parameter at 81 times its own median at step 250), `seeded-healthy`, `update-spike`, `paired-dtype`, `routing-entropy` (collapse found at step 250, where it was seeded), `data-checkpoint`, `probe-coverage` on SmolLM2 and Granite, and the two `megatron-*` lines |
| Cell 6 at `8786e96c` | 7 lines exit 0 (`dense-outlier`, the three `trainer-*` lines, `granite-collapse`, `granite-gate-eager`, `profile-routers`). `granite-gate-4arm` exit 3 as before: capture off fails in CUDA-graph recording (`_grouped_mm`: "Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned"), so no arm ran. `granite-gate-default` and `granite-gate-autotune-nocg` exit 3, `not_proven`, with 0 graph breaks and 0 recompiles; their overhead figures, not judged there, were +2.59% and +1.37%. `granite-collapse` full capture +6.02% (98.166 to 104.075 ms a step) |
| `overhead-pilot` (6 rounds) | Exit 3: routers +1.94% [+0.87%, +2.93%], cannot tell; the two capture-off arms agree (+0.17% [-1.62%, +0.87%]); paired SD 1.06%; GPU exclusive by NVML; **N = 75**. The 75 rounds were not run |
| `overhead-grads` (6 rounds) | Exit 3: `grads-1` +5.46% [+2.35%, +10.32%], `grads-10` +2.39% [+0.50%, +8.70%], `grads-50` +0.96% [-0.71%, +4.51%], reported and not judged; paired SD 2.87%; this noise needs 544 rounds |
| `smoke-token-entropy`, `entropy-pilot` | Exit 3, **nothing measured**: in the second environment every arm, capture off included, stopped at `ValueError: Either a revision or a version must be specified` while transformers 5.12.1 was imported. That environment is made with `--system-site-packages` and so took the main environment's `kernels` 0.19.1, whose `LayerRepository` needs a revision that transformers 5.12.1's `integrations/hub_kernels.py` does not give. Cell 2b as written has this gap on any image that holds `kernels`; no fix has been tried |

Seen in the logs of that run and not yet traced: the warning "TensorQuill has recorded no steps: 10 optimizer steps ran, none on this model's parameters" in `compile-gate-toy` and `dense-outlier` (both passed; it was in `granite-collapse` and `profile-routers` at `ec089de` too), and in `trainer-bf16`'s manifest `torch.backends.cuda.matmul.allow_tf32` recorded as not read, because reading it raised on PyTorch 2.11 (a mix of the old and new TF32 settings; `fp32_precision` beside it was read).

Never run on a GPU: nanochat, `overhead-entropy`, and everything after `87dbd39`.

| Name | Command | Expected | CPU |
|---|---|---|---|
| seeded-both | `run seeded-both python examples/seeded_failures.py --case both --out $OUT/seeded` | "All cases passed": the gradient spike and the stalled weights each found at the seeded step on the seeded parameter | dry-run |
| seeded-fp32 | `run seeded-fp32 python examples/seeded_failures.py --case stalled_weights --dtype float32 --out $OUT/seeded-fp32` | the stall found without BF16 | dry-run |
| seeded-spike | `run seeded-spike python examples/seeded_failures.py --case grad_spike --factor 100 --out $OUT/seeded-spike` | exit 0 | dry-run |
| seeded-healthy | `run seeded-healthy python examples/seeded_failures.py --case healthy --out $OUT/seeded-healthy` | no incident; under BF16, stalls of 16-bit weights may be listed under `below_precision` and are not incidents | dry-run |
| update-spike | `run update-spike python examples/seeded_failures.py --case update_spike --out $OUT/update-spike` | the incident at the seeded step on the seeded parameter | dry-run |
| paired-dtype | `run paired-dtype python examples/seeded_failures.py --case paired_dtype --out $OUT/paired-dtype` | BF16 and FP32 from one float32 model and the same batches: each capture complete, TensorQuill's loss and gradient norm equal the script's own on every step, first losses within 2%. Where the two arms differ is reported, not judged | dry-run (7 of 7 checks) |
| compile-gate-toy | `TORCH_LOGS="graph_breaks,recompiles,cudagraphs" run compile-gate-toy python examples/gpu_check.py --auto-routers` | zero graph breaks, zero recompiles after warm-up, zero CUDA-graph skips; routing totals verified; the same with `token_entropy=True` (entropy equal to a direct calculation within 1e-5, the collapse at step 16); `routers="auto"` on a tiny random Granite, compiled without CUDA graphs, finds and counts every router with no break or recompile. Exit 3 if that model breaks the graph with no capture | dry-run (`aot_eager`, and Inductor with `--mode default`; Dec 2, exit 0). The last two checks were added on Dec 2 and first ran on a GPU at `89a1884` (Dec 2, exit 0; section 1) |
| routing-entropy | `run routing-entropy python examples/seeded_failures.py --case routing_entropy_collapse --out $OUT/routing-entropy` | the incident names the gate and is dated at the seeded step; a toy router the script builds, read with `token_entropy=True` | dry-run with `--toy` (Dec 2, exit 0) |
| pinned-flush, pinned-flush-large | `run pinned-flush python examples/pinned_flush_check.py --out $OUT/pinned-flush` and `run pinned-flush-large python examples/pinned_flush_check.py --out $OUT/pinned-flush-large --dim 2048 --blocks 12 --batch 8192` | in every round the two arms' records are the same, the pinned path was used to the end, and it made no synchronising call on the training thread at a flush step, the step after it or `close()`; step times are reported, not judged. `inconclusive` fails. The pinned flush stays off by default until this passes **and** `overhead_harness.py` shows its flush steps faster (not a line here) | `--dry-run` (Dec 2, exit 0): says nothing about the pinned path |
| dense-outlier | `run dense-outlier python examples/dense_outlier_check.py --out $OUT/dense-outlier` | the SmolLM2 activation outlier found at the seeded step; "Graph breaks: 0" | dry-run |
| trainer-fp16, -bf16, -fp32 | `run trainer-fp16 python examples/trainer_check.py --out $OUT/trainer-fp16 --precision fp16`, then `bf16`, then `fp32` | "All checks passed" under the Hugging Face `Trainer`; under `fp16` the count of real scaler skips is reported, whatever it is | dry-run (`fp32` only) |
| data-checkpoint | `run data-checkpoint python examples/data_checkpoint_check.py --out $OUT/data-check` | "PASS" for the bad and the good case | dry-run |
| probe-coverage | `run probe-coverage python examples/gpu_probe_coverage.py --out $OUT/probe-coverage` and `run probe-coverage-granite python examples/gpu_probe_coverage.py --out $OUT/probe-coverage-granite --model ibm-granite/granite-3.0-1b-a400m-base` | every block has a histogram, every attention call the script itself counted has an entry with one value per head, and the head's positions add up to batch × sequence, at each probe pass | dry-run on the toy (15 of 15) and on a tiny random Granite MoE config; the real checkpoints never loaded |
| system-check | `run system-check python examples/gpu_system_check.py --out $OUT/system-check` | TensorQuill's data wait is at most 15 ms over a known injected sleep plus the loader's own delay, measured with capture off in the same run, on 98% of steps, and equals the script's own timer; its CUDA memory equals `torch.cuda` and `nvidia-smi`; its NVML readings equal `nvidia-smi` sampled alongside, power as medians over a steady window, within stated tolerances | dry-run: exit 3, data wait checked, CUDA and NVML not proven. On the A100 at `a2e652d` the `nvidia-smi` fields ran and 71 of 74 checks held, under the tolerances before Nov 27 |
| granite-collapse | `run granite-collapse python examples/moe_dogfood.py --out $OUT/granite-collapse --collapse-layer <N>` | routing collapse reported on layer N in the final round; N is chosen and written in `ENVIRONMENT.txt` before the run | refused (needs CUDA with BF16) |

### The loader delay: measured with capture off and on

```bash
run loader-delay python examples/loader_delay_check.py --out $OUT/loader-delay
```

- **Measured on the A100 at `a2e652d` (Nov 23): the machine's, not TensorQuill's.** Time in `next()` over the sleep at step 100 was +24.42 ms with capture on and +24.37 ms with it off (medians), and no collection of 1 ms or more ran in either arm. The pause seen on the Mac is documented and left (Nov 24). The line stays, to repeat on the pinned commit. What was seen on CPU before that: on CPU, with TensorQuill on and a 50-step flush, one step of a run spends tens of milliseconds longer in the loader's `next()` than the loader's sleep; with TensorQuill off none does.
- **What the line keeps:** three rounds, capture off and capture on in fresh processes, the same loop as `system-check`. For every step of every arm and round: the injected sleep, the time in `next()`, the step's whole time, and for the `on` arm TensorQuill's own `data_wait` and `step_time` (`loader_delay.json`, `arm-<arm>-r<round>.json`). The flush-boundary steps are reported by name, **step 100 among them**, for both arms; so are the worst delay per arm with its step and round, every step over 15 ms, the slowest rest of a step, and each garbage collection of 1 ms or more with the thread it ran on.
- **Nothing is judged:** exit 0 means both arms were measured.
- **What CPU showed (PyTorch 2.15, macOS; not a GPU result):** in 5 of 5 `on` rounds one generation-2 garbage collection of 78 to 92 ms ran on TensorQuill's writer thread at a flush boundary (step 150 in this loop), while the training thread was in `next()`, which was 60 to 74 ms over its sleep. The `off` arm had no collection at all. `system-check`'s own loop shows its delay at step 100 (36 and 62 ms in two runs); with a collection callback around it the delay moved to step 150, beside a 92.5 ms collection. Where the pause lands moves with what is watching, so read every step, not step 100 alone. That is evidence of a cause, on one machine. It is not a fix and not a GPU measurement.
- **How it is reported (the author, Nov 22): the worst whole-step delay and the median overhead, separately.** The worst whole-step delay is a step's time less its injected sleep, against that round's median of the same (`worst_whole_step`, with its step and round, for each arm; `worst_whole_step_after_first` leaves out the first step, which is slow in both arms). The median overhead is section 2's primary criterion. A passing median does not explain the spike, and the spike is reported whatever the median says. The toy loop's own step-time overhead in `loader_delay.json` is labelled as such and is not the preregistered figure.
- **The link between the original step-100 delay and garbage collection is an inference**, and stays labelled so: the collection was seen beside a delay at step 150, never beside the delay at step 100. The run records the interpreter's version, CPU count and collection thresholds, since Colab's interpreter is not this Mac's.
- `system-check` still lists every step over its slack with both timers in `system.json`.

### Detector validation on one GPU and on two, Dec 12 and 13, 2026

One NVIDIA RTX PRO 6000 Blackwell Server Edition (PyTorch 2.15.0+cu132, Python 3.12), then two NVIDIA L40S on one node over NCCL (the same PyTorch). These runs are what `tensorquill.kind_support` rests on for the kinds named here; a result counts for the commit it ran on.

- **Seeded kinds.** `seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager): `non_finite`, `dead_activations`, `activation_drift`, `attention_collapse`, `attention_logit_growth`, `attention_uniform`, `loss_scale_trouble`, `loss_mask_empty`, `resume_lr_change`, `repeated_steps`, `data_stalled`, `input_starvation`, `starved_experts`, `memory_growth`, `memory_pressure`, `allocator_retries`. Each case plants one fault at a known step, exits 1 unless the planted arm reports the kind inside its window at the planted place, and exits 1 if the matched control reports it. Three limits from the same runs: `activation_drift` planted at a block's output instead of the default `mlp.down_proj` is found but named first in a later block on CUDA (FAIL there, PASS on the CPU toy); `non_finite` cannot tell a negative infinity from a NaN in an activation; a finite gradient whose squares overflow float32 reads as `non_finite` (both documented in sdk/README.md). Two of the sixteen failed the first pass on that card at `490bb986` the same day and pass since a change to the script, not to a rule: `activation_drift` (the plant moved from the block's output to `mlp.down_proj`) and `memory_growth` (the case judges by the incident's step). Eight of the kinds' rows ran again on the same card with their wider cases at the lane commit `96bca353` (102 case runs over seeds 0 and 1: 94 PASS, 6 FAIL that are the documented limits of `non_finite`, 2 FAIL that are the block-output drift), and `--case all` exited 0 there. Rules of these kinds changed after `12fe107a` only in what reads as not checked (a loader with no batch hash, starvation with too little traffic, a resume with no checkpoint recorded) and in naming an overflowed layer statistic apart from `non_finite`, whose row ran again after that change (Dec 13: every case PASS but the negative infinity). A whole run, `--case all`, printed PASS for all sixteen on an L40S at `4fbcc4cc` on Dec 13, 2026 ("Four GPUs" below).
- **Reply terminators.** `reply_terminator_check.py --case all --device cuda` printed PASS for its four cases on an RTX PRO 6000 Blackwell at `df22e838` (Dec 12, 2026): healthy checked, masked raised at its step and microbatch, observe and unread unavailable.
- **Frozen parameters.** `frozen_weights_check.py --device cuda --dtype bfloat16 --compile inductor` read its three cases as expected on an RTX PRO 6000 Blackwell on Dec 13, 2026, on a working tree holding the baseline-norm fix that is on `main` as `79de98d4` (the tree itself was no commit of `main`): healthy checked with no incident, the planted change raised on its parameter, the sharded case unavailable; 0 recompiles and 0 graph breaks. Before that fix, SmolLM2-360M with half its blocks frozen raised the kind on 18 of 144 untouched tensors. The same command read all three cases as expected again on an L40S at `4fbcc4cc` on Dec 13, 2026.
- **Resume configuration.** `resume_config_check.py --case all --device cuda` exited 0 on an RTX PRO 6000 Blackwell at the lane commit `952823f5` (Dec 12, 2026), after the fix that loads the checkpoint to the CPU (in `main`; `952823f5` itself is a lane's commit and not an ancestor of `main`, and the script has not run on a GPU at a commit of `main`): healthy, detected at step 8 naming `grad_accum` and `global_batch_size`, and unavailable. The same command exited 0 again on an L40S at `4fbcc4cc` on Dec 13, 2026, with the same three results.
- **Rows 04 and 15** (`validate_detectors.py --case 04 --case 15 --cuda`, seeds 1 and 2) on an L40S at `c772c4a8` (Dec 13, 2026): 22 PASS, 0 FAIL, 2 INCONCLUSIVE (the small-token control reads unavailable, as designed).
- **Two L40S at `c772c4a8`** (Dec 13, 2026): `replica_check.py` passed its control, bit-only, learning, missing-rank and (with 24 steps) delayed-rank arms, and through `python -m tensorquill serve` with its judge; `fsdp_check.py` passed for FSDP2 and FSDP1; `fsdp_sink_failure_check.py` passed for FSDP2 and FSDP1, and its DDP control failed its first check as it must; `trainer_ddp_check.py` passed in BF16 and FP16 with 0 graph breaks outside DDP's own wrapper and no frame compiled twice; `lightning_check.py` passed with DDP and with FSDP on two devices; `split_model_check.py` passed both arms. `gpu_system_check.py` on the second card held 69 of 70 lines (temperature 52 C against nvidia-smi's 48 C, tolerance 3 C).
- **Default capture's cost, by model size** (default `tensorquill.init(model)` against capture off, BF16, 4 by 1,024 tokens):

| Model | Setup | Cost of a step | Against a 3% limit |
|---|---|---|---|
| SmolLM2-360M | One RTX PRO 6000 Blackwell, 8 paired rounds (Dec 13, 2026) | +3.11% [+2.96%, +3.16%] | cannot tell; +3.08% [+3.04%, +3.16%] the day before |
| SmolLM2-1.7B | One RTX PRO 6000 Blackwell (Dec 12, 2026), one run; its interval and rounds were not kept | +2.42% | met, as the harness read it |
| Qwen3.5-4B | One RTX PRO 6000 Blackwell (Dec 12, 2026), one run; its interval and rounds were not kept, nor whether an adapter or the whole model trained | +2.10% | met, as the harness read it |
| SmolLM2-360M | Two L40S, compiled DDP, slowest rank, 5 rounds (Dec 13, 2026) | +1.80% (smallest round +1.73%, largest +1.84%) | under it |
| SmolLM2-1.7B | Two L40S, compiled DDP, slowest rank, 3 rounds (Dec 13, 2026) | +1.67% (+1.57% to +1.68%) | under it |

  So "under 3%" is to be claimed only by model size: it was read as met for models of 1.7 billion parameters and more on one GPU (one run each, whose raw logs were lost with the machine, so those two figures rest on the numbers written down that day), and it is measured with its rounds for both sizes under DDP; on the 360M model on one GPU it sits at about 3.1%, which the limit cannot be told from. The DDP figures come from a script that is not in the repository, and its two capture-off arms differed by under 0.15% in every round.
- **Not run:** a LoRA overhead on a 9-billion-parameter Qwen (the harness has no support for it yet), and on Qwen3.5-4B under DDP beyond one capture-off arm; Granite's router-only overhead on these cards; `hardware_errors`, `gpu_throttled`, `memory_imbalance`, `collective_desync` and `traincheck_violation` against a planted failure; any case of three or more ranks.

### Four GPUs, Dec 13, 2026

Four L40S on one machine (two per NUMA node), PyTorch 2.15.0, transformers 5.27.1, peft 0.22.0, at `4fbcc4cc`, with rank 2 as the faulty rank throughout, which two GPUs cannot place apart from rank 0's neighbour. The hybrid-mesh, mixed-placement and collective-count runs used scripts written for the session that are not in the repository; each was first run on four Gloo ranks on a Mac's CPU with the same results.

- **Replica drift, the faulty rank named.** `replica_check.py` on four ranks passed with its default plants, with both plants on rank 2 (`--plant 2:3:1.weight:neg --plant 2:5:0.weight:ulp`: rank 2 named as the outlier at both steps, by fingerprints and by signatures), with no plant (8 of 8 steps clean) and in the learning arm (0 of 40 steps differed).
- **Hybrid FSDP2 on a 2 by 2 mesh.** `fully_shard` on a mesh of two replica groups of two shards, with `replica_group=` each rank's replicate group. Healthy: both groups, [0, 2] and [1, 3], were compared on 16 of 16 steps with every parameter read and no `replica_drift`. With one value of rank 2's shard of one parameter changed after step 8: `replica_drift` from step 9 on in group [0, 2] naming that parameter only, and none in group [1, 3]. A group of two cannot say which of its ranks is the outlier, so the attribution there reads inconclusive (`two_ranks`).
- **Replicated and sharded parameters in one model.** A fully sharded model on a mesh of four with one parameter placed `Replicate`, compared across all four ranks. Healthy: the six shards are left unread, the replicated parameter is compared on 16 of 16 steps, no drift. With that parameter changed on rank 2 after step 8: `replica_drift` from step 9 on naming it only, and rank 2 attributed.
- **Flight Recorder, one rank skips and three wait.** `flight_recorder_hang_check.py --nproc 4 --skip-rank 2`: PASS with the default dumps on request (four dumps, `collective_hang` on the `all_reduce`, rank 2 named at fault). With `--dump on-timeout`: NOT PROVEN, as on two GPUs: ranks 0, 1 and 3 wrote a dump after 84 s, rank 2 wrote none, the hang is raised and no rank is blamed.
- **A late rank and a missing rank.** `replica_check.py --hold-rank 2`: with the release after the verdict the held steps read insufficient until released (PASS); with `--release never` they read insufficient naming rank 2 (PASS).
- **Compiled DDP on four ranks, bf16.** The session's parity script: losses and weights with capture on equal those with it off bit for bit, also across a save and resume, and the four ranks agree. A reply terminator masked on rank 2 was reported on rank 2 only (step 5), and a frozen parameter changed on rank 2 on rank 2 only (found at step 11, changed since step 7).
- **No collective added.** DDP for 40 steps under the Flight Recorder (`nccl2`): each of the four ranks recorded 45 collectives (40 `all_reduce`, 4 `broadcast`, 1 `all_gather`) with capture off, with the default capture, with `replica_group=` and `replica_every=1`, and with capture off again; the losses were equal in all four arms.
- **FSDP2 on four ranks.** `fsdp_check.py --arm fsdp2 --nproc 4` PASS; `fsdp_sink_failure_check.py --arm fsdp2 --nproc 4 --fail-rank 2` PASS; its `ddp` arm, the control, FAIL as it is meant to.
- **The `Trainer` under compiled DDP on four ranks, bf16.** `trainer_ddp_check.py --precision bf16 --seq-len 256` (its default 512 asks for more WikiText-2 tokens than the set holds at four ranks, and the script ends with status 2 before training): all checks passed. On each rank 400 steps recorded, the clipped gradient norm equal to the Trainer's logged one, the planted activation spike at step 250, 0 graph breaks outside DDP's own wrapper and 1 frame compiled, none twice; the control run without TensorQuill counts the same 3 graph breaks in `DistributedDataParallel.forward`, 1 frame and 0 recompiles.
- **Cost of the default capture under four-GPU DDP, SmolLM2-360M.** Compiled, BF16, 4 sequences of 1,024 tokens a rank, three rounds of capture off, on and off again in rotated order, the slowest rank's median step: 264.35 ms off and 267.85 ms on, +1.40% (1.27% to 1.48% over the rounds), with the second off arm within 0.12% of the first; peak memory 11,648 MiB off and 12,156 MiB on; 61,979 tokens a second. The losses of two runs without capture are not bit-identical in this script, which sets no determinism.
- **The four check scripts at this commit, on one of the cards.** `seeded_kinds.py --case all`: PASS for all sixteen kinds. `frozen_weights_check.py --device cuda --dtype bfloat16 --compile inductor`: healthy, detected and unavailable as expected. `reply_terminator_check.py --case all --device cuda`: four of four PASS. `resume_config_check.py --case all --device cuda`: exit 0, detected at step 8 naming `grad_accum` and `global_batch_size`.
- **The machine restarted once during the session.** It stopped answering while the first whole run of `seeded_kinds.py` was under way; that run was made again from the start after the restart, and nothing above comes from a run that was cut short.

## 2. The Granite compiler gate, four arms, and the overhead verdicts

```bash
TORCH_LOGS="graph_breaks,recompiles,cudagraphs" run granite-gate-4arm python examples/granite_compiler_gate.py --out $OUT/granite-gate-4arm --neuraldbg-path ../../NeuralDBG
# only if every arm, capture off too, shows CUDA-graph skips (see below):
run granite-gate-4arm-nocg python examples/granite_compiler_gate.py --out $OUT/granite-gate-4arm-nocg --mode default --neuraldbg-path ../../NeuralDBG
run profile-routers python examples/profile_overhead.py --out $OUT/profile --capture routers --steps 200 --warmup 50 --rounds 3
run profile-full python examples/profile_overhead.py --out $OUT/profile-full --capture full --trace

# the overhead verdicts (Gate 2's overhead criterion). A pilot first; N is taken from it, written down, then fixed
run overhead-pilot   python examples/overhead_harness.py --out $OUT/overhead-pilot --model granite --rounds 6
run overhead-routers python examples/overhead_harness.py --out $OUT/overhead-routers --model granite --rounds <N>
run overhead-grads   python examples/overhead_harness.py --out $OUT/overhead-grads --model granite --arm-set grads --rounds 6
# in the main environment (transformers 5.21 or later): K3's 0.5% over the same capture without it
run entropy-pilot    python examples/overhead_harness.py --out $OUT/entropy-pilot --model granite --arm-set token_entropy --rounds 6
run overhead-entropy python examples/overhead_harness.py --out $OUT/overhead-entropy --model granite --arm-set token_entropy --rounds <N>
```

- **The arms:** capture off, TensorQuill router-only, NeuralDBG, `wandb.watch`. Each runs in a fresh process with the same model, the same batches, 50 warm-up and 200 timed steps, three paired rounds, the order rotating by round. `gate.json` holds every arm and round, the failing and absent ones too, with what each tool observes and how often it samples.
- **Pass line, for the TensorQuill arm, the original criteria unchanged:** median overhead 1% or less against capture off (per round, on mean step time, so the flush steps count); **zero graph breaks**; zero recompiles after warm-up; zero CUDA-graph skips under `reduce-overhead`; every step recorded and every router's assignments summing to tokens × top-k. The three breaks of DDP's wrapper (section 4) are another run's observation and allow nothing here.
- **The primary 1% criterion, recorded before any scored run (the author, Nov 22): the median of the three paired overheads** (`overhead_median`: each round's mean step time over capture off's in the same round, minus one; then the median of the three). **Reported alongside, never scored: the ratio of the arms' median rounds** (`overhead_of_median_rounds`), for comparison with earlier results. `gate.json` names which is which (`overhead_criterion`). The first Granite benchmark in `sdk/README.md` shows both forms for one run: +0.66%, +0.79% and +0.72% by paired round, so +0.72% by the primary criterion, and +0.78% by the ratio of medians.
- **Amendment, Nov 26, 2026 (the author, SV3).** Two changes to the gate's terms, for two reasons: the `reduce-overhead` gate on Granite could not be measured on the A100, capture off included, and three paired rounds cannot tell 1% under the noise recorded between fresh processes (paired SD 0.4% to 1.6% across the six recorded A100 gate sets).
  - *The CUDA-graph line.* On the A100 (compute capability 8.0) CUDA graphs cannot record Granite's experts with no tool attached: `torch._grouped_mm` takes PyTorch's fallback path there, which copies the group offsets to the host (read in the PyTorch source at `v2.14.0` and at its head). Granite's recording failed on the RTX PRO 6000 too, which no record explains. Zero CUDA-graph skips is judged only where capture off itself can be recorded; elsewhere the scored mode is Inductor without CUDA graphs and the CUDA-graph line is recorded as not established. A gate whose capture off fails in round 1 stops there and reads not proven, exit 3.
  - *The overhead line.* Gate 2's overhead is scored by `examples/overhead_harness.py`'s verdict, not by this gate's median of three paired rounds: met when the top of the 95% distribution-free interval for the median paired overhead is at most the limit, not met when its bottom is above it, cannot tell otherwise; on a GPU shown to be unshared (a GPU whose process list cannot be seen measures and reports but scores nothing), with the round count fixed in advance from a pilot run. This replaces the instruction of Nov 22 above. The gate still measures and reports `overhead_median` and `overhead_of_median_rounds`; its overhead line reads "not judged here".
  - *A detector or switch* (`K3`'s 0.5%, a pinned flush) is judged over the same capture without it, not over capture off: in the harness, its arm's `"baseline"` is that capture's arm (`"routers"`).
- **The harness lines** (written Dec 2; the arms are as in the script's help). `overhead-routers` scores router-only capture at 1% against capture off; `overhead-entropy` scores `token_entropy=True` at 0.5% against the same routers read without it; `overhead-grads` measures `grads=1`, `10` and `50` and judges nothing (the owed `grads=N` spike-recall half has no script). **N:** `result.json` of the pilot gives the rounds needed to tell each limit, from the paired SD of the two identical capture-off arms; six rounds is the smallest that has an interval at all, so the pilot never scores. `python examples/overhead_harness.py plan --sd <SD> --limit 0.01` gives the same by simulation: at the recorded SD of 1.1% it gives 80 rounds by the formula and 110 for 90% power (the 0.5% limit takes more, 61 to 825 in the earlier simulation). **Expect "cannot tell" on Colab:** a container may not show which processes hold the GPU, and then no limit is scored, only measured; also `K3` stays off unless the verdict is "met". **On CPU** (Dec 2, `--model toy --device cpu --rounds 2 --warmup 50 --steps 50`): the three arm sets `routers`, `token_entropy` and `grads` each ran to status `dry_run`, exit 0; that says nothing about a GPU. A run of many rounds is long: use `--resume` after a stop.
- **Also reported, never scored:** the slowest timed step of every arm and round with how far it is over that round's median step (`worst_step_by_round`; every step's time is `step_ms` in `arm-<arm>-r<round>.json`), for capture off and on alike.
- **This loop has no data loader** (the batches are made before timing), so it cannot show a delay in `next()`. A pause of the training thread would show here as a slow step. The loader delay is section 1's `loader-delay`.
- **Statuses to expect:** an arm whose package is absent is `not_run`, never passed. A run without CUDA graphs is `not_proven` (exit 3). Granite under `reduce-overhead` may skip CUDA graphs in every arm, capture off included (`moe_dogfood.py` notes it on an RTX PRO 6000 with PyTorch 2.14.1): then the cause is the model, and the second line gives the other criteria with skips "not checked".
- **CPU:** dry-run with `--toy` (12 arm processes; off, TensorQuill and NeuralDBG measured; `wandb` `not_run`). **On the A100 (`ec089de`) all four arms were measured** under `default`, `max-autotune-no-cudagraphs` and eager: NeuralDBG added 285% and 297% and `wandb` 231% and 241% to the step in the two compiled modes (19 and 40 graph breaks), and 118% and 197% eager. Raise `--arm-timeout` if an arm passes an hour.
- `moe_dogfood.py` (two arms, in one process) is kept for `granite-collapse`; the gate is the new script.

## 2b. nanochat, the first stranger's script (SR1)

Not a script of this repository and never run. In a nanochat clone (its own data and tokenizer steps first), add `tensorquill.init(model, run_id="nanochat", updates=True)` in `scripts/base_train.py` just before `model = torch.compile(model, ...)` (line 246 at `92d63d4`) and train at least 100 steps, for example `python -m scripts.base_train --num-iterations 120 --run dummy`, with the sizes that fit the GPU. **Two checks:** the records' steps equal the optimizer steps taken (the global hooks fire for `MuonAdamW`), and the record says that Muon's parameters were not read by `updates=True` and never writes zeros for them. Recorded: the steps counted, the state of `update_rms`, any crash. A failure of either check is a bug in the one-line promise, fixed before 0.1.0.

## 3. Distributed, over NCCL

Two GPUs first as a smoke, then eight on one node, each through files and through a live server.

```bash
T="python -m torch.distributed.run"
run replica-2-files     $T --nproc-per-node=2 examples/replica_check.py --out $OUT/replica-2-files
run replica-8-files     $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-files
run replica-8-learning  $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-learning --arm learning --steps 40
run replica-8-clean     $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-clean --no-plants
run replica-8-bits      $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-bits --plant 1:2:0.weight:negzero --plant 7:4:1.weight:ulp
run replica-8-late      $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-late --hold-rank 7 --release after-verdict
run replica-8-missing   $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-missing --hold-rank 7 --release never

# a live server and its Python judge, in its own shell, stopped (Ctrl-C) after the two runs; serve finds the
# binary through TENSORQUILL_SERVER_BIN, checks that it reports protocol 8, and adds --http-listen 127.0.0.1:50052
python -m tensorquill serve --listen 127.0.0.1:50051 --store $OUT/store --watchdog-seconds 0.5 --flush-seconds 0.3 --judge-interval 0.2
run replica-8-server    $T --nproc-per-node=8 examples/replica_check.py --mode server --endpoint grpc://127.0.0.1:50051 --store $OUT/store --status-interval 0.5 --out $OUT/replica-8-server --steps 24 --step-seconds 0.3
run replica-8-server-learning $T --nproc-per-node=8 examples/replica_check.py --mode server --endpoint grpc://127.0.0.1:50051 --store $OUT/store --status-interval 0.5 --out $OUT/replica-8-server-learning --arm learning --steps 24 --step-seconds 0.3
```

- Each run leaves a `verdict.json` under its `--out`. The default plants are three, on steps 1, 3 and 5. With delayed or missing telemetry, training keeps moving and coverage reads as incomplete.
- Reported for each: the processing latency, with the clock started when the server has stored and acknowledged the last required observation, and the end-to-end time from the training step to the verdict.
- `--healthy-mismatch report` (the default) counts healthy steps whose signatures differ: how often that happens on eight GPUs decides the signature-only replica rule (the plan's step 6.1).
- CPU: dry-run on 2 and 3 Gloo ranks for the files arm, the learning arm, `--no-plants`, the `negzero` and `ulp` plants and both `--release` values; the server lines are the wave exit gate's (2, 3 and 8 CPU ranks).

## 4. Frameworks

```bash
# Lightning: a real LightningModule (SmolLM2-360M on WikiText-2); Lightning launches the ranks itself
run lightning-ddp        python examples/lightning_check.py --out $OUT/lightning-ddp --devices 2
run lightning-fsdp       python examples/lightning_check.py --out $OUT/lightning-fsdp --devices 2 --strategy fsdp --fsdp-wrap blocks
run lightning-fsdp-flat  python examples/lightning_check.py --out $OUT/lightning-fsdp-flat --devices 2 --strategy fsdp --fsdp-wrap none
# Hugging Face Trainer under DDP, torch_compile, 2 GPUs
run trainer-ddp-fp16     torchrun --nproc-per-node 2 --master-port 29541 examples/trainer_ddp_check.py --out $OUT/trainer-ddp-fp16
run trainer-ddp-bf16     torchrun --nproc-per-node 2 --master-port 29542 examples/trainer_ddp_check.py --out $OUT/trainer-ddp-bf16 --precision bf16
# the same two runs with no TensorQuill callback: Dynamo's graph breaks per rank, for the control side
run trainer-ddp-fp16-control torchrun --nproc-per-node 2 --master-port 29543 examples/trainer_ddp_check.py --out $OUT/trainer-ddp-fp16-control --control
run trainer-ddp-bf16-control torchrun --nproc-per-node 2 --master-port 29544 examples/trainer_ddp_check.py --out $OUT/trainer-ddp-bf16-control --precision bf16 --control
# Megatron's own TopKRouter, one GPU, capacity dropping off, on, and on with padding
run megatron-routing     python examples/megatron_routing_check.py --out $OUT/megatron-routing            # installed megatron-core; or add --megatron /path/to/Megatron-LM
run megatron-position    python examples/megatron_routing_check.py --out $OUT/megatron-routing-position --drop-policy position
```

- **Lightning checks:** one capture per rank, closed cleanly; each rank's recorded steps and `train/loss` equal the `global_step` and loss its own module logged; the ranks' losses differ; the planted activation spike is at the planted step in the planted block on every rank. Under mixed precision the loss comparison may need `--loss-tolerance 1e-3` (default 1e-5).
- **`Trainer` checks:** one capture per rank; steps equal the `Trainer`'s `global_step`; the mean over ranks of the recorded loss equals the loss the `Trainer` logged; each rank's clip norm equals its logged `grad_norm`; under `fp16`, each rank's recorded skip equals Accelerate's own flag step by step; spike and probe as in `trainer_check.py`.
- **Megatron check:** the top-k map before dropping is read from Megatron's own `apply_router_token_dropping` and the map after from what the router returned; TensorQuill's per-expert counts must equal kept, padding, and their sum equal what the dispatcher sends, with dropping off, on, and on with padding. Guards make each arm fail if nothing was dropped or padded where it must be.
- **CPU:** Lightning DDP dry-run on two CPU processes (exit 0); FSDP refused by Lightning 2.6.6 itself without CUDA (exit 2), so **both FSDP lines have never run on the CPU** (they ran on two L40S at `ec089de`, Nov 24, 2026); the `Trainer` under DDP dry-run on two processes, eager and `aot_eager` (exit 0); the Megatron check dry-run against **a stand-in router with Megatron's own dropping code**, read from the clone. **Megatron's own `TopKRouter`** (megatron-core 0.20.1) passed both lines on the A100 at `a2e652d`, world size 1; its package needs `triton` and its gating needs CUDA. Under tensor parallel it has not run.
- **The DDP wrapper's graph breaks (the author, Nov 22: documented as observed in both control and instrumented runs).** Under DDP, Dynamo breaks inside `DistributedDataParallel.forward` itself: three times on CPU with PyTorch 2.15 and `aot_eager`, the same reasons and counts with and without TensorQuill (a test holds the two equal). On the GPU the `-control` lines give the count without TensorQuill and the checked lines the count with it, per rank, in each `result.json` (`ddp_wrapper_breaks`, `other_breaks`). The checked run fails on any break outside the wrapper; the wrapper's are reported, not failed. **If the two runs' counts differ, report it: the difference would be TensorQuill's.** Inductor under DDP has never run. The Granite gate (section 2) keeps its zero-break line.
- **If Lightning FSDP records no steps or no gradients:** stop and report. That would be the SDK's to fix, not the harness's.
- TensorQuill records per-expert counts only, so "dropped" in the Megatron check is derived from Megatron's pre-drop map. Reporting drops itself would be an SDK change, not asked for.

## 5. Flight Recorder

```bash
run fr-hang    python examples/flight_recorder_hang_check.py --out $OUT/fr-hang --nproc 2 --skip-rank 1
run fr-hang-4  python examples/flight_recorder_hang_check.py --out $OUT/fr-hang-4 --nproc 4 --skip-rank 2   # more than one rank waiting
```

- **What it does:** a small job in which one rank does not enter one `all_reduce` at step 5, so the others hang for real. The driver sets the Flight Recorder variables (`TORCH_FR_BUFFER_SIZE`, `TORCH_FR_DUMP_TEMP_FILE`, `TORCH_NCCL_ENABLE_MONITORING`, `TORCH_NCCL_DUMP_ON_TIMEOUT`, `TORCH_FR_DUMP_ON_TIMEOUT`, and the two former names), waits a bounded time (150 s by default), ends every process itself, fails if any is left, and runs PyTorch's own analyzer and `python -m tensorquill ... --flight-recorder` on the dumps PyTorch wrote. Since Dec 13, 2026 the default is `--dump on-request`: once the hang is established each rank asks its active backend's recorder for its dump (PyTorch 2.15 can resolve "nccl" to nccl2, whose recorder is its own; the legacy writer returned an empty dump there). `--dump on-timeout` is PyTorch's own trigger, the path a user's job takes.
- **PASS:** TensorQuill's first `collective_hang` names `all_reduce`, sequence 6, the rank at fault `[1]` and the waiting ranks, at step 3 (the newest step is held back by design), with every rank's dump present.
- **NOT PROVEN (exit 3):** no dump, a rank without a usable dump (none written, or one with no recording), or dumps PyTorch's own analyzer cannot read. The hang is still raised from the other ranks' dumps, with `all_ranks_entered` null: which rank was at fault is unknown, not "every rank entered". Dumps that all hold no recording leave the collective checks unavailable. **If the sleeping rank writes no dump the result is NOT PROVEN: that is the likeliest GPU outcome to watch for.** If NCCL numbers its first collective otherwise, the check fails with both numbers printed: decide then, do not re-derive the expectation from the result.
- **CPU:** dry-run, exit 3. The hang, the bound and the ending work and no process is left; PyTorch writes the dumps on request (Gloo has no dump on timeout); but PyTorch 2.15's own analyzer cannot read its Gloo dumps (`KeyError`, fixed upstream after 2.15). The check against the plan is tested on dumps built in the analyzer's test format. **The NCCL path ran once:** `fr-hang` passed on two L40S at `ec089de` (Nov 24, 2026), every rank's dump written on the collective's timeout. **Dec 13, 2026, two L40S, PyTorch 2.15.0:** at `c772c4a8` on timeout the hang was raised (job ended in 82 s) but rank 1 wrote no dump, so NOT PROVEN; on request the legacy writer gave two empty dumps, read then as checked with no incident. On the tree committed as `04d7752a`: the default and `--dump on-request` PASS with both ranks' dumps and rank 1 named; `--dump on-timeout` raises the hang from rank 0's dump alone and exits 3. `fr-hang-4` has not run.

## 6. Independent fault injection (`lm-resiliency`), in its own environment

```bash
# in the PyTorch 2.10 to 2.13 environment, 8 GPUs
run fault-injection         torchrun --standalone --nproc-per-node=8 examples/fault_injection_check_entry.py --lm-resiliency /path/to/lm-resiliency --artifact-dir $OUT/fault-injection
run fault-injection-compare python examples/fault_injection_check.py --artifact-dir $OUT/fault-injection
```

- **What it does:** runs their campaign unchanged, with a TensorQuill session attached on every rank, and keeps the captures beside their `injection.json`. The comparison reads only `injection.json` as ground truth (never their own localization) and credits a TensorQuill report only with the exact rank and an iteration inside the injection's window.
- **The pass rule (the author, Nov 22):** an occurrence is found only when TensorQuill names the exact injected rank within the iteration window of `injection.json`. The campaign passes if every occurrence is found with no false report (exit 0); otherwise it fails (exit 1). **Partials, misses and false reports are published whatever the verdict**: they are all in `tensorquill_comparison.json`, whose `status` is the strict verdict. Missing ground truth or an incomplete run is **not proven** (exit 3): no `injection.json`, no `completed_iterations`, an injection still pending when the campaign ended, a rank's capture missing or ending before the campaign's last iteration. The scored line carries no `--measure`.
- **The environment:** the campaign's own (PyTorch 2.10 to 2.13). The entry script writes its exact versions on rank 0, inside that environment (`tensorquill/attach.json`: PyTorch, CUDA, NCCL, Python, TensorQuill), and the comparison carries them into the result as `campaign_environment`. Quote that with the result.
- `torchrun` may exit non-zero if their own tool misses something; the artifacts are still written, so run the comparison anyway.
- **To expect:** delay faults are probably misses (no server is attached); TensorQuill's hooks also fire during their replay forwards, which may add reports. Both are results to read, not to filter.
- **CPU:** the comparison and the wrapper dry-run on **a stub campaign of ours with a constructed `injection.json`** (exit 0, 3 of 3 found). **The real campaign has never run**, and TensorQuill has never run on PyTorch below 2.15 here (CI covers 2.6 and 2.9).

## 7. TrainCheck

A disposition for B5, B7, B11, B12, B13, B15, B16 and B20 from `experiments/traincheck-bugs`. No GPU command is written: the experiment's tests pass on CPU (18 in the exit gate), and which of the eight need a GPU has not been worked out.

## 8. The independent real job

**Not named (decision D10): the job, its tracker and its parallelism are the author's.** Once named: 100 steps as a smoke, then at least 1,000, with `tensorquill.init(...)` as `sdk/RUN_ON_YOUR_JOB.md` describes, a server on the node, and a watcher (`python -m tensorquill $OUT/store/runs/<run_id> --rank all --watch`). Every false incident is recorded. The author's failure table gets an entry only for a genuine example.

## 9. Correctness audit, pass 5

After the runs, on the same revision: the audit's fifth pass over the captures in `$OUT`.

## 10. One machine with two GPUs, then one with eight: the session sheet

Written Dec 3, 2026 against `d14380b`. Nothing in it has run on a GPU. Each line's script was read on that commit, its options compared with the script's `--help`, and where the script has a CPU form (`--cpu`, `--toy`, `--dry-run`, `--devices cpu,cpu`) that form was run on this Mac (macOS, 8 CPU cores, PyTorch 2.15, Transformers 5.23.0) with the same other options; "How the lines were checked" at the end says which. The single-GPU results of Dec 2 and 3 (section 1) are not repeated here: they count for `89a1884` and `87dbd39` only.

**Order.** The two-GPU machine first, cells M0 to M9; the eight-GPU machine after, cells E0 to E6. The re-check of cell M1 comes first because the router hook's compiled path changed after the last GPU run (`2193048b` and `4f534dc4`, Dec 3: a router refused inside a compiled forward no longer compiles the model again, and the hook's list of problems is no longer held in its closure, which PyTorch 2.6 guards on). **Pin the session to one commit** that is green on Linux CI, as for the single-GPU set.

**Times.** The "CPU" column gives the wall time of the CPU form on this Mac. It says how long the script's own machinery takes (process start, the process group, the judge), not how long the GPU run takes. Where a script bounds itself, that bound is the most a line can take: `fsdp_check.py` and `megatron_tp_check.py` wait at most 900 s for their ranks (`--timeout`), the Flight Recorder check 150 s with NCCL, and each `replica-*-server` line sleeps 0.3 s in each of its 24 steps (about 7 s) before its last status. No time is estimated for a line that loads SmolLM2 or Granite.

**Exit statuses** are the sheet's: 0 PASS, 1 FAIL, 2 bad arguments or a missing requirement, 3 NOT PROVEN. Every line goes through `run`, which prints `<name>: exit <N>` and adds it to `$OUT/RESULTS.txt`; a line that fails is recorded and reported, not run again silently.

### Two GPUs, one machine

```bash
# cell M0: the revision, packages, the server, the environment record, the wrapper. From the repository root.
git checkout <the CI-green SHA> && git rev-parse HEAD && git status --porcelain      # no line after the SHA
pip install --no-deps -e sdk
pip install pyarrow "transformers>=5.21" accelerate huggingface_hub nvidia-ml-py wandb neuraldbg megatron-core lightning pytest
(cd server && cargo build --release) && export TENSORQUILL_SERVER_BIN=$PWD/server/target/release/tensorquill-server
$TENSORQUILL_SERVER_BIN protocol                                                    # must print 8
export OUT=$PWD/tensorquill-out/v1-multigpu-$(git rev-parse --short HEAD) && mkdir -p $OUT/recheck
(git rev-parse HEAD; python -c "import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"; python -c "import torch; print('nccl', torch.cuda.nccl.version())"; nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv; nvidia-smi topo -m; pip freeze | grep -i -E "^(torch|transformers|accelerate|lightning|wandb|neuraldbg|megatron|nvidia-ml-py|pyarrow)") | tee $OUT/ENVIRONMENT.txt
cd sdk
run() { name=$1; shift; echo "$ $*" > $OUT/$name.log; "$@" >> $OUT/$name.log 2>&1; code=$?; echo "$name: exit $code" | tee -a $OUT/RESULTS.txt; tail -n 15 $OUT/$name.log; return $code; }
T="python -m torch.distributed.run"
```

```bash
# cell M1: the single-GPU re-check on the pinned commit, on GPU 0 only. The router lines first, then cell 4's smoke lines
CUDA_VISIBLE_DEVICES=0 run recheck-router-guard python -m pytest tests/test_router_guard.py -ra
CUDA_VISIBLE_DEVICES=0 TORCH_LOGS="graph_breaks,recompiles,cudagraphs" run recheck-compile-gate python examples/gpu_check.py --auto-routers
CUDA_VISIBLE_DEVICES=0 run recheck-routing-entropy python examples/seeded_failures.py --case routing_entropy_collapse --out $OUT/recheck/routing-entropy
CUDA_VISIBLE_DEVICES=0 run recheck-loader-delay python examples/loader_delay_check.py --out $OUT/recheck/loader-delay --rounds 1
CUDA_VISIBLE_DEVICES=0 run recheck-megatron python examples/megatron_routing_check.py --out $OUT/recheck/megatron
CUDA_VISIBLE_DEVICES=0 run recheck-wandb-toy python examples/granite_compiler_gate.py --out $OUT/recheck/wandb-toy --toy --arms off,tensorquill,wandb --rounds 1 --warmup 50 --steps 50
CUDA_VISIBLE_DEVICES=0 run recheck-load-smollm2 python examples/gpu_probe_coverage.py --out $OUT/recheck/load-smollm2 --steps 50 --probe-every 50
CUDA_VISIBLE_DEVICES=0 run recheck-load-granite python examples/gpu_probe_coverage.py --out $OUT/recheck/load-granite --model ibm-granite/granite-3.0-1b-a400m-base --steps 50 --probe-every 50
CUDA_VISIBLE_DEVICES=0 run recheck-gate-granite python examples/granite_compiler_gate.py --out $OUT/recheck/gate-granite --arms off,tensorquill,wandb,neuraldbg --rounds 1 --warmup 50 --steps 50 --mode default
CUDA_VISIBLE_DEVICES=0 run recheck-overhead python examples/overhead_harness.py --out $OUT/recheck/overhead --model toy --rounds 2 --warmup 50 --steps 50
CUDA_VISIBLE_DEVICES=0 run recheck-pinned-flush python examples/pinned_flush_check.py --out $OUT/recheck/pinned-flush --rounds 1
```

```bash
# cell M2: the replica comparison on 2 ranks (one per GPU, NCCL), through the rank files
run replica-2-files     $T --nproc-per-node=2 examples/replica_check.py --out $OUT/replica-2-files
run replica-2-learning  $T --nproc-per-node=2 examples/replica_check.py --out $OUT/replica-2-learning --arm learning --steps 40
run replica-2-clean     $T --nproc-per-node=2 examples/replica_check.py --out $OUT/replica-2-clean --no-plants
run replica-2-bits      $T --nproc-per-node=2 examples/replica_check.py --out $OUT/replica-2-bits --plant 1:2:0.weight:negzero --plant 1:4:1.weight:ulp
run replica-2-late      $T --nproc-per-node=2 examples/replica_check.py --out $OUT/replica-2-late --hold-rank 1 --release after-verdict
run replica-2-missing   $T --nproc-per-node=2 examples/replica_check.py --out $OUT/replica-2-missing --hold-rank 1 --release never
```

```bash
# cell M2b: the same through a live server and its judge. First, in a second shell, from sdk/, with OUT and
# TENSORQUILL_SERVER_BIN exported as in cell M0 (stopped with Ctrl-C after the two lines below):
python -m tensorquill serve --listen 127.0.0.1:50051 --store $OUT/store --watchdog-seconds 0.5 --flush-seconds 0.3 --judge-interval 0.2 2>&1 | tee $OUT/serve-2.log
# then, in the first shell:
run replica-2-server          $T --nproc-per-node=2 examples/replica_check.py --mode server --endpoint grpc://127.0.0.1:50051 --store $OUT/store --status-interval 0.5 --out $OUT/replica-2-server --steps 24 --step-seconds 0.3
run replica-2-server-learning $T --nproc-per-node=2 examples/replica_check.py --mode server --endpoint grpc://127.0.0.1:50051 --store $OUT/store --status-interval 0.5 --out $OUT/replica-2-server-learning --arm learning --steps 24 --step-seconds 0.3
```

```bash
# cell M3: DDP and FSDP. A plain loop under FSDP2 and FSDP1; then the frameworks of section 4
run fsdp2-2 python examples/fsdp_check.py --nproc 2 --arm fsdp2 --out $OUT/fsdp2-2
run fsdp1-2 python examples/fsdp_check.py --nproc 2 --arm fsdp1 --out $OUT/fsdp1-2
run trainer-ddp-bf16         torchrun --nproc-per-node 2 --master-port 29542 examples/trainer_ddp_check.py --out $OUT/trainer-ddp-bf16 --precision bf16
run trainer-ddp-bf16-control torchrun --nproc-per-node 2 --master-port 29544 examples/trainer_ddp_check.py --out $OUT/trainer-ddp-bf16-control --precision bf16 --control
run trainer-ddp-fp16         torchrun --nproc-per-node 2 --master-port 29541 examples/trainer_ddp_check.py --out $OUT/trainer-ddp-fp16
run trainer-ddp-fp16-control torchrun --nproc-per-node 2 --master-port 29543 examples/trainer_ddp_check.py --out $OUT/trainer-ddp-fp16-control --control
run lightning-ddp       python examples/lightning_check.py --out $OUT/lightning-ddp --devices 2
run lightning-fsdp      python examples/lightning_check.py --out $OUT/lightning-fsdp --devices 2 --strategy fsdp --fsdp-wrap blocks
run lightning-fsdp-flat python examples/lightning_check.py --out $OUT/lightning-fsdp-flat --devices 2 --strategy fsdp --fsdp-wrap none
```

```bash
# cell M4: one model split by layer over the two GPUs, in one process (default --devices cuda:0,cuda:1)
run split-device-map python examples/split_model_check.py --out $OUT/split-device-map --arm device-map
run split-manual     python examples/split_model_check.py --out $OUT/split-manual --arm manual
run split-moe        python examples/split_model_check.py --out $OUT/split-moe --arm moe
run split-offload    python examples/split_model_check.py --out $OUT/split-offload --arm offload
```

```bash
# cell M5: Megatron-core under tensor and sequence parallelism, 2 ranks
run megatron-tp2 python examples/megatron_tp_check.py --nproc 2 --tp 2 --out $OUT/megatron-tp2
```

```bash
# cell M6: nn.DataParallel, through the Trainer, which wraps the model in it when it sees two GPUs and no torchrun.
# The expected record is written BEFORE the run and is not edited after it.
cat > $OUT/dp-smoke.EXPECTED.txt <<'EOF'
nn.DataParallel (several GPUs in one process) is not supported by TensorQuill; sdk/RUN_ON_YOUR_JOB.md lists it as not tested.
This line is a smoke, never scored. Expected in smoke.json: "cuda_device_count": 2, "n_gpu": 2, "data_parallel": true, "torchrun": false.
TensorQuill's numbers from this run are not trusted, whichever way its checks read; a failed check is recorded, not fixed in this session.
Exit 0 (training finished) and exit 3 (training raised, the error in "train_error") are both results.
One outcome would be a bug in TensorQuill: a "train_error" whose traceback runs through tensorquill (capture never raises into training).
EOF
CUDA_VISIBLE_DEVICES=0,1 run dp-smoke python examples/trainer_check.py --out $OUT/dp-smoke --precision bf16 --smoke
```

```bash
# cell M7: the second GPU on its own, while GPU 0 is idle: system readings, the compile gate, an activation kind
nvidia-smi --query-gpu=index,uuid,utilization.gpu,power.draw,temperature.gpu,memory.used --format=csv | tee $OUT/gpu1-before.txt
CUDA_VISIBLE_DEVICES=1 run gpu1-system python examples/gpu_system_check.py --out $OUT/gpu1-system
CUDA_VISIBLE_DEVICES=1 TORCH_LOGS="graph_breaks,recompiles,cudagraphs" run gpu1-compile-gate python examples/gpu_check.py --auto-routers
CUDA_VISIBLE_DEVICES=1 run gpu1-dense-outlier python examples/dense_outlier_check.py --out $OUT/gpu1-dense-outlier
nvidia-smi --query-gpu=index,uuid,utilization.gpu,power.draw,temperature.gpu,memory.used --format=csv | tee $OUT/gpu1-after.txt
```

```bash
# cell M8: a real NCCL hang, read from PyTorch's Flight Recorder dumps (section 5)
run fr-hang python examples/flight_recorder_hang_check.py --out $OUT/fr-hang --nproc 2 --skip-rank 1
```

```bash
# cell M9: after every cell that matters, pack the results (from sdk/); copy the archive off the machine before it is released
(cd .. && tar czf v1-multigpu-results-$(git rev-parse --short HEAD).tgz tensorquill-out && ls -la v1-multigpu-results-*.tgz)
```

| Name | What it proves | Expected | CPU (Dec 3, `d14380b`) |
|---|---|---|---|
| recheck-router-guard | The refused-router cases compiled with the `eager` and `aot_eager` backends (one compile, no graph break, the refusal said once in eager mode's words), on this machine's PyTorch. It runs on the CPU: it is the PyTorch version that is new here, not the device | every test passes; with `TENSORQUILL_SERVER_BIN` exported none is skipped | 88 passed with the binary built, 85 passed and 3 skipped without it; 20 s |
| recheck-compile-gate | The router hook's changed compiled path under Inductor and `reduce-overhead` on CUDA, with every router counted (no router is refused in this script) | exit 0, as at `89a1884`: no graph break, recompile or CUDA-graph skip; router counts exact; token entropy within 1e-5 and `routing_entropy_collapse` at step 16; `routers="auto"` counts every router of a tiny Granite. Exit 3 only if that model breaks the graph with no capture | `aot_eager` with `--skip-overhead`, exit 0, 6 s |
| recheck-routing-entropy | `routing_entropy_collapse` on CUDA on the pinned commit | exit 0, the incident names the gate and is dated at the seeded step (step 250 at `89a1884`) | `--toy`, exit 0, 2 s |
| recheck-loader-delay, -megatron, -wandb-toy, -load-smollm2, -load-granite, -gate-granite, -overhead, -pinned-flush | Cell 4's smoke lines (all but the token-entropy one, which now runs in the main environment in cell 4), never scored: each branch starts, loads and writes its files on this commit | as in section 0: exit 0; `recheck-overhead` may exit 3 ("cannot tell") when the GPU cannot be shown to be unshared; `recheck-gate-granite` takes `--mode default` (section 0) | loader `--rounds 1` exit 0, 26 s; wandb toy exit 0, 10 s (`wandb` not installed here: that arm `not_run`); overhead `--model toy --device cpu` exit 0, 24 s; pinned `--dry-run` exit 0, 5 s; probe coverage `--toy` exit 0, 3 s. The Megatron line and the two real-model lines: `--help` only |
| replica-2-files | Drift found on two GPU ranks, and two ranks never named | exit 0: `replica_drift` at steps 1, 3 and 5 on the planted parameter; every attribution entry of a planted parameter `inconclusive`, why `two_ranks`. `verdict.json`'s `healthy_signatures` counts the unplanted steps whose signatures differ: reported, not failed | exit 0, 5 s (0 of 3 healthy steps differed) |
| replica-2-learning | Whether two GPU replicas that really train keep bitwise equal weights (the weights' signatures, not the activations) | exit 0; weights changed on both ranks; `learning_signatures` gives how many of 40 steps' signatures differed: recorded whatever it is | exit 0, 11 s (0 of 40) |
| replica-2-clean, replica-2-bits | No false drift; a change of bits alone is evidence and raises nothing | exit 0; `-bits`: fingerprints agree and signatures differ on the planted parameter, no `replica_drift`, attribution `inconclusive` (`two_ranks`) | exit 0, 5 s each |
| replica-2-late, replica-2-missing | A held rank reads `insufficient` and training never waits | exit 0; `-late`: steps read `insufficient` naming rank 1, then are judged once released; `-missing`: they stay `insufficient` and training ends on both ranks | exit 0, 4 s each |
| replica-2-server, -server-learning | The same verdict from the judge's `replica` object in `watchdog.json` | exit 0, within one status interval plus the margin | 2 and 3 Gloo ranks against a debug build of the server, exit 0, 11 to 12 s each |
| fsdp2-2, fsdp1-2 | FSDP2 and FSDP1 on NCCL: shard norms combine to the whole parameters' (gradients, weights, update RMS), the activation spike found, and the probe off on a sharded model (`probe: {"not_run": ...}` on every rank's first record, the probe callback never entered) | exit 0; exit 3 if a rank's shard of the planted parameter is empty or the plant makes no spike | `--cpu`, exit 0, 6 s and 5 s |
| trainer-ddp-*, lightning-* | As section 4 (ran once on two L40S at `ec089de`) | as section 4; the `-control` lines give the DDP wrapper's graph breaks without TensorQuill | on 2 Gloo ranks with `--toy`: trainer `--eager` exit 0, 9 s; trainer `--backend aot_eager` exit 0, 10 s, and with `--control` exit 0, 9 s (3 breaks in `DistributedDataParallel.forward` per rank, 0 elsewhere); Lightning DDP exit 0, 10 s; Lightning FSDP exit 2, Lightning's own refusal without CUDA. `--precision` was `--help` only |
| split-device-map, -manual, -moe, -offload | One model across two GPUs in one process: statistics copied across devices, grad and weight norms equal to the script's own, no added synchronising call outside flush steps. `-moe`: a router on the second GPU **refused** with the `indices=` fix named (a real refusal on CUDA, eager: this script does not compile), then counted with the fix | exit 0 each on two GPUs | `--toy --devices cpu,cpu`, exit 3 each (both halves on one device, no sync count without CUDA), every other check PASS; 3 to 4 s |
| megatron-tp2 | Router counts on each rank equal the column sums of Megatron's own `routing_map` under tensor and sequence parallelism; the `replica_params` filter | exit 0: `filtered` raises no drift; `unfiltered` names only the sharded weights. Exit 2 if `megatron.core` cannot be imported | `--cpu` (stand-in router), exit 0, 4 s |
| dp-smoke | What happens under `nn.DataParallel`: the expected record is written first, in the cell | as `dp-smoke.EXPECTED.txt` says | `--toy --smoke --eager`, exit 0, 6 s: no GPU, so `n_gpu` 0 and no wrap; says nothing of `nn.DataParallel` |
| gpu1-system | The system readings when the process's GPU is not the machine's first: TensorQuill finds the NVML device by UUID (`system.py`), the script's `nvidia-smi` by UUID too. A reading taken from the idle GPU 0 would most likely show as a power or temperature mismatch, not surely; `gpu1-before.txt` and `gpu1-after.txt` keep both GPUs' rows | exit 0, every check holding as on one GPU at `89a1884` (70 of 70) | exit 3 on CPU (data wait checked, CUDA and NVML not proven), 15 s |
| gpu1-compile-gate | `recheck-compile-gate` on the second GPU: the routing checks (the first incident dated at a seeded router collapse, and `routing_entropy_collapse`). This script holds no activation kind | as `recheck-compile-gate` | as above |
| gpu1-dense-outlier | An activation kind on the second GPU: the SmolLM2 outlier | exit 0, found at the seeded step; "Graph breaks: 0" | `--toy --backend aot_eager`, exit 0, 14 s |
| fr-hang | As section 5 | PASS (exit 0); NOT PROVEN (exit 3) if a rank writes no dump. By default (since Dec 13, 2026) each rank writes its dump on the driver's request once the hang is established, about 13 s in all on two L40S; with `--dump on-timeout` the dump comes on PyTorch's timeout: process-group timeout 60 s, dump wait 30 s, and the driver ends every process by its bound, 150 s by default | `--cpu`, exit 3 as expected (PyTorch 2.15's analyzer cannot read Gloo dumps), 9 s; on Gloo the script asks for the dumps itself, so that time says nothing of the NCCL wait |

Archive: `$OUT` whole (each line's log, `RESULTS.txt`, `ENVIRONMENT.txt`, every `--out` folder with its `verdict.json`, `result.json`, `smoke.json` or `system.json`, the store of cell M2b with `serve-2.log`, `dp-smoke.EXPECTED.txt`, the two `nvidia-smi` files), packed by cell M9.

```bash
# cell M10: the four checks written on Dec 3, 2026 (each launches its own ranks; none has run on a GPU). From sdk/.
CUDA_VISIBLE_DEVICES=0 TORCH_LOGS="graph_breaks,recompiles,cudagraphs" run router-refusal python examples/compiled_router_refusal_check.py --out $OUT/router-refusal
run activation-compare-2 python examples/activation_compare_check.py --nproc 2 --out $OUT/activation-compare-2
run syncbn-2 python examples/sync_batchnorm_check.py --nproc 2 --out $OUT/syncbn-2
run fsdp-sink-fsdp2 python examples/fsdp_sink_failure_check.py --nproc 2 --arm fsdp2 --out $OUT/fsdp-sink-fsdp2
run fsdp-sink-fsdp1 python examples/fsdp_sink_failure_check.py --nproc 2 --arm fsdp1 --out $OUT/fsdp-sink-fsdp1
```

| Name | What it proves | Expected | CPU (Dec 3, 2026) |
|---|---|---|---|
| router-refusal | A refused router beside a counted one under Inductor and CUDA graphs: one compile, no graph break, no CUDA-graph skip, the refusal said once with eager mode's reason | exit 0 | `--cpu` (`aot_eager`), exit 0; the CUDA-graph line reads NOT RUN there |
| activation-compare-2 | The cross-rank activation compare on GPU ranks: healthy ranks compared at every probe step, a difference planted in one rank's forward seen from its block on, training bitwise that of a run with no probe | exit 0 or 3. Whether healthy ranks' signatures are bitwise equal is printed as a FINDING, not judged; with two ranks the planted verdict is `inconclusive`. 3 (NOT PROVEN) when two runs with no probe differ, or healthy ranks already differ | `--cpu --nproc 2`, exit 0 |
| syncbn-2 | Plain BatchNorm reads `buffers_differ` by name and raises nothing; SyncBatchNorm is compared at every probe step, as the README states and nothing has shown | exit 0 (3 as above). A FAIL of "every probe step compared" under SyncBatchNorm means the README's sentence is wrong | `--cpu --nproc 2`, exit 3 as expected: PyTorch refuses SyncBatchNorm on the CPU, so only the BatchNorm side ran |
| fsdp-sink-fsdp2, -fsdp1 | A rank whose sink fails part way on a sharded model with `probe=` set: the probe never entered, every rank trains to the end, the failed rank alone without its end marker | exit 0 | `--cpu --nproc 2`, exit 0 each (`fsdp2` on the CPU needs PyTorch 2.7 or later) |

### Eight GPUs, one machine

```bash
# cell E0: as cell M0, with OUT=$PWD/tensorquill-out/v1-multigpu8-$(git rev-parse --short HEAD); then cd sdk, run() and T as there
```

```bash
# cell E1: the replica comparison on 3 ranks (GPUs 0 to 2), then on 8
CUDA_VISIBLE_DEVICES=0,1,2 run replica-3-files $T --nproc-per-node=3 examples/replica_check.py --out $OUT/replica-3-files
CUDA_VISIBLE_DEVICES=0,1,2 run replica-3-bits  $T --nproc-per-node=3 examples/replica_check.py --out $OUT/replica-3-bits --plant 2:2:0.weight:negzero --plant 2:4:1.weight:ulp
run replica-8-files     $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-files
run replica-8-learning  $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-learning --arm learning --steps 40
run replica-8-clean     $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-clean --no-plants
run replica-8-bits      $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-bits --plant 1:2:0.weight:negzero --plant 7:4:1.weight:ulp
run replica-8-late      $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-late --hold-rank 7 --release after-verdict
run replica-8-missing   $T --nproc-per-node=8 examples/replica_check.py --out $OUT/replica-8-missing --hold-rank 7 --release never
```

```bash
# cell E2: through a live server, started in a second shell as in cell M2b (its log to $OUT/serve-8.log)
run replica-8-server          $T --nproc-per-node=8 examples/replica_check.py --mode server --endpoint grpc://127.0.0.1:50051 --store $OUT/store --status-interval 0.5 --out $OUT/replica-8-server --steps 24 --step-seconds 0.3
run replica-8-server-learning $T --nproc-per-node=8 examples/replica_check.py --mode server --endpoint grpc://127.0.0.1:50051 --store $OUT/store --status-interval 0.5 --out $OUT/replica-8-server-learning --arm learning --steps 24 --step-seconds 0.3
```

```bash
# cell E3: FSDP on 8 ranks; Megatron at tensor-parallel 2 (data-parallel 4) and 8
run fsdp2-8 python examples/fsdp_check.py --nproc 8 --arm fsdp2 --out $OUT/fsdp2-8
run fsdp1-8 python examples/fsdp_check.py --nproc 8 --arm fsdp1 --out $OUT/fsdp1-8
run megatron-tp2-dp4 python examples/megatron_tp_check.py --nproc 8 --tp 2 --out $OUT/megatron-tp2-dp4
run megatron-tp8     python examples/megatron_tp_check.py --nproc 8 --tp 8 --out $OUT/megatron-tp8
```

```bash
# cell E4: the Flight Recorder hang with more than one rank waiting (section 5)
run fr-hang-4 python examples/flight_recorder_hang_check.py --out $OUT/fr-hang-4 --nproc 4 --skip-rank 2
```

```bash
# cell E5: section 6 (lm-resiliency) only if its second environment is ready; its own lines, unchanged
```

```bash
# cell E6: pack (from sdk/)
(cd .. && tar czf v1-multigpu8-results-$(git rev-parse --short HEAD).tgz tensorquill-out && ls -la v1-multigpu8-results-*.tgz)
```

| Name | What it proves | Expected | CPU (Dec 3, `d14380b`) |
|---|---|---|---|
| replica-3-files | The rank at fault named with three GPU ranks | exit 0: the default plants at 3 ranks are rank 2 (steps 1 and 5) and rank 1 (step 3); each planted parameter's entry by fingerprints `attributed`, `outliers` exactly that rank | exit 0, 5 s: `attributed`, outliers [2], [1], [2] |
| replica-3-bits | A bits-only change named by signatures, raising nothing | exit 0: no `replica_drift`; by signatures `attributed`, outliers [2] | exit 0, 5 s |
| replica-8-files | The same with eight | exit 0: the default plants at 8 ranks are rank 7 (steps 1 and 5) and rank 1 (step 3), named so | exit 0, 6 s: outliers [7], [1], [7] |
| replica-8-learning | How often eight training replicas' weight signatures differ (the measurement the signature-only rule waits for) | exit 0; `learning_signatures` recorded whatever it is | exit 0, 14 s |
| replica-8-clean, -bits, -late, -missing | As their two-rank lines, with rank 7 held | exit 0; `-bits`: by signatures outliers [1] at step 2 and [7] at step 4 | exit 0, 6 s each |
| replica-8-server, -server-learning | As section 3 | exit 0 | `--help` only at 8 ranks; run at 2 and 3 (cell M2b) |
| fsdp2-8, fsdp1-8 | As `fsdp2-2`, `fsdp1-2` with shards of eight | exit 0 (or 3, as there) | `--cpu --nproc 8`, exit 0, 15 s and 13 s |
| megatron-tp2-dp4, megatron-tp8 | As `megatron-tp2`: four groups of two, and one group of eight | exit 0 | `--cpu --nproc 8`, exit 0, 8 s and 7 s |
| fr-hang-4 | As section 5 | PASS; NOT PROVEN if a rank writes no dump; bounded at 150 s as `fr-hang` | `--cpu`, exit 3 as expected, 11 s (Gloo: dumps asked for by the script) |

Archive: `$OUT` whole, packed by cell E6.

```bash
# cell E7: cell M10's rank checks with three and eight ranks (three or more name the planted rank)
CUDA_VISIBLE_DEVICES=0,1,2 run activation-compare-3 python examples/activation_compare_check.py --nproc 3 --out $OUT/activation-compare-3
run activation-compare-8 python examples/activation_compare_check.py --nproc 8 --out $OUT/activation-compare-8
run syncbn-8 python examples/sync_batchnorm_check.py --nproc 8 --out $OUT/syncbn-8
run fsdp-sink-8 python examples/fsdp_sink_failure_check.py --nproc 8 --arm fsdp1 --fail-rank 5 --out $OUT/fsdp-sink-8
```

Expected as cell M10's rows, with the planted rank named at three and eight ranks. On the CPU (Dec 3, 2026): `activation_compare_check.py --cpu --nproc 3`, exit 0. Run cell E7 before cell E6, which packs.

### Needs a script first

Nothing below has a script that can run it today; no command is written for it.

- **The FSDP probe guard's other flavours on NCCL.** `fsdp_sink_failure_check.py` (cell M10) runs the failing sink on `fsdp2` and `fsdp1` ranks. Not in it: the worker's `fsdp1-inner` flavour of `sdk/tests/fsdp_probe_worker.py` (Gloo, the CPU), and `replica_probe=True` on a sharded model, which must read `unavailable` with `replica_probe.not_run` naming the sharding.
- **A run with FP8 matrix multiplies.** TensorQuill has not run on one; only a test that a `float8_e4m3fn` tensor does not stop capture. The script must train a small model whose linear layers are converted to FP8 (torchao's float8 conversion or Transformer Engine) on a GPU with FP8 support (an H100; an A100 has none) with full capture, and fail unless capture ends with its end file, no layer or parameter is named as not read without a reason, and the record's weight dtypes say what the weights are held as. NVFP4 needs a Blackwell GPU and is listed as not run.
- **A plain `nn.DataParallel` loop.** Only the `Trainer` wraps one today (cell M6). Only if cell M6's record is unclear: a loop of the toy MoE in `nn.DataParallel` on two GPUs, with the same expected record written first.
- **torchtitan.** The script must run torchtitan's own trainer on its debug model (FSDP2 on 2 GPUs; FSDP2 with tensor parallel on 8) with `tensorquill.init` placed before its `torch.compile`, beside a control run without it, and fail unless every rank records one record per optimizer step, no graph break or recompile is added over the control, the probe is off on the sharded model with the reason recorded, and `replica_params=` leaves the tensor-parallel shards out of `replica_drift`.
- **A small Megatron or Nemotron training run.** `megatron_tp_check.py` builds one `MoELayer` by hand; pipeline and expert parallelism are not in it. The script must train a tiny MoE GPT through Megatron's own training loop with expert parallelism (and a pipeline arm), `routers=` naming each layer's router, and compare TensorQuill's per-expert counts per layer, rank and step with Megatron's own count of the tokens it routed. `--moe-per-layer-logging` does not give that count: by Megatron's config (`moe_per_layer_logging`, read in a Megatron-LM clone on Dec 3, 2026) it "currently supports auxiliary loss and z loss", so the counts must be read from the router's `routing_map` or the dispatcher's tokens per expert, as `megatron_tp_check.py` reads the map for one layer.

### How the lines were checked (Dec 3, 2026, `d14380b`, this Mac)

- **Run in their CPU form**, with the same options apart from the CPU switch (`--cpu`, `--toy`, `--device cpu`, `--dry-run`, `--devices cpu,cpu`, `--backend aot_eager` or `--eager`, `--skip-overhead`), through `python -m torch.distributed.run --master-addr 127.0.0.1` with `GLOO_SOCKET_IFNAME=lo0`: every `replica-*` line at its rank count (the server lines at 2 and 3 ranks, against `python -m tensorquill serve` and a debug build of the server, on other ports), `fsdp*`, `split-*`, `megatron-tp*`, `fr-hang` and `fr-hang-4`, `dp-smoke`, `recheck-router-guard`, `recheck-compile-gate` and `gpu1-compile-gate`, `recheck-routing-entropy`, `gpu1-system`, `gpu1-dense-outlier`, the trainer DDP lines in `--toy` form (`--eager`, and `--backend aot_eager` with and without `--control`), Lightning DDP and FSDP in `--toy` form, and of the smoke lines `recheck-loader-delay`, `-wandb-toy`, `-overhead`, `-pinned-flush` and the probe coverage. Each exit status is in the tables.
- **`--help` only** (each option and choice compared with the script's help; the line needs a GPU, a download or a package this Mac lacks): `recheck-megatron`, `megatron-tp*` with real Megatron, `recheck-load-smollm2`, `recheck-load-granite`, `recheck-gate-granite`, the `trainer-ddp-*` and `lightning-*` lines on real models, the Lightning FSDP lines, the server lines at 8 ranks, and `python -m tensorquill serve`'s flags (read from its help with the binary built).
- **Run in bash with stand-ins:** the `run` wrapper (it passes `CUDA_VISIBLE_DEVICES` and `TORCH_LOGS` given before it to its command, and prints the exit status), cell M6's expected record and the `tar` line of cell M9, and cell M0's first `python -c` (on the CPU).
- **Not checked:** anything of CUDA or NCCL; `CUDA_VISIBLE_DEVICES` as a GPU sees it; `torch.cuda.nccl.version()` (it raises on this CPU build), `nvidia-smi` and `nvidia-smi topo -m`; the `pip install` and `cargo build --release` lines.

### How the lines were checked again (Dec 7, 2026, `8234dd42`, this Mac)

- **`--help` only:** every `python` line of the sheet, its options compared with the script's help by a script (25 scripts and commands; `python -m tensorquill serve`'s flags against the debug binary's own help). None is missing.
- **Run in their CPU form** (PyTorch 2.15, CPU): `recheck-compile-gate` with `--backend aot_eager --skip-overhead` (exit 0, 10 s: token entropy equal on all 24 steps, the collapse at step 16, `routers="auto"` counts every router, no graph break or recompile), `recheck-routing-entropy` with `--toy` (exit 0), `pinned-flush` with `--dry-run` (exit 0; as before it says nothing about the pinned path, which needs CUDA), and `recheck-router-guard` (88 passed with the binary built, none skipped).
- **Not run again:** every other line's CPU form (the replica, FSDP, split, Megatron, Flight Recorder, trainer and Lightning lines were last run at `d14380b`; CI runs several example scripts with `--toy` on each commit).
- **Not checked:** anything of CUDA or NCCL, as on Dec 3.

## What the report of the run carries

- For the overhead claim, two things reported separately: the median overhead (section 2's primary criterion, the median of the three paired overheads, with each round, and the ratio of arm medians alongside), and the worst whole-step delay for capture off and on (`loader-delay`'s `worst_whole_step` and its step-100 rows; the gate's slowest step per arm and round). Neither replaces the other.
- Which set each result came from: Colab on one GPU, or the reserved two- and eight-GPU runtime. A claim about NCCL or several ranks is not made from the Colab run.
- For fault injection: found, partial, missed and false reports with their counts, the verdict, and the campaign environment's exact PyTorch version.
- For the DDP `Trainer`: the wrapper's graph-break count in the control run and in the instrumented run, per rank.
- Every smoke line's exit status, apart from the scored results.

## What is ready, and what is not

- **Order:** the single-GPU set first (its smoke cells, then its scored cells on the pinned CI-green SHA); the two- and eight-GPU sets when that runtime exists.
- **Ready to execute as written:** sections 0 to 6.
- **Owed since Dec 7, 2026, and run that day at `8786e96c`:** the compile gate and the pinned-flush lines passed (section 1). **Owed from that run:** the two token-entropy lines (which now run in the main `transformers>=5.21` environment without `cell 2b`), and the 75 rounds of `overhead-routers` its pilot asked for.
- **First run on a GPU on Dec 2 and 3, 2026:** `overhead_harness.py`, `pinned_flush_check.py` and the routing-entropy case on CUDA; the second environment. **Written and never executed anywhere, so the first GPU run is also the harness's first run (section 0 smokes each):** nanochat; the real fault-injection campaign and the entry script's `environment()` on CUDA. (Lightning FSDP, the `Trainer` under DDP and NCCL's dump on timeout ran on two L40S at `ec089de`: the bug list's section 18.)
- **Owed on one GPU, with no line here:** Spike recall of `grads=N`. Flush steps of `pinned_flush=True` against the blocking flush in `overhead_harness.py`. The GPU cost of the head probe (K4) and of `system=True` and `data_wait=True` (Group C). The `lr` tensor on CUDA. Real FlashAttention (SDK-16). Linux cost of syncing local parts to disk (a server measurement, not a GPU one).
- **Not possible on one GPU:** the activation compare across ranks, SyncBatchNorm, `nn.DataParallel`, FSDP2, a model split across GPUs, Megatron under tensor parallel, anything over NCCL. The plan puts step 1's session on a two-GPU machine for these.
- **Needs the author first:** the pinned commit; the GPU; the rounds N, from the pilots; the job of section 8; which of section 7's cases need a GPU.
- Nothing from the Nov 22 sheet's list is left without a script; the owed lines above are later additions.
