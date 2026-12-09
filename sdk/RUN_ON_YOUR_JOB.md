# Run TensorQuill on your own training job

This guide adds TensorQuill to a training job you already run. So far TensorQuill has been tested on benchmarks with planted failures. Your job is the test that matters, and it needs one normal training run.

TensorQuill only records and reports: it does not stop your training. A call you make with a wrong argument raises at that call, before anything of it is recorded: `init` with a bad setting, or `session.step` with a `skipped=` that is not `True` or `False` (below).

## 1. Install

From a clone of this repository, in the training job's Python environment:

```bash
python -c "import tomllib" 2>/dev/null || python -m pip install tomli   # Python 3.10 only
python -m pip install -r <(python sdk/packaging/requirements.py rerun)
```

```bash
python -m pip install --no-deps -e sdk
```

The first command needs bash or zsh, for `<(...)`. Two steps are needed for now. The SDK depends on the `tensorquill-server` package, which is not on PyPI yet, so `pip install -e 'sdk[rerun]'` cannot resolve. The first command installs what the SDK needs without that package; the second installs the SDK itself.

Add extras by naming them in the first command, for example `requirements.py rerun flight lightning`:

- `rerun`: the Rerun viewer's SDK, for `--rerun` below. Rerun's `rerun` command and viewer send anonymous usage analytics unless you run `rerun analytics disable` once, as each user on each machine that opens a recording; TensorQuill sends none (see [No telemetry](README.md#no-telemetry)).
- `lightning`: PyTorch Lightning.
- `huggingface`: Transformers and Accelerate.
- `flight`: `pyarrow`, to stream to an ingest server and to run the judge beside it (`python -m tensorquill serve`).

Keep the job's own PyTorch build. TensorQuill needs PyTorch 2.6 or later, and an installed 2.6 or later meets the requirement as it is. CI runs the tests on CPU builds of PyTorch 2.6 and 2.15 for every change, and on 2.6, 2.9, 2.10, 2.14 and 2.15 every night (`.github/workflows/ci.yml`). NumPy is not required, except by the `rerun` extra.

**The detectors and the server.** The detectors are the rules that read the records and report incidents. They run in Python, and need nothing more on a local file. To stream a job to a server you need the `tensorquill-server` binary and `pyarrow`: `python -m tensorquill serve` starts the server and runs the detectors beside it (section 5). Until the package is on PyPI, build the binary from the clone (this needs a Rust toolchain) and say where it is:

```bash
cargo build --release --manifest-path server/Cargo.toml
```

```bash
export TENSORQUILL_SERVER_BIN=$PWD/server/target/release/tensorquill-server
```

Without the binary, the commands in section 5 that read a local file still work; only a server needs it.

## 2. Choose a capture mode

| Your model | Call | Cost measured on Granite |
| --- | --- | --- |
| MoE model | `tensorquill.init(model, routers="auto")` or `routers={...}`: router-only, the default | +0.02% to +0.78% on an RTX PRO 6000; +1.06% to +1.33% on an A100 at one commit and +0.41% to +0.95% at a later one |
| MoE model, while debugging | add `capture="full"` (or `TENSORQUILL_CAPTURE=full`) | +4.15% on an RTX PRO 6000 |
| Dense model | `tensorquill.init(model)`: full capture | +4.15% on Granite (RTX PRO 6000); not measured on a dense model |

Router-only records each router's expert load every step. Full capture adds per-block activation statistics, per-parameter gradient norms every step and a weight check every 50 steps. In either mode, if your job clips gradients, TensorQuill records the total gradient norm that clipping already computes. That is enough to detect gradient spikes.

**Job-script overrides.** When the matching argument is left unset, your Slurm or `torchrun` script can change mode, folder, or capture without touching model code:

- `TENSORQUILL_CAPTURE=routers` or `full` sets the capture mode.
- `TENSORQUILL_DIR=/path/to/dir` sets the records folder instead of `tensorquill-out/` under the working directory.
- `TENSORQUILL_DISABLED=1` turns capture off completely (`DisabledSession`).

**If your schedule unfreezes layers, use `capture="full"` or add `grads=True`.** In the router-only mode a parameter frozen at `init` and unfrozen later is never recorded, with no warning, also when you call `session.record_grads()` by hand: that call records only the parameters trainable at `init`. Full capture, or `routers=...` with `grads=True`, records such a parameter from the step it is unfrozen, and says so once in a warning.

## 3. Find your router modules (MoE models only)

For Mixtral, OLMoE, Qwen2-MoE, Qwen3-MoE, DeepSeek-V3, and Granite-MoE from Transformers, pass `routers="auto"`—FSDP1 (`FullyShardedDataParallel`) and FSDP2 (`fully_shard`) wrappers are unwrapped, while user subclasses, DDP, and PEFT are not. Unless you pass `routers=`, the Hugging Face callback turns `routers="auto"` on automatically for those classes (plain or FSDP1/FSDP2-wrapped), and the Lightning callback walks `named_children()` and turns `routers="auto"` on for the unique registered child module (usually `self.model`). If `routers="auto"` finds no matching router, it stays in router-only capture, records the refusal under `moe_refused`, and prints the class name and that a hand-written map is required—it never turns on full capture unasked.

For any other model family, TensorQuill needs each router's module name, its number of experts, and how many experts each token picks (`top_k`). Router outputs differ between model families, so run this once on one batch to see what each candidate returns:

```python
import torch

def show_routers(model, batch, words=("router", "gate")):
    seen = []
    def hook(name):
        def fn(module, args, output):
            items = output if isinstance(output, (tuple, list)) else (output,)
            shapes = [
                (tuple(t.shape), str(t.dtype).replace("torch.", ""))
                for t in items if isinstance(t, torch.Tensor)
            ]
            seen.append((name, type(module).__name__, shapes))
        return fn
    handles = [
        module.register_forward_hook(hook(name))
        for name, module in model.named_modules()
        if any(w in name.rsplit(".", 1)[-1].lower() for w in words)
    ]
    with torch.no_grad():
        model(batch)  # use your model's normal call, e.g. model(input_ids=batch)
    for handle in handles:
        handle.remove()
    for name, kind, shapes in seen:
        print(name, kind, shapes)
```

Then describe each router with `tensorquill.Router`:

- **The router returns the chosen expert indices** (an integer tensor, shape `[tokens, top_k]` or `[tokens]`): pass `indices=` if it is not the first integer tensor in the output. IBM Granite's `GraniteMoeTopKRouter` returns `(logits, weights, indices)`, so the benchmark uses `tensorquill.Router(32, top_k=8, indices=lambda out: out[2])`. A negative index (Megatron's -1 for no route) is not counted; their number is written as `moe_unassigned`.
- **The router returns a routing map** (a bool tensor `[tokens, n_experts]` beside a float tensor, as Megatron's `TopKRouter` does): it is counted from the map. See the Megatron section below.
- **The router returns only logits** (a float tensor whose last dimension is the number of experts): pass `top_k`, and TensorQuill takes the top-k itself, for example `tensorquill.Router(8, top_k=2)`.

Always set `top_k` for top-k routers: the overload detector needs it. Check the printed shapes rather than assuming a model family's layout.

**When the counts are not the routing.** When TensorQuill takes the top-k of the logits itself, its counts are the model's routing only if the model picks the plain top-k of those same scores. They are wrong when the model adds a per-expert balancing bias used only for the choice (DeepSeek-V3, Motif 3 and Mamoda2.5 do), adds noise to the logits after the hooked module, or applies a capacity limit after it. A healthy model then shows overloaded and dead experts. For a bias you can reach, pass an `indices=` function that applies it, such as `indices=lambda out: (out + bias).topk(top_k, dim=-1).indices`, where `bias` is the model's own bias tensor. For noise or a capacity limit, name the module whose output holds the chosen experts instead. This was checked on a CPU toy with a bias, not on a real model.

A shared expert, which takes every token without the router, is not seen.

```python
routers = {
    f"model.layers.{i}.mlp.router": tensorquill.Router(64, top_k=8)  # your names and sizes
    for i in range(num_layers)
}
```

## 4. Add TensorQuill to the training loop

### Hugging Face Trainer (and TRL)

```python
from tensorquill.huggingface import TensorQuillCallback

trainer = Trainer(model=model, args=args, train_dataset=data, callbacks=[TensorQuillCallback()])
```

Install the `huggingface` extra (section 1). For registered MoE classes (Mixtral, OLMoE, Qwen2-MoE, Qwen3-MoE, DeepSeek-V3, Granite-MoE), `TensorQuillCallback()` passes `routers="auto"` automatically unless you pass `routers=`; other classes stay in full capture unless `TENSORQUILL_CAPTURE` or `capture=` says otherwise.

### PyTorch Lightning

```python
from tensorquill.lightning import TensorQuillCallback

trainer = L.Trainer(callbacks=[TensorQuillCallback()], logger=MLFlowLogger(...))
```

### Plain PyTorch

Call `init` after `model.to(device)` and before `torch.compile`:

```python
import tensorquill

model.to(device)
session = tensorquill.init(model, routers=routers)  # before torch.compile
model = torch.compile(model)

for batch in loader:
    loss = model(batch)
    optimizer.zero_grad()
    loss.backward()
    session.log({"train/loss": loss})                        # no GPU sync
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # recorded automatically
    optimizer.step()                                         # counted automatically
session.close()
```

---

### More setups and edge cases

### Megatron-LM

Megatron's mixed-precision optimizer steps float32 copies of the weights, so TensorQuill's automatic step counting does not see it. Pass `auto_step=False` and call `session.record_step(...)` after `optimizer.step()` with the values Megatron already returns:

```python
session = tensorquill.init(model_chunk, routers=routers, auto_step=False, start_step=iteration)
...
update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
# In train_step, after Megatron has combined these over the model-parallel group:
#   update_successful = logical_and_across_model_parallel_group(update_successful, group=mp_group)
#   grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm, group=mp_group)
session.record_step(
    step=iteration, loss=loss, grad_norm=grad_norm, lr=optimizer.param_groups[0]["lr"],
    update_successful=update_successful, scalars={"megatron/update_successful": int(update_successful)},
)
```

This follows Megatron's `train_step` in `megatron/training/training.py` (at `4b11b8168`: `optimizer.step()` at line 3645, the model-parallel AND at 3676, and the learning-rate scheduler stepped only when `update_successful`, at 3691, as `skipped_iter` records). It has not been run on Megatron. The block above is run by `sdk/tests/test_example_scripts.py` with a stand-in optimizer that skips its update.

**Per-parameter gradient norms are read from `main_grad`.** Megatron's data-parallel wrapper adds each parameter's gradient into `param.main_grad` and sets `param.grad` to None after backward (`megatron/core/distributed/distributed_data_parallel.py`, lines 638-642 at `4b11b8168`). Where `.grad` is None and `main_grad` is a dense floating-point tensor of the weight's shape on its device, TensorQuill reads the gradient norm from `main_grad` as from a `.grad`, in `main_grad`'s dtype (a float32 buffer for a bfloat16 weight is read in float32); a `.grad` that is there is read first. A warning says once a session how many parameters were read from `main_grad`; the record does not say which. Call `session.step()` after `optimizer.step()`, where the block above does: `main_grad` holds the iteration's whole gradient from Megatron's gradient sync (`finalize_model_grads`, at the end of the forward-backward pass) until `zero_grad_buffer()` at the start of the next iteration (`training.py` line 3458), summed over the micro-batches and, under plain data parallelism, averaged over the data-parallel ranks. Called before the sync, for example by `session.record_grads()` inside the micro-batch loop, it would read a part. A weight read from `main_grad` whose every norm between two weight checks is exactly 0 while the weight changes is named under `grads_not_read`, saying its `main_grad` was all zero when read, as when `session.step()` comes after `zero_grad_buffer()` and every norm reads 0; `grad_spike` then reads unavailable. A weight whose gradient is truly zero and that the optimizer still moves (by weight decay, or by Adam's momentum from earlier steps: an unused weight Megatron's optimizer decays) is named the same way, a false alarm. What is still not read, or not what a gradient norm should be:

- **The distributed optimizer** (`--use-distributed-optimizer`). Its sync is a reduce-scatter that leaves only this rank's shard of the buffer reduced, the rest this rank's own gradient (`param_and_grad_buffer.py` lines 772-786), so no weight's `main_grad` norm is its gradient's. Megatron's own norm sums each rank's reduced shard over the optimizer's ranks (`get_grad_stats_parallel_group` in `distrib_optimizer.py`), a collective TensorQuill does not make. TensorQuill reads no `main_grad` where it finds that optimizer: a module of the model given to `init` (the wrapper, as the block above passes `model_chunk`) has `ddp_config.use_distributed_optimizer` True, and where a `ddp_config` is visible it alone decides (a weight marked `main_param_sharded` under a wrapper that all-reduces, as Megatron's `LayerWiseDistributedOptimizer` marks 16-bit weights, is read); with no `ddp_config` visible, a weight is marked `main_param_sharded`, as that optimizer marks each 16-bit weight (`distrib_optimizer.py` lines 620 and 965); or an optimizer seen stepping (PyTorch's optimizer hooks see the inner optimizer step under `auto_step=False` too) holds a view of part of a weight's own storage, as its float32 shards are (line 629). Every weight read from `main_grad` is then named under `grads_not_read`, a marked one saying only this rank's shard is reduced, an unmarked float32 one (since Dec 5, 2026; before, its norm was read over a buffer partly reduced and partly this rank's own, and recorded) saying `main_grad` mixes reduced gradients and this rank's own; `grad_spike` reads unavailable and the run degraded, also on a step where Megatron reduces with an all-reduce instead. A model of float32 weights only given to `init` without its wrapper (`model_chunk.module`) is found from those shards once the optimizer has first stepped, before `session.step()` reads. Checked on CPU with stand-ins of the wrapper and of the sharded optimizer (Dec 5, 2026), not on Megatron.
- **A loss scaler and clipping** (a scaler with fp16, or `--loss-scale`; clipping with `--clip-grad`). Before the step a 16-bit weight's `main_grad` is turned into the float32 copy's gradient with `.float()` (`optimizer.py` line 1380), and that gradient is unscaled (line 977) and clipped (`clip_grads.py` line 190) in place. When `main_grad` is float32, `.float()` returns the same tensor, so `main_grad` itself is unscaled and clipped, and read after `optimizer.step()` it is the gradient the update used. That is the default with bfloat16 weights, where Megatron accumulates and reduces gradients in float32 (`arguments.py` lines 1075-1088; not with `--grad-reduce-in-bf16`). When `main_grad` is 16-bit (fp16 without `--accumulate-allreduce-grads-in-fp32`, or bfloat16 with `--grad-reduce-in-bf16`), `.float()` makes a copy, and `main_grad` keeps the loss scale and is read before clipping (fp16's dynamic scaler halves and doubles that scale, which the norms show as jumps). A float32 weight's `.grad` is `main_grad` itself (`optimizer.py` lines 1393 and 1651), unscaled and clipped in place, and is read through `.grad`. In bfloat16 with no `--loss-scale` there is no scaler.
- **An unused trainable weight.** Its `main_grad` is a zero view of the buffer, so it is read as 0, where a `.grad` that is None is not read.
- **Tensor parallelism**: each rank's norms are over its own shards, as for every framework.

The total gradient norm the block above passes to `session.record_step` (via `session.record_grad_norm`) is Megatron's own, and is recorded as `clip_grad_norm`. Checked on CPU with a stand-in that does what the wrapper does (a post-accumulate hook that adds `.grad` into a view of one flat buffer and sets it to None, an optimizer that steps from `main_grad`, the buffer zeroed after the step; Dec 3, 2026), eager and under `torch.compile`, not on Megatron, which needs CUDA; the rest is from reading Megatron-LM's code at `4b11b8168`, not from a run.

A step Megatron skipped (Inf or NaN gradients under its loss scaler) is still a step in the record, numbered by the iteration it was attempted at, with `step_skipped: true`, `step_skipped_by: "caller"` and `scalars["megatron/update_successful"]` 0. The detectors read it as "Steps you count yourself, and skipped steps" below says. It is your report, not a scaler's, so it never counts toward `loss_scale_trouble`, even though Megatron's own loss scaler caused it.

With `routers=`, a `TopKRouter`'s output `(probs, routing_map)` is counted from the map, so an assignment dropped at `moe_expert_capacity_factor` is not counted, and with `pad_to_capacity` the padding is left out. With a routing map, `moe_left_out` gives the entries left out for each expert. That was run on a CPU stand-in that follows Megatron's code (Nov 19, 2026), not on Megatron.

### DeepSpeed

With ZeRO stage 1 or 2, DeepSpeed's optimizer steps flattened float32 copies of the weights, so automatic step counting sees no step on the model and records nothing. TensorQuill warns after 10 such steps. Pass `auto_step=False`, keep your own count of micro-batches to know when an update was due, and call `session.record_step(...)`:

```python
engine, optimizer, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
session = tensorquill.init(engine.module, routers=routers, auto_step=False, start_step=engine.global_steps)
accumulation, micro = engine.gradient_accumulation_steps(), 0
...
loss = engine(batch)
engine.backward(loss)
engine.step()
micro += 1
if micro % accumulation == 0:  # your own count: this micro-batch ended an update
    session.record_step(step=engine.global_steps - 1, loss=loss, grad_norm=engine.get_global_grad_norm(),
                        update_successful=engine.was_step_applied())
```

- **Why your own count.** `engine.was_step_applied()` is false at an ordinary accumulation micro-batch as well as after an overflow, so it says whether an update was skipped only at a micro-batch that ended one. And `engine.step()` advances DeepSpeed's own micro-batch counter as it finishes, so `engine.is_gradient_accumulation_boundary()` asked after it is about the next micro-batch (DeepSpeed 0.20.1's `engine.py`, read, not run). The count above fits DeepSpeed's default, where it counts micro-batches itself. With `managed_gradient_accumulation` off, every `engine.step()` is an update, and with `engine.set_gradient_accumulation_boundary()` you decide the boundary yourself: then call `session.record_step` where your own code ends an update.
- **Skipped steps.** After an overflow the step is still recorded, numbered as DeepSpeed numbers it (its `global_steps` goes up on an overflow too), and marked `step_skipped_by: "caller"`.
- **Without ZeRO (stage 0)** the default `tensorquill.init(engine.module)` counts steps and reads per-layer gradient norms. DeepSpeed clips with its own function there, so `clip_grad_norm` is not recorded.
- **Per-layer gradient norms and weight checks** are not recorded in the recipe above; `clip_grad_norm` carries DeepSpeed's global norm, which the gradient-spike detector uses.

An earlier form of this recipe, without gradient accumulation or `skipped=`, was run on CPU, one process, with DeepSpeed 0.20.1 at stages 0, 1 and 2. The recipe as written here has been run only with a stand-in engine on CPU, not with DeepSpeed. Not run: stage 3, fp16 or bf16, several ranks, a GPU.

### Hugging Face Accelerate, in your own loop

```python
from tensorquill.accelerator import watch_accelerator

session = tensorquill.init(model, scaler=accelerator.scaler)  # before accelerator.prepare if it compiles the model
watch_accelerator(session)
```

- **Clipping.** The norm `accelerator.clip_grad_norm_` returns, before clipping, is recorded as `clip_grad_norm`. Without `watch_accelerator` this depends on the Accelerate version: up to 1.15.0 it is recorded anyway, and the development version (1.16.0.dev0) clips another way and is not.
- **Loss.** The loss passed to `accelerator.backward` is logged as `train/loss` for each optimizer step, as the mean over gradient-accumulation micro-batches. `loss_name=None` turns it off; do that if two models train through Accelerate in one process, since every loss passed to `backward` counts.
- **Mixed precision.** Pass `scaler=accelerator.scaler` to `init`; it is `None` when there is no scaler, which is fine.
- **`init` refuses a model that is already compiled**, so call it before `accelerator.prepare` if Accelerate compiles the model.
- **Clipping a single tensor** (`accelerator.clip_grad_norm_(weight, max_norm)`) is not recorded. Accelerate, unlike PyTorch, iterates a bare tensor into its rows and returns 0 for it, so there is no real norm to record. Pass a list (`[weight]`) or `model.parameters()`.
- Watching stops when the session closes. It wraps two `Accelerator` methods for the whole process in the meantime.

Tested on CPU, one process, with Accelerate 1.15.0 and 1.16.0.dev0, with gradient accumulation and a learning-rate scheduler. Not run: mixed precision, several ranks, a GPU.

### Steps you count yourself, and skipped steps

Some frameworks step copies of the weights, so TensorQuill's optimizer hooks never see a step (Megatron-LM and DeepSpeed ZeRO, above). Pass `auto_step=False` to `init` and call `session.record_step(...)` (which calls `record_grad_norm`, `log`, and `step` in the right order) or call `session.step()` yourself:

- **Once per optimizer update that was due.** An accumulation micro-batch is not a step: make no call there.
- **Call `session.step()` before `optimizer.zero_grad()`.** With `auto_step=False` the gradient norms are read inside `session.step()`. A loop that clears the gradients first records no gradient norm (`grad_norms` empty, `grad_norm` null); one whose `zero_grad()` leaves some gradients (a parameter the optimizer does not hold) records those alone, and the total is over them only. Until the second weight check, nothing says so; from it on (step 99 at the defaults), a parameter whose weight changed with no gradient read at any step since the check before is named under `grads_not_read`, so `grad_spike` reads unavailable and the run degraded. A parameter unused in the forward or frozen is not named, since its weight does not change. With `auto_step=False` TensorQuill still learns which parameters an optimizer holds (since Dec 5, 2026): from PyTorch's global optimizer hooks, which fire whoever calls `optimizer.step()` and here end no step and read nothing (inside a function `torch.compile` traces they return at once, adding no frame, so an optimizer stepped only there is not learned: give it as `optimizers=`), or from `init(..., optimizers=[...])` for a stepper whose step fires no hook (one that is not a `torch.optim.Optimizer`; refused with automatic steps). When neither shows an optimizer that holds this model's parameters, a weight your own code changes with no gradient (an EMA target with `requires_grad` left on, an averaged copy, an EMA codebook, a decay by hand, a state loaded mid-run) is named as well, its reason saying that ownership is not known and that it may have been changed outside an optimizer: the gradient check could not be made for it, and the run reads degraded. Otherwise such a weight is not named when no optimizer known to hold this model's parameters holds it and those optimizers hold nothing but this model's parameters, or, with automatic steps, when only the optimizer whose step ends each step holds it, that optimizer's step is PyTorch's own and nothing can set a gradient between TensorQuill's read and the step (the optimizer's own step pre-hooks, or a global step pre-hook registered after `init`; with either, such a weight is named). An optimizer that also holds tensors outside the model (float32 master copies of 16-bit weights, another module's weights) makes it unknown who steps a weight none holds, so such a weight that changes with no gradient read is named, saying so: a session that watches only part of what its optimizer trains, beside an EMA copy inside that part, reads degraded. Call `session.step()` before clearing, or `session.record_grads()` before clearing and `session.step()` after.
- **Say whether the update happened, by keyword.** `session.step(skipped=True)` for an update that was due and not applied, `session.step(skipped=False)` for one that was applied (or `session.record_step(update_successful=...)`). Leave it out, and the record says only what a scaler given to `init` said. `skipped` takes only `True`, `False` or nothing; any other value, such as `1` or a tensor, raises `TypeError` at the call, before any of the step is recorded. On a closed session, or one whose capture has stopped, the call returns without raising.
- **What is recorded.** `step_skipped` is true when either you or the scaler given to `init` says so. `step_skipped_by` says who: `"caller"`, `"scaler"` or `"both"`. On a skip you reported for an update the scaler was seen to apply, the record also carries `scaler_applied: true`.
- **With a `GradScaler` as well, call `scaler.update()` before `session.step()`.** The scaler's verdict is taken at `scaler.update()`. If `session.step()` comes first, the scaler's outcome for that update is unknown when the step ends: your skip gets no `scaler_applied`, and the scaler's own `step_skipped` and `grad_scale` land on the next record, one step late.
- **What the detectors do with a skipped step,** whoever reported it:
  - Gradient spikes (`grad_spike`) and update-size jumps (`update_spike`) are not judged on it.
  - It cannot advance a stalled-weights streak (`stalled_weights`); a streak that exists carries across it.
  - Only a skip the scaler confirmed counts toward `loss_scale_trouble`. A skip you reported never does, even when your framework's own loss scaler caused it. A loss scale below 1 recorded on the step still raises it.
  - A gradient that is not finite on a skip you reported raises nothing by itself. It is kept in `evidence.json` under `skipped_updates`, which counts the skipped steps by who reported them and, under `non_finite_gradients`, the steps with such a gradient and what was not finite at the first of them. A layer statistic that is not finite still raises `non_finite`.
- **Captures written before `step_skipped_by` existed.** A skipped step without it was written by a scaler and is read as the scaler's. Every kind reads such a capture as before except `stalled_weights`: since a scaler's skips no longer advance a streak, a stall whose streak ran through skipped steps counts fewer steps than it did.
- **Accelerate's `optimizer_step_was_skipped`** is true when any of its optimizers skipped. With one optimizer it is the answer; with several it cannot say that every one skipped, so do not pass it as `skipped`.

### Run IDs, several optimizers, SIGTERM, and callback details

**The run ID.** Every file and every server folder is named by the run ID, so all ranks of one job must share it. Pass your tracker's run ID if TensorQuill cannot find it on its own. It looks for `run_id=`, then `MLFLOW_RUN_ID`, then the active MLflow run, then the active W&B run. Without any of those it uses the launcher's job ID (torchrun's `TORCHELASTIC_RUN_ID`, or SLURM's job and step IDs), and otherwise generates a unique `run-<UTC time>-<6 hex>` ID.

When `torch.distributed` is initialized with several ranks, rank 0 works the ID out, including a `run_id=` given on rank 0 only. Every rank then takes rank 0's ID through the process group's store, so every rank writes under the same name. A rank given another `run_id=` is warned and writes under rank 0's.

Call `init` on every rank. A rank that has not heard from rank 0 within 300 s (or the process group's timeout, if shorter) writes under an ID of its own, with a warning.

If you start several ranks with plain `torchrun` (no `--rdzv-id`, so `TORCHELASTIC_RUN_ID` is `none`) and call `init` before `init_process_group`, nothing is shared yet: each rank generates its own ID, `init` warns, and the job is written as one run per rank. Pass the same `run_id=` on every rank, or call `init` after `init_process_group`.

**Not supported in v1: a restart under a torchrun launch with several agents.** torchrun keeps one store across a restart of its workers. With one agent (`GROUP_WORLD_SIZE` 1: one node, `--standalone` or `--nnodes 1`), each restart exchanges the run ID and the launch under keys of its own, scoped by `TORCHELASTIC_RESTART_COUNT`. With several agents (`GROUP_WORLD_SIZE` above 1: more than one node in the rendezvous) that count is not trusted, since each agent counts its own restarts and a restart for a change of membership counts none, the keys are the same in every start, and a restarted rank other than 0 can take the earlier start's run ID and launch before the new rank 0 has set its own. A run ID generated afresh in each start can then differ between ranks; the same `run_id=` on every rank keeps the ID the same, and the launch can still be the earlier start's (bug list, L25).

**Plain PyTorch options and edge cases:**

- **Mixed precision with `torch.amp.GradScaler`:** pass it, `init(..., scaler=scaler)`. Steps the scaler skips on overflow are then still counted. Each record says whether the step was skipped (`step_skipped`) and which loss scale was used (`grad_scale`), and the summary reports a run of skips or a collapsing loss scale. What the detectors do with a skipped step is under "Steps you count yourself, and skipped steps" above.
- **Logging the loss and other scalars:** `session.log` takes the values your tracker logs, as numbers or one-element tensors, and attaches them to the step in progress. Call it before `optimizer.step()`; afterwards, the value lands on the next step. Log the unscaled loss, not `scaler.scale(loss)`. With gradient accumulation, log the step's mean once, since a name logged twice keeps the last value.
- **Histograms and attention:** pass `probe=` a fixed batch, for example `probe={"input_ids": fixed_batch}`, to run it through the model every 1,000 steps (`probe_every=`) for activation histograms per block and attention statistics per layer. It runs without the compiler and without gradients, so expect a pause of about one forward pass each time. On a model that does not use `scaled_dot_product_attention`, only histograms are recorded.
- **Two optimizers on one model**, such as Muon and AdamW: steps count training iterations, not optimizer steps. Nothing to change.
- **Resuming from a checkpoint:** pass `start_step=` the step you resume from, or step numbers start at 0 again. If the checkpoint is older than the last recorded step, the steps written again replace the earlier ones in the evidence. Keep the run ID as well: pass the same `run_id=`, or let the tracker or the launcher give it. A resume under another run ID is a second run with a file of its own, and the resume checks do not reach across the two.
- **Clipping groups separately.** With more than one `clip_grad_norm_` call in a step the record says so (`clip_calls`), and `update_spike` leaves out the comparisons that would need the total split by parameter, saying how many under `not_checked` (`clip_groups`). Under `torch.compile` the number of calls is not known and there is no key.
- **Several optimizers.** The first optimizer that ever steps ends each step. Since Dec 5, 2026 each optimizer's parameters have their gradient norms read at that optimizer's own step, on the gradient it steps on: a GAN's generator stepped after its critic is read at the generator's step and written on the record of the step its critic ended (before, it had no gradient norm and was named under `grads_not_read`). Under `ends_step=` or a scaler, an optimizer that steps before the step ends is read into that step. A parameter no optimizer that stepped since the lead's last step holds is read at the lead's step, as before. An optimizer that steps several times in one step (several critic steps before the generator under `ends_step=generator`) leaves its last read, as a second `session.record_grads()` in one step does, and a parameter two optimizers hold keeps the later read that found a gradient. A read made by hand with `session.record_grads()` (before clipping, for unclipped norms) stays the step's: a later optimizer's own read only fills what it did not find. If another optimizer sits before it in your loop, pass `init(..., ends_step=optimizer)` with the optimizer whose step closes the iteration; it cannot be combined with `scaler=` or `auto_step=False`. The Lightning, Hugging Face and Accelerate adapters do not pass it.
- **Several optimizers through one `GradScaler`.** A step on which the scaler skipped some and applied others is recorded as a partial step (`step_skipped_part`) and does not count toward `loss_scale_trouble`'s ten skips in a row.
- **A job stopped by SIGTERM** (a scheduler's preemption, or torchrun stopping the other ranks after one failed). TensorQuill installs no signal handler, so with the default handling no `close()` runs: the steps not yet written (those since the last flush, up to `every`, and any still in the writer's queue) are lost and the file reads not closed. To keep them, turn SIGTERM into an exception, `signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))`, and train inside `with session:` or a `try` whose `finally` calls `session.close()`: every step is written and the end marker says `raised`. Under torchrun the agent sends SIGKILL to a worker still alive 30 seconds after its SIGTERM (PyTorch 2.15), and `session.close()` waits up to 60 seconds for a writer that is behind, so a close still waiting then is cut short.
- **`from torch.nn.utils import clip_grad_norm_` at the top of your script** binds the function before `init` wraps it. Either call `torch.nn.utils.clip_grad_norm_`, or pass the returned norm yourself: `session.record_grad_norm(norm)`.

**Hugging Face Trainer callback details:**

- **Run ID.** `Trainer` starts the W&B or MLflow run on the main process only; `init` reads it there and shares it with the other ranks through the process group's store.
- **Steps** are counted from optimizer steps, like `global_step`, and start at `state.global_step`, so a resumed run continues the numbering.
- **Loss** is logged as `train/loss` for each optimizer step: the loss `Trainer` back-propagates, summed over `gradient_accumulation_steps` micro-batches, which is their mean. `loss_name=None` turns it off. The interval averages `Trainer` logs every `logging_steps`, and evaluation metrics, are not recorded.
- **Clipping.** The norm before clipping is recorded as `clip_grad_norm`, including with `max_grad_norm=0`, where `Trainer` still computes it.
- **Mixed precision.** Accelerate's `GradScaler`, when it has one, is passed in, so skipped steps are counted and marked. Not run: it needs a GPU.
- **`torch_compile=True`** works: the compiled forward is traced on its first call, after the callback has added its hooks.
- **A failed run.** `Trainer` has no event for an exception. The callback closes its session when the process ends, when `callback.close()` is called, or at the next `train()`, and writes the end marker as raised. In a process that goes on after the raise (a notebook, a caught `KeyboardInterrupt`), call `callback.close()` in a `finally:`. A rank that torchrun stops with SIGTERM because another rank failed loses its newest step and leaves no marker.
- Other keyword arguments go to `tensorquill.init`, for example `routers=` or `probe=`.

Tested on CPU, one process, with Transformers 5.23.0 and Accelerate 1.15.0, and with their development versions (5.24.0.dev0, 1.16.0.dev0), plus TRL `SFTTrainer` on CPU. An interrupted run was also run on two CPU ranks under torchrun, and `on_train_begin` was tested directly on CPU (one process) with FSDP2 (`fully_shard`, 1-rank Gloo) and an FSDP1 wrapper stand-in to verify `routers="auto"` router-only capture. Not tested: `Trainer` with FSDP, DeepSpeed, `nn.DataParallel` (several GPUs in one process), and a GPU.

**PyTorch Lightning callback details:**

- **Run ID.** It reads the run from the trainer's logger (`MLFlowLogger.run_id`, or `WandbLogger`'s run) on rank 0 and passes it to `init`, which shares it with every rank through the process group's store, so you do not pass `run_id=`. Under Lightning's XLA strategy, which starts no `torch.distributed` group, the other ranks each write under an ID of their own.
- **Steps** are counted from optimizer steps, like Lightning's `global_step`, and start at `trainer.global_step`, so a resumed fit continues the numbering.
- **Loss** is logged as `train/loss` for each optimizer step, summed over `accumulate_grad_batches` micro-batches (which Lightning has already divided, so it is their mean). Change the name with `loss_name=`, or turn it off with `loss_name=None`.
- **Mixed precision.** With `precision="16-mixed"`, the plugin's `GradScaler` is passed in, so skipped steps are counted and marked.
- **Clipping.** `Trainer(gradient_clip_val=...)` is recorded as `clip_grad_norm`.
- **`routers="auto"`.** Because a `LightningModule` is a user subclass, the callback walks `named_children()` and, when it finds a unique registered MoE child module (usually `self.model`, plain or FSDP1/FSDP2-wrapped), calls `tensorquill.init` on that child with `routers="auto"` unless you pass `routers=` (and targets that child when you pass `routers="auto"`). If zero or more than one distinct registered child is found, it leaves `pl_module` as the target without turning `routers="auto"` on.
- Other keyword arguments go to `tensorquill.init`, for example `capture="full"` or `probe=`.

Tested on CPU with Lightning 2.6.5, on one process and on two with `strategy="ddp_spawn"`. Combining it with `torch.compile` under Lightning has not been tested.

### Ray, or several processes outside one process group

Pass the same `run_id=` to every process from the driver, and give each process its own file:

```python
sink = tensorquill.JsonlSink(f"tensorquill-out/{run_id}.{role}{index}.jsonl")
session = tensorquill.init(model, run_id=run_id, sink=sink)
```

Without `sink=`, the file name uses the rank from `torch.distributed`, or from a launcher's variables when there is no process group ("Several GPUs", below). Processes that share neither are all rank 0, so with a shared folder a second one started while the first is writing writes `<run_id>.rank0.<pid>.jsonl` beside it, with a warning, and the run is listed as `several_writers`. If only one learner trains the model, running TensorQuill there alone avoids the problem.

### Several GPUs

Every rank writes its own file, `tensorquill-out/<run_id>.rank<rank>.jsonl`, and each rank above 0 writes its numerical settings beside it, `<run_id>.rank<rank>.settings.json` (rank 0's are in the run manifest, `<run_id>.run.json`). Start with rank 0 only if that is simpler. Files are written by a background thread, so training does not wait on the filesystem. With many ranks on a shared filesystem such as NFS or Lustre, you can write to node-local disk instead with `sink=tensorquill.JsonlSink(path)`.

**Ranks without `torchrun`.** With no process group initialised, a process's rank and the world size are read from its launcher's variables, the first of: `RANK` and `WORLD_SIZE` (torchrun), then `SLURM_PROCID` and `SLURM_STEP_NUM_TASKS` inside an `srun` step (`SLURM_STEP_NUM_TASKS` set; not where `OMPI_COMM_WORLD_RANK` or `PMI_RANK` names another rank), then `OMPI_COMM_WORLD_RANK` and `OMPI_COMM_WORLD_SIZE` (Open MPI), then `PMI_RANK` and `PMI_SIZE`. A process group, once there is one, decides. One plain `python` started in a SLURM allocation of several tasks, without `srun`, is one rank of a world of one. `LOCAL_RANK` alone is read as the rank, and `init` warns that it is the rank within one node when the world size is above 1 or not set.

**One file per writer.** `tensorquill.init` holds an advisory lock (`flock`) on `tensorquill-out/<run_id>.rank<N>.jsonl` until the session is closed, and never waits for it. A run started again under its run ID appends to the same file. If another process is writing the same run ID and rank at the same time, the second writes `<run_id>.rank<N>.<pid>.jsonl` beside it and warns once; at rank 0 it leaves the run manifest, `<run_id>.run.json`, as the first writer wrote it and keeps its own settings in `<run_id>.rank0.<pid>.settings.json`. `python -m tensorquill runs` then lists the run as `several_writers`, with no run state, and `compare` refuses that rank: give each process its own rank or its own `run_id=`. The run stays listed that way while the second file is there; delete it, or move it out of the folder, once it has been dealt with. On a file system that cannot lock, the file is written unlocked and `init` says so once. The lock is POSIX only: where Python has no `fcntl` (Windows) the file is written unlocked and nothing is said.

With `endpoint=` (or `TENSORQUILL_ENDPOINT`) set, such a second writer writes its `<run_id>.rank<N>.<pid>.jsonl` file as usual but streams none of it and starts no heartbeat, and `init` says so once; the first writer streams as before. There is no supported way to send that file to the server later (`tensorquill.flight.send_file` would store its rows in the first writer's run and rank as another attempt), so give each process its own rank or its own `run_id=`. Where the lock is quiet (Windows, or a file system that cannot lock) no second writer is found and both processes stream the same file, as before.

**The cross-GPU drift check** (`replica_group=`) compares the copies of each parameter that data-parallel ranks hold, which should stay equal.

- **How it runs.** Every 50 steps by default (`replica_every=`), each rank records its own observation of its parameters: a float64 norm and sum, a seeded projection that catches swapped elements, and an exact signature. It is not a collective and no rank waits for another. A reader pairs the ranks' observations by step.
- **Give every rank the same step numbers** (the same `start_step`, or the same `step=` to `session.step`). A rank whose numbers disagree leaves those steps `insufficient`, which is not a pass.
- **Tensor parallelism.** Pass `replica_params=` so only weights that are identical across the group, such as LayerNorm, are compared.
- **What it cannot see.** A fault every rank shares, such as a gradient corrupted before or during the reduction, reaches every replica alike, so the replicas stay equal. Under full sharding alone (FSDP full shard, ZeRO stage 3) no parameter is held twice, so there is nothing to compare.
- **Which rank.** Where the ranks differ on a parameter, the result's `attribution` says which ranks stand apart from a strict majority (`verdict` `attributed`, with `outliers`), or why no rank can be named (`verdict` `inconclusive`, with `why`): `two_ranks` (two ranks that differ show a divergence and cannot say which is wrong), `no_outlier` (no rank is further than the tolerance from the median) or `no_majority`. With two ranks no rank is ever named. A named rank stands apart; that does not make it the faulty one, since a fault shared by every other rank would name the healthy one.
- **A rank with no peer** is never said to agree. A group of one rank reads "one rank observed, zero peers compared".
- **The two checks you call yourself are collectives.** `tensorquill.distributed.replica_spread(params, group)` and `session.record_replica_spread(group)` gather from every rank of `group`, unlike the scheduled check. Every rank of the group must call them on the same step, and each call waits for the others as any collective does: a rank that never calls leaves the others waiting until the process group times out (by default 10 minutes on NCCL, where PyTorch then aborts the process, and 30 minutes on Gloo), and a gather that fails once issued raises into your code. Nothing else TensorQuill does on its own after `init` waits for another rank or raises into training.
- **Where it was run.** Comparing the observations was run on 2, 3 and 8 CPU ranks over Gloo, through local files and through a live server. Not on a GPU, and its cost on a GPU is not measured; `replica_projection=False` turns the projection off.

### Disk use

Each rank's records file grows by one line a step. Measured on Dec 3, 2026 on records written on GPUs in November 2026, as file size over line count; the gzip column is the same lines compressed at gzip's level 6 in members of 50 lines, as `compress="gzip"` writes them (the whole file compressed at once gave the same within 0.02 KB a step):

| Capture | Steps | Plain | gzip |
| --- | --- | --- | --- |
| SmolLM2-360M (dense), full capture with 4 probes | 400 | 39 KB a step | 11 KB a step |
| Granite 3.0 1B-A400M (MoE, 24 layers of 32 experts), full capture | 650 | 26 KB a step | 5.8 KB a step |
| Granite, routers only | 650 | 9 KB a step | 2.0 KB a step |

Worked out from those, not measured: 100,000 steps of full capture is 2.6 to 3.9 GB a rank in the plain form and 0.6 to 1.1 GB with gzip; of router-only capture on Granite, 0.9 GB and 0.2 GB. A model with more layers, experts or watched modules writes more a step, and records of another SDK version can differ in size.

- **What keeps it small.** `init(compress="gzip")`, or `TENSORQUILL_COMPRESS=gzip` in the job's environment, writes the gzip form ("A records file in the gzip form" in the README's "Things to know"). Router-only capture (`capture="routers"`, the default when `routers=` is given, section 2) writes about a third of what full capture writes on Granite.
- **Nothing is deleted for you.** There is no cleanup or retention setting, for the records folder or for a server's store: remove a finished run's files yourself. The one guard is the free-space reserve: capture stops, and training goes on, when the filesystem that holds the records file has less free space than `init(min_free_bytes=...)`, 1 GiB by default ("The free-space reserve" in the README's "Things to know").
- **A server's store can be made again.** A store fed from a records folder (`tensorquill-server --records DIR`, or `python -m tensorquill serve --records DIR --store STORE`) holds a copy: with its server stopped, it can be deleted and made again from the same folder, since the server keeps its place in each file in the store and never writes into the folder (server/README.md, "Following a records folder"). This is read from that page, not run here.
- **Not measured:** the size of the server's Parquet copy of the same steps.

## 5. After the run

`init` prints the command that reads the records file, and `close()` prints the command that serves the page over the records folder:

```bash
python -m tensorquill tensorquill-out/<run_id>.rank0.jsonl
```

```bash
python -m tensorquill serve --records tensorquill-out --ui
```

The first command prints a summary of what the detectors found and writes `<run_id>.rank0.evidence.json`. The second serves the local UI page over the folder (or whichever folder `TENSORQUILL_DIR` used).

### Optional: Rerun viewer

If you installed the `rerun` extra, you can also export a `.rrd` recording:

```bash
python -m tensorquill tensorquill-out/<run_id>.rank0.jsonl --rerun tensorquill-out/<run_id>.rrd
```

```bash
rerun tensorquill-out/<run_id>.rrd
```

The second command opens the recording in the Rerun viewer. On a cluster, copy the `.rrd` to your laptop and open it there, or run `rerun --web-viewer <file>.rrd` on the node and forward its ports over SSH (the page is served on port 9090 by default). `rerun analytics disable` does not reach the web viewer, which keeps its own analytics config in the browser with no on-or-off setting (read in Rerun 0.43.2's source, not traced on the network): to send nothing, open the file in the native viewer after running the command. To render on a Linux node without a display driver, install a software Vulkan driver (`mesa-vulkan-drivers` on Ubuntu). Neither has been tested.

**A record the readers cannot place is refused.** Every record needs a `step`, an integer of 0 or more; `rank` and `attempt`, when present, must be integers of 0 or more, and `schema_version` 0 or 1, or 2 for a scalar-only record alone, one with `"record": "scalars"` and a `seq` that is an integer of 0 or more, as `session.log(..., step=N)` writes it; a version 2 record without them, and any other version, is refused. A Boolean, a float (also `1.0`), text or `null` is not an integer. Such a record refuses the whole file: the command prints one line, `tensorquill: error: attempt is 1.0 at <file>, line 4: tensorquill reads an integer of 0 or more`, exits with status 2 and writes no evidence. Nothing of the file is judged. `session.step(step=...)`, `session.log(..., step=...)` and `init`'s `start_step` refuse a step below 0 or past 2**63 - 1 at the call, before anything is written.

What the summary can report:

- **MoE collapse or overload** at a step and layer, with the experts involved. Read "When the counts are not the routing" (section 3) before calling it a fault.
- **Starved experts**: experts that got almost no tokens over 50 steps. A pretrained model can arrive with some; on Granite, 20 came that way.
- **Gradient spikes**: a step at 5 times the recent median, and in full capture the parameter where it started; also, in full capture, one parameter that stays at 5 times its own median for 3 steps in a row while the total does not move.
- **Learning rate after a resume** (`resume_lr_change`): at the first step of a resumed attempt, the learning rate differs from the earlier attempt's. An observation, not a verdict: restarts that change the schedule on purpose look the same. Resumes that cannot be compared are listed under `not_checked` in `evidence.json`; `weight_trends` there gives numbers only for each parameter kind's norm change.
- **A resume that did not restore a component** (`resume_incomplete`), when you record checkpoints with `session.checkpoint(state)`. For the model's state, `not_identified` ("model state could not be identified") means the rule that looks for the model's entry in the checkpoint found none. That is not the same as `missing`: the entry may be there under a name the rule does not know. Pass the entry you load the model from as `session.checkpoint(state, event="load", model_state=state["model"])` and nothing is inferred. A trainable tensor the checkpoint does not hold is then named in the finding `missing_tensors`, and one both hold with another shape in `shape_differs`; the evidence's `checkpoint_tensors` says `compared` when the tensors were matched and `unavailable`, with why, when they could not be. **A checkpoint loaded inside one attempt is judged where the records show it.** A rollback, an EMA swap or a restore of the best weights in the same process, recorded with `event="load"`, is judged on what its checkpoint holds (since Dec 5, 2026): a missing tensor is a `resume_incomplete` incident at the load's step, the evidence's `checkpoint_tensors` has its entry, and each optimizer in the checkpoint is checked against the live one that loaded it. Record the save you roll back to with `session.checkpoint(state, event="save")`: only then is the load placed with everything compared there, the learning rate, the loss scale, the data and the scheduler's `last_epoch` against the save's. A Lightning checkpoint's or a Hugging Face `Trainer` folder's `global_step` also places the load, but with no save beside it the scheduler is listed under `not_checked`; a `global_step` in a dict of your own places nothing. Otherwise these are listed under `not_checked` and the run reads `degraded`, as a check that could not be made. Where two loads are recorded before one step, only the second is kept. Load a copy each time (`copy.deepcopy(state)`) of a checkpoint you keep in memory: the optimizer keeps and updates the tensors it is given, and a second load of the same dict is named `changed_since_loaded`.
- **Weights not updating** (full capture): parameters with gradients whose float64 norm did not change (a warning, not proof the weights are equal; the incident says whether an optimizer holds them, or that it cannot tell, as under DeepSpeed ZeRO). Skipped steps do not count toward it. In pure-bf16 training without float32 master weights, RMSNorm weights near 1.0 show up here because their updates round away.
- **Activation spikes, drift or dead outputs** (full capture): a block whose largest value or spread jumps or drifts far from its own history, or whose outputs turn to zero.
- **Repeated steps, NaN or Inf, cross-GPU drift.** A drift incident names, for each parameter, the ranks that stand apart, or why none can be named (section 4, "Several GPUs").
- **Router indices that are not experts:** a negative index is no assignment and is counted in `moe_unassigned`; an index at or above the number of experts refuses that router, with the reason, and nothing is raised. With a routing map, `moe_left_out` gives the entries left out per expert. A 0 there means the check ran and found none; a missing field means it did not run, or the record is older.
- **Gradients that could not be read** (one on `meta`, for example) are named on the record under `grads_not_read` and in a `not_checked` entry, and the run reads `degraded`. Gradient spikes are then `unavailable`, since the total leaves those parameters out (a spike in the total as read is still reported). Weights not updating is still checked for the parameters that were read and names the others under `parameters_not_judged`. NaN or Inf is still checked on everything that was read.
- **MoE routers recorded with no tokens on every step** were not read: a `not_checked` entry `moe_routing` names them. With no router read, MoE collapse and starved experts are `unavailable` and the run reads `degraded`; with some read, they are judged on those.
- **Capture stopped:** if TensorQuill's own writing fails or falls behind, it stops capturing, warns once and lets training go on. The file keeps what was written before the stop; after a failed write, the steps still waiting to be written are lost too, and the warning says so. With `endpoint=` the server then shows the rank as `capture_stopped`, not as hung and not as finished, and the run is never called healthy: nothing was judged after the stop.

Each incident also lists what you logged with `session.log` at its step, next to the median of the previous 50 values, so you can see whether the loss moved.

**"No incidents" is not "nothing wrong".** It covers only the kinds that were checked with enough history. The summary's line "N of 35 kinds checked" says how many were, and names those still warming up. A kind that was not configured (a router-only capture has no weight checks, a run without `scaler=` no loss-scale check) or is unavailable was not looked at.

### Reading a run from a server's store

If you streamed to `tensorquill-server`, point the same command at the run's directory in the store: `python -m tensorquill <store>/runs/<run_id>`. Add `--rank <n>` for a rank other than 0, or `--rank all` for every rank (below). Without `--watch` it reads that rank's stored parts and runs the detectors here, as on a local file. From Python, `build_evidence(<run directory>, rank=n)` does the same with the Python detectors; with several ranks in the directory it raises unless you give a rank, because the detectors read one rank's steps.

- **Starting the server.** On the node the ranks can reach, with a secret of your own in `TENSORQUILL_TOKEN`, the ingest token, which every rank sets to the same value so that its sender presents it (the server refuses to listen beyond loopback without it, unless given `--allow-unauthenticated`):

  ```bash
  TENSORQUILL_TOKEN=<your secret> python -m tensorquill serve --listen 0.0.0.0:50051 --store <store>
  ```

  On one machine, `python -m tensorquill serve --listen 127.0.0.1:50051 --store <store>` needs no token. `TENSORQUILL_JUDGE_TOKEN` is another token, which `serve` makes afresh for its own judge and gives only to the server it starts: never set it yourself.
- **What the server writes.** Started with `python -m tensorquill serve`, the server writes `rank=<rank>/incidents.json` as the run goes, from the report of the judge that `serve` runs beside it, for the 27 incident kinds read from a rank's steps. A server started on its own stores the run and writes no report: each rank reads unknown, and the command judges the parts here. It puts `job_stalled` and `rank_silent` into the run's `watchdog.json` as `incidents`. The command also reads Flight Recorder dumps and TrainCheck results (below), which never reach the server.
- **Stalls.** `job_stalled` or `rank_silent` in `watchdog.json` means ranks stopped sending steps, whatever the cause: a hang, a long checkpoint or evaluation pause, or a killed job. Raise the server's `--silent-seconds` above your longest pause.
- **A rank that reads `reconnecting`.** Its connection dropped less than `--silent-seconds` ago (300 by default): the process was killed or crashed, or the network failed. It is the state of the connection, not a clean bill. A rank that was healthy when it dropped has no severity and is in no incident for that time, and the run reads `active`; after it the rank reads `lost` and the stall is labelled `lost_connection`. A rank that was already silent or unresponsive when it dropped keeps its `warning` or `critical` and stays in the run's `rank_silent` or `job_stalled` while it reconnects, with `stopped_as` in its entry: a hung process that is killed does not make the stall disappear.
- **Rows the server did not store.** The server counts rows it dropped (a null run, rank, step or attempt, or a schema version it does not support) and whole batches it refused (a key column missing or of another type), apart from each other. They appear only on paths that read the server's status: `--rank all` (in its `watchdog` block), `python -m tensorquill runs` and `compare` on a store, the MCP tools, and one rank's evidence built from the server's report under `--watch`. A local `.jsonl` file has neither count.

**Watching while the job trains.** Add `--watch` to keep the command running: it looks every 2 seconds and replaces the evidence file when something changed.

- On a local file the watcher keeps what it has judged and judges only the records appended since the last look. A change it cannot judge forward (late rows of an attempt a later one replaced, a rewritten or truncated file, a part replaced or removed) judges every record again, and so does a change of the thresholds the watcher reads, at once.
- The SDK and `tensorquill-server` must be built from the same version (protocol 8). With a binary of another protocol, `python -m tensorquill serve` stops before it starts anything, with exit status 2 and one line that names both numbers. A binary you built with `cargo build` must be built again after you upgrade the SDK.
- The detectors run in Python only; there is no option to choose an engine.
- On a server's store it takes the incidents from the server's own report and reads no part, as long as that report covers everything stored. The last line of the summary says so ("current through step N"), or says why the detectors ran here instead: no report, a report that stopped at an earlier step, or other thresholds. `--recompute` always runs the detectors here, for the one rank.
- "No incidents detected" followed by that "current" line means the judge found nothing in what is stored, among the kinds it checked. Followed by "The server has stopped" or "status was last written N s ago", it also means nobody is watching for stalls.

**All ranks at once.** With several ranks, `--watch` follows one (rank 0 unless you pass `--rank <n>`). To see all of them, point it at the run's directory with `--rank all`: `python -m tensorquill <store>/runs/<run_id> --rank all --watch`.

- It reads every rank's `incidents.json` and the run's `watchdog.json`, and keeps one evidence file for the whole run, `<run_id>.all-ranks.evidence.json`. That file has a shape of its own (`"view": "all_ranks"`), not the per-rank `evidence.json`.
- The summary says what is common to all ranks ("ranks 0-63"), what only some ranks show (it names them), and which ranks have no incidents. Incidents with the same kind, step and names are one group; a group keeps one rank's numbers and says whether the others' differ.
- A rank is unknown, with the reason, when its report is behind the stored steps, stale, missing, unreadable or from other thresholds, or its folder holds nothing yet. An unknown rank is never listed as a rank with no incidents. The summary also says when the server has stopped or its status is old. After a restart, ranks that have not reconnected still show their last report, which stays current for what is stored.
- The stalled-job and silent-rank findings are shown once for the run.
- A look reads two small files for each rank and no part: 34 ms for 64 ranks of 10,000 steps on an 8-core laptop. So it never runs the detectors here. `--recompute` and `--rerun` are refused with `--rank all` (use `--rank <n>` for those), a threshold option such as `--top-k` must be the one the server applied, and without `--watch` it makes one look and exits. To judge an unknown rank yourself from its stored parts, run the command with `--rank <n>`.

**Restarts.** A job that restarts is a new attempt of the same run when it keeps its `run_id`. The newest attempt owns each rank, by when the server first heard from it and not by its number, so a process of the earlier attempt that is still alive cannot take the rank back; its late rows are stored and counted.

**Evaluation and checkpoints are not hangs.** With `endpoint=`, mark your evaluation and checkpoint code: `with session.phase("eval"): ...` (the Lightning and Hugging Face callbacks do it for you). The server then measures how long those pauses last, and `watchdog.json` and the summary recommend a `--silent-seconds` above them. The thresholds (silence 300 s, critical 900 s) are uncalibrated starting values.

**Where a silent rank was.** When a rank is reported silent, the summary also says where it was: "Last stack: rank 3: main thread in `all_reduce` (distributed_c10d.py:2940), called from `train_step` (train.py:88), unchanged for 240 s". Once a rank has gone 60 seconds with no step and no `session.tick()`, its heartbeat thread sends the file, line and function names of its Python threads (no source text and no values; `init(stack_seconds=None)` turns it off). This needs nothing set up before the job starts. It shows the Python line that made a call, not what happens inside C or CUDA. A main thread that hangs while holding the interpreter lock stops the heartbeat thread too: that rank reads as `unresponsive` and has no stack.

**A rank that went silent after its capture had stopped.** Such a rank still raises `rank_silent` or `job_stalled` if its heartbeats later stop. The incident then carries `capture_stopped` (the reason, such as `sink_error`, and how long ago) and `capture_last_step`, the last step this attempt of the rank stored, or null when it stored none. TensorQuill cannot tell from that rank whether training itself stalled, and the incident says so.

### A coding agent on a cluster, through SSH

If the cluster lets you in by SSH but refuses inbound HTTP, a coding agent on your own machine can still read a run. Its MCP client starts the read-only MCP server on the head node through SSH, and the protocol goes over SSH's standard input and output, as it goes over a local server's:

```bash
ssh <head> /path/to/env/bin/python -m tensorquill.mcp_server <store>/runs/<run_id>
```

The agent's MCP configuration takes the same entry as for the local server ([AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md), "Setup"), with `ssh` as the command:

```json
{"mcpServers": {"tensorquill": {"command": "ssh", "args": ["-T", "-o", "BatchMode=yes", "<head>", "/path/to/env/bin/python", "-m", "tensorquill.mcp_server", "<store>/runs/<run_id>"]}}}
```

The run folder can also be a `.jsonl` capture or an `evidence.json` on the head node, as for the local server.

- **Your shell's start-up files must print nothing on standard output.** SSH runs the command through your login shell on the head node, and whatever that shell's start-up files (`.bashrc` and the like) print on standard output reaches the client ahead of the server's first reply. The client reads that output as protocol messages, one a line. A line of text first is not a message. Text with no newline is joined to the reply to `initialize`, so that reply cannot be read at all. Either way the client reports output it cannot parse or fails to start the server; how each client words it has not been checked. To check, run `ssh <head> true | wc -c`: it must print `0`. Send any `echo` in those files to standard error (`echo ... >&2`). Text on standard error is harmless: SSH passes it to the client's standard error.
- **The run must be on a disk the head node can read.** The server reads `PATH` as a local path. No reader of `s3://` or `gs://` is in `mcp_server.py`, `runs.py`, `evidence.py` or `compare.py`: `s3://bucket/runs/<run_id>` is read as the local folder `s3:/bucket/runs/<run_id>`, which does not exist, and the tools say so. A store the ingest server keeps in S3 or GCS must be copied or mounted onto the head node first. The server reads the path again at every call, so on a disk the job is still writing it follows the run. It has not been run on a network file system.
- **The head node's Python needs the package.** Install the SDK there as in section 1, with the `mcp` extra, which the server runs on (without it the command prints one line and exits with code 2), and with the `flight` extra (`pyarrow`) for `get_series` on a store's run folder, the one tool that opens its Parquet parts. SSH runs the command in a shell that is not interactive, so an environment your interactive shell activates (conda, a module) may not be active: name the interpreter by its full path, as above.
- **SSH must not ask anything.** The client cannot type a password or accept a host key. Use a key your SSH agent holds, and connect once by hand first so that the head node's host key is known. `BatchMode=yes` makes SSH fail at once instead of waiting for an answer nobody gives. SSH joins the words after `<head>` into one command line for the remote shell, so a path with a space or a shell character needs quotes inside its string as well (`"'<store>/my runs/<run_id>'"`).
- **What was tested, and what was not.** `tests/test_mcp_over_ssh_pipe.py` starts the server as SSH gives it to a client, on one machine: the command handed to `sh -c`, standard input and output as pipes, no terminal, the run folder as an argument. All six tools answer on a store the real ingest server wrote, the server ends when the client closes its input, and both kinds of start-up text behave as described above. The recipe has not been run on a real cluster. `ssh` itself was not run, and no MCP client was used but the test's own.

### Other tools' results

If you also run TrainCheck, add `--traincheck <violations_summary.json>` (or the results directory `traincheck-check` wrote): its violated invariants appear as one `traincheck_violation` incident, with TrainCheck's own step numbers.

If a multi-GPU job hangs, enable PyTorch's Flight Recorder dumps (`TORCH_FR_BUFFER_SIZE`, `TORCH_FR_DUMP_TEMP_FILE`, `TORCH_NCCL_ENABLE_MONITORING=1`, `TORCH_NCCL_DUMP_ON_TIMEOUT=1`; see the SDK README) and add `--flight-recorder <dump dir>` to the command. `collective_hang` names the ranks that never entered the stuck collective, or says every rank did and it did not complete (a network, NCCL or GPU problem); `collective_desync` says ranks issued different collectives. The dumps are pickles: read only dumps your own job wrote.

The thresholds are first guesses from one model, so treat a report as something to check, not a verdict.

## 6. What to send back

- The `.jsonl` file (or files) and the `.evidence.json`.
- Your job's own log around anything TensorQuill reported, and the tracker run.
- Training time per step with and without TensorQuill, if you can run both.
- In the [failure list](../TensorQuill%20failure%20list.md), fill in "Your own failures": what went wrong in this or earlier runs, how you noticed, how long it took, and whether TensorQuill would have caught it sooner.
