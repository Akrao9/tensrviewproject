# TensorQuill capture SDK

The Python package of TensorQuill, a debugger for PyTorch training runs. It records what happens inside a PyTorch model during training, cheaply enough to leave on, and in a way that survives `torch.compile`. Its detectors say what went wrong, where and from which step, and say for each kind of incident whether it was checked at all. Its readers show the result: the command line, a read-only MCP server for a coding agent, run comparison and a Rerun export. `python -m tensorquill serve` starts the ingest server ([server/README.md](../server/README.md)) with the detectors beside it.

> [!WARNING]
> **In development.** 0.1.0 is being prepared and is not on PyPI. Interfaces, file formats and the protocol between the SDK and the server can still change without notice.

- [Run TensorQuill on your own job](RUN_ON_YOUR_JOB.md): adding it to a training job, framework by framework, and reading what it found.
- [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md): the page to give a coding agent that reads TensorQuill evidence.
- [VERIFICATION.md](VERIFICATION.md): what has been run, and on what hardware.

## Install

Python 3.11 or later and PyTorch 2.6 or later. Until 0.1.0 is published, install from a clone as the [front page](../README.md#install) shows. The package requires `tensorquill-server` and `pyarrow`, so one install brings the server and what `serve` needs. Everything else is an extra:

| Extra | Brings |
| --- | --- |
| `torch` | PyTorch, for capture. Without it the package installs the readers alone, and `tensorquill.init` says in one line what to install |
| `lightning` | Lightning, for its callback |
| `huggingface` | `transformers` and `accelerate`, for the `Trainer` callback and the Accelerate integration |
| `rerun` | Rerun 0.43.2, for `--rerun` (see "No telemetry") |
| `nvml` | NVML readings for `init(..., system=True)` |
| `mcp` | the MCP server |
| `dev` | pytest |

The `flight` extra still names `pyarrow` and adds nothing.

## Quick start

```python
import tensorquill

model.to(device)
session = tensorquill.init(model, routers={"blocks.3.router": 128})  # before the first compiled call
# Router load only, cheap enough to leave on. For debugging, add capture="full".
model = torch.compile(model)

for batch in loader:
    loss = model(batch).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()        # TensorQuill counts the step here

session.close()
```

Each optimizer step becomes one JSON line in `tensorquill-out/<run_id>.rank<rank>.jsonl`. On rank 0, `init` says on standard error which file it writes and the command that reads it, and `close()` prints the command that serves the UI page over its folder (`python -m tensorquill serve --records <folder> --ui`); `init(quiet=True)` or `TENSORQUILL_QUIET=1` leaves the two lines out.

When resuming, keep the same `run_id` and set `start_step` to the next optimizer step recorded in the checkpoint. If step 499 was the last completed update, pass `start_step=500`. Without it, step numbering starts again at zero and the evidence reports the steps as repeated.

Rules the capture keeps:

- Hooks are registered before the model's first compiled call (before `torch.compile(model)`, or after `Module.compile()` and before the first call, since a module compiled in place is traced at its first call) and stay on the model after `close()`, because removing a hook from a compiled module triggers a recompile. No graph breaks and no recompiles of the model's own compiled code. On blocks compiled one by one (`Module.compile` on each block) the statistics hook is a compiled function of TensorQuill's own: one entry, a second from the first forward run in evaluation mode without gradients between steps, since PyTorch compiles a function again when the gradient mode changes, and three at most, for any number of blocks. A recompile log names it there once, with the reason `grad_mode`.
- Training never waits for the writer, and capture raises nothing into the training loop. When the sink fails or the writer's bounded queue fills, capture stops with one warning and training goes on.
- Nothing adds a GPU sync to the training thread: statistics stay on the device until the flush, every `every` steps (50 by default).
- A router or module that cannot be read is refused by name with a reason and reported as not checked. It is never written as zeros.

## What is captured

There are two capture modes. `capture="routers"`, the default when `routers` are given, records only MoE router load (`moe`, `moe_stats`, `moe_top_k`) and the learning rate: this is the always-on mode. `capture="full"`, the default for models without routers, adds block activation statistics, gradient norms on every step and a weight check every 50 steps: this is the debugging mode. `layers`, `grads` and `weights` override either mode.

| Model | Always on | With `capture="full"` | With `probe=` |
| --- | --- | --- | --- |
| MoE transformer (`routers=` given) | Per-router expert load, load entropy and diversity, per step; logged scalars; step, loss and optimizer bookkeeping | Block activation statistics, gradient norms per parameter group, weight norms on a schedule | Activation histograms per block; attention logits, entropy and maps per layer |
| Dense transformer | Full capture is the default: block activation statistics, gradient norms, weight norms on a schedule; logged scalars | (the default) | The same probe pass |
| Either, on several ranks | Each rank's own file; the per-rank replica observation when `replica_group=` is given | | |

A record holds the training forwards of its step only. Evaluation statistics are not recorded: the capture hooks leave out a forward when the module they watch is in eval mode and gradients are off, and inside `with session.phase("eval"):` when either one is. Activation checkpointing recomputes forward passes during backward; the hooks skip those recomputations, so each token is counted once.

What a record can hold:

- **`layers`**: mean, standard deviation, absolute maximum and zero fraction of each watched module's output. By default the watched modules are the model's repeated blocks, such as each transformer decoder layer (the items of an outermost `ModuleList` or the values of an outermost `ModuleDict`); `layers="all"` selects every leaf module with parameters.
- **`grad_norms`** and **`grad_norm`**: the L2 norm of each parameter's gradient and their total. A gradient that cannot be read is left out on its own and named once under `grads_not_read`.
- **`weight_norms`** and **`weights_unchanged`**: each parameter's L2 norm after the optimizer step, and which parameters' norms are exactly unchanged since the previous check. Checked every 50 steps by default (`weights=N` for every N steps, `weights=False` to turn it off).
- **`lr`**: each parameter group's learning rate after the step.
- **`microbatches`**: how many microbatches (forwards and backwards) the update covered. `session.step(microbatches=n)` or `record_step(microbatches=n)` states it; otherwise it is the number of the step's `data()` notes made in phase `train` (one a microbatch; `watch_loader` makes them), so an evaluation's, a warm-up's inside `not_a_step()` and the probe's forwards are not counted. With neither there is no key, which reads unknown, never 1. A stated count that differs from the step's notes made in phase `train` is the one recorded, with those notes' count beside it as `microbatches_noted`. The evidence's `microbatches` block counts the steps by their count, says where an update covered more than one microbatch that no gradient statistic is recorded for each (`per_microbatch_gradients`), and lists both kinds of disagreement: such steps (`noted_differs`), and steps whose notes of every phase (`data.batches`: an evaluation's note goes on the next update's `data`) number other than both their count and their training notes (`batches_differ`). Of what a record holds, a layer's `mean`, `std` and `zero_frac` are the update's last microbatch's and its `abs_max` the largest over all of them; the gradient norms (of the accumulated gradients), `clip_grad_norm`, the router counts and token entropy, and `data` span the update.
- **`step_skipped`** and **`grad_scale`** with `init(..., scaler=)`: whether the loss scaler skipped this optimizer step on Inf or NaN gradients, and the loss scale used. `step_skipped` is also written when `session.step(skipped=)` is given, and a skipped step's `step_skipped_by` says who reported it: `caller`, `scaler`, `both`, or for an optimizer's own flag `optimizer`. On an update the scaler skipped it says `scaler` whatever the flag reads: GradScaler calls the optimizer's `step()` only when it found no Inf or NaN, so the flag is the previous update's, unless the optimizer sets `_step_supports_amp_scaling`, when it is stepped every time with the scaler's `found_inf` and its flag cannot tell a skip of its own from the scaler's. A step whose only verdict is an optimizer's flag, with no loss scaler's and no `skipped=` bool, says so with `step_skipped_from: "optimizer"`: no loss scaler observed it, so a run of such steps reads `loss_scale_trouble` not configured.
- **`clip_grad_norm`**: the total gradient norm before clipping, in any capture mode, when your training clips gradients with `torch.nn.utils.clip_grad_norm_`. Code that computes the norm elsewhere can call `session.record_grad_norm(norm)`; `record_grad_norm(norm, whole=True)` says the norm was already reduced across the job's ranks, and the record carries `clip_grad_norm_whole: true`, which the evidence of a sharded model calls the job's value, not the rank's slice. Under FSDP2, `clip_grad_norm_` returns the job's total, the same on every rank (a DTensor placed `Replicate`, read with PyTorch 2.11 and 2.15), so it is recorded marked so, as with `whole=True`, when its mesh holds every rank of the job; on a smaller mesh (one pipeline stage's) it is that mesh's total, recorded without the mark; a norm that is a DTensor with a `Partial` placement holds only this rank's addend and is not recorded, with the reason said once. `clip_norm=False` turns the automatic recording off.
- **`moe`**, **`moe_stats`** and **`moe_top_k`**: tokens routed to each expert, plus router entropy, diversity (`exp(H)/N`), and dead-expert count and fraction, for every router you name.
- **`update_rms`** with `init(..., updates=True)`: the RMS of Adam's or AdamW's update to each parameter. An AdamW that skips its update by a factor it decides on the device, OLMo-core's SkipStepAdamW, is read by `SkipStepAdamWReader` (`from tensorquill.readers.olmo_core import SkipStepAdamWReader`, given as `init(..., update_readers={SkipStepAdamW: SkipStepAdamWReader()})`) with the optimizer's own step count; an update it skipped has no size, and the reader hands the optimizer's skip flag to the step, so with the optimizer hooks ending the steps, or a `step()` given no `skipped=`, the record still says the optimizer skipped it (`UpdateReader.skipped`, for a reader of one's own). Each such flag covers its own optimizer's parameters: beside another optimizer that applied its update (an AdamW on other layers), in either stepping order, the step reads skipped by the optimizer with `step_skipped_part: {"skipped": 1, "of": 2}`, as for a scaler that skipped some optimizers, and keeps the other optimizer's sizes; only the skipped one's are left out. A flag given as `step(skipped=)` stays the whole step's verdict, and that step keeps no size. Tested on the CPU only, with OLMo-core 2.6.0 (`VERIFICATION.md`).
- **`scalars`**: values you pass to `session.log`.
- **`attempt`**: when the `tensorquill.init` that wrote the record started, in Unix milliseconds. A job that resumes from an earlier checkpoint under the same run ID writes some step numbers again; the attempt tells the new records from the ones they replace.
- **`schema_version`** and **`ts`**: the record format's version, and when the step ended, in Unix seconds.

Non-finite values are written as the strings `"nan"`, `"inf"` and `"-inf"`, so the file stays standard JSON.

## MoE routers

Name each router and its number of experts: `routers={"blocks.3.router": 128}`, or `Router(n_experts, top_k=...)` for a top-k router. Set `top_k` for top-k routers; the detectors need it. A router is read in one of three ways: by default the first integer tensor in its output is taken as the chosen expert indices, or else the top-`top_k` of the first floating-point tensor whose last dimension is `n_experts`; `Router(n_experts, top_k, indices=fn)` takes the indices from `fn(output)`; or name the module inside the router whose output is its logits.

- **Finding routers automatically (opt-in).** `tensorquill.init(model, routers="auto")` looks the model's class up in TensorQuill's router registry: Mixtral, OLMoE, Qwen2-MoE, Qwen3-MoE, DeepSeek-V3 and Granite-MoE, each as `XForCausalLM` or `XModel` from `transformers`. The class must match exactly; a class not in the registry finds no router and says so once.
- **A router that cannot be counted is refused, not guessed.** The session warns once, the record says why under `moe_refused`, and the evidence lists it under `not_checked`, which makes `moe_imbalance` and `starved_experts` `unavailable` and the run `degraded`.
- **When router counts are the routing.** The plain top-k is the model's routing only when the model picks the plain top-k of those same scores. It is not when the model adds a per-expert balancing bias used only for the choice, adds noise to the router logits after the hooked module, or applies a capacity limit after it. Then the counts are wrong, and a healthy model can get `moe_imbalance` with dead experts. For a bias the function can reach, pass `indices=` with a function that applies it; for noise or a capacity limit, name the module whose output holds the chosen experts.
- **A shared expert is not seen.** A shared expert takes every token without passing through the router, so the router hook has nothing to count for it.
- **A router's token entropy.** `init(..., token_entropy=True)` records, for each router whose logits it can read, the mean entropy of its routing over the step's tokens, which `routing_entropy_collapse` is judged from. It is off unless asked for, and its thresholds are first values, not calibrated.

## Logged scalars

`session.log({"train/loss": loss})` puts values on the step in progress. Call it before `optimizer.step()`, because with automatic step counting the step ends there. A one-element tensor is copied on its device and moved to the CPU with the rest of the step data, so logging a CUDA loss adds no GPU sync. Every incident in the evidence carries the logged values at its step, and the Rerun export plots them.

- **Scalar-only records.** `session.log({...}, step=N)` writes a record of its own for a value logged outside a step, such as an evaluation. No detector judges them, and none is a step. `step=N, whole=True` says the values were already reduced across ranks and are the job's, the same on every rank (`"whole": true` on the record); without it a value says nothing either way. Another thread may call it, as a trainer's bookkeeping thread does.
- **Scalars mirrored from W&B and MLflow.** A script that logs its loss to W&B or MLflow and never calls `session.log` still gets that loss on TensorQuill's records (`mirror_scalars=True` by default). Only a tracker already imported when `tensorquill.init` runs is wrapped, and TensorQuill never imports one. The tracker's own call is untouched, and a key the step already holds from `session.log` is not replaced by a mirrored value.

## Reading a run

```sh
python -m tensorquill tensorquill-out                           # the run written to last; rank 0, or --rank N
python -m tensorquill run.rank0.jsonl --watch                   # read again as the file grows
python -m tensorquill run.rank0.jsonl --rerun run.rrd           # also write a Rerun recording
python -m tensorquill runs tensorquill-out --project granite    # every run in the folder
python -m tensorquill compare baseline after-the-fix --source tensorquill-out
python -m tensorquill <store>/runs/<run_id> --rank all --watch  # every rank of a run in a server's store
python -m tensorquill tensorquill-out --rank all                 # every rank of the run written to last in a shared folder
```

The command prints the incidents and writes `<input>.evidence.json`. From Python, `tensorquill.build_evidence`, `load_records`, `incident_summary`, `export_rerun`, `list_runs` and `compare_runs` do the same work. A local file is judged in the reading process; a server's store is judged by the judge that `python -m tensorquill serve` runs, and its readers take the incidents from the server's reports. Both go through one detector engine, so they give the same evidence on the same records.

**Run state.** Every evidence file carries `run_state`; the worst reason wins, and each reason is listed with a stable `code`:

- `healthy`: every expected source is current and no incident is listed.
- `degraded`: a kind is unavailable (anything in `not_checked`).
- `unknown`: required evidence is stale or missing.
- `unhealthy`: an invariant or anomaly is listed.

**Classes.** Every incident carries a `class`:

- `invariant`: should never happen, such as `non_finite` or `replica_drift`.
- `anomaly`: judged against the run's own baseline, such as update and activation spikes, drift, collapse or attention.
- `observation`: context that claims no failure. Observations are listed and never make the run state worse.

**What was checked.** Every evidence file gives each of the 39 kinds one of three values, under `kind_checks`, so "no incidents" is never read as "nothing wrong":

| Value | Meaning | Run state |
| --- | --- | --- |
| `checked` | Records carried what the kind is judged from, and its rule ran over them. For a kind read from a file (the server's status, Flight Recorder dumps, TrainCheck's results), the file was given and read | Unchanged |
| `not_configured` | The capture was never set up to provide it: no record carries the input, or the file was not given | Unchanged |
| `unavailable` | It was asked for and could not be judged: a `not_checked` entry names the kind, or a server stores the run and its progress status is missing | `degraded` |

Each kind also says whether its rule has had enough history: `records`, `records_needed` and `enough_history`. The summary carries the count, in a line such as `3 of 39 kinds checked, 36 not configured`, with the unavailable kinds by name when there are any.

## Incident kinds

The table is the code's own (`tensorquill.evidence.INCIDENT_CLASSES`, `KIND_INPUTS`, `RECORDS_NEEDED`): each kind, its class, what a record must carry for it to be judged, and the fewest records its rule needs. A kind read from a file, or compared across ranks, has no count.

| Kind | Class | Judged from | Records needed |
| --- | --- | --- | ---: |
| `moe_imbalance` | anomaly | moe: a router's expert counts | 11 |
| `starved_experts` | anomaly | moe: a router's expert counts | 50 |
| `grad_spike` | observation | grad_norm or clip_grad_norm | 13 |
| `update_spike` | anomaly | update_rms with grad_norm or clip_grad_norm (updates=True) | 102 |
| `stalled_weights` | invariant | weights_unchanged with grad_norms (full capture) | 3 |
| `repeated_steps` | invariant | step records | 1 |
| `loss_scale_trouble` | invariant | step_skipped (scaler=) | 10 |
| `resume_lr_change` | observation | lr | 1 |
| `resume_data_mismatch` | observation | data with a batch hash (session.watch_loader; ids= for an IterableDataset) | 1 |
| `resume_incomplete` | observation | checkpoint, or grad_scale (scaler=) | 1 |
| `data_stalled` | invariant | data (session.watch_loader) | 4 |
| `epoch_order_repeated` | invariant | data with a batch hash (session.watch_loader; ids= for an IterableDataset) | 4 |
| `loss_mask_empty` | invariant | data with token and loss-mask counts (batch_stats=True) | 1 |
| `resume_config_mismatch` | observation | a checkpoint load recorded with resume_config= (its saved and current configuration) | 1 |
| `frozen_weights_changed` | invariant | frozen_weights (frozen_check=) | 2 |
| `reply_terminator_masked` | invariant | data with reply-ending counts (reply_endings=) | 1 |
| `duplicate_batches` | invariant | data (session.watch_loader) on every judged rank, at least two ranks, and the server's progress status (watchdog.json) |  |
| `activation_spike` | anomaly | layers (full capture) | 11 |
| `activation_drift` | anomaly | layers (full capture) | 110 |
| `dead_activations` | anomaly | layers (full capture) | 60 |
| `attention_collapse` | anomaly | probe with attention (probe=) | 4 |
| `attention_uniform` | anomaly | probe with attention (probe=) | 4 |
| `attention_logit_growth` | anomaly | probe with attention (probe=) | 4 |
| `non_finite` | invariant | layers, grad_norm, clip_grad_norm or grad_norms | 1 |
| `replica_drift` | invariant | replica_spread (replica_group=) | 1 |
| `memory_growth` | observation | system.cuda (system=True) | 6 |
| `memory_pressure` | observation | system.cuda (system=True) | 1 |
| `allocator_retries` | observation | system.cuda (system=True) | 1 |
| `hardware_errors` | invariant | system.nvml (system=True) | 2 |
| `gpu_throttled` | observation | system.nvml (system=True) | 1 |
| `input_starvation` | observation | data_wait with step_time (data_wait=True) | 21 |
| `memory_imbalance` | observation | system.cuda (system=True) on every judged rank, and at least two ranks |  |
| `job_stalled` | observation | the server's progress status (watchdog.json) |  |
| `rank_silent` | observation | the server's progress status (watchdog.json) |  |
| `collective_hang` | invariant | PyTorch Flight Recorder dumps (--flight-recorder) |  |
| `collective_desync` | invariant | PyTorch Flight Recorder dumps (--flight-recorder) |  |
| `traincheck_violation` | invariant | TrainCheck's results (--traincheck) |  |
| `routing_entropy_collapse` | anomaly | token_entropy (token_entropy=True on a router read from its logits) | 13 |
| `replica_activation_mismatch` | invariant | replica_probe (replica_probe=True, with probe= and replica_group=) on every judged rank, and at least two ranks |  |

The detectors' thresholds are untuned first values. `tensorquill.kind_support` says for each kind how its rule has been proven (on a GPU run, on CPU only, or not yet tried on a planted failure), and each incident of a report carries that as `proven`.

### Detector thresholds

The detectors take six options: `build_evidence`'s keyword arguments, a flag each on the command line, and one JSON object, `--thresholds`, for the judge of `serve`:

```sh
python -m tensorquill run.rank0.jsonl --overload-threshold 0.5 --starve-window 20
python -m tensorquill serve --listen 127.0.0.1:50051 --store ./store --thresholds '{"overload_threshold": 0.5, "starve_window": 20}'
```

| Key | Default | What it sets |
| --- | --- | --- |
| `overload_threshold` | `0.35` | The base assignment-share threshold for top-1 and top-2 routers |
| `drift_tolerance` | `1e-6` | The relative spread between replicas above which a parameter has drifted |
| `starve_window` | `50` | How many samples of a router the starved check sums over |
| `starve_ratio` | `0.1` | An expert is starved below this fraction of an even share of that window |
| `update_window` | `100` | How many of the last step-to-step changes of the update size, flagged ones left out, make the baseline of `update_spike` |
| `below_precision` | `"shown"` | What a stall of a weight held as a 16-bit float is: `"shown"` lists it under `kind_checks.stalled_weights.below_precision` and raises nothing, `"incident"` makes it a `stalled_weights` incident as before the option (see "Weights held as 16-bit floats") |

A key left out keeps its default. Only these six are options. Every report says what was applied, a reader of a server's report takes the thresholds the server applied, and whenever a threshold that was applied is not the default the summary says so.

## Streaming to an ingest server

The local `.jsonl` file is always written and stays the source of truth. Streaming is off unless you set an endpoint:

```python
session = tensorquill.init(model, routers=..., endpoint="grpc://127.0.0.1:50051")  # or TENSORQUILL_ENDPOINT
```

- **It does not touch the training thread.** A daemon thread reads complete lines from the file and sends them over Arrow Flight. A line the writer has not finished is never sent.
- **A server that is down, slow or full only delays the stream.** The sender keeps no backlog in memory: it sleeps (100 ms doubling to 30 s) and reads the file again from `<run_id>.rank<rank>.offset`.
- **Resending is harmless.** The server drops rows whose step is not above the last one it kept for that `(run_id, rank, attempt)`.
- **`session.close()` waits up to 5 seconds** for the server to store what is left, and otherwise prints the local path.
- **Errors in the setup raise at `init`:** an endpoint that is not `grpc://` or `grpcs://`, an unreadable `TENSORQUILL_TLS_CA` file under `grpcs://`, or `endpoint=` with a sink that has no file.
- **A run resumed from an earlier step under the same run ID** is a new attempt, kept in its own `attempt=` directory.

**Reading a folder instead of streaming.** A server can read the records folder itself, with no `endpoint=` in the training job: `tensorquill-server --records tensorquill-out/` stores what the sender would send and judges each rank's liveness from the beat file the session keeps beside its records. A folder read and a live stream cannot feed one server in this version.

### Serving a store with the detectors

The server judges nothing itself. One command serves a store with the detectors:

```sh
python -m tensorquill serve --records tensorquill-out --store ./store       # a folder of rank files
python -m tensorquill serve --listen 127.0.0.1:50051 --store ./store        # live streams (endpoint=)
```

`serve` takes `tensorquill-server`'s own flags and starts it as a child, once it reports protocol 8, with `--http-listen 127.0.0.1:50052` unless you give an address. In the command's own process the judge looks at the store every `--judge-interval` seconds (2 by default): it reads each rank's parts it has not read, judges them, and hands the server each rank's report and each run's cross-rank object. The server stays the store's only writer. Add `--ui` for the web page ([server/README.md](../server/README.md), "The page"). The binary `serve` starts is looked for in `TENSORQUILL_SERVER_BIN`, then beside the Python that is running, then on `PATH`. With a binary of another protocol `serve` stops before it starts anything, with exit status 2. A server started on its own judges nothing: each rank reads unknown, with a reason that says no judge has reported for it.

**The senders' token.** `serve` gives its server a fresh senders' token when its Flight listener is on loopback and no token is given: not when `TENSORQUILL_TOKEN` holds one, not with `--allow-unauthenticated`, and not with `--records`, which has no Flight listener. So the server refuses a stream or a heartbeat without it, on loopback too. The token is written to `$XDG_STATE_HOME/tensorquill/serve/serve-<port>.token` (`~/.local/state/tensorquill/serve/...` without `XDG_STATE_HOME`), made with mode 0600, and `serve` says where in one line; the token itself is never printed. A sender given no token, with `TENSORQUILL_TOKEN` unset, reads that file when the endpoint's host is loopback; a sender on another host needs `TENSORQUILL_TOKEN` set to it.

### What the server proves about an upload

Every record a sender sends is stored, or proven an identical replay of one stored; a record that is missing, conflicting or cannot be proven stays visible, in the store's ledger, across restarts of the server. Each acknowledgement carries `verdicts`, a count of each kind for the records it covers: `stored`, `replayed`, `conflict`, `gap`, `late`, `unproven` and `dropped` ([server/README.md](../server/README.md), "The ledger"). `sender.verdicts` counts every kind this sender was answered.

### Sending a run later

When compute nodes have no outbound network, a machine is air-gapped, or a job was preempted, the run's files in `tensorquill-out/` are complete and nothing reached the server. Send them afterwards:

```sh
TENSORQUILL_TOKEN=... python -m tensorquill send tensorquill-out --endpoint grpcs://host:port
```

It takes records files or folders of them, and `--run-id` narrows a folder to some runs. Each file goes on from the offset saved beside it by an earlier send to the same store, so the command can be run again and sends only what is still owed. Exit code 0 means every file was confirmed whole by the server or rests on its saved offset. The run's manifest (`run.json`) is not sent.

### Storing to S3 or GCS

```sh
TENSORQUILL_TOKEN=<your secret> tensorquill-server --listen 0.0.0.0:50051 --store s3://my-bucket/tensorquill
TENSORQUILL_TOKEN=<your secret> tensorquill-server --listen 0.0.0.0:50051 --store gs://my-bucket/tensorquill
```

- With a token and no TLS, as here, the token travels in cleartext. Give `--tls-cert` and `--tls-key` and use `grpcs://`; `TENSORQUILL_TLS_CA` names the sender's CA file.
- Loopback is not a boundary between the users of one machine. Without `TENSORQUILL_TOKEN`, any process on the host can write any run to a server listening on 127.0.0.1.
- Credentials come from the usual environment (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` and `AWS_REGION`, or the instance or pod role).
- A store in S3 or GCS is not judged in this version (`python -m tensorquill serve` refuses it): the server stores the run and watches its liveness, and its ranks read unknown.
- S3 ran against an emulator only; GCS has never run.

### A quiet stream and proxies

A sender with nothing to send keeps its stream alive at an interval (`TENSORQUILL_KEEPALIVE_SECONDS`, 15 s by default), so a proxy's idle timers must be above it. The sender and the heartbeat are gRPC clients and take an HTTP proxy from the environment as gRPC does, for an endpoint that is not loopback.

### An output folder that cannot be written

When `init`'s default records file in the working folder cannot be made or opened at the start of a run, `init` writes the same file under `<temporary folder>/tensorquill-out/` and says so. A temporary folder is usually removed with the job. `python -m tensorquill runs`, `compare` and `send` look in `tensorquill-out` in the working folder unless given a path, so name the folder of a run that fell back. If the fall back cannot be written either, capture stops with one warning and training goes on.

## Hangs and liveness

**A local run with no server cannot detect a hang at all.** A capture that only writes its `.jsonl` file has nothing watching it. A server watches each run for ranks that stop making progress, using only what it receives, so it works when the training process is hung: `rank_silent` and `job_stalled` are its kinds ([server/README.md](../server/README.md), "Rank states").

- **Evaluation and checkpoints are not hangs.** With `endpoint=`, a thread of its own sends the server a heartbeat every 15 seconds (`init(heartbeat_seconds=...)`) naming the rank's phase. Mark a stretch that is not training with `with session.phase("eval"):`.
- **Where a silent rank is stuck.** When a rank's work counter (steps plus `session.tick()`) has not moved for 60 seconds (`init(stack_seconds=...)`), each heartbeat also carries where the process's Python threads are. They are the threads of the rank's own process: a data-loader worker or a checkpoint writer runs in a process of its own.
- **Closed or stopped.** When `session.close()` (or the end of `with session:`) has closed the local file, it leaves `<name>.end.json` beside `<name>.jsonl`. A script that ends without `session.close()` is closed when the interpreter exits. Nothing runs on SIGKILL, on `os._exit`, or on a SIGTERM with no handler; TensorQuill installs no signal handler. A rank that torchrun stops because another rank failed gets SIGTERM, so it loses its newest step and leaves no marker. A session whose capture stopped writes no `.end.json`: it writes `<name>.stop.json` instead, so the file reads `capture_stopped`, not closed. A rank whose capture stopped is judged on its stored steps, keeps its incidents and counts as unknown from the stop on.
- **The beat file.** Every session whose sink has a records file keeps `<name>.beat.json` beside it, with or without `endpoint=`, which a server reading the folder judges liveness from.
- **When a multi-GPU job hangs**, PyTorch's Flight Recorder already knows which collective is stuck; TensorQuill reads its dumps instead of tracing collectives. Enable the dumps (`TORCH_FR_BUFFER_SIZE`, `TORCH_FR_DUMP_TEMP_FILE`, `TORCH_NCCL_ENABLE_MONITORING=1`, `TORCH_NCCL_DUMP_ON_TIMEOUT=1`) and give the folder with `--flight-recorder` (PyTorch 2.10 or later): the first stuck or mismatched collective becomes a `collective_hang` or `collective_desync` incident. The rank that reports a timeout is often a victim, not the cause. The dumps are pickles, so read only dumps your own job wrote.
- **TrainCheck** (a separate tool that checks a run against invariants inferred from a clean reference run) is read, not embedded: `--traincheck` takes its results, and its violated invariants become one `traincheck_violation` incident.

## Several ranks

Every rank writes its own file, and each rank is judged on its own. `--rank all` on a run folder in a server's store, or on a folder every rank writes to ("A job on several nodes" below), gives one evidence file for every rank, with identical incidents grouped across ranks and ranks whose report is not current listed as unknown. `nn.DataParallel` is not supported: use one process a GPU (DDP, FSDP).

- **Replica drift.** With `replica_group=`, each rank records its own observation of the compared parameters on each scheduled step (`replica_every`, 50 by default). It is not a collective: a reader that has every rank's records pairs the observations and raises `replica_drift`. It is a screening check: a parameter's float64 norm and sum miss changes that keep both. Under FSDP full shard or ZeRO stage 3 no parameter is held twice, so there is nothing to compare, and a fault every rank shares cannot be seen. For tensor parallelism, say which parameters are replicas with `replica_params=`.
- **Cross-rank activation compare.** With `probe=`, a replica group and `replica_probe=True`, each rank signs the probe's block outputs, and the judge compares them and raises `replica_activation_mismatch` where the same probe input, with parameters and buffers that hash equal, gave different outputs. Only steps where the compared ranks ran their probe on the CPU can raise; steps on a GPU are kept as evidence only. Under DDP, a model with BatchNorm running statistics cannot be compared by this check.
- **Across ranks.** `duplicate_batches` (two ranks drew the same batch) and `memory_imbalance` compare ranks, which one rank's evidence cannot.
- **Whole-parameter norms of a sharded model.** Under FSDP2 (`fully_shard`, a hybrid mesh too) a rank's gradient and weight norms are over its slice of each sharded parameter, and its total gradient norm over its slices, not the whole model's. Each rank labels its slices on the first record of an attempt (`slices`: each parameter's slice and whole element counts, the ranks whose slices make the whole, and the writer's own rank in the process group), and its evidence says its norms are slices; records whose rank is not the one their label names (a node's local rank taken as the rank) are refused by name in that start (`rank_not_global`), never combined; the detectors still judge each rank on its own slices. Combined by the root of the sum of the squares over one replica group's slices, never summed over replicas, an empty slice counting 0, are each sharded parameter's gradient norm, its weight norm where every rank of the group ran the weight check, and the group's total gradient norm (with each unsharded parameter once). The judge puts the newest step every rank of a group wrote under the status's `replica.whole_norms`; `--rank all` prints it and writes it in its evidence file, and MCP `get_all_ranks_status` gives it. Every step's values come from `tensorquill.evidence.whole_norms(run_folder)` (or `whole_series` on records you hold) and MCP `get_series` with `whole: true`. No whole value is made from fewer ranks than the label names: a rank with no records, whose capture stopped, that has not written the step yet, or from another start (slices are paired by launch, never across a restart) is named with why under the block's `not_checked`, as are a parameter some rank recorded no norm for and a total a rank wrote without its parameters' norms. FSDP1's flattened parameters, a `Partial` placement and records written before the label are not combined, with the reason. Tested on CPU only (Gloo, two FSDP2 ranks and a four-rank hybrid mesh against one process); not yet run on GPUs.

### A job on several nodes

Initialise the process group before `tensorquill.init`, whose rank is the one written (without one, the launcher's global rank is read: `RANK`, `SLURM_PROCID` in an srun step, `OMPI_COMM_WORLD_RANK` or `PMI_RANK`; `LOCAL_RANK` is a node's own count, and a rank read from it alone is warned about), and call `init` on every rank without a run ID of its own: rank 0's reaches the others through the process group's store. A rank that cannot reach the store at `init` writes under a run ID of its own, with one warning, and the readers name it and never combine it. Then either:

- **Every rank sends to one server.** Each node writes to a folder of its own and sends with `endpoint=` (or `TENSORQUILL_ENDPOINT`) to one `python -m tensorquill serve --listen ...`. `--rank all` on the store's run folder gives the whole values; a rank whose sender was down is named, and `python -m tensorquill send <its folder> --endpoint ...` sends it later.
- **Every rank writes to one folder all nodes share.** Set `TENSORQUILL_DIR` to it on every node. `python -m tensorquill <folder> --rank all` (with `--watch` to follow it), `all_ranks_evidence(folder)`, `watch(folder, rank="all")` and MCP `get_all_ranks_status` read the run written to last there, judge each rank here from its records with the default thresholds, and give the whole values the judge gives for the same records. A threshold, a watchdog status file, a TrainCheck file or Flight Recorder dumps given to that view raise `ValueError` naming them rather than be left unapplied: judge one rank with them, by its file and `--rank N`. A rank whose file cannot be read just now is unknown until the next look, two processes writing as one rank and a file holding another run's records are refused by name, and the folder's other runs are named, never read with it. Every step's whole values of that run come from `tensorquill.evidence.whole_norms(folder)` and MCP `get_series` with `whole: true`, with the same ranks kept out.

Two processes that send to one server under the same rank number are never combined. Each takes an attempt of its own (the clock in milliseconds), so the store keeps both as attempts of that rank and judges it from the one claimed last; when their records carry the slices label (a sharded model under a process group), the label names each writer's process-group rank and the whole values refuse the rank's slices by name (`rank_not_global`). Two that took the same attempt (started in one millisecond), sent one node after the other with `python -m tensorquill send`, are refused by the server: it keeps the rows sent first and answers the second with a conflict its words name (`send` exits 1), and the rank the label names that sent nothing reads `no_records`. Two such processes sending live were seen once, on one host: the store kept one's rows and counted the other's as not newer (`rows_not_newer`); what the live sender was told was not read. Without the label and with an attempt each, the two read as one rank started twice and no reader names the collision: only the server sees two senders claim one rank at once, and it does not say so in this version. Give every process its own rank.

Tested with two CPU processes started as two nodes of one process each (Gloo, one host, one clock), both ways, and OLMo-core's trainer through one folder; never on two machines.

### Ranks on several hosts

`examples/multi_host_check.py` runs the ranks on several hosts, each a Docker container with its own host name, address, disk and network stack, and the server with its judge in a container of its own. Each row seeds one condition (a host's network cut, a host killed, the server restarted, a host's clock moved hours ahead or behind) and checks the report it should give.

```sh
python sdk/examples/multi_host_check.py --list              # the rows; needs no Docker
python sdk/examples/multi_host_check.py                     # build, then every row once
```

What it cannot show: NCCL collectives and every GPU kind; capture overhead; separate kernels and clocks (the containers share the VM's kernel, its network bridge and its one real clock). Streaming has not been run from a training job to a server on another machine.

## Probe pass

`tensorquill.init(model, probe={"input_ids": fixed_batch}, probe_every=1000)` runs one fixed batch through the model every 1,000 steps and adds a probe to that step's record:

- **`histograms`**: a 64-bin histogram of each repeated block's output.
- **`attention`**: for each `scaled_dot_product_attention` call, named after the block it ran in, per head: the largest finite pre-softmax logit (`max_logit`), the mean entropy in nats (`entropy`), and `entropy_share`. A model whose attention calls another kernel records none (`attention_note`: "no scaled_dot_product_attention call seen"), unless an attention reader switches it to PyTorch's call for the probe's pass: `init(..., attention_readers=[reader])`, a `tensorquill.probe.AttentionReader` whose `modules(model)` names the modules it switches and whose `switch(module, unread)` switches one and returns the function that puts it back; the probe calls that after its pass whether the pass returned or raised. `tensorquill.readers.olmo_core.OlmoCoreAttentionReader` is one for OLMo-core ("OLMo-core"). Hugging Face models set to FlashAttention are switched to SDPA without one. With a reader that switched a module, `attention_note` says so. A module a reader could not switch, or a call it could not compute as the model's own kernel would, is named with why under `attention_not_read`, by the probe block that holds it (the key its attention would have); a reader whose `modules` raised is named under `attention_reader_failed`; a restore that raised is under `attention_restore_failed` and said in a warning. The evidence lists them under `not_checked` (`attention_not_read`: `modules`, and `readers`), a module whose restore raised from that probe on, as it may still hold what the reader put there. As for layers not read, the three attention kinds stay checked, each naming the modules not read at one probe or more under `modules_not_judged` (`coverage` `partial`); what the other probes read of such a module is still judged, and an incident on it stands. The kinds read unavailable when no module's attention was read (`coverage` `none`) and, from that probe on, when a reader could not list its modules, since which modules went unread is then not known. A reader whose `note` raised is named under `attention_note_failed` and the base's note is said; nothing went unread, so the evidence does not list it. Another thread's forward during the probe is never recorded, and OLMo-core's reader gives it the module's own backend; for a reader of one's own the switch is on the module, so such a forward goes through whatever the reader put there. The readers' switch is made after the FSDP2 units are gathered and held, and adds no collective. Tested on the CPU only.
- **`head`**: four numbers of the language-model head's logits on the probe batch.
- **`error`** instead of the above when the probe raised. The step itself is always written.

`probe` can be a tensor, a mapping of keyword inputs, or a callable `fn(model)`. It runs after the step's statistics are recorded, without the compiler, in eval mode and without gradients, so it causes no recompiles. On a model FSDP2 alone shards across more than one rank, every rank runs the probe at the same steps, the `probe_every`-th step ends of each session, since a probe one rank skipped would leave its peers' collectives waiting. Before anything else of the pass every FSDP2 unit is gathered, in the model's module order, each on its own, and held gathered while the probe's code runs, so the probe adds no collective of its own whether it returns or raises, before, inside or after the forward; the units are sharded again after it. So during the pass every rank holds the whole model's parameters unsharded: plan that memory on each rank. It has not been measured on a GPU. A unit whose gather raises is named, the other units are still gathered, and the probe's code does not run on that rank: its record says why. That unit's own gather is a collective FSDP2 may have left part-way, which nothing here can hold, so the other ranks can be left waiting on it. Under a mixed-precision policy the probe's inputs are cast to the units' `param_dtype` and its output to `output_dtype`, as in FSDP2's own forward, for a tensor, a mapping and a callable probe; on a PyTorch whose FSDP2 state cannot be held that way the probe does not run and its record says why. A rank whose capture stopped (also by `session.stop(error)`, also during the probe), or whose session was closed while the other ranks train on, still counts its steps and runs the probe at each of them, records nothing of it, and trains on: its optimizer hooks stay to count the steps, and in a loop that ends its steps by hand `session.step()` and `session.record_step()` still count them, so go on calling them after a stop or a close. A loop that stops ending its steps on one rank only, or a rank that stops stepping, is outside what can be held: the other ranks' next probe waits for it. When every rank has closed its session and the job trains on with the same model, each closed session still counts its steps and gathers the whole model at every probe step, until a new session is made on that model (its making takes them off, also when it raises) or the model is collected: a closed session holds its model weakly, so it never keeps the model alive. At `init` the ranks compare their probe options (a probe given, `probe_every`, how steps end, `start_step`, the number of FSDP2 units) through the default process group's store, with no collective, waiting at most 60 s for every rank, as the last step of `init` that can fail, so a rank whose `init` raises gives no options: when they differ, or a rank's options do not come, or a rank cannot read the store or put its own in, the probe is off on every rank and said once with the reason. A store call that fails is tried again until the wait runs out. A rank whose store fails for good after it gave its options cannot learn what the others chose: it runs the probe on its own options and says so. That is the one case where ranks could disagree (when their options differ or a rank's did not come), and no exchange through the store alone can close it. While the probe runs the heartbeat says `probe`, which the server reads as a pause. There the probe does not wait for optimizers that step after the lead, and the activation compare (`replica_probe`) is not made: each probe record says why. Tested on the CPU with Gloo only, not yet on GPUs. A model sharded any other way across ranks (FSDP1, or sharded DTensors not made by FSDP2) keeps the probe off, said once. On a model FSDP2 shards over a device mesh of one rank (`fully_shard` on a mesh of one, or a hybrid mesh of one by one) there is no peer to wait, and the probe runs, as on the same model unsharded; afterwards every FSDP2 unit is sharded again, except after a probe that raised: the root unit then keeps its gathered parameters until FSDP2 shards it again at the next backward or a `state_dict()`, as FSDP2 leaves any forward that raised, and TensorQuill says nothing of them meanwhile. A unit that could not be sharded again is named under the probe record's `reshard_failed`, beside the probe's results or its error. What decides, at `init`, with no collective and no import: the model is sharded by FSDP2 alone, since any FSDP1 part keeps the probe off; the model's own mesh reads one rank; and, where a default process group is initialised, its world size is one. So a model on a one-rank slice of a larger mesh, in a job of several ranks, runs the probe as every rank of a model sharded across ranks does, the mesh decides when the environment or the group says one rank and the mesh lists more, and a mesh of one still runs the probe after its process group was destroyed. The environment is never read, and a model sharded after `init` is not seen. FSDP1 keeps the probe off on one rank too. The probe also runs on a model whose blocks are compiled one by one (`Module.compile` on each block) and adds no compiled entry there. Both are tested on the CPU only, not yet on a GPU; FSDP2 on the CPU needs PyTorch 2.7 or later.

Three kinds are read from the probe's records: `attention_collapse` (a block's mean attention-entropy share at most half its own baseline), `attention_uniform` (the share risen to 0.98 or more, at least 0.2 above its baseline) and `attention_logit_growth` (the largest pre-softmax logit at least twice its baseline). A change must hold on two probes in a row.

## Data progress and checkpoints

Both are opt-in.

- **Data.** Iterate `session.watch_loader(loader)` instead of `loader` to record which samples each step drew (a 64-bit BLAKE2b of their indices, never the samples) and the sampler's epoch. `batch_stats=True` adds token and loss-mask counts.
- **Checkpoints.** Call `session.checkpoint(state)` with the dict you pass to `torch.save`, and `session.checkpoint(state, event="load")` with the one you resume from, before the first step. `session.checkpoint_files(folder, event=...)` does the same for a checkpoint folder. `checkpoint_files(folder, after_step=n)` places a save on the record of step `n` (for a load, `after_step=n` says the loaded checkpoint was saved after step `n`, written as `saved_after_step`) (a save another thread makes is handed to the training thread, which records it at its next step end; one that finds no record free of a save goes on the newest under `more_saves`), and a folder whose contents are not read (named by a URL, missing, unreadable, or of a layout TensorQuill does not read) is recorded with `contents` saying why; a resume from such a folder is listed under `not_checked`, never judged incomplete. `record_folder=True` also writes the folder's text on the record, a URL's without its userinfo, query and fragment, which can hold a key, a password or a signed token (`folder_removed` names what was taken out). A secret may hold any character: where a URL's last `@` is past its authority and before its query and fragment (a secret holding `/`, or a path holding `@`), everything up to that `@` is taken out and named `userinfo_or_path`; where it is in the query or the fragment (a secret holding `?` or `#`, or a signed query holding `@`), the scheme alone is kept (`unsplit`). Any text holding `://` once its tabs and line breaks are left out is read as a URL, from its first character that is no space or control character; a scheme no URL parser takes (in quotes, or after a byte-order mark) leaves it no authority, so an `@` past the `://` takes out everything before it (`userinfo_or_path`).
- **Resume configuration.** Pass `resume_config=tensorquill.training_config(optimizer, scheduler, model, ...)` at the save and at the load, and a resume that runs with other settings than the checkpoint was saved with is reported.

What is reported:

- `data_stalled`: steps advance without new data.
- `epoch_order_repeated`: an epoch in the previous epoch's order (`set_epoch` not called).
- `duplicate_batches`: two ranks drew the same batch.
- `loss_mask_empty`: judged from the token and loss-mask counts (`batch_stats=True`).
- `reply_terminator_masked`: judged from the reply-ending counts (`reply_endings=`).
- `resume_data_mismatch`: a resume repeated or skipped data.
- `resume_incomplete`: a resume did not restore a component (optimizer state, scheduler, scaler, RNG), or a trainable tensor is not in the checkpoint.
- `resume_config_mismatch`: the saved and the current configuration differ.

`python examples/data_checkpoint_check.py` shows all of it on CPU. Limits: names are compared, not values, so a checkpoint from a wrong source with the right shapes is a complete load; a save made just after a flush is recorded with the next step and is lost if the process ends first; wrapping the loader before handing it to Lightning or the `Trainer` is untested.

## Frozen parameters

A parameter that should stay frozen (a pretrained backbone under a LoRA adapter, an embedding table kept fixed) can still change.

```python
session = tensorquill.init(model, frozen_check=True)              # every parameter with requires_grad=False at init
session = tensorquill.init(model, frozen_check=["model.layers.*"]) # only names that match (fnmatch); one string works too
```

At each weight check the check reads `frozen_samples` (64 by default) fixed positions of each watched tensor and its norm, and raises `frozen_weights_changed` (an invariant) when they changed. A change is proven only at the sampled positions; elsewhere it is seen only when it moves the norm. It never keeps a copy of a tensor. `tensorquill.scan(model, optimizers, frozen_check=True)` lists what would be watched before a run.

## GPU memory, NVML and data wait

`tensorquill.init(model, system=True)` records, at each flush, the CUDA allocator's counters and, with the `nvml` extra, NVML's readings. `data_wait=True` records `data_wait` and `step_time` per step: the host time spent fetching batches.

- `memory_growth`: allocated memory rose at six readings in a row, by at least 5% and 64 MiB.
- `memory_pressure`: reserved memory at 95% or more of the device total.
- `allocator_retries`: allocator retries or caught OOMs.
- `hardware_errors`: uncorrectable ECC or Xid events, as evidence about the node.
- `gpu_throttled`: thermal or power-brake throttling.
- `input_starvation`: over 20 steps, the median share of step time spent waiting for data is 0.3 or more, or has risen 0.2 above the first window's.
- `memory_imbalance`, in `--rank all` only: one rank's peak allocated memory is 1.25× the median and 1 GiB above it.

Limits: only the session's device is read; throttling between flushes is missed; only PyTorch's `DataLoader` iterator and `time_data` are timed.

## Projects, run names and comparing runs

```python
session = tensorquill.init(model, project="granite", name="baseline", config={"lr": 1e-5})
```

The run ID is still the identity: every file and every folder in a server's store is named by it. The name is a label and may repeat. `project` comes from the argument, then `TENSORQUILL_PROJECT`, then W&B's project or `MLFLOW_EXPERIMENT_NAME`, then `uncategorized`. Rank 0 writes the run manifest, `<run_id>.run.json`, beside its `.jsonl` file at `init`. A run ID holds at most 171 bytes of UTF-8.

- **`runs <folder or store>`** lists one row a run, by project: name, run ID, run state, how many ranks, last step, incidents by class, the first incident and how many kinds were checked.
- **`compare A B [C ...]`** takes each run by ID or name at `--source` (default `tensorquill-out`), or as a path, and says what differs in the setup, what was checked in one run and not in another, the incidents with each run's first step, and, for two paired runs, where the two part.

## Compact evidence and the trigger

**Compact evidence.** For an MoE run the per-step `samples` are nearly the whole evidence file. `--compact` writes the file an agent reads, `<input>.evidence.compact.json`, with the samples around each incident only (`--compact-window`, 5 recorded steps by default).

**The trigger.** With `--watch`, `--on-incident COMMAND` starts a command and `--webhook URL` posts JSON, once for each new incident. Nothing is started or sent without one of the two.

```sh
python -m tensorquill run.jsonl --watch --compact --on-incident 'my-agent "Explain the $TENSORQUILL_INCIDENT_KIND incident in $TENSORQUILL_EVIDENCE"'
python -m tensorquill store/runs/r --rank all --watch --webhook https://example.com/hooks/tensorquill
```

- By default invariants fire, and a stall that has reached `critical`. `--fire-anomalies` adds the anomalies, and `--fire-kind KIND` adds one kind by name.
- The command is one string run by the shell. It gets the incident as JSON on standard input and `TENSORQUILL_EVIDENCE`, `TENSORQUILL_RUN_ID` and `TENSORQUILL_INCIDENT_ID` among its variables. It is started and not waited for.
- Failures are printed and never stop the watcher; a failed command or post is tried again on later looks, 4 tries in all.
- Only a watcher of a server's store can fire for a hang. Two watchers must not share one evidence path.

## For a coding agent: a read-only MCP server

`python -m tensorquill.mcp_server PATH` (installed, also `tensorquill-mcp PATH`; it needs the `mcp` extra) serves one run's evidence to a coding agent over MCP (stdio). `PATH` is a records file, an evidence file or a run folder in a store. It has six tools, and all six only read:

| Tool | Gives |
| --- | --- |
| `list_incidents` | The incidents with their kind, class, first step and what they name, plus the run state and what was not checked |
| `get_incident` | One incident in full |
| `get_series` | One layer's, parameter's, router's or logged scalar's values, or a step's token and loss-mask counts (kind `data`), over a step range |
| `get_all_ranks_status` | For a run folder: which ranks are judged, unknown, clean or showing incidents |
| `list_runs` | The runs kept beside this one, by project: name, run ID, run state, rank count, last step, incidents by class, first incident |
| `compare_runs` | Two or more of those runs by ID or name, every rank of each: what differs in the setup, in what was checked, and in the incidents |

It follows a live run: the path is read again at every call. No answer is longer than 50,000 bytes, errors included. Two reply lines can be longer, both made so by the client's own request: one that carries a request id of thousands of bytes, and the error for an unknown method with a name that long. A long series is thinned to 200 points with the stride reported. For a run folder it runs no detector: the incidents come from the server's own reports. On a cluster that refuses inbound HTTP the client can start the server on the head node through SSH, as [RUN_ON_YOUR_JOB.md](RUN_ON_YOUR_JOB.md) shows. The page to give the agent is [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md). No live agent has used it yet.

## Overhead

Router-only capture is the default for MoE models, and full capture is an opt-in debugging mode. On Granite under Inductor, router-only capture measured +1.53% of a step on an A100 (83 paired rounds, a 95% interval of +1.29% to +1.87%; Dec 3, 2026) and +0.54% on an RTX PRO 6000 (three paired rounds), where full capture with defaults cost +4.15%; [VERIFICATION.md](VERIFICATION.md) has the later measurements on other models. A small model makes the fixed per-step cost look large, so measure at sizes close to the real job: [`examples/overhead_harness.py`](examples/overhead_harness.py) measures TensorQuill's added step time against capture off, and `examples/gpu_check.py` fails on any graph break, recompile or CUDA-graph skip.

## OLMo-core

Add the callback to the trainer once it is built, not to its config (a callback in the config enters the config OLMo-core saves with the run):

```python
from tensorquill.integrations.olmo_core import TensorQuillCallback

trainer = config.trainer.build(train_module, data_loader)
trainer.add_callback("tensorquill", TensorQuillCallback(run_id="my-run"))  # keyword arguments go to tensorquill.init
trainer.fit()
```

OLMo-core is not an extra: install `ai2-olmo-core` as the training job does. `tensorquill.integrations.olmo_core` is the only module that imports it. Read and tested against OLMo-core 2.6.0 with PyTorch 2.11, on the CPU only; nothing of it has run on a GPU.

What it carries now, each through a call a plain PyTorch loop makes the same way:

- Capture starts in `pre_train`, after any checkpoint is loaded and before the first forward, at a priority above every OLMo-core callback's. A resumed attempt continues OLMo-core's numbering and records nothing for the restore.
- How many microbatches each update covered (`microbatches`), worked out in `pre_step` from the batch's shape and the train module's `rank_microbatch_size` as OLMo-core splits it, an uneven last microbatch included.
- The dry-run batch OLMo-core runs before training is left out of the first update's record: `pre_train` opens `session.not_a_step()` and the first `pre_epoch` ends it. The hooks still run in it, so on a compiled model they are traced in that first call.
- The metrics OLMo-core records for that dry-run batch (`train/masked labels (%)` in 2.6.0), on step 0 or on the step a resumed attempt loaded, are not forwarded, whatever the names, nor is a value recorded on that step under one of those names before or after the dry run; every other value of that step is, a save's or load's duration and an evaluation at start-up among them. Each name is read as OLMo-core's `Trainer.record_metric` takes it (first or `name=`, the namespace fourth or `namespace=`), whatever stands in that method's place; a value whose name is given otherwise cannot be told apart and is forwarded, said once.
- One record per optimizer update (`auto_step=False`), numbered with OLMo-core's `global_step` (from 1), with every parameter group's learning rate.
- Each parameter's gradient norm before clipping (read in `pre_optim_step`), and the total norm OLMo-core clipped with as `clip_grad_norm`, for any optimizer, checkpoint steps included. Without `max_grad_norm` there is no total.
- SkipStepAdamW's skip flag, or any optimizer's tensor `step_skipped`, on each update's record (`session.step(skipped=...)`): an update it skipped reads `step_skipped_by: "optimizer"`. A `step_skipped` tensor that is not 0-d is not given; the step is told why instead (`skip_flag_not_read`), so each update reads skipped with that reason and the evidence lists it as not checked, and capture goes on.
- With `TensorQuillCallback(updates=True)`, each update's size per parameter (`update_rms`), read by an optimizer step post-hook after the step and before OLMo-core clears the gradients; SkipStepAdamW through `SkipStepAdamWReader`, registered for it unless `update_readers` gives a reader of its own, so an update it skipped has no size. SkipStepLion is named as not read.
- On a model FSDP2 shards across ranks (tested on two CPU ranks over Gloo), each rank's own norms are its slices and the ranks' records combine into the whole values ("Several ranks"). The total OLMo-core clipped with is reduced across ranks, so each rank records the job's value, marked so (`record_grad_norm(..., whole=True)`, `clip_grad_norm_whole`). SkipStepAdamW decides from the loss reduced across ranks, and every rank records its skip on the same update.
- No host read of a tensor in the callback. The calls that can flush run inside OLMo-core's `cuda_sync_debug_mode(0)`, since OLMo-core turns CUDA's sync-debug warnings on after its first metrics.
- The trainer's metrics, each a scalar row on the step OLMo-core recorded it at (`session.log(values, step=n)`), never a step: what OLMo-core hands its callbacks' `log_metrics` every `metrics_collect_interval` updates, at a checkpoint save and at the end, the losses, evaluators' values and other callbacks' metrics alike, also from OLMo-core's bookkeeping thread. A metric OLMo-core reduced across ranks is marked the job's value (`whole=True`, `"whole": true` on the row): one it recorded with a reduce type, and those OLMo-core 2.6.0 reduces before it records them with none, its total norm (`optim/total grad norm`), the loss under a skip-step optimizer (`train/CE loss`), the perplexity worked out from it (`train/PPL`), the skip flag (`optim/step skipped`) and the values its own `EvaluatorCallback` records for each evaluator. Any other row is unmarked, which says nothing of where its value came from: a callback's own metric, the evaluation time, the learning rates. `TensorQuillCallback(metrics=["train/CE loss", "eval/"])` narrows them to exact names and prefixes ending with `/`, and `metrics=False` forwards none. OLMo-core's own tokens per second and MFU (`throughput/device/TPS`, `throughput/device/MFU` and their `(actual avg)`) are left out, so that the throughput and MFU on TensorQuill's records are computed from its own records, not taken from the trainer. A value `log` refuses is left out alone, said once by name.
- System readings are on (`system=True`) unless `system=False` is given, and the tracker mirror is off (`mirror_scalars=False`), so a value OLMo-core also gives W&B is recorded once, on OLMo-core's step. Every other keyword argument is `init`'s, passed on unchanged: one `init` does not take raises `TypeError`, and `auto_step=True` or `mirror_scalars=True` is refused.
- While one of OLMo-core's evaluators runs (its `EvaluatorCallback`: at start-up with `eval_on_startup`, every `eval_interval` updates, at the finish with `eval_on_finish`), the session is in the `eval` phase (`session.phase("eval")`, back to the phase it interrupted after it, also when the evaluator raises), and each evaluation batch ticks it (`session.tick()`). The beat file and the server's status say the rank is evaluating, the evaluation is not in the next update's `step_time` with `data_wait=True`, and a long one that keeps ticking is not read as stuck. An evaluation another callback runs is not marked: put `with trainer.callbacks["tensorquill"].session.phase("eval"):` around it and call `session.tick()` once a batch.
- Each checkpoint OLMo-core saves or loads is on the record (`session.checkpoint_files(folder, event=..., after_step=n, record_folder=True)`): a save on the record of the step in its folder's name (`step<n>`), also an asynchronous one that completes later on another thread, while that step's record is in memory, else on a later one; a load on the first step after it, with the step in its folder's name as `saved_after_step`, also one OLMo-core made before capture started. The folder is written as the text OLMo-core gave, local or remote, so a user's or a bucket's name in it is on the record; a URL's userinfo, query and fragment are taken out, and `folder_removed` names them (`userinfo_or_path` where a secret cannot be told from a path holding `@`, `unsplit` with the scheme alone kept where the `@` is in a query or a fragment). TensorQuill reads nothing in an OLMo-core folder: no component is claimed, `contents` says why (`layout`, `remote`, `missing`, `unreadable`), nothing in it is opened or fetched, and a resume from it is listed under `not_checked` (`resume_state`), not judged. A record's `save` is one save; a save still waiting for a record free of one when the newest is written (by `flush()` or `close()`) is on the newest too, under `more_saves`, with its own `after_step`, and the readers judge a resume from it as from any save. A save from either thread still waiting at `close()` with no step in memory (none since the last `flush()`, or none at all) is left out, said once.
- The probe's attention on blocks that call FlashAttention 2, 3 or 4 or Transformer Engine through OLMo-core, with `TensorQuillCallback(probe=..., attention_readers=[OlmoCoreAttentionReader()])` (`from tensorquill.readers.olmo_core import OlmoCoreAttentionReader`; not added by the callback, so without it the probe records as before). For the probe's pass each attention module whose `backend` is one of OLMo-core's FlashAttention 2, 3 or 4 or Transformer Engine backends, each of which OLMo-core 2.6.0 calls causal, has it replaced by a PyTorch backend calling `scaled_dot_product_attention` with the same heads, scale and window, grouped query heads repeated, and document lengths (`cu_doc_lens` with `max_doc_len`) as a mask keeping each query to its own document, and gets its very backend object back after the pass. A KV cache, `local_k_slice`, document lengths given apart for queries and keys, or documents that do not start at each row of the batch or do not cover it, are computed by the module's own backend and the module is named under `attention_not_read`; a backend of another class, a window other than `(left, 0)` or none (the only ones OLMo-core's attention builds), context parallelism on, or a dropout above 0 (which OLMo-core's FlashAttention 2 backend applies also in eval mode) is not switched and is named there too, and the attention kinds stay checked, naming it under `modules_not_judged`. Held on the CPU against a backend of the tests' own, of FlashAttention 2's class, that computes what the flash backends compute without calling `scaled_dot_product_attention` (OLMo-core builds only PyTorch's backend without CUDA): the switched module's output equals it within 1e-5, also with a softmax scale of the module's own, and training after a probe is bit for bit that of a run without one. Not yet run against FlashAttention on a GPU.
- A clean fit writes the end file; a fit that raises closes the session with the exception. An error of the callback's own stops capture with one warning (`session.stop(error)`) and never reaches training; the callback still ends each update on the stopped session, so on a model sharded across ranks that rank runs the probe at the same steps as the others. One callback per trainer records.

Run on a GPU on Dec 18, 2026 (one H200 and two L40S, PyTorch 2.11.0, OLMo-core 2.6.0; [VERIFICATION.md](VERIFICATION.md) has each row): the callback on a 275M-parameter model of BF16 parameters on a hybrid mesh of one by one, uncompiled and with blocks compiled one by one, and on two FSDP2 ranks with SkipStepAdamW's update sizes and skip decision. Not run on a GPU: the attention reader against a FlashAttention or Transformer Engine backend, a job on two nodes, and whether that model's training is bit for bit unchanged, which its own runs do not repeat.

Not read yet: what an OLMo-core checkpoint holds (the state at a save, the folder's files and `config.json`, the scheduler's expected rate, RNG fingerprints), and how long evaluations and saves take.

## Things to know

- **One records file per writer, locked on POSIX only.** `init` holds an advisory `flock` on `<run_id>.rank<N>.jsonl` while its session is open, and a second process writing the same run ID and rank at once writes `<run_id>.rank<N>.<pid>.jsonl` beside it, with a warning. Where Python has no `fcntl` (Windows) the file is written unlocked and nothing is said, so two such processes there append to one file.
- **Capture off.** `tensorquill.init(model, enabled=False)`, or `TENSORQUILL_DISABLED=1`, returns a `tensorquill.DisabledSession`. With `capture=` not given, `TENSORQUILL_CAPTURE=routers` or `full` chooses the mode. `init` warns once about a `TENSORQUILL_*` environment variable that no part of TensorQuill reads.
- **A records file in the gzip form.** `init(compress="gzip")`, or `TENSORQUILL_COMPRESS=gzip` when `compress=` is not given, writes `<run_id>.rank<N>.jsonl.gz` in place of `<run_id>.rank<N>.jsonl`. A rank's file keeps its form: a session that finds its rank's file already in the folder appends to it in the form it has.
- **What can wait or raise in training.** Once `init` has returned, TensorQuill's own monitoring issues no collective, waits for no other rank and raises nothing into the training loop. The two explicit calls `tensorquill.distributed.replica_spread(params, group)` and `session.record_replica_spread(group)` are collectives.
- **The writer queue is bounded** at about 400 steps. Training never waits for the writer: when the queue fills, capture stops with one warning. Nothing is deleted for you.
- **The free-space reserve.** Capture also stops this way when the filesystem that holds the records file has less free space than `init(min_free_bytes=...)`, 1 GiB by default, so that the records file does not take the room the job needs.
- **A restarted job can carry an earlier start's launch.** Restart keys under a torchrun launch with several agents (nodes) are not supported in v1: there a restarted rank can take the earlier start's run ID and launch.
- **Mixed precision.** Pass the run's scaler: `init(..., scaler=scaler)`. `torch.amp.GradScaler` skips `optimizer.step()` when gradients overflow, so the optimizer hooks alone would miss those steps.
- **Manual steps.** With `auto_step=False` (Megatron-LM, DeepSpeed ZeRO stage 1 or 2), call `session.step()` once at each optimizer-update boundary; `session.step(skipped=True)` records an update that was due and skipped. An optimizer that decides on the device whether to apply its update (OLMo-core's SkipStepAdamW) gives its flag as a 0-d tensor, `session.step(skipped=optimizer.step_skipped)`: 1 skipped, 0 applied, read at the flush and never on the training thread; a flag that is neither is never read as applied, and the evidence names those steps under `not_checked`, where `grad_spike` and `update_spike` read `unavailable`. A flag that cannot be given as a 0-d tensor (one a parameter group, say) is told instead, `session.step(skip_flag_not_read="why")`: the update reads the same way, with that sentence as `step_skipped_not_read`. A one-time warning says so when 10 optimizer steps run and none is on the model's parameters.
- **A warm-up that is no step.** A forward and backward before training that is not a step (a warm-up or a dry-run batch, often the model's first compiled call, where the hooks must be traced) goes inside `with session.not_a_step():` (or `marker = session.not_a_step()` ... `marker.end()`). Nothing of it reaches a record: no layer statistic, router count or entropy, `data()` note, gradient or total norm read with `record_grads` or `record_grad_norm`, update size or spread. At its end the step in progress holds again what it held at its start, so a marker between two microbatches keeps the first, and a total recorded inside it leaves the step's own total and its `whole=True` mark as they were. The step count does not move. While it is open the heartbeat says phase `not_a_step`, so the server reads the rank as starting or paused, not stuck, and the data wait and step time leave it out. `log()` without `step=` and `checkpoint()` are kept. A step that ends while it is still open ends it first with one warning, and nothing that ran inside it is on that step's record, the gradients a backward inside it left included; what `record_step` is given (its norm, loss and scalars) is. `close()` ends it without a word. Clear the warm-up's gradients before the first step, as for any batch not trained on.
- **Your own code around TensorQuill.** Wrap the calls you make to TensorQuill as you see fit; when that code raises, `session.stop(error)` stops capture for the rest of the session with one warning naming the error, as a failing sink does: training goes on, and the file reads `capture_stopped`, not closed. In a loop that ends its steps by hand, go on calling `session.step()` (or `session.record_step()`) after the stop: on a model sharded across ranks the stopped rank still runs the probe at those steps with the others.
- **Clipping.** Gradient norms are read just before `optimizer.step()`, which is after clipping. The spike detector therefore uses the pre-clipping `clip_grad_norm` for the whole run whenever the run clips.
- **Gradient accumulation.** A hook runs on every forward pass; router counts add all of a step's microbatches. Give the count at the step call (`microbatches=`) or note each microbatch with `data()` so the record says how many the update covered (`microbatches`). The accumulated gradient is the unit: the gradient is read once an update, after its last microbatch, and no statistic of one microbatch's gradient is recorded, which the evidence's `microbatches` block says where an update covered more than one (`per_microbatch_gradients`: `available` false and the reason). Between microbatches the gradient is not always there to read: on FSDP2 it holds the running sum, and on a mesh that delays its all-reduce to the last microbatch (OLMo-core's HSDP, also on one GPU) it holds nothing until then (seen on one H200 and on two L40S on Dec 18, 2026, PyTorch 2.11.0, OLMo-core 2.6.0).
- **Several optimizers on one model** count as one step per training iteration: the first optimizer that ever steps leads and its steps end TensorQuill steps. `tensorquill.init(..., ends_step=optimizer)` names another.
- **`non_finite` and overflowed statistics.** `non_finite` fires only when a value of the tensor itself is NaN or infinite; a statistic that overflowed while summing finite values is never one. A `mean` or `std` that reads `inf` or `nan` beside a finite `abs_max` large enough to overflow the sum is named in a `not_checked` entry `layer_overflow`, not raised, and the run reads `degraded`.
- **Under `torch.compile`, a tensor subclass is not read.** A router's output or a watched block's output whose type is neither `torch.Tensor` nor `nn.Parameter` is refused in compiled code, by name.
- **Register your own forward hooks before `tensorquill.init`.**
- **A fault that goes away under full capture is not gone.** Instrumentation changes timing and load.

## What is not built or not verified

[VERIFICATION.md](VERIFICATION.md) lists what has been run and on what. Not built, or not verified:

- **PyTorch only.** JAX, TensorFlow and other frameworks are not supported.
- **Reinforcement learning is untested.** No RL loop has been run with TensorQuill.
- **Scale.** The multi-GPU checks ran on two and on four GPUs on one node. More than four GPUs and several nodes have not run, nor has Apple MPS beyond the logged scalars.
- **Streaming, not verified:** GCS stores, more than two ranks from real training processes at once, a remote server and a GPU job.
- **Detectors on the server's Parquet.** The reader takes a local path, so parts in S3 or GCS cannot be read yet.
- **The agent loop has not met an agent.** The MCP server has been driven by a scripted client only, and the trigger by a local script and a local HTTP server.
- **Replay** of a flagged batch is not built.
- **Detector thresholds are untuned.**
- **The pinned flush is off by default.** `init(pinned_flush=True)` moves each block of steps off a CUDA device without the training thread waiting for it, and the records are the same as without it.
- **CUDA graphs on Granite.** `mode="reduce-overhead"` is verified only on the toy model.

## Develop

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.14.1' -e './sdk[dev,rerun]'
cd sdk
../.venv/bin/python -m pytest
../.venv/bin/python examples/toy_moe.py --rerun
```

That environment skips the Lightning, Hugging Face, Accelerate and streaming tests. Before committing a change to an integration or to streaming, run the tests with the extras installed and the server built, as CI does. The ingest server needs a Rust toolchain:

```sh
cargo test --manifest-path server/Cargo.toml
```

On a CUDA machine, run the GPU check. It fails on any graph break, recompile or CUDA-graph skip, and then reports the time per step with and without capture:

```sh
python examples/gpu_check.py --dim 1024 --blocks 8 --batch 4096
```

## License

TensorQuill is licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Unless you explicitly state otherwise, any contribution you intentionally submit for inclusion in TensorQuill, as defined in the Apache-2.0 license, is dual licensed as above, without any additional terms or conditions.

## No telemetry

The SDK sends no usage statistics, update checks or crash reports. Its only network traffic is the opt-in Arrow Flight sender, which is off unless you set `endpoint=` or `TENSORQUILL_ENDPOINT`, and which connects only to that address. `tensorquill-server` listens on the address you give it and writes to the store you configure.

TensorQuill itself sends nothing, with or without the `rerun` extra: `export_rerun` and `--rerun` only write an `.rrd` file. Rerun's own programs are another matter: the `rerun` command, and the native viewer it opens, send anonymous usage analytics to Rerun by default. To turn them off, run `rerun analytics disable` once, as each user and on each machine that opens a recording.
