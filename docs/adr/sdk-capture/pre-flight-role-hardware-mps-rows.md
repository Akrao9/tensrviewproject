# Pre-flight checks, role and hardware, and rows on MPS: what was decided on Dec 10, 2026

Status: accepted. Recorded Dec 10, 2026.

## Context

The 0.1.0 plan of Dec 10, 2026 asks for `scan()`, a pre-flight report over checks the SDK already makes, each with its class (only what is wrong in every setup is an invariant; a setting that is normal somewhere is an observation with its context), and for `role` and `hardware` in `<run_id>.run.json`, additive under protocol 8. Separately, on Dec 5, 2026 capture raised `NotImplementedError` into training on Apple MPS with PyTorch 2.6.0 when two fused Adams stepped two parts of one model.

## Decision

**Every check the SDK makes at `init` or at the first step without a step's data**, found by searching `capture*.py`, `manifest.py`, `router_registry.py`, `probe.py`, `distributed.py`, `environment.py`, `tracker.py` and `sink.py` for `raise`, `_warn(`, `_say(`, `refused`, `not_read` and `"unknown"`:

| Check (where) | Class | In `scan` |
| --- | --- | --- |
| A trainable parameter no optimizer holds (`capture_options._ownership`, read by `Session._optimizer_ownership`) | invariant | `optimizer_ownership` |
| An optimizer given holds none of the model's parameters (`_check_given_optimizers`, which raises at `init`) | observation | `optimizer_holds_model_parameters` |
| An optimizer holds tensors that are not the model's, so ownership is unknown (`_ownership`) | observation | `optimizer_holds_other_tensors` |
| FSDP1 or FSDP2 (`_sharded`), Megatron-LM's distributed optimizer (`_ddp_config_verdict`, `main_param_sharded`, `_holds_shard_view`) | observation | `sharding` |
| `init` after `torch.compile` (`_plan_session` raises on `_orig_mod`) | observation | `init_before_compile` |
| Parameters on `meta` (`_buffers_device`, `_record_weights`, `_grad_unread`) | observation | `parameters_on_meta` |
| Weights on MPS read in float32, never compared exactly (`Session._exact_weights`) | observation | `weights_compared_exactly` |
| Router expert count, `top_k`, `scoring`, module name (`_check_router`, `_plan_session`); `routers="auto"` refusals (`router_registry.resolve`, `_auto_refusal`) | observation | `router_readable` (found), the rest not_checked |
| Token entropy refused from the `Router` alone (`_entropy_refusal`) | observation | `router_token_entropy` |
| The numerical settings (`manifest.numerical_settings_block`) and what they promise (`evidence_replica._settings_said`'s `bitwise_expected`) | observation | `numerical_settings` |
| A router's output: ids, map, logits, probabilities, device, `top_k` above the count (`_router_hook`, first forward) | observation | not_checked: needs a forward |
| An optimizer holding parameters that replaced the model's (`_replaced_parameters`, first step of a foreign optimizer) | observation | no: needs the session's parameters at `init` |
| Probe off on a sharded model, probe head (`find_head`), `replica_group` ranks (`group_ranks`), `replica_probe` needs | observation | no: depend on options `scan` does not take |
| Arguments' types and ranges (`every`, `grads`, `ends_step`, `compress`, `min_free_bytes`, `project`, `run_id`, `role`) | argument checks, raise at `init` | no |
| Records file fallback, disk reserve, pinned-flush backend, unknown `TENSORQUILL_*` variables, tracker run IDs | the machine and the environment, not the model | no |

**Statuses.** What cannot be told before a step reads `not_checked` with the reason, never `ok`: ownership with no optimizer given, or with an optimizer that holds other tensors, and every router whose output is judged at its first forward. A router or option that is refused reads `found`. The numerical settings read `found` when they do not promise bit-identical replicas, the replica judge's own rule; no new judgement is made.

**One rule, two callers.** `Session._optimizer_ownership`, `_note_shards` and `_ddp_verdict` call the functions `_ownership`, `_holds_shard_view` and `_ddp_config_verdict` in `capture_options.py`, with the same texts, so `scan` (`preflight.py`) reads the same rule and does not import `capture.py`. The golden files did not change.

**Role.** Taken from the argument only: an environment variable would need a line in `environment.KNOWN`, which this change leaves as it is. A manifest without `role` or `hardware` was written before them; `manifest.role_of` returns None and `manifest.hardware_of` `{"recorded": False}`, never `"trainer"` or no accelerator.

**Hardware.** Read once in `init`, which runs eagerly (`torch.compiler.disable`), on the host. At PyTorch v2.6.0 and v2.15.0 `torch.cuda.is_available()` calls `cudaGetDeviceCount` (which runs `cuInit`), `device_count()` falls back to it when NVML cannot answer, and `get_device_properties()` runs `_lazy_init()`; `collect_env.py` at both tags calls the first and the last, and Accelerate's `commands/env.py` (at 0aca80e5) calls `torch.cuda.is_available()`, `get_device_name()` and `sysctl` in a subprocess. Once CUDA is initialised, `device_count()` is cached and `getDeviceProperties` (`aten/src/ATen/cuda/CUDAContext.cpp` at both tags) calls `cudaGetDeviceProperties` once a device and keeps the result on the host, a query that waits on no stream. So CUDA is read only when `torch.cuda.is_initialized()`, and only for a model on CUDA; MPS only for a model on MPS (`torch.backends.mps.get_name` exists at v2.15.0, not v2.6.0); the rest is `os.cpu_count()` and `platform.system()`, `release()`, `machine()`, which read `os.uname()` on POSIX. Nothing starts a thread or a process, so the read is safe before a fork.

**Rows on MPS.** `native_functions.yaml` at v2.6.0 dispatches `index_copy.out` to CPU and CUDA only; v2.15.0 adds `index_copy_out_mps`; `_index_put_impl_` has an MPS kernel at both. A session whose device is MPS (`Session._rows_by_put`, decided once at `init`) writes partial rows with `index_put_` (`capture._copy_rows`); CPU and CUDA keep `index_copy_`, the operation the GPU check ran. On MPS under PyTorch 2.6.0 all four switched sites (`_read_grads`, `_merge_read`, `_record_weights`, `_read_updates`) were run, Dec 10, 2026, on an Apple M1 Pro. The replica observation's ring is on the CPU for an MPS session, so its two `index_copy_` calls stay. The Dec 5 raise into training had been closed on Dec 6 (6e7b2d77, the optimizer hooks' guard); `session.step()` (and `record_step()` through it) and the scaler's update still raised the capture's own errors, and now stop capture with one warning as the hooks do; `record_step()` still takes its step back and lets out an error of its own (a test holds that).

## Consequences

`scan` adds no check: a check added to `init` later is added to `scan` by hand. CI has no MPS: the MPS tests run on a Mac only. The ranks above 0 write no `role` or `hardware`: their rank settings file is unchanged.

## Where

- sdk/src/tensorquill/preflight.py
- sdk/src/tensorquill/capture_options.py
- sdk/src/tensorquill/capture.py
- sdk/src/tensorquill/manifest.py
