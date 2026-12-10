# On a sharded model the probe is off, and sharding is detected from types already loaded, without a collective or an import

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Under FSDP1 or FSDP2 a forward is a collective: each sharded unit gathers its parameters from every rank. A rank that skipped the probe's forward (a stopped session) or left it part-way (a probe that raised) leaves its peers' collectives to meet its next training ones: on two Gloo ranks one process aborted and the other waited.

## Decision

The author's decision of Nov 24, 2026: on a sharded model (`_sharded` returns non-None) `probe_fn` is set to None and `probe_off` holds the reason, said once; it is not an error and the rest is captured. `_sharded` reads `sys.modules.get("torch.distributed.fsdp")` and does not import it: if FSDP was never imported nothing in the model can be FSDP's. It also checks `_is_fsdp_managed_module` on every module, for a model inside a wrapper that is not part of `model`: Lightning's FSDP strategy with no wrap policy wraps the LightningModule, and its callback passes the LightningModule to `init`.

## Consequences

A probe configured on a sharded model gives no probe data. A model sharded after `init` is not seen (stated in `_sharded`'s docstring). sdk/tests/fsdp_probe_worker.py:50 holds the Lightning case.

## Where

- sdk/src/tensorquill/capture_options.py
