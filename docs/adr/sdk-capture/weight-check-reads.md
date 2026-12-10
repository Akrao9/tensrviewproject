# How a weight check reads weights: one read, no made-up norm, and "unchanged" only where both norms were read exactly and are finite

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A weight check records each parameter's norm after the optimizer step on steps that record gradient norms, and whether it is exactly what it was at the previous record. A weight that never changes means something else in bf16 or fp16, where a small update rounds away, than in float32.

## Decision

One read of the weights, no copy. A complex parameter is read as its real pairs (`torch.view_as_real`, a view), whose norm is |z|'s, as `_read_updates` reads Adam's moments and `distributed.py` its fingerprints. Nothing raises into training and no norm is made up: a parameter with no values (on `meta`) or whose norm raised gets NaN and "not known"; one read only in float32 where float64 was wanted (MPS beside buffers elsewhere) gets its norm and "not known"; one with no elements (an empty local shard under FSDP) gets norm 0 and "not known", so it is never named unchanged. Per-dtype counts of trainable parameters are kept (a complex one under its own dtype). The unchanged flag is "not known" where this check or the one before did not read a parameter exactly, or where either norm is not finite (an infinite norm equal to an infinite one compares nothing); it is 1 only where norms were compared (contract 2; `weights` in `init` says what the flag asserts). On the device, over one number per parameter.

## Consequences

Unchanged is never claimed without an exact, finite comparison.

## Where

- sdk/src/tensorquill/capture.py
