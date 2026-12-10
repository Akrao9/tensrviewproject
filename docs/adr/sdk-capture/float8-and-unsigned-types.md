# float8 tensors are read through float32 or refused; unsigned 16/32/64-bit indices are refused

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

PyTorch has no argmax or topk for float8 (checked Dec 10, 2026, PyTorch 2.15.0 on CPU: NotImplementedError), and float8 has no `==` on every device and PyTorch release.

## Decision

`_unusable` refuses float8 logits (one-byte floating dtypes) and uint16/32/64 indices by type. `_stats_hook` counts zeros on the float32 copy for a one-byte dtype, which holds the same zeros.

## Consequences

History, stale: the comments said uint16/32/64 cannot be compared (`==`) with the int64 expert numbers and raise, eager and compiled. That was the counting before lane AD3; today ids are cast with `.to(torch.int64)` before `index_add_`, and a uint16/32/64 tensor counted correctly eager and compiled (PyTorch 2.15.0, CPU, Dec 10, 2026). The refusal of unsigned types still stands as documented in sdk/README.md:41.

## Where

- sdk/src/tensorquill/capture_routers.py
- sdk/src/tensorquill/capture_stats.py
