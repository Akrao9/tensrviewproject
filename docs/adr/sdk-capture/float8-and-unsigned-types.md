# float8 tensors are read through float32 or refused; unsigned expert ids are counted through an int64 cast

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted; the unsigned ids changed the same day.

## Context

PyTorch has no argmax or topk for float8 (checked Dec 10, 2026, PyTorch 2.15.0 on CPU: NotImplementedError), and float8 has no `==` on every device and PyTorch release.

uint16, uint32 and uint64 expert ids were refused by type, because `==` with the int64 expert numbers once raised. The counting has since cast ids with `.to(torch.int64)` before it compares or adds them. On PyTorch 2.15.0 and 2.6.0 (CPU, Dec 10, 2026) that cast runs for all three dtypes, eager and under `torch.compile` (the `eager`, `aot_eager` and `inductor` backends), while `>=`, `<` and `bincount` on the unsigned tensors themselves are not implemented eagerly on the CPU (`index_add_` takes no unsigned index at all); the hook calls none of them before the cast.

## Decision

`_unusable` refuses float8 logits (one-byte floating dtypes) by type. `_stats_hook` counts zeros on the float32 copy for a one-byte dtype, which holds the same zeros.

Unsigned ids of every width are counted. A uint64 id above int64's range wraps below 0 in the cast; for a signed tensor a negative id is no assignment (`moe_unassigned`), but an unsigned tensor holds no negative id, so for one (`idx.dtype.is_signed` false, a fact of the dtype, the same in every trace) a negative id after the cast goes to the slot of ids that match no expert, and the router is refused from that block as for an id at or above `n_experts`.

## Consequences

A router whose ids are unsigned is counted where it was refused. Not checked on a GPU or on MPS.

## Where

- sdk/src/tensorquill/capture_routers.py (`_unusable`, `_router_hook`, `_count_width`)
- sdk/src/tensorquill/capture_stats.py
- sdk/tests/test_router_guard.py
