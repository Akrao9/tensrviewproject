# One forward's expert assignments are counted with index_add_ into int32, then widened into the int64 counts

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

bincount makes the output shape depend on the data. Before lane AD3 every id was compared with every expert, a bool matrix of assignments by experts (16,384 tokens at top-8 over 256 experts: 33.5 million entries a forward). On a GPU Inductor lowers an accumulating index write itself except into int64 or bool, where it calls PyTorch's `index_put_` (a sort of the indices and a bounds check per router).

## Decision

Each assignment adds one at its slot with `index_add_`, so the output shape is fixed and what is made is in proportion to the assignments and the counts' width. Integer adds, so the counts are exact in any order, and PyTorch takes a deterministic path for `index_add_` on CUDA when deterministic algorithms are on. One forward is counted into int32 and widened into the int64 `counts` after; a forward of 2**31 assignments or more (a shape, so no sync and no data-dependent branch) keeps int64. Counts accumulate across gradient-accumulation microbatches; `_commit` zeroes them.

## Consequences

Measured on an A100 with PyTorch 2.14.1 at Granite's shape (24 routers, 1,024 tokens, top-8 of 32): 6.6 ms a step less than counting into int64, with equal counts.

## Where

- sdk/src/tensorquill/capture_routers.py
