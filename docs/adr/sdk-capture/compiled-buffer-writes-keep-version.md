# Compiled hook writes keep the buffer's autograd version, are skipped during backward, and stay outside the recompute set

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Dynamo puts each buffer write (`_add_compiled`, `_set_row_compiled`, `_entropy_update_compiled`) into the graph as one opaque node. Under a backend that runs Dynamo's graph as it is (`backend="eager"`, or a custom backend returning `gm.forward`) the body runs on the real buffer. A block in `torch.utils.checkpoint.checkpoint` (reentrant or not: Dynamo runs both as non-reentrant) runs as one region whose inputs include the buffer, lifted from the hook's closure, and non-reentrant checkpointing saves every input with its version: bumping the buffer's version in the forward made `backward()` raise "modified by an inplace operation". The region's forward is also replayed in eager mode during backward, where `_recomputing()` was decided at trace time, so a replayed write would count the same tokens twice.

## Decision

On a real buffer (`_real`: the buffers are plain tensors, tracing passes fake or functional tensor subclasses) the write keeps the buffer's version (nothing differentiable reads it) and is skipped while the autograd engine runs, as `_recomputing()` does in eager mode. `_commit` keeps the versions too when it zeroes the buffers, for an optimizer step between a forward and its backward. Under AOTAutograd (aot_eager, Inductor) the body is traced on fake tensors and adds exactly the operations the hook added before; there the read and write are traced outside the checkpointed block's recompute set (`_NotRecomputed`), which PyTorch 2.6 needs and later versions do not.

## Consequences

AOTAutograd graphs are unchanged. Uses private autograd APIs best effort. `_NotRecomputed` and `_recomputing` docstrings hold part of it.

## Where

- sdk/src/tensorquill/capture_stats.py
