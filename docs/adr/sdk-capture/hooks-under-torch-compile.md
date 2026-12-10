# Hooks under torch.compile: traceable Python only, refusals stored not read, no try and no held forwards in a traced hook

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Hooks run inside compiled graphs. Dynamo on PyTorch 2.6 cannot trace `next(generator, None)`. Reading the hook's `problems` list in a traced hook guarded the graph on the list's length, so the first refusal recompiled it once. Dynamo runs a reentrant activation checkpoint as a non-reentrant one.

## Decision

`_routing_map` finds the paired float with a plain loop, not `next(generator, None)`. In a traced hook (`torch.compiler.is_compiling()`), a refusal is stored on `_Traced` (`why`, and for routers `fix`) and never read there; the reason is a constant of the trace, decided from types and shapes alone, and the session takes it on the host (`Session._take_router_traced`). A traced hook has no `try`: the checks before the read are what keep it from raising. Nothing is held in a traced hook (no `_skip_forward`/`_Held`), since a reentrant checkpoint runs as non-reentrant there; only `_evaluating` is asked.

## Consequences

A refusal costs no recompile. The checks must stay complete for compiled hooks, since an op that raises fails the trace.

## Where

- sdk/src/tensorquill/capture_routers.py
- sdk/src/tensorquill/capture_stats.py
