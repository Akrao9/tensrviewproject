# How clipping norms and calls are recorded: judged without a sync, written but not read under compile, and left out where the total would be wrong

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A norm given by `record_grad_norm` on `meta` has no data to copy, and reading it once raised into training. Under `torch.compile`, `+= 1` on the clip-call count read the count and Dynamo guarded on its value, so a compiled step that clips recompiled at every step until its recompile limit and then ran eagerly (lane AD3).

## Decision

A given norm is judged from its device and layout alone, as `log` judges a value: no sync and the same under compile; an unreadable one is said once at the step's end, and the step then has no `clip_grad_norm`, since a total without it would be wrong. While traced, the clip-call marker is replaced by a new `_ClipCall()`, written and never read; a wrapper that compares the marker before and after a call (`accelerator._clip_grad_norm`) still sees the call recorded. The step's own count for `clip_calls` (wave AE, section 1) counts eager calls only; a compiled step counts none and its record has no key. With several clipping calls covering the model in one step, `clip_calls` is written: the total in `clip_grad_norm` is right but was not made by one clip factor, so a reader must not split it by parameter; with one call, none, or under compile, no key.

## Consequences

No recompile loop and no wrong totals.

## Where

- sdk/src/tensorquill/capture.py
