# The clipping total is kept as a scaled square [s, e], and a step whose given norm was not read has no clip_grad_norm

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

BUG-04: squares added in float32 overflowed for large finite norms. Models clipped in several groups call clipping several times a step.

## Decision

The squared total gradient norm reported by clipping this step is summed over calls and kept, with its ring, as `[s, e]` standing for `s * 4**e` (`_add_square`), so a finite norm of any float64 size stays finite. When a norm given this step was not read (`record_grad_norm`), why is kept and said once, and the step then has no `clip_grad_norm`, since its total would leave that norm out.

## Consequences

No false infinite clipping norm; a partial total is never written.

## Where

- sdk/src/tensorquill/capture.py
