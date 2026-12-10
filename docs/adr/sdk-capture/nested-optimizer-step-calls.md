# Nested optimizer step calls from super().step() are counted once, and a raised outer call does not swallow later ones

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

PyTorch wraps each optimizer class's own `step` with the global hooks, so an optimizer that subclasses another and calls `super().step()` fires them again, nested inside the outer call. Bug tag B-21 (AUDIT B-21, held by sdk/tests/test_review_fixes.py:175): the pre-step hook read the gradients of a step that then raised.

## Decision

A call is treated as nested only while the outer call's wrapper frame is still on the stack (`_on_stack(self._outer_frame, ...)`); nested calls only adjust `_step_depth`. After an outer step raised, its frame is gone, so the next call starts afresh instead of being ignored forever; and when not stepping by hand, the gradient read the raised call made is cleared (`_grads_recorded`, `_grads_partial`, `_read_all`, `_read_now`) because it belongs to no step.

## Consequences

Subclassed optimizers are counted once per step; a raising step leaves no stale read behind.

## Where

- sdk/src/tensorquill/capture.py
