# With several optimizers on one model, one lead optimizer ends each TensorQuill step; it is replaced only by one that shares its parameters and steps in a later iteration

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

One TensorQuill step per training iteration is wanted. With several optimizers on one model, their steps must not each make a step or record anything twice. The replacement rule is L9: an LR finder's optimizer followed by the real one, or an optimizer rebuilt while the old one is still referenced, previously left the first lead leading while it lived, and the new one's steps were never counted.

## Decision

The first optimizer that ever stepped leads: its steps end TensorQuill steps; the others' steps add none, and what they change is written on the step the lead ended (`_after_optimizer_step`), which assumes they step after it in each iteration. The lead is replaced by an optimizer that holds some of the parameters it holds and steps in a later iteration than the lead last did (`_takes_lead`); on replacement `_followers` is reset, since the followers found were the old lead's and a follower of the new one is found again. Optimizers that stepped since the lead are tracked in a weak set; one that cannot be weakly referenced is not tracked, and then only the backward signal (`_backward_since_lead`) can tell a later iteration. Under `step(closure)` the backward runs inside the step, after `_before_optimizer_step` judged replacement, so it is judged again after the step. With `init(ends_step=...)` the named optimizer leads from its first step and no other ever does; nothing follows it, and another optimizer's step belongs to the step the named one ends next, so its update waits in the pending buffer until then.

## Consequences

History, not current behaviour: the comment also said gradients are read before the lead steps, so they include every optimizer's parameters; since Dec 5, 2026 each optimizer that does not end the step reads what it holds at its own step (see each-optimizer-reads-its-own-gradients).

## Where

- sdk/src/tensorquill/capture.py
