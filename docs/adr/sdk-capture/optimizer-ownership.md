# Which optimizers are this model's: any parameter at init counts, judged again when group sizes change, and unknown when an optimizer holds tensors outside the model

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The global optimizer hooks fire for every optimizer in the process. TrainCheck B1: an optimizer that holds only frozen parameters, or a model whose every parameter is frozen at init. An optimizer can hold tensors outside the model (float32 master copies of 16-bit weights, another module's weights). An optimizer class with `__eq__` and no `__hash__` cannot be a dictionary key (AUDIT A-14).

## Decision

Every parameter of the model at `init`, frozen ones included, counts: an optimizer that holds any of them is this model's (`_owns`) and ends steps. What each optimizer holds is kept with the size of each of its parameter groups and judged again when those change, so one given this model's parameters by `add_param_group` after its first step ends steps from then. An unhashable optimizer is judged at each step, not kept. With `auto_step=False` (Dec 5, 2026) a pre-hook only learns which optimizers step and what they hold (`_learn_owner`), for `optimizer_ownership`; it ends no step and reads nothing, and it is listed in `_PRE_HOOK_IDS` because it is not a hook that could give a gradient back (`_may_give_back`). A stepper that is no `torch.optim.Optimizer` fires no global hook and can be given as `init(optimizers=...)`. Since Dec 5, 2026, when an optimizer that stepped holds tensors outside the model, `optimizer_ownership` reads unknown: it may step a weight it does not hold through one of them, so "held by none" would be false. With `raw`, what is held is given all the same, for `_moved_without_grad`, which says that case itself.

## Consequences

History: before Dec 5, 2026, the master-copy case read known and listed those weights as unheld.

## Where

- sdk/src/tensorquill/capture.py
