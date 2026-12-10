# Under torch.compile, log reads nothing that changes per step and writes into the step's own row with no lock

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Dynamo traces no lock and makes a dictionary change when the compiled function runs, on its thread. A buffer emptied by other threads' writes let Dynamo's code for the changed dictionary raise KeyError into training. Reading the ring's length, steps or held step would each be a guard that changes every step, recompiling the function. `step=None` means no step (the owner's decision, Nov 24).

## Decision

Traced, as at 2fb75ebc, `log` writes into the step's own pending row, which no thread empties. A mirror's call never comes here traced: its wrapper is `torch.compiler.disable`d. The phase is read from `_Evaluating`, the one flag a compiled step that logs guards on, which its hooks already read. A late (eval-phase) log while traced does not read the ring; the values are kept in `_late_traced` and put on the newest step by the next eager call (`_take_traced_late`). `step=None` is traced as a constant.

## Consequences

Logging inside a compiled function does not recompile it at each step nor raise into training.

## Where

- sdk/src/tensorquill/capture.py
