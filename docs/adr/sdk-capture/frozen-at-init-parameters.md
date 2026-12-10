# Parameters frozen at init are tracked apart, and with none trainable the buffers live on the model's own device

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A parameter frozen at `init` and unfrozen later is recorded from its first trainable step (`_take_unfrozen`); `_say_new_trainable` warns only of parameters added or replaced after `init`.

## Decision

`_frozen_ids` is kept whole (never pruned as parameters are unfrozen), because `_say_new_trainable` uses it to leave those out of its warning. With no trainable parameter at `init`, the buffers' device is taken from all the model's parameters, so one unfrozen later has its norms read where it is, not moved to the CPU at every step.

## Consequences

An unfrozen parameter is never named as a new one; a fully frozen model does not fall back to CPU buffers.

## Where

- sdk/src/tensorquill/capture.py
