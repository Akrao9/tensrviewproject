# The probe sets and restores each module's training flag directly, never calling train() or eval()

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

AUDIT A-13: a module's own `train()` may change weights. `model.train()` would also unfreeze submodules the user keeps in eval mode and trip Dynamo's `training` guards.

## Decision

Before the probe each module's `training` flag is saved and set to False; afterwards each module's own flag is put back.

## Consequences

The model's submodules kept in eval mode stay so, and Dynamo's `training` guards are not tripped.

## Where

- sdk/src/tensorquill/probe.py
