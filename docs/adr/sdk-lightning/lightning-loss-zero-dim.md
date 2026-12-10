# A one-element loss is reshaped to 0-dim before the callback adds it to the losses kept

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Bug B-10: losses back-propagated in one optimizer step are summed, and the summands can be on the CPU and on a device.

## Decision

on_before_backward reshapes a loss with one element to shape () before adding it, since a 0-dim tensor adds across the CPU and a device.

## Consequences

Losses back-propagated on the CPU and on a device add up into one step's loss.

## Where

- sdk/src/tensorquill/lightning.py
