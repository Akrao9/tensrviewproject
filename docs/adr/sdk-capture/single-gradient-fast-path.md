# The one-parameter read judges dtype and device once per parameter and layout every time

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A parameter's gradient keeps its dtype and device, but an embedding can switch to sparse gradients mid-run.

## Decision

`_read_one` judges dtype and device at a parameter's first read and then by dtype; its layout is looked at every time, and a non-strided one goes to the general read.

## Consequences

The fast path stays cheap without misreading a layout change.

## Where

- sdk/src/tensorquill/capture.py
