# An activation spike names the first module and also the one with the largest ratio

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The fault of an activation spike travels down the stack, so the largest ratio is usually further on than the module where it starts.

## Decision

The first module in the model leads the sentence; when more modules are affected and the largest ratio is in another module, that module, its statistic and ratio are named too.

## Consequences

A reader sees both where the spike began and where it is largest.

## Where

- sdk/src/tensorquill/evidence_summary.py
