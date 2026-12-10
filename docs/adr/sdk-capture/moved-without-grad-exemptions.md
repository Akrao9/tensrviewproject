# A parameter read at the lead's step at both weight checks is exempt from "moved without gradient"

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`read_at_step` names the parameters only the step-ending optimizer holds when its step is PyTorch's own and steps are counted from it (`_weight_seen_now`).

## Decision

Only parameters in `read_at_step` at both checks are exempt, since only then were they read at that step through the interval.

## Consequences

A parameter read there that changed with no gradient was changed by something else, and is named.

## Where

- sdk/src/tensorquill/capture.py
