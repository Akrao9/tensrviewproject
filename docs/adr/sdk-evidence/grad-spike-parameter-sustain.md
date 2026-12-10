# A single parameter's gradient spike is reported only when it lasts SPIKE_SUSTAIN consecutive steps

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A single parameter at SPIKE_FACTOR times its own median is ordinary. On healthy Granite 3.0 1B captures recorded on GPUs on Nov 15, 2026 (six of them, the rule chosen on two) it happened 277 to 473 times in 650 steps of 218 parameters, twice in a row 2 to 15 times, three times in a row never, while every seeded fault held it from its seeded step on.

## Decision

A parameter is reported on its own only when it stays at the factor for SPIKE_SUSTAIN (3) consecutive training steps. A step with no usable gradient for that parameter ends the run.

## Consequences

Healthy captures raise nothing from single parameters; seeded faults are caught.

## Where

- sdk/src/tensorquill/evidence_common.py
