# A rank's numerical settings are read at each observation's step on the training thread

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A setting can change mid-run; the flush runs steps later.

## Decision

The settings (`manifest.observation_settings`) are read at the step's end on the training thread, host reads only, no device work, never raising, and carried in the observation.

## Consequences

A mid-run change is seen at its own step rather than at the flush.

## Where

- sdk/src/tensorquill/capture.py
