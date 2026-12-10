# compare reads scalar-only records as series points after training records, in attempt order

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

WAVE_AL_CONTRACT.md section 4.6, Q8 a, Q6 a and BUG-20.

## Decision

A rank's scalar-only records are resolved with its training records' cutoffs and then set apart: never a record or a step of the run, they are read as series points after the training records (Q8 a) and stand over a training record's value at their step, the highest `seq` last (Q6 a). Of two attempts' points at one step the later attempt's stands, by the order the attempts first appear in the rank's rows as given, before any is resolved away (BUG-20).

## Consequences

Scalar points never become steps, and a restarted attempt's point wins over the one it replaced.

## Where

- sdk/src/tensorquill/divergence.py
