# The gradient block holds only the columns of signals that are on, and the weight check compares float64 norms (float32 on MPS)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane AD3 made only the columns of the signals that are on. A float32 norm misses the few-element changes typical of bf16 weights under small updates. Apple MPS has no float64.

## Decision

`_grad` has, per parameter, gradient norm and seen, and with the weight check on, weight norm and weight unchanged since the previous record (1 exactly unchanged, 0 changed, -1 not known); without the weight check its two columns are not made, so `_decode` reads the width from the block, never from the session. The previous record's weight norms are kept in float64 to tell exactly whether a step changed each weight; on MPS only float32 norms are kept (`_exact_weights` False).

## Consequences

On MPS the weight check can miss few-element bf16 changes.

## Where

- sdk/src/tensorquill/capture.py
