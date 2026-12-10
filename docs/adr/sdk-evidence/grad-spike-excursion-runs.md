# Unjudged steps neither feed nor end a gradient-spike excursion

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The total rule and the per-parameter rule look for excursions over consecutive steps.

## Decision

A scaler skip, or a step with no usable total, is not judged and does not end an excursion: the next judged step can still follow it. A parameter norm present but not a number the rule reads does not end that parameter's run either (its `last_step` moves on).

## Consequences

Skipped or unreadable steps do not hide a spike that lasts across them.

## Where

- sdk/src/tensorquill/evidence_gradients.py
