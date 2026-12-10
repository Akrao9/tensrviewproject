# The stalled-weights sentence names a dtype only when the record gives one for every trainable parameter

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A record's `weight_dtypes` lists the dtypes of the trainable parameters; it does not say which parameter has which dtype, and a capture that did not record it gives none.

## Decision

The 16-bit precision hint names bfloat16 or float16 only when every dtype listed is 16-bit; a single dtype is named as the weight dtype; otherwise no dtype is named. With mixed dtypes the record does not say which the stalled parameters have.

## Consequences

The sentence never claims a dtype for the stalled parameters that the record cannot show.

## Where

- sdk/src/tensorquill/evidence_summary.py
