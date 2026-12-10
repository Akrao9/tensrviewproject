# A failed probe puts the attention kinds under not_checked

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A probe that fails leaves its step unjudged, and the attention rules must hold on probes in a row (ATTN_SUSTAIN).

## Decision

When any probe failed, a `probe` entry of `not_checked` names the attention kinds, with how many of how many probes failed and the first failure's step and error.

## Consequences

The attention kinds read `unavailable` for that run, since a rule that must hold on probes in a row may have missed a change at the failed step.

## Where

- sdk/src/tensorquill/evidence_activations.py
