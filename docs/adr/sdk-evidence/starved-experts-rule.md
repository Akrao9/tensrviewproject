# starved_experts: a share below STARVE_RATIO of even over a STARVE_WINDOW window, after STARVE_MIN_EXPECTED expected assignments

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A single step with no tokens for an expert is ordinary noise; hundreds of near-empty steps in a row are not.

## Decision

An expert is starved when its share of a router's assignments, summed over the last STARVE_WINDOW (50) samples, stays below STARVE_RATIO (0.1) of an even share. The check is skipped until an even share would have received STARVE_MIN_EXPECTED (100) assignments in the window.

## Consequences

Small routers and short runs are not judged on noise.

## Where

- sdk/src/tensorquill/evidence_common.py
