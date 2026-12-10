# Routers whose token entropy cannot be judged are named with their steps; a refusal as probabilities is a whole-run fact

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The capture refuses token entropy for a router whose output reads as probabilities (`Session._entropy_entries`, capture.py), in words that begin "its output reads as probabilities" (`ENTROPY_PROBABILITIES_WORDS`); the two texts must stay in step.

## Decision

The set of (attempt, router) refused as probabilities (`_entropy_refusals`) is a whole-run fact: that router's entries of that attempt are not judged, those before the refusal too, since they were never logits' entropy. `RankJudge` gives the set read from every record and starts over when a refusal arrives for a router already seen (`_refused`). The not_checked reason gives every step not judged from a router's first appearance, whatever the cause (absent included), with its count, apart from the cause's own count, which may be smaller.

## Consequences

A refusal that arrives late cannot leave earlier probability entries judged as entropy.

## Where

- sdk/src/tensorquill/evidence_moe.py
