# A router refused after its entropy entries were seen makes a later feed answer start_over

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A later `feed` is judged forward only. A router's `token_entropy` entries can be refused in an attempt after some of its entries of that attempt were already seen (as probabilities, on a step of enough tokens).

## Decision

`_refused` answers "a whole-run fact changed" when the new records refuse a router (`_entropy_refusals`) that is not already dropped and whose entries were seen: its earlier entries of that attempt are not judged after all, so the rank is judged again from its first record.

## Consequences

This case is not in the RankJudge class docstring's list of start_over causes; the reason lives only here.

## Where

- sdk/src/tensorquill/evidence_rank.py
