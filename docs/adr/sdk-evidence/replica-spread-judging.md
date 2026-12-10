# How a replica spread is judged: non-finite is drift, the scale is the capture's, and a gathered spread decides its own parameters

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A NaN or Inf weight on any replica makes the spread non-finite, which compares as no drift. The capture computes spreads with `spread_from_fingerprints` (sdk/src/tensorquill/distributed.py:485). A held gathered-spread entry can be refused or `[]` (wave AJ, A4).

## Decision

A non-finite spread is reported as drift (`non_finite`). `_compare_one_group` scales fingerprint spreads as `spread_from_fingerprints` does (the mean norm, at least 1e-12). Only a held entry with values covers its parameter: a refused one or `[]` covers nothing and cannot set aside the drift the observations show. A gathered spread of the same launch, group and step decides the parameters it holds; observations raise only the rest.

## Consequences

The comparison and the capture's own spread agree on the same numbers.

## Where

- sdk/src/tensorquill/evidence_replica.py
