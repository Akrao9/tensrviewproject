# The replica check writes and reads its table without extra host transfers

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The fingerprint table lives on the device. Writing a code with a tensor built on the host would copy from the host; reading which rows were not read needs the codes on the host.

## Decision

A code is written with `fill_(float(code))`, a fill with a Python number, so nothing is copied from the host. `replica_spread` reads the unread codes with one `.tolist()`, one transfer, to name the rows.

## Consequences

The check adds no per-parameter device transfers.

## Where

- sdk/src/tensorquill/distributed.py
