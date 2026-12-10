# What counts as nothing of a file taken, which stops the files after it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`send_one` sets `unreached` when the server took nothing of the file and the last error is a failure to reach it, to be let in, or silence; every file after it would meet the same.

## Decision

Nothing taken means no confirmed offset at all (a sender that never reached the server, or one that started again from the first byte for another store), or, for the store the offset file names, no progress past where the send began.

## Consequences

A server that cannot be reached costs one timeout, not one per file.

## Where

- sdk/src/tensorquill/send.py
