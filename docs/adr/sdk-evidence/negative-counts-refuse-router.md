# A router whose counts hold a negative number is refused before the other router states; a sum of 0 or less is a missing sample

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A count of tokens is 0 or more.

## Decision

A negative count refuses its router from that step on (`_NegativeCounts`), in `RankJudge` before the routers-read state, which then reads counts as given. The check runs `min(value) >= 0` first, one pass at C speed, since most entries hold no negative number. The routers-read state does not look at a router again once it was seen read, so a whole run costs one dictionary lookup a record. A sample whose counts sum to 0 or less routed no token and is a missing sample.

## Consequences

Bug prevented (A2): a negative sum reached the judged branch with `rule` unset. History: the missing-sample reading matched Rust's `Moe::row`, retired with the Rust detectors on Nov 30, 2026.

## Where

- sdk/src/tensorquill/evidence_moe.py
