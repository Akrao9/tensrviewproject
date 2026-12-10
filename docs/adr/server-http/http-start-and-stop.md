# What the read API does at start and at stop

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`/healthz` says whether the store's `store.json` was there as the server started. The read API stops with a grace for connections to end.

## Decision

It is looked at once before the first request is taken, waiting at most a second, on a thread of its own, since `start` may be called from within another runtime. `stop` first sets `closing`, so a judge's body still being read is given up now, not at the grace's end.

## Consequences

Start is delayed at most a second, and `start` works inside an existing runtime. A slow judge upload does not hold the stop for the whole grace.

## Where

- server/src/http.rs
