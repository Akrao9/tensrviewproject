# A read takes its budget share and its permit so that a permit holder never waits for the budget

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Reads hold bytes from a two-lane budget (`Budget`, budget.rs) and a permit limiting reads at once.

## Decision

When the budget is short, the read drops its prepared value and its permit, waits for the share, then takes a permit again: waiting for a permit while holding a share is allowed, because a permit's holder never waits for the budget. Since the wait for the share may have run past the first deadline while shares came back (`Budget::take`), the permit gets its own deadline, the later of the first and now plus `busy_after`.

## Consequences

No circular wait between permits and budget.

## Where

- server/src/http.rs
