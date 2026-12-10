# The watchdog's per-status work stays linear in the world size and holds the progress lock only for a copy

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane AD2 (register section 8) found the missing-rank detection searching rank lists with `.contains()`, quadratic in the world size, while holding the progress lock. Measured in a release build at 4,096 ranks: the run state's search of each rank's entry took 77 to 143 ms, and holding the lock while every run's status was built took 21 ms (until Nov 21, 2026). Lane AR-4 bounded every rank number by MAX_RANKS (100,000): on the base a world size of 2,147,483,647 made a status walk two thousand million ranks, and a lone rank i32::MAX overflowed `highest + 1`.

## Decision

Lookups that would be a search per rank are built once as maps or sets: each rank's first carry in `Watchdog::restore`, each rank's first entry in `run_state_with_intake`, and the set of ranks seen in `run_status`. `Watchdog::statuses` copies the ranks out under the lock (`snapshot`) and builds the documents after letting it go, so a stream or a beat waits only for the copy; a document is still of the ranks at one moment. `run_status` takes only world sizes that `world_size_used` accepts and ranks `rank_taken` accepts, so `expected` is at most MAX_RANKS and `highest + 1` never overflows.

## Consequences

The status of a run's ranks is byte for byte what it was before the lookup was made linear: `missing_rank_lookup_tests.rs` holds fingerprints of the documents written by `eb5a71b` (the lane's base). Those fingerprints predate `refused_at` in the `restart` carry (round 7 of lane FR-4, carried since Dec 6, 2026), so that test removes `refused_at` before comparing; every other byte is compared.

## Where

- server/src/watchdog.rs
- server/src/watchdog/missing_rank_lookup_tests.rs
- server/src/watchdog/run_state.rs
- server/src/watchdog/status.rs
