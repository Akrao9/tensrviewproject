# The SDK's MAX_EXPECTED_RANKS is the server's watchdog::MAX_RANKS and lives in identity.py

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server's `watchdog::MAX_RANKS` (100,000) refuses a stream of a rank at or over it and a batch of a larger `world_size` (wave AR, lane AR-4).

## Decision

`identity.MAX_EXPECTED_RANKS` is 100,000, the same number. A reader takes no larger `world_size` as a list to expand (`evidence`, `compare`, `runs`), and the sender streams nothing of a session over it (`flight.attach`). It is defined in identity.py so that `flight` can read it without importing `evidence`.

## Consequences

The two numbers must change together.

## Where

- sdk/src/tensorquill/identity.py
