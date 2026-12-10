# The backoff's jitter uses its own random generator

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Drawing from the global `random` during an outage would change what a training script's seeded sampler draws next.

## Decision

The sender keeps `random.Random()` of its own for the jitter.

## Consequences

Held by test_sender_torn_lines_and_offsets.py::test_c09_an_outage_leaves_the_global_random_untouched.

## Where

- sdk/src/tensorquill/flight_sender.py
