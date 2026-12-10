# The server has no detect subcommand and no thresholds flag

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Since protocol 6 (Nov 30, 2026) the detectors and their thresholds are the Python judge's (`python -m tensorquill serve --thresholds`).

## Decision

clap refuses `detect` and `--thresholds` as unknown.

## Consequences

server/tests/decode/protocol_number.rs holds the refusal.

## Where

- server/src/main.rs
