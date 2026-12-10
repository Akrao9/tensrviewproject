# Bounds on what one report or cross-rank object carries: the incident sentence and the activation compare stub

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An incident's `sentence` lists at most a few names each; only a name that is itself very long could make a long one. The intake caps one body at 64 MiB (`INTAKE_CAP`); a cross-rank object over it is sent without the replica comparison.

## Decision

`SENTENCE_CAP = 1000` characters: a longer sentence is cut to that length, its last character an ellipsis. When the object is over the cap, the activation compare's result stays, cut to `PROBE_STUB` (64 KiB of JSON: its counts, spans and first incident), so what was compared and raised is still said and the replica comparison is kept wherever the rest fits.

## Consequences

A very long name cannot make a long sentence, and an over-cap object still says what the activation compare compared and raised.

## Where

- sdk/src/tensorquill/judge.py
