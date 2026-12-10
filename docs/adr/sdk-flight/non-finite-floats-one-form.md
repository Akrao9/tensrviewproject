# Every NaN is read as one NaN, and the sink's "nan", "inf" and "-inf" strings are read as floats

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

JsonlSink writes non-finite numbers as the strings "nan", "inf" and "-inf" so the file stays standard JSON (sink.py), while a line written elsewhere may hold a bare NaN. Provenance: L20.

## Decision

_float maps every float NaN to the one NaN of _NON_FINITE, so a line holding a bare `NaN` makes the same row as the sink's "nan", now that a struct field holds the float and not JSON text; and it takes the three strings as their floats.

## Consequences

Dropping either branch makes rows from the same values differ by how the line spelled them, or refuses the sink's own non-finite values.

## Where

- sdk/src/tensorquill/flight_rows.py
