# A sink that writes the first writer's file unlocked is marked so it is never streamed a second time

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

When another writer holds the records file and no file of this sink's own can be opened beside it, the sink writes the first writer's file unlocked.

## Decision

The sink sets `shared_with_another`, and `flight.attach` streams nothing from it, as for `other_writer`.

## Consequences

The first writer's rows are sent once, by the first writer.

## Where

- sdk/src/tensorquill/sink.py
