# Batches carry world_size so the server can name ranks that never connect

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server cannot know about a rank that never opens a stream unless some sender tells it how many ranks the job has.

## Decision

When the sender knows the world size, every batch's metadata carries `world_size`; the server uses it to name ranks that never connect.

## Consequences

A missing rank shows in the status as never connected instead of being invisible.

## Where

- sdk/src/tensorquill/flight_sender.py
