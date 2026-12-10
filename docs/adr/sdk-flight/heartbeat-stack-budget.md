# A beat's stacks are capped so that a rank's entry in the server's status file stays under 10 KB

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Once work stands still, each heartbeat carries where the process's threads are, which the server keeps in its status file.

## Decision

STACK_FRAMES 40 frames of the main thread, STACK_OTHER_FRAMES 4 of each other thread, STACK_THREADS 8 threads at most: at most 68 frames in all, under 10 KB a rank in the server's status file.

## Consequences

Raising any of the three grows every rank's entry in the status file.

## Where

- sdk/src/tensorquill/flight_heartbeat.py
