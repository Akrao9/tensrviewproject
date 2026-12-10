# The sink compresses at gzip level 6, chosen from measurements

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Measured on Nov 29, 2026 (M1 Pro, macOS, load 7 to 10) on protocol 5 records of a CPU run of 400 steps at every=50: the writer's median time for a block of 49 lines and the file's size against the plain form. Wide model (21.7 KB a line): plain 17 ms; level 1 22 ms and 32.2%; 3 27 ms and 30.3%; 6 40 ms and 27.8%; 9 74 ms and 26.9%. Small model (730 bytes a line): plain 0.9 ms; 1 1.0 ms and 32.3%; 6 1.5 ms and 28.9%; 9 1.8 ms and 28.6%.

## Decision

`GZIP_LEVEL` is 6, gzip's own default (zlib takes 1 to 9).

## Consequences

Level 6 takes most of what 9 saves for about half its time; the writer runs off the training thread.

## Where

- sdk/src/tensorquill/sink.py
