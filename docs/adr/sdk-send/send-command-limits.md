# The send command's limits: 120 s a file by default, at most a day, at most 64 files at once, errors cut at 240 characters

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A records file's send through `python -m tensorquill send` can be slow or meet a server that cannot be reached. The sender moves its saved offset on at each acknowledgement of a batch (at most 50 steps or 4 MiB), so progress is kept in the offset file and the command run again goes on from there. Each file sent at once is a thread and a connection of its own; a server takes two connections a rank of a live run, with a default cap of 8192. gRPC error texts run to 600 characters and more.

## Decision

`DEFAULT_TIMEOUT` is 120 s a file before it is given up as not confirmed: two minutes by decision, not measured on a slow link. `MOST_TIMEOUT` caps --timeout at 86400 s (a day): past it a wait is no longer one file's send, and Python's waits refuse a huge value. `MOST_JOBS` is 64: far below the server's connection cap and above any count of ranks one login node's link would gain from; a choice, not measured. `ERROR_CHARS` (240) is how much of an error a line shows.

## Consequences

A slow send loses nothing but time. A server that cannot be reached costs the timeout once, not once per file: the files after a file of which the server took no byte are not tried (`send_one`'s `unreached`).

## Where

- sdk/src/tensorquill/send.py
