# A file holding records of another run is never confirmed

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The sender passes over lines whose `run_id` is not the run the file is sent as, and its offset still reaches the file's end.

## Decision

Such a file is reported not confirmed, naming the count of records of each other run, on this send and every later one; it is never "already sent".

## Consequences

The server holds none of those records; the local file keeps them.

## Where

- sdk/src/tensorquill/send.py
