# A closed session leaves <file>.end.json beside its records, holding the file's size

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A `.jsonl` file looks the same whether its job is still writing, was killed, or finished.

## Decision

`Session.close` leaves `<file>.end.json` beside it once the file is closed and complete. It is a file of its own, not a line, because the stream sender and every reader read each line as a step. A session that opens the file removes it first (a run started again under its run ID appends to the same file), and the marker holds the file's size at close, so a marker a later process left behind is not taken for this file's end; a marker that cannot be removed is still caught by its size, as the file grows past it. As in MLflow and W&B, a session closed by an exception says so: `outcome` is "raised", with the type.

## Consequences

Readers tell a run that closed from one that stopped.

## Where

- sdk/src/tensorquill/sink.py
