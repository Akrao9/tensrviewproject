# The send command exits with os._exit when a send was ended at another file's verdict

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A send ended at another file's verdict leaves its sender's thread in a call to the server, which is not waited for at the interpreter's exit.

## Decision

When `stop` is set and several workers ran, standard output and standard error are flushed and the command leaves by `os._exit(code)`.

## Consequences

The command ends at once with its exit code.

## Where

- sdk/src/tensorquill/send.py
