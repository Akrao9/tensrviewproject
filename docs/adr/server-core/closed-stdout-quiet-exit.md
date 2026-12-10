# A closed standard output is a quiet exit 0

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Scripts pipe the binary's output (`protocol | true`).

## Decision

--help and --version print and exit 0 quietly into a closed standard output; any other command-line error is clap's (exit 2). `protocol` treats a BrokenPipe on standard output as a quiet exit 0.

## Consequences

None beyond the exit codes.

## Where

- server/src/main.rs
