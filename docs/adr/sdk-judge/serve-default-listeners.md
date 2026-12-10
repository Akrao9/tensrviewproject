# serve gives the server explicit Flight and HTTP listeners matching the server's own defaults

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server's own `--ui` turns on `--http-listen 127.0.0.1:50052` when no address is given (D17 of the read API's contract; `server/src/main.rs`). A server given `--http-listen` alone, with no `--listen` (or `--records`), is a viewer and takes no streams.

## Decision

`server_command` adds `--http-listen` `DEFAULT_HTTP` (127.0.0.1:50052) when neither `--http-listen` nor `--ui` is given, and `--listen 127.0.0.1:50051` (the server's default, given explicitly) when neither `--listen` nor `--records` is given.

## Consequences

serve always runs an ingesting server with the read API on the same address the server's `--ui` would choose.

## Where

- sdk/src/tensorquill/judge.py
