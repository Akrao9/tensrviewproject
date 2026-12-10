# Tokens come from the environment, are never printed, and are compared in constant time

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Senders authenticate with a bearer token; the judge's intake has its own token (one-engine contract I1).

## Decision

The senders' token is TENSORQUILL_TOKEN in the environment, presented as `Authorization: Bearer <token>`; an empty one is none; there is no --token flag, so it never shows in a process listing. The judge's intake is on only with its token in the environment, and then only on an ingest server with --http-listen; otherwise the start is refused, naming what is missing, before any port is bound; the token is never printed. A presented token is compared in constant time for equal lengths (aws-lc's CRYPTO_memcmp), so timing does not reveal how much of a guess was right; a guess of another length is refused at once.

## Consequences

Token length is not secret; its content is.

## Where

- server/src/main.rs
- server/src/server.rs
