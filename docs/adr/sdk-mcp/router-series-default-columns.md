# A router's series asked for by name alone leaves out routed_tokens

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

get_series answers within a bounded reply.

## Decision

When no `stat` is given for a router, the `routed_tokens` column is left out, because the token count is the same at every step of most runs.

## Consequences

A caller who wants it asks for stat="routed_tokens".

## Where

- sdk/src/tensorquill/mcp_series.py
