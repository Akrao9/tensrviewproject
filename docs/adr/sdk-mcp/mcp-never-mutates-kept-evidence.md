# An answer copies what it changes, since the evidence it starts from is the kept one

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The MCP server keeps the evidence it built or read between calls (Source._keep); the answers are built from it.

## Decision

An answer never writes into the kept evidence: a rank's entry is copied before dropped rows are added to it (`{**answer["rank"], ...}`), as _carry_blocks copies the blocks it carries.

## Consequences

Writing into the entry would change every later answer from the same kept evidence.

## Where

- sdk/src/tensorquill/mcp_status.py
