# A text logged as a value is never handed on as a number in an MCP reply

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Bug B-2: a value a run logged can be text. Strict JSON replies carry NaN and Inf as the capture's strings "nan", "inf", "-inf".

## Decision

_strict_number returns None for a string other than those three: text logged as a value is the run's, not a number, and is never handed on.

## Consequences

An agent never reads a run's logged text where it expects a number.

## Where

- sdk/src/tensorquill/mcp_render.py
