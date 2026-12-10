# The state file is replaced through a temporary file of this writer's own

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane U7 (Nov 19, 2026): two watchers given one state path took each other's `.tmp`.

## Decision

The save goes through `replace_atomically`, whose temporary file is this writer's own.

## Consequences

The file still has one writer at a time in mind: with two, the later save wins.

## Where

- sdk/src/tensorquill/trigger.py
