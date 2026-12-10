# Warnings found on the writer thread or in compiled hooks are said on the training thread, once, in eager order

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

On the pinned path the writer thread finds router refusals and other problems (`_settle`); the sink can fail on the writer thread; a compiled hook's refusal is deferred.

## Decision

At commit the pinned path's warnings found on the writer are said (`_say_later`), and a sink error from the writer stops capture here on the training thread. Router refusals are marked said under `_said_lock`, since the writer says them too. A compiled hook's refusal is taken first (`_take_router_traced`), as an eager one's would come first.

## Consequences

Each warning is said once and in the same order as an eager run.

## Where

- sdk/src/tensorquill/capture.py
