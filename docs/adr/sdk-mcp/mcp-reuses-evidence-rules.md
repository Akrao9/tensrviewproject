# The MCP server reads the detectors' own functions for shared rules instead of restating them

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Every reader must say the same thing over the same evidence (CLAUDE.md: a rank whose capture stopped is judged alike in every reader). Provenance: wave AP, AO-05 for the router counts.

## Decision

mcp_incidents imports `_router_total` from evidence, the detectors' rule for a router's counts on a record, to pick the MoE samples it shows, and `capture_stopped_words`, the one sentence for ranks whose capture stopped, for a rank's note. mcp_series uses `_router_total` too, and `routers_refused`, the judge's rule for a router whose counts hold a negative number: such a router is refused from that record on, so the series and the check against an evidence file read it where the judge did. A stop's reason is capped with evidence._stop_reason, as every reader caps it. mcp_source reads a `rank=<n>` folder name only through evidence.rank_number, the one reader of it: ASCII digits (lane X5, DET-17: `isdecimal()` took `rank=٣`).

## Consequences

A change to either rule reaches the MCP answers with no change here; a local copy would let the readers drift apart.

## Where

- sdk/src/tensorquill/mcp_incidents.py
- sdk/src/tensorquill/mcp_render.py
- sdk/src/tensorquill/mcp_series.py
- sdk/src/tensorquill/mcp_server.py
- sdk/src/tensorquill/mcp_source.py
