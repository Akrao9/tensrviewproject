# Records the MCP server cannot read are refused with a ToolError that says why, never skipped as torn lines

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A capture or a store can hold a whole record with an invalid identity, a value a detector cannot convert, or a part pyarrow cannot read (WAVE_AF_CONTRACT.md section 1; BUG-25).

## Decision

A whole record whose identity is not valid, a step missing among them, refuses the capture (check_identity); it is not a torn line, and only a line that is not a JSON object is skipped. Building evidence catches OverflowError beside KeyError, TypeError and ValueError, since an integer too large for a float makes a detector's conversion raise it (BUG-25). Reading a store's parts catches every Exception, since pyarrow's own errors are not built-in ones. Each becomes a ToolError naming the path and the error.

## Consequences

An agent is told why a run cannot be read instead of being answered from a silently shortened record set.

## Where

- sdk/src/tensorquill/mcp_source.py
