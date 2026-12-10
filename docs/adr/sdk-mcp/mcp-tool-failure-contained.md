# A tool that fails inside the MCP server answers with an error and never takes the server down

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The MCP server serves an agent over stdio; one request's failure must not end the session.

## Decision

call_tool catches any Exception and SystemExit from a tool, prints the traceback to stderr and replies `isError` with "<name> failed inside the server (<type>: <text>). The server is still running."

## Consequences

Held by tests that match that sentence (test_mcp_server.py, test_mcp_series.py, test_mcp_router_counts_and_ids.py, test_mcp_wire_cap.py).

## Where

- sdk/src/tensorquill/mcp_protocol.py
