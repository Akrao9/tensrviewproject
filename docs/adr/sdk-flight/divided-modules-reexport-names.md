# flight.py and mcp_server.py re-export the modules they were divided into, which import one another in one direction

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The sender's code (flight.py) and the MCP server's code (mcp_server.py) were each divided by what they hold into modules on Dec 6, 2026.

## Decision

The flight_*.py modules import one another in one direction, rows, the file, the endpoint and the errors first and the sender last, and never flight.py. The MCP modules each import only modules listed before them, and never mcp_server.py: mcp_source (the run at PATH and ToolError), mcp_render (the evidence as the tools show it), mcp_lookup (lookup ids), the tools in mcp_incidents, mcp_series, mcp_status and mcp_other_runs, the tool list in mcp_tools, and the answer to a call in mcp_protocol; mcp_server.py keeps the server on the MCP SDK and main. Every name the modules define is imported into the old module, and the old module's own earlier imports are kept, so `from tensorquill.flight import` and `flight.<name>` (likewise mcp_server) read every name the module held before. A patch of a module's name reaches only the code of that module: a test patches a name in the module whose code reads it.

## Consequences

CLAUDE.md, "Module layout since Dec 7, 2026", states the same.

## Where

- sdk/src/tensorquill/flight.py
- sdk/src/tensorquill/mcp_server.py
