# The MCP server runs only on the mcp versions the extra declares

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The MCP server runs on the MCP Python SDK from the `mcp` extra, declared as `mcp>=2.3.0,<2.4` in sdk/pyproject.toml.

## Decision

MCP_VERSIONS = ((2, 3), (2, 4)) holds that range as (major, minor), the first included and the second not; mcp_package_problem refuses a version outside it.

## Consequences

A change of the extra's range must change MCP_VERSIONS with it.

## Where

- sdk/src/tensorquill/mcp_server.py
