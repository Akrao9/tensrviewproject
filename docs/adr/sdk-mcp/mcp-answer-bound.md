# Every MCP answer fits one reply line of 50,000 bytes, cut by fit in a way that always makes progress

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An agent reads the answers into its context; a long run must not flood it.

## Decision

MAX_ANSWER_BYTES = 50,000 bounds one whole reply line. fit cuts the largest list, map or string by a quarter until it fits, keeping at least _KEEP (8 entries, 128 characters, 4 items); a second pass, made only when the first finds nothing to cut, cuts smaller maps and strings down to _KEEP_LOOSE (1 entry, 64 characters, 4 items). A string is listed for cutting only when it is longer than the floor plus the two characters of " …" the cut adds, so each cut makes it shorter. The protocol error for an unknown tool is cut to 4000 characters as a tool's error is, since its message repeats the name asked for.

## Consequences

sdk/README.md ("Answers are bounded") states the 50,000-byte bound.

## Where

- sdk/src/tensorquill/mcp_protocol.py
- sdk/src/tensorquill/mcp_server.py
