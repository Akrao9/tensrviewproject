# The MCP server process ends at once on Ctrl-C and quietly when its client goes away

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

call_tool runs on a daemon thread of its own, so the process can end with a call still running (after SIGINT, or once ANSWER_WAIT_SECONDS are over); see the _sdk_server docstring and sdk/tests/test_mcp_process_life.py.

## Decision

A tool call's result is handed back with loop.call_soon_threadsafe; a RuntimeError there means the event loop has ended and nothing waits for the call any more, so it is dropped. serve sets a SIGINT handler that ends the process at once (_stop_now) only on the main thread, since only the main thread can set a signal handler. In main, a client that went away (its end of the output closed, BrokenPipeError) or a Ctrl-C (KeyboardInterrupt), inside anyio's exception groups or not, ends the process quietly with code 0; anything else is raised as it is.

## Consequences

History: exit code 0 on those two keeps the behaviour of the hand-written server that preceded the MCP SDK (Dec 4, 2026).

## Where

- sdk/src/tensorquill/mcp_server.py
