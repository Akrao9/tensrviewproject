# The server runs as serve's child in a session of its own and with --exit-with-parent set to serve's pid

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server must never be left running when serve ends, however it ends (a SIGKILL among them).

## Decision

The child is started with `start_new_session=True`, so a Ctrl-C (or a hang-up) reaches serve alone, which stops the server once, by SIGTERM; the server stays serve's child, which is what `--exit-with-parent` watches. Unless given, `--exit-with-parent=<serve's pid>` is passed; with the pid, a server that starts after serve ended (a SIGKILL a moment after the start) sees it at once.

## Consequences

The server gets one SIGTERM, not a terminal signal and a SIGTERM; it never outlives serve.

## Where

- sdk/src/tensorquill/judge.py
