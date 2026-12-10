# serve hands its senders' token over in a private file that a loopback sender reads at each new connection

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`python -m tensorquill serve` gives the server it starts a senders' token (judge.serve_main) and must hand it to the senders of the same user on the same host without printing it or exposing it to other users.

## Decision

The token is a file of one line, `<state>/tensorquill/serve/serve-<port>.token` (SERVE_TOKEN_FOLDER, SERVE_TOKEN_FILE), with <state> `$XDG_STATE_HOME` or `~/.local/state`, where the server keeps its catalog. `serve/` is a folder of serve's own, mode 0700, apart from the catalog's folder, which the server makes with the process's umask. The file is made with mode 0600 from its first byte and put in place by a rename, never through a symlink, and removed when serve ends. A sender or heartbeat given no token (`_from_serve`) reads the file again (`served_token`) each time it opens a new connection, so it presents the token a serve keeps now. Only on a platform with POSIX owners and modes and O_NOFOLLOW (HANDS_OVER_TOKENS; not Windows): elsewhere serve makes no senders' token and no sender reads one.

## Consequences

A serve stopped by SIGKILL leaves the file; the next serve on that port replaces it. A sender started before its serve, or kept across a serve started again, presents the token in force. The same rules are stated in sdk/README.md ("The senders' token").

## Where

- sdk/src/tensorquill/flight_auth.py
- sdk/src/tensorquill/flight_heartbeat.py
