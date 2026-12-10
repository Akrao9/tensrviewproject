# serve makes a senders' token for a loopback listener, hands it over in a 0600 file before the start line is passed on, and removes it after the server stops

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Without a senders' token (`TENSORQUILL_TOKEN`) the server takes a stream from any process that reaches its port, on loopback too, and a row with a huge attempt hides a rank's steps.

## Decision

A token given in the environment is the user's and is used as it is. Otherwise, for a Flight listener on loopback (`sender_token_wanted`), a fresh token, apart from the judge's, is made and handed to this user's senders on this host in a file of mode 0600 once the Flight listener is up: `_Child` calls `on_listening` with the listener's address from its start line before passing that line on, so a caller that starts a sender on seeing the line finds the file in place. The file is removed when the command ends, once the server has stopped, so no sender can be taken with it any more. A listener beyond loopback with no token of the user's is left to the server, which refuses it unless `--allow-unauthenticated` is given.

## Consequences

The token file exists only while the server runs.

## Where

- sdk/src/tensorquill/judge.py
