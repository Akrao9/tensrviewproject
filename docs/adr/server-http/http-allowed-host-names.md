# The read API accepts its own listen address as a Host

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The read API checks Host against `ALLOWED_HOSTS` and `--allow-host` names; `check_loopback` takes a listen address anywhere in 127.0.0.0/8 (audit finding AUDIT.md B-5, Dec 6, 2026; AUDIT.md is not in the tree).

## Decision

The address listened on (IPv6 in brackets) is pushed onto the allowed names.

## Consequences

A server listening on any loopback address answers requests addressed to that address.

## Where

- server/src/http.rs
