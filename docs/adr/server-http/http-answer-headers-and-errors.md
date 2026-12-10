# What every read API answer carries: errors logged not shown, security headers, optional records key

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Section 2.5 of the read API contract page. Every answer gets `FRAME_HEADERS`. The page sets its own Content-Security-Policy, which holds `frame-ancestors 'none'`. The folder route adds progress to the server status.

## Decision

Server errors (status 500 and up, other than `busy`) are logged with their cause; the body gets a generic message. `/healthz` logs its own, once a change (`health_answer`). A content-security-policy already on the response is kept; every other answer gets the frame headers' one. Every answer on the page's paths, its refusals and errors among them, gets `x-content-type-options: nosniff` and `referrer-policy: no-referrer`, added after the error mapping. Only a server with a folder reader has the `records` key; every other server's body is as it was before the key existed.

## Consequences

Store details do not leak to clients; the log is not flooded by health checks. The page's policy is not weakened, and error answers on page paths are protected too. Readers of other servers' status see no change.

## Where

- server/src/http/routes.rs
