# The page reads the read API by relative GETs with percent-encoded parts, and gives a read up after 20 s

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The page may be served under a proxy's path prefix. A run ID can hold characters such as "/". A server can stop, or a connection can be left half open by a computer's sleep, so that a fetch never ends.

## Decision

Every read is relative to the page's own URL ("./v1/..."), GET only (server/ui/js/api.js). apiPath percent-encodes each part, so a run ID is never read as more than one path part. Each fetch carries AbortSignal.timeout(20000): a read that never ends would leave the view never read again. The wait covers the body too, which then fails to parse and is a failed read.

## Consequences

server/tests/page/views.test.mjs ("a read that never answers is given up after 20 s ...") holds the timeout.

## Where

- server/ui/js/api.js
