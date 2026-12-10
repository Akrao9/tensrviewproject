# The webhook does not follow redirects

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A redirect leads to a host the user did not name (the module docstring's policy).

## Decision

`_NoRedirect.redirect_request` returns None, so urllib raises the 3xx as an HTTPError, which counts as a failed try.

## Consequences

A redirecting endpoint is reported as HTTP 3xx, a redirect not followed.

## Where

- sdk/src/tensorquill/trigger.py
