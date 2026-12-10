# The webhook URL is never repeated in errors: it is often its secret

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A webhook's URL often is its secret. urllib reads a user and password in the URL as part of the host, so it never posts there, and its error quotes them; http.client.InvalidURL quotes the URL.

## Decision

A bad --webhook URL raises a message without the URL; a URL with a user or password is refused up front; an InvalidURL failure is reported by its type only.

## Consequences

Logs and state files never hold the webhook URL from an error.

## Where

- sdk/src/tensorquill/trigger.py
