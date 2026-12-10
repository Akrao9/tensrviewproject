# A rank's attempts are found by halving over one-row pages of its rows

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The read API serves a rank's rows resolved (each step from the attempt that owns it: an earlier attempt's steps end where a later one begins) or, with attempts=all, every attempt's rows in the order the server keeps the attempts. A page of one row from a step on is a cheap read.

## Decision

rankAttempts finds a rank's attempts by halving: the resolved rows' attempt can only move on to a later one as the step grows, and an earlier attempt's rows past a later one's start are the steps it replaced. Steps found on ranks read before (`hints`) are tried first.

## Consequences

One attempt costs one read; a resume about twenty, and two to four on a rank that resumed where a rank read before did.

## Where

- server/ui/js/run-data.js
