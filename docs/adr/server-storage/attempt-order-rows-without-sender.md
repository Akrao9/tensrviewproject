# Rows of an unknown attempt with no sender named are placed by number against the newest

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Contract 1 (RS05, decided Nov 19, 2026). Rows from a sender that names no sender attempt leave only the attempt number, which is the session's start time.

## Decision

`AttemptOrder::place_rows` with no sender puts an attempt numbered below the newest just before it (a backlog) and one numbered above it after it (the job started again, whose first beat has not arrived). A sender from before claims has its attempts known from rows only, so they come out in number order.

## Consequences

Held by `w2_a_claim_is_newest_and_rows_go_before_the_attempt_that_sent_them` in server/src/storage/tests.rs. A store reader places unlisted attempts by `place_unlisted` instead.

## Where

- server/src/storage/tests.rs
