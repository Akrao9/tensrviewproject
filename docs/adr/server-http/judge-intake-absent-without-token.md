# Without the judge token the intake's paths do not exist

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The judge intake is on only with `TENSORQUILL_JUDGE_TOKEN` in the server's environment (I1).

## Decision

With the intake on, every request on its two paths goes to it; without it, a PUT on them is answered 404 before any host or origin check, whatever else it carries. Everything else, other paths under `/v1/judge` among them, is answered as without the intake. The body is read on the judge's paths alone (every other path is GET), and is not `Sync`, so elsewhere only the head is kept.

## Consequences

A PUT on the intake's paths of a server without the token is 404 whatever it carries.

## Where

- server/src/http/intake.rs
- server/src/http/routes.rs
