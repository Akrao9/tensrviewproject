# kind_checks gives every kind one of three values, with enough_history beside checked

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

So that "no incidents" can be read against what could have been found.

## Decision

`checked`: records carried the kind's inputs and its rule ran (or the file it is read from was given and read). `not_configured`: the capture was never set up to provide them (no record carries the input, or the file was not given); nothing is said about the kind and nothing is wrong with the monitoring. `unavailable`: the inputs were asked for and could not be judged (a `not_checked` entry names the kind: a failed probe, a reading not taken, a resume not compared, a file not read), or a server stores the run and its progress status is missing. Only `unavailable` makes a run `degraded`. A kind is `checked` from its first record and a warming rule does not degrade a run, so each kind says `enough_history`, and the server's kinds give `records` against `records_needed` (`RECORDS_NEEDED`). Each entry puts `enough_history` after `value` and before `needs`, where the server's kinds have it.

## Consequences

"Nothing found" for a kind that is checked without enough history is not a verdict: its rule could not have fired yet.

## Where

- sdk/src/tensorquill/evidence_checks.py
- sdk/src/tensorquill/evidence_kinds.py
