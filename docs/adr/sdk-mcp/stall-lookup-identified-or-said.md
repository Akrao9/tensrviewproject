# A stall's lookup id is answered only when its episode is established, never with another stall's numbers

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A stall's kind and step change inside one episode, and a later stall can read exactly as an earlier one did; only the trigger's state file says which episode a stall is of (mcp_lookup._stall_of_episode). Provenance: wave AH, P5-1.

## Decision

When get_incident cannot establish that the stall listed now is the one the id was fired for (_NotIdentifiable), it says so outright ("original_incident_no_longer_identifiable", identified False, with the reason) and gives the current stall separately, never answering with another stall's numbers. The server's status lists the stall kinds (_STALL_KINDS: job_stalled, rank_silent) one at a time for a run, so a stall is established only when the run lists exactly one. The trigger's state file is found with trigger.state_path_handed, the one the trigger keeps, for any output name (wave AP, AO-06).

## Consequences

An agent following a trigger's id is never shown a different stall as if it were the one that fired.

## Where

- sdk/src/tensorquill/mcp_incidents.py
- sdk/src/tensorquill/mcp_lookup.py
