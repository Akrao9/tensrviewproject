# The lookup id names whose incident it is, so it finds the same incident on any view of the run

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The lookup id (wave AH, P5-1, Nov 22, 2026) is what the trigger hands a woken agent as `mcp_id`, beside its delivery id.

## Decision

Its form is `<run_id>/<ranks>/<kind>@<step>`, with `#2` onwards for the second incident of that kind and step on those ranks, where `<ranks>` is `rank0`, `ranks0-3,7` or `run`. Unlike a list id (`<kind>@<step>`, numbered over the whole view), it says whose incident it is, so it finds the same incident whether the server was started on the run folder, a `rank=<n>` folder, a capture or an evidence file, and whether the watcher looked at one rank or all of them. A list id never holds a `/`, so the two forms cannot be mistaken for each other. A stall's lookup id (`job_stalled`, `rank_silent`) is of its episode instead: the trigger's delivery id in this form, with `~2` onwards for a later episode fired at the same kind and step, resolved only against the trigger's state file (`_stall_of_episode`).

## Consequences

sdk/README.md ("Two ids", "A stall's mcp_id is of its episode") states the ids for users.

## Where

- sdk/src/tensorquill/mcp_lookup.py
