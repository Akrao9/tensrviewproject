# A scalar-only record is never a rank's step and names or cuts no attempt

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Scalar-only records (a value logged with an explicit step) share the records file with training records (WAVE_AL_CONTRACT.md section 4.6).

## Decision

Every reader in the runs listing passes scalar-only records over (`is_scalar_record`): in the attempts each rank names in a file's last megabyte (`_attempts_by_rank`), in a rank's last step from the tail (`_steps_by_rank`), in a rank read across files (`_rank_across_files`, where it is no step and cuts no attempt), and in the scan (`_scan_block`), where a parsed scalar-only line adds no attempt key. Only the training records' attempts are resolved.

## Consequences

A scalar-only record after the last training record does not move a rank's last step or start an attempt.

## Where

- sdk/src/tensorquill/runs_ranks.py
- sdk/src/tensorquill/runs_scan.py
