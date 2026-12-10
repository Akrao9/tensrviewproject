# compare checks each input whole before reading: every record placed, and every run ID from every row before resolution

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

WAVE_AF_CONTRACT.md section 1 and WAVE_AE_CONTRACT.md section 5. The author: "If either input itself contains multiple run IDs, return no_answer and identify the side and IDs".

## Decision

Every record, whatever its rank, is checked (`identity.check`) before any is read; one that cannot be placed in a rank, attempt and step refuses the input. Every run ID of the rank's rows is collected from every row, not its first and last, before any row is resolved away; "" stands for a row that names none. An input of more than one run ID is not one run, whatever the other input is: no answer, naming the side and IDs. Each input is checked on its own, over every row of the rank, so two clean inputs of different run IDs are still compared. A row with no run ID is of no named run (null in `several_run_ids`) and joins only rows that have none, as `check_one_run` reads it.

## Consequences

A mixed input cannot hide a second run ID in rows that resolution would drop.

## Where

- sdk/src/tensorquill/divergence.py
