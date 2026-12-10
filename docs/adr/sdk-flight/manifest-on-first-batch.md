# The run manifest rides on the first batch of rows of each stream of rank 0

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server writes `runs/<run_id>/run.json` from the run manifest (`manifest.py`). A batch's metadata has a size limit.

## Decision

The manifest is given on rank 0 only. It rides on the first batch of rows of each stream (not on the empty batch that asks for the store). A copy too large for a batch's metadata goes without its config, or not at all (`manifest_to_send`); what was left out is said, never raised (see sender-messages-never-raise), and the local file has all of it.

## Consequences

Each new stream of rank 0 sends the manifest again on its first batch of rows.

## Where

- sdk/src/tensorquill/flight_sender.py
