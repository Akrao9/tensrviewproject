# A report keeps the two not_checked entries the retired Rust report always listed

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server never has PyTorch Flight Recorder dumps or TrainCheck results: they stay on the training nodes and `python -m tensorquill` reads them. The retired Rust detectors' report always listed both in `not_checked`, in its words.

## Decision

Each report the judge makes appends `_SERVER_NOT_CHECKED` (flight_recorder for collective_hang and collective_desync; traincheck for traincheck_violation) unless an entry of that check is already there, so a report keeps the format. Readers leave them out (`_report_evidence`, the server's run state).

## Consequences

History: the entries and their words come from the Rust report, retired Nov 30, 2026.

## Where

- sdk/src/tensorquill/judge.py
