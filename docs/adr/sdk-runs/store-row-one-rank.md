# A one-rank store run's row reads that rank's own evidence from its report, with no part read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

For a store run of one rank the row names the rank; the counts were that rank's own evidence before the all-ranks view said what was checked.

## Decision

With one rank the row's state and incidents come from the all-ranks view, and the row names the rank. The kinds checked come from that rank's evidence as the watcher builds it from the report and the status (`_report_evidence`): the report's values (the judge's, received by the server) for the kinds it covers, and this reader's own for the rest (traincheck and flight recorder, which the report lists as not checked). No part is read for it, except the newest when a stuck collective has to be dated against the last step (`_report_evidence`). The rank is the judged rank, or else one judged up to its capture's stop (`judged_to_stop_ranks`), which was judged on the steps it stored (Dec 4, 2026).

## Consequences

The row's `kinds_checked` carries the rank. History: the comment called the report's values "the server's own values for its kinds", wording from before Nov 30, 2026, when the server still ran detectors; the report is now the Python judge's.

## Where

- sdk/src/tensorquill/runs_rows.py
