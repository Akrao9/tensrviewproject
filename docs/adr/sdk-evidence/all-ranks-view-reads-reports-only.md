# The all-ranks view reads each rank's report and the run's status only, runs no detector, and never counts a rank without a current report as clean

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`watch(run_folder, rank="all")` writes one evidence file for every `rank=<n>` folder of a run in a server's store. Provenance: contract 8.

## Decision

It reads what a single-rank watcher reads for every rank: the rank's `incidents.json`, the name of its newest part (`read_server_report`), and the run's `watchdog.json`. It reads no part and runs no detector in any state. A rank whose report is not current is listed as unknown with its state and reason and never counted among the ranks with no incidents; a report that is not current is shown under `last_report`, true when written and saying nothing of what came after, apart from current ranks, never as the rank's incidents. The ranks' replica observations are read from the status's result and no part is opened for it. Memory imbalance is computed in the view itself, because it is cross-rank and each rank's report carries its latest memory reading. The one exception, shared with the single-rank watcher: when `flight_recorder` finds a stuck collective in complete dumps, the newest stored part is opened once to date the dump against the last recorded step.

## Consequences

History: the comment at evidence_all_ranks.py:1364 said the replica observations are "compared by the server"; since the Rust detectors were retired (Nov 30, 2026) the judge compares them and the server stores the result in its status.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
