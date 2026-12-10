# Each judged rank's thresholds are listed only when they matter, and a rank judged under thresholds not in force is not carried over

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane AD1. Ranks may be judged by their server's report or by the detectors here, each with its own six thresholds.

## Decision

The thresholds are listed, as `build_evidence` lists its own, only when one is not the default or the ranks differ, so a run judged at the defaults throughout reads as it was. One judge judges a run, so the thresholds agree unless it was restarted with other ones and some ranks have not been judged again since. A rank whose server judges by other thresholds since its last current report does not carry that result over and is not judged until current. A rank whose report was made under thresholds other than the reader gives (`other_thresholds`) was judged, under thresholds not in force: `thresholds_changed` is said beside the state. In the same spirit, the `watchdog` block with the rows the server dropped and the batches it refused appears only when the status holds such counts (L22, lane AD1), so the evidence of a run that dropped and refused none is unchanged.

## Consequences

Evidence for ordinary runs stays as it was; a threshold change is never hidden.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
