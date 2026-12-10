# The freshness block says when the judgment does not cover the newest stored step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

CLI-10, lane AD1. Names as in `runs.py`'s rows.

## Decision

`evidence["freshness"]` = `{"current": false, "judged_to_step", "records_to_step", "why"}`, present only when the judgment does not cover the newest stored step under the thresholds in force. `records_newer`: the store holds steps the last judgment does not cover; the last result is shown as it is and the state is not made unknown. `thresholds_changed`: made under other thresholds; nothing carried over, state unknown. `nothing_judged`: steps stored and none judged; state unknown. A report that is not current but at the stored place (e.g. torn for a moment, nothing stored since the last current one) gives no block.

## Consequences

`freshness_block`'s docstring points to this record.

## Where

- sdk/src/tensorquill/evidence_status.py
