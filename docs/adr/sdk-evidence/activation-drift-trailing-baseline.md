# activation_drift compares the last ACT_RECENT records with the ACT_WINDOW before them, never using a module's first ACT_WINDOW records

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Rule source: the rules contract, part 2.

## Decision

Drift is judged on a trailing baseline: the median of the last ACT_RECENT records against the median of the ACT_WINDOW records before them, for `std` and for `abs_max/std`. It starts from the record whose baseline holds none of the module's first ACT_WINDOW records, so a module needs `ACT_DRIFT_NEEDS = 2 * ACT_WINDOW + ACT_RECENT` records: its first ACT_WINDOW, then the ACT_WINDOW of the baseline, then ACT_RECENT more. The robust score is over the same ACT_WINDOW values as the baseline.

## Consequences

Nothing about drift can be reported before a module's ACT_DRIFT_NEEDS-th record, which `RECORDS_NEEDED` and `kind_checks` reflect.

## Where

- sdk/src/tensorquill/evidence_activations.py
- sdk/src/tensorquill/evidence_common.py
