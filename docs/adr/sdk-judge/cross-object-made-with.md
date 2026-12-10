# The cross-rank object's made_with mark carries a version per feature, so an object made before a change is made again once

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

At the first look a run whose stored object's mark differs from what this judge would make is made again.

## Decision

`made_with` holds `drift_tolerance`, `duplicate_window` and three version numbers. `columns_not_read` is 8: the object says which ranks' columns could not be read (1, since Nov 30, 2026); withholds a drift only where its comparison needed a row not read (2) and lists the steps such a row left not compared (3, both since Dec 1, 2026); withholds a drift from a gathered spread as one from observations (4, Dec 1, 2026); withholds one from spreads only where none read with no scope is over the tolerance and never one from scoped spreads (5); raises one with no scope with only the parameters a row read puts over the tolerance and marks the legacy entries of rows not read alone (6); lists every spread over the tolerance on a row not read, its scope possibly lost (7); gives a row not read no judgment of its own in `legacy` and bounds its rank's spreads not raised (8, all Dec 1, 2026). `numerical_settings` is 2: the step entries compare the ranks' numerical settings and a drift names them (1, since Dec 1, 2026), held once in the object's `settings` table the step entries point at, with `bitwise_expected` in it (2, since Dec 1, 2026). `activation_compare` is 1: the object carries the ranks' activations compared under `replica.probe` (since Dec 1, 2026).

## Consequences

Raising a number when the object's content changes makes every stored object of the older form be made again once.

## Where

- sdk/src/tensorquill/judge.py
