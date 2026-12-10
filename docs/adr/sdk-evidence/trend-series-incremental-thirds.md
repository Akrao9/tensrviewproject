# _TrendSeries keeps its thirds sorted between calls and sorts them again after a cut-short call or many new points

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Measured on an M1 Pro, Nov 30, 2026, random values: taking new points in one at a time costs as much as sorting again at about 300 new points of 6,500 (0.32 ms), 480 of 65,000 (4.0 ms) and 650 of 650,000 (52 ms); one at a time, 8,125 new points of 65,000 took 81 ms against 4.6 ms sorted again.

## Decision

`made` is set to None before any work, so nothing is kept unless the call ends: an error (KeyboardInterrupt too) anywhere after that line leaves `made` None, and the next call sorts the thirds in again from the points. The thirds are sorted again, one sort each, when a call before was cut short, or more than 400 points, or more than an eighth of the series, came since the last call; otherwise new points are taken in one at a time with bisect.

## Consequences

An interrupted call cannot leave half-updated thirds behind, and a large batch of new points costs one sort.

## Where

- sdk/src/tensorquill/evidence_trends.py
