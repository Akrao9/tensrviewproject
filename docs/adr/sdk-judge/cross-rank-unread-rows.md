# How rows whose extra_json or data_json the store's reader could not read count in the cross-rank comparison

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The ranks' comparison of observations reads every row of every attempt: a launch is kept by the first attempt that names it, and a later attempt's rows are read to be set aside. A gathered spread's scope travels only in extra_json, and a row whose extra_json was not read may have had its typed spread replaced. The batches compared are those of the rows that count after attempts are resolved.

## Decision

extra_json not read on any row counts (`RankCross.reached` notes it on every record). data_json not read counts only on resolved rows, since a row a later attempt replaced changes nothing the comparison reads; the whole-rank reader keeps such a row slim with its mark so it is counted only if the row counts once attempts are resolved. The not-read mark is carried into the replica part so a spread on such a row raises nothing itself and is listed through `_ReplicaObservations.unread_over`. `_hold_back` withholds a drift from observations whose comparison needed a row not read; it does not withhold a drift from gathered spreads, because the comparison raises one only from rows read (a row not read has no scope and puts nothing over the tolerance) and lists what such a row's typed spread puts over under `not_raised` itself, with its `legacy` entry. Each rank keeps each attempt's lowest unread step and the set of unread steps as they are noted, so the check costs a constant per rank however many rows.

## Consequences

No drift is raised or cleared on data the reader could not read; the cost of the check does not grow with the number of unread rows.

## Where

- sdk/src/tensorquill/judge.py
