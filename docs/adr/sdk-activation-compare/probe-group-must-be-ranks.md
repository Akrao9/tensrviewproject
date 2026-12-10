# A probe record's group is read only when it is a list of integer ranks

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The group comes from a rank's record and is used inside a tuple key of the compare's cells; unhashable or mixed members would raise.

## Decision

`group` becomes a tuple only when it is a list or tuple whose members are all integers and not bools; anything else is read as no group, `()`.

## Consequences

A malformed group never stops the judge; its steps are keyed under the empty group.

## Where

- sdk/src/tensorquill/activation_compare.py
