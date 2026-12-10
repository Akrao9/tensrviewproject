# An incident's sentence is the report's own; the page writes no kind's sentence

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The judge's report carries a `sentence` for each incident, the line the command line prints. The status's liveness and cross-rank incidents carry none.

## Decision

incidentSentence uses the report's sentence when there is one, else the kind's name and the fields that locate it: its steps, what it names and, for one of no single rank, its ranks. No kind's sentence is written in the page. A report's sentence is cut to SENTENCE_CAP (1,000) characters on the page; the intake takes longer ones as they are.

## Consequences

The words of an incident stay the SDK's, so the page and the CLI say the same thing.

## Where

- server/ui/js/logic/incidents.js
