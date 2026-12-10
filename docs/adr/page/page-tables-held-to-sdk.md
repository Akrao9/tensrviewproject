# The page's kind tables mirror the SDK's and are read as text by pytests; a proven label is never guessed

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The page carries tables of the SDK's facts: each incident kind's class (evidence.INCIDENT_CLASSES) and how each kind's rule has been proven (kind_support.KIND_PROVEN, given on each incident of a judge's report as `proven`).

## Decision

logic/kinds.js holds KIND_CLASS and PROVEN_LABELS as object literals that two pytests read from the file as text (sdk/tests/test_ui_page.py for KIND_CLASS, sdk/tests/test_kind_support.py for PROVEN_LABELS), each holding them equal to the SDK. KIND_CLASS is used only where an incident carries no class of its own: the cross-rank and liveness incidents of a run's status. The proven label is read only from the incident's own `proven` key: an incident without it (a report from an older judge, the status's liveness and cross-rank incidents) or with a value the page does not know gets no label, never one guessed from its kind.

## Consequences

The two literals must keep the shape the pytests' regular expressions find (`export const NAME = {` ... a line `};`). A new kind or proven value is added on both sides.

## Where

- server/ui/js/logic/kinds.js
