# A registered model found inside another registered match is dropped, so an alias does not make the search ambiguous

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

_find_registered_module walks named_children in definition order and stops at a match. An alias to an inner module (for example `self.model.model`) defined before `self.model` is met first and recorded as a second match.

## Decision

When more than one match is found, any match that is a descendant of another match is filtered out before deciding the result is unique.

## Consequences

Without the filter, such a LightningModule would read as having two distinct registered models and routers="auto" would not be set.

## Where

- sdk/src/tensorquill/lightning.py
