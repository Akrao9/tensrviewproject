# routers="auto" keeps router-only capture even when no router is found

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With no `capture=` given and no mode from the environment, the mode is chosen from `routers`.

## Decision

`routers="auto"` selects router-only capture even when the registry finds no router: full activation and gradient debugging is never silently turned on when the user opted into routers.

## Consequences

A model where auto finds no router records no activations or gradients.

## Where

- sdk/src/tensorquill/capture.py
