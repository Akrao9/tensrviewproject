# A layout is chosen when its router, of its exact class, is in some configured layer, so a misfit layer is refused by name

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An entry lists layouts, newest first. The module docstring words the rule as "the layout whose first router is present with its exact class".

## Decision

`resolve` takes the newest layout whose router, of its exact class, is present in any layer the configuration gives a router. Every layer that then does not fit is refused by its own name, whichever layer it is.

## Consequences

A model with one odd layer keeps its other routers counted; the odd one is named in `refused` with its reason.

## Where

- sdk/src/tensorquill/router_registry.py
