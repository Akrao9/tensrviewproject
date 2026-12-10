# routers="auto" is resolved from the registry at planning, before any hook, without calling the model

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane SR2 added `routers="auto"`: routers found from the registry by the model's exact class and its configuration.

## Decision

`_plan_session` calls `_router_registry.resolve(model)` before any hook is registered; nothing in the model is called. Only this option reads the registry, so a run that does not pass it plans exactly what it planned before.

## Consequences

A run without `routers="auto"` is unaffected by registry changes.

## Where

- sdk/src/tensorquill/capture_options.py
