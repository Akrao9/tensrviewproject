# Under FSDP1 the expert count is read from the module only when FSDP1 manages or flattens it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Under FSDP1 sharding a router's `weight` can be flattened to 1-D or be empty, so its row count is not the number of experts.

## Decision

`_rows` takes the weight's first dimension when it is 2-D; otherwise, only when the module is FSDP1-managed (`_is_fsdp_managed_module`) or the weight is `_fsdp_flattened`, it reads the module's own `out_features` or `num_experts` (a positive int).

## Consequences

Outside FSDP1, a weight that is not 2-D gives no row count (`_rows` returns None).

## Where

- sdk/src/tensorquill/router_registry.py
