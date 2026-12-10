# An explicit replica gather first exchanges a fixed-shape row so every rank gathers or skips alike and none waits alone

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

L26, the author's decision 1 of Nov 20, 2026. An explicit gather (`replica_spread`, `Session.record_replica_spread(group)`) is a collective: if ranks entered it with unequal shapes, or one rank skipped it, the others would hang. PyTorch's DDP all-gathers each rank's parameter count before it compares shapes (`verify_params_across_processes`, `reducer.cpp`) for the same reason.

## Decision

Each rank first exchanges one int64 row of `_ROW_WIDTH` (6 + 240) whose shape never depends on the inputs: [0] the exchange's version, [1] how many parameters it compares, [2] its table's width (fingerprint columns and the code column), [3] its table's device type (index in `_DEVICE_TYPES`, 0 for another), [4] 1 when its own check (`_gather_problem`) says it cannot gather, [5] how many bytes of that check's text follow, then the text's UTF-8 bytes one to an element. Then every rank gathers or skips, all alike, each saying the same why. The layout never changes: a new field is a new version, and a rank that sees a version it does not know skips with every other rank. The row goes on the first device type in `_EXCHANGE_DEVICE_TYPES` (cpu, cuda, xpu, hpu, npu, mtia) the group has a backend for; backends are the same on every rank, so all pick the same. A rank with no parameters still takes part, saying it compares nothing, so a peer that does compare skips instead of waiting alone, and then raises. Why a parameter is not read travels as a code in the table's last column (0 read; code i is `_UNREAD[i - 1]`); all but the last two are judged from device, layout and type alone, which hold no values, so no rank reads data to decide them; the codes travel between ranks, so a new one is only ever appended.

## Consequences

Unequal inputs never reach a collective of unequal shapes, and no rank is left waiting in the gather.

## Where

- sdk/src/tensorquill/distributed.py
