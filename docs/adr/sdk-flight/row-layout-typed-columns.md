# The row layout: typed columns, extra_json for everything else, and the null rules that make a row give its record back

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A JSONL step record becomes one Arrow row of flight_schema() (protocol 5's typed columns, WAVE_AL_CONTRACT.md sections 1 and 2, section 1.2 for the struct maps; D3). The row must give the record back exactly.

## Decision

_FIELDS maps a JSONL key to its Arrow column and converter. A value that does not fit its column's type, and any key not listed there, travels in `extra_json`, so no field is ever dropped; for the maps of _SPLIT only the entries their column cannot hold do (wave AJ). `layers`, `moe_stats` and `probe` are listed in _FIELDS but are converted by _structs and _split_probe, never by the converter named there, and read back by _structs_back and _probe_back. Capture always writes `ts` and `grad_norm`, as null when there is no value, so a null column of those two (_ALWAYS) reads back as a present None; every other null column reads back as an absent key. The struct maps keep their fields in the capture's order (capture.py STATS, _router_stats), with LAYER_FIELDS and MOE_FIELDS and the fields that are Int64; readers look a field up by name, so a field added later (a router's `token_entropy`) is absent in an older part and needs no row version. The `attempt` column holds 0 for rows written before attempts.

## Consequences

Changing the converter listed for layers, moe_stats or probe changes nothing; a field added to a struct map needs no new row version. The capture names the comment cited as `capture.py` STATS and _router_stats are now defined in capture_stats.py and capture_routers.py (capture.py still gives them).

## Where

- sdk/src/tensorquill/flight_rows.py
