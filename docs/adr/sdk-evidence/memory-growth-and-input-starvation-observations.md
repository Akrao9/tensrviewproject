# A rise in allocated memory and a starved input are observations: listed with their numbers, and never making a run unhealthy on their own

Status: accepted. Dec 13, 2026. Supersedes the class `anomaly` that `memory_growth` and `input_starvation` had from Nov 16, 2026. Follows [grad-spike-an-observation.md](grad-spike-an-observation.md), made the same day.

## Context

An audit of the 39 incident kinds on Dec 13, 2026 found that these two claim a risk or a cost, not a failure:

- `memory_growth` fires when the CUDA allocator's `allocated` rose at each of six readings in a row, by at least 5% and 64 MiB. Allocated memory also rises in healthy training: compilation, shapes that grow (a longer sequence, a larger batch), and state made lazily on first use (an optimizer's moments, a cache). A rise alone cannot tell those from tensors kept across steps by mistake, so it cannot establish a leak, and it says nothing about whether the run is computing the right thing.
- `input_starvation` fires when, over 20 steps, the median share of the step spent waiting for data is 0.3 or more, or has risen 0.2 above the first window's. A slow data loader costs throughput: the device waits. Training on the batches it does get stays correct.

The run state treats an `observation` as context that claims no failure: it is listed under the reason `observations`, whose state is `healthy`, and never makes the state worse.

## Decision

- Both kinds' class is `observation` in the three tables together: `INCIDENT_CLASSES` in `sdk/src/tensorquill/evidence_kinds.py`, `INCIDENT_CLASSES` in `server/src/watchdog.rs` and `KIND_CLASS` in `server/ui/js/logic/kinds.js`. Each row stays in its place.
- Nothing of either rule changes: `MEMORY_GROWTH_READINGS`, `MEMORY_GROWTH_BYTES`, `MEMORY_GROWTH_FRACTION`, `INPUT_WINDOW` and the share and rise thresholds, the incidents' fields (the measured rate `bytes_per_step` and `steps_to_total` included), their steps and their `proven` rows are as they were. Both are still listed in every reader: the evidence, the summary (under "By class: observation"), `runs`, `compare`, the MCP tools, the judge's reports, the server's catalog and the page.
- Compute at risk passes over them, as over every observation but a stalled job and a silent rank (`no_compute_at_risk_kinds`, derived from the table, so nothing else changed for it): a run whose only incidents are these has no compute at risk, and one with others counts from the first of those.
- The trigger of `--watch` fires on the classes it fired on. These two now fire only when named with `--fire-kind`, as any other observation does; `--fire-anomalies` no longer takes them in.
- No PROTOCOL change, for the reasons given for the gradient spike: the judge's reports and the intake carry nothing new, and the server classes its run state from its own table.

## Consequences

- Accepted: a run whose only incident is a memory rise or a starved input reads `healthy` (or `degraded` for a check not made) with one observation named, its numbers and step unchanged.
- No other kind is sure to catch an out-of-memory failure or a loader that stopped. These are judged apart, each only where it is configured and available, and keep their classes: `memory_pressure` (reserved memory at 95% of the device, an observation) and `allocator_retries` (allocator retries or caught out-of-memory errors, an observation), both from `system=True` as `memory_growth` is; `memory_imbalance` (an observation, in the all-ranks view only); `data_stalled` (an invariant: steps advancing with no new batch, from `session.watch_loader` or `session.data`); and `job_stalled` and `rank_silent` (observations, only where a server watches the run). A process that ends records nothing more. A reader checks `kind_checks` for which of them were checked on the run before concluding that nothing else happened.
- A run with an invariant or an anomaly beside either is `unhealthy` for that kind alone, with the observation listed beside it.
- Replayed before and after on CPU (Dec 13, 2026): 20 steps that each spent 40% of a 1 s step waiting give `input_starvation` at step 19, and six readings rising 20 MiB each from 1,000 MiB give `memory_growth` at step 5; both read `unhealthy` before and `healthy` after, with the same incident at the same step. The other cases of that replay and the recorded runs read as before. The eight golden record sets that hold either kind (`sdk/tests/golden/system-*.json`) changed only in the incident's `class` and the `run_state`: seven went from `unhealthy` to `degraded` (five, with NVML not checked) or `healthy` (two), and `system-300-steps` stays `unhealthy` for its `hardware_errors` alone.
- An evidence file written before this change keeps the `run_state` it was written with until it is written again from the records. A server binary of protocol 8 built before this change still calls both kinds anomalies, so its `watchdog.json` reads such a run `unhealthy` while the SDK's readers do not: run the SDK with a server built from the same tree.
- An agent reading the evidence reports either kind with its numbers and does not call the run failed for it alone (`sdk/AGENT_INSTRUCTIONS.md`).

## Where

- sdk/src/tensorquill/evidence_kinds.py (`INCIDENT_CLASSES`), server/src/watchdog.rs (`INCIDENT_CLASSES`), server/ui/js/logic/kinds.js (`KIND_CLASS`)
- sdk/tests/test_incident_classes.py, sdk/tests/test_trigger.py, server/src/watchdog/tests.rs, server/tests/page/logic.test.mjs
