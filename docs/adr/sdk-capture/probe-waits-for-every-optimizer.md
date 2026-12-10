# The newest step's probe runs again once every optimizer of its iteration has stepped, restoring the buffers it clears

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The probe runs when the lead ends the step, before any follower optimizer is known.

## Decision

When the first follower steps, the probe is marked owed (`_probe_owed`) and run again once every optimizer of the iteration has stepped: at the lead's next step, or in `_commit` before the next step becomes the newest; later probes wait. Because the next iteration's forward may already be filling the buffers the probe clears after it runs, those buffers (activations, counts, entropy) are copied first and put back as they were, versions included.

## Consequences

The probe sees the weights after every optimizer's update, and the next forward's statistics are not lost.

## Where

- sdk/src/tensorquill/capture.py
