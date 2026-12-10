# The cross-rank activation compare seeds the global generators inside the probe's fork, on every device the model holds

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With `replica_probe=True` every rank runs the same probe batch through the same weights, and each watched block's whole output is signed as a replicated parameter is (`fold64-v1`), with two numbers for a reader. A forward that draws random numbers must draw the same ones on every rank. AUDIT B-18: forking only the devices of the compare missed frozen parameters' and buffers' devices, and `torch.random.fork_rng` forks one device type a call.

## Decision

The process's global generators are seeded with `REPLICA_PROBE_SEED` (0) inside the probe's fork: PyTorch's CPU generator and the CUDA ones of the devices forked, Python's `random`, and NumPy's global generator when NumPy is already imported. The CUDA generators forked are those of every parameter's and buffer's device, frozen ones too, plus `devices` (which alone still says where the compare ran). When any is on MPS, MPS is forked by a second `fork_rng(device_type="mps")`. The fork puts training's own state back afterwards.

## Consequences

A generator the model holds itself (a `torch.Generator` or a NumPy `Generator` made and seeded per rank) cannot be reached: a forward that draws from one computes different outputs on each rank.

## Where

- sdk/src/tensorquill/probe.py
