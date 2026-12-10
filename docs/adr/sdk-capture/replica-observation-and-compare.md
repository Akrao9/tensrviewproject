# The replica observation uses only the rank's own parameters, and the cross-rank activation compare runs only with full coverage on probe steps

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Contract section 1 set out the replica observation. A frozen parameter, or one `replica_params=` does not select, may differ between ranks unseen.

## Decision

The observation is written on each scheduled step by a session given a replica group, from this rank's own parameters, with no collective and no store. The group's global ranks are read at init, on the host; a group whose ranks cannot be read (a stand-in object, a rank outside it) gets no observation, said once. The compare (`replica_probe=True`) runs on each probe step (`_probe`), with that step's observation made whether or not it is due (`_commit`). On a sharded model the probe is off and so is the compare, and the first record says why (`_compare_off`); without a probe or a readable replica group it is said once at init and nothing is written. The coverage is read once at init from the parameters' identities and carried on the record (`parameters`); the compare is made only when it covers every parameter.

## Consequences

No collective is added to training by the observation.

## Where

- sdk/src/tensorquill/capture.py
