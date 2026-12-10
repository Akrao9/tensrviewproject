# The replica verdict is the fingerprints'; signatures and numerical settings are evidence only

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Contract 4a. The ranks' numerical settings are read by the capture; `bitwise_expected` reads three named settings besides "no setting differs", named as `manifest._TORCH_SETTINGS` names them.

## Decision

The ranks named in a `replica_drift` incident come from the fingerprints' reading only; the signatures' reading stays in the result's `attribution`. The settings are compared on a step whose fingerprints drift or signatures differ, or whose settings differ, in `_compare_one_group`, so a judge's kept facts of a final step hold them too; no verdict reads them. An incident reads them through the object's table from its step entry; an object made before settings were compared has none and the incident says nothing. `_DETERMINISTIC_SETTING`, `_WARN_ONLY_SETTING` and `_BENCHMARK_SETTING` must equal the manifest's names.

## Consequences

A settings difference never raises an incident by itself.

## Where

- sdk/src/tensorquill/evidence_replica.py
