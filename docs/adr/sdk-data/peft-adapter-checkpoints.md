# peft adapter checkpoints are matched to the adapter that holds them, following peft's own naming and folder layout

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane H1, round 3 added adapter checkpoints. peft 0.22.0 saves DoRA's magnitude as `...lora_magnitude_vector`: `LoraModel._get_adapter_state_dict` takes `.weight` off. A sparse tensor has no data pointer, so `data_ptr()` raises (AUDIT B-18). One base model is named by a hub name in one place and a local path in another. `save_pretrained` writes a non-default adapter into a folder named after it.

## Decision

A saved name ending `lora_magnitude_vector.<adapter>.weight` maps to `...lora_magnitude_vector`. The search for which adapter's storage a checkpoint's tensors share runs inside a try, so a sparse tensor (or a model that cannot be walked) gives no answer instead of raising. The adapter config identity keeps `base_model_name_or_path` in its hash but does not list it among the keys that differ. A folder load whose folder name is a non-active adapter of the model marks `adapter_folder`.

## Consequences

An adapter checkpoint is compared against the right adapter and a hub-versus-path base name is not reported as a difference.

## Where

- sdk/src/tensorquill/data.py
