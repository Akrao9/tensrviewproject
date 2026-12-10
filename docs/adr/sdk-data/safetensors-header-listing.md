# A checkpoint folder's tensors are listed from .safetensors headers alone, bounded, and anything untrusted is refused, never raised

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A folder load (`checkpoint_files`, as the Hugging Face Trainer and Accelerate's `save_state` write) holds the model's weights in `.safetensors` files: `model.safetensors`, Accelerate's `model_1.safetensors` for a second prepared model, or `save_pretrained`'s shards `model-0000k-of-0000n.safetensors` listed by `model.safetensors.index.json` (its `weight_map`, tensor name to shard file). A `.safetensors` file starts with N, an unsigned little-endian 64-bit integer, then N bytes of UTF-8 JSON `{name: {"dtype", "shape", "data_offsets"}}` with `__metadata__`, which is not a tensor; the tensors' bytes follow. The format caps N at 100,000,000: the `safetensors` package refuses a larger one. The largest real headers are a few MB (a model of about 100k tensors).

## Decision

Only the 8 + N header bytes are read, with plain reads, the `safetensors` package not imported; no tensor byte is read, so no tensor's data is needed or checked (`data_offsets` are not read). Pickled weights (`.bin`, `.pt`) are never opened. `SAFETENSORS_HEADER_CAP` is the format's 100,000,000. Since the headers are read on the training thread at a load, all header bytes at one load (every file's N and each index's size together) are bounded by `FOLDER_HEADER_BYTES`, 32 MiB, much lower than the format allows. Anything that cannot be trusted is refused, never raised: the load reads as a folder always has (`why: "folder"`) with `refused`, the reason, and `file`.

## Consequences

A hostile or broken folder cannot make a load read gigabytes or execute pickled code; training is never stopped by it. The comment at data.py read: "Header bytes read at one load, every file's N and each index's size together. The format allows 100 MB per file; read on the training thread at a load, a folder's JSON is bounded much lower. The largest real headers are a few MB (a model of ~100k tensors)."

## Where

- sdk/src/tensorquill/data.py
