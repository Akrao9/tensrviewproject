# The pinned flush copies only the session's device; a part on another device is read with a blocking copy

Status: accepted. Dec 10, 2026.

## Context

`init(pinned_flush=True)` packs the parts of a block that are on the session's device into one staging tensor and copies it to pinned host memory on a copy stream, so the training thread does not wait (`Session._launch`, pinned-flush-design.md). A part on another device is read at once with `_cpu_copy`, a blocking `.cpu()`. Such parts are those not taken from the ring: values logged as tensors (`_scalars_gather` stacks them per device), a loss scaler's values, an optimizer's step counter after a load (`_checkpoints_gather`), a batch's token counts held on its device (`_data_gather`). On a model split across GPUs (a loss logged on the last stage's GPU) the training thread then waits at each flush for that device. PyTorch's CUDA notes (2.15, "Asynchronous execution") say PyTorch "automatically performs necessary synchronization when copying data between CPU and GPU or between two GPUs", and its tutorial on `pin_memory()` and `non_blocking` says: "If non_blocking=False (default), a cudaStreamSynchronize will be called after each and every cudaMemcpyAsync, making the call to to() blocking in the main thread."

A copy per device was considered: a `_CudaCopies` for each other CUDA device, each with its own pinned buffers, staging tensor and event, all settled on the writer. The documents describe what it would rest on. `Tensor.copy_` (2.15): with `non_blocking=True`, "if True and this copy is between CPU and GPU, the copy may occur asynchronously with respect to the host", and "When non_blocking is True and the copy is issued on a non-default CUDA stream, the caller is responsible for proper cross-stream synchronization". The CUDA notes: a stream "belongs to a specific device", "each device uses its own “default” stream", "once you pin a tensor or storage, you can use asynchronous GPU copies", and "when using non-default streams, it is the user’s responsibility to ensure proper synchronization". The tutorial: for a copy from the device, "the user must make sure that a device synchronization is executed before the data is accessed".

## Decision

Not made. That branch runs only with a part on a second CUDA device. CPU builds of PyTorch have `cpu` and `meta` (no values) only, `_pinned_backend` refuses any device that is not CUDA, and no GPU was at hand, so no test could run it: a stand-in that reports a second device covers the bookkeeping, not the ordering on that device (the copy stream waiting for the stream that made the value), where a mistake gives records read before their copy landed, with nothing to say so. The single-device path has been run on a GPU (both pinned-flush lines of `examples/pinned_flush_check.py` on an A100, sdk/README.md); a copy per device has not. The limit is stated in sdk/README.md and held by a test.

## Consequences

With `pinned_flush=True`, a flush on a model split across GPUs still waits on the training thread for each other device that holds a part of the block; records are the same either way. Making the copy per device needs a run of `pinned_flush_check.py` with a model split across two GPUs.

## Where

- sdk/src/tensorquill/capture.py (`Session._launch`)
- sdk/src/tensorquill/capture_transfer.py (`_cpu_copy`, `_CudaCopies`)
- sdk/tests/test_pinned_flush.py (`test_a_part_on_another_device_is_read_on_the_training_thread_with_a_blocking_copy`)
