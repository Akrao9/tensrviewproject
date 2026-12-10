# Update size is computed from Adam's own moments after the step, one parameter at a time, on the device

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Adam's update to a parameter, without weight decay, is lr * m_hat / (sqrt(v_hat) + eps): torch/optim/adam.py's single-tensor, foreach and fused paths all apply `step_size * exp_avg / (sqrt(exp_avg_sq) / sqrt(1 - beta2**t) + eps)` with `step_size = lr / (1 - beta1**t)`, and amsgrad reads `max_exp_avg_sq` for the second moment. Adam leaves a parameter without a gradient alone, so its state is the last step's that had one. Under a loss scaler the fused step takes its count back when it skips.

## Decision

Both moments are read from the optimizer's state after the step, so nothing is kept of the weights. One parameter at a time; the only temporary is one tensor of that parameter's size; every value stays on its device, so no sync is added. A parameter with no `.grad` is skipped. Off the fused and capturable paths the step count is on the CPU, so bias corrections are plain numbers computed once per count, and m / (sqrt(v) / root + eps) is computed as root * m / (sqrt(v) + eps * root), one pass fewer. On the device (fused, capturable) it is tensor arithmetic, so nothing is synced, with the count clamped to at least 1 since 1 - beta**0 would divide by zero. Under FSDP2 the moments are DTensors and each rank reads its own shard (`unwrap_local`), as `record_grads` and `_record_weights` do: a rank's `update_rms` is the RMS over the rows that rank holds (weighting each rank's square by its element count gives the whole one's); a rank whose shard is empty reads nothing for it. A complex moment is read as its real pairs. An unreadable state, or no memory for the temporary, never ends a training step: it is said once and that optimizer is not read again.

## Consequences

The update-size rule compares a rank's records only with that rank's own, against its total gradient norm, which `grad_norm` also takes over its shards. What `clip_grad_norm` holds under FSDP2 was not checked.

## Where

- sdk/src/tensorquill/capture.py
