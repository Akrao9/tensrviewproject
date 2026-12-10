# Stopped ranks' stacks are grouped by function, normalized file and, for the job's own frames only, line, over the whole kept depth

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

For the all-ranks view's `stopped_stacks`. The heartbeat keeps at most `flight.STACK_FRAMES` frames of the main thread, innermost first, and only a path's last 200 characters.

## Decision

"The same stack" means the main thread's kept frames compared frame by frame on: the function name; the file, as the path after the last `site-packages/` or `dist-packages/`, else its base name (ranks on other hosts may have other install prefixes and checkout folders); and the line, for frames of the job's own code and TensorQuill's only, not a library's or Python's (in the job's code two lines are two different calls, a `loss.item()` and a `barrier()`, while a library's line numbers differ between versions and a job's hosts may not share a patch release). The whole kept depth is compared, not the innermost few frames: two ranks in the same collective reached from different places (forward vs optimizer step) are a mismatch worth seeing, and outer frames all ranks share never split a group. A stack deeper than the kept depth is compared on what was kept. Other threads are left out: their frames are cut to four and they differ by timing (the NCCL watchdog, pin-memory threads). An odd group is one rank, or at most STACK_ODD_SHARE (0.25) of the ranks with a stack.

## Consequences

Cost: two ranks blocked at two lines of the same library function, reached the same way, are one group. Measured Nov 18, 2026 on `thread_stacks`, 12 samples each: a main thread in a `queue.get(timeout=...)` loop, `Event.wait()`, an `Event.wait(timeout)` loop and a `time.sleep` loop each kept one line in every sample, so lines are not dropped because waits move; they did not.

## Where

- sdk/src/tensorquill/evidence_liveness.py
