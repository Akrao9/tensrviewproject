# One SDPA wrapper and one eager stance serve every open probe in the process, installed by the first and removed by the last

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The probe reads attention by replacing `F.scaled_dot_product_attention`, one attribute for the whole process. The compiler's stance is also the process's (`torch._dynamo.eval_frame._stance`, a module global in PyTorch 2.6 and later). Two probes that closed in the order they opened used to leave the process on `force_eager`.

## Decision

While any probe is open one wrapper is installed: made around the function then in place when the first probe opens, taken out when the last closes (`_open_probe`). It reads a call only on a thread with a probe open, the newest one there, and only while it is the installed wrapper; any other call goes straight to the function it wraps with its arguments. A wrapper that something else wrapped in turn is left in place when its probes close and from then on only passes calls through, so a later probe's wrapper, made around that chain, never calls itself. The stance is set by the first probe to open and put back by the last to close. On close, the newest entry for the state is removed, since probes on one thread close in reverse order.

## Consequences

Probes on several threads, or nested on one, leave the process as it was once all close.

## Where

- sdk/src/tensorquill/probe.py
