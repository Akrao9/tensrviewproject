# The clip_grad_norm_ wrapper lists the parameters first, detects nested wrappers, and on the last close restores only names it still holds

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

TensorQuill replaces `torch.nn.utils.clip_grad_norm_` while a session is open. `clip_grad_norm_` turns a generator into a list itself. Code can keep a reference to the wrapper (for example `from torch.nn.utils import clip_grad_norm_` while a session was open); another library can patch the same names after it (AUDIT B-18). Wrappers can be nested.

## Decision

The wrapper lists the parameters first, so they can also be matched against each session's model. `_clip_calls` lets an outer wrapper see that an inner one already recorded: a count, or a `_ClipCall` written under `torch.compile`, compared for equality only. When the last session closes, `_clip_original` stays set, and each name is put back only while it holds the wrapper.

## Consequences

A kept reference still calls the original after the last close; a patch another library made since stays in place.

## Where

- sdk/src/tensorquill/capture.py
