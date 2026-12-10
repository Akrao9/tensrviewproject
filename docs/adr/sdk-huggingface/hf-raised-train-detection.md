# The Hugging Face callback tells its own raised train() by frame and Trainer identity, and its exit hook acts only in its own process

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The callback must tell a `train()` that raised from one still running or ended cleanly. A freed frame's id can be reused. A forked child (a DataLoader worker) runs the atexit hooks it inherited.

## Decision

The Trainer (the `self` of the frame that called `on_train_begin`) is held while `_training` is: a frame found running later is that `train()` only if it has this same object. `_at_exit` returns at once unless `os.getpid()` is the process that registered it.

## Consequences

A reused frame id is not taken for the training loop, and a DataLoader worker exiting never closes the parent's session.

## Where

- sdk/src/tensorquill/huggingface.py
