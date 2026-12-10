# A checkpoint manifest identifies each component by cheap facts that tell one optimizer or scheduler from another, following PyTorch, Lightning, Trainer and Accelerate layouts

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A manifest says which components a state dict holds and a few cheap identities of each (data.py module docstring). Lane H1 (rounds 3 and 5) added the optimizer identities. A job may have two optimizers (a GAN). PyTorch's `ChainedScheduler` state holds `_last_lr` without `last_epoch`. Lightning stores optimizers as a list under `optimizer_states`. The Hugging Face Trainer resumes its data from the step and epoch in `trainer_state.json`; Accelerate saves its samplers' and loaders' states (`sampler*`, `dl_state_dict*`).

## Decision

An optimizer's identity carries each group's learning rate, saved at the same instant as the scheduler's `_last_lr`, and its number of parameters, by which the optimizer that loads it is told from another. The parameter count is summed only where a group's `params` is a list or tuple, since `len` of anything else may raise (lane H1, round 5). A mapping with `last_epoch` or `_last_lr` is a scheduler. A list value classified as optimizers (Lightning's `optimizer_states`) lists each with the key `<key>.<i>`. In a checkpoint folder, `trainer_state.json` and files starting `sampler` or `dl_state_dict` are the `data` component.

## Consequences

A resume that loads the wrong optimizer of two can be told by its rates and parameter count. A ChainedScheduler and Lightning checkpoints are recognised.

## Where

- sdk/src/tensorquill/data.py
