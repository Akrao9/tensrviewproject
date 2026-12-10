# Project names follow W&B: the default is "uncategorized" and a name obeys W&B's length and character rule

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

W&B's default project is "uncategorized". W&B's rule for a project name (in `wandb/sdk/lib/...`) is at most 128 characters and none of `/\#?%:`. The project name becomes part of a path in listings.

## Decision

`DEFAULT_PROJECT = "uncategorized"` (W&B's default project). `PROJECT_MAX_LENGTH = 128` and `PROJECT_FORBIDDEN = "/\\#?%:"` apply W&B's rule to a project name.

## Consequences

A run with no project lists as W&B would list it, and a project name cannot make a path in a listing.

## Where

- sdk/src/tensorquill/manifest.py
