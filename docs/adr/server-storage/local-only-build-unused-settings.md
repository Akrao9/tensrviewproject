# A local-only build marks the cloud settings used

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`env` and `options` are used only by the s3 and gcs arms, which a build without default features leaves out.

## Decision

`let _ = (&env, options);` keeps that build free of unused-variable warnings.

## Consequences

Removing it brings back the warnings in a build without the s3 and gcs features.

## Where

- server/src/storage.rs
