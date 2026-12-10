# Lone surrogates from the environment are counted with surrogatepass, refused in run IDs and replaced by "-" in the manifest

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`os.environ` decodes with `surrogateescape`, giving a lone surrogate (Unicode category `Cs`) for each byte of a variable that is not UTF-8. UTF-8 cannot encode one, so it names no file: `MLFLOW_RUN_ID=x\xff` raised `OSError` out of `init`. AUDIT.md B-7: a lone surrogate in TENSORQUILL_RUN_NAME or TENSORQUILL_PROJECT made measuring the copy of the manifest a stream carries raise out of `init`, and the server refuses a batch whose metadata holds one.

## Decision

A run ID character of category `Cc` or `Cs` is forbidden (`_run_id_forbidden`), so `conform_run_id` replaces it with `-`. `_run_id_bytes` counts with `"surrogatepass"`, so counting where a run ID is made to fit never raises. The manifest document replaces every lone surrogate with `-` wherever it is, as in a run ID.

## Consequences

A variable that is not UTF-8 no longer stops `init`; its bad bytes read as `-`.

## Where

- sdk/src/tensorquill/manifest.py
