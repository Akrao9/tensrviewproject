# The JSON depth check scans bytes as json.loads would decode them, keeping only quotes and brackets

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

jsontext.py's module and `depth_over` docstrings describe the steps. UTF-8 never puts an ASCII byte inside a longer character. `json.loads` reads bytes as UTF-8, or UTF-16 or 32 told by their zero bytes.

## Decision

Bytes are first decoded as `json.detect_encoding` says and re-encoded as UTF-8, so the scan sees the text `json.loads` would. Of the bytes, only quotes and brackets are kept once escapes are gone; each bracket then counts 2 when it opens and 0 when it closes (`_STEP`), so the running sum less the count read is the depth after it.

## Consequences

The scan is safe on raw bytes and agrees with what the parser would see.

## Where

- sdk/src/tensorquill/jsontext.py
