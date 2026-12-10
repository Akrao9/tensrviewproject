# The probe computes attention scores a block of query rows at a time, at most 2^26 elements a chunk

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

One chunk of attention scores is [batch, heads, rows, keys]; 2^26 float32 values are 256 MB.

## Decision

`CHUNK_ELEMENTS = 1 << 26`: long sequences are processed a block of query rows at a time so a chunk stays within that size. The language-model head numbers take the vocabulary in chunks of the same bound.

## Consequences

Probe memory is bounded whatever the sequence length.

## Where

- sdk/src/tensorquill/probe.py
