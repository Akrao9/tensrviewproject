# Two runs' numerical settings differ only by value, reason not read and cut length

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`manifest.SETTING_COMPARED` = ("value", "not_read", "cut_from_length"); manifest.py line 670 states the same rule for starts.

## Decision

What was read decides, not a warning given while reading it. A value cut to its first characters also carries its length, so two values cut alike but of other lengths differ.

## Consequences

A warning raised while reading a setting never makes two runs differ.

## Where

- sdk/src/tensorquill/compare.py
