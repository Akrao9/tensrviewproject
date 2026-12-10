# A JSON-text column that cannot be read marks the record instead of failing the read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Before Nov 30, 2026 the reader raised on a JSON-text column it could not read, and a store holding such a row could not be read at all. A sender other than this SDK's can write text that does not parse or nests deeper than jsontext.DEPTH_LIMIT.

## Decision

A record read back from a part carries COLUMNS_NOT_READ ("columns_not_read"), a ColumnsNotRead mapping column to why, when a JSON-text column (JSON_OBJECT_COLUMNS) held text that could not be read (does not parse, or nests deeper than jsontext.DEPTH_LIMIT), and in `extra_json` any value that is not an object. A column holding another JSON value (a list, a number, a string, null), as the server's folder route and every older SDK store a record's non-object `checkpoint`, `data`, `system` or `probe`, is the record's value and is read back as it is, with no mark. The record's fields that column holds are then absent (no checkpoint on that record, say), and the rest of the row is read. The detectors list the kinds that read that column as not checked on such records (evidence.COLUMN_KINDS, the `columns_not_read` entry of `not_checked`). The mark is set last, so a `columns_not_read` key that came in extra_json (a record written with that key from outside) is replaced by what this row says, and is otherwise left as the plain value it is.

## Consequences

History: the comment said the record's fields are absent "as the server's Rust detectors read such a row"; those detectors were retired on Nov 30, 2026.

## Where

- sdk/src/tensorquill/flight_rows.py
