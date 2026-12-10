# A value the store's typed column cannot carry is absent to every rule, so the SDK reads records as the store holds them

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Wave AJ, lanes AJ-1 and AJ-2; OPEN_BUGS.md section 15, A4, A5, A9; row S5 (the owner's approved change, Nov 24); BUG-09.

## Decision

A map entry the column cannot hold is skipped where it is read, and the rest of the map is judged as before. A record holds a layer only through an entry that is an object: a value that is not an object, or one whose only entries are not objects, holds none. A total counts only when the column carries it (`_carried`): a `grad_norm` of true is none. A recorded diversity is used only when it is a finite number, else the counts' diversity. A router entry the column cannot carry is no entry. An integer past a float's range is not finite. The records of `load_records` are JSON, so a tuple is never among them; a tuple given to these readers directly is not a list, as `flight.py` refuses it, so the SDK reads the same records alike in either mode; no reader here ever promised a tuple.

## Consequences

Bugs these lines prevent: `int(c)` once raised over a string's characters (A5); a bool diversity was read as 1.0. History: each line was written to agree with the Rust detectors, which never saw such values (their column is null); the Rust detectors were retired on Nov 30, 2026, and the store's typed columns still do not carry them. The comment at evidence_checks.py read: "A record holds a layer only through an entry that is an object (section 1.5; row S5, the owner's approved change, Nov 24): a value that is not an object, or one whose only entries are not objects, holds none, as Rust reads it." The comment at evidence_moe.py read: "The recorded diversity when it is a finite number, else the counts' (section 1.5): a bool was read as 1.0 here and as absent by Rust."

## Where

- sdk/src/tensorquill/evidence_checks.py
- sdk/src/tensorquill/evidence_common.py
- sdk/src/tensorquill/evidence_moe.py
