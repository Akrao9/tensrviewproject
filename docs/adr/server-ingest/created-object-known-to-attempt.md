# An object the server creates is known to its attempt at once, also when the create's reply was lost

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Replays of keys are judged against the objects the attempt's listing knows. A file enters the ledger on a create whose outcome is `New` alone; a create that landed but whose reply was lost leaves rows under their own name that nothing listed.

## Decision

The created object holds keys of the attempt whatever the create found, so once the attempt's folder is listed it is added to that list and a later replay of those keys is judged against it. When rows are met under their own name and neither the ledger's state nor the pending entry names the file, the attempt's unlisted objects are listed (`Ledger::orphans`, which walks older checkpoints too) and the part enters the ledger once, as an adopted file.

## Consequences

No stored part is left unnamed by the ledger after a lost reply.

## Where

- server/src/ingest/proving.rs
