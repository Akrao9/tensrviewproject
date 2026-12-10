# The sender writes a scratch offset file; what it confirms is copied to the kept offset file as it comes

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The send command must not let a records folder that cannot be written stop a send, and must not lose confirmed progress to an interrupt or a kill.

## Decision

The `FlightSender`'s first connection waits for the `hold` event, so the offset path it reads is the scratch one set just before `hold.set()`. While the close runs, the loop copies what is confirmed to the kept offset file every 0.25 s and once more at the end. A kept offset file that does not exist yet, or cannot be read, is not copied: the file is then sent from its first byte.

## Consequences

An interrupt or a kill loses none of what the server confirmed.

## Where

- sdk/src/tensorquill/send.py
