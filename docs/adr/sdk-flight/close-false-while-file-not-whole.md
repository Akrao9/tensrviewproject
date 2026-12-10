# close() and send_file return False while the confirmed part of the file is not whole on the server, counted across senders of the file

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The confirmed offset can move past bytes the server does not hold: a line left out because a key cannot be sent (`rows_to_send`'s count; wave AO, BUG-24 c), a batch refused for good, or records the upload proof answers with a `NOT_PROVEN` verdict. A later sender of the same file starts from that offset and would otherwise never learn of them.

## Decision

In the part of the file the confirmed offset covers, the lines left out, the batches refused for good (by this sender or an earlier one of the same file and destination) and the records of `NOT_PROVEN` kinds (`VERDICTS`; the last ledger entry a server named is kept too) are kept in the offset file (`left_out`, `refused`, `verdicts`), so every later close and `send_file` of the file says False too (`left_out_lines`, `refused_in_file`, `verdicts_in_file`). A batch refused for good is not stored, so it is no success even though the saved offset moved past those bytes. Each finding is said once when this sender meets it (a refusal in `_refusal`, each verdict kind once per sender in `_count`); one counted by an earlier sender is said by `close()`, since nothing else would.

## Consequences

The counts go back to 0 only when the file is sent from its first byte again (another store, run or rank, or a file that is not the one the offset was saved for), which is said once.

## Where

- sdk/src/tensorquill/flight_sender.py
