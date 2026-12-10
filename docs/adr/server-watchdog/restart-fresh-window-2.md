# A restarted server takes runs up from watchdog.json and gives every unfinished rank a fresh window, at the cost of calling a hang that spans the restart later

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The status file's times are seconds before `written_at_ms`, so it says how long things had lasted and not when: however long the outage, nothing in it counts the time the server was down. The last file may be a clean stop's (`running` false: summary `server_stopped`, no incidents) or the last file of a server that was killed (`running` true); both are taken up. The fresh window was decided Nov 17, 2026 (watchdog.rs module doc).

## Decision

Every rank that was not finished gets a fresh window from the restart. A rank that has stepped (its counter rose in training) gets its own threshold from the restart (60 s in the test), not what was left of it when the server stopped (15 s). A rank silent at warning when the server stopped (85 s after the counter last moved; critical was due at 180 s, 95 s later) has no stopped rank in the first file of the new server; its warning's clock starts again: silent 60 s after the restart, critical 180 s after. A rank that never stepped (a warning from the start limit of 600 s, critical due at 780 s, restart at 650 s) gets the start limit again from the restart, whether its sender comes back (silent at 600 s) or not (lost at 600 s), and is critical 180 s later. The first status after a restart, before any sender has reconnected, shows no stall and no incident while the senders have their window (the threshold, 60 s), and the quiet time it shows is the one it had. A rank whose heartbeats had stopped stays `unresponsive` after its window: a frozen process cannot reconnect, so it is not called a lost connection. A restored age longer than the host has been up must still come out positive, never above what was asked, and never panic for absurd values, whatever the platform's clock reaches back to.

## Consequences

The cost, at the defaults (floor 300 s, critical 900 s, start limit 1,800 s): a rank hung for 800 s (a warning, 100 s short of critical) when the server restarts, whose sender comes back at once with nothing more, is critical 900 s after the restart instead of 100 s, called 800 s later, the time it had already been quiet. A job killed 800 s before the restart (lost, a warning) is lost again 300 s after it and critical 900 s after, where it was due 100 s after: 800 s later too. A rank that never stepped gets 1,800 s from the restart, then critical 900 s after that. History: before the Nov 17, 2026 change the hung rank read critical 100 s after the restart.

## Where

- server/src/watchdog/tests.rs
