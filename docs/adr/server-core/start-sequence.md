# The server's start order: signals, store reads, catalog channel, staging sweep, start lines

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Supervisors and scripts read the server's exit codes and start lines; Dec 4, 2026 added the staging sweep.

## Decision

Stop signals are held from main's first instruction (`hold_stop_signals`: an empty signal set given SIGTERM and SIGINT, passed to pthread_sigmask for this thread; all values are plain integers and the pointers outlive the calls) and let through once the server's handlers are registered, first of all, so a SIGTERM at any moment of the start is an ordinary stop and never the default action (exit 143 to a supervisor); every writing step of the start is followed by a look at them, ending the start cleanly with nothing half written. Staging files a killed write left are removed by the server that holds the lock on a filesystem read as local, before its first write, and said in one line (from Dec 4, 2026; until then they stayed, unlisted and unread). The catalog's channel exists before the first put, so every put offers its event (section 1.4). Unfinished runs are taken up before any stream is served, or a rank that connects first would be watched from nothing; this is also the first read of the store, so a wrong bucket or bad credentials stop the server here with the store's own message (which does not hold the credentials), not at the first batch. The store ID (L3) is read from store.json or written there before any batch, since every acknowledgement carries it. Start lines are printed only once the read API serves, so a server that then fails prints none: Flight's first (scripts and tests that ask for port 0 read the real address from it), then the read API's (section 2.1: its bound address, URL and an SSH tunnel hint when started over SSH).

## Consequences

A start interrupted at any point leaves nothing half written and prints no false start line.

## Where

- server/src/main.rs
