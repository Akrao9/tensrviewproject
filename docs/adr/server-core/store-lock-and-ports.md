# How ports are bound around the store's ingest lock, and what losing the lock means

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The decisions of round 8: no port of an ingest server is ever bound and left unserved.

## Decision

An ingest server is one given --listen, --records, or neither --listen nor --http-listen (the bare server on the default address). On a store whose lock is free, or with no lock file, its ports are bound first, before the store is made, read or locked, so a port in use stops it at once with the page's one line (D20) and nothing made. On a store whose lock another server holds or may hold (`store_lock::Probe`: a lock file the filesystem cannot say of), the ports are only checked by binding and let go at once; the lock is waited for (up to 10 s) with no listener, so a sender meanwhile is refused its connection; the ports are bound, tried again while the wait's time remains (the old server is closing them), only once the lock is got, or the read API's alone when read-only. A lock taken by another server between the look and the take goes the same way. Only then is a port in use a refusal, which lets the lock go and removes a lock file this start made. Each port is bound without listening, then both made to listen, so no connection is taken on one while the other is in use (a bound socket that does not listen refuses connections); bind_ports runs inside run(), on the runtime TcpSocket::listen needs. The lock is held for the server's life (dropped when run returns) and watched only where it is enforced, on a filesystem read as local; on a filesystem without locks the lock file is removed when run returns, since this server took the ingest role. When the lock is lost, another server may hold the store: nothing more is written, not even the last parts and statuses; unstored rows are not acknowledged, so their senders send them again, and a records folder's lines stay in its files.

## Consequences

The server exits 1 without a last flush when its lock is lost.

## Where

- server/src/main.rs
