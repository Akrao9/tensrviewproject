# Where the folder route's default store goes, and when it is made

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The default store lives under `<cache>/tensorquill/stores`.

## Decision

An absolute `XDG_CACHE_HOME` is taken on macOS too, since the user (or a test) named a cache folder; otherwise `~/Library/Caches` on macOS and `~/.cache` elsewhere. Nothing is made while the start is checked: the folder is made by `make` once every check of the start is passed; its real path is read by its existing part, and its filesystem type on its nearest existing parent. After writing the source file, stale `.source.json.<pid>.tmp` files left by a killed earlier server are swept, best effort (a failed listing is passed over).

## Consequences

A refused start leaves nothing behind; temp files from killed servers do not pile up.

## Where

- server/src/folder/store.rs
