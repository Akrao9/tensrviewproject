# Readers say what a server's status said about its judge in the past tense, matched by the server's own words

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The status has no key for whether reports come from a judge; `run_state` says it in words on `ranks_unknown`. A server of protocol 5 or before without its own detectors said "this server runs with --no-detect"; later sentences start "its reports come from the judge" (protocol 5 with the judge's intake on: "... which has given none current for them"; protocol 6 with no judge: "..., and no judge has reported a current one for them: python -m tensorquill serve starts this server with its judge"; protocol 6 with one attached: "..., which has not yet reported a current one for them"; today `NO_JUDGE` and `JUDGE_PENDING` in server/src/watchdog.rs). A status is what the server last wrote; a server does not write it again for a finished run, nor at its stop when that run finished (the status then says its server runs however long ago it stopped), nor if it is killed.

## Decision

`_NO_JUDGE_WORDS` matches "--no-detect" and "its reports come from the judge". A rank's `missing` report reads by what the status said: a server with the judge's intake on (under `python -m tensorquill serve`) gets `MISSING_JUDGE_PENDING`, in the past tense with when the status was written; every other server (one started on its own, or an older one with `--no-detect`) gets the sentence that names the command. The reader never says a judge or server is running now, and never to start one.

## Consequences

The sentences hold for a stale or killed server's status.

## Where

- sdk/src/tensorquill/evidence_replica.py
- sdk/src/tensorquill/evidence_status.py
