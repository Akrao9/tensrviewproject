# A look lists each rank's part names itself and orders only the parts it has not read, in the store reader's order

Status: accepted. Recorded Dec 11, 2026.

## Context

A look visited every rank of every run, finished ones included, and for each called `evidence._parquet_parts`: pathlib's glob and rglob, then a sort whose key read the rank's `attempts.json` and made each part's path relative, before it compared the names with those it had read. Measured on an Apple M1 Pro with Python 3.12.3 on Dec 11, 2026, with the intake's answers made up: an idle look over 200 finished runs of 2 ranks and 3 parts took 154 ms (401 listings ordered, 1,203 parts sorted, 401 `attempts.json` reads, 1,806 folders listed), over 20 runs of 2 ranks and 1,000 parts 2.6 s, longer than the 2 s between looks, and over 2,000 runs 1.9 s; the first report after a new part waited for all of it. Under cProfile three quarters of an idle look was the ordering and the relative paths, a fifth the listing.

## Decision

`Judge._rank` lists a rank's part names with `os.scandir` (`judge._part_listing`: each folder once, names as strings) and compares them with the names it has read or left alone; only the names it has not read are ordered (`judge._in_part_order`), with the same key `_parquet_parts` sorts by. Everything else a look does is as before: a report still to hand over, a part waited at and a later attempt after a run ended are handled by the code that handled them. `_parquet_parts` stays the listing of a rebuild, of a rank read whole for its run's object, and of every other reader. The listing and the order are held equal to `_parquet_parts`'s on a rank folder holding every odd thing a store should not (`tests/test_judge_listing_work.py`), at each Python CI runs; that test is the guard for a change to either.

The rank states of all runs are still kept in one map. `_cross_rank` sorts it and `_all_ended` scans it once for each run that has new rows: 2.9 ms a look at 4,005 rank states with 5 active runs, and 33 ms at 40,005, under 2% of the listing those looks do. They were left as they are. A change feed from the server, which would avoid listing finished runs at all, would change the seam with the server and was not made.

## Consequences

The same looks now take 28.5 ms (1,004 folders listed, no listing ordered, no `attempts.json` read, no part opened), 50 ms and 339 ms; the first report after a new part comes after 32 ms, 51 ms and 338 ms. What remains is the listing itself: a bare `os.scandir` walk of the same store takes 22, 27 and 274 ms. Two listings of a rank's parts now exist in the package, with one test holding them equal.

## Where

- sdk/src/tensorquill/judge.py
