# A series' index is kept with the records it was read from, and stands only while they are the very records read now

Status: accepted. Recorded Dec 11, 2026.

## Context

`get_series` built a series from every record of the rank at each call and then kept only the asked window: the last ten points of a logged loss took 1.26, 13.2 and 71.9 ms at 1,000, 10,000 and 50,000 records (Apple M1 Pro, Python 3.12.3, Dec 11, 2026), and a router's series also ran the judge's refusal of routers over every record and searched every record for the router's routing source and entropy scoring. An agent asks for windows of one series again and again while the capture stands still.

## Decision

`Source.rank_records` keeps a `SeriesIndex` beside the records it read under the capture's or the parts' stamp, in the same kept entry, so it is dropped when they are: when the stamp changes or another rank is read. `get_series` finds it by the identity of the records list the source gave (`Source.series_index`), so records from anywhere else (a test's stand-in, another source) are read whole as before. The index holds the refusal over every record (a router refused before the window is still said), each router's routing source and scoring, and at most `SERIES_KEPT` (8) series, the least recently asked dropped first. A series holds its rows, their steps for halving (`bisect`) to a window when they ascend, and its whole-series columns; what it was read from besides the records (an evidence file's samples, a compact file) is its basis, compared by identity, so a file read again under a new stamp builds the series again. A kept series' points are never written to: the compact file's flags go on copies. The range's summary is computed on the window at each call, exactly as before; it is not kept.

## Consequences

A warm window costs the source's stamp check and the window: 0.04 ms for the last ten loss points at 50,000 records, against 122 ms for the first query of the series on the same records (counted: no record walked, no refusal run). The first query of a series costs as before plus one pass for its steps and columns. Up to eight series of one rank are held in memory beside its records. An evidence file's samples are kept by identity, so a source that built new samples at each call would gain nothing and lose nothing.

## Where

- sdk/src/tensorquill/mcp_source.py
- sdk/src/tensorquill/mcp_series.py
