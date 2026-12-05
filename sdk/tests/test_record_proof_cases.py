"""The shared cases of the upload proof's hash and place rule (`fixtures/record_proof/cases.json`, which the server's
tests read too), held on the sender (the wave-1 contract of Dec 4, 2026, points 1 to 3).

For every case: the place and SHA-256 the sender computes for each line of the file equal the file's; the source ID
is the case's; and for every batch the file can be cut into (from any unit boundary to any later one), the rows the
sender builds carry the places and hashes of the case's records in that range, its `skipped` entries name exactly
the case's skipped lines there, and the two tile the batch's byte range (checked by `flight_fake_server.tiling_problem`,
written apart from the sender). Added by lane P of wave 1.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("pyarrow.flight")

from flight_fake_server import tiling_problem  # noqa: E402
from tensorquill import flight  # noqa: E402

CASES = json.loads((Path(__file__).parent / "fixtures" / "record_proof" / "cases.json").read_text(encoding="utf-8"))
RUN = CASES["run_id"]
BIG = 1 << 30


def _file(tmp_path: Path, case: dict) -> Path:
    path = tmp_path / (f"{RUN}.rank0.jsonl.gz" if case["gzip"] else f"{RUN}.rank0.jsonl")
    path.write_bytes(base64.b64decode(case["bytes"]))
    return path


def _boundaries(case: dict) -> list[int]:
    return sorted({0, *(p["end"] for p in case["places"])})


def _expected_skipped(places: list[dict]) -> list[list[int]]:
    """The case's skipped lines as the contract's entries: a unit none of whose lines is sent is named whole,
    `[start, end]`; a skipped line of a unit with a line sent is named `[start, end, line]`."""
    out = []
    units: dict[tuple[int, int], list[dict]] = {}
    for place in places:
        units.setdefault((place["start"], place["end"]), []).append(place)
    for (start, end), lines in sorted(units.items()):
        if all(p["kind"] == "skipped" for p in lines):
            out.append([start, end])
        else:
            out.extend([start, end, p["line"]] for p in lines if p["kind"] == "skipped")
    return out


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda case: case["name"])
def test_every_line_is_placed_and_hashed_as_the_case_says(tmp_path, case):
    path = _file(tmp_path, case)
    units, end, raw = flight.read_units(path, 0, BIG, BIG)
    assert end == len(raw) == path.stat().st_size
    found = [{"start": start, "end": stop, "line": line, "lines": lines, "sha256": flight.record_sha256(text).hex()}
             for start, stop, line, lines, text in flight.unit_places(units)]
    assert found == [{k: p[k] for k in ("start", "end", "line", "lines", "sha256")} for p in case["places"]]


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda case: case["name"])
def test_the_source_id_is_the_cases(tmp_path, case):
    path = _file(tmp_path, case)
    assert flight.source_id_of(path) == case["source_id"]
    units, _, raw = flight.read_units(path, 0, BIG, BIG)
    assert flight.first_unit_id(units, raw, 0) == case["source_id"]


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda case: case["name"])
def test_every_batch_the_file_can_be_cut_into_carries_the_cases_places_and_tiles(tmp_path, case):
    path = _file(tmp_path, case)
    cuts = _boundaries(case)
    checked = 0
    for i, start in enumerate(cuts):
        for end in cuts[i + 1:]:
            inside = [p for p in case["places"] if start <= p["start"] and p["end"] <= end]
            # Read from the file as the sender reads it, stopping at `end`: a line count that reaches it.
            want_lines = len(inside)
            units, got_end, raw = flight.read_units(path, start, want_lines, BIG)
            assert (got_end, len(raw)) == (end, end - start), (start, end)
            proof = flight.prove_batch(units, RUN)
            rows = proof.batch.to_pylist()
            assert proof.batch.schema == flight.sent_schema()
            records = [p for p in inside if p["kind"] == "record"]
            assert [(r["source_start"], r["source_end"], r["source_line"], r["source_lines"], r["record_sha256"].hex())
                    for r in rows] == [(p["start"], p["end"], p["line"], p["lines"], p["sha256"]) for p in records]
            assert proof.skipped_units == _expected_skipped(inside)
            metadata = {"start_byte_offset": start, "end_byte_offset": end, "skipped": proof.skipped_units}
            assert tiling_problem(metadata, rows) is None, (start, end)
            checked += 1
    n = len(cuts) - 1
    assert checked == n * (n + 1) // 2


def test_the_tiling_check_finds_a_hole_an_overlap_and_a_line_left_unnamed():
    """The fake server's check is no rubber stamp: each way of breaking the tiling is found."""
    row = {"record_sha256": b"\0" * 32, "source_start": 0, "source_end": 10, "source_line": 0, "source_lines": 1}
    assert tiling_problem({"start_byte_offset": 0, "end_byte_offset": 20, "skipped": [[10, 20]]}, [row]) is None
    assert "hole" in tiling_problem({"start_byte_offset": 0, "end_byte_offset": 20, "skipped": [[12, 20]]}, [row])
    assert "overlap" in tiling_problem({"start_byte_offset": 0, "end_byte_offset": 20, "skipped": [[5, 20]]}, [row])
    assert "end at" in tiling_problem({"start_byte_offset": 0, "end_byte_offset": 30, "skipped": [[10, 20]]}, [row])
    two = {**row, "source_lines": 3}
    assert "lines [0, 2] named, of 3" in tiling_problem(
        {"start_byte_offset": 0, "end_byte_offset": 10, "skipped": [[0, 10, 2]]}, [two])
    assert tiling_problem({"start_byte_offset": 0, "end_byte_offset": 10, "skipped": [[0, 10, 2], [0, 10, 1]]},
                          [two]) is None
    assert "no row" in tiling_problem({"start_byte_offset": 0, "end_byte_offset": 10, "skipped": [[0, 10, 0]]}, [])
