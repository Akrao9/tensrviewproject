"""Generated runs with malformed values (`record_generator.py`): the generator itself.

What is held here is the generator: a seed gives the same lines every time, the first seeds still draw what
they were pinned at, every seed of a wide range makes a case whose lines parse, the planted faults are spelled
as the sink spells them, the default seeds reach most kinds and are mostly judged by `build_evidence`, shrinking
keeps what still holds, and a corpus is written with its index.

Until Nov 30, 2026 this file also ran both detector engines over the generated runs and held their
disagreements as strict expected failures; those comparisons went with the Rust detectors. What the Python
detectors give on the generated runs, and on the inputs the comparisons had shrunk, is held by
`test_generated_runs_in_python.py` and `test_values_the_columns_cannot_hold.py`.

Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

import tensorquill
from tensorquill.evidence import SERVER_KINDS

import record_generator as gen

SEEDS = 40


# --- outcomes ------------------------------------------------------------------------------------


class Refused:
    """What `build_evidence` raised in place of evidence."""

    def __init__(self, error: BaseException) -> None:
        self.kind = type(error).__name__
        self.message = str(error).splitlines()[0][:300] if str(error) else ""

    def __repr__(self) -> str:
        return f"refused ({self.kind}: {self.message})"


def outcome(call: Callable[[], Any]) -> Any:
    try:
        return call()
    except Exception as error:  # noqa: BLE001  a refusal is an outcome, counted apart
        return Refused(error)


# --- the generator itself ------------------------------------------------------------------------


def _digest(seed: int) -> str:
    return hashlib.sha256(json.dumps(gen.generate(seed).files(), sort_keys=True).encode()).hexdigest()[:16]


def test_a_seed_gives_the_same_lines_every_time():
    assert gen.generate(7).files() == gen.generate(7).files()
    assert gen.generate(7).files() != gen.generate(8).files()


# Pinned: a change to how cases are drawn fails here, and `GENERATOR_VERSION` is to be raised with it
# (the seeds that other tests name, such as seed 13 in `test_generated_runs_in_python.py`, were found with it).
PINNED = {0: "9db38a59c7941a80", 1: "0742af055087b23d", 2: "a4b7f9b6dd47051d"}


def test_the_generator_still_draws_what_the_known_seeds_were_found_with():
    assert gen.GENERATOR_VERSION == 1
    assert {seed: _digest(seed) for seed in PINNED} == PINNED


def test_every_seed_of_a_wide_range_makes_a_case_whose_lines_parse():
    # Two malformations can meet on one record (an identity field made text, then a step compared): a
    # case must still be made. Seed 1818 raised here before `_placed`.
    for seed in range(1600, 2100):
        case = gen.generate(seed)
        assert len(gen.read("".join(case.files().values()))) == len(case.records), seed


def test_the_lines_are_what_a_reader_parses_and_the_sink_spelling_is_used():
    case = gen.generate(0, base="non_finite", malformations=["non_finite_foreign"])
    text = "".join(case.files().values())
    records = gen.read(text)
    assert len(records) == len(case.records)
    assert '"nan"' in text or '"inf"' in text or '"-inf"' in text  # the planted fault, as the sink writes it
    assert any(token in text for token in ("NaN", "Infinity"))  # the malformation, as another writer does


def test_the_default_seeds_reach_most_kinds_and_are_mostly_judged(tmp_path):
    reached: set[str] = set()
    judged = 0
    for seed in range(SEEDS):
        case = gen.generate(seed)
        for path in gen.write(case, tmp_path / str(seed)).values():
            found = outcome(lambda: tensorquill.build_evidence(path))
            if isinstance(found, Refused):
                continue
            judged += 1
            reached |= {i["kind"] for i in found["incidents"]}
    files = sum(len(gen.generate(seed).ranks) for seed in range(SEEDS))
    assert judged >= 0.8 * files, (judged, files)
    assert len(reached & set(SERVER_KINDS)) >= 12, sorted(reached)


def test_shrinking_keeps_what_still_holds_and_drops_the_rest():
    case = gen.generate(3, base="healthy", malformations=[])
    records = gen.read("".join(case.files().values()))
    records[17]["grad_norm"] = "bad"

    def still(candidate):
        return any(r.get("grad_norm") == "bad" for r in candidate)

    smallest = gen.shrink(records, still)
    assert len(smallest) == 1 and smallest[0]["grad_norm"] == "bad"
    assert set(smallest[0]) == {"schema_version", "run_id", "rank", "attempt", "step", "grad_norm"}


def test_a_corpus_is_written_with_its_index(tmp_path):
    index = json.loads(gen.write_corpus(tmp_path, range(3)).read_text())
    assert index["generator_version"] == gen.GENERATOR_VERSION
    assert [c["seed"] for c in index["cases"]] == [0, 1, 2]
    for entry in index["cases"]:
        for name in entry["files"].values():
            assert (tmp_path / name).is_file()
