"""`duplicate_batches` across ranks: what `detect_duplicate_batches(resolve_attempts(records))` gives, the ranks
it compares, and that scalar-only records among the ranks change nothing found.

The runs here are several ranks of one run: the cases of `test_data_progress.py`, a run of four ranks with a
resume, runs past the window a rank keeps, and every record set of `CASES` (`_cases.py`) as two ranks that share
every third step's batch. Until Nov 30, 2026 the Rust rule (`tensorquill-server detect --run`) was held to give
the same incident on each; that comparison went with the Rust detectors. Needs neither pyarrow nor the server
binary.
"""

from __future__ import annotations

import pytest

from tensorquill.data_checks import DUPLICATE_WINDOW, _hashed_steps, _ranks_compared, detect_duplicate_batches
from tensorquill.evidence import resolve_attempts, set_apart_scalars

from _cases import CASES
from test_data_progress import drew, hx, rec


def python(records) -> dict | None:
    """The reference, as an incident carries its class everywhere in the evidence."""
    found = detect_duplicate_batches(resolve_attempts(list(records)))
    return None if found is None else {**found, "class": "invariant"}


def ranked(rank, attempt, steps, drawn, share=None, run="dup"):
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": s, "ts": float(s),
             "data": {"batches": 1, "batch_hash": hx(drawn(s)), **({} if share is None else {"data_rank": share})}}
            for s in steps]


def four_ranks() -> list[dict]:
    """The run of `test_data_server.py`'s status test: rank 1 draws rank 0's batches at 10-19
    and resumes at 15 with its own; rank 2 is rank 0's tensor-parallel peer; rank 3 draws
    rank 1's at 30-34."""
    return [
        *ranked(0, 1, range(40), lambda s: f"r0-{s}", share=0),
        *ranked(1, 1, range(30), lambda s: f"r0-{s}" if 10 <= s < 20 else f"r1-{s}"),
        *ranked(1, 2, range(15, 40), lambda s: f"r1-{s}"),
        *ranked(2, 1, range(40), lambda s: f"r0-{s}", share=0),
        *ranked(3, 1, range(40), lambda s: f"r1-{s}" if 30 <= s < 35 else f"r3-{s}"),
    ]


def past_the_window() -> list[dict]:
    """More hashed steps than a rank's window holds. The ranks share batches at 100-109, which
    has left both windows, and at 4900-4904, which has not."""
    steps = range(DUPLICATE_WINDOW + 1000)

    def shared(s):
        return 100 <= s < 110 or 4900 <= s < 4905

    return [*ranked(0, 1, steps, lambda s: f"r0-{s}"), *ranked(1, 1, steps, lambda s: f"r0-{s}" if shared(s) else f"r1-{s}")]


def uneven() -> list[dict]:
    """A rank that stopped early: its window is its own last steps (0-999), and the other
    rank's is 904-4999. They shared a batch every hundred steps from 50; only step 950 is in both."""
    return [*ranked(0, 1, range(5000), lambda s: f"r0-{s}"),
            *ranked(1, 1, range(1000), lambda s: f"r0-{s}" if s % 100 == 50 else f"r1-{s}")]


# The cases of `test_data_progress.py`: its one finding, and its four without one.
PROGRESS = {
    "three ranks, one a tensor-parallel peer": [
        record for s in range(20) for record in (
            rec(s, rank=0, data=drew(f"r0-{s}")),
            rec(s, rank=1, data=drew(f"r0-{s}" if 5 <= s < 9 else f"r1-{s}")),
            rec(s, rank=2, data=drew(f"r0-{s}", data_rank=0)),
        )
    ],
    "different batches": [rec(s, rank=r, data=drew(f"r{r}-{s}")) for s in range(5) for r in (0, 1)],
    "one share, two ranks": [rec(s, rank=r, data=drew(s, data_rank=0)) for s in range(5) for r in (0, 1)],
    "one rank": [rec(s, rank=0, data=drew(s)) for s in range(5)],
    "nothing hashed": [rec(s, rank=r, data={"batches": 1}) for s in range(5) for r in (0, 1)],
}
RUNS = {
    **PROGRESS,
    "four ranks with a resume": four_ranks(),
    "past the window": past_the_window(),
    "a rank that stopped early": uneven(),
    "no batch drawn on the shared steps": [
        rec(s, rank=r, data={"batches": 0 if s == 3 else 1, "batch_hash": hx(f"same-{s}")}) for s in range(6) for r in (0, 1)
    ],
    "a data rank of another rank's number": [
        *[rec(s, rank=0, data=drew(f"a-{s}")) for s in range(6)],
        *[rec(s, rank=1, data=drew(f"a-{s}", data_rank=0)) for s in range(6)],  # declared rank 0's share: not a duplicate
        *[rec(s, rank=2, data=drew(f"a-{s}", data_rank=7)) for s in range(6)],  # another share: one
    ],
}


def second_rank(records: list[dict], shared) -> list[dict]:
    """`records` as rank 0 and again as rank 1, which keeps rank 0's batch on the steps
    `shared` picks and draws its own elsewhere."""
    out = [{**r, "rank": 0} for r in records]
    for r in records:
        data = r.get("data")
        if isinstance(data, dict) and isinstance(data.get("batch_hash"), str) and not shared(int(r["step"])):
            data = {**data, "batch_hash": hx(f"rank1-{r['step']}-{r.get('attempt', 0)}")}
        out.append({**r, "rank": 1, **({"data": data} if data is not None else {})})
    return out


# Every parity record set as two ranks: the second shares every third step's batch with the first.
PARITY = {name: second_rank(records, lambda step: step % 3 == 0) for name, records in CASES.items()}


# The PARITY sets that hold a duplicate, with its count of duplicated steps, as `build_evidence` gave them on
# Nov 30, 2026 (until then they were held only as equal to the Rust rule's). Each is found at step 0 between ranks 0
# and 1; every other set holds none.
PARITY_DUPLICATED = {
    "data, up to before the repeat": 4,
    "data, up to the repeated epoch": 8,
    "data, up to into the stall": 10,
    "data, up to the rest of attempt 1": 19,
    "data, up to the first row of a bad resume": 16,
    "data, up to the bad resume goes on": 26,
    "data, up to a good resume": 29,
    "data, up to a resume past the end": 31,
    "data, up to a resume with new batches": 34,
    "data edge same-batch": 2,
    "data edge two-only": 2,
    "data edge kept-order": 3,
    "data edge short-epochs": 2,
    "data edge one-batch-epochs": 1,
    "data edge starts-alike": 3,
    "data edge unknown-shuffle": 2,
    "data edge skipped-epoch": 2,
    "a resume after a rollback": 7,
    "a resume from a checkpoint it cannot have loaded": 4,
    # Steps 0 and 3 of the five-step set are the shared third steps, so two duplicated steps.
    "loss mask empty": 2,
    "reply terminator masked": 2,
}


def test_the_reference_finds_duplicates_in_these_runs_and_none_where_none_are():
    found = {name: python(records) for name, records in RUNS.items()}
    assert found["three ranks, one a tensor-parallel peer"] == {
        "kind": "duplicate_batches", "class": "invariant", "step": 5, "ranks": [0, 1, 2], "duplicated_steps": 4,
        "ranks_compared": [0, 1, 2]}
    assert found["four ranks with a resume"] == {
        "kind": "duplicate_batches", "class": "invariant", "step": 10, "ranks": [0, 1, 2], "duplicated_steps": 10,
        "ranks_compared": [0, 1, 2, 3]}
    assert (found["past the window"]["step"], found["past the window"]["duplicated_steps"]) == (4900, 5)
    assert DUPLICATE_WINDOW == 4096
    assert (found["a rank that stopped early"]["step"], found["a rank that stopped early"]["duplicated_steps"]) == (950, 1)
    assert found["no batch drawn on the shared steps"]["duplicated_steps"] == 5  # step 3 drew none
    assert found["a data rank of another rank's number"]["ranks"] == [0, 1, 2]
    for name in ("different batches", "one share, two ranks", "one rank", "nothing hashed"):
        assert found[name] is None, name
    # The parity record sets hold duplicates wherever they hold batch hashes at all.
    assert sum(python(records) is not None for records in PARITY.values()) >= 10


@pytest.mark.parametrize("name", PARITY)
def test_the_parity_record_sets_as_two_ranks_give_the_duplicates_they_hold(name):
    found = python(PARITY[name])
    if name not in PARITY_DUPLICATED:
        assert found is None
        return
    assert found == {"kind": "duplicate_batches", "class": "invariant", "step": 0, "ranks": [0, 1],
                     "duplicated_steps": PARITY_DUPLICATED[name], "ranks_compared": [0, 1]}


def test_the_order_the_ranks_arrive_in_does_not_matter():
    records = four_ranks()
    expected = python(records)
    by_step = sorted(records, key=lambda r: (r["attempt"], r["step"], r["rank"]))  # the ranks row by row
    backwards = sorted(records, key=lambda r: (-r["rank"], r["attempt"]))
    assert python(by_step) == python(backwards) == expected and expected is not None


def test_a_step_written_twice_in_one_attempt_is_compared_by_both_writings():
    # Both writings of the step are compared with the other ranks, whichever of them drew rank 0's batch.
    # A server's store never holds a step twice within an attempt.
    zero = ranked(0, 1, range(6), lambda s: f"r0-{s}")
    twice = [*ranked(1, 1, range(6), lambda s: "r0-3" if s == 3 else f"r1-{s}"), *ranked(1, 1, [3], lambda s: "r1-3")]
    assert python([*zero, *twice])["step"] == 3
    again = [*ranked(1, 1, range(6), lambda s: f"r1-{s}"), *ranked(1, 1, [3], lambda s: "r0-3")]
    assert python([*zero, *again])["step"] == 3


def test_the_ranks_compared_are_the_ranks_that_hashed_a_batch():
    # A run's status lists them whether or not a duplicate was found: a clean run of two ranks is compared, and one
    # rank alone, or ranks that hashed nothing, compare nothing.
    def compared(records):
        return _ranks_compared(_hashed_steps(resolve_attempts(list(records))))

    assert compared(RUNS["different batches"]) == [0, 1] and python(RUNS["different batches"]) is None
    assert compared(RUNS["one rank"]) == [] and compared(RUNS["nothing hashed"]) == []
    assert compared(four_ranks()) == [0, 1, 2, 3] == python(four_ranks())["ranks_compared"]


def test_scalar_only_records_among_the_ranks_change_nothing_found():
    records = four_ranks()
    scalars = [{"schema_version": 2, "run_id": "dup", "rank": rank, "attempt": 1, "step": step, "record": "scalars",
                "seq": step, "scalars": {"eval/loss": 1.0}} for rank in range(4) for step in (3, 12, 33)]
    kept, apart = set_apart_scalars([*records, *scalars])
    assert len(apart) == len(scalars) and python(kept) == python(records)
    assert python([*records, *scalars]) == python(records)
