"""The judge's share of the whole values: each rank's records fed to its `RankCross`, and the run's cross-rank object
carrying `replica.whole_norms` (the block `evidence_whole.newest_whole` makes), within the intake's cap. Built
records; needs neither pyarrow nor the server binary. The row through a live server is in
`test_whole_norms_server.py`.

Deliberate breaks, each made on the code of Dec 16, 2026 and taken out again, run on the five `test_whole_norms*.py`
files and `test_capture_stopped_every_reader.py` (macOS, CPU, PyTorch 2.15.0, Python 3.12):

- the judge's window of each rank not resolved across attempts in `newest_whole`, 1 fails: the test here of a restart
  under the same launch that has not reached the old last step.
"""

from __future__ import annotations

import json

from tensorquill import evidence_whole
from tensorquill import judge as jd

LAUNCH = "d" * 32


def _records(rank: int, last: int, value: float, local: int) -> list[dict]:
    return [{"schema_version": 1, "run_id": "r", "rank": rank, "attempt": 10 + rank, "step": step,
             "grad_norms": {"w": value}, "grad_norm": value,
             **({"slices": {"v": 1, "launch": LAUNCH, "params": {"w": {"local": local, "whole": 12, "ranks": [0, 1]}}}}
                if step == 0 else {})} for step in range(last + 1)]


def _crosses(last1: int = 9) -> dict[int, jd.RankCross]:
    crosses = {}
    for rank, last, value, local in ((0, 9, 3.0, 8), (1, last1, 4.0, 4)):
        crosses[rank] = jd.RankCross(rank)
        records = _records(rank, last, value, local)
        crosses[rank].feed(records[:5], "part-a")
        crosses[rank].feed(records[5:], "part-b")
    return crosses


def test_the_cross_rank_object_carries_the_newest_whole_values_under_replica():
    made = jd.cross_rank_object(_crosses(last1=6), 1e-6)
    block = made["replica"]["whole_norms"]
    assert set(made) == {"duplicate_batches", "ranks_compared", "replica"}
    assert block["groups"][0]["step"] == 6 and block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 5.0
    assert [(e["why"], e["ranks"], e["through_step"]) for e in block["not_checked"]] == [("not_yet", [1], 6)]


def test_a_rank_judged_again_from_its_parts_gives_the_same_block():
    crosses = _crosses()
    rebuilt = {rank: jd.RankCross.whole(rank, [("part-a", _records(rank, 9, (3.0, 4.0)[rank], (8, 4)[rank]))])
               for rank in (0, 1)}
    assert jd.cross_rank_object(rebuilt, 1e-6)["replica"]["whole_norms"] == jd.cross_rank_object(crosses, 1e-6)[
        "replica"]["whole_norms"]


def test_records_with_no_label_give_no_block():
    crosses = {}
    for rank in (0, 1):
        crosses[rank] = jd.RankCross(rank)
        crosses[rank].feed([{k: v for k, v in r.items() if k != "slices"} for r in _records(rank, 3, 1.0, 6)], "p")
    assert "whole_norms" not in jd.cross_rank_object(crosses, 1e-6)["replica"]


def test_over_the_intakes_cap_the_whole_values_go_first_and_say_so(monkeypatch):
    crosses = _crosses()
    for rank, cross in crosses.items():
        many = _records(rank, 9, 1.0, 6)
        for record in many:
            record["grad_norms"] = {f"p{i}": 1.0 for i in range(300)}
        many[0]["slices"]["params"] = {f"p{i}": {"local": 6, "whole": 12, "ranks": [0, 1]} for i in range(300)}
        cross.feed(many, "part-c")
    made = jd.cross_rank_object(crosses, 1e-6)
    size = len(jd._object_body(made))
    without = len(jd._object_body({**made, "replica": {**made["replica"], "whole_norms": evidence_whole.not_sent(
        made["replica"]["whole_norms"])}}))
    monkeypatch.setattr(jd, "INTAKE_CAP", (size + without) // 2)
    kept, body, fits = jd._within_cap(made)
    assert fits and json.loads(body) == kept
    assert kept["replica"]["whole_norms"]["groups"] == [] and kept["replica"]["whole_norms"]["not_checked"][0]["why"] == "not_sent"
    assert kept["replica"]["steps"] == made["replica"]["steps"]


def test_the_object_made_without_the_comparison_keeps_the_whole_values():
    judge = jd.Judge("/nonexistent", "127.0.0.1:1", "t", log=lambda line: None)
    made = jd.cross_rank_object(_crosses(), 1e-6)
    kept = json.loads(judge._not_made("r", made, "made too large by the test"))
    assert kept["replica"]["whole_norms"] == made["replica"]["whole_norms"]


def test_the_mark_of_the_object_names_the_whole_values_version():
    assert jd.Judge("/nonexistent", "127.0.0.1:1", "t", log=lambda line: None).made_with()["whole_norms"] == 1


def test_after_a_resume_below_the_last_step_the_judges_block_is_the_readers_newest_step():
    """Both ranks restart under a new launch at step 4 after writing through step 7: the steps 4 to 7 of the first
    start are rolled back. The judge's block and the reader's series agree on the newest step and its values, and
    neither shows a rolled-back step."""
    records = {}
    for rank, value in ((0, 3.0), (1, 4.0)):
        first = _records(rank, 7, value, (8, 4)[rank])
        second = _records(rank, 9, 2 * value, (8, 4)[rank])[4:]
        for row in second:
            row["attempt"] = 50 + rank
        second[0]["slices"] = {**first[0]["slices"], "launch": "f" * 32}
        records[rank] = first + second
    crosses = {}
    for rank in (0, 1):
        crosses[rank] = jd.RankCross(rank)
        crosses[rank].feed(records[rank][:6], "part-a")
        crosses[rank].feed(records[rank][6:], "part-b")
    block = jd.cross_rank_object(crosses, 1e-6)["replica"]["whole_norms"]
    series = evidence_whole.whole_series(records)
    newest = series["steps"][-1]
    (group,) = block["groups"]
    assert block["launch"] == newest["launch"] == "f" * 32
    assert group["step"] == newest["step"] == 9
    assert group["params"]["w"]["grad_norm"] == newest["groups"][0]["params"]["w"]["grad_norm"]
    assert group["params"]["w"]["grad_norm"]["whole"] == 10.0
    assert [e["step"] for e in series["steps"]] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert [e["launch"] for e in series["steps"]].count("d" * 32) == 4


def test_a_restart_under_the_same_launch_that_has_not_reached_the_old_last_step_shows_no_rolled_back_step():
    """A second session in the same processes (the same launch) restarts at step 4 after the first wrote through
    step 7 and has reached step 5: steps 6 and 7 were rolled back, so the newest step is 5, in the block as in the
    series."""
    records = {}
    for rank, value in ((0, 3.0), (1, 4.0)):
        first = _records(rank, 7, value, (8, 4)[rank])
        second = _records(rank, 5, 2 * value, (8, 4)[rank])[4:]
        for row in second:
            row["attempt"] = 50 + rank
        second[0]["slices"] = dict(first[0]["slices"])
        records[rank] = first + second
    crosses = {}
    for rank in (0, 1):
        crosses[rank] = jd.RankCross(rank)
        crosses[rank].feed(records[rank], "part-a")
    block = jd.cross_rank_object(crosses, 1e-6)["replica"]["whole_norms"]
    series = evidence_whole.whole_series(records)
    assert series["steps"][-1]["step"] == 5
    assert block["groups"][0]["step"] == 5 and block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 10.0
