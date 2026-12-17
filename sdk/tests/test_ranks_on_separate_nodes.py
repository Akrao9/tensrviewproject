"""Ranks on separate nodes, on built records: what the readers of every rank's records do with the faults of a job
on several nodes. Each node has its own clock, so a rank's `attempt` (its `init`'s start in Unix milliseconds) and `ts`
are its node's; slices are paired by launch and step, and starts are ordered by each rank's own attempts.

Every row builds its records by hand, so it needs no torch.distributed and runs on every floor; the rows that send
them through a server need the server binary and pyarrow, and run in CI's server job. The worked values are those of
`test_whole_norms.py`: slices of 3 and 4 make 5.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_whole

from _judge_harness import HAS_BINARY, HAS_PYARROW
from test_whole_norms import LATER, LAUNCH, two_ranks, whole

HOURS = 3 * 3600 * 1000
EPOCH = 1_797_000_000_000
"""An `init` of Dec 2026 in Unix milliseconds, added to every built attempt (two_ranks numbers them from 100)."""


def _dated(records):
    for rows in records.values():
        for row in rows:
            row["attempt"] += EPOCH
    return records


def _shifted(records, rank, by):
    """Rank `rank`'s records as its node would write them with a clock `by` milliseconds off: its attempt and ts."""
    for row in records[rank]:
        row["attempt"] += by
        row["ts"] = row.get("ts", 0.0) + by / 1000.0
    return records


def _restart(first, second):
    """Records of two starts of one run: `first` and `second` as two_ranks gives them, the second under LATER with
    each rank's attempt one hour after its first."""
    out = {}
    for rank in (0, 1):
        later = copy.deepcopy(second.get(rank, []))
        for row in later:
            row["attempt"] += 3600 * 1000
        out[rank] = [*first.get(rank, []), *later]
    return out


def test_slices_are_paired_by_step_whatever_each_nodes_clock_says():
    straight = ev.whole_series(_dated(two_ranks(steps=range(4))))
    for by in (HOURS, -HOURS):
        skewed = ev.whole_series(_shifted(_dated(two_ranks(steps=range(4))), 1, by))
        assert skewed == straight


def test_the_newest_start_is_told_by_each_ranks_own_attempts_not_by_the_clocks_of_two_nodes():
    """Rank 1's records of the first start never arrived (its sender was down); the job started again from a checkpoint
    at step 3, and rank 1's node runs three hours behind rank 0's. Rank 0 is in both starts, and its own attempts say
    the second is newer."""
    first = _dated(two_ranks(steps=range(3)))
    del first[1]
    second = _shifted(_dated(two_ranks(steps=range(3, 8), launch=LATER)), 1, -HOURS)
    records = _restart(first, second)
    series = ev.whole_series(records)
    assert [e["launch"] for e in series["steps"]][-1] == LATER
    held = {}
    for rank, rows in records.items():
        held[rank] = evidence_whole.RankSlices(rank)
        held[rank].feed(rows)
    block = evidence_whole.newest_whole(held)
    assert block["launch"] == LATER
    assert block["groups"][0]["step"] == 7 and block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 5.0


def _two_writers_of_rank_0(records):
    """Rank 0's records as two processes that both took rank 0 in one start would leave them in one file (a shared
    folder whose file system takes no lock): the second, rank 1 by the job's process group, writes its own slice's
    values (4) as rank 0, its lines between the first's."""
    records[0][0]["slices"]["rank"] = 0
    second = copy.deepcopy(records.pop(1))
    for row in second:
        row["rank"] = 0
        row["attempt"] += 7
    second[0]["slices"]["rank"] = 1
    records[0] = [row for pair in zip(records[0], second) for row in pair]
    return records


def test_a_collision_of_rank_numbers_is_refused_by_name_and_never_combined():
    """Two processes took rank 0 in one start and wrote into one file. Merged, the second's slice (4) would stand in for
    rank 1's and the whole value would be made of one process's slice twice."""
    records = _two_writers_of_rank_0(_dated(two_ranks(steps=range(4))))
    series = ev.whole_series(records)
    assert not any(group["params"] or "grad_norm" in group for entry in series["steps"] for group in entry["groups"])
    (refused,) = [e for e in series["not_checked"] if e["why"] == "rank_not_global"]
    assert refused["ranks"] == [0] and refused["label_rank"] == 1
    assert "rank 0" in refused["reason"] and "rank 1" in refused["reason"]
    held = {rank: evidence_whole.RankSlices(rank) for rank in records}
    for rank, rows in records.items():
        held[rank].feed(rows)
    block = evidence_whole.newest_whole(held)
    assert all(group["step"] is None for group in block["groups"])
    assert "rank_not_global" in [e["why"] for e in block["not_checked"]]


def test_the_local_rank_taken_as_the_rank_on_a_second_node_is_refused_by_name():
    """What a job on two nodes of one process each would record if each process took its local rank, 0 on both: two
    writers of rank 0, each in a start of its own, the second labelled by the process group as rank 1."""
    records = _dated(two_ranks(steps=range(3)))
    records[0][0]["slices"]["rank"] = 0
    second = [{**copy.deepcopy(row), "rank": 0, "attempt": row["attempt"] + 5} for row in records.pop(1)]
    second[0]["slices"]["launch"] = LATER
    second[0]["slices"]["rank"] = 1
    records[0] += second
    series = ev.whole_series(records)
    refused = [e for e in series["not_checked"] if e["why"] == "rank_not_global"]
    assert [(e["ranks"], e["label_rank"]) for e in refused] == [([0], 1)]
    assert "rank 0" in refused[0]["reason"] and "rank 1" in refused[0]["reason"]
    assert all(entry["groups"][0]["params"] == {} for entry in series["steps"])


def test_records_whose_rank_is_not_the_process_groups_are_refused_by_name():
    """The label carries the rank the job's process group gave the writer (`slices.rank`). A process that wrote its
    records under another rank number, such as its local rank on a second node, is refused, never combined."""
    records = _dated(two_ranks(steps=range(3)))
    records[0][0]["slices"]["rank"] = 0
    records[1][0]["slices"]["rank"] = 3
    series = ev.whole_series(records)
    refused = [e for e in series["not_checked"] if e["why"] == "rank_not_global"]
    assert [(e["ranks"], e["label_rank"]) for e in refused] == [([1], 3)]
    assert all(entry["groups"][0]["params"] == {} for entry in series["steps"])
    assert {e["why"] for entry in series["steps"] for e in entry["not_checked"]} == {"rank_not_global"}


def _folder(folder, records, run="r", torn=None):
    """Each rank's records as `init` writes them in a shared folder: `<run>.rank<N>.jsonl`, one JSON line a record."""
    for rank, rows in records.items():
        with (folder / f"{run}.rank{rank}.jsonl").open("a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps({**row, "run_id": run}) + "\n")
            if torn is not None and rank in torn:
                out.write(torn[rank])
    return folder


def _judges_block(records, **said):
    """The block the judge beside a server puts in the run's status for the same records (`judge.py`)."""
    held = {}
    for rank, rows in records.items():
        held[rank] = evidence_whole.RankSlices(rank)
        held[rank].feed(rows)
    return evidence_whole.newest_whole(held, **said)


def _entry(view, rank):
    return next(e for e in view["ranks"] if e["rank"] == rank)


def test_the_all_ranks_view_of_a_shared_folder_gives_the_judges_whole_values(tmp_path):
    records = _dated(two_ranks(steps=range(4)))
    _folder(tmp_path, records)
    view = ev.all_ranks_evidence(tmp_path)
    assert view["view"] == "all_ranks" and view["run_id"] == "r" and view["records_folder"] == str(tmp_path.resolve())
    assert view["judged_ranks"] == [0, 1] and view["unknown_ranks"] == [] and view["ranks_by_state"] == {"current": [0, 1]}
    assert view["whole_norms"] == _judges_block(records)
    group = view["whole_norms"]["groups"][0]
    assert group["step"] == 3 and group["params"]["w"]["grad_norm"]["whole"] == 5.0
    summary = ev.incident_summary(view)
    assert "slices combined): step 3, whole gradient norm" in summary and "tensorquill-server" not in summary


def test_the_reader_looks_while_both_ranks_append_and_a_line_half_written_is_not_yet_a_record(tmp_path):
    records = _dated(two_ranks(steps=range(4)))
    late = {0: records[0], 1: records[1][:3]}
    _folder(tmp_path, late, torn={1: json.dumps(records[1][3])[:40]})
    view = ev.all_ranks_evidence(tmp_path)
    assert view["read_from"]["unfinished_lines_left_out"] is True
    group = view["whole_norms"]["groups"][0]
    assert group["step"] == 2 and group["params"]["w"]["grad_norm"]["whole"] == 5.0
    [behind] = [n for n in view["whole_norms"]["not_checked"] if n["ranks"] == [1]]
    assert behind["why"] == "not_yet" and behind["step"] == 3


def test_one_rank_closes_while_the_other_still_writes(tmp_path):
    from tensorquill import sink

    records = _dated(two_ranks(steps=range(5)))
    early = {0: records[0][:3], 1: records[1]}
    _folder(tmp_path, early)
    open_view = ev.all_ranks_evidence(tmp_path)
    assert [n["why"] for n in open_view["whole_norms"]["not_checked"] if n["ranks"] == [0]] == ["not_yet"]
    assert sink.write_end_marker(tmp_path / "r.rank0.jsonl", run_id="r", rank=0, attempt=records[0][0]["attempt"])
    view = ev.all_ranks_evidence(tmp_path)
    [ended] = [n for n in view["whole_norms"]["not_checked"] if n["ranks"] == [0]]
    assert ended["why"] == "no_record" and "rank 0 ended at step 2" in ended["reason"]
    assert view["whole_norms"]["groups"][0]["step"] == 2
    assert view["whole_norms"] == _judges_block(early, ended={0})


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="file modes keep neither root nor a Windows user from reading a file")
def test_a_rank_whose_file_cannot_be_read_just_now_is_not_current_and_not_absent_for_good(tmp_path):
    records = _dated(two_ranks(steps=range(3)))
    _folder(tmp_path, records)
    path = tmp_path / "r.rank1.jsonl"
    path.chmod(0)
    try:
        view = ev.all_ranks_evidence(tmp_path)
    finally:
        path.chmod(0o644)
    assert view["judged_ranks"] == [0] and view["unknown_ranks"] == [1] and view["ranks_by_state"]["not_read"] == [1]
    assert "could not be read just now" in _entry(view, 1)["detection"]["reason"]
    whys = {(tuple(n["ranks"]), n["why"]) for n in view["whole_norms"]["not_checked"]}
    assert ((1,), "not_read") in whys and not any(why == "no_records" for _, why in whys)
    assert "could not be read just now" in ev.incident_summary(view)
    again = ev.all_ranks_evidence(tmp_path)
    assert again["judged_ranks"] == [0, 1] and again["whole_norms"] == _judges_block(records)


def test_two_jobs_in_one_shared_folder_are_told_apart_by_run_id(tmp_path):
    first = _dated(two_ranks(steps=range(3)))
    second = _dated(two_ranks(steps=range(2), launch=LATER, grads={0: {"w": 6.0, "b": 2.0}, 1: {"w": 8.0, "b": 2.0}}))
    for rank in (0, 1):
        _shifted(second, rank, 3600 * 1000)
    _folder(tmp_path, first, run="first")
    _folder(tmp_path, second, run="second")
    newest = ev.all_ranks_evidence(tmp_path)
    assert newest["run_id"] == "second" and newest["read_from"]["other_runs_here"] == ["first"]
    assert newest["whole_norms"] == _judges_block(second)
    assert newest["whole_norms"]["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 10.0


def test_a_rank_under_a_run_id_of_its_own_is_never_combined_and_the_reader_says_why(tmp_path):
    """Rank 1 could not reach the process group's store at `init` and wrote under a run ID of its own."""
    records = _shifted(_dated(two_ranks(steps=range(3))), 1, -HOURS)
    _folder(tmp_path, {0: records[0]}, run="r")
    _folder(tmp_path, {1: records[1]}, run="r-own")
    view = ev.all_ranks_evidence(tmp_path)
    assert view["run_id"] == "r" and view["judged_ranks"] == [0] and view["read_from"]["other_runs_here"] == ["r-own"]
    assert all(group["step"] is None for group in view["whole_norms"]["groups"])
    [missing] = [n for n in view["whole_norms"]["not_checked"] if n["ranks"] == [1]]
    assert missing["why"] == "no_records" and missing["other_run_ids"] == ["r-own"]
    assert "under another run ID (r-own)" in missing["reason"]


def test_records_of_another_run_id_in_a_ranks_file_are_refused_by_name_never_combined(tmp_path):
    """A file named as rank 1 of run r whose records are of run s (a file copied in from another job)."""
    records = _dated(two_ranks(steps=range(3)))
    _folder(tmp_path, {0: records[0]}, run="r")
    with (tmp_path / "r.rank1.jsonl").open("w", encoding="utf-8") as out:
        for row in records[1]:
            out.write(json.dumps({**row, "run_id": "s"}) + "\n")
    view = ev.all_ranks_evidence(tmp_path)
    assert view["run_id"] == "r" and view["judged_ranks"] == [0] and view["unknown_ranks"] == [1]
    assert "run s" in _entry(view, 1)["detection"]["reason"]
    assert all(group["step"] is None for group in view["whole_norms"]["groups"])
    assert {n["why"] for n in view["whole_norms"]["not_checked"] if n["ranks"] == [1]} == {"other_run_id"}


def test_a_second_process_writing_as_one_rank_in_a_shared_folder_is_refused_by_name(tmp_path):
    records = _dated(two_ranks(steps=range(3)))
    _folder(tmp_path, records)
    second = [{**row, "attempt": row["attempt"] + 7} for row in records[0]]
    with (tmp_path / "r.rank0.4242.jsonl").open("w", encoding="utf-8") as out:
        for row in second:
            out.write(json.dumps(row) + "\n")
    view = ev.all_ranks_evidence(tmp_path)
    assert view["judged_ranks"] == [1] and view["unknown_ranks"] == [0]
    reason = _entry(view, 0)["detection"]["reason"]
    assert "r.rank0.4242.jsonl" in reason and "two processes" in reason
    assert all(group["step"] is None for group in view["whole_norms"]["groups"])
    assert {n["why"] for n in view["whole_norms"]["not_checked"] if n["ranks"] == [0]} == {"rank_collision"}


def test_the_command_line_and_the_watcher_give_the_view_of_a_shared_folder(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "out"
    folder.mkdir()
    records = _dated(two_ranks(steps=range(4)))
    _folder(folder, {0: records[0], 1: records[1][:2]})
    looked = []

    def appended(evidence, path):
        looked.append(evidence[evidence_whole.WHOLE_CHECK]["groups"][0]["step"])
        if len(looked) == 1:
            _folder(folder, {1: records[1][2:]})

    out = tmp_path / "view.json"
    assert ev.watch(folder, out, rank="all", interval=0.0, polls=3, on_update=appended) == out
    assert looked == [1, 3]
    assert json.loads(out.read_text())[evidence_whole.WHOLE_CHECK] == _judges_block(records)
    monkeypatch.setattr("sys.argv", ["tensorquill", str(folder), "--rank", "all", "-o", str(tmp_path / "cli.json")])
    ev.main()
    printed = capsys.readouterr().out
    assert "Whole norms (ranks 0, 1, slices combined): step 3, whole gradient norm" in printed
    assert json.loads((tmp_path / "cli.json").read_text())[evidence_whole.WHOLE_CHECK] == _judges_block(records)


def test_thresholds_are_refused_for_a_shared_folder_whose_ranks_are_judged_with_the_defaults(tmp_path):
    _folder(tmp_path, _dated(two_ranks(steps=range(2))))
    with pytest.raises(ValueError, match="default thresholds"):
        ev.all_ranks_evidence(tmp_path, overload_threshold=3.0)


def test_the_mcp_all_ranks_status_reads_a_shared_folder(tmp_path):
    from tensorquill import mcp_server

    records = _dated(two_ranks(steps=range(3)))
    _folder(tmp_path, records)
    answer = mcp_server.get_all_ranks_status(mcp_server.Source(tmp_path), {})
    assert answer["source"]["kind"] == "records_folder" and answer["source"]["run_id"] == "r"
    assert answer["whole_norms"] == _judges_block(records)
    assert [(row["rank"], row["judged"]) for row in answer["per_rank"]] == [(0, True), (1, True)]



def test_the_mcp_whole_series_of_a_shared_folder_gives_every_steps_values_and_names_a_rank_kept_out(tmp_path):
    """MCP `get_series` with `whole` gives a shared folder's run every step's whole values, as it gives a store's run
    folder's, with the same rules as the folder's all-ranks view: a rank two processes wrote as is kept out by name."""
    from tensorquill import mcp_server

    records = _dated(two_ranks(steps=range(4)))
    _folder(tmp_path, records)
    series = mcp_server.get_series(mcp_server.Source(tmp_path), {"name": "w", "whole": True})
    (one,) = series["groups"]
    assert one["ranks"] == [0, 1] and one["steps"] == [0, 1, 2, 3]
    assert one["values"]["grad_norm"] == [5.0] * 4 and one["by_rank"] == {"0": [3.0] * 4, "1": [4.0] * 4}
    assert series["not_checked"] == []
    total = mcp_server.get_series(mcp_server.Source(tmp_path), {"name": "grad_norm", "whole": True})
    assert total["groups"][0]["steps"] == [0, 1, 2, 3]
    with (tmp_path / "r.rank1.4242.jsonl").open("w", encoding="utf-8") as out:
        for row in records[1]:
            out.write(json.dumps({**row, "attempt": row["attempt"] + 7}) + "\n")
    kept = mcp_server.get_series(mcp_server.Source(tmp_path), {"name": "w", "whole": True})
    assert kept["groups"] == []
    assert {(n["why"], tuple(n["ranks"])) for n in kept["not_checked"]} == {("rank_collision", (1,))}

def test_a_total_norm_recorded_whole_by_the_caller_is_said_to_be_the_jobs_not_a_slices():
    """OLMo-core reduces its total norm across ranks before the adapter records it (`record_grad_norm(whole=True)`);
    capture's own norms on a sharded model are each rank's slices."""
    whole = {(rank, step): {"clip_grad_norm": 5.4, "clip_grad_norm_whole": True} for rank in (0, 1) for step in range(2)}
    block = ev.build_evidence(two_ranks(steps=range(2), extra=whole)[1])["slices"]
    assert block["clip_grad_norm"] == "whole" and "clip_grad_norm is the job's total" in block["words"]
    own = {(rank, step): {"clip_grad_norm": 4.0} for rank in (0, 1) for step in range(2)}
    block = ev.build_evidence(two_ranks(steps=range(2), extra=own)[1])["slices"]
    assert "clip_grad_norm" not in block and "clip_grad_norm" not in block["words"]
    then_own = {**whole, **{(rank, 1): {"clip_grad_norm": 4.0} for rank in (0, 1)}}
    assert "clip_grad_norm" not in ev.build_evidence(two_ranks(steps=range(2), extra=then_own)[1])["slices"]


def _sent_to_one_server(tmp_path, first, second, ready):
    """Rank 0's records of two processes, each in a folder of its own node, sent to one server with
    `python -m tensorquill send`, the first node's before the second's: the store's run folder, its all-ranks view
    once `ready(view)`, and the two sends."""
    from _judge_harness import JudgedServer

    nodes = [tmp_path / "node0", tmp_path / "node1"]
    for node, rows in zip(nodes, (first, second)):
        node.mkdir()
        _folder(node, {0: [{**row, "ts": float(row["step"])} for row in rows]})
    folder = tmp_path / "store" / "runs" / "r"
    server = JudgedServer(tmp_path / "store")
    try:
        sent = [subprocess.run([sys.executable, "-m", "tensorquill", "send", str(node), "--endpoint", server.endpoint],
                               capture_output=True, text=True, timeout=120) for node in nodes]
        deadline = time.monotonic() + 60
        while True:
            view = ev.all_ranks_evidence(folder) if folder.is_dir() else None
            if view is not None and ready(view):
                break
            assert time.monotonic() < deadline, f"the store's view never got there: {view}"
            time.sleep(0.3)
    finally:
        assert server.terminate() == 0
    return folder, view, sent


def _rank_0_twice(attempt_apart=True, labelled=True):
    """The two processes of `_two_writers_of_rank_0`, each one's rows apart."""
    records = _two_writers_of_rank_0(_dated(two_ranks(steps=range(3))))
    first = [row for row in records[0] if row["attempt"] == records[0][0]["attempt"]]
    second = [row for row in records[0] if row["attempt"] != records[0][0]["attempt"]]
    if not attempt_apart:
        second = [{**row, "attempt": first[0]["attempt"]} for row in second]
    if not labelled:
        first, second = ([{k: v for k, v in row.items() if k != "slices"} for row in rows] for rows in (first, second))
    return first, second


def _stored_attempts(folder):
    return sorted(int(p.name.split("=")[1]) for p in (folder / "rank=0").glob("attempt=*"))


def _refused(view):
    return any(e["why"] == "rank_not_global" for e in (view.get(evidence_whole.WHOLE_CHECK) or {}).get("not_checked") or ())


def _judged_on(view, attempt):
    """Rank 0's report is current through its last step, step 2, of `attempt`."""
    detection = next((e["detection"] for e in view.get("ranks") or () if e["rank"] == 0), {})
    return (detection.get("judged") is True and detection.get("state") == "current"
            and detection.get("report_attempt") == attempt and detection.get("report_last_step") == 2)


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_two_nodes_sending_to_one_server_as_one_rank_are_refused_by_name_when_their_labels_say_so(tmp_path):
    """Ranks 0 and 1 of one start's process group both write as rank 0, each on a node of its own, and each node's
    folder is sent to one server. Each process took its own attempt, so the store keeps two attempts of rank 0 and
    judges rank 0 from the one claimed last. Each writer's label names its process-group rank, so the store's view
    and `whole_norms` refuse rank 0's slices by name (`rank_not_global`) and combine nothing."""
    first, second = _rank_0_twice()
    folder, view, sent = _sent_to_one_server(
        tmp_path, first, second, lambda view: _refused(view) and _judged_on(view, second[0]["attempt"]))
    assert [s.returncode for s in sent] == [0, 0]
    assert _stored_attempts(folder) == [first[0]["attempt"], second[0]["attempt"]]
    assert not (folder / "rank=1").exists()
    block = view[evidence_whole.WHOLE_CHECK]
    assert block["groups"] == []
    assert [(e["why"], e["ranks"], e["label_rank"], e["attempt"]) for e in block["not_checked"]] == [
        ("rank_not_global", [0], 1, second[0]["attempt"])]
    series = evidence_whole.whole_norms(folder)
    assert series["steps"] == [] and [(e["why"], e["ranks"]) for e in series["not_checked"]] == [("rank_not_global", [0])]
    detection = _entry(view, 0)["detection"]
    assert detection["judged"] and detection["stored_attempt"] == second[0]["attempt"]
    assert view["judged_ranks"] == [0] and view["unknown_ranks"] == []


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_two_nodes_sending_to_one_server_as_one_rank_in_one_attempt_are_refused_by_the_server(tmp_path):
    """The same two processes took the same attempt (one clock, one millisecond, as after a process group's barrier).
    The server keeps the first rows it is sent and answers the second sender that the store's copy is not its file's
    (a conflict, said by name; `send` exits 1). The store's view reads rank 0 from the first sender's rows and
    rank 1, which the label names, as `no_records`: nothing is combined."""
    first, second = _rank_0_twice(attempt_apart=False)
    folder, view, sent = _sent_to_one_server(
        tmp_path, first, second,
        lambda view: (view.get(evidence_whole.WHOLE_CHECK) or {}).get("not_checked") and _judged_on(view, first[0]["attempt"]))
    assert [s.returncode for s in sent] == [0, 1]
    said = sent[1].stdout + sent[1].stderr
    assert "(conflict)" in said and "the store's copy is not this file's" in said
    assert _stored_attempts(folder) == [first[0]["attempt"]]
    block = view[evidence_whole.WHOLE_CHECK]
    assert not any(group["params"] or "grad_norm" in group for group in block["groups"])
    assert [(e["why"], e["ranks"]) for e in block["not_checked"]] == [("no_records", [1])]
    series = evidence_whole.whole_norms(folder)
    assert [entry["step"] for entry in series["steps"]] == [0, 1, 2]
    assert all([(e["why"], e["ranks"]) for e in entry["not_checked"]] == [("no_records", [1])]
               and not any(group["params"] or "grad_norm" in group for group in entry["groups"])
               for entry in series["steps"])
    assert _entry(view, 0)["detection"]["stored_attempt"] == first[0]["attempt"]


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_two_nodes_sending_to_one_server_as_one_rank_without_a_label_are_not_told_apart(tmp_path):
    """Without the slices label (no sharded parameter) and with an attempt each, the two processes' rows are what a
    rank started twice gives: the store keeps two attempts of rank 0, judged from the one claimed last, and no reader
    names the collision. Only the server sees two senders claim one rank at once, and it says nothing of it in this
    version."""
    first, second = _rank_0_twice(labelled=False)
    folder, view, sent = _sent_to_one_server(
        tmp_path, first, second,
        lambda view: _judged_on(view, second[0]["attempt"]))
    assert [s.returncode for s in sent] == [0, 0]
    assert _stored_attempts(folder) == [first[0]["attempt"], second[0]["attempt"]]
    assert view.get(evidence_whole.WHOLE_CHECK) is None
    assert view["judged_ranks"] == [0] and view["unknown_ranks"] == [] and view["ranks_by_state"] == {"current": [0]}
    assert [(i["kind"], i["step"]) for i in _entry(view, 0)["incidents"]] == [("repeated_steps", 0)]
    assert "collision" not in json.dumps(view)
