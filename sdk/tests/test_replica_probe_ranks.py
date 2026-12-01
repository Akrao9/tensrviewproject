"""The cross-rank activation compare at two and three real ranks (Gloo, CPU, `DistributedDataParallel`, each rank on its
own data, the same probe batch), under a deadline that ends every process:

- clean ranks agree at every probe step, with no norm layer, with LayerNorm, and with BatchNorm that tracks no
  running statistics;
- BatchNorm with running statistics (`broadcast_buffers` at its default): each rank's statistics are its own at the
  probe (they change in its last training forward, and DDP broadcasts rank 0's only at the start of the next), so the
  outputs differ though nothing is wrong. Every step reads `not_compared` (`buffers_differ`), nothing is raised, the
  kind reads unavailable with why, and every reader says so; a buffer the forward mutates on one process only is the
  same case;
- a rank whose second block's output is shifted by 1e-3 in the probe's forward only, with the buffers equal, is named
  with three ranks and is inconclusive with two, as one incident over the three probe steps, and `replica_drift`
  stays quiet, since its weights are equal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import activation_compare as ac
from tensorquill import evidence as ev

from test_replica_probe_ddp import _ended, run_ranks

WORKER = Path(__file__).with_name("replica_probe_ranks_worker.py")


def _records(run: dict) -> list[dict]:
    return [r for rank in run["ranks"] for r in rank["records"]]


def _view(records: list[dict]) -> dict:
    by_rank: dict[int, list] = {}
    for record in records:
        by_rank.setdefault(record["rank"], []).append(record)
    return ev.combine_rank_evidence({rank: ev.build_evidence(own) for rank, own in by_rank.items()},
                                    replica_records=records)


@pytest.mark.parametrize("norm", ["none", "layer", "untracked"])
@pytest.mark.parametrize("world", [2, 3])
def test_clean_ranks_agree_at_every_probe_step(world: int, norm: str, tmp_path: Path) -> None:
    run = run_ranks(tmp_path / "clean", "--norm", norm, world=world, worker=WORKER)
    _ended(run)
    entries = ac.step_entries(_records(run))
    assert [(e["step"], e["result"], e.get("compared")) for e in entries] == [
        (step, "agree", list(range(world))) for step in (3, 7, 11)], entries
    assert all(e["blocks_compared"] == 3 and e["can_raise"] for e in entries)
    found = ac.compare_probes(_records(run))
    assert found["incidents"] == [] and ac.kind_check(found)[0]["value"] == "checked"


@pytest.mark.parametrize("norm", ["batch", "mutating"])
@pytest.mark.parametrize("world", [2, 3])
def test_buffers_that_differ_at_the_probe_are_not_compared_and_raise_nothing(world: int, norm: str,
                                                                              tmp_path: Path) -> None:
    run = run_ranks(tmp_path / norm, "--norm", norm, world=world, worker=WORKER)
    _ended(run)
    records = _records(run)
    entries = ac.step_entries(records)
    assert [(e["step"], e["result"], e.get("why")) for e in entries] == [
        (step, "not_compared", "buffers_differ") for step in (3, 7, 11)], entries
    if norm == "batch":
        # The outputs differ in every block: the false incident the buffers' check prevents.
        probed = [r["replica_probe"] for r in records if r.get("step") == 3 and "replica_probe" in r]
        for name in probed[0]["blocks"]:
            assert len({p["blocks"][name]["sig"] for p in probed}) > 1, name
        old = json.loads(json.dumps(records))
        for record in old:
            if "replica_probe" in record:
                del record["replica_probe"]["buffers"]  # a record written before the buffers were signed
        assert {e.get("why") for e in ac.step_entries(old)} == {"buffers_not_recorded"}
    found = ac.compare_probes(records)
    assert found["incidents"] == [] and found["not_compared"]["by_why"] == {"buffers_differ": 3}
    check = ac.kind_check(found)[0]
    assert check["value"] == "unavailable" and check["reason"].endswith(ac.BUFFERS_WORDS)
    view = _view(records)
    assert not [i for i in view["run_incidents"] if i["kind"] == ac.KIND]
    assert view["kind_checks"][ac.KIND]["reason"] == check["reason"]
    assert ac.BUFFERS_WORDS in ev._all_ranks_summary(view)
    from tensorquill.compact import compact_evidence

    assert ac.BUFFERS_WORDS in json.dumps(compact_evidence(view))


@pytest.mark.parametrize("world", [2, 3])
def test_a_rank_whose_probe_forward_is_corrupted_is_named_with_three_ranks(world: int, tmp_path: Path) -> None:
    run = run_ranks(tmp_path / "corrupt", "--corrupt", "1", world=world, worker=WORKER)
    _ended(run)
    records = _records(run)
    expected = ({"verdict": "attributed", "outliers": [1]} if world == 3
                else {"verdict": "inconclusive", "why": "two_ranks"})
    for entry in ac.step_entries(records):
        # The second block and the one after it differ; the first is equal.
        assert (entry["result"], entry["blocks_differ"], entry["attribution"]) == (
            "differ", ["module.blocks.1", "module.blocks.2"], expected), entry
    [incident] = ac.compare_probes(records)["incidents"]
    assert (incident["step"], incident["last_step"], incident["steps"]) == (3, 11, 3)
    # The weights are equal: replica_drift raises nothing from the same records.
    assert ev.compare_replicas(records)["replica_drift"] == []
    kinds = [i["kind"] for i in _view(records)["run_incidents"]]
    assert kinds == [ac.KIND], kinds


@pytest.mark.parametrize("case", ["frozen equal", "frozen differ", "subset"])
def test_parameters_the_observation_leaves_out_keep_the_ranks_from_being_compared(case: str, tmp_path: Path) -> None:
    """A frozen parameter (equal on every rank, or shifted on rank 1 only) and a `replica_params=` that selects a
    subset: the replica observation the peer check rests on does not cover the model, so no step is compared and
    nothing is raised. With the frozen weight differing, every block's output differs on rank 1 with every weight the
    observation lists equal: without the rule that is an incident that says the parameters hash equal."""
    more = {"frozen equal": ["--frozen", "equal"], "frozen differ": ["--frozen", "differ"], "subset": ["--subset"]}[case]
    run = run_ranks(tmp_path / case.replace(" ", "-"), *more, world=3, worker=WORKER)
    _ended(run)
    records = _records(run)
    entries = ac.step_entries(records)
    total, left = (10, 1) if case.startswith("frozen") else (10, 4)  # inp, three blocks' Linear and out: 10
    assert [(e["step"], e["result"], e.get("why"), e.get("observed"), e.get("parameters")) for e in entries] == [
        (step, "not_compared", "parameters_not_all_observed", total - left, total) for step in (3, 7, 11)], entries
    if case == "frozen differ":
        probed = [r["replica_probe"] for r in records if r.get("step") == 3 and "replica_probe" in r]
        assert all(len({p["blocks"][name]["sig"] for p in probed}) > 1 for name in probed[0]["blocks"])
        assert ev.compare_replicas(records)["replica_drift"] == []  # nor does the drift check see it
    found = ac.compare_probes(records)
    assert found["incidents"] == [] and ac.kind_check(found)[0]["value"] == "unavailable"
    view = _view(records)
    assert not [i for i in view["run_incidents"] if i["kind"] == ac.KIND]
    assert ac.PARAMETERS_WORDS in view["kind_checks"][ac.KIND]["reason"]


def test_every_reader_says_why_a_batchnorm_run_is_not_compared(tmp_path: Path) -> None:
    """Two real ranks with BatchNorm through a real server and its judge: the all-ranks view in Python, the command
    line's `--rank all` (text and --json), `runs`, the compact file and the MCP server's all-ranks status each say
    that the buffers differed, and the server's own run state reads degraded, as Python's does."""
    import os
    import subprocess
    import sys
    import time

    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer

    from tensorquill import flight
    from test_cross_rank_columns_not_read import _put

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    run = run_ranks(tmp_path / "batch", "--norm", "batch", world=2, worker=WORKER)
    _ended(run)
    records = _records(run)
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "1", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    run_id = records[0]["run_id"]
    folder = store / "runs" / run_id
    try:
        for rank in (0, 1):
            _put(server.endpoint, run_id, rank, [flight.record_to_row(r) for r in records if r["rank"] == rank])
        deadline = time.monotonic() + 120
        while "not_checked" not in (((ev.read_watchdog(folder / "watchdog.json") or {}).get("replica") or {}).get("probe") or {}):
            assert time.monotonic() < deadline, "the judge's object:\n" + "\n".join(server.err[-20:])
            time.sleep(0.1)
        deadline = time.monotonic() + 60
        while (ev.read_watchdog(folder / "watchdog.json") or {}).get("run_state", {}).get("state") != "degraded":
            assert time.monotonic() < deadline, ev.read_watchdog(folder / "watchdog.json").get("run_state")
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    view = ev.all_ranks_evidence(folder)
    assert view["kind_checks"][ac.KIND]["value"] == "unavailable" and view["run_state"]["state"] == "degraded"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def command(*argv) -> str:
        done = subprocess.run([sys.executable, "-m", "tensorquill", *argv], capture_output=True, text=True,
                              timeout=300, cwd=tmp_path, env=env)
        assert done.returncode == 0 and "Traceback" not in done.stderr, done.stdout + done.stderr
        return done.stdout

    said = {
        "view": json.dumps(view),
        "--rank all": command(str(folder), "--rank", "all", "-o", str(tmp_path / "all.json")),
        "--rank all --json": (tmp_path / "all.json").read_text(encoding="utf-8"),
        "runs": command("runs", str(store), "--json"),
        "runs text": command("runs", str(store)),
    }
    from tensorquill.compact import compact_evidence

    said["compact"] = json.dumps(compact_evidence(json.loads(said["--rank all --json"])))
    from test_mcp_server import Client

    client = Client(folder, cwd=tmp_path, log=tmp_path / "mcp.log")
    try:
        client.initialize()
        said["mcp"] = json.dumps(client.call("get_all_ranks_status"))
    finally:
        client.kill()
    missing = [reader for reader, text in said.items() if "buffers_differ" not in text and "buffers differed" not in text]
    assert missing == [], {reader: said[reader][:1500] for reader in missing}
