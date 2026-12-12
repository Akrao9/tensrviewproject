"""`resume_config_mismatch` through the judge, the server's intake and the readers of the store (Dec 12, 2026, lane C of
the detector validation): two ranks that each resumed with the accumulation doubled are judged by the judge worker
against the real server, each rank's report reads back as `build_evidence` on its file with the `resume_config`
block, the server classes the kind as an observation, and the all-ranks view gives one group naming both ranks."""

from __future__ import annotations

import json

import pytest

import tensorquill
from tensorquill import evidence as ev

from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged
from test_judge_worker import _incident_kinds, _last, _rank_differences, _write
from test_resume_config import KIND, run_records

pytestmark = [
    pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"),
    pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built"),
]


def test_two_ranks_resumed_with_another_accumulation_read_back_from_the_server_as_one_observation(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    files = {rank: _write(records, "cfg", rank, [{**r, "run_id": "cfg", "rank": rank}
                                                 for r in run_records({"grad_accum": 8})]) for rank in (0, 1)}
    lasts = {rank: _last(tensorquill.load_records(path, all_attempts=True)) for rank, path in files.items()}
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "cfg", lasts), "both ranks judged through their last step")
        assert [d for rank, path in files.items() for d in _rank_differences(served, "cfg", rank, path)] == []
        assert all(KIND in kinds for kinds in _incident_kinds(served, "cfg").values())
        report = json.loads((served.store / "runs" / "cfg" / "rank=0" / "incidents.json").read_text())
        assert report["resume_config"]["loads"][0]["state"] == "differs"
        code, body = served.get("/v1/runs")
        assert code == 200, body
        [row] = [r for r in body["runs"] if r["run_id"] == "cfg"]
        assert set(row["incidents"]) == {"observation"}, row
        view = ev.all_ranks_evidence(served.store / "runs" / "cfg")
        groups = [g for g in view["incident_groups"] if g["kind"] == KIND]
        assert [(g["class"], g["step"], g["ranks"]) for g in groups] == [("observation", 10, [0, 1])]
        assert view["kind_checks"][KIND]["value"] == "checked"
        assert view["run_state"]["state"] != "unhealthy"
    finally:
        assert served.stop() == 0, served.said()
