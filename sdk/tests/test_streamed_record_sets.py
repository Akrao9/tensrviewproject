"""The record sets' own checks, and the shared harness that sends records to a server.

- The record sets of `_records.py` (`everything`, `one_parameter`, `moe_edges`, `edges`, and the system runs of
  `test_evidence_system.py`) are checked here for what `build_evidence` finds in them: each kind planted where it
  was planted, and the rules each set was written to reach (a spike dated at its first high step and made on its
  third, onsets past the twenty an incident lists, the MoE rules before a baseline, the layer order of a model whose
  block names do not sort). These need neither pyarrow nor the server binary.
- `Stream` sends one rank's records to a server a stretch at a time and waits for the rank's `incidents.json` to
  cover them. It starts the server through `_judge_harness.start_server`: the judge beside it
  (`python -m tensorquill serve`), whose reports are the rank's `incidents.json`, or with `judge=False` the server
  alone, which stores parts and writes no report. Other test files use it, with `FAST` and the record sets
  imported from here.
- Two tests run the server: one with no judge beside it writes no `incidents.json`, and the parts a server stores
  give Python the layer order of the records sent. They need `pyarrow` (the `flight` extra) and the server binary
  (`cargo build --manifest-path server/Cargo.toml`, or `TENSORQUILL_SERVER_BIN`).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import pytest

import tensorquill

from _judge_harness import HAS_BINARY, start_server

# The record sets, `differences` and `reference` live in _records.py since Nov 30, 2026; imported
# back here so that every `from test_streamed_record_sets import ...` keeps working.
from _records import (  # noqa: F401
    ATTEMPT_KINDS, DATA_KINDS, PORTED, RUN, differences, edges, everything, moe_edges, one_parameter, record, reference,
    wobble,
)

FAST = ("--flush-steps", "50", "--flush-seconds", "0.2")


def needs_server() -> None:
    """Skip the calling test without the Flight client or the server binary, which it sends records to."""
    pytest.importorskip("pyarrow.flight")
    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")


def kinds_and_steps(records) -> list[tuple[str, int]]:
    """Python's incidents of the kinds `PORTED` names, as (kind, step)."""
    return [(i["kind"], i["step"]) for i in reference(records)]


def flagged(records):
    """The MoE samples Python flags: how many, and the last step."""
    steps = [
        s["step"] for s in tensorquill.build_evidence(records)["samples"]
        if not s.get("missing") and s["routed_tokens"] > 0 and (s["overloaded"] or s["dead"])
    ]
    return {"samples": len(steps), "last_step": max(steps, default=None)}


class Stream:
    """One rank's `.jsonl` file, sent to a server a stretch at a time. The server is started through
    `_judge_harness.start_server`: with the judge beside it, or alone with `judge=False`."""

    def __init__(self, tmp_path: Path, *server_args: str, run: str = RUN, server=None, judge: bool = True) -> None:
        self.store = tmp_path / "store"
        self.run = run
        self.file = tmp_path / f"{run}.rank0.jsonl"
        self.file.write_text("")
        self.server_args = server_args
        self.judge = judge
        self.server = server or start_server(self.store, *server_args, judge=judge)
        self.sent: list[dict] = []

    def restart(self) -> None:
        assert self.server.terminate() == 0
        self.server = start_server(self.store, *self.server_args, judge=self.judge)

    @property
    def incidents_file(self) -> Path:
        return self.store / "runs" / self.run / "rank=0" / "incidents.json"

    def send(self, records: list[dict]) -> dict:
        """Append `records`, send them, and return the rank's report once it covers them."""
        from tensorquill.flight import send_file

        with self.file.open("a", encoding="utf-8") as out:
            for record in records:
                out.write(json.dumps(record) + "\n")
        self.sent.extend(records)
        assert send_file(self.file, self.server.endpoint, self.run, timeout=30.0)
        deadline = time.monotonic() + 10
        while True:
            # The report is written after the part is stored, so it may lag a moment.
            try:
                document = json.loads(self.incidents_file.read_text(encoding="utf-8"))
                if document["last_step"] == records[-1]["step"] and document["attempt"] == records[-1].get("attempt", 0):
                    return document
            except (FileNotFoundError, ValueError):
                pass
            assert time.monotonic() < deadline, "no report on the rows the server stored"
            time.sleep(0.05)


def test_the_fixture_has_every_kind_the_server_reports():
    found = reference(everything())
    assert {i["kind"] for i in found} == PORTED - ATTEMPT_KINDS - DATA_KINDS
    by_kind = {i["kind"]: i for i in found}
    assert (by_kind["stalled_weights"]["step"], by_kind["stalled_weights"]["parameters"]) == (245, ["w2"])
    assert by_kind["stalled_weights"]["optimizer"] == {"state": "known", "not_held": ["w2"], "not_held_count": 1, "held_count": 0}
    assert (by_kind["loss_scale_trouble"]["step"], by_kind["loss_scale_trouble"]["reason"]) == (271, "skips")
    assert by_kind["non_finite"] == {**by_kind["non_finite"], "step": 40, "layers": ["blk2"],
                                     "gradients": ["<total>", "<total before clipping>"]}
    assert by_kind["replica_drift"]["step"] == 175 and set(by_kind["replica_drift"]["parameters"]) == {"w1", "w2"}
    assert (by_kind["moe_imbalance"]["step"], by_kind["moe_imbalance"]["overloaded"]) == (60, list(range(9, 16)))
    assert by_kind["grad_spike"]["step"] == 150 and by_kind["grad_spike"]["spike_steps"] == [150, 151, 220]
    assert by_kind["grad_spike"]["parameters"][0]["name"] == "w2"
    assert by_kind["grad_spike"]["parameters"][0]["rising_since"] < 150
    assert by_kind["activation_spike"]["step"] == 130
    # blk0 shows it first but blk1 has the larger ratio: the first block in the model leads.
    spike_modules = by_kind["activation_spike"]["modules"]
    assert [m["module"] for m in spike_modules] == ["blk0", "blk1"] and spike_modules[0]["ratio"] < spike_modules[1]["ratio"]
    starved = {(e["layer"], e["expert"]) for e in by_kind["starved_experts"]["experts"]}
    assert (2, 8) in starved and (1, 20) in starved  # router b's expert 8, and router a's after its collapse
    assert math.isnan(by_kind["grad_spike"]["scalars"]["sometimes_nan"]["value"]) is False  # 150 % 7 != 0
    assert by_kind["moe_imbalance"]["scalars"]["train/loss"]["median_before"] is not None


def test_the_one_parameter_fixture_shows_what_the_totals_cannot():
    records = one_parameter()
    by_kind = {i["kind"]: i for i in reference(records)}
    # Every weight of the fixture is bfloat16: the stalls of those an optimizer holds are shown apart and are not
    # incidents by default, while `late`, which no optimizer holds, is one (at its own onset, 329); the stall is read
    # below as an incident, with every stall judged as before that option.
    assert set(by_kind) == {"grad_spike", "stalled_weights"}
    assert (by_kind["stalled_weights"]["step"], by_kind["stalled_weights"]["parameters"]) == (329, ["late"])
    below = tensorquill.build_evidence(records)["kind_checks"]["stalled_weights"]["below_precision"]
    assert (below["step"], below["count"], below["trained_before"]) == (39, 4, 1)
    by_kind.update({i["kind"]: i for i in tensorquill.build_evidence(records, below_precision="incident")["incidents"]})
    spike = by_kind["grad_spike"]
    assert (spike["step"], spike["trigger"], spike["sustained"]) == (250, "parameter", 3)
    assert [p["name"] for p in spike["parameters"]] == ["small", "a_tiny"] and spike["parameters"][0]["rising_since"] == 250
    assert 80 < spike["parameters"][0]["ratio"] < 125 and 48 < spike["parameters"][1]["ratio"] < 75
    assert spike["ratio"] < 1.3 and spike["spike_count"] == 0
    # The logged values are those of the step the incident is dated at, not of the step that made it.
    assert "scalars" not in spike  # nothing was logged on step 250
    # Not before it has lasted three recorded steps, and never for the one- and two-step excursions.
    assert [i["kind"] for i in reference(records[:252])] == []  # `late` stalls only from step 329
    assert [i["step"] for i in reference(records[:253]) if i["kind"] == "grad_spike"] == [250]
    stalled = by_kind["stalled_weights"]
    assert (stalled["step"], stalled["parameters"], stalled["stalled"]) == (39, ["norm_a", "norm_b"], 2)
    assert stalled["weight_dtypes"] == {"bfloat16": 10}
    assert [(o["step"], o["parameters"], o["trained_before"]) for o in stalled["onsets"]] == [
        (39, ["norm_a", "norm_b"], 0), (229, ["frozen", "a_idle"], 1), (329, ["late"], 1)]
    assert stalled["onsets"][2]["optimizer"] == {"state": "known", "not_held": ["late"], "not_held_count": 1, "held_count": 0}
    assert stalled["onsets"][1]["optimizer"]["not_held_count"] == 0
    assert (stalled["stalled_total"], stalled["onsets_omitted"]) == (5, 0)  # `flicker` never makes three in a row


def test_a_parameter_is_judged_from_its_eleventh_recorded_step():
    # Ten norms are the history the rule asks for, so an excursion from step 10 is dated at step 10.
    records = [
        record(step, grad_norms={"big": 10.0 * wobble(step), "small": 0.02 * wobble(step, 2) * (100.0 if step >= 10 else 1.0)},
               grad_norm=10.0 * wobble(step))
        for step in range(20)
    ]
    spike = next(i for i in reference(records) if i["kind"] == "grad_spike")
    assert (spike["step"], spike["trigger"], spike["baseline"]) == (10, "parameter", pytest.approx(10.0, rel=0.11))
    # Made on its third high step (12) and dated at its first. These cut points were held only by comparison with
    # the server's report until Nov 30, 2026; the values are what Python gave then.
    assert {upto: kinds_and_steps(records[:upto]) for upto in (12, 13, 20)} == {
        12: [], 13: [("grad_spike", 10)], 20: [("grad_spike", 10)]}


def test_excursions_that_last_to_the_same_record_from_different_steps_give_the_earliest():
    # `a` is high from step 30 but has no gradient on step 31; `b` is high from step 31. Both have
    # lasted three recorded steps at step 33: the incident is step 30 and names `a` alone.
    records = []
    for step in range(40):
        norms = {"big": 10.0 * wobble(step), "b": 0.02 * wobble(step, 1) * (90.0 if step >= 31 else 1.0),
                 "a": 0.02 * wobble(step, 2) * (50.0 if step >= 30 else 1.0)}
        if step == 31:
            del norms["a"]
        records.append(record(step, grad_norms=norms, grad_norm=10.0 * wobble(step), scalars={"loss": float(step)}))
    spike = next(i for i in reference(records) if i["kind"] == "grad_spike")
    assert (spike["step"], [p["name"] for p in spike["parameters"]]) == (30, ["a"])
    # Dated at step 30 and made at step 33: the logged values are step 30's.
    assert spike["scalars"]["loss"] == {"value": 30.0, "median_before": 14.5}
    assert reference(records[:33]) == []
    # The cut points the server was held to until Nov 30, 2026, with what Python gave then.
    assert {upto: kinds_and_steps(records[:upto]) for upto in (33, 34, 40)} == {
        33: [], 34: [("grad_spike", 30)], 40: [("grad_spike", 30)]}


def test_more_onsets_than_an_incident_lists_are_counted():
    # 25 parameters stop one after another, one per weight check: 20 onsets are listed, 5 counted.
    names = [f"w{i:02}" for i in range(25)]
    records = []
    for step in range(300):
        values = {"grad_norms": {name: 1.0 for name in names}, "grad_norm": 5.0}
        if step % 5 == 4 and step > 4:
            values["weights_unchanged"] = [name for i, name in enumerate(names) if step >= 100 + 5 * i]
        records.append(record(step, **values))
    stalled = next(i for i in reference(records) if i["kind"] == "stalled_weights")
    assert (len(stalled["onsets"]), stalled["onsets_omitted"], stalled["stalled_total"]) == (20, 5, 25)
    assert [o["parameters"] for o in stalled["onsets"][:2]] == [["w00"], ["w01"]]
    assert all(o["trained_before"] == 1 and o["optimizer"]["state"] == "unknown" for o in stalled["onsets"])

    # The cut points the server was held to until Nov 30, 2026, with what Python gave then: one incident, dated
    # at the first onset, whose listed and counted onsets grow with the run.
    def onsets(upto):
        [found] = [i for i in reference(records[:upto]) if i["kind"] == "stalled_weights"]
        return found["step"], len(found["onsets"]), found["onsets_omitted"], found["stalled_total"]

    assert [onsets(upto) for upto in (120, 215, 300)] == [(114, 2, 0, 2), (114, 20, 1, 21), (114, 20, 5, 25)]
    assert all(kinds_and_steps(records[:upto]) == [("stalled_weights", 114)] for upto in (120, 215, 300))


def test_moe_rules_before_a_baseline_and_without_an_overloaded_expert():
    records = moe_edges()
    samples = {(s["step"], s["router"]): s for s in tensorquill.build_evidence(records)["samples"]}
    assert samples[(3, "early")]["overload_rule"]["rule"] == "collapse" and samples[(3, "early")]["overloaded"] == [1, 2, 3, 4]
    assert samples[(12, "quiet")]["dead"] == [7, 8] and samples[(12, "quiet")]["overloaded"] == []
    assert flagged(records) == {"samples": 3 + 18, "last_step": 29}
    # The stretches the server was held to: `test_stretches_and_resumes_in_python.py`.


def test_each_gate_1_fixture_has_its_one_planted_incident():
    # The seven bake-off fixtures (four MoE shapes, a gradient spike, an activation
    # outlier), each planted with one failure and made through the SDK's own pipeline.
    # Their whole evidence is held by the golden files (`test_golden.py`).
    bakeoff = Path(__file__).resolve().parents[2] / "experiments" / "moe-bakeoff"
    if not (bakeoff / "generate.py").exists():
        pytest.skip("the bake-off experiment is not in this checkout")
    sys.path.insert(0, str(bakeoff))
    try:
        import generate
    finally:
        sys.path.remove(str(bakeoff))
    for name, fixture in generate.BY_NAME.items():
        assert len(reference(fixture.records())) == 1, name


def test_rules_the_long_run_does_not_reach():
    runs = edges()
    found = {name: reference(records) for name, records in runs.items()}
    summary = {name: [(i["kind"], i["step"]) for i in incidents] for name, incidents in found.items()}
    assert summary == {
        "bad-parameter": [("non_finite", 5)], "skipped": [("non_finite", 6)], "low-scale": [("loss_scale_trouble", 4)],
        "unknown-owner": [("stalled_weights", 6), ("non_finite", 4)], "no-owner-recorded": [("stalled_weights", 2)],
        "zero-gradient": [], "apart": [("replica_drift", 3)],
    }
    assert found["bad-parameter"][0]["gradients"] == ["w2"] and found["skipped"][0]["layers"] == ["blk"]
    assert found["unknown-owner"][0]["optimizer"]["state"] == "unknown"


def test_a_server_with_no_judge_beside_it_writes_no_incidents_file(tmp_path):
    needs_server()
    from tensorquill.flight import send_file

    stream = Stream(tmp_path, *FAST, judge=False)
    with stream.file.open("a", encoding="utf-8") as out:
        for item in everything(120):
            out.write(json.dumps(item) + "\n")
    assert send_file(stream.file, stream.server.endpoint, RUN, timeout=30.0)
    assert stream.server.terminate() == 0
    assert list((stream.store / "runs" / RUN / "rank=0").glob("attempt=*/part-*.parquet"))
    assert not stream.incidents_file.exists()


def _unpadded_layers_run(blocks=12, first=2, steps=60):
    """`model.layers.0` to `model.layers.11`, whose alphabetical order (0, 1, 10, 11, 2, ...) is not the model's.
    From step 40 a fault starting in block `first` shows in every later block, larger with depth."""
    out = []
    for step in range(steps):
        layers = {}
        for b in range(blocks):
            amax = 10.0 * (6 + b if step == 40 and b >= first else 1)
            layers[f"model.layers.{b}"] = {"mean": 0.0, "std": 1.0, "abs_max": amax, "zero_frac": 0.0}
        out.append(record(step, layers=layers))
    return out


def test_a_spike_leads_with_the_first_block_in_the_model_not_the_first_by_name():
    records = _unpadded_layers_run()
    expected = next(i for i in reference(records) if i["kind"] == "activation_spike")
    assert [m["module"] for m in expected["modules"]][:2] == ["model.layers.2", "model.layers.11"]


def test_the_stored_parts_keep_the_model_s_block_order(tmp_path):
    """What Python makes of the Parquet parts a server stored from the same records: the layers in the order they
    were recorded, and the spike led by the first block in the model. The server stores only (no judge)."""
    needs_server()
    from tensorquill.flight import send_file

    records = _unpadded_layers_run()
    stream = Stream(tmp_path, *FAST, judge=False)
    try:
        stream.file.write_text("".join(json.dumps(item) + "\n" for item in records))
        assert send_file(stream.file, stream.server.endpoint, RUN, timeout=30.0)
    finally:
        assert stream.server.terminate() == 0
    stored = tensorquill.load_records(stream.store / "runs" / RUN / "rank=0")
    assert len(stored) == len(records)
    assert list(stored[0]["layers"]) == [f"model.layers.{b}" for b in range(12)]
    from_parts = next(i for i in tensorquill.build_evidence(stored)["incidents"] if i["kind"] == "activation_spike")
    assert [m["module"] for m in from_parts["modules"]][:2] == ["model.layers.2", "model.layers.11"]


# --- GPU memory, NVML and data wait (evidence_system.py) ----------------------------------------


def test_the_system_edges_give_these_incidents():
    from tensorquill.evidence_system import SYSTEM_KINDS
    from test_evidence_system import edges as system_edges

    def system_incidents(records):
        return [i for i in tensorquill.build_evidence(records)["incidents"] if i["kind"] in SYSTEM_KINDS]

    runs = system_edges()
    summary = {name: [(i["kind"], i["step"]) for i in system_incidents(records)] for name, records in runs.items()}
    assert summary == {
        "rise": [("input_starvation", 50)], "resume": [], "unavailable": [],
        "odd": [("allocator_retries", 13), ("hardware_errors", 12), ("gpu_throttled", 11)],
        "small": [("memory_growth", 60)],  # at 50 the rise is 60 MiB
        "large": [("hardware_errors", 70)],
    }
    assert system_incidents(runs["large"])[0]["xid"] == [79, 48]


def test_twelve_stretches_of_nine_attempts_streamed_to_a_judged_server_give_python_s_answer(tmp_path):
    """The resumes and restarts of `test_stretches_and_resumes_in_python.py` (nine attempts in twelve stretches)
    sent to a server with the judge beside it, a stretch at a time: after each stretch the judge's report holds
    the incidents `build_evidence` gives on the records sent so far, and at the end the server's own Parquet, read
    back, gives Python the same answer (the holder of the deleted server test's last read of the store)."""
    needs_server()
    from test_stretches_and_resumes_in_python import _resume_stretches

    stream = Stream(tmp_path, *FAST)
    try:
        for name, records in _resume_stretches():
            document = stream.send(records)
            want = tensorquill.build_evidence(stream.sent)
            assert [(i["kind"], i["step"]) for i in document["incidents"]] == \
                [(i["kind"], i["step"]) for i in want["incidents"]], name
    finally:
        assert stream.server.terminate() == 0
    from_store = tensorquill.build_evidence(stream.store / "runs" / RUN, rank=0)
    want = tensorquill.build_evidence(stream.sent)
    assert differences(want["incidents"], from_store["incidents"]) == []
    assert {i["kind"] for i in want["incidents"]} >= ATTEMPT_KINDS
