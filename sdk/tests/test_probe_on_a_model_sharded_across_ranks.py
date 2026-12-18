"""The probe on a model FSDP2 shards across two ranks: a coordinated pass that every rank runs at the same step.

Each case is real processes over Gloo on the CPU (`fsdp_probe_worker.py`, run by `_probe_ranks_harness.py` under a
deadline that ends every process), with rank 1's sink healthy unless a case says otherwise. FSDP2 on the CPU needs
PyTorch 2.7, so every case here skips on 2.6. Every case runs twice (`reader_on`): as written, and with the model ended
by a layer of attention through a kernel of the tests' own and an attention reader on every rank (macOS, PyTorch 2.15.0,
Dec 18, 2026: 72 passed in 214 s).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import _probe_ranks_harness as harness
from _probe_ranks_harness import DEADLINE, needs_cpu_fsdp2, probes, where

pytestmark = needs_cpu_fsdp2

STEPS, PROBE_EVERY = 16, 4
SCHEDULED = list(range(PROBE_EVERY - 1, STEPS, PROBE_EVERY))
HEALTHY = ("--stop-at", "-1")


def _ended_together(run: dict, steps: int = STEPS) -> None:
    assert all(r["in_time"] for r in run["ranks"]), f"a rank did not finish in {DEADLINE:.0f} s: {where(run)}"
    assert [r["code"] for r in run["ranks"]] == [0] * len(run["ranks"]), where(run)
    assert [r["steps"] for r in run["ranks"]] == [steps] * len(run["ranks"]), where(run)


@pytest.fixture(scope="module", autouse=True, params=["sdpa", "reader"])
def reader_on(request):
    """Every case twice: as written, and with `--attention-reader` given to every run, which ends the model with a
    layer of attention through a kernel of the tests' own and gives every rank's `init` an attention reader."""
    if request.param == "sdpa":
        yield request.param
        return
    run = harness.run
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(harness, "run", lambda flavor, out, *more, **kw: run(flavor, out, *more, "--attention-reader", **kw))
        yield request.param


@pytest.fixture(scope="module")
def without_probe(tmp_path_factory: pytest.TempPathFactory, reader_on: str) -> dict:
    run = harness.run("fsdp2", tmp_path_factory.mktemp("without") / "run", *HEALTHY, "--no-probe", "--save", steps=STEPS)
    _ended_together(run)
    return run


def _same_parameters(run: dict, without: dict) -> None:
    for rank, (r, w) in enumerate(zip(run["ranks"], without["ranks"])):
        assert r["params"].keys() == w["params"].keys()
        for name in r["params"]:
            assert torch.equal(r["params"][name], w["params"][name]), f"rank {rank}'s {name} moved"
        assert torch.equal(r["rng"]["torch"], w["rng"]["torch"]) and r["rng"]["python"] == w["rng"]["python"], rank


@pytest.mark.parametrize("place", ["before", "inside", "after"])
def test_a_probe_that_raises_on_one_rank_leaves_every_rank_training_and_the_run_unchanged(
    place: str, tmp_path: Path, without_probe: dict
) -> None:
    """Rank 1's probe raises at its second probe step (step 7), before, inside or after the model's forward: both
    ranks train every step inside the deadline, rank 1's record of that step holds the error, rank 0's the results,
    and the parameters and random streams at the end are those of the run without a probe, bit for bit."""
    run = harness.run("fsdp2", tmp_path / place, *HEALTHY, "--raise", place, "--save", steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert [zero["entered"], one["entered"]] == [len(SCHEDULED)] * 2, where(run)
    assert [step for step, _ in probes(zero["records"])] == SCHEDULED
    assert all("error" not in p and p["histograms"] for _, p in probes(zero["records"]))
    found = dict(probes(one["records"]))
    assert sorted(found) == SCHEDULED
    assert f"raises {place} the forward" in found[7].get("error", ""), found[7]
    assert all("error" not in found[s] and found[s]["histograms"] for s in SCHEDULED if s != 7), found
    _same_parameters(run, without_probe)


def test_every_probe_step_is_announced_to_the_heartbeat_on_both_ranks_the_stopped_one_too(tmp_path: Path) -> None:
    """The guard's scenario (rank 1's sink fails from step 5): each rank's heartbeat is told `probe` before each of
    its probes starts and `train` after it ends, the stopped rank's at every probe step after its stop too, so a rank
    awaited inside the probe's gathers reads as a pause to the server, not as a hang."""
    run = harness.run("fsdp2", tmp_path / "run", steps=STEPS)
    _ended_together(run)
    for rank, r in enumerate(run["ranks"]):
        assert r["entered"] == len(SCHEDULED), where(run)
        shown = [p for p in r["phases"] if not p.startswith("stopped")]
        assert shown == [line for n in range(1, len(SCHEDULED) + 1)
                         for line in ("phase probe", f"probe {n} start", f"probe {n} end", "phase train")], (rank, r["phases"])
    assert "stopped sink_error" in run["ranks"][1]["phases"]


def test_a_rank_that_enters_the_probe_late_is_awaited_inside_it_as_a_declared_pause(tmp_path: Path) -> None:
    """Rank 1 sleeps 1.5 s before each probe step's optimizer step, and every sink write is slow, so each rank's writer
    is writing while its probe runs: rank 0 waits for rank 1 inside its probe's gathers, after its heartbeat was told
    `probe` and before its probe's own code starts, and both train every step with every probe recorded."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-slow", "1.5", "--slow-sink", "0.05", steps=8)
    _ended_together(run, steps=8)
    zero = run["ranks"][0]
    starts = {line: at for at, line in zero["timed_phases"]}
    told = [at for at, line in zero["timed_phases"] if line == "phase probe"]
    assert told and starts["probe 1 start"] - told[0] > 1.0, zero["timed_phases"]
    for r in run["ranks"]:
        assert [step for step, p in probes(r["records"]) if p.get("histograms")] == [3, 7], where(run)


@pytest.mark.parametrize("more, words", [
    (("--rank1-probe-every", "8"), "probe_every=8"),
    (("--rank1-no-probe",), "probe=False"),
    (("--rank1-start-step", "4"), "start_step=4"),
])
def test_probe_options_that_differ_between_ranks_turn_the_probe_off_on_every_rank(
    more: tuple[str, ...], words: str, tmp_path: Path
) -> None:
    """Compared at `init` through the process group's store: the probe is off on every rank with a probe, said once,
    the first record names the difference, the callback is never entered and both ranks train every step."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, *more, steps=8)
    _ended_together(run, steps=8)
    zero, one = run["ranks"]
    assert zero["entered"] == one["entered"] == 0, where(run)
    note = zero["records"][0]["probe"]["not_run"]
    assert "differ" in note and words in note, note
    assert [step for step, _ in probes(zero["records"])] == [0]
    assert zero["log"].count("the probe is off") == 1, zero["log"]


def test_a_rank_that_never_calls_init_turns_the_probe_off_once_the_wait_runs_out(tmp_path: Path) -> None:
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-no-init", "--wait", "2", steps=8)
    _ended_together(run, steps=8)
    zero = run["ranks"][0]
    assert zero["entered"] == 0, where(run)
    note = zero["records"][0]["probe"]["not_run"]
    assert "rank 1 of 2 did not give its probe options" in note and "within 2 s" in note, note


def test_a_rank_whose_store_cannot_be_reached_turns_the_probe_off_and_so_do_the_others(tmp_path: Path) -> None:
    """Rank 1 cannot put its options in the store: its probe is off with that reason, and rank 0, missing them, turns
    its own off when its wait runs out, so neither enters a probe that the other skips."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-store", "fails", "--wait", "2", steps=8)
    _ended_together(run, steps=8)
    zero, one = run["ranks"]
    assert zero["entered"] == one["entered"] == 0, where(run)
    assert "did not give its probe options" in zero["records"][0]["probe"]["not_run"]
    assert "could not read the process group's store" in one["records"][0]["probe"]["not_run"]
    assert "cannot be reached" in one["records"][0]["probe"]["not_run"]


def test_a_rank_that_cannot_read_the_store_gives_no_options_and_the_probe_is_off_on_every_rank(tmp_path: Path) -> None:
    """Rank 1 can write to the store and not read it: it finds that out before it puts its options in, turns its probe
    off without giving them, and rank 0, missing them, turns its own off when its wait runs out."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-store", "reads-fail", "--wait", "2", steps=8)
    _ended_together(run, steps=8)
    zero, one = run["ranks"]
    assert zero["entered"] == one["entered"] == 0, where(run)
    assert "did not give its probe options" in zero["records"][0]["probe"]["not_run"]
    assert "could not read the process group's store" in one["records"][0]["probe"]["not_run"]


def test_a_store_that_fails_once_a_rank_gave_its_options_leaves_it_running_the_probe_on_them(tmp_path: Path) -> None:
    """Rank 1 reads the store once and puts its options in, and every read after fails: rank 0 finds every rank's
    options the same and runs the probe, rank 1 runs it on its own options and says why, and both run it at every probe
    step. Had their options differed, rank 1 would run a probe rank 0 does not: the one case the exchange leaves open."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-store", "reads-fail-later", "--wait", "2", steps=8)
    _ended_together(run, steps=8)
    zero, one = run["ranks"]
    assert zero["entered"] == one["entered"] == 2, where(run)
    assert "runs the probe on its own options" in one["log"], one["log"]
    for r in (zero, one):
        assert [step for step, p in probes(r["records"]) if p.get("histograms")] == [3, 7]


def test_a_rank_whose_verdict_cannot_be_written_keeps_the_off_it_formed_when_the_options_differ(tmp_path: Path) -> None:
    """Rank 1 has another `probe_every` and its store refuses `compare_set`: it found the options differ, so it turns
    its probe off with that reason, as rank 0 does, instead of running the probe at its own steps alone."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-probe-every", "8", "--rank1-store",
                      "verdict-fails", "--wait", "2", steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert zero["entered"] == one["entered"] == 0, where(run)
    assert "differ" in one["records"][0]["probe"]["not_run"], one["records"][0]["probe"]


def test_a_rank_whose_options_land_after_its_write_timed_out_leaves_no_rank_running_the_probe_alone(
    tmp_path: Path
) -> None:
    """Rank 1's write of its options gives up after its wait (1 s) and lands a second later, inside rank 0's wait
    (5 s): rank 1 puts the verdict off first, so rank 0, which then finds every rank's options, takes that verdict and
    neither runs the probe."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-store", "set-lands-late", "--rank1-wait", "1",
                      "--wait", "5", steps=8)
    _ended_together(run, steps=8)
    zero, one = run["ranks"]
    assert zero["entered"] == one["entered"] == 0, where(run)
    assert "could not put its probe options" in one["records"][0]["probe"]["not_run"]
    assert "could not put its probe options" in zero["records"][0]["probe"]["not_run"]


def test_a_store_that_fails_for_a_while_after_a_rank_gave_its_options_is_retried_within_the_wait(
    tmp_path: Path
) -> None:
    """Rank 1's reads fail for one second after it put its options in and then work again: it retries them within its
    wait, takes the verdict the ranks agreed, and runs the probe at every probe step with rank 0 without falling back
    on its own options."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-store", "reads-fail-for-a-while", "--wait", "5",
                      steps=8)
    _ended_together(run, steps=8)
    zero, one = run["ranks"]
    assert zero["entered"] == one["entered"] == 2, where(run)
    assert "runs the probe on its own options" not in one["log"], one["log"]


def test_a_rank_whose_init_raises_gives_no_options_and_the_probe_is_off_on_the_others(tmp_path: Path) -> None:
    """Rank 1's init raises at the end of making its session, so it trains on with no session: the ranks' options
    are compared last in making a session, so rank 1 gave none, and rank 0 turns its probe off when its wait runs
    out instead of running it alone."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-init-raises", "--wait", "2", steps=8)
    _ended_together(run, steps=8)
    zero, one = run["ranks"]
    assert any("init raised" in line for line in one["trace"]), where(run)
    assert zero["entered"] == one["entered"] == 0, where(run)
    assert "rank 1 of 2 did not give its probe options" in zero["records"][0]["probe"]["not_run"]


def test_ranks_that_close_and_reopen_where_one_ranks_new_init_raises_leave_no_closed_session_probing_alone(
    tmp_path: Path
) -> None:
    """Every rank closes its session at step 2 and opens a new one on the same model; rank 1's new init raises and it
    trains on with none. Each rank's closed session stops counting as the new init starts, whether that init then
    makes its session or raises, so rank 0's new session, which rank 1 gave no options, turns its probe off, and no
    rank runs the probe's pass alone at step 4 or 8."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--reopen-at", "2", "--rank1-reopen-raises", "--wait", "2",
                      steps=8)
    _ended_together(run, steps=8)
    zero, one = run["ranks"]
    assert any("init raised" in line for line in one["trace"]), where(run)
    assert any("session reopened" in line for line in zero["trace"]), where(run)
    assert zero["entered"] == one["entered"] == 0, where(run)


def test_ranks_that_resume_at_the_same_step_agree_on_the_probe_steps(tmp_path: Path) -> None:
    """Both ranks start a session at step 6, as a resume does: each counts its probe steps from the session's own
    start, every `probe_every`-th step it ends, as a session on one process does (`Session._cadence`), so both
    probe at steps 9 and 13."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--start-step", "6", steps=8)
    _ended_together(run, steps=8)
    for r in run["ranks"]:
        assert r["entered"] == 2 and [step for step, _ in probes(r["records"])] == [9, 13], where(run)


def test_a_probe_step_that_is_also_an_evaluation_and_a_save_trains_on_unchanged(
    tmp_path: Path, without_probe: dict
) -> None:
    """An evaluation forward and a `state_dict()` right after each probe step, on both ranks: every rank trains every
    step, and the parameters at the end are those of the run without the probe."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--eval-and-save", "--save", steps=STEPS)
    _ended_together(run)
    _same_parameters(run, without_probe)


def test_a_step_end_that_raises_on_one_rank_at_a_probe_step_still_runs_its_probe(tmp_path: Path) -> None:
    """On rank 1 the session's own step end raises at step 7, a probe step, before it counts the step: capture stops
    there, and the step is counted and its probe run all the same, so both ranks train every step."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-commit-raises-at", "7", steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert zero["entered"] == one["entered"] == len(SCHEDULED), where(run)
    assert "stopped capturing" in one["log"]


def test_the_activation_compare_is_refused_by_name_on_a_model_sharded_across_ranks(tmp_path: Path) -> None:
    from tensorquill import activation_compare

    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--replica-probe", steps=8)
    _ended_together(run, steps=8)
    zero = run["ranks"][0]
    assert zero["entered"] == 2
    notes = [(r["step"], r["replica_probe"]) for r in zero["records"] if "replica_probe" in r]
    assert [step for step, _ in notes] == [3, 7], notes
    notes = [n for _, n in notes]
    assert len(notes) == 2 and all("sharded across ranks" in n["not_run"] and n["group"] == [0, 1] for n in notes)
    check, _ = activation_compare.kind_check(activation_compare.compare_probes(zero["records"]))
    assert check["value"] == "unavailable" and "sharded across ranks" in check["reason"], check


def test_each_ranks_probe_equals_a_one_rank_run_on_the_same_global_batch(tmp_path: Path) -> None:
    """With the same probe batch on each rank, each rank's probe gives the histograms of the run on one process that
    trains the unsharded model on both ranks' batches at once (the same global batch): the same blocks, the same
    counts in each of the 64 bins but for at most one value moved to a neighbouring bin, and each histogram's edges
    within a relative 1e-5 (the sharded run averages its gradients in another order; measured on the CPU with PyTorch
    2.15.0 on Dec 16, 2026: edges within a relative 1.2e-7 and no value moved)."""
    sharded = harness.run("fsdp2", tmp_path / "sharded", *HEALTHY, steps=8)
    _ended_together(sharded, steps=8)
    one = harness.run("global", tmp_path / "one", steps=8)
    _ended_together(one, steps=8)
    reference = dict(probes(one["ranks"][0]["records"]))
    assert sorted(reference) == [3, 7]
    for rank, r in enumerate(sharded["ranks"]):
        found = dict(probes(r["records"]))
        assert sorted(found) == [3, 7], rank
        for step in (3, 7):
            mine, theirs = found[step]["histograms"], reference[step]["histograms"]
            assert sorted(mine) == sorted(theirs) and mine, (rank, step, sorted(mine), sorted(theirs))
            for block in theirs:
                a, b = mine[block], theirs[block]
                assert a["lo"] == pytest.approx(b["lo"], rel=1e-5) and a["hi"] == pytest.approx(b["hi"], rel=1e-5)
                assert sum(a["counts"]) == sum(b["counts"]) and a["nonfinite"] == b["nonfinite"]
                assert sum(abs(x - y) for x, y in zip(a["counts"], b["counts"])) <= 2, (rank, step, block)


@pytest.mark.parametrize("form", ["callable", "tensor", "mapping"])
def test_under_a_bf16_policy_every_rank_probes_with_fsdp2s_casts(form: str, tmp_path: Path) -> None:
    """FSDP2 with `MixedPrecisionPolicy(param_dtype=torch.bfloat16, output_dtype=torch.float32)` and a float probe batch
    given as a callable, a tensor or a mapping: the probe's inputs are cast to BF16 at each unit and its output to
    float32, as in FSDP2's own forward, so every probe on both ranks has its results and no error."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--bf16", "--probe-form", form, steps=8)
    _ended_together(run, steps=8)
    for r in run["ranks"]:
        found = probes(r["records"])
        assert [step for step, _ in found] == [3, 7], where(run)
        assert all("error" not in p and p["histograms"] for _, p in found), found
        if form == "callable":
            assert [p for p in r["phases"] if " output " in p] == ["probe 1 output float32", "probe 2 output float32"]


@pytest.mark.parametrize("stepping", ["manual", "record"])
def test_a_plain_loop_that_stops_capture_on_one_rank_and_goes_on_ending_its_steps_stays_in_step(
    stepping: str, tmp_path: Path
) -> None:
    """The plain loop of a framework callback: rank 1's own code raises at step 5, it stops capture with
    `session.stop(error)` and goes on calling `session.step()` or `session.record_step()` each step, so its stopped
    session counts its steps and runs the probe's pass with rank 0, and both train every step."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-own-error-at", "5", "--stepping", stepping,
                      steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert "stopped capturing" in one["log"] and "own code around TensorQuill" in one["log"]
    assert zero["entered"] == one["entered"] == len(SCHEDULED), where(run)
    assert [step for step, p in probes(zero["records"]) if p.get("histograms")] == SCHEDULED


@pytest.mark.parametrize("stepping", ["auto", "manual", "scaler", "two"])
def test_a_rank_that_closes_its_session_while_the_others_train_on_still_runs_the_probe_with_them(
    stepping: str, tmp_path: Path
) -> None:
    """Rank 1 closes its session at step 5 and trains on: its session keeps counting its step ends and runs the probe's
    pass at each probe step, recording nothing, so rank 0's probes after the close meet it and both train every step."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-close-at", "5", "--stepping", stepping,
                      steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert "session closed" in one["trace"]
    assert zero["entered"] == one["entered"] == len(SCHEDULED), where(run)
    assert [step for step, p in probes(zero["records"]) if p.get("histograms")] == SCHEDULED
    assert [step for step, _ in probes(one["records"])] == [3]


def test_a_stop_taken_on_the_training_thread_inside_the_probe_leaves_every_rank_training(tmp_path: Path) -> None:
    """Rank 1's probe callable stops capture with `session.stop(error)` inside its first probe, on the training thread
    while the pass runs: the pass ends as it began, and from then on rank 1 runs the pass at each probe step and
    records nothing, so both ranks train every step with the probe at the same steps."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-stop-in-probe", steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert "stopped in probe" in one["phases"] and "stopped capturing" in one["log"]
    assert zero["entered"] == one["entered"] == len(SCHEDULED), where(run)
    assert [step for step, p in probes(zero["records"]) if p.get("histograms")] == SCHEDULED


@pytest.mark.parametrize("stop_at", [-1, 2], ids=["both-healthy", "rank-1-stopped"])
def test_a_gradscaler_update_skipped_for_one_ranks_non_finite_batch_keeps_the_ranks_in_step(
    stop_at: int, tmp_path: Path
) -> None:
    """Rank 1's batch holds an inf at step 6, a step before a probe step, under a `GradScaler`: the non-finite
    gradient reaches each rank's slice through FSDP2's reduction, the scaler skips that update on both, and the step
    still ends on both, the healthy session's and, with rank 1's sink failing from step 2, the stopped one's; both
    train every step and probe at the same steps."""
    run = harness.run("fsdp2", tmp_path / "run", "--stop-at", str(stop_at), "--stepping", "scaler",
                      "--rank1-nonfinite-at", "6", steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert "step 6 batch holds an inf" in one["trace"]
    assert zero["records"][6]["step_skipped_by"] == "scaler"
    assert zero["entered"] == one["entered"] == len(SCHEDULED), where(run)
    assert [r["step"] for r in zero["records"]] == list(range(STEPS))
    assert [step for step, p in probes(zero["records"]) if p.get("histograms")] == SCHEDULED


def test_capture_that_stops_on_a_rank_while_its_probe_runs_leaves_every_rank_training(tmp_path: Path) -> None:
    """Rank 1's writer fails on a write made while rank 1's first probe runs (the probe waits for one; every write is
    slow, so the writer is behind): the stop is taken at rank 1's next step end, after its probe has gathered as
    rank 0's did, and from then on rank 1 runs the probe and records nothing. Both ranks train every step."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--rank1-sink-fails-in-probe", "--slow-sink", "0.2",
                      steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert "sink failed in probe True" in one["phases"], one["phases"]
    assert "stopped capturing" in one["log"] and zero["entered"] == one["entered"] == len(SCHEDULED), where(run)
    assert [step for step, p in probes(zero["records"]) if p.get("histograms")] == SCHEDULED


def test_with_an_attention_reader_on_every_rank_a_rank_whose_switch_fails_keeps_every_rank_in_step(
    tmp_path: Path, without_probe: dict, reader_on: str
) -> None:
    """With an attention reader on every rank, switching after the units are gathered and held: rank 0's probes read
    the last layer's attention through PyTorch's call, rank 1's reader cannot switch, so rank 1 names the module
    under `attention_not_read` and reads none; both ranks train every step inside the deadline and probe at the same
    steps, and the parameters at the end are those of the run without a probe, bit for bit (compared with the run of
    the same model, in the pass with `--attention-reader` on every run)."""
    run = harness.run("fsdp2", tmp_path / "run", *HEALTHY, "--attention-reader", "--rank1-reader-refuses", "--save",
                      steps=STEPS)
    _ended_together(run)
    zero, one = run["ranks"]
    assert zero["entered"] == one["entered"] == len(SCHEDULED), where(run)
    assert [step for step, _ in probes(zero["records"])] == [step for step, _ in probes(one["records"])] == SCHEDULED
    for _, probe in probes(zero["records"]):
        assert len(probe["attention"]) == 1 and "attention_not_read" not in probe, probe
    for _, probe in probes(one["records"]):
        assert probe["attention"] == {} and probe["attention_not_read"] == {
            "5": "switching it raised RuntimeError: planted: rank 1's reader cannot switch"}, probe
    if reader_on == "reader":
        _same_parameters(run, without_probe)
