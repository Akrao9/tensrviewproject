"""Writes `settings_cases.json`: the ranks' numerical settings beside a replica comparison. Run from the repo root:

    python sdk/tests/fixtures/replica/make_settings_cases.py

Each replica observation carries the rank's numerical settings (`settings`: the run manifest's settings, each
`{"value": ...}` or `{"not_read": why}`, and `torch.__version__`, `torch.get_num_threads()` and `device_name`), read
by the capture at the observation's step. The rule, evidence only (no verdict changes):

- what the ranks' settings say at a complete step is `{"same": true, "values": {...}}`, `{"same": false, "differ":
  {name: {rank: entry}}}` (at most 20 names, the rest counted as `differ_omitted`), or `{"not_recorded": [ranks]}`
  where a rank's observation has none; an entry is compared as the value it is, `{"not_read": why}` included, and a
  name a rank lacks as null;
- beside the first two, `bitwise_expected`: true only when no setting differs between the ranks (the PyTorch
  version, the device name, TF32 and matmul precision among them), deterministic algorithms are on and not
  warn-only, and cudnn.benchmark is off; false otherwise; none beside `not_recorded`;
- it is kept once in the object's `settings` table, one entry for each launch and group (its `launch`, `group` and
  first `step`), and another at the first listed step after what the settings say changed; a complete step entry whose
  fingerprints drift, whose signatures differ, or whose ranks' settings differ points at its entry by place
  (`settings`: an integer);
- the replica_drift incident from the observations carries its step's as `numerical_settings`, with
  `bitwise_expected` where there is one.

Every expectation here is written by hand from that rule, never computed: `test_replica_settings.py` compares, in the
result's order, each step entry's place in the table (`expected.steps`, null for an entry that points at none), the
table (`expected.table`) and the incident's two keys (`expected.incident`, null for no incident). The last case is
the cross-rank object a judge hands the server's intake, with its table inside `replica`.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = "settings-cases"
L0 = "5e1d2c3b4a5f4e6d8c7b9a0f1e2d3c4b"
A = {0: 1795000000101, 1: 1795000000207, 2: 1795000000350}
DET = "torch.are_deterministic_algorithms_enabled()"
BENCH = "torch.backends.cudnn.benchmark"
CUBLAS = "os.environ.get('CUBLAS_WORKSPACE_CONFIG')"
FP32 = "torch.backends.cuda.matmul.fp32_precision"
NOT_THERE = {"not_read": "this PyTorch (2.6.0) has no torch.backends.cuda.matmul.fp32_precision"}


def S(**over):
    """A rank's settings as the capture writes them; `over` replaces entries by name (a whole entry)."""
    out = {
        DET: {"value": False},
        "torch.is_deterministic_algorithms_warn_only_enabled()": {"value": False},
        "torch.backends.cudnn.deterministic": {"value": False},
        BENCH: {"value": False},
        "torch.backends.cuda.matmul.allow_tf32": {"value": False},
        "torch.utils.deterministic.fill_uninitialized_memory": {"value": True},
        FP32: {"value": "none"},
        "torch.backends.cudnn.allow_tf32": {"value": True},
        CUBLAS: {"value": None},
        "os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')": {"value": None},
        "torch.__version__": {"value": "2.6.0+cu124"},
        "torch.get_num_threads()": {"value": 8},
        "device_name": {"value": "NVIDIA H100 80GB HBM3"},
    }
    out.update(over)
    return out


def P(norm, s, proj, sig, shape=(8, 4)):
    return {"shape": list(shape), "dtype": "float32", "fp": [norm, s, proj], "sig": str(sig)}


W = P(3.5, -1.25, 0.75, -4611686018427387904)
WX = P(3.6, -1.2, 0.7, 999)  # far from W in every column


def rec(rank, step=99, settings="default", w=W, group=(0, 1, 2)):
    observation = {"v": 1, "launch": L0, "group": list(group), "device": "cuda", "projection": "name-v1",
                   "signature": "fold64-v1", "params": {"w": w}, "unread": {}}
    if settings is not None:
        observation["settings"] = S() if settings == "default" else settings
    return {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": A[rank], "step": step, "replica": observation}


def differ(name, by_rank):
    return {name: {str(rank): entry for rank, entry in by_rank.items()}}


ON = S(**{DET: {"value": True}})  # deterministic algorithms on, not warn-only, cudnn.benchmark off
OFF = S()
WARN = "torch.is_deterministic_algorithms_warn_only_enabled()"
TF32 = "torch.backends.cuda.matmul.allow_tf32"
VERSION = "torch.__version__"
DEVICE = "device_name"


def T(step, summary, group=(0, 1, 2)):
    """A table entry: the launch, the group, the first step it holds for, and what the ranks' settings say."""
    return {"launch": L0, "group": list(group), "step": step, **summary}


def same(values, bitwise):
    return {"same": True, "values": values, "bitwise_expected": bitwise}


def differs(name, by_rank):
    return {"same": False, "differ": differ(name, by_rank), "bitwise_expected": False}


def incident(summary):
    """What the drift incident carries: the summary as `numerical_settings`, and `bitwise_expected` where there is one."""
    found = {"numerical_settings": {k: v for k, v in summary.items() if k != "bitwise_expected"}}
    if "bitwise_expected" in summary:
        found["bitwise_expected"] = summary["bitwise_expected"]
    return found


def drift_case(says, settings_of, summary):
    """Rank 2's w drifts at step 99; `settings_of(rank)` gives each rank's settings."""
    return {"says": says, "records": [rec(r, w=WX if r == 2 else W, settings=settings_of(r)) for r in (0, 1, 2)],
            "expected": {"steps": [0], "table": [T(99, summary)], "incident": incident(summary)}}


def one_differs(name, value):
    return lambda r: S(**{DET: {"value": True}, name: value}) if r == 2 else ON


CASES = {
    "settings_same_on_drift": drift_case(
        "Rank 2's w drifts; the three ranks' settings are the same, with deterministic algorithms off: they do not"
        " promise bitwise-equal results.", lambda r: OFF, same(OFF, False)),
    "settings_differ_on_drift": drift_case(
        "Rank 2's w drifts, and rank 2 alone has deterministic algorithms on: the setting is named with each rank's"
        " value.", lambda r: ON if r == 2 else OFF,
        differs(DET, {0: {"value": False}, 1: {"value": False}, 2: {"value": True}})),
    "settings_differ_without_drift_listed": {
        "says": "No drift, but rank 1's cudnn.benchmark is on: the step entry points at the difference; no incident.",
        "records": [rec(0), rec(1, settings=S(**{BENCH: {"value": True}})), rec(2)],
        "expected": {"steps": [0], "table": [T(99, differs(BENCH, {
            0: {"value": False}, 1: {"value": True}, 2: {"value": False}}))], "incident": None}},
    "settings_one_rank_not_recorded": drift_case(
        "Rank 2's w drifts and rank 1's observation has no settings (an older capture): not_recorded, never the same,"
        " and no bitwise_expected.", lambda r: None if r == 1 else OFF, {"not_recorded": [1]}),
    "settings_not_read_compared_as_value": drift_case(
        "Every rank runs a PyTorch without fp32_precision and says so with the same words: compared as a value, the"
        " same; rank 2's w drifts.", lambda r: S(**{DET: {"value": True}, FP32: NOT_THERE}),
        same(S(**{DET: {"value": True}, FP32: NOT_THERE}), True)),
    "settings_change_mid_run": {
        "says": "Steps 99 and 199 agree on w; at 199 rank 1 has turned deterministic algorithms on. Step 99 says nothing"
                " of settings; step 199 points at the difference.",
        "records": [rec(r, 99) for r in (0, 1, 2)] + [rec(0, 199), rec(1, 199, settings=ON), rec(2, 199)],
        "expected": {"steps": [None, 0], "table": [T(199, differs(DET, {
            0: {"value": False}, 1: {"value": True}, 2: {"value": False}}))], "incident": None}},
    "settings_bitwise_expected_true": drift_case(
        "Every rank has deterministic algorithms on and not warn-only, cudnn.benchmark off, and the same settings;"
        " rank 2's w drifts: the settings promised bitwise-equal results.", lambda r: ON, same(ON, True)),
    "settings_bitwise_false_when_warn_only": drift_case(
        "As the last, but deterministic algorithms are warn-only on every rank.",
        lambda r: S(**{DET: {"value": True}, WARN: {"value": True}}),
        same(S(**{DET: {"value": True}, WARN: {"value": True}}), False)),
    "settings_bitwise_false_when_benchmark_on": drift_case(
        "As the last but one, but cudnn.benchmark is on on every rank.",
        lambda r: S(**{DET: {"value": True}, BENCH: {"value": True}}),
        same(S(**{DET: {"value": True}, BENCH: {"value": True}}), False)),
    "settings_bitwise_false_when_torch_versions_differ": drift_case(
        "Deterministic settings on every rank, but rank 2 runs another PyTorch.",
        one_differs(VERSION, {"value": "2.6.0+cu126"}),
        differs(VERSION, {0: {"value": "2.6.0+cu124"}, 1: {"value": "2.6.0+cu124"}, 2: {"value": "2.6.0+cu126"}})),
    "settings_bitwise_false_when_device_names_differ": drift_case(
        "Deterministic settings on every rank, but rank 2 is another GPU.",
        one_differs(DEVICE, {"value": "NVIDIA A100-SXM4-80GB"}),
        differs(DEVICE, {0: {"value": "NVIDIA H100 80GB HBM3"}, 1: {"value": "NVIDIA H100 80GB HBM3"},
                         2: {"value": "NVIDIA A100-SXM4-80GB"}})),
    "settings_bitwise_false_when_tf32_differs": drift_case(
        "Deterministic settings on every rank, but rank 2 allows TF32 in matmuls.",
        one_differs(TF32, {"value": True}),
        differs(TF32, {0: {"value": False}, 1: {"value": False}, 2: {"value": True}})),
    "settings_bitwise_false_when_matmul_precision_differs": drift_case(
        "Deterministic settings on every rank, but rank 2's float32 matmul precision is tf32.",
        one_differs(FP32, {"value": "tf32"}),
        differs(FP32, {0: {"value": "none"}, 1: {"value": "none"}, 2: {"value": "tf32"}})),
    "settings_env_variable_differs": {
        "says": "Rank 0 alone has CUBLAS_WORKSPACE_CONFIG set; w agrees: the variable is listed; no incident.",
        "records": [rec(0, settings=S(**{CUBLAS: {"value": ":4096:8"}})), rec(1), rec(2)],
        "expected": {"steps": [0], "table": [T(99, differs(CUBLAS, {
            0: {"value": ":4096:8"}, 1: {"value": None}, 2: {"value": None}}))], "incident": None}},
    "settings_change_at_an_unlisted_step_dated_at_the_next_listed": {
        "says": "Rank 2's w drifts at steps 99 and 299; every rank turns cudnn.benchmark on before step 199, where w"
                " agrees, so step 199 points at no settings: the second table entry is dated at 299, the first listed"
                " step after the change.",
        "records": [rec(r, s, w=WX if (r == 2 and s != 199) else W,
                        settings=ON if s == 99 else S(**{DET: {"value": True}, BENCH: {"value": True}}))
                    for s in (99, 199, 299) for r in (0, 1, 2)],
        "expected": {"steps": [0, None, 1], "table": [
            T(99, same(ON, True)),
            T(299, same(S(**{DET: {"value": True}, BENCH: {"value": True}}), False))],
            "incident": incident(same(ON, True))}},
    "settings_kept_once_per_comparison": {
        "says": "Rank 2's w drifts at steps 99, 199 and 299 with the same settings: one table entry, which the three"
                " step entries point at; at 399 rank 1 has turned deterministic algorithms off: a second entry, from"
                " that step. The incident (step 99) names the first.",
        "records": [rec(r, s, w=WX if r == 2 else W, settings=OFF if (r, s) == (1, 399) else ON)
                    for s in (99, 199, 299, 399) for r in (0, 1, 2)],
        "expected": {"steps": [0, 0, 0, 1], "table": [
            T(99, same(ON, True)),
            T(399, differs(DET, {0: {"value": True}, 1: {"value": False}, 2: {"value": True}}))],
            "incident": incident(same(ON, True))}},
}
# The cross-rank object a judge sends the intake (`PUT`), with a step entry pointing at the settings table inside
# `replica`: the intake checks only `steps`, `replica_drift` and `tolerance` there, and keeps the rest as given.
OBJECT = {
    "duplicate_batches": None,
    "ranks_compared": [],
    "replica": {
        "v": 1, "tolerance": 1e-6,
        "steps": [{"launch": L0, "group": [0, 1, 2], "step": 99, "coverage": "complete", "fingerprints": "drift",
                   "drift_parameters": ["w"], "signatures": "differ", "signature_parameters": ["w"], "settings": 0}],
        "replica_drift": [{"step": 99, "parameters": ["w"], "source": "replica", "launch": L0, "group": [0, 1, 2]}],
        "settings": [T(99, differs(DET, {0: {"value": False}, 1: {"value": False}, 2: {"value": True}}))],
    },
}
CASES["settings_object_accepted_by_intake"] = {
    "says": "The judge's cross-rank object with its settings table inside `replica`: the intake answers 204 and the"
            " run's status holds the object as sent.",
    "object": OBJECT,
}

if __name__ == "__main__":
    text = json.dumps({"tolerance": 1e-6, "cases": CASES}, indent=1, allow_nan=False)
    (HERE / "settings_cases.json").write_text(text + "\n", encoding="utf-8")
    print("settings_cases.json", len(CASES))
