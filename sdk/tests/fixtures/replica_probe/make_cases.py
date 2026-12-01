"""Writes `cases.json`, the shared cases of the cross-rank activation compare (`replica_activation_mismatch`).
Run from the repository root:

    python sdk/tests/fixtures/replica_probe/make_cases.py

The expected results are written here by hand from the rules (`activation_compare`'s docstring), never computed:
`sdk/tests/test_activation_compare.py` runs the rules on the records and must agree. Each key of `expected` but
`check` is a key of the result, with the keys it must hold and their values (a list item by item, in order);
`expected.check` is the run's `kind_checks` value.
"""
import json
from pathlib import Path

RUN = "r1"
A = {0: 1795000000101, 1: 1795000000207, 2: 1795000000350}
L0 = "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47"
L1 = "b09d7e6f5a4c4b3a8f2e1d0c9b8a7f65"
SHARDED = ("the model is sharded across ranks (FSDP2, fully_shard), so a probe's forward would be a collective that"
           " every rank must enter")
NO_PEER = "one rank observed, zero peers compared"
BUFFERS = "-7311"  # the buffers' signature every healthy rank writes here


def block(sig, shape=(2, 4, 8), dtype="float32", std=0.5, abs_max=2.0, nonfinite=0):
    return {"shape": list(shape), "dtype": dtype, "sig": str(sig), "std": std, "abs_max": abs_max, "nonfinite": nonfinite}


def rec(rank, step=999, attempt=None, launch=L0, group=(0, 1, 2), device="cpu", device_name=None, threads=8,
        given="-1234567", blocks=None, weights=None, obs=True, error=None, buffers=BUFFERS, parameters=(2, ())):
    r = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": A[rank] if attempt is None else attempt, "step": step}
    if error is not None:
        r["probe"] = {"error": error}
        r["replica_probe"] = {"v": 1, "launch": launch, "group": list(group), "error": error}
    else:
        held = {"blocks.0": block(100), "blocks.1": block(200)}
        held.update(blocks or {})
        r["replica_probe"] = {
            "v": 1, "launch": launch, "group": list(group), "device": device, "device_name": device_name,
            "threads": threads, "signature": "fold64-v1", "seed": 0,
            "input": {"sig": given, "shape": [2, 4], "dtype": "int64"} if given is not None else {"not_read": "probe= is a callable"},
            **({"parameters": {"count": parameters[0], "not_observed": parameters[0] - 2,
                               **({"first_not_observed": list(parameters[1])} if parameters[1] else {})}}
               if parameters is not None else {}),
            **({"buffers": {"sig": buffers, "count": 3}} if buffers is not None else {}),
            "blocks": {name: row for name, row in sorted(held.items())}, "unread": {},
        }
    if obs:
        sigs = {"w": "-5", "b": "7"}
        sigs.update(weights or {})
        r["replica"] = {"v": 1, "launch": launch, "group": list(group), "device": "cpu", "projection": "name-v1",
                        "signature": "fold64-v1",
                        "params": {name: {"shape": [4], "dtype": "float32", "fp": [1.0, 0.5, 0.25], "sig": sig}
                                   for name, sig in sigs.items()}, "unread": {}}
    return r


def span(count, first, last):
    return {"count": count, "first": first, "last": last}


def gap(why, step=999, **more):
    return {"step": step, "why": why, **more}


THREE = (0, 1, 2)
TWO = (0, 1)
CPU1 = {"count": 1, "can_raise": 1}
NONE = {"count": 0, "can_raise": 0}
CASES = {
    "three_ranks_equal": {
        "says": "Three ranks, the same input, weights and buffers, every block's signature equal: compared and agree.",
        "records": [rec(r) for r in THREE],
        "expected": {"steps": span(1, 999, 999), "compared": CPU1, "agree": span(1, 999, 999), "incidents": [],
                     "check": "checked"}},
    "three_ranks_one_block_differs_rank_named": {
        "says": "Rank 2 computes another output in one block on the same input, weights and buffers: an incident, rank 2 named.",
        "records": [rec(0), rec(1), rec(2, blocks={"blocks.1": block(201, std=0.75)})],
        "expected": {"compared": CPU1,
                     "differ": {"count": 1, "first": 999, "last": 999,
                                "entries": [{"step": 999, "result": "differ", "blocks_differ": ["blocks.1"],
                                             "attribution": {"verdict": "attributed", "outliers": [2]}}]},
                     "incidents": [{"kind": "replica_activation_mismatch", "step": 999, "launch": L0, "group": [0, 1, 2],
                                    "blocks": ["blocks.1"], "blocks_total": 1, "last_step": 999, "steps": 1,
                                    "attribution": {"verdict": "attributed", "outliers": [2]},
                                    "numbers": {"blocks.1": {"0": {"std": 0.5, "abs_max": 2.0, "nonfinite": 0},
                                                             "1": {"std": 0.5, "abs_max": 2.0, "nonfinite": 0},
                                                             "2": {"std": 0.75, "abs_max": 2.0, "nonfinite": 0}}},
                                    "source": "replica_probe"}],
                     "check": "checked"}},
    "two_ranks_differ_inconclusive": {
        "says": "Two ranks differ: an incident, and which rank is wrong cannot be said.",
        "records": [rec(0, group=TWO), rec(1, group=TWO, blocks={"blocks.0": block(101)})],
        "expected": {"incidents": [{"step": 999, "blocks": ["blocks.0"],
                                    "attribution": {"verdict": "inconclusive", "why": "two_ranks"}}],
                     "check": "checked"}},
    "weights_differ_not_compared": {
        "says": "Rank 2's weights differ at the probe step (replica_drift's business): the outputs are not compared.",
        "records": [rec(0), rec(1), rec(2, weights={"w": "-6"}, blocks={"blocks.0": block(101)})],
        "expected": {"compared": NONE, "not_compared": {"count": 1, "by_why": {"weights_differ": 1},
                                                        "latest": [gap("weights_differ")]},
                     "incidents": [], "check": "unavailable"}},
    "no_replica_observation_at_probe_step": {
        "says": "Rank 1's record has no replica observation, so equal weights cannot be shown: not compared.",
        "records": [rec(0), rec(1, obs=False), rec(2)],
        "expected": {"not_compared": {"count": 1, "latest": [gap("no_replica_observation", ranks=[1])]},
                     "incidents": [], "check": "unavailable"}},
    "buffers_differ_not_compared": {
        "says": ("A healthy DDP run of a model with BatchNorm: the weights are equal and each rank's running statistics"
                 " are its own at the probe, so the outputs differ and are not compared; nothing is raised."),
        "records": [rec(0, buffers="-7311"), rec(1, buffers="881", blocks={"blocks.0": block(101)}),
                    rec(2, buffers="3002", blocks={"blocks.0": block(102)})],
        "expected": {"compared": NONE, "not_compared": {"count": 1, "by_why": {"buffers_differ": 1},
                                                        "latest": [gap("buffers_differ")]},
                     "incidents": [], "check": "unavailable"}},
    "buffers_not_recorded": {
        "says": "Rank 1's record has no buffers' signature (written before it was recorded): not compared, not trusted.",
        "records": [rec(0), rec(1, buffers=None, blocks={"blocks.0": block(101)}), rec(2)],
        "expected": {"not_compared": {"count": 1, "latest": [gap("buffers_not_recorded", ranks=[1])]},
                     "incidents": [], "check": "unavailable"}},
    "frozen_parameter_not_observed": {
        "says": ("A frozen parameter is not in the replica observation, and rank 2's differs: its outputs differ with the"
                 " weights the observation lists equal. Not compared, and nothing is raised."),
        "records": [rec(r, parameters=(3, ["frozen.weight"]), blocks={"blocks.1": block(201)} if r == 2 else None)
                    for r in THREE],
        "expected": {"compared": NONE,
                     "not_compared": {"count": 1, "by_why": {"parameters_not_all_observed": 1},
                                      "latest": [gap("parameters_not_all_observed", observed=2, parameters=3,
                                                     not_observed=["frozen.weight"])]},
                     "incidents": [], "check": "unavailable"}},
    "replica_params_subset_not_compared": {
        "says": "replica_params= selects 2 of 7 parameters: the outputs are not compared, though they agree.",
        "records": [rec(r, parameters=(7, ["emb.weight", "head.weight", "head.bias", "norm.weight", "norm.bias"]))
                    for r in THREE],
        "expected": {"not_compared": {"count": 1, "latest": [gap("parameters_not_all_observed", observed=2, parameters=7)]},
                     "incidents": [], "check": "unavailable"}},
    "parameters_not_recorded": {
        "says": "Rank 1's record does not say how many parameters its module has (written before it did): not compared.",
        "records": [rec(0), rec(1, parameters=None, blocks={"blocks.0": block(101)}), rec(2)],
        "expected": {"not_compared": {"count": 1, "latest": [gap("parameters_not_recorded", ranks=[1])]},
                     "incidents": [], "check": "unavailable"}},
    "probe_failed_on_one_rank_missing": {
        "says": "Rank 2's probe raised: it is missing, with why, and never equal; ranks 0 and 1 are compared.",
        "records": [rec(0), rec(1), rec(2, error="RuntimeError: boom")],
        "expected": {"compared": CPU1, "agree": span(1, 999, 999), "incidents": [], "check": "checked"}},
    "one_rank_no_peer": {
        "says": "A group of one rank: compared with nothing, never said to agree.",
        "records": [rec(0, group=(0,))],
        "expected": {"compared": NONE, "not_compared": {"count": 1, "by_why": {"one_rank": 1},
                                                        "latest": [gap("one_rank", note=NO_PEER)]},
                     "incidents": [], "check": "not_configured"}},
    "device_name_differs_not_peers": {
        "says": "Two GPUs of different models: not peers.",
        "records": [rec(0, group=TWO, device="cuda", device_name="NVIDIA A100-SXM4-80GB"),
                    rec(1, group=TWO, device="cuda", device_name="NVIDIA H100 80GB HBM3")],
        "expected": {"not_compared": {"count": 1, "latest": [gap("device")]}, "incidents": [], "check": "unavailable"}},
    "block_shape_differs_block_not_compared": {
        "says": "One block's output has another shape on rank 1: that block is left out, the other compared.",
        "records": [rec(0), rec(1, blocks={"blocks.1": block(999, shape=(2, 4, 9))}), rec(2)],
        "expected": {"compared": CPU1, "agree": span(1, 999, 999), "incidents": [], "check": "checked"}},
    "input_signature_differs": {
        "says": "Rank 1 ran another probe batch: not compared.",
        "records": [rec(0), rec(1, given="-7654321", blocks={"blocks.0": block(101)}), rec(2)],
        "expected": {"not_compared": {"count": 1, "latest": [gap("input")]}, "incidents": [], "check": "unavailable"}},
    "probe_callable_input_not_read": {
        "says": "probe= is a callable on every rank: compared with the note input_not_read, and a difference raises nothing.",
        "records": [rec(0, given=None), rec(1, given=None), rec(2, given=None, blocks={"blocks.0": block(101)})],
        "expected": {"compared": {"count": 1, "can_raise": 0, "evidence_only": 1, "input_not_read": 1},
                     "differ": {"count": 1, "entries": [{"step": 999, "note": "input_not_read", "can_raise": False,
                                                         "attribution": {"verdict": "attributed", "outliers": [2]}}]},
                     "incidents": [], "check": "unavailable"}},
    "cuda_difference_evidence_only": {
        "says": "Three CUDA ranks of one model, rank 2 differs: kept as evidence, raised nothing.",
        "records": [rec(r, device="cuda", device_name="NVIDIA A100-SXM4-80GB",
                        blocks={"blocks.0": block(101)} if r == 2 else None) for r in THREE],
        "expected": {"compared": {"count": 1, "can_raise": 0, "evidence_only": 1, "devices": ["cuda"]},
                     "differ": {"count": 1, "entries": [{"step": 999, "device": "cuda", "can_raise": False,
                                                         "evidence_only": "bitwise_not_measured_on_gpu",
                                                         "attribution": {"verdict": "attributed", "outliers": [2]}}]},
                     "incidents": [], "check": "unavailable"}},
    "sharded_model_unavailable": {
        "says": "Asked for on a sharded model: not run, said on each rank's first record; unavailable with that reason.",
        "records": [{"schema_version": 1, "run_id": RUN, "rank": r, "attempt": A[r], "step": 0,
                     "probe": {"not_run": SHARDED},
                     "replica_probe": {"v": 1, "launch": L0, "group": [0, 1], "not_run": SHARDED}} for r in TWO]
                   + [{"schema_version": 1, "run_id": RUN, "rank": r, "attempt": A[r], "step": 1} for r in TWO],
        "expected": {"steps": {"count": 0}, "incidents": [],
                     "not_run": [{"rank": 0, "reason": SHARDED}, {"rank": 1, "reason": SHARDED}], "check": "unavailable"}},
    "two_launches_not_compared": {
        "says": "The job was started again: rank 0's new launch is never paired with rank 1's old one, whose outputs differ.",
        "records": [rec(0, group=TWO), rec(1, group=TWO),
                    rec(0, group=TWO, attempt=A[0] + 900000, launch=L1, blocks={"blocks.0": block(555)})],
        "expected": {"steps": span(2, 999, 999), "compared": CPU1, "agree": span(1, 999, 999),
                     "not_compared": {"count": 1, "latest": [{"step": 999, "launch": L1, "why": "missing", "missing": [1],
                                                              "note": NO_PEER}]},
                     "incidents": [], "check": "checked"}},
    "nonfinite_block_stands_apart": {
        "says": ("A rank whose block output holds a NaN stands apart (step 999: rank 1 named). At step 1999 two ranks"
                 " hold the same NaN output: they do not outvote the one finite rank, so no rank is named: another"
                 " incident, since its differences name other ranks."),
        "records": [rec(0), rec(1, blocks={"blocks.0": block(9, std="nan", abs_max="nan", nonfinite=3)}), rec(2),
                    rec(0, step=1999, blocks={"blocks.0": block(9, std="nan", abs_max="nan", nonfinite=3)}),
                    rec(1, step=1999, blocks={"blocks.0": block(9, std="nan", abs_max="nan", nonfinite=3)}),
                    rec(2, step=1999)],
        "expected": {"incidents": [{"step": 999, "last_step": 999, "attribution": {"verdict": "attributed", "outliers": [1]}},
                                   {"step": 1999, "last_step": 1999,
                                    "attribution": {"verdict": "inconclusive", "why": "no_majority"}}],
                     "check": "checked"}},
    "consecutive_differences_one_incident": {
        "says": ("Rank 2's block 1 differs at three probe steps in a row, the ranks agree at the fourth and it differs"
                 " again at the fifth: two incidents, the first dated at step 999 to step 2999 over three steps."),
        "records": [rec(r, step=s, blocks={"blocks.1": block(201)} if r == 2 and s != 3999 else None)
                    for s in (999, 1999, 2999, 3999, 4999) for r in THREE],
        "expected": {"steps": span(5, 999, 4999), "compared": {"count": 5, "can_raise": 5}, "agree": span(1, 3999, 3999),
                     "differ": {"count": 4, "first": 999, "last": 4999},
                     "incidents": [{"step": 999, "last_step": 2999, "steps": 3, "blocks": ["blocks.1"],
                                    "attribution": {"verdict": "attributed", "outliers": [2]}},
                                   {"step": 4999, "last_step": 4999, "steps": 1}],
                     "check": "checked"}},
}

if __name__ == "__main__":
    out = Path(__file__).with_name("cases.json")
    out.write_text(json.dumps(CASES, indent=1, sort_keys=False) + "\n")
    print(f"wrote {len(CASES)} cases to {out}")
