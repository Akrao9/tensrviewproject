"""`CASES`: the record sets the detector tests and the golden files are made from.

Moved here on Nov 30, 2026, unchanged (the same names in the same order, the same records), from
the engine comparison tests that went with the Rust detectors, so that the golden files keep their record sets.

Nothing here builds a Gate 1 record (`GATE_FIXTURES` is in `_gate_fixtures.py`). The data cases
come from `_data_cases.py` (moved out of `test_data_server.py` on Nov 30, 2026), so this module needs no
`pyarrow`.
"""

from __future__ import annotations

import test_attention
import _data_cases
import test_evidence_system
from _records import edges, everything, moe_edges, one_parameter, record, routing_entropy, wobble
from test_update_size import UPDATE_CASES


def lr_resumes() -> list[list[dict]]:
    """A run with resumes and restarts, as the stretches it was written in."""
    def warmup(start):
        return lambda step: 1e-3 * min(1.0, (step - start + 1) / 100)

    def attempt(number, steps, lr):
        return [
            record(step, number, grad_norm=wobble(step), scalars={"train/loss": 2.0 - step / 1000 + number / 100},
                   **({} if lr is None else {"lr": [lr(step), 0.1 * lr(step)]}))
            for step in steps
        ]

    return [
        attempt(1, range(150), warmup(0)),
        attempt(2, range(100, 180), warmup(100)),  # warmup starts over at a step the run had
        attempt(3, range(200, 220), lambda step: 5e-4),  # a resume past the stored steps
        attempt(4, range(230, 240), lambda step: 1e-5),
        attempt(5, range(235, 250), lambda step: 1e-5),
        attempt(6, range(220, 245), None),  # no learning rate
        attempt(7, range(120, 130), warmup(0)),
        attempt(8, range(0, 120), warmup(0)),  # a restart from step 0
        attempt(9, range(0, 10), lambda step: 3e-4),
    ]


def load_inside_an_attempt(*left_out: str, scheduler: bool = False) -> list[dict]:
    """Thirty steps of one attempt with a checkpoint loaded at step 20 (a rollback in the same process) that holds the
    model, optimizer, RNG state and data position and leaves `left_out` of the model's two tensors out (lane H1).
    `scheduler`: it holds a scheduler at `last_epoch` 10 too, whose position a load inside an attempt cannot judge."""
    held = 2 - len(left_out)
    tensors = {"state": "compared", "entry": "model", "by": "loader", "model": 2, "trainable": 2, "checkpoint": held,
               "matched": held, **({"missing": {"count": len(left_out), "names": sorted(left_out)}} if left_out else {})}
    components = {"model": {"tensors": held, "keys": ["model"]}, "optimizer": {"entries": 2, "param_groups": 1,
                  "keys": ["optimizer"]}, "rng": {"keys": ["rng"]}, "data": {"keys": ["sampler"]}}
    out = [record(step, 1, grad_norm=wobble(step), grad_norms={"w": wobble(step), "b": wobble(step, 1)}, lr=[1e-3])
           for step in range(30)]
    if scheduler:
        components["scheduler"] = {"last_epoch": 10, "step_count": 11, "keys": ["scheduler"]}
    out[20]["checkpoint"] = {"load": {"components": components, "tensors": tensors}}
    return out


def resume_config_mismatch() -> list[dict]:
    """Ten steps of attempt 1 with a save after step 9 whose configuration sidecar was written, and attempt 2 resumed at
    step 10 from it with the accumulation doubled, so the global batch doubles too (`resume_config_mismatch`). The
    checkpoint is otherwise complete and the rate unchanged, so no other resume kind is raised."""
    from tensorquill.resume_config import digest, training_config

    settings = dict(optimizer="adamw", learning_rate=1e-4, scheduler="cosine", grad_accum=4, micro_batch_size=8,
                    data_parallel_size=2, precision="bf16-mixed")
    saved, current = training_config(**settings), training_config(**{**settings, "grad_accum": 8})
    components = {"model": {"tensors": 2, "keys": ["model"]}, "optimizer": {"entries": 2, "param_groups": 1,
                  "keys": ["optimizer"]}, "rng": {"keys": ["rng"]}, "data": {"keys": ["sampler"]}}
    out = [record(step, 1, grad_norm=wobble(step), lr=[1e-4]) for step in range(10)]
    out[9]["checkpoint"] = {"save": {"components": components, "after_step": 9, "resume_config": {
        "v": 1, "id": "0123456789abcdef", "digest": digest(saved["fields"]), "fields": len(saved["fields"]),
        "sidecar": "written"}}}
    resumed = [record(step, 2, grad_norm=wobble(step), lr=[1e-4]) for step in range(10, 16)]
    resumed[0]["checkpoint"] = {"load": {"components": components, "resume_config": {
        "v": 1, "state": "read", "checkpoint": {"id": "0123456789abcdef", "after_step": 9, "attempt": 1, "rank": 0,
                                                 "world_size": 2},
        "saved": saved["fields"], "saved_sources": saved["sources"], "current": current["fields"],
        "current_sources": current["sources"]}}}
    return out + resumed


def growing(stretches) -> list[list[dict]]:
    sent: list[dict] = []
    return [list(sent := sent + stretch) for stretch in stretches]


def cases() -> dict[str, list[dict]]:
    out = {"everything": everything(), "one parameter": one_parameter(), "moe edges": moe_edges()}
    out["routing entropy"] = routing_entropy()
    out.update({f"edge {name}": records for name, records in edges().items()})
    stretches = _data_cases.attempts()
    out.update({
        f"data, up to {name}": records
        for (name, _), records in zip(stretches, growing(records for _, records in stretches))
    })
    out.update({f"data edge {name}": records for name, records in _data_cases.edges().items()})
    out["attention"] = test_attention.parity_run()
    out.update({f"attention edge {run}": test_attention.edge_run(run) for run in ("a", "b")})
    out.update({f"resumes, {n + 1} attempts written": records for n, records in enumerate(growing(lr_resumes()))})
    system = test_evidence_system.system_run()
    # Ends inside and at a reading, and at or just past each incident, as the server's stretches do.
    out.update({f"system, {upto} steps": system[:upto] for upto in (10, 11, 112, 115, 190, 230, 260, 300)})
    out.update({f"system edge {name}": records for name, records in test_evidence_system.edges().items()})
    # Too few probes (checked, without enough history), and resumes with nothing to compare.
    out["attention, the first probes"] = test_attention.parity_run()[:30]
    row, tag = _data_cases.row, _data_cases.tag
    out["a resume after a rollback"] = (
        [row(s, 1, tag(s)) for s in range(30)] + [row(s, 2, f"b-{s}") for s in range(10, 15)]
        + [row(s, 3, tag(s)) for s in range(20, 25)]
    )
    unloadable = [row(s, 1, tag(s)) for s in range(10)]
    unloadable[3]["checkpoint"] = {"save": {"components": _data_cases.FULL, "after_step": 30}}
    out["a resume from a checkpoint it cannot have loaded"] = unloadable + [row(s, 2, tag(s)) for s in range(5, 12)]
    out["a complete load inside an attempt"] = load_inside_an_attempt()
    out["a load inside an attempt without a tensor"] = load_inside_an_attempt("b")
    out["a load inside an attempt with a scheduler and without a tensor"] = load_inside_an_attempt("b", scheduler=True)
    out["no run id and no attempt"] = [{"step": s, "ts": float(s), "grad_norm": wobble(s)} for s in range(30)]
    # The size of the optimizer's update: each branch of its rule, and what could not be read.
    out.update(UPDATE_CASES)
    # Empty loss mask on one microbatch of a two-microbatch accumulated step (mb 1 still has valid targets).
    out["loss mask empty"] = [
        {
            "run_id": "loss-mask", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
            "data": {
                "batches": 2, "batches_counted": 2, "batch_hash": f"v2:{s:016x}",
                "epoch": 0, "dataset_revision": "rev-abc123",
                "input_tokens": 12, "pad_tokens": 0, "non_pad_tokens": 12,
                "loss_tokens": 3 if s == 2 else 6,
                "loss_frac": 0.25 if s == 2 else 0.5,
                "min_loss_tokens": 0 if s == 2 else 3, "max_loss_tokens": 3,
                "min_loss_frac": 0.0 if s == 2 else 0.5, "max_loss_frac": 0.5,
                "zero_loss_batches": 1 if s == 2 else 0,
                "label_convention": "causal_lm_shifted", "world_size": 1,
                "microbatches": [
                    {"mb": 0, "input_tokens": 6, "pad_tokens": 0, "non_pad_tokens": 6,
                     "loss_tokens": 0 if s == 2 else 3, "loss_frac": 0.0 if s == 2 else 0.5,
                     **({"empty": True} if s == 2 else {}), "convention": "causal_lm_shifted",
                     "ref": {"indices": [s * 2], "batch_index": s * 2}},
                    {"mb": 1, "input_tokens": 6, "pad_tokens": 0, "non_pad_tokens": 6,
                     "loss_tokens": 3, "loss_frac": 0.5, "convention": "causal_lm_shifted",
                     "ref": {"indices": [s * 2 + 1], "batch_index": s * 2 + 1}},
                ],
            },
        }
        for s in range(5)
    ]
    out["resume config mismatch"] = resume_config_mismatch()
    out["frozen weights changed"] = frozen_weights_changed()
    out["reply terminator masked"] = [
        {
            "run_id": "reply-ending", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
            "data": {
                "batches": 2, "batch_hash": f"v2:{0xa11ce + s:016x}", "epoch": 0,
                "reply_endings": {
                    "policy": "require", "boundary": "reply_start", "reply_start": [[5, 6]], "shift": "model",
                    "terminators": [2, 7], "ignore_index": -100, "counted": 2, "unread": 0, "replies": 4,
                    "eligible": 4, "supervised": 3 if s in (2, 3) else 4, "masked": 1 if s in (2, 3) else 0,
                    "excluded": 0, "empty_batch": 0, "truncated": 0, "missing": 0, "pad_only": 0, "unknown": 0,
                    "rows_without_reply": 0, **({"first_masked_mb": 1, "masked_mbs": [1]} if s in (2, 3) else {}),
                },
            },
        }
        for s in range(5)
    ]
    return out


def frozen_weights_changed() -> list[dict]:
    """A frozen-parameter check every 2 steps as `init(frozen_check=True)` writes it: the baseline at step 1, a clean
    comparison at 3, one tensor changed at a sampled position by step 5 and a second seen by its norm at step 7."""
    limits = "a change is proven only at the sampled positions; elsewhere only a change of the norm is seen"
    def check(step: int, compared: int, baselined: int, parameters: dict | None = None) -> dict:
        entry = {"v": 1, "method": "sampled_positions_and_norm", "samples": 64, "every": 2, "watched": 2,
                 "compared": compared, "baselined": baselined, "positions": 96 if compared else 0,
                 "elements": 1056 if compared else 0, "changed": len(parameters or {}), "limits": limits}
        if baselined:
            entry["baselined_why"] = {"first baseline": baselined}
        if parameters:
            entry["parameters"] = parameters
        return entry
    out = []
    for s in range(8):
        r = {"schema_version": 1, "run_id": "frozen", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
             "grad_norm": wobble(s)}
        if s == 1:
            r["frozen_weights"] = check(s, 0, 2)
        elif s == 3:
            r["frozen_weights"] = check(s, 2, 0)
        elif s == 5:
            r["frozen_weights"] = check(s, 2, 0, {"backbone.0.weight": {
                "since": 3, "positions_changed": 2, "positions_compared": 64, "norm_changed": True,
                "first_position": 17, "max_abs_diff": 0.5}})
        elif s == 7:
            r["frozen_weights"] = check(s, 2, 0, {"backbone.2.bias": {
                "since": 5, "positions_changed": 0, "positions_compared": 32, "norm_changed": True}})
        out.append(r)
    return out


CASES = cases()
