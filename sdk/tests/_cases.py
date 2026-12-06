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
    return out


CASES = cases()
