"""`CASES`: the record sets the detector tests and the golden files are made from.

Moved here from `test_server_detect.py` by lane 4H on Nov 30, 2026, unchanged (the same names in the same
order, the same records), so that the golden files keep their record sets when the Rust detectors' tests go.
`test_server_detect.py` imports `CASES` back, so `from test_server_detect import CASES` works as before.

Nothing here builds a Gate 1 record (`GATE_FIXTURES` stays in `test_server_detect.py`). Limit: the data
cases come from `test_data_server.py`, which skips its whole module without `pyarrow.flight`, so a module
that imports `CASES` is skipped without pyarrow until those generators move too.
"""

from __future__ import annotations

import test_attention
import test_data_server
import test_evidence_system
from _records import edges, everything, moe_edges, one_parameter, record, wobble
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


def growing(stretches) -> list[list[dict]]:
    sent: list[dict] = []
    return [list(sent := sent + stretch) for stretch in stretches]


def cases() -> dict[str, list[dict]]:
    out = {"everything": everything(), "one parameter": one_parameter(), "moe edges": moe_edges()}
    out.update({f"edge {name}": records for name, records in edges().items()})
    stretches = test_data_server.attempts()
    out.update({
        f"data, up to {name}": records
        for (name, _), records in zip(stretches, growing(records for _, records in stretches))
    })
    out.update({f"data edge {name}": records for name, records in test_data_server.edges().items()})
    out["attention"] = test_attention.parity_run()
    out.update({f"attention edge {run}": test_attention.edge_run(run) for run in ("a", "b")})
    out.update({f"resumes, {n + 1} attempts written": records for n, records in enumerate(growing(lr_resumes()))})
    system = test_evidence_system.system_run()
    # Ends inside and at a reading, and at or just past each incident, as the server's stretches do.
    out.update({f"system, {upto} steps": system[:upto] for upto in (10, 11, 112, 115, 190, 230, 260, 300)})
    out.update({f"system edge {name}": records for name, records in test_evidence_system.edges().items()})
    # Too few probes (checked, without enough history), and resumes with nothing to compare.
    out["attention, the first probes"] = test_attention.parity_run()[:30]
    row, tag = test_data_server.row, test_data_server.tag
    out["a resume after a rollback"] = (
        [row(s, 1, tag(s)) for s in range(30)] + [row(s, 2, f"b-{s}") for s in range(10, 15)]
        + [row(s, 3, tag(s)) for s in range(20, 25)]
    )
    unloadable = [row(s, 1, tag(s)) for s in range(10)]
    unloadable[3]["checkpoint"] = {"save": {"components": test_data_server.FULL, "after_step": 30}}
    out["a resume from a checkpoint it cannot have loaded"] = unloadable + [row(s, 2, tag(s)) for s in range(5, 12)]
    out["no run id and no attempt"] = [{"step": s, "ts": float(s), "grad_norm": wobble(s)} for s in range(30)]
    # The size of the optimizer's update: each branch of its rule, and what could not be read.
    out.update(UPDATE_CASES)
    return out


CASES = cases()
