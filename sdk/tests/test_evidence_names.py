"""`tensorquill.evidence` gives again every public name the `evidence_*` modules gained with the optimizer's skip
flag, the microbatch count and the whole norms of a records folder, for callers that import from it: the same object as
the module that defines it."""

import pytest

from tensorquill import evidence, evidence_all_ranks, evidence_steps, evidence_whole

ADDED = [
    *((evidence_steps, name) for name in ("OPTIMIZER_SKIPPED_BY", "NOT_THE_SCALERS", "SKIP_FLAG_CHECK", "SKIP_FLAG_KINDS",
                                          "optimizers_verdict", "microbatches")),
    *((evidence_whole, name) for name in ("stops_from_ends", "ended_from_ends", "said_elsewhere")),
    *((evidence_all_ranks, name) for name in ("records_whole_norms", "RECORDS_STATES")),
]


@pytest.mark.parametrize("module,name", ADDED, ids=[name for _, name in ADDED])
def test_evidence_gives_the_name_as_the_module_that_defines_it(module, name):
    assert getattr(evidence, name, None) is getattr(module, name)
