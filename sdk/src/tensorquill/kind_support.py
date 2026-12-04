"""How each incident kind's rule has been proven, as the repository records it: one row a kind of
`evidence.INCIDENT_CLASSES`, one of `PROVEN_VALUES`.

- `"gpu"`: a check script plants a failure of the kind and fails unless the kind's incident is raised, and a dated
  run of that script on a GPU is recorded as passed (`sdk/README.md`, "What has been verified, and on what", or
  `GPU_RUN_SHEET.md`'s results). A result counts for the commit it ran on; a rule changed since has not been run
  again on a GPU by this alone.
- `"cpu"`: such a check exists and is recorded as passed on CPU processes only (or trains on the CPU wherever it is
  run), which says nothing of CUDA, NCCL or GPU timing.
- `"untested"`: no check script plants a failure of the kind and asserts its incident. Tests that build records by
  hand hold a rule's arithmetic and are not counted; nor is a script that saw the kind fire without asserting it.

Each row names what it rests on. The judge writes the value into each incident of a rank's report as `proven`
(`judge.report_from_evidence`); the command line and the MCP server read it from here by kind. Imports nothing.
"""

from __future__ import annotations

PROVEN_VALUES = ("gpu", "cpu", "untested")

KIND_PROVEN: dict[str, str] = {
    # The MoE Granite collapse (examples/moe_dogfood.py, `granite-collapse`; first_incident is moe_imbalance's
    # sample), on an A100 at 87dbd39 (README's support table, Granite row; GPU_RUN_SHEET.md, cell 6).
    "moe_imbalance": "gpu",
    "starved_experts": "untested",
    # examples/seeded_failures.py's grad_spike, stalled_weights and update_spike cases on SmolLM2-360M, on an A100 at
    # 89a1884 (README's support table, the seeded_failures row; GPU_RUN_SHEET.md, cell 5).
    "grad_spike": "gpu",
    "update_spike": "gpu",
    "stalled_weights": "gpu",
    "repeated_steps": "untested",
    "loss_scale_trouble": "untested",
    "resume_lr_change": "untested",
    # examples/data_checkpoint_check.py's bad case (a forgotten set_epoch and a bad resume) asserts these three; it
    # trains a small model on the CPU, also where cell 5 ran it on the GPU machine.
    "resume_data_mismatch": "cpu",
    "resume_incomplete": "cpu",
    "data_stalled": "untested",
    "epoch_order_repeated": "cpu",
    # examples/multi_host_check.py row 8, Gloo DDP over Docker hosts (README, "Ranks on several hosts").
    "duplicate_batches": "cpu",
    # examples/dense_outlier_check.py asserts the spike at the seeded step, first in the seeded block, on an A100 at
    # 87dbd39 and on an RTX PRO 6000 (README's support table, SmolLM2 row; GPU_RUN_SHEET.md, cell 6). The drift it
    # records beside it is not asserted by the check, so activation_drift is not counted.
    "activation_spike": "gpu",
    "activation_drift": "untested",
    "dead_activations": "untested",
    "attention_collapse": "untested",
    "attention_uniform": "untested",
    "attention_logit_growth": "untested",
    "non_finite": "untested",
    # examples/replica_check.py plants a divergence and asserts one replica_drift naming it; passed on two L40S on
    # Nov 24, 2026 (README, the paragraph under the support table; its row: not run over NCCL on more than two GPUs).
    "replica_drift": "gpu",
    "memory_growth": "untested",
    "memory_pressure": "untested",
    "allocator_retries": "untested",
    "hardware_errors": "untested",
    "gpu_throttled": "untested",
    "input_starvation": "untested",
    "memory_imbalance": "untested",
    # examples/multi_host_check.py rows 3 and 4: a host cut off or killed (README, "Ranks on several hosts").
    "job_stalled": "cpu",
    "rank_silent": "cpu",
    # examples/flight_recorder_hang_check.py: one rank skips a collective and the evidence must list collective_hang;
    # passed on two L40S on Nov 24, 2026 (README, the paragraph under the support table).
    "collective_hang": "gpu",
    "collective_desync": "untested",
    "traincheck_violation": "untested",
    # examples/seeded_failures.py --case routing_entropy_collapse, on an A100 at 89a1884 (README's support table, the
    # token-entropy row; GPU_RUN_SHEET.md, cell 5).
    "routing_entropy_collapse": "gpu",
    # examples/activation_compare_check.py's planted arm asserts the incident on the CPU (GPU_RUN_SHEET.md, cell M10:
    # --cpu --nproc 2, exit 0); on a GPU the script expects nothing raised, and it has not run there.
    "replica_activation_mismatch": "cpu",
}

# The words the command line prints under an incident for each value.
PROVEN_WORDS = {
    "gpu": "Rule proven: caught a planted failure on a GPU run.",
    "cpu": "Rule proven: caught a planted failure on CPU only.",
    "untested": "Rule proven: not yet tried on a planted failure.",
}


def proven(kind: object) -> str | None:
    """How the rule of `kind` has been proven (`KIND_PROVEN`), or None for a kind this table does not hold."""
    return KIND_PROVEN.get(kind) if isinstance(kind, str) else None


def proven_words(kind: object) -> str | None:
    """The words the command line prints under an incident of `kind` (`PROVEN_WORDS`), or None for a kind this table
    does not hold."""
    value = proven(kind)
    return None if value is None else PROVEN_WORDS[value]
