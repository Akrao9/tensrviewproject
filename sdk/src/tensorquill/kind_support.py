"""How each incident kind's rule has been proven, as the repository records it: one row a kind of
`evidence.INCIDENT_CLASSES`, its value one of `PROVEN_VALUES` and, for every row not "untested", its source: the file
and what it shows (`KIND_SOURCE`).

- `"gpu"`: the repository shows a run on a GPU in which a check script planted a failure of the kind and asserted its
  incident (`sdk/README.md`, "What has been verified, and on what", or `GPU_RUN_SHEET.md`'s results), and no other
  line of the repository says otherwise. A result counts for the commit it ran on.
- `"cpu"`: such a check is recorded as passed on CPU processes only (or trains on the CPU wherever it is run), which
  says nothing of CUDA, NCCL or GPU timing.
- `"untested"`: no check script that plants a failure of the kind and asserts its incident is recorded as passed.
  Tests that build records by hand hold a rule's arithmetic and are not counted; nor is a script that saw the kind
  fire without asserting it, nor one whose run on the CPU reads not proven.

Where lines of the repository disagree about a row, the lower claim wins: a GPU run that another line says did not
happen, or did not test the rule against a planted failure, counts as no GPU run. The judge writes the value into each
incident of a rank's report as `proven` (`judge.report_from_evidence`); the command line and the MCP server read it
from here by kind. Imports nothing.
"""

from __future__ import annotations

PROVEN_VALUES = ("gpu", "cpu", "untested")

_SEEDED_CPU = ("GPU_RUN_SHEET.md, section 1, the {line} line: its CPU form (--toy) ran ({cpu}). The GPU runs of cell 5"
               " (sdk/README.md's support table, the seeded_failures row) are not counted: sdk/README.md, \"Detector"
               " thresholds are untuned\", says the spike and stalled-weight detectors have not run against a planted"
               " failure of their own kind on a GPU")

# kind: (value, source). A source names the file and what it shows; an "untested" row needs none.
_ROWS: dict[str, tuple[str, str]] = {
    "moe_imbalance": ("gpu", "examples/moe_dogfood.py plants a routing collapse on Granite and fails unless the"
                             " moe_imbalance sample names its step, layer, router and experts; sdk/README.md's support"
                             " table (Granite row) and GPU_RUN_SHEET.md, cell 6 at 87dbd39: granite-collapse exited 0"
                             " on an A100"),
    "starved_experts": ("untested", ""),
    "grad_spike": ("cpu", _SEEDED_CPU.format(line="seeded-both and seeded-spike", cpu="dry-run; CI runs it with --toy")),
    # "Detector thresholds are untuned" names "the spike ... detectors" without saying which; the lower reading wins.
    "update_spike": ("cpu", _SEEDED_CPU.format(line="update-spike", cpu="dry-run")),
    "stalled_weights": ("cpu", _SEEDED_CPU.format(line="seeded-both and seeded-fp32", cpu="dry-run; CI runs it with --toy")),
    "repeated_steps": ("untested", ""),
    "loss_scale_trouble": ("untested", ""),
    "resume_lr_change": ("untested", ""),
    "resume_data_mismatch": ("cpu", "examples/data_checkpoint_check.py's bad case asserts it; the script trains on the"
                                    " CPU (\"caught on CPU\"), also where GPU_RUN_SHEET.md's cell 5 ran it"),
    "resume_incomplete": ("cpu", "examples/data_checkpoint_check.py's bad case asserts it; the script trains on the CPU,"
                                 " also where GPU_RUN_SHEET.md's cell 5 ran it"),
    "data_stalled": ("untested", ""),
    "epoch_order_repeated": ("cpu", "examples/data_checkpoint_check.py's bad case asserts it; the script trains on the"
                                    " CPU, also where GPU_RUN_SHEET.md's cell 5 ran it"),
    "duplicate_batches": ("cpu", "examples/multi_host_check.py row 8 plants one batch drawn by two ranks and asserts"
                                 " the incident; sdk/README.md, \"Ranks on several hosts\": passed in three runs, Gloo"
                                 " on CPU in Docker containers"),
    "activation_spike": ("gpu", "examples/dense_outlier_check.py asserts the spike at the seeded step, first in the"
                                " seeded block; sdk/README.md's support table (SmolLM2 row) and GPU_RUN_SHEET.md, cell"
                                " 6 at 87dbd39: dense-outlier exited 0 on an A100"),
    "activation_drift": ("untested", ""),  # dense_outlier_check.py records it beside the spike but does not assert it
    "dead_activations": ("untested", ""),
    "attention_collapse": ("untested", ""),
    "attention_uniform": ("untested", ""),
    "attention_logit_growth": ("untested", ""),
    "non_finite": ("untested", ""),
    "replica_drift": ("cpu", "examples/replica_check.py plants a divergence and asserts one replica_drift naming it;"
                             " sdk/README.md's support table: tested on CPU only (Gloo, 2, 3 and 8 processes). The two"
                             " L40S run the paragraph under that table names is not counted, the table's row saying"
                             " CPU only"),
    "memory_growth": ("untested", ""),
    "memory_pressure": ("untested", ""),
    "allocator_retries": ("untested", ""),
    "hardware_errors": ("untested", ""),
    "gpu_throttled": ("untested", ""),
    "input_starvation": ("untested", ""),
    "memory_imbalance": ("untested", ""),
    "job_stalled": ("cpu", "examples/multi_host_check.py row 4 kills a host of a Gloo job and asserts job_stalled with"
                           " lost_connection naming its ranks; sdk/README.md, \"Ranks on several hosts\": passed in"
                           " three runs on CPU"),
    "rank_silent": ("cpu", "examples/multi_host_check.py rows 3 and 4 cut off or kill a host and assert rank_silent"
                           " with lost_connection naming its ranks; sdk/README.md, \"Ranks on several hosts\": passed"
                           " in three runs on CPU"),
    # examples/flight_recorder_hang_check.py asserts it, but GPU_RUN_SHEET.md, section 5, says its NCCL path has never
    # run and its CPU form reads not proven (exit 3); the two L40S run sdk/README.md names is not counted.
    "collective_hang": ("untested", ""),
    "collective_desync": ("untested", ""),
    "traincheck_violation": ("untested", ""),
    "routing_entropy_collapse": ("cpu", "examples/seeded_failures.py --case routing_entropy_collapse asserts the"
                                        " incident at the seeded step; GPU_RUN_SHEET.md, the routing-entropy line: its"
                                        " --toy form exited 0 on the CPU. The GPU run of cell 5 is not counted:"
                                        " sdk/README.md, \"A router's token entropy\", says its thresholds were tried on"
                                        " CPU toys only"),
    "replica_activation_mismatch": ("cpu", "examples/activation_compare_check.py's planted arm asserts one incident on"
                                           " the CPU; GPU_RUN_SHEET.md, cell M10: --cpu --nproc 2 exited 0. On a GPU"
                                           " the script expects nothing raised, and it has not run there"),
}

KIND_PROVEN: dict[str, str] = {kind: value for kind, (value, _) in _ROWS.items()}
KIND_SOURCE: dict[str, str] = {kind: source for kind, (value, source) in _ROWS.items() if value != "untested"}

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
