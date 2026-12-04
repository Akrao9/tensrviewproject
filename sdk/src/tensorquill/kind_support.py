"""How each incident kind's rule has been proven, as the repository records it: one row a kind of
`evidence.INCIDENT_CLASSES`, its value one of `PROVEN_VALUES` and, for every row not "untested", its source: what the
check does and phrases quoted from the files the row rests on (`KIND_EVIDENCE`, as one text in `KIND_SOURCE`). Each
phrase is in its file as written, so a line that is later corrected breaks the row's test; a "gpu" row quotes a line
that names the GPU it ran on. A check counts only where it fails without the incident: by its exit status where it
exits non-zero then, else by a PASS line it printed that the repository records.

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

# kind: (value, what the check does and why the row has this value, ((file from the repository's root, a phrase quoted
# from it), ...)). An "untested" row rests on nothing.
_ROWS: dict[str, tuple[str, str, tuple[tuple[str, str], ...]]] = {
    "moe_imbalance": (
        "gpu",
        "moe_dogfood.py raises unless the first moe_imbalance sample names the collapsed step, layer, router and experts, so its exit 0 says it was found",
        (
            ("sdk/examples/moe_dogfood.py", "hit = tensorquill.first_incident(evidence)"),
            ("sdk/README.md", "Again on an A100 at `87dbd39` (Dec 3, 2026): `granite-collapse` exited 0"),
            ("GPU_RUN_SHEET.md", "| Cell 6 at `87dbd39` | 7 lines exit 0."),
        ),
    ),
    "starved_experts": ("untested", "", ()),
    "grad_spike": (
        "cpu",
        "seeded_failures.py exits 1 unless the incident is found; CI runs its --toy form on the CPU. Its GPU runs are not counted: the README says the spike and stalled-weight detectors have not run against a planted failure of their own kind on a GPU",
        (
            ("sdk/examples/seeded_failures.py", "incident = next((i for i in evidence[\"incidents\"] if i[\"kind\"] == \"grad_spike\"), None)"),
            (".github/workflows/ci.yml", "python examples/seeded_failures.py --toy --case both"),
            ("sdk/README.md", "but not against a planted failure of their own kind on a GPU"),
        ),
    ),
    "update_spike": (
        "cpu",
        "seeded_failures.py exits 1 unless the incident is found; its --toy form ran on the CPU (the run sheet's update-spike line). Its GPU run is not counted: the README's line on the spike detectors does not say which, and the lower reading wins",
        (
            ("sdk/examples/seeded_failures.py", "incident = next((i for i in evidence[\"incidents\"] if i[\"kind\"] == UPDATE), None)"),
            ("GPU_RUN_SHEET.md", "| the incident at the seeded step on the seeded parameter | dry-run |"),
            ("sdk/README.md", "but not against a planted failure of their own kind on a GPU"),
        ),
    ),
    "stalled_weights": (
        "cpu",
        "seeded_failures.py exits 1 unless the incident is found; CI runs its --toy form on the CPU. Its GPU runs are not counted, as for grad_spike",
        (
            ("sdk/examples/seeded_failures.py", "incident = next((i for i in evidence[\"incidents\"] if i[\"kind\"] == \"stalled_weights\"), None)"),
            (".github/workflows/ci.yml", "python examples/seeded_failures.py --toy --case both"),
            ("sdk/README.md", "but not against a planted failure of their own kind on a GPU"),
        ),
    ),
    "repeated_steps": ("untested", "", ()),
    "loss_scale_trouble": ("untested", "", ()),
    "resume_lr_change": ("untested", "", ()),
    "resume_data_mismatch": (
        "cpu",
        "data_checkpoint_check.py exits 1 unless its bad case raises the three kinds; it trains on the CPU",
        (
            ("sdk/examples/data_checkpoint_check.py", "wanted = {\"epoch_order_repeated\", \"resume_data_mismatch\", \"resume_incomplete\"}"),
            ("sdk/README.md", "`python examples/data_checkpoint_check.py` shows all of it on CPU."),
        ),
    ),
    "resume_incomplete": (
        "cpu",
        "as resume_data_mismatch",
        (
            ("sdk/examples/data_checkpoint_check.py", "wanted = {\"epoch_order_repeated\", \"resume_data_mismatch\", \"resume_incomplete\"}"),
            ("sdk/README.md", "`python examples/data_checkpoint_check.py` shows all of it on CPU."),
        ),
    ),
    "data_stalled": ("untested", "", ()),
    "epoch_order_repeated": (
        "cpu",
        "as resume_data_mismatch",
        (
            ("sdk/examples/data_checkpoint_check.py", "wanted = {\"epoch_order_repeated\", \"resume_data_mismatch\", \"resume_incomplete\"}"),
            ("sdk/README.md", "`python examples/data_checkpoint_check.py` shows all of it on CPU."),
        ),
    ),
    "duplicate_batches": (
        "cpu",
        "multi_host_check.py row 8 plants one batch drawn by two ranks and exits 1 unless the incident names them; every row passed in three runs, Gloo on CPU in Docker containers",
        (
            ("sdk/examples/multi_host_check.py", "problems.append(f\"duplicate_batches: {duplicates}\")"),
            ("sdk/README.md", "every row passed in each"),
        ),
    ),
    "activation_spike": (
        "gpu",
        "dense_outlier_check.py prints PASS only when the spike is at the seeded step and leads with the seeded block, and exits 0 either way, so the row rests on the PASS lines the README records",
        (
            ("sdk/examples/dense_outlier_check.py", "first in {seeded_block}: {'PASS' if hit else 'FAIL'}"),
            ("sdk/README.md", "**A100 result** (Colab, A100-SXM4-80GB"),
            ("sdk/README.md", "- **`PASS`.** The first activation spike is at step 250"),
            ("sdk/README.md", "**RTX PRO 6000 result, block 8** (Colab, PyTorch `2.14.1+cu130`, commit `2b56eac`, `--layer 8`, the case Gate 2 names; the same channels 87 and 398): **`PASS`**"),
        ),
    ),
    # dense_outlier_check.py records it beside the spike but does not check it
    "activation_drift": ("untested", "", ()),
    "dead_activations": ("untested", "", ()),
    "attention_collapse": ("untested", "", ()),
    "attention_uniform": ("untested", "", ()),
    "attention_logit_growth": ("untested", "", ()),
    "non_finite": ("untested", "", ()),
    "replica_drift": (
        "cpu",
        "replica_check.py exits 1 unless a planted step raises one replica_drift naming it; the support table says tested on CPU only, so the two-L40S run of the paragraph under it is not counted",
        (
            ("sdk/examples/replica_check.py", "raises one `replica_drift` naming"),
            ("sdk/README.md", "| CPU, Gloo, 2, 3 and 8 processes | Tested on CPU only"),
        ),
    ),
    "memory_growth": ("untested", "", ()),
    "memory_pressure": ("untested", "", ()),
    "allocator_retries": ("untested", "", ()),
    "hardware_errors": ("untested", "", ()),
    "gpu_throttled": ("untested", "", ()),
    "input_starvation": ("untested", "", ()),
    "memory_imbalance": ("untested", "", ()),
    "job_stalled": (
        "cpu",
        "multi_host_check.py row 4 kills a host of a Gloo job and exits 1 unless the run reads job_stalled naming its ranks; every row passed in three runs on CPU",
        (
            ("sdk/examples/multi_host_check.py", "not job_stalled with lost_connection naming ranks 2 and 3"),
            ("sdk/README.md", "every row passed in each"),
        ),
    ),
    "rank_silent": (
        "cpu",
        "multi_host_check.py row 3 cuts a host off and exits 1 unless the run reads rank_silent naming its ranks; every row passed in three runs on CPU",
        (
            ("sdk/examples/multi_host_check.py", "no rank_silent with lost_connection naming ranks 2 and 3 while cut"),
            ("sdk/README.md", "every row passed in each"),
        ),
    ),
    # flight_recorder_hang_check.py checks it, but GPU_RUN_SHEET.md says its NCCL path has never run and its CPU
    # form reads not proven (exit 3)
    "collective_hang": ("untested", "", ()),
    "collective_desync": ("untested", "", ()),
    "traincheck_violation": ("untested", "", ()),
    "routing_entropy_collapse": (
        "cpu",
        "seeded_failures.py exits 1 unless the incident is at the seeded step; its --toy form exited 0 on the CPU. Its GPU run is not counted: the README says the rule's thresholds were tried on CPU toys only",
        (
            ("sdk/examples/seeded_failures.py", "incident = next((i for i in evidence[\"incidents\"] if i[\"kind\"] == ROUTING), None)"),
            ("GPU_RUN_SHEET.md", "dry-run with `--toy` (Dec 2, exit 0)"),
            ("sdk/README.md", "so they were tried on CPU toys only"),
        ),
    ),
    "replica_activation_mismatch": (
        "cpu",
        "activation_compare_check.py exits 1 unless its planted arm raises one incident on the CPU; on a GPU it expects nothing raised and has not run there",
        (
            ("sdk/examples/activation_compare_check.py", "planted on the CPU: one {ac.KIND} over the probe steps"),
            ("GPU_RUN_SHEET.md", "| `--cpu --nproc 2`, exit 0 |"),
        ),
    ),
}

KIND_PROVEN: dict[str, str] = {kind: value for kind, (value, _, _) in _ROWS.items()}
KIND_EVIDENCE: dict[str, tuple[tuple[str, str], ...]] = {kind: quoted for kind, (value, _, quoted) in _ROWS.items()
                                                         if value != "untested"}
KIND_SOURCE: dict[str, str] = {kind: note + "; " + "; ".join(f"{path}: {phrase!r}" for path, phrase in _ROWS[kind][2])
                               for kind, (value, note, _) in _ROWS.items() if value != "untested"}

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
