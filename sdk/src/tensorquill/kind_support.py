"""How each incident kind's rule has been proven, as the repository records it: one row a kind of
`evidence.INCIDENT_CLASSES`, its value one of `PROVEN_VALUES` and, for every row not "untested", its source: what the
check does and phrases quoted from the files the row rests on (`KIND_EVIDENCE`, as one text in `KIND_SOURCE`), as
they read when the row was written. Every file a row cites is in the tree (the tests check it, as a link); whether a
quoted line is still in its file as written is not checked since Dec 10, 2026, so a sentence of that page may
be reworded without failing a test. A "gpu" row quotes a line that names the GPU it ran on. A check counts only where it fails without the incident: by its exit status where it
exits non-zero then, else by a PASS line it printed that the repository records.

- `"gpu"`: the repository shows a run on a GPU in which a check script planted a failure of the kind and asserted its
  incident (`sdk/VERIFICATION.md`, with the lines copied there from the GPU run sheet, which is not in the repository since Dec 14, 2026), and no other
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

_ROWS: dict[str, tuple[str, str, tuple[tuple[str, str], ...]]] = {
    "moe_imbalance": (
        "gpu",
        "moe_dogfood.py raises unless the first incident is the collapse at the seeded step, layer and router with the expected overloaded and dead experts, so its exit 0 says it was found",
        (
            ("sdk/examples/moe_dogfood.py", "f\"{capture_path}: expected collapse at step {collapse_step}, layer {collapse_layer} \""),
            ("sdk/VERIFICATION.md", "Again on an A100 at `87dbd39` (Dec 3, 2026): `granite-collapse` exited 0"),
            ("sdk/VERIFICATION.md", "| Cell 6 at `87dbd39` | 7 lines exit 0."),
        ),
    ),
    "starved_experts": (
        "gpu",
        "seeded_kinds.py --case starved_experts plants the fault at a known step in a real training run and exits 1 unless the planted arm reports starved_experts inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "grad_spike": (
        "gpu",
        "seeded_failures.py exits 1 unless the incident starts within 50 steps of the seed and lists the planted parameter; on an A100 its grad_spike lines exited 0 at a2e652d (Nov 23, 2026) and at 89a1884 (Dec 2, 2026)",
        (
            ("sdk/examples/seeded_failures.py", "incident = next((i for i in evidence[\"incidents\"] if i[\"kind\"] == \"grad_spike\"), None)"),
            ("sdk/VERIFICATION.md", "Run on a GPU: the six SmolLM2 lines of cell 5 exited 0 at `89a1884` (Dec 2, 2026)"),
            ("sdk/VERIFICATION.md", "| Cell 5 at `89a1884` | 17 of 17 lines exit 0."),
            ("sdk/VERIFICATION.md", "the gradient spike, the stalled weights and the update spike, each of which exits 1 unless its incident names the seeded parameter near the seeded step, exited 0 on an A100 at `a2e652d` (Nov 23, 2026) and again at `89a1884` (Dec 2, 2026)"),
        ),
    ),
    "update_spike": (
        "gpu",
        "seeded_failures.py exits 1 unless the incident is at the seeded step on the seeded parameter; on an A100 its update-spike line exited 0 at a2e652d (Nov 23, 2026) and at 89a1884 (Dec 2, 2026). The rule changed after those runs: since Dec 13, 2026 a history with no spread (a baseline within float32's spacing of the update before) is judged against 20 times its level, where it had no limit, and the seeded update-spike case has not run on a GPU since that change. The update sizes of OLMo-core's SkipStepAdamW (SkipStepAdamWReader) are tested against the weights' change on the CPU only, on Dec 16, 2026; the rule has not run on them against a planted spike",
        (
            ("sdk/examples/seeded_failures.py", "incident = next((i for i in evidence[\"incidents\"] if i[\"kind\"] == UPDATE), None)"),
            ("sdk/VERIFICATION.md", "each applied update's size for each parameter is the weights' change within a relative 5e-4 (weight decay 0), before and after an update SkipStepAdamW skipped"),
            ("sdk/VERIFICATION.md", "Run on a GPU: the six SmolLM2 lines of cell 5 exited 0 at `89a1884` (Dec 2, 2026)"),
            ("sdk/VERIFICATION.md", "| Cell 5 at `89a1884` | 17 of 17 lines exit 0."),
            ("sdk/VERIFICATION.md", "the gradient spike, the stalled weights and the update spike, each of which exits 1 unless its incident names the seeded parameter near the seeded step, exited 0 on an A100 at `a2e652d` (Nov 23, 2026) and again at `89a1884` (Dec 2, 2026)"),
        ),
    ),
    "stalled_weights": (
        "gpu",
        "seeded_failures.py exits 1 unless the incident lists the planted parameter with an onset within 50 steps of the first step the freeze could show; on an A100 its stalled-weight lines exited 0 at a2e652d (Nov 23, 2026) and at 89a1884 (Dec 2, 2026). The rule changed after those runs: since Dec 13, 2026 a weight check whose interval had every recorded learning rate at 0 is not judged and is listed under not_checked as zero_lr, and the seeded stalled-weight case has not run on a GPU since that change",
        (
            ("sdk/examples/seeded_failures.py", "incident = next((i for i in evidence[\"incidents\"] if i[\"kind\"] == \"stalled_weights\"), None)"),
            ("sdk/VERIFICATION.md", "Run on a GPU: the six SmolLM2 lines of cell 5 exited 0 at `89a1884` (Dec 2, 2026)"),
            ("sdk/VERIFICATION.md", "| Cell 5 at `89a1884` | 17 of 17 lines exit 0."),
            ("sdk/VERIFICATION.md", "the gradient spike, the stalled weights and the update spike, each of which exits 1 unless its incident names the seeded parameter near the seeded step, exited 0 on an A100 at `a2e652d` (Nov 23, 2026) and again at `89a1884` (Dec 2, 2026)"),
        ),
    ),
    "repeated_steps": (
        "gpu",
        "seeded_kinds.py --case repeated_steps plants the fault at a known step in a real training run and exits 1 unless the planted arm reports repeated_steps inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "loss_scale_trouble": (
        "gpu",
        "seeded_kinds.py --case loss_scale_trouble plants the fault at a known step in a real training run and exits 1 unless the planted arm reports loss_scale_trouble inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16). The rule changed after that run: a positive scale below 1 requires a higher earlier reading, zero or a negative scale raises immediately (Dec 14, 2026), and the planted case has not run on a GPU since that change",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "resume_lr_change": (
        "gpu",
        "seeded_kinds.py --case resume_lr_change plants the fault at a known step in a real training run and exits 1 unless the planted arm reports resume_lr_change inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "resume_data_mismatch": (
        "cpu",
        "data_checkpoint_check.py exits 1 unless its bad case raises exactly the three kinds at the planted epoch and resume; it trains on the CPU wherever it is run (it holds no device), so its exit 0 in the A100 cells is a CPU result",
        (
            ("sdk/examples/data_checkpoint_check.py", "ok = set(found) == wanted"),
            ("sdk/examples/data_checkpoint_check.py", "return 1 if failed else 0"),
            ("sdk/VERIFICATION.md", "| \"PASS\" for the bad and the good case | dry-run |"),
        ),
    ),
    "resume_incomplete": (
        "cpu",
        "as resume_data_mismatch; since Dec 5, 2026 its bad case also loads the checkpoint again inside the resumed attempt without a tensor and exits 1 unless that load is a change of the incident at its step naming the tensor, and its good case exits 1 unless that load rolled the optimizer back to the save (run on the CPU of an Apple M1 Pro that day, PASS for both cases; the A100 cells ran the script before that part)",
        (
            ("sdk/examples/data_checkpoint_check.py", "ok = set(found) == wanted"),
            ("sdk/examples/data_checkpoint_check.py", "return 1 if failed else 0"),
            ("sdk/examples/data_checkpoint_check.py", "inside = [c for c in found[\"resume_incomplete\"][\"changes\"] if c[\"step\"] == RELOAD_AT]"),
            ("sdk/VERIFICATION.md", "| \"PASS\" for the bad and the good case | dry-run |"),
        ),
    ),
    "data_stalled": (
        "gpu",
        "seeded_kinds.py --case data_stalled plants the fault at a known step in a real training run and exits 1 unless the planted arm reports data_stalled inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "epoch_order_repeated": (
        "cpu",
        "as resume_data_mismatch",
        (
            ("sdk/examples/data_checkpoint_check.py", "ok = set(found) == wanted"),
            ("sdk/examples/data_checkpoint_check.py", "return 1 if failed else 0"),
            ("sdk/VERIFICATION.md", "| \"PASS\" for the bad and the good case | dry-run |"),
        ),
    ),
    "loss_mask_empty": (
        "gpu",
        "seeded_kinds.py --case loss_mask_empty plants the fault at a known step in a real training run and exits 1 unless the planted arm reports loss_mask_empty inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "resume_config_mismatch": (
        "gpu",
        "resume_config_check.py saves a checkpoint and its configuration sidecar in one process, loads it in a second and exits 1 unless the detected case raises the incident at the resumed step naming the changed fields, the healthy case reads checked with none and the unavailable case reads unavailable; it ran on the CPU of an Apple M1 Pro on Dec 12, 2026, and with --device cuda it exited 0 on an RTX PRO 6000 Blackwell at the lane commit 952823f5 the same day, whose change is in main; it had not run on a GPU at a commit of main until Dec 13, 2026, when the same command exited 0 on an L40S at 4fbcc4cc",
        (
            ("sdk/examples/resume_config_check.py", "problems.append(\"expected the incident at step 8 naming grad_accum and global_batch_size\")"),
            ("sdk/examples/resume_config_check.py", "return 1 if any(r[\"problems\"] for r in results) else 0"),
            ("sdk/VERIFICATION.md", "`resume_config_check.py --case all --device cuda` exited 0 on an RTX PRO 6000 Blackwell at the lane commit `952823f5` (Dec 12, 2026)"),
        ),
    ),
    "frozen_weights_changed": (
        "gpu",
        "frozen_weights_check.py changes one watched frozen parameter and exits 1 unless that case raises frozen_weights_changed, the healthy case reads checked with none and the sharded case reads unavailable; all three read as expected under Inductor in BF16 on an RTX PRO 6000 Blackwell on Dec 13, 2026, on a working tree holding the baseline-norm fix that is on main as 79de98d4, not at a commit of main, and again on an L40S at the commit 4fbcc4cc the same day",
        (
            ("sdk/examples/frozen_weights_check.py", "print(f\"{case['case']}: {'ok' if case['ok'] else 'FAILED'} (kind {case['kind']}, run {case['run_state']})\""),
            ("sdk/VERIFICATION.md", "`frozen_weights_check.py --device cuda --dtype bfloat16 --compile inductor` read its three cases as expected on an RTX PRO 6000 Blackwell on Dec 13, 2026"),
        ),
    ),
    "reply_terminator_masked": (
        "gpu",
        "reply_terminator_check.py leaves a reply's terminator out of the loss in one microbatch and exits 1 unless that case raises reply_terminator_masked at its step and microbatch, the healthy case reads checked with none and the two cases without a policy or a mask read unavailable; with --device cuda its four cases printed PASS on an RTX PRO 6000 Blackwell at df22e838 (Dec 12, 2026)",
        (
            ("sdk/examples/reply_terminator_check.py", "return 1 if failed else 0"),
            ("sdk/VERIFICATION.md", "`reply_terminator_check.py --case all --device cuda` printed PASS for its four cases on an RTX PRO 6000 Blackwell at `df22e838` (Dec 12, 2026)"),
        ),
    ),
    "duplicate_batches": (
        "cpu",
        "multi_host_check.py row 8 plants one batch drawn by two ranks and exits 1 unless the incident names them; every row passed in three runs, Gloo on CPU in Docker containers",
        (
            ("sdk/examples/multi_host_check.py", "problems.append(f\"duplicate_batches: {duplicates}\")"),
            ("sdk/VERIFICATION.md", "every row passed in each"),
        ),
    ),
    "activation_spike": (
        "gpu",
        "dense_outlier_check.py prints PASS only when the spike is at the seeded step and leads with the seeded block, and exits 0 either way, so the row rests on a PASS line sdk/VERIFICATION.md records: the RTX PRO 6000 run at 2b56eac. The A100 PASS at d987509 is not counted: that form of the check asked only that the spike include the seeded block, and the run led with block 31",
        (
            ("sdk/examples/dense_outlier_check.py", "first in {seeded_block}: {'PASS' if hit else 'FAIL'}"),
            ("sdk/VERIFICATION.md", "**RTX PRO 6000 result, block 8** (Colab, PyTorch `2.14.1+cu130`, commit `2b56eac`, `--layer 8`, the case Gate 2 names; the same channels 87 and 398): **`PASS`**"),
        ),
    ),
    "activation_drift": (
        "gpu",
        "seeded_kinds.py --case activation_drift plants the fault at a known step in a real training run and exits 1 unless the planted arm reports activation_drift inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16). The default plant is in the middle block's mlp.down_proj; planted at the block's output instead, as the case first was (it failed its first GPU pass at 490bb986), the drift is found but named first in a later block on CUDA, and that case fails there",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "dead_activations": (
        "gpu",
        "seeded_kinds.py --case dead_activations plants the fault at a known step in a real training run and exits 1 unless the planted arm reports dead_activations inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "attention_collapse": (
        "gpu",
        "seeded_kinds.py --case attention_collapse plants the fault at a known step in a real training run and exits 1 unless the planted arm reports attention_collapse inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "attention_uniform": (
        "gpu",
        "seeded_kinds.py --case attention_uniform plants the fault at a known step in a real training run and exits 1 unless the planted arm reports attention_uniform inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "attention_logit_growth": (
        "gpu",
        "seeded_kinds.py --case attention_logit_growth plants the fault at a known step in a real training run and exits 1 unless the planted arm reports attention_logit_growth inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "non_finite": (
        "gpu",
        "seeded_kinds.py --case non_finite plants the fault at a known step in a real training run and exits 1 unless the planted arm reports non_finite inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16). Two limits are documented: a negative infinity in an activation reads as NaN, and a finite gradient whose squares overflow float32 reads as non_finite",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "replica_drift": (
        "gpu",
        "replica_check.py (with replica_proof.py) exits 1 unless each planted step raises one replica_drift naming the planted parameter; its control arm passed on two L40S over NCCL at ec089de (Nov 24, 2026)",
        (
            ("sdk/examples/replica_proof.py", "failures.append(f\"step {step}: replica_drift on {due[step]} is due and was not raised\")"),
            ("sdk/VERIFICATION.md", "Run on a GPU on Nov 24, 2026 (`ec089de`), not since: two ranks over NCCL"),
            ("sdk/VERIFICATION.md", "On two L40S over NCCL the control arm passed (Nov 24, 2026, `ec089de`)"),
        ),
    ),
    "memory_growth": (
        "gpu",
        "seeded_kinds.py --case memory_growth plants the fault at a known step in a real training run and exits 1 unless the planted arm reports memory_growth inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16), where the case judges by the incident's step; judged otherwise, it failed its first GPU pass at 490bb986. On the CPU the case reads not proven: the CUDA allocator has no readings there",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "memory_pressure": (
        "gpu",
        "seeded_kinds.py --case memory_pressure plants the fault at a known step in a real training run and exits 1 unless the planted arm reports memory_pressure inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16). On the CPU the case reads not proven: the CUDA allocator has no readings there",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "allocator_retries": (
        "gpu",
        "seeded_kinds.py --case allocator_retries plants the fault at a known step in a real training run and exits 1 unless the planted arm reports allocator_retries inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16). On the CPU the case reads not proven: the CUDA allocator has no readings there",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "hardware_errors": ("untested", "", ()),
    "gpu_throttled": ("untested", "", ()),
    "input_starvation": (
        "gpu",
        "seeded_kinds.py --case input_starvation plants the fault at a known step in a real training run and exits 1 unless the planted arm reports input_starvation inside its window at the planted place and the matched control, with the kind checked, reports none; it printed PASS on an RTX PRO 6000 Blackwell at 12fe107a (Dec 12, 2026; SmolLM2-360M in BF16)",
        (
            ("sdk/examples/seeded_kinds.py", "return Verdict(kind, FAIL, f\"the control arm, with nothing planted, reports {kind} at step {hit.get('step')}: \""),
            ("sdk/VERIFICATION.md", "`seeded_kinds.py --case <kind>` printed PASS for sixteen kinds on an RTX PRO 6000 Blackwell at `12fe107a` (Dec 12, 2026; PyTorch 2.15.0, SmolLM2-360M in BF16, eager)"),
        ),
    ),
    "memory_imbalance": ("untested", "", ()),
    "job_stalled": (
        "cpu",
        "multi_host_check.py row 4 kills a host of a Gloo job and exits 1 unless the run reads job_stalled naming its ranks; every row passed in three runs on CPU",
        (
            ("sdk/examples/multi_host_check.py", "not job_stalled with lost_connection naming ranks 2 and 3"),
            ("sdk/VERIFICATION.md", "every row passed in each"),
        ),
    ),
    "rank_silent": (
        "cpu",
        "multi_host_check.py row 3 cuts a host off and exits 1 unless the run reads rank_silent naming its ranks; every row passed in three runs on CPU",
        (
            ("sdk/examples/multi_host_check.py", "no rank_silent with lost_connection naming ranks 2 and 3 while cut"),
            ("sdk/VERIFICATION.md", "every row passed in each"),
        ),
    ),
    "collective_hang": (
        "gpu",
        "flight_recorder_hang_check.py makes one rank skip an all_reduce so the others hang, and exits 1 unless the evidence holds collective_hang (3, not proven, without every rank's dump); it passed on two L40S over NCCL at ec089de (Nov 24, 2026). Its CPU form reads not proven (exit 3)",
        (
            ("sdk/examples/flight_recorder_hang_check.py", "return [f\"no collective_hang in the evidence (incidents: {kinds or 'none'})\"], [], None"),
            ("sdk/VERIFICATION.md", "**The NCCL path ran once:** `fr-hang` passed on two L40S at `ec089de` (Nov 24, 2026)"),
            ("sdk/VERIFICATION.md", "and the Flight Recorder hang check each passed their own checks"),
        ),
    ),
    "collective_desync": ("untested", "", ()),
    "traincheck_violation": ("untested", "", ()),
    "routing_entropy_collapse": (
        "gpu",
        "seeded_failures.py exits 1 unless the incident names the gate at the seeded step; on an A100 at 89a1884 (Dec 2, 2026) it found the planted collapse on a toy router at step 250. The thresholds were tried on CPU toys only, which says how they were chosen, not whether the rule caught a planted failure",
        (
            ("sdk/examples/seeded_failures.py", "incident = next((i for i in evidence[\"incidents\"] if i[\"kind\"] == ROUTING), None)"),
            ("sdk/VERIFICATION.md", "Run on a GPU: `routing-entropy` found the seeded collapse at step 250"),
            ("sdk/VERIFICATION.md", "First GPU runs: `routing-entropy` (collapse found at step 250, where it was seeded)"),
            ("sdk/VERIFICATION.md", "On an A100 at `89a1884` (Dec 2, 2026) it found that collapse at step 250, where it was seeded"),
        ),
    ),
    "replica_activation_mismatch": (
        "cpu",
        "activation_compare_check.py exits 1 unless its planted arm raises one incident on the CPU; on a GPU it expects nothing raised and has not run there",
        (
            ("sdk/examples/activation_compare_check.py", "planted on the CPU: one {ac.KIND} over the probe steps"),
            ("sdk/VERIFICATION.md", "| `--cpu --nproc 2`, exit 0 |"),
        ),
    ),
}

KIND_PROVEN: dict[str, str] = {kind: value for kind, (value, _, _) in _ROWS.items()}
KIND_EVIDENCE: dict[str, tuple[tuple[str, str], ...]] = {kind: quoted for kind, (value, _, quoted) in _ROWS.items()
                                                         if value != "untested"}
KIND_SOURCE: dict[str, str] = {kind: note + "; " + "; ".join(f"{path}: {phrase!r}" for path, phrase in _ROWS[kind][2])
                               for kind, (value, note, _) in _ROWS.items() if value != "untested"}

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
