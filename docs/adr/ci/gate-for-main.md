# One job, "Gate for main", is the check that main requires, and it runs with always()

Status: accepted. Recorded Dec 10, 2026, when branch protection on main came to require that CI passed on the exact commit.

## Context

A required status check names one check. The names of ci.yml's jobs carry the matrix (Python, PyTorch, shard), the short and the nightly runs have different cells, and a change of documents only runs the `docs` job alone, so no job of the workflow before this one had a name that every run reports.

GitHub counts a job skipped by its `if` as a passing required check ("The job reports "Success"."), and skips a job whose needed job failed unless its `if` holds a status function; its own advice for a required check that depends on other jobs is `always()` with `needs` (Troubleshooting required status checks, "Handling skipped but required checks"). A job that needs another reads its result, one of `success`, `failure`, `cancelled` or `skipped`, from the needs context (Contexts reference, "needs context"). When a run is cancelled, the server evaluates `if` again and a job whose condition is true, as `always()` is, goes on running (Workflow cancellation reference). The expressions reference advises `!cancelled()` over `always()` for most uses; here that would skip the gate in a cancelled run, and a skipped gate reads as a pass.

## Decision

The job `gate`, named "Gate for main", needs every job of ci.yml but the GPU job, which runs only when started by hand, and runs with `if: ${{ always() }}`. Its one step hands `toJSON(needs)` to Python from the runner (no checkout, no action, so it runs in the workspace folder, not the workflow's default `sdk`) and fails unless `changes` succeeded and, on a change of documents only, `docs` succeeded, or, on any other run, every other job it needs succeeded. A job skipped by design (`docs` on a code run, the code jobs on a run of documents only) is passed over; a job that failed or was cancelled fails the gate wherever it is, and so does a needs context the script cannot read.

## Consequences

A run cancelled by a newer run of its concurrency group (the workflow, the ref, and the nightly run apart) still runs the gate, which fails, on the cancelled run's commit. That is read from the documentation of always() and of cancellation, which speaks of jobs already running, and had not been seen on a run when this was written; were the gate skipped instead, a skipped required check would read as a pass, so the first cancelled run is the one to look at. A newer run on the same commit supersedes it: required status checks evaluate only the latest check suite of each workflow (Troubleshooting required status checks). On another commit the failed gate stays on the old commit until it is run again, which matters only if that exact commit is to be pushed to main. A job added to ci.yml must be added to the gate's `needs`, or sdk/tests/test_ci_workflow.py fails.

The check must come from a run that a push started. Seen on Dec 11, 2026: the gate passed on a commit in a run started by hand (`workflow_dispatch`) on its `gate/` branch, twice, and the push of that commit to main was refused with "Required status check "Gate for main" is expected"; GitHub's page says a check from a workflow counts only when the run was triggered by an event such as push or pull_request (Troubleshooting required status checks). So ci.yml runs on a push to `gate/**` as well as to main, such a push always counts as code, and a commit meant for main is pushed to `gate/<sha>` and waited for. Whether the check of that pushed run is accepted had not been seen when this was written.

## Where

- .github/workflows/ci.yml
- sdk/tests/test_ci_workflow.py
