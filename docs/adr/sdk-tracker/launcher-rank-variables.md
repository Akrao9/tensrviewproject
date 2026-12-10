# Which launcher variables give the rank and world size, and in what order

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Used when no process group is initialised (OG4). Under `torchrun` started by `srun`, `SLURM_PROCID` is the node's task and `RANK` the global rank. `srun -N2 torchrun --nproc-per-node 4` would read rank 5 of 2 if the world size came from another launcher. Accelerate reads the same names in its own order (`utils/environment.py`, `get_cpu_distributed_information`); Lightning reads `SLURM_PROCID` with `SLURM_NTASKS` (`plugins/environments/slurm.py`). An `mpirun` started inside a SLURM step's task inherits that task's SLURM variables.

## Decision

`RANK` first, then `SLURM_PROCID`, Open MPI's, then PMI's; the world size is always the same launcher's. Under SLURM, an MPI rank (`OMPI_COMM_WORLD_RANK`, `PMI_RANK`) that differs from `SLURM_PROCID` is the process's own, so the SLURM pair is passed over.

## Consequences

That srun's own MPI launch sets the SLURM and MPI ranks alike is from recall and not checked (see issue verify-launcher-variables).

## Where

- sdk/src/tensorquill/tracker.py
