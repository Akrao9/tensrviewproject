# Which launcher variables give the rank and world size, and in what order

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Used when no process group is initialised (OG4). Under `torchrun` started by `srun`, `SLURM_PROCID` is the node's task and `RANK` the global rank. `srun -N2 torchrun --nproc-per-node 4` would read rank 5 of 2 if the world size came from another launcher. Accelerate reads the same names in its own order (`utils/environment.py`, `get_cpu_distributed_information`); Lightning reads `SLURM_PROCID` with `SLURM_NTASKS` (`plugins/environments/slurm.py`). An `mpirun` started inside a SLURM step's task inherits that task's SLURM variables.

## Decision

`RANK` first, then `SLURM_PROCID`, Open MPI's, then PMI's; the world size is always the same launcher's. Under SLURM, an MPI rank (`OMPI_COMM_WORLD_RANK`, `PMI_RANK`) that differs from `SLURM_PROCID` is the process's own, so the SLURM pair is passed over.

## Consequences

srun's own MPI launch sets the SLURM and MPI ranks alike: checked Dec 10, 2026 in Slurm's source, where the pmi2 plugin sets `PMI_RANK` and `PMI_SIZE`, and the pmix plugin `PMIX_RANK`, from the task's global ID and the step's task count, the values of `SLURM_PROCID` and `SLURM_STEP_NUM_TASKS`. MPICH's Hydra sets `PMI_RANK` and `PMI_SIZE` only in its default mode: under `-pmi-port` it sets `PMI_PORT` and `PMI_ID`, which are not read, so such a process reads rank 0 of 1. tests/test_launcher_rank.py holds one case per launcher, with the pages and source files it was checked against.

## Where

- sdk/src/tensorquill/tracker.py
