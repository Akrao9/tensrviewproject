"""How a process knows its rank and world size when no process group is initialised.

A process group, when there is one, decides. Without one, the rank is the first of `RANK`,
`SLURM_PROCID` (inside an `srun` step only), `OMPI_COMM_WORLD_RANK` and `PMI_RANK`, and the world
size is read from the same launcher: `WORLD_SIZE`, `SLURM_STEP_NUM_TASKS`, `OMPI_COMM_WORLD_SIZE`,
`PMI_SIZE`. The SLURM world size is the step's task count, never the job's (`SLURM_NTASKS`): one
plain `python` started in an allocation of several tasks is one rank of a world of one.
`LOCAL_RANK` alone is read as before, with one warning at `init` when the world size is above 1
or not known. A rank that is not below the world size is said once at `init`.

Each case sets the variables a launcher sets (srun(1), sbatch(1), Open MPI's "Environment variables
set for MPI applications") and calls `tensorquill.init` in a temporary folder.
"""

from __future__ import annotations

import json
import os
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import tracker
from tensorquill.sink import MemorySink

LAUNCHER_PREFIXES = ("SLURM_", "OMPI_", "PMI_", "PMIX_", "MPI_LOCAL", "TORCHELASTIC_", "MLFLOW_", "WANDB_",
                     "TENSORQUILL_")
LAUNCHER_NAMES = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK",
                  "GROUP_WORLD_SIZE", "MV2_COMM_WORLD_RANK", "MV2_COMM_WORLD_SIZE")


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """No launcher variable from the machine running the tests, and a folder of its own."""
    for name in list(os.environ):
        if name in LAUNCHER_NAMES or name.startswith(LAUNCHER_PREFIXES):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    assert not (torch.distributed.is_available() and torch.distributed.is_initialized())
    return monkeypatch


def _train(model, steps: int) -> None:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(steps):
        model(torch.randn(3, 2)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()


def _init(env: dict[str, str], monkeypatch, model=None, **options):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    model = nn.Linear(2, 1) if model is None else model
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, every=1, heartbeat_seconds=None, stack_seconds=None, **options)
    said = [str(w.message) for w in caught if "tensorquill" in str(w.message).lower()]
    return session, said


# torchrun alone; torchrun under srun (`RANK` is the global rank, `SLURM_PROCID` the node's task);
# nothing set; srun alone with two tasks; Open MPI; PMI; mpirun started inside a batch script, which
# sees the batch script's `SLURM_PROCID` and no step's task count.
CASES = {
    "torchrun": ({"RANK": "2", "LOCAL_RANK": "2", "WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "4",
                  "TORCHELASTIC_RUN_ID": "abc"}, 2, 4),
    "torchrun_under_srun": ({"RANK": "5", "LOCAL_RANK": "1", "WORLD_SIZE": "8", "TORCHELASTIC_RUN_ID": "abc",
                             "SLURM_JOB_ID": "7", "SLURM_STEP_ID": "0", "SLURM_PROCID": "1", "SLURM_LOCALID": "0",
                             "SLURM_NTASKS": "2", "SLURM_STEP_NUM_TASKS": "2"}, 5, 8),
    "nothing": ({}, 0, 1),
    "srun_two_tasks": ({"SLURM_JOB_ID": "7", "SLURM_STEP_ID": "0", "SLURM_PROCID": "1", "SLURM_LOCALID": "1",
                        "SLURM_NTASKS": "2", "SLURM_NPROCS": "2", "SLURM_STEP_NUM_TASKS": "2"}, 1, 2),
    "open_mpi": ({"OMPI_COMM_WORLD_RANK": "3", "OMPI_COMM_WORLD_SIZE": "4", "OMPI_COMM_WORLD_LOCAL_RANK": "3"}, 3, 4),
    "pmi": ({"PMI_RANK": "1", "PMI_SIZE": "2"}, 1, 2),
    "mpirun_in_a_batch_script": ({"SLURM_JOB_ID": "7", "SLURM_PROCID": "0", "SLURM_NTASKS": "4",
                                  "OMPI_COMM_WORLD_RANK": "1", "OMPI_COMM_WORLD_SIZE": "4"}, 1, 4),
    # mpirun started from inside an srun step of one task: the step's variables are inherited, and the
    # MPI rank, which differs, is the process's own.
    "mpirun_in_a_step": ({"SLURM_JOB_ID": "7", "SLURM_STEP_ID": "0", "SLURM_PROCID": "0", "SLURM_STEP_NUM_TASKS": "1",
                          "SLURM_NTASKS": "1", "OMPI_COMM_WORLD_RANK": "1", "OMPI_COMM_WORLD_SIZE": "4"}, 1, 4),
    "pmi_in_a_step": ({"SLURM_PROCID": "0", "SLURM_STEP_NUM_TASKS": "1", "PMI_RANK": "2", "PMI_SIZE": "3"}, 2, 3),
    # srun's own MPI launch: the two agree, and SLURM's are read.
    "srun_with_pmi_that_agrees": ({"SLURM_PROCID": "1", "SLURM_STEP_NUM_TASKS": "2", "PMI_RANK": "1", "PMI_SIZE": "2"},
                                  1, 2),
    "an_empty_rank_is_passed_over": ({"RANK": "", "SLURM_PROCID": "1", "SLURM_STEP_NUM_TASKS": "2"}, 1, 2),
    "a_digit_that_is_not_ascii_is_passed_over": ({"RANK": "٣", "PMI_RANK": "1", "PMI_SIZE": "2"}, 1, 2),
}


AS_EACH_LAUNCHER_SETS_THEM = {
    "mpich_hydra": ({"PMI_RANK": "2", "PMI_SIZE": "4", "PMI_FD": "7", "PMI_HOSTNAME": "node-a",
                     "MPI_LOCALNRANKS": "2", "MPI_LOCALRANKID": "0"}, 2, 4),
    "mpich_hydra_pmi_port": ({"PMI_PORT": "node-a:41000", "PMI_ID": "2", "MPI_LOCALNRANKS": "2",
                              "MPI_LOCALRANKID": "0"}, 0, 1),
    "intel_mpi_hydra": ({"PMI_RANK": "3", "PMI_SIZE": "4"}, 3, 4),
    "srun_mpi_pmi2": ({"SLURM_JOB_ID": "7", "SLURM_STEP_ID": "0", "SLURM_PROCID": "5", "SLURM_LOCALID": "1",
                       "SLURM_NTASKS": "8", "SLURM_STEP_NUM_TASKS": "8", "PMI_FD": "9", "PMI_JOBID": "7.0",
                       "PMI_RANK": "5", "PMI_SIZE": "8"}, 5, 8),
    "srun_mpi_pmix": ({"SLURM_JOB_ID": "7", "SLURM_STEP_ID": "0", "SLURM_PROCID": "5", "SLURM_LOCALID": "1",
                       "SLURM_NTASKS": "8", "SLURM_STEP_NUM_TASKS": "8", "PMIX_RANK": "5",
                       "PMIX_NAMESPACE": "slurm.pmix.7.0"}, 5, 8),
    "open_mpi_mpirun": ({"OMPI_COMM_WORLD_RANK": "6", "OMPI_COMM_WORLD_SIZE": "8", "OMPI_COMM_WORLD_LOCAL_RANK": "2",
                         "OMPI_COMM_WORLD_LOCAL_SIZE": "4", "OMPI_COMM_WORLD_NODE_RANK": "2",
                         "OMPI_UNIVERSE_SIZE": "16"}, 6, 8),
}


@pytest.mark.parametrize("case", list(AS_EACH_LAUNCHER_SETS_THEM))
def test_each_launcher_variables_are_read_as_its_documentation_and_source_define_them(clean, case):
    """Each launcher's variables, as it sets them, and the rank and world size read from them (checked Dec 10, 2026).

    - MPICH's Hydra, in its default PMI_FD mode: `PMI_RANK` is the process's PMI rank and `PMI_SIZE` the
      process group's `global_process_count`, beside `PMI_FD`, `PMI_HOSTNAME` and the node's `MPI_LOCALNRANKS`
      and `MPI_LOCALRANKID` (src/pm/hydra/proxy/pmip_cb.c on pmodels/mpich main). With `-pmi-port` Hydra sets
      `PMI_PORT` and `PMI_ID` instead, which are not read, so such a process reads rank 0 of 1.
    - Intel MPI's Hydra: "The environment variables you want are PMI_RANK and PMI_SIZE" (an answer by James_T_Intel
      on the Intel MPI Library forum, Nov 23, 2016); its Developer Reference for Linux names no environment variable
      of the rank. Only those two are set here.
    - `srun --mpi=pmi2`: Slurm's pmi2 plugin sets `PMI_RANK` to the task's global ID and `PMI_SIZE` to the step's
      tasks (src/plugins/mpi/pmi2/mpi_pmi2.c), which are what `SLURM_PROCID` ("The MPI rank (or relative process
      ID) of the current process") and `SLURM_STEP_NUM_TASKS` ("Number of processes in the job step or whole
      heterogeneous job step") name in srun(1), so the two agree and SLURM's are read.
    - `srun --mpi=pmix`: Slurm's pmix plugin has PMIx set `PMIX_RANK` to the task's global ID and `PMIX_NAMESPACE`
      to "slurm.pmix.<job>.<step>" (src/plugins/mpi/pmix/mpi_pmix.c and pmixp_info.c; OpenPMIx's
      PMIx_server_setup_fork), beside SLURM's own, which are read; `PMIX_RANK` is not.
    - Open MPI's mpirun: `OMPI_COMM_WORLD_RANK`, "the MPI rank of this process in MPI_COMM_WORLD", and
      `OMPI_COMM_WORLD_SIZE`, "the number of processes in this process's MPI_COMM_WORLD", beside the local and node
      ranks and `OMPI_UNIVERSE_SIZE`, the slots allocated, which "may be different than the number of processes in
      the job" and is not read (Open MPI 5.0.x, "Environment variables set for MPI applications")."""
    env, rank, world = AS_EACH_LAUNCHER_SETS_THEM[case]
    session, said = _init(env, clean, run_id="r", sink=MemorySink())
    try:
        assert (session.run.rank, tracker._rank(), tracker._world_size()) == (rank, rank, world)
        assert said == []
    finally:
        session.close()


@pytest.mark.parametrize("case", list(CASES))
def test_the_rank_and_world_size_come_from_the_launcher(clean, case):
    env, rank, world = CASES[case]
    session, said = _init(env, clean, run_id="r", sink=MemorySink())
    try:
        assert (session.run.rank, tracker._rank(), tracker._world_size()) == (rank, rank, world)
        assert said == []
    finally:
        session.close()


def test_one_plain_python_in_an_allocation_of_several_tasks_is_one_rank_of_one(clean):
    """What a batch script (or `salloc`'s shell) sees, with no `srun`: the job's task count and
    no step's. The process is rank 0 of 1, its manifest says world size 1, and the listing implies
    no missing rank."""
    from tensorquill.runs import list_runs

    env = {"SLURM_JOB_ID": "7", "SLURM_NTASKS": "4", "SLURM_NPROCS": "4", "SLURM_PROCID": "0", "SLURM_LOCALID": "0",
           "SLURM_TASKS_PER_NODE": "4", "SLURM_JOB_NUM_NODES": "1", "SLURM_NNODES": "1"}
    model = nn.Linear(2, 1)
    session, said = _init(env, clean, model)
    _train(model, 3)
    session.close()
    assert (session.run.rank, session.run.run_id, tracker._world_size()) == (0, "run-slurm7", 1)
    assert said == []
    manifest = json.loads((session._sink.path.parent / "run-slurm7.run.json").read_text())
    assert manifest["world_size"] == 1
    rows = list_runs("tensorquill-out")
    assert [(row["run_id"], row["ranks"], row["rank_count"]) for row in rows] == [("run-slurm7", [0], 1)]
    assert rows[0]["end"]["state"] == "closed"
    assert not rows[0]["end"].get("missing")


@pytest.mark.parametrize("env, rank, world", [
    ({"LOCAL_RANK": "1"}, 1, 1),  # no world size: not known
    ({"LOCAL_RANK": "0", "WORLD_SIZE": "2"}, 0, 2),
    ({"LOCAL_RANK": "3", "WORLD_SIZE": "2"}, 3, 2),  # and not below the world size: still one warning
])
def test_local_rank_alone_is_read_with_one_warning_that_it_is_node_local(clean, env, rank, world):
    session, said = _init(env, clean, run_id="r", sink=MemorySink())
    try:
        assert (session.run.rank, tracker._world_size()) == (rank, world)
        assert len(said) == 1, said
        assert "LOCAL_RANK" in said[0] and "node" in said[0]
    finally:
        session.close()


def test_local_rank_in_a_world_of_one_says_nothing(clean):
    session, said = _init({"LOCAL_RANK": "0", "WORLD_SIZE": "1"}, clean, run_id="r", sink=MemorySink())
    try:
        assert (session.run.rank, tracker._world_size(), said) == (0, 1, [])
    finally:
        session.close()


@pytest.mark.parametrize("env, rank, world, names", [
    ({"RANK": "3", "WORLD_SIZE": "2"}, 3, 2, ("RANK", "WORLD_SIZE")),
    ({"RANK": "1"}, 1, 1, ("RANK", "WORLD_SIZE")),
    ({"SLURM_PROCID": "2", "SLURM_STEP_NUM_TASKS": "2"}, 2, 2, ("SLURM_PROCID", "SLURM_STEP_NUM_TASKS")),
    ({"PMI_RANK": "4"}, 4, 1, ("PMI_RANK", "PMI_SIZE")),
])
def test_a_rank_not_below_the_world_size_is_said_once(clean, env, rank, world, names):
    session, said = _init(env, clean, run_id="r", sink=MemorySink())
    try:
        assert (session.run.rank, tracker._world_size()) == (rank, world)
        assert len(said) == 1, said
        assert all(name in said[0] for name in names), said[0]
    finally:
        session.close()


def test_the_warning_is_said_at_each_init_and_once_there(clean):
    clean.setenv("LOCAL_RANK", "1")
    for _ in range(2):
        session, said = _init({}, clean, run_id="r", sink=MemorySink())
        session.close()
        assert len(said) == 1, said


def test_a_process_group_decides_over_the_launchers_variables(clean, tmp_path):
    """Under a group (gloo, world of one here) the group's rank and size are read, whatever the
    variables say, and nothing is said about them."""
    import torch.distributed as dist

    for name, value in {"SLURM_PROCID": "1", "SLURM_STEP_NUM_TASKS": "2", "LOCAL_RANK": "3",
                        "OMPI_COMM_WORLD_RANK": "5", "OMPI_COMM_WORLD_SIZE": "8"}.items():
        clean.setenv(name, value)
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'group'}", rank=0, world_size=1)
    try:
        session, said = _init({}, clean, run_id="r", sink=MemorySink())
        session.close()
        assert (session.run.rank, tracker._rank(), tracker._world_size(), said) == (0, 0, 1, [])
    finally:
        dist.destroy_process_group()


def test_the_slurm_world_size_is_the_steps_task_count():
    """The one place the SLURM world size is read: `SLURM_STEP_NUM_TASKS`, which srun sets for
    each task of a step and sbatch and salloc do not set (srun(1), sbatch(1), salloc(1))."""
    assert tracker._LAUNCHERS[1] == ("SLURM_PROCID", "SLURM_STEP_NUM_TASKS")
