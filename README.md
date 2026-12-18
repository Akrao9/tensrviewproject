# TensorQuill

> [!WARNING]
> **In development.** TensorQuill has no release yet: 0.1.0 is being prepared and it is not on PyPI. Interfaces, file formats and the protocol between the SDK and the server can still change without notice.

TensorQuill is a debugger for PyTorch training runs. It records statistics inside a training job on every step (MoE router load, block activations, gradient and weight norms, logged values), cheaply enough to leave on and in a way that survives `torch.compile`, and its detectors say what went wrong, where and from which step: 39 kinds of incident, from expert collapse and gradient spikes to stalled weights and silent ranks. Each kind also says whether it was checked, so "no incidents" is never read as "nothing wrong".

## One package, two parts

- [`sdk/`](sdk/README.md): the Python package `tensorquill`. Capture (`tensorquill.init`), the detectors, and the readers: the command line (`python -m tensorquill`), a read-only MCP server for a coding agent, run comparison, and `python -m tensorquill serve`, which starts the server and runs the detectors beside it.
- [`server/`](server/README.md): the Rust program `tensorquill-server`, which the `tensorquill` wheel carries. It takes each rank's records over Arrow Flight, or reads the folder the SDK writes them to, stores them as Parquet on local disk, S3 or GCS, judges each rank's liveness and serves what it stored over a read-only HTTP API on loopback. It runs no detector of its own.

The two speak one protocol number (8): `serve` refuses a server program that reports another.

## Install

The package declares version 0.1.0 (`sdk/src/tensorquill/__init__.py`, `server/Cargo.toml`), which is not yet published: there is no release and it is not on PyPI. Once it is, `pip install tensorquill` installs the package, pyarrow and, on Linux x86-64 and arm64 (glibc 2.17 or newer) and macOS arm64, the server program beside the interpreter; elsewhere (Windows, Intel macOS, musl Linux) it installs without the program, which reading local records does not need, and `serve` says how to build one. From a clone, in the training job's environment (Python 3.11 or later, PyTorch 2.6 or later), as CI installs it:

```bash
python -m pip install -e './sdk[torch,flight]'
```

`torch` is an extra: without it the package installs the readers alone, and `tensorquill.init` says in one line what to install. Name other extras beside `torch` and `flight` (`rerun`, `lightning`, `huggingface`, `nvml`, `mcp`, `dev`). An install for editing builds no program. A wheel built from the source (`pip install --no-binary tensorquill`, or `python -m build sdk`) compiles it and needs Rust: without `cargo` the build stops and says so, and `TENSORQUILL_BUILD_SKIP_SERVER=1` builds it without the program. The server, needed only to stream or to serve a store, is built with a Rust toolchain:

```bash
cargo build --release --manifest-path server/Cargo.toml
export TENSORQUILL_SERVER_BIN=$PWD/server/target/release/tensorquill-server
```

## Quickstart

```python
import torch
import tensorquill

session = tensorquill.init(model)          # after model.to(device), before the first compiled call; routers={...} for MoE
model = torch.compile(model)
for batch in loader:
    loss = model(batch)
    optimizer.zero_grad()
    loss.backward()
    session.log({"train/loss": loss})      # before optimizer.step(), which ends the step
    optimizer.step()
session.close()                            # one JSON line a step in tensorquill-out/<run_id>.rank<rank>.jsonl
```

**Resuming from a checkpoint?** Keep the same run ID and pass the next optimizer step to `tensorquill.init`. After 500 completed updates numbered 0 through 499, use `tensorquill.init(model, run_id=run_id, start_step=500)`. Omitting `start_step` restarts numbering at zero, and TensorQuill warns once at start when the run's records file already holds steps.

## Reading a run

With the command line, on a records file or a run folder in a server's store:

```bash
python -m tensorquill tensorquill-out/<run_id>.rank0.jsonl          # incidents, and <run_id>.rank0.evidence.json
python -m tensorquill runs tensorquill-out                          # every run in the folder
python -m tensorquill serve --records tensorquill-out --store ./store   # a server and its judge over the folder
python -m tensorquill ./store/runs/<run_id> --rank all --watch      # every rank, as the run goes
```

In a web page the server serves itself: add `--ui` to `python -m tensorquill serve` and open the address it prints (port 50052 on 127.0.0.1 unless `--http-listen` names another). It says whether each run needs a look and leads from the verdict to each incident, drawn on its run's steps with the series that shows it; it only reads, loads nothing from the network and listens on loopback, so from another machine you reach it through the SSH tunnel the server prints ("The page" in [server/README.md](server/README.md)).

With a coding agent, through the read-only MCP server over standard input and output: `python -m tensorquill.mcp_server PATH` (installed, also `tensorquill-mcp PATH`; it needs the SDK's `mcp` extra, `tensorquill[mcp]`), where `PATH` is a records file, an evidence file or a run folder in a store. On a cluster that lets you in by SSH, the agent's client starts it on the head node through `ssh` ([RUN_ON_YOUR_JOB.md](sdk/RUN_ON_YOUR_JOB.md), "A coding agent on a cluster, through SSH"). Give the agent [AGENT_INSTRUCTIONS.md](sdk/AGENT_INSTRUCTIONS.md).

## More

- [sdk/RUN_ON_YOUR_JOB.md](sdk/RUN_ON_YOUR_JOB.md): adding TensorQuill to your own job, framework by framework, and reading what it found.
- [sdk/README.md](sdk/README.md): the reference: what is captured, the incident kinds and their thresholds, streaming, serving and the readers.
- [sdk/VERIFICATION.md](sdk/VERIFICATION.md): what has been run, and on what hardware.
- [server/README.md](server/README.md): the server, its store, rank states, the folder route and the read API.
- [CHANGELOG.md](CHANGELOG.md): what 0.1.0 holds.

## License

Apache-2.0 OR MIT, at your option. Both license files are at the repository root and in each package (`sdk/` and `server/`).
