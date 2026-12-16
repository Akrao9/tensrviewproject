# Changelog

## 0.1.0 (not yet released)

The first release: two packages that are installed together and speak protocol 8.

- `tensorquill`, the Python SDK: capture inside a PyTorch training job (`tensorquill.init`), the detectors (39 kinds of incident, each saying whether it was checked) and the readers: the command line, a read-only MCP server for a coding agent, run comparison, and `python -m tensorquill serve`, which starts the server and runs the detectors beside it.
- `tensorquill-server`, the Rust server: it takes each rank's records over Arrow Flight or from the folder the SDK writes, stores them as Parquet on local disk, S3 or GCS, judges each rank's liveness, and serves a read-only HTTP API and page on loopback.

The SDK needs Python 3.11 or later and PyTorch 2.6 or later. `pip install tensorquill` installs the server program and pyarrow with the SDK; PyTorch is the `torch` extra. Both packages are licensed Apache-2.0 OR MIT.

Changed since the earlier builds: with automatic steps, a save or restore of an optimizer through `torch.distributed.checkpoint` (`get_optimizer_state_dict`, `get_state_dict`, `set_optimizer_state_dict`, `set_state_dict`), or a call of `_NamedOptimizer.init_state`, is no longer recorded as a step. PyTorch steps the optimizer once there only to initialise its state (at learning rate 0 in the checkpoint), and that call was counted, so such a run's step numbers are now one lower from that save, restore or call on, one for each such call, and match the trainer's; the false `resume_incomplete` finding `optimizer/empty` at a restore is gone with it. These two functions of PyTorch's are recognised by name; a library that steps an optimizer the same way from a function of its own is still counted.
