"""`role` and `hardware` in the run manifest (ARCHITECTURE.md v0.1 item 4, Dec 11, 2026).

`init(role=...)` (`"trainer"` by default) and the hardware read once at `init` (`manifest.hardware_block`) go into
`<run_id>.run.json`. Both keys are additive: PROTOCOL stays 8, and a server of this protocol stores the manifest
and serves it back with them. A manifest written before them has neither, and `manifest.role_of` and
`manifest.hardware_of` read that as not recorded, never as `"trainer"` or as no accelerator.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import judge
from tensorquill import manifest as mf
from tensorquill.sink import MemorySink

MPS = torch.backends.mps.is_available()
ENTRY_NAMES = ("device_type", "accelerator", "device_count", "memory_per_device_bytes", "runtime_version",
               "cpu_count", "platform", "machine")


@pytest.fixture(autouse=True)
def no_tracker(monkeypatch):
    for name in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_NAME", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "RANK",
                 "LOCAL_RANK", "WORLD_SIZE", mf.PROJECT_ENV, mf.NAME_ENV, "TENSORQUILL_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    monkeypatch.delitem(sys.modules, "wandb", raising=False)


def _manifest_of(tmp_path: Path, model: nn.Module | None = None, **options) -> dict:
    model = model or nn.Linear(4, 2)
    path = tmp_path / "r.rank0.jsonl"
    tensorquill.init(model, run_id="r", sink=tensorquill.JsonlSink(path), heartbeat_seconds=None, **options).close()
    return json.loads((tmp_path / "r.run.json").read_text())


def test_init_records_the_default_role_and_the_hardware(tmp_path):
    written = _manifest_of(tmp_path)
    assert written["role"] == "trainer" and mf.role_of(written) == "trainer"
    hardware = written["hardware"]
    assert hardware["read_at"] == "init" and set(ENTRY_NAMES) <= set(hardware)
    assert hardware["device_type"] == {"value": "cpu"}
    assert hardware["cpu_count"]["value"] >= 1 and hardware["machine"]["value"]
    for name in ("accelerator", "device_count", "memory_per_device_bytes", "runtime_version"):
        assert "not_read" in hardware[name] and "cpu" in hardware[name]["not_read"]
    assert mf.hardware_of(written) == {"recorded": True, **hardware}


def test_a_given_role_is_recorded(tmp_path):
    assert _manifest_of(tmp_path, role="actor")["role"] == "actor"


@pytest.mark.parametrize("role,error", [(3, "must be a string"), ("", "empty"), ("  ", "empty"),
                                         ("x" * 65, "more than 64"), ("a\nb", "control character")])
def test_a_bad_role_raises_at_init_before_anything_is_made(tmp_path, role, error):
    with pytest.raises(ValueError, match=error):
        tensorquill.init(nn.Linear(2, 2), run_id="r", sink=MemorySink(), role=role)


def test_a_disabled_session_takes_role_and_checks_nothing():
    session = tensorquill.init(nn.Linear(2, 2), enabled=False, role=3)
    session.close()


def test_a_manifest_written_before_the_keys_reads_as_not_recorded():
    older = {"schema_version": 1, "project": "p", "name": "n", "run_id": "r"}
    assert mf.role_of(older) is None and mf.role_of(None) is None
    assert mf.hardware_of(older) == {"recorded": False, "why": mf.HARDWARE_NOT_RECORDED}
    assert mf.hardware_of(None) == {"recorded": False, "why": "the run has no manifest"}
    assert mf.role_of({**older, "role": ""}) is None and mf.role_of({**older, "role": 7}) is None
    built = mf.build_manifest(run_id="r", run_id_source="explicit", project="p", name="n")
    assert "role" not in built and "hardware" not in built


def test_a_hardware_read_that_raises_is_recorded_as_not_read(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no uname here")

    monkeypatch.setattr(mf.platform, "machine", broken)
    monkeypatch.setattr(mf, "_device_reads", broken)
    block = mf.hardware_block(torch.device("cpu"))
    assert block["machine"] == {"not_read": "reading it raised RuntimeError: no uname here"}
    assert block["accelerator"] == {"not_read": "reading them raised RuntimeError: no uname here"}
    monkeypatch.setattr(mf, "_read_entry", broken)
    assert mf.hardware_block(torch.device("cpu")) == {"read_at": "init",
                                                      "not_read": "reading it raised RuntimeError: no uname here"}


def test_the_hardware_read_initialises_no_cuda_and_starts_no_process(tmp_path):
    """In a fresh process: `init` on a CPU model leaves CUDA uninitialised, starts no subprocess and, under
    warnings as errors, raises nothing. Read for a CUDA device while CUDA is not initialised, every accelerator
    entry says why it was not read."""
    script = (
        "import subprocess, sys, warnings, json\n"
        "started = []\n"
        "real = subprocess.Popen.__init__\n"
        "def spy(self, *a, **k):\n"
        "    started.append(a)\n"
        "    return real(self, *a, **k)\n"
        "subprocess.Popen.__init__ = spy\n"
        "import torch, tensorquill\n"
        "from tensorquill import manifest as mf\n"
        "from tensorquill.sink import MemorySink\n"
        "warnings.simplefilter('error')\n"
        f"path = {str(tmp_path / 'r.rank0.jsonl')!r}\n"
        "tensorquill.init(torch.nn.Linear(2, 2), run_id='r', sink=tensorquill.JsonlSink(path), heartbeat_seconds=None,"
        " quiet=True).close()\n"
        "block = mf.hardware_block(torch.device('cuda', 0))\n"
        "print(json.dumps({'initialized': torch.cuda.is_initialized(), 'started': len(started), 'cuda': block}))\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    found = json.loads(out.stdout.strip().splitlines()[-1])
    assert found["initialized"] is False and found["started"] == 0
    if not torch.cuda.is_initialized():
        for name in ("accelerator", "device_count", "memory_per_device_bytes", "runtime_version"):
            assert "not initialised" in found["cuda"][name]["not_read"]


@pytest.mark.skipif(not MPS, reason="needs Apple MPS, which this machine does not have")
def test_a_model_on_mps_records_its_accelerator(tmp_path):
    hardware = _manifest_of(tmp_path, nn.Linear(4, 2).to("mps"))["hardware"]
    assert hardware["device_type"] == {"value": "mps"}
    assert hardware["device_count"]["value"] == 1
    assert hardware["memory_per_device_bytes"]["value"][0] > 0
    assert hardware["runtime_version"]["value"].startswith("macOS ")
    if hasattr(torch.backends.mps, "get_name"):
        assert hardware["accelerator"]["value"]
    else:
        assert "has no torch.backends.mps.get_name" in hardware["accelerator"]["not_read"]


def test_the_protocol_is_still_8():
    assert judge.PROTOCOL == 8


def _served(server, path: str) -> tuple[int, object]:
    """GET `path` from the read API of a `JudgedServer`, at the address its command printed
    (`tensorquill-server http on <address>`); (0, None) before it has printed one."""
    import http.client

    found = [line.split()[-1] for line in list(server.out) if line.startswith("tensorquill-server http on ")]
    if not found:
        return 0, None
    host, port = found[0].rsplit(":", 1)
    connection = http.client.HTTPConnection(host, int(port), timeout=30)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read()
    finally:
        connection.close()
    return response.status, (json.loads(body) if body else None)


def test_a_server_of_protocol_8_stores_and_serves_a_manifest_with_role_and_hardware(tmp_path, monkeypatch):
    from test_run_manifest import real_server

    store = tmp_path / "store"
    server = real_server(store)
    local = tmp_path / "local" / "roled.rank0.jsonl"
    try:
        monkeypatch.setenv("TENSORQUILL_ENDPOINT", server.endpoint)
        model = nn.Linear(8, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        with tensorquill.init(model, run_id="roled", role="critic", every=2, sink=tensorquill.JsonlSink(local)):
            for _ in range(4):
                optimizer.zero_grad()
                model(torch.randn(16, 8)).sum().backward()
                optimizer.step()
        monkeypatch.delenv("TENSORQUILL_ENDPOINT")
        written = json.loads((tmp_path / "local" / "roled.run.json").read_text())
        assert written["role"] == "critic" and written["hardware"]["read_at"] == "init"
        deadline = time.monotonic() + 60
        served = None
        while time.monotonic() < deadline:
            code, body = _served(server, "/v1/runs/roled")
            if code == 200 and isinstance(body, dict) and isinstance(body.get("manifest"), dict):
                served = body["manifest"]
                break
            time.sleep(0.2)
        assert served is not None, "the server did not serve the run's manifest"
        assert served["role"] == "critic" and served["hardware"] == written["hardware"]
    finally:
        assert server.terminate() == 0
    stored = json.loads((store / "runs" / "roled" / "run.json").read_text())
    assert stored == written
