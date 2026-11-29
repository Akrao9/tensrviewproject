"""NVML with every metric failed adds nothing after its note (lane V2, SDK-26; reproduces a row of
OPEN_BUGS.md and failed on the base commit, 66b52d7).
"""

from __future__ import annotations

import sys

import torch


def test_sdk26_nvml_with_every_metric_failed_adds_nothing_after_its_note(monkeypatch):
    from test_system import CUDA0, FakeNvml

    from tensorquill.system import Nvml

    fake = FakeNvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: type("P", (), {"uuid": "1234"})())
    for name in ("temperature", "clock", "power", "ecc", "throttle", "register"):
        fake.fail[name] = FakeNvml.NVMLError(3)
    monkeypatch.setattr(FakeNvml, "nvmlDeviceGetEnforcedPowerLimit", lambda self, handle: (_ for _ in ()).throw(
        FakeNvml.NVMLError(3)))
    reader = Nvml(CUDA0)
    try:
        first = reader.read()
        assert set(first) == {"unavailable"} and len(first["unavailable"]) == 8
        assert reader.read() is None and reader.read() is None
    finally:
        reader.close()
