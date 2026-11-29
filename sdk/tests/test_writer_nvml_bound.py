"""Lane W1's row L2: the writer never waits for an NVML reading; it attaches the newest finished one.

Written first, before the fix, against `main` at 66b52d7. Each test says whether it fails there
(fail-before) or guards behaviour the fix must keep (guard). No server binary is needed.
"""

from __future__ import annotations

import sys
import threading
import time
import types
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import system as system_module
from tensorquill.system import SystemReadings

DEADLINE = 20.0  # seconds: a call that waits for good never returns, so a deadline is the only way to see it


# --- L2: the writer never waits for an NVML reading ----------------------------------------------

CUDA0 = torch.device("cuda", 0)
LONG = 30.0  # bounds far beyond any deadline here: a writer that waits for NVML is seen waiting


class HangingNvml(types.ModuleType):
    """The parts of `pynvml` that `system.py` calls; `hang` names calls that block until `release`."""

    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 1
    NVML_MEMORY_ERROR_TYPE_CORRECTED = 0
    NVML_MEMORY_ERROR_TYPE_UNCORRECTED = 1
    NVML_VOLATILE_ECC = 0
    nvmlEventTypeXidCriticalError = 8

    class NVMLError(Exception):
        def __init__(self, value):
            super().__init__(f"NVML error {value}")
            self.value = value

    def __init__(self) -> None:
        super().__init__("pynvml")
        self.hang: set[str] = set()
        self.release = threading.Event()
        self.entered = threading.Event()  # a hung call has been entered
        self.xid: list[int] = []
        self.temperature = 71
        self.calls: list[str] = []

    def _call(self, name):
        self.calls.append(name)
        if name in self.hang:
            self.entered.set()
            self.release.wait()

    def nvmlInit(self):
        self._call("init")

    def nvmlShutdown(self):
        self._call("shutdown")

    def nvmlDeviceGetHandleByUUID(self, uuid):
        return "handle"

    def nvmlDeviceGetHandleByIndex(self, index):
        return "handle"

    def nvmlDeviceGetTemperature(self, handle, sensor):
        self._call("temperature")
        return self.temperature

    def nvmlDeviceGetClockInfo(self, handle, clock):
        return 1410

    def nvmlDeviceGetPowerUsage(self, handle):
        return 250_000

    def nvmlDeviceGetEnforcedPowerLimit(self, handle):
        return 400_000

    def nvmlDeviceGetTotalEccErrors(self, handle, kind, counter):
        return 0

    def nvmlDeviceGetCurrentClocksEventReasons(self, handle):
        return 0

    def nvmlEventSetCreate(self):
        return "events"

    def nvmlDeviceRegisterEvents(self, handle, kinds, events):
        pass

    def nvmlEventSetFree(self, events):
        pass

    def nvmlEventSetWait_v2(self, events, timeout):
        if not self.xid:
            raise self.NVMLError(10)  # NVML_ERROR_TIMEOUT
        return types.SimpleNamespace(eventData=self.xid.pop(0))


@pytest.fixture
def fake_gpu(monkeypatch):
    """CUDA device 0 as `system.py` sees it, NVML faked, and both of T3's bounds far beyond any deadline."""
    monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", lambda index: {
        "allocated_bytes": {"all": {"current": 1, "peak": 1}}, "reserved_bytes": {"all": {"current": 1}}})
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda index: types.SimpleNamespace(total_memory=1 << 30, uuid="1234-abcd"))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(system_module, "NVML_SLOW_SECONDS", LONG, raising=False)
    monkeypatch.setattr(system_module, "NVML_OPEN_SECONDS", LONG, raising=False)
    fake = HangingNvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    yield fake
    fake.release.set()  # no call stays hung past its test


def _on_a_thread(call):
    """Run `call` on a thread of its own; returns the thread and where its result goes."""
    out: dict = {}
    thread = threading.Thread(target=lambda: out.update(result=call()), daemon=True)
    thread.start()
    return thread, out


def test_l2_the_writer_returns_while_an_nvml_reading_hangs(fake_gpu):
    """Fail-before: `write` waits for the reading (up to the bound, here 30 s)."""
    readings = SystemReadings(CUDA0)
    fake_gpu.hang.add("temperature")
    thread, out = _on_a_thread(lambda: readings.write({"cuda": {"allocated": 1}}))
    thread.join(5.0)
    assert not thread.is_alive(), "the writer waited for a hung NVML reading"
    assert out["result"] == {"cuda": {"allocated": 1}}  # no reading had finished: nothing attached
    thread, out = _on_a_thread(lambda: readings.write({}))
    thread.join(5.0)
    assert not thread.is_alive(), "the writer waited for the reading still in the driver"


def test_l2_a_finished_reading_is_attached_once_at_a_later_flush(fake_gpu):
    """Guard on base; after the fix the reading taken after one flush rides on a later one. The newest
    finished reading is attached once: an Xid event is never written twice."""
    readings = SystemReadings(CUDA0)
    fake_gpu.xid = [79]
    parts = []
    deadline = time.monotonic() + DEADLINE
    while not parts and time.monotonic() < deadline:
        written = readings.write({}) or {}
        if "nvml" in written:
            parts.append(written["nvml"])
        else:
            time.sleep(0.01)
    assert parts and parts[0]["temperature_c"] == 71
    for _ in range(20):
        written = readings.write({}) or {}
        if "nvml" in written:
            parts.append(written["nvml"])
        time.sleep(0.005)
    readings.close()
    assert sum(p.get("xid", []).count(79) for p in parts) == 1


def test_l2_the_writer_keeps_up_while_an_nvml_reading_hangs(fake_gpu):
    """The row: with T3's bounded wait the writer sat in it (here 30 s), so its queue filled and, by lane U1's
    decision on C03, capture stopped above about 200 steps a second. Shown without depending on speed: after
    each step the writer must have written the step before it, while every NVML reading hangs from the
    first. Fail-before (the writer waits for the first reading)."""
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = tensorquill.MemorySink()
    fake_gpu.hang.add("init")  # the first reading, which opens NVML, never comes back in this test
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, sink=sink, every=1, system=True)
        session._system = SystemReadings(CUDA0)  # as on a CUDA model
        kept_up = True
        for step in range(10):
            opt.zero_grad()
            model(torch.ones(2, 4)).sum().backward()
            opt.step()
            deadline = time.monotonic() + 5.0  # each step is written when the next one ends
            while len(sink.records) < step and time.monotonic() < deadline:
                time.sleep(0.005)
            if len(sink.records) < step:
                kept_up = False
                break
        fake_gpu.release.set()
        session.close()
    assert kept_up, f"the writer waited for NVML: {len(sink.records)} records after step {step}"
    assert session.writer_error is None
    assert [r["step"] for r in sink.records] == list(range(10))
    assert all("cuda" in r.get("system", {}) for r in sink.records)  # memory is read at every flush


def test_l2_a_reading_still_in_the_driver_past_the_bound_turns_nvml_off_once(fake_gpu, monkeypatch):
    """Guard: the note and NVML going off stay, judged at a later flush instead of waited for. Short
    bounds here; the note is written once and nothing is asked of NVML after it."""
    monkeypatch.setattr(system_module, "NVML_SLOW_SECONDS", 0.05, raising=False)
    monkeypatch.setattr(system_module, "NVML_OPEN_SECONDS", 0.05, raising=False)
    readings = SystemReadings(CUDA0)
    fake_gpu.hang.add("init")
    notes = []
    deadline = time.monotonic() + DEADLINE
    while not notes and time.monotonic() < deadline:
        written = readings.write({}) or {}
        if "nvml" in written:
            notes.append(written["nvml"])
        else:
            time.sleep(0.01)
    assert notes and "NVML is off for this session" in notes[0]["unavailable"]
    asked = len(fake_gpu.calls)
    assert all("nvml" not in (readings.write({}) or {}) for _ in range(5))
    readings.close()
    assert len(fake_gpu.calls) == asked


def test_l2_a_cpu_model_is_told_at_the_first_flush():
    """Guard: what needs no NVML call (a model not on CUDA) is said at the first flush, as before."""
    readings = SystemReadings(torch.device("cpu"))
    written = readings.write({})
    assert written["nvml"] == {"unavailable": "the model is on cpu, not a CUDA device"}
    assert readings.write({}) is None
    readings.close()