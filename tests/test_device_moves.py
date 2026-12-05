from types import SimpleNamespace

import pytest
import torch

from src.core import devices, resources
from tests.test_e2e_loop import Stage


class FakeTensor:
    """A tensor stand-in: records the calls the helper makes on it."""
    def __init__(self, device, calls):
        self.device, self.calls = device, calls
    def cpu(self):
        self.calls.append("cpu")
        return FakeTensor(SimpleNamespace(type="cpu", index=None), self.calls)
    def to(self, device):
        self.calls.append(("to", device))
        return self


class FakeModule:
    def __init__(self, device, calls):
        self.device, self.calls = device, calls
    def parameters(self):
        return iter([SimpleNamespace(device=self.device)])
    def buffers(self):
        return iter([])
    def _apply(self, fn):
        fn(FakeTensor(self.device, self.calls))
        return self


def cuda(i):
    return SimpleNamespace(type="cuda", index=i)


def test_cpu_to_cpu_moves_are_plain():
    t = torch.arange(6.0).reshape(2, 3)
    assert torch.equal(devices.to_device(t, "cpu"), t)
    m = torch.nn.Linear(3, 2)
    before = [p.clone() for p in m.parameters()]
    out = devices.module_to_device(m, "cpu")
    assert out is m and all(torch.equal(a, b) for a, b in zip(before, m.parameters()))


def test_tensor_between_two_cuda_devices_goes_through_the_host():
    calls = []
    devices.to_device(FakeTensor(cuda(0), calls), cuda(1))
    assert calls[0] == "cpu" and calls[1][0] == "to"
    calls.clear()
    devices.to_device(FakeTensor(cuda(0), calls), cuda(0))
    assert "cpu" not in calls and calls == [("to", cuda(0))]
    calls.clear()
    devices.to_device(FakeTensor(cuda(0), calls), "cuda:1")
    assert calls[0] == "cpu"


def test_module_between_two_cuda_devices_goes_through_the_host_one_tensor_at_a_time():
    calls = []
    devices.module_to_device(FakeModule(cuda(0), calls), cuda(1))
    assert calls[0] == "cpu" and calls[1] == ("to", cuda(1))
    calls.clear()
    devices.module_to_device(FakeModule(cuda(0), calls), cuda(0))
    assert "cpu" not in calls
    calls.clear()
    devices.module_to_device(FakeModule(SimpleNamespace(type="cpu", index=None), calls), cuda(1))
    assert "cpu" not in calls


def test_tied_parameters_stay_one_object():
    m = torch.nn.Module()
    m.embed, m.head = torch.nn.Embedding(5, 3), torch.nn.Linear(3, 5, bias=False)
    m.head.weight = m.embed.weight
    assert devices.module_to_device(m, "cpu") is m
    assert m.head.weight is m.embed.weight


def test_the_e2e_stage_moves_the_batch_and_the_teacher_through_the_helpers(tmp_path, monkeypatch):
    moved_batches, moved_teachers = [], []
    real_t, real_m = devices.to_device, devices.module_to_device

    def spy_tensor(t, device):
        moved_batches.append(device)
        return real_t(t, "cpu")

    def spy_module(m, device):
        moved_teachers.append(device)
        return real_m(m, "cpu")

    monkeypatch.setattr(devices, "to_device", spy_tensor)
    monkeypatch.setattr(devices, "module_to_device", spy_module)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(resources, "gpu_free_bytes", lambda index: None)
    s = Stage(tmp_path)
    s.run(token_budget=256)
    assert moved_teachers == ["cuda:1"]
    assert moved_batches                                                       # the teacher's forward and the parts back
    assert any("moved through host memory" in line and line.startswith("qc.e2e: the teacher is on") for line in s.lines)
