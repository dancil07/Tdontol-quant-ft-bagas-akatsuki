import torch

from src.core import resources

GIB = 2**30


def test_free_gpu_memory_counts_the_cache_pytorch_holds(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (10 * GIB, 40 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index: 6 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda index: 2 * GIB)
    assert resources.gpu_free_bytes(0) == 14 * GIB


def test_free_gpu_memory_is_the_driver_value_when_nothing_is_cached(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (10 * GIB, 40 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index: 3 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda index: 3 * GIB)
    assert resources.gpu_free_bytes(1) == 10 * GIB


def test_free_gpu_memory_is_none_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resources.gpu_free_bytes(0) is None
