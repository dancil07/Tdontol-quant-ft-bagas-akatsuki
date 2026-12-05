"""The end-to-end loop releases cached GPU memory after an evaluation, on a CUDA device only."""
import gc
from types import SimpleNamespace

import torch

from src.core import blocktrain
from src.fixed import e2e


def _count(monkeypatch):
    calls = {"empty": 0, "gc": 0}
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.__setitem__("empty", calls["empty"] + 1))
    real_collect = gc.collect
    monkeypatch.setattr(gc, "collect", lambda *a, **k: (calls.__setitem__("gc", calls["gc"] + 1), real_collect())[1])
    return calls


def test_release_cached_does_the_two_calls_on_cuda_only(monkeypatch):
    calls = _count(monkeypatch)
    blocktrain.release_cached(torch.device("cpu"))
    assert calls == {"empty": 0, "gc": 0}
    blocktrain.release_cached(torch.device("cuda"))
    assert calls == {"empty": 1, "gc": 1}


def _loop(device, val, best_val):
    published = []
    loop = SimpleNamespace(device=device, best=SimpleNamespace(val=best_val), task=None, ms=None, publisher=None,
                           state=None, log=lambda line: None, lines=[])
    loop.evaluate = lambda: (val, 0.5)
    loop.line = lambda v: loop.lines.append(v)
    loop.snapshot = lambda v: SimpleNamespace(val=v)
    return loop, published


def test_evaluate_and_publish_releases_after_the_publication_on_cuda(monkeypatch):
    calls = _count(monkeypatch)
    order = []
    monkeypatch.setattr(e2e, "publish_if_better", lambda *a, **k: order.append(("publish", dict(calls))))
    loop, _ = _loop(torch.device("cuda"), 0.1, 0.2)
    assert e2e._Loop.evaluate_and_publish(loop) == 0.1
    assert order == [("publish", {"empty": 0, "gc": 0})] and calls == {"empty": 1, "gc": 1}   # released after publishing


def test_evaluate_and_publish_releases_without_a_publication_too(monkeypatch):
    calls = _count(monkeypatch)
    monkeypatch.setattr(e2e, "publish_if_better", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no publish")))
    loop, _ = _loop(torch.device("cuda"), 0.3, 0.2)
    e2e._Loop.evaluate_and_publish(loop)
    assert calls == {"empty": 1, "gc": 1}


def test_evaluate_and_publish_does_not_touch_the_cache_on_the_cpu(monkeypatch):
    calls = _count(monkeypatch)
    loop, _ = _loop(torch.device("cpu"), 0.3, 0.2)
    e2e._Loop.evaluate_and_publish(loop)
    assert calls == {"empty": 0, "gc": 0}
