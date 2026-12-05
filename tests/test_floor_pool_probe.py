"""The floor probe times a batch on the real worker pool, so its projection holds when threads do not scale (S12-F6)."""

import threading
import time
from types import SimpleNamespace

from src.core import constants
from src.core.contract import QuantSpec
from src.core.modelspec import read_modelspec
from src.fixed import floor
from tests.synth import make_model_dir

W2 = QuantSpec(2, 64, False, "bf16", "bfloat16", "bfloat16", False)
SLEEP = 0.1
WORKERS = 4


def _ms(tmp_path, monkeypatch):
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True))
    smallest = min(x.in_features for x in ms.linears)
    monkeypatch.setattr(constants, "FLOOR_CHUNK_ELEMENTS", smallest * 8)       # many chunks per linear
    return ms


def _fake(monkeypatch, serial):
    """A quantiser that sleeps SLEEP seconds per call, under one lock when `serial`; records the sizes it saw."""
    lock, sizes = threading.Lock(), []

    def quantise_linear(bits, *a, **k):
        sizes.append(bits.size)
        if serial:
            with lock:
                time.sleep(SLEEP)
        else:
            time.sleep(SLEEP)
        return None

    monkeypatch.setattr(floor, "quantise_linear", quantise_linear)
    return sizes


def _limit_between(ms, sizes):
    """A limit that a serialised pool exceeds twice over and a scaling pool stays under (projections: serial
    WORKERS x SLEEP x total / probe elements, parallel SLEEP x total / probe elements)."""
    total = sum(x.out_features * x.in_features for x in ms.linears)
    return 2.0 * SLEEP * total / sum(sizes)


def _probe_sizes(ms, monkeypatch):
    sizes = _fake(monkeypatch, serial=False)
    monkeypatch.setattr(constants, "FLOOR_QUANTISE_SECONDS", 1e9)
    assert floor.choose_grid(ms, W2, WORKERS) == constants.FLOOR_CLIP_GRID
    return list(sizes)


def test_a_serialising_pool_is_not_divided_by_the_worker_count(tmp_path, monkeypatch):
    ms = _ms(tmp_path, monkeypatch)
    sizes = _probe_sizes(ms, monkeypatch)
    assert len(sizes) == WORKERS
    limit = _limit_between(ms, sizes)
    _fake(monkeypatch, serial=True)
    monkeypatch.setattr(constants, "FLOOR_QUANTISE_SECONDS", limit)
    grid = floor.choose_grid(ms, W2, WORKERS)
    assert 1 <= len(grid) <= len(constants.FLOOR_CLIP_GRID) // 2 and grid[0] == 1.0


def test_a_scaling_pool_keeps_all_ratios_under_the_limit(tmp_path, monkeypatch):
    ms = _ms(tmp_path, monkeypatch)
    sizes = _probe_sizes(ms, monkeypatch)
    limit = _limit_between(ms, sizes)
    _fake(monkeypatch, serial=False)
    monkeypatch.setattr(constants, "FLOOR_QUANTISE_SECONDS", limit)
    assert floor.choose_grid(ms, W2, WORKERS) == constants.FLOOR_CLIP_GRID


def test_the_probe_takes_the_chunks_in_order_from_the_first_linears(tmp_path, monkeypatch):
    ms = _ms(tmp_path, monkeypatch)
    sizes = _probe_sizes(ms, monkeypatch)
    lin = ms.linears[0]
    rows = max(1, constants.FLOOR_CHUNK_ELEMENTS // lin.in_features)
    assert sizes == [rows * lin.in_features] * WORKERS and lin.out_features >= rows * WORKERS


def test_the_timing_line_still_prints(tmp_path, monkeypatch, capsys):
    ms = read_modelspec(make_model_dir(tmp_path / "m2", tied=False, store_head=True))
    monkeypatch.setattr(constants, "FLOOR_QUANTISE_SECONDS", 1e-12)
    task = SimpleNamespace(scratch_dir=tmp_path / "scratch", spec=W2)
    floor.publish_floor(task, ms, SimpleNamespace(publish_fixed=lambda *a: None))
    line = [ln for ln in capsys.readouterr().out.splitlines() if "floor: quantise" in ln][0]
    assert line.startswith("[worker") and line.endswith("clip grid 1 of 12 ratios")
