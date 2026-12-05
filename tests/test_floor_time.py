# tests/test_floor_time.py
from types import SimpleNamespace

import pytest

from src.core import constants
from src.core.contract import QuantSpec
from src.core.modelspec import read_modelspec
from src.fixed import export, floor
from tests.synth import make_model_dir

W2 = QuantSpec(2, 64, False, "bf16", "bfloat16", "bfloat16", False)


def _ms(tmp_path):
    return read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True))


def _clock(monkeypatch, step):
    """A fake timer that advances `step` seconds per call, so one probe takes `step` seconds."""
    now = [0.0]

    def tick():
        now[0] += step
        return now[0]

    monkeypatch.setattr(floor, "_now", tick)


def test_slow_probe_shrinks_the_grid_and_keeps_one(tmp_path, monkeypatch):
    ms = _ms(tmp_path)
    _clock(monkeypatch, 1000.0)  # one chunk takes 1000 s: the projection is far above the limit
    grid = floor.choose_grid(ms, W2, 1)
    assert 1 <= len(grid) < len(constants.FLOOR_CLIP_GRID)
    assert 1.0 in grid and grid[0] == 1.0 and min(grid) >= min(constants.FLOOR_CLIP_GRID) - 1e-9


def test_grid_size_follows_the_projection(tmp_path, monkeypatch):
    ms = _ms(tmp_path)
    total = sum(x.out_features * x.in_features for x in ms.linears)
    rows = min(ms.linears[0].out_features, max(1, constants.FLOOR_CHUNK_ELEMENTS // ms.linears[0].in_features))
    chunk = rows * ms.linears[0].in_features
    # projected = total / (chunk / step) = 2 * limit  ->  k = n / 2
    step = 2 * constants.FLOOR_QUANTISE_SECONDS * chunk / total
    _clock(monkeypatch, step)
    grid = floor.choose_grid(ms, W2, 1)
    assert len(grid) == len(constants.FLOOR_CLIP_GRID) // 2 and grid[0] == 1.0
    assert list(grid) == sorted(grid, reverse=True)


def test_fast_probe_keeps_all_ratios(tmp_path, monkeypatch):
    ms = _ms(tmp_path)
    _clock(monkeypatch, 1e-9)
    assert floor.choose_grid(ms, W2, 1) == constants.FLOOR_CLIP_GRID


def test_small_grid_checkpoint_passes_the_self_check(tmp_path):
    ms = _ms(tmp_path)
    path = tmp_path / "w.safetensors"
    floor.write_floor(ms, W2, path, 1, grid=(1.0, 0.7, 0.5))
    assert export.self_check(path, ms, W2) is None
    one = tmp_path / "one.safetensors"
    floor.write_floor(ms, W2, one, 1, grid=(1.0,))
    assert export.self_check(one, ms, W2) is None


def test_default_grid_output_is_unchanged(tmp_path):
    ms = _ms(tmp_path)
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    floor.write_floor(ms, W2, a, 1)
    floor.write_floor(ms, W2, b, 1, grid=constants.FLOOR_CLIP_GRID)
    assert a.read_bytes() == b.read_bytes()


def test_publish_floor_prints_the_timing_line(tmp_path, monkeypatch, capsys):
    ms = _ms(tmp_path)
    monkeypatch.setattr(constants, "FLOOR_QUANTISE_SECONDS", 1e-12)  # force a small grid
    published = []
    task = SimpleNamespace(scratch_dir=tmp_path / "scratch", spec=W2)
    publisher = SimpleNamespace(publish_fixed=lambda *a: published.append(a))
    floor.publish_floor(task, ms, publisher)
    out = capsys.readouterr().out
    line = [ln for ln in out.splitlines() if "floor: quantise" in ln][0]
    assert line.startswith("[worker")
    assert line.endswith("clip grid 1 of 12 ratios")
    for word in ("quantise", "write", "self-check", "publish"):
        assert f"{word} " in line
    assert len(published) == 1
