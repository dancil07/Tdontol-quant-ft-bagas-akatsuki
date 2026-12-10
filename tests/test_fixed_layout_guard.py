# tests/test_fixed_layout_guard.py
"""The floor's decode guard reads the packed tensors with its own reader, floor.layout_values, written from the
validator's layout rule and never with export.unpack_codes: a packer and an unpacker in export.py that are wrong the
same way pass every round trip together, and every name, dtype and shape stays right, yet the floor must not be
published. The guard must also pass the floor of all six launch formats, tied and untied (no false alarm)."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import constants
from src.core.contract import QuantSpec
from src.core.modelspec import read_modelspec
from src.fixed import export, floor
from tests.synth import make_model_dir

# (weight_bits, group_size, symmetric) of the six launch formats (core/models/quant_models.py @ab576983).
LAUNCH_FORMATS = ((3, 128, False), (3, 128, True), (2, 128, False), (2, 64, False), (2, 64, True), (2, 32, False))


def _words_by_hand(values, bits: int) -> np.ndarray:
    """The int32 words of one row, built with Python integers from the layout rule alone: value i at bits
    [i*bits, (i+1)*bits) of one stream, stream bit k at bit k % 32 of word k // 32, words two's complement."""
    stream = 0
    for i, v in enumerate(values):
        stream |= int(v) << (i * bits)
    words = []
    for j in range(-(-len(values) * bits // 32)):
        u32 = (stream >> (32 * j)) & 0xFFFFFFFF
        words.append(u32 - (1 << 32) if u32 >= 1 << 31 else u32)
    return np.array(words, dtype=np.int32)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("n", [8, 24, 32, 40, 96, 128, 160, 896])
def test_layout_values_reads_words_built_by_hand(bits, n):
    rng = np.random.default_rng(100 * bits + n)
    rows = rng.integers(0, 2 ** bits, (5, n))
    rows[0] = 2 ** bits - 1                 # all ones: full words are -1 as int32, values straddle words at 3 bits
    rows[1] = np.arange(n) % (2 ** bits)
    words = np.stack([_words_by_hand(r, bits) for r in rows])
    want = rows.astype(np.uint8)
    assert np.array_equal(floor.layout_values(words, bits, n), want)
    assert np.array_equal(floor.layout_values(words, bits, n, rows_per_chunk=2), want)
    assert np.array_equal(floor.layout_values(export.pack_codes(want, bits), bits, n), want)


def _bit_reversed(u: np.ndarray, bits: int) -> np.ndarray:
    u = np.asarray(u, dtype=np.uint8)
    out = np.zeros_like(u)
    for b in range(bits):
        out |= ((u >> np.uint8(b)) & np.uint8(1)) << np.uint8(bits - 1 - b)
    return out


def _mutate(monkeypatch, kind: str) -> None:
    """Replace a packer and its unpacker in export.py by a pair that is wrong the same way: the round trip holds."""
    pack, unpack = export.pack_codes, export.unpack_codes
    pack_zp, unpack_zp = export.pack_zero_points, export.unpack_zero_points
    if kind == "values reversed in each row":
        monkeypatch.setattr(export, "pack_codes", lambda u, bits: pack(np.ascontiguousarray(np.asarray(u)[:, ::-1]), bits))
        monkeypatch.setattr(export, "unpack_codes", lambda w, bits, n: np.ascontiguousarray(unpack(w, bits, n)[:, ::-1]))
    elif kind == "bits of each value most significant first":
        monkeypatch.setattr(export, "pack_codes", lambda u, bits: pack(_bit_reversed(u, bits), bits))
        monkeypatch.setattr(export, "unpack_codes", lambda w, bits, n: _bit_reversed(unpack(w, bits, n), bits))
    elif kind == "zero points of the rows reversed":
        monkeypatch.setattr(export, "pack_zero_points",
                            lambda u, bits: pack_zp(np.ascontiguousarray(np.asarray(u)[::-1]), bits))
        monkeypatch.setattr(export, "unpack_zero_points",
                            lambda w, bits, out: np.ascontiguousarray(unpack_zp(w, bits, out)[::-1]))
    else:
        raise ValueError(kind)


def _floor_task(tmp_path, monkeypatch, spec, tied=False):
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=tied, store_head=not tied))
    monkeypatch.setattr(constants, "FLOOR_QUANTISE_SECONDS", 1e-12)  # one clip ratio: the layout is what is tested
    published = []
    task = SimpleNamespace(scratch_dir=tmp_path / "scratch", spec=spec)
    return ms, task, SimpleNamespace(publish_fixed=lambda *a: published.append(a)), published


@pytest.mark.parametrize("kind,bits,group,symmetric,said", [
    ("values reversed in each row", 2, 64, True, "packed codes decoded from the file differ"),
    ("values reversed in each row", 2, 64, False, "packed codes decoded from the file differ"),
    ("values reversed in each row", 3, 128, True, "packed codes decoded from the file differ"),
    ("bits of each value most significant first", 2, 64, True, "packed codes decoded from the file differ"),
    ("bits of each value most significant first", 3, 128, False, "packed codes decoded from the file differ"),
    ("zero points of the rows reversed", 2, 64, False, "the validator's decode of the written file differs"),
    ("zero points of the rows reversed", 3, 128, False, "the validator's decode of the written file differs"),
])
def test_a_packer_and_unpacker_wrong_the_same_way_stop_the_floor(tmp_path, monkeypatch, kind, bits, group, symmetric,
                                                                  said):
    spec = QuantSpec(bits, group, symmetric, "bf16", "bfloat16", "bfloat16", False)
    ms, task, publisher, published = _floor_task(tmp_path, monkeypatch, spec)
    _mutate(monkeypatch, kind)
    rng = np.random.default_rng(7)
    u = rng.integers(0, 2 ** bits, (24, 2 * group)).astype(np.uint8)
    assert np.array_equal(export.unpack_codes(export.pack_codes(u, bits), bits, u.shape[1]), u)   # a round trip holds
    assert np.array_equal(export.unpack_zero_points(export.pack_zero_points(u, bits), bits, u.shape[0]), u)
    with pytest.raises(RuntimeError, match="fixed floor failed its self-check") as raised:
        floor.publish_floor(task, ms, publisher)
    assert said in str(raised.value) and not published
    weights = task.scratch_dir / "floor-model.safetensors"
    assert export.self_check(weights, ms, spec) is None      # names, dtypes, shapes, scales: all still right


@pytest.mark.parametrize("bits,group,symmetric", LAUNCH_FORMATS)
@pytest.mark.parametrize("tied", [True, False])
def test_the_guard_passes_the_floor_of_every_launch_format(tmp_path, monkeypatch, bits, group, symmetric, tied):
    spec = QuantSpec(bits, group, symmetric, "bf16", "bfloat16", "bfloat16", False)
    ms, task, publisher, published = _floor_task(tmp_path, monkeypatch, spec, tied=tied)
    floor.publish_floor(task, ms, publisher)
    assert len(published) == 1
