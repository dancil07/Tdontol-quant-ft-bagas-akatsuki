# tests/test_stio.py
import numpy as np, torch
from safetensors.torch import load_file
from src.core import stio

def test_written_file_is_read_by_the_official_library(tmp_path):
    rng = np.random.default_rng(0)
    bf = rng.integers(0, 2**15, size=(3, 4), dtype=np.uint16)
    i32 = rng.integers(-5, 5, size=(2, 2), dtype=np.int32)
    i64 = np.array([3, 4], dtype=np.int64)
    n = stio.write_safetensors(tmp_path / "m.safetensors",
                               [("b.w", "BF16", (3, 4), bf), ("a.p", "I32", (2, 2), i32), ("a.s", "I64", (2,), i64)])
    assert n == (tmp_path / "m.safetensors").stat().st_size
    got = load_file(str(tmp_path / "m.safetensors"))
    assert got["b.w"].dtype == torch.bfloat16 and tuple(got["b.w"].shape) == (3, 4)
    assert np.array_equal(got["b.w"].view(torch.int16).numpy().view(np.uint16), bf)
    assert np.array_equal(got["a.p"].numpy(), i32) and np.array_equal(got["a.s"].numpy(), i64)
    header = stio.read_header(tmp_path / "m.safetensors")
    assert header["b.w"] == {"dtype": "BF16", "shape": [3, 4], "data_offsets": header["b.w"]["data_offsets"]}
    assert stio.data_start(tmp_path / "m.safetensors") % 8 == 0
    assert np.array_equal(stio.open_tensor(tmp_path / "m.safetensors", "b.w"), bf)

def test_to_bf16_bits_matches_torch_rounding():
    x = np.random.default_rng(1).standard_normal(100_000).astype(np.float32) * 0.05
    want = torch.from_numpy(x).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(stio.to_bf16_bits(x, "F32"), want)
    h = x.astype(np.float16)
    want16 = torch.from_numpy(h).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(stio.to_bf16_bits(h.view(np.uint16), "F16"), want16)


# ---- fix round 1
import json, struct
import pytest

def test_callable_tensor_is_called_once_after_the_header(tmp_path):
    path = tmp_path / "c.safetensors"
    seen = []
    def lazy():
        seen.append(path.stat().st_size)  # header is already on disk when we are called
        return np.arange(6, dtype=np.float32).reshape(2, 3)
    stio.write_safetensors(path, [("a", "F32", (2, 3), lazy)])
    assert len(seen) == 1 and seen[0] >= 8 + 1
    assert seen[0] == stio.data_start(path)
    assert np.array_equal(stio.open_tensor(path, "a"), np.arange(6, dtype=np.float32).reshape(2, 3))

def test_write_rejects_mismatched_arrays(tmp_path):
    with pytest.raises(ValueError):
        stio.write_safetensors(tmp_path / "x", [("a", "F32", (2, 2), np.zeros(3, np.float32))])
    with pytest.raises(ValueError):
        stio.write_safetensors(tmp_path / "x", [("a", "F32", (2,), np.zeros(2, np.float64))])

def test_to_bf16_bits_for_integer_input():
    got = stio.to_bf16_bits(np.array([1, -2, 3], dtype=np.int64), "I64")
    want = torch.tensor([1., -2., 3.]).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(got, want)

def test_open_tensor_unknown_dtype(tmp_path):
    body = json.dumps({"a": {"dtype": "ZZ9", "shape": [1], "data_offsets": [0, 4]}}).encode()
    p = tmp_path / "u.safetensors"
    p.write_bytes(struct.pack("<Q", len(body)) + body + b"\0\0\0\0")
    with pytest.raises(ValueError):
        stio.open_tensor(p, "a")
