# tests/test_fixed_export.py
import json, math
import numpy as np, torch, pytest
from safetensors.torch import load_file
from src.core import constants, stio
from src.core.contract import QuantSpec
from src.core.modelspec import read_modelspec
from src.fixed import export, floor
from tests.synth import make_model_dir

W2 = QuantSpec(2, 64, False, "bf16", "bfloat16", "bfloat16", False)
W3 = QuantSpec(3, 128, False, "bf16", "bfloat16", "bfloat16", False)

def test_pack_codes_2bit_vector():
    signed = np.array([[-2, -1, 0, 1, 1, 0, -1, -2, 1, 1, -2, -2, 0, 0, -1, 1]])
    assert export.pack_codes((signed + 2).astype(np.uint8), 2).tolist() == [[-636544028]]

def test_pack_codes_3bit_vector():
    u = np.array([[3, 0, 5, 2, 7, 4, 1, 6] * 4], dtype=np.uint8)
    assert export.pack_codes(u, 3).tolist() == [[1137079619, 1967375989, -965393466]]

def test_pack_zero_points_3bit_vector():
    u = np.array([0, 7, 4, 3, 6, 1, 5, 2, 7, 0, 4, 6], dtype=np.uint8).reshape(12, 1)
    assert export.pack_zero_points(u, 3).tolist() == [[123004728], [13]]

@pytest.mark.parametrize("bits,out,n", [(2, 96, 256), (3, 96, 256), (3, 40, 384), (2, 17, 128)])
def test_pack_shapes_and_roundtrip(bits, out, n):
    rng = np.random.default_rng(bits * 1000 + out)
    u = rng.integers(0, 2**bits, size=(out, n), dtype=np.uint8)
    words = export.pack_codes(u, bits)
    assert words.dtype == np.int32 and words.shape == (out, math.ceil(n * bits / 32))
    assert np.array_equal(export.unpack_codes(words, bits, n), u)
    z = rng.integers(0, 2**bits, size=(out, n // 64), dtype=np.uint8)
    zw = export.pack_zero_points(z, bits)
    assert zw.shape == (math.ceil(out * bits / 32), n // 64)
    assert np.array_equal(export.unpack_zero_points(zw, bits, out), z)

def test_quantization_config_w2_exact():
    assert export.quantization_config(W2) == {
        "quant_method": "compressed-tensors", "format": "pack-quantized", "ignore": ["lm_head"],
        "kv_cache_scheme": None,
        "config_groups": {"group_0": {
            "targets": ["Linear"], "format": "pack-quantized",
            "weights": {"type": "int", "strategy": "group", "num_bits": 2, "group_size": 64,
                        "symmetric": False, "actorder": None, "scale_dtype": "torch.bfloat16"},
            "input_activations": None, "output_activations": None}}}

@pytest.mark.parametrize("kw,head", [(dict(tied=False, store_head=True), "required"),
                                     (dict(tied=True, store_head=True), "absent"),
                                     (dict(tied=True, store_head=False, bias=True, qk_norm=True), "absent")])
def test_expected_fixed_tensors_matches_validator_rule(tmp_path, kw, head):
    ms = read_modelspec(make_model_dir(tmp_path, **kw)); exp = export.expected_fixed_tensors(ms, W3)
    lin = ms.linears[0]; prefix = lin.name[: -len(".weight")]
    o, i = lin.out_features, lin.in_features
    assert exp[f"{prefix}.weight_packed"] == ("I32", (o, math.ceil(i * 3 / 32)))
    assert exp[f"{prefix}.weight_scale"] == ("BF16", (o, i // 128))
    assert exp[f"{prefix}.weight_shape"] == ("I64", (2,))
    assert exp[f"{prefix}.weight_zero_point"] == ("I32", (math.ceil(o * 3 / 32), i // 128))
    assert lin.name not in exp and exp[ms.embed_name][0] == "BF16"
    assert ("lm_head.weight" in exp) == (head == "required")
    for t in ms.tensors:
        if t.name.endswith(".bias") or "norm" in t.name:
            assert exp[t.name] == ("BF16", t.shape)

def test_floor_beats_plain_minmax_and_respects_ranges():
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((64, 256)) * 0.02).astype(np.float32)
    u, scale_bits, zp = floor.quantise_linear(stio.to_bf16_bits(w, "F32").reshape(w.shape), 2, 64)
    assert u.dtype == np.uint8 and u.max() <= 3 and zp.max() <= 3 and u.shape == (64, 256) and zp.shape == (64, 4)
    scale = torch.from_numpy(scale_bits.view(np.int16)).view(torch.bfloat16).float().numpy()
    assert (scale > 0).all()
    w_hat = (u.reshape(64, 4, 64).astype(np.float32) - zp[:, :, None]) * scale[:, :, None]
    err = ((w_hat.reshape(64, 256) - w) ** 2).sum()
    lo, hi = np.minimum(w.reshape(64, 4, 64).min(-1), 0), np.maximum(w.reshape(64, 4, 64).max(-1), 0)
    s0 = (hi - lo) / 3; z0 = np.clip(np.round(-lo / s0), 0, 3)
    q0 = np.clip(np.round(w.reshape(64, 4, 64) / s0[:, :, None]) + z0[:, :, None], 0, 3)
    err0 = (((q0 - z0[:, :, None]) * s0[:, :, None]).reshape(64, 256) - w) ** 2
    assert err < err0.sum()

def test_all_zero_group_gets_positive_scale():
    w = np.zeros((32, 128), dtype=np.float32)
    u, scale_bits, zp = floor.quantise_linear(stio.to_bf16_bits(w, "F32").reshape(w.shape), 3, 128)
    scale = torch.from_numpy(scale_bits.view(np.int16)).view(torch.bfloat16).float().numpy()
    assert (scale > 0).all() and np.isfinite(scale).all() and np.array_equal(u, np.repeat(zp, 128, axis=1))

@pytest.mark.parametrize("spec", [W2, W3])
def test_write_floor_produces_exact_tensor_set(tmp_path, spec):
    model = make_model_dir(tmp_path / "m", tied=False, store_head=True); ms = read_modelspec(model)
    path = tmp_path / "model.safetensors"
    config = floor.write_floor(ms, spec, path, workers=1)
    header = stio.read_header(path); exp = export.expected_fixed_tensors(ms, spec)
    assert {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()} == exp
    assert export.self_check(path, ms, spec) is None
    got = load_file(str(path)); lin = ms.linears[0]; prefix = lin.name[: -len(".weight")]
    assert got[f"{prefix}.weight_shape"].tolist() == [lin.out_features, lin.in_features]
    original = json.loads((model / "config.json").read_text())
    assert {k: v for k, v in config.items() if k != "quantization_config"} == original
    assert config["quantization_config"] == export.quantization_config(spec)
    u = export.unpack_codes(got[f"{prefix}.weight_packed"].numpy(), spec.weight_bits, lin.in_features)
    zp = export.unpack_zero_points(got[f"{prefix}.weight_zero_point"].numpy(), spec.weight_bits, lin.out_features)
    scale = got[f"{prefix}.weight_scale"].float().numpy(); g = spec.group_size
    w_hat = (u.reshape(lin.out_features, -1, g).astype(np.float32) - zp[:, :, None]) * scale[:, :, None]
    w = load_file(str(ms.shards[0]))[lin.name].float().numpy()
    assert np.corrcoef(w_hat.ravel(), w.ravel())[0, 1] > 0.8


# --- tests for the decisions beyond the brief ---

def test_indivisible_in_features_raises(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path, tied=False, store_head=True))  # in_features 128 and 256
    with pytest.raises(ValueError, match="multiple of group size"):
        export.expected_fixed_tensors(ms, QuantSpec(3, 96, False, "bf16", "bfloat16", "bfloat16", False))

def test_tied_model_with_stored_head_never_writes_it(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=True, store_head=True))
    path = tmp_path / "w.safetensors"; floor.write_floor(ms, W2, path, workers=1)
    assert "lm_head.weight" not in stio.read_header(path) and export.self_check(path, ms, W2) is None

def test_write_floor_keeps_input_config_and_workers_do_not_change_output(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "FLOOR_CHUNK_ELEMENTS", 1000)  # several row chunks per linear
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=True, store_head=False, bias=True, qk_norm=True, dtype="F32"))
    before = json.dumps(ms.config, sort_keys=True)
    p1, p3 = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    c1 = floor.write_floor(ms, W2, p1, workers=1); floor.write_floor(ms, W2, p3, workers=3)
    assert json.dumps(ms.config, sort_keys=True) == before and "quantization_config" not in ms.config
    assert "quantization_config" in c1 and p1.read_bytes() == p3.read_bytes()
    got = load_file(str(p1)); src = load_file(str(ms.shards[0]))
    bias = "model.layers.0.self_attn.q_proj.bias"
    assert torch.equal(got[bias], src[bias].to(torch.bfloat16))  # F32 input is cast like torch

def test_self_check_reports_problems(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True))
    good = tmp_path / "good.safetensors"; floor.write_floor(ms, W2, good, workers=1)
    assert export.self_check(good, ms, W2) is None
    assert "expected" in export.self_check(good, ms, W3) or "missing" in export.self_check(good, ms, W3)
    assert export.self_check(tmp_path / "absent.safetensors", ms, W2) is not None  # never raises
    tensors = load_file(str(good)); lin = ms.linears[0]; prefix = lin.name[: -len(".weight")]

    def rewrite(path, **patch):
        entries = []
        for name, t in tensors.items():
            t = patch.get(name, t)
            kind = {torch.bfloat16: "BF16", torch.int32: "I32", torch.int64: "I64"}[t.dtype]
            arr = t.view(torch.int16).numpy().view(np.uint16) if t.dtype == torch.bfloat16 else t.numpy()
            entries.append((name, kind, tuple(t.shape), arr))
        stio.write_safetensors(path, entries)

    bad_shape = tmp_path / "shape.safetensors"
    rewrite(bad_shape, **{f"{prefix}.weight_shape": torch.tensor([lin.in_features, lin.out_features])})
    assert "weight_shape" in export.self_check(bad_shape, ms, W2)
    scale = tensors[f"{prefix}.weight_scale"].clone(); scale[0, 0] = 0
    bad_scale = tmp_path / "scale.safetensors"; rewrite(bad_scale, **{f"{prefix}.weight_scale": scale})
    assert "weight_scale" in export.self_check(bad_scale, ms, W2)
    scale[0, 0] = float("nan")
    rewrite(bad_scale, **{f"{prefix}.weight_scale": scale})
    assert "weight_scale" in export.self_check(bad_scale, ms, W2)
