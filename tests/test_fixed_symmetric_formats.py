# tests/test_fixed_symmetric_formats.py
"""K1a: the six launch fixed formats (group 32/64/128, symmetric and asymmetric), proven two independent ways.

1. A reference decoder written HERE from the validator's packed_layout docstring (never importing
   src.fixed.export.unpack_codes/unpack_zero_points, the code under test) must reproduce, bit for bit, the
   weight the quantiser itself intended for every exported Linear, tied or untied head, and, rounded to BF16, the
   weight the module computes with (QuantLinear.quantised_weight).
2. The validator's own structural gate (check_fixed_submission, TensorSet, expected_fixed_tensor_set), imported
   read-only from the staging G.O.D worktree, must accept our export, and must reject a symmetric submission
   that carries weight_zero_point ("extra") and an asymmetric one that lacks it ("missing").

QUANT_STAGING_VALIDATOR_DIR names a G.O.D checkout at ab576983 (the head of PR #1512, which the 14 Dec staging
validator runs; CI checks it out and sets the variable). Without it the validator tests skip and say why. The
validator import needs huggingface_hub (not a dependency of this repo: only quant_structure.py's unused fetch_*
functions import it at module load) and pydantic (already a project dependency) -- a CPU run outside the image adds
`--with huggingface-hub==1.33.0` (the version requirements/trainer.lock pins); this file never calls it over the
network.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from src.core import stio
from src.core.contract import QuantSpec
from src.core.model import load_model
from src.core.modelspec import read_modelspec
from src.fixed import checkpoint
from tests.synth_hf import make_hf_model_dir

STAGING_GOD_ENV = "QUANT_STAGING_VALIDATOR_DIR"

# (weight_bits, group_size, symmetric) for the six QuantFormat in LAUNCH_QUANT_FORMATS
# (core/models/quant_models.py @ab576983): W3A16_ASYM_G128, W3A16_SYM_G128, W2A16_ASYM_G128, W2A16_ASYM_G64,
# W2A16_SYM_G64, W2A16_ASYM_G32.
LAUNCH_FORMATS = (
    (3, 128, False), (3, 128, True), (2, 128, False), (2, 64, False), (2, 64, True), (2, 32, False))


def _validator_quant_structure():
    """validator/evaluation/quant_structure.py loaded from the checkout QUANT_STAGING_VALIDATOR_DIR names, read-only
    (never written to, never pushed anywhere). Skips, saying why, when the variable is unset, names no checkout, or
    huggingface_hub is unavailable."""
    root = os.environ.get(STAGING_GOD_ENV)
    if not root:
        pytest.skip(f"{STAGING_GOD_ENV} is not set: it names a G.O.D checkout at ab576983 for the validator's own "
                    f"structural check")
    module_path = Path(root) / "validator" / "evaluation" / "quant_structure.py"
    if not module_path.is_file():
        pytest.skip(f"{STAGING_GOD_ENV}={root} holds no validator/evaluation/quant_structure.py")
    inserted = root not in sys.path
    if inserted:
        sys.path.insert(0, root)
    try:
        from validator.evaluation import quant_structure
    except ImportError as e:
        pytest.skip(f"validator.evaluation.quant_structure not importable: {e}")
    finally:
        if inserted:
            sys.path.remove(root)
    return quant_structure


def _bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    """BF16 bit pattern -> float32: written from scratch (same shift src.fixed.floor._bf16_floats uses, but not
    calling it), so a packing bug in the module under test cannot cancel out against its own decoder."""
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _unpack_dense(words: np.ndarray, bits: int, n: int) -> np.ndarray:
    """Reference inverse of the dense pack-quantized bitstream, from the validator's own description
    (validator/evaluation/quant_structure.py, packed_layout docstring, and src/fixed/export.py's matching
    pack_codes docstring): value i occupies stream bits [i*bits, (i+1)*bits); stream bit k is bit k % 32 of word
    k // 32, LSB first. [out, words] int32 (two's complement) -> [out, n] uint32. Written independently of
    src.fixed.export.unpack_codes/unpack_zero_points."""
    out = words.shape[0]
    raw = words.astype(np.int64) & 0xFFFFFFFF  # each int32 word's raw 32-bit pattern, as an unsigned value
    values = np.zeros((out, n), dtype=np.uint32)
    for i in range(n):
        v = np.zeros(out, dtype=np.uint32)
        for b in range(bits):
            bit_index = i * bits + b
            word, bit = divmod(bit_index, 32)
            v |= (((raw[:, word] >> np.int64(bit)) & 1).astype(np.uint32)) << np.uint32(b)
        values[:, i] = v
    return values


def _reference_decode(tensors: dict, prefix: str, out_features: int, in_features: int, group_size: int,
                      bits: int, symmetric: bool) -> tuple[np.ndarray, np.ndarray]:
    """(decoded weight [out, in] float32, unpacked codes [out, in] uint32) for one Linear, decoded exactly as
    the validator's evaluator would: symmetric never reads a weight_zero_point tensor and assumes the fixed
    offset 2**(bits-1); asymmetric reads and unpacks it (packed along dim 0, per packed_layout)."""
    groups = in_features // group_size
    u = _unpack_dense(tensors[f"{prefix}.weight_packed"].numpy(), bits, in_features)
    scale_bits = tensors[f"{prefix}.weight_scale"].contiguous().view(torch.int16).numpy().view(np.uint16)
    scale = _bf16_to_f32(scale_bits).reshape(out_features, groups)
    if symmetric:
        assert f"{prefix}.weight_zero_point" not in tensors, f"{prefix}: symmetric export carries weight_zero_point"
        z = np.float32(2 ** (bits - 1))
    else:
        zwords = tensors[f"{prefix}.weight_zero_point"].numpy()
        z = _unpack_dense(zwords.T, bits, out_features).T.astype(np.float32)[:, :, None]
    u_grouped = u.reshape(out_features, groups, group_size).astype(np.float32)
    decoded = (u_grouped - z) * scale[:, :, None]
    return decoded, u


def _export_tiny_model(tmp_path: Path, bits: int, group: int, symmetric: bool, tied: bool):
    model_dir = make_hf_model_dir(tmp_path / "m", tied=tied, hidden=128, layers=1)
    ms = read_modelspec(model_dir)
    spec = QuantSpec(bits, group, symmetric, "bf16", "bfloat16", "bfloat16", False)
    model = load_model(model_dir, "cpu")
    quant = checkpoint.quantise_model(model, ms, spec)
    path = tmp_path / "model.safetensors"
    checkpoint.export_model(path, model, ms, spec, quant)
    return model_dir, ms, spec, quant, path


@pytest.mark.parametrize("bits,group,symmetric", LAUNCH_FORMATS)
@pytest.mark.parametrize("tied", [True, False])
def test_reference_decode_matches_quantiser_intent(tmp_path, bits, group, symmetric, tied):
    _, ms, spec, quant, path = _export_tiny_model(tmp_path, bits, group, symmetric, tied)
    assert len(ms.linears) > 0
    tensors = load_file(str(path))
    for lin in ms.linears:
        prefix = lin.name.removesuffix(".weight")
        groups = lin.in_features // group
        decoded, u_file = _reference_decode(tensors, prefix, lin.out_features, lin.in_features, group, bits, symmetric)

        u_own, scale_bits_own, zp_own = quant[lin.name].export()
        z_own = np.float32(2 ** (bits - 1)) if symmetric else zp_own.reshape(lin.out_features, groups, 1).astype(np.float32)
        intended = (u_own.reshape(lin.out_features, groups, group).astype(np.float32) - z_own) \
            * _bf16_to_f32(scale_bits_own).reshape(lin.out_features, groups, 1)

        assert np.array_equal(u_file, u_own), f"{prefix}: codes decoded from the file differ from the quantiser's own codes"
        assert np.array_equal(decoded, intended), f"{prefix}: reference decode differs from the quantiser's intended weight"
        computed = quant[lin.name].quantised_weight().detach().to(torch.bfloat16)
        assert torch.equal(torch.from_numpy(decoded.reshape(lin.out_features, lin.in_features)).to(torch.bfloat16),
                           computed), f"{prefix}: reference decode differs from the weight the module computes with"
        if symmetric:
            assert np.array_equal(zp_own, np.full_like(zp_own, 2 ** (bits - 1)))


@pytest.mark.parametrize("bits,group,symmetric", LAUNCH_FORMATS)
@pytest.mark.parametrize("tied", [True, False])
def test_validator_structural_check_accepts_our_export(tmp_path, bits, group, symmetric, tied):
    qs = _validator_quant_structure()
    model_dir, ms, spec, quant, path = _export_tiny_model(tmp_path, bits, group, symmetric, tied)

    header = stio.read_header(path)
    actual = qs.TensorSet(tensors={n: qs.TensorSpec(dtype=h["dtype"], shape=list(h["shape"])) for n, h in header.items()})

    base_header = stio.read_header(ms.shards[0])
    base = qs.TensorSet(tensors={n: qs.TensorSpec(dtype=h["dtype"], shape=list(h["shape"]))
                                 for n, h in base_header.items()})
    base_config = json.loads((model_dir / "config.json").read_text())
    vspec = qs.QuantFixedSpec(weight_bits=bits, activation="bf16", group_size=group, symmetric=symmetric)
    expected = qs.expected_fixed_tensor_set(base, base_config, vspec)

    reason = qs.check_fixed_submission(actual, expected)
    assert reason is None, reason
    assert ("lm_head.weight" in header) == (not tied)


def test_validator_rejects_symmetric_export_that_carries_zero_point(tmp_path):
    """A symmetric submission must never carry weight_zero_point: the validator's own check calls that 'extra'."""
    qs = _validator_quant_structure()
    model_dir, ms, spec, quant, path = _export_tiny_model(tmp_path, 2, 64, True, tied=False)
    header = stio.read_header(path)
    lin = ms.linears[0]
    prefix = lin.name.removesuffix(".weight")
    assert f"{prefix}.weight_zero_point" not in header  # our export: confirms there is something to fabricate

    actual_tensors = dict(header)
    groups = lin.in_features // spec.group_size
    actual_tensors[f"{prefix}.weight_zero_point"] = {
        "dtype": "I32", "shape": [-(-lin.out_features * spec.weight_bits // 32), groups]}
    qs_actual = qs.TensorSet(tensors={n: qs.TensorSpec(dtype=h["dtype"], shape=list(h["shape"]))
                                      for n, h in actual_tensors.items()})

    base_header = stio.read_header(ms.shards[0])
    base = qs.TensorSet(tensors={n: qs.TensorSpec(dtype=h["dtype"], shape=list(h["shape"]))
                                 for n, h in base_header.items()})
    base_config = json.loads((model_dir / "config.json").read_text())
    vspec = qs.QuantFixedSpec(weight_bits=spec.weight_bits, activation="bf16", group_size=spec.group_size, symmetric=True)
    expected = qs.expected_fixed_tensor_set(base, base_config, vspec)

    reason = qs.check_fixed_submission(qs_actual, expected)
    assert reason is not None and "extra" in reason and "weight_zero_point" in reason


def test_validator_rejects_asymmetric_export_missing_zero_point(tmp_path):
    """An asymmetric submission must carry weight_zero_point: the validator's own check calls a missing one
    'missing'."""
    qs = _validator_quant_structure()
    model_dir, ms, spec, quant, path = _export_tiny_model(tmp_path, 2, 64, False, tied=False)
    header = stio.read_header(path)
    lin = ms.linears[0]
    prefix = lin.name.removesuffix(".weight")
    assert f"{prefix}.weight_zero_point" in header  # our export: confirms there is something to remove

    actual_tensors = {n: h for n, h in header.items() if n != f"{prefix}.weight_zero_point"}
    qs_actual = qs.TensorSet(tensors={n: qs.TensorSpec(dtype=h["dtype"], shape=list(h["shape"]))
                                      for n, h in actual_tensors.items()})

    base_header = stio.read_header(ms.shards[0])
    base = qs.TensorSet(tensors={n: qs.TensorSpec(dtype=h["dtype"], shape=list(h["shape"]))
                                 for n, h in base_header.items()})
    base_config = json.loads((model_dir / "config.json").read_text())
    vspec = qs.QuantFixedSpec(weight_bits=spec.weight_bits, activation="bf16", group_size=spec.group_size, symmetric=False)
    expected = qs.expected_fixed_tensor_set(base, base_config, vspec)

    reason = qs.check_fixed_submission(qs_actual, expected)
    assert reason is not None and "missing" in reason and "weight_zero_point" in reason
