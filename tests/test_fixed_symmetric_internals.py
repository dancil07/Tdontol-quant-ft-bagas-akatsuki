# tests/test_fixed_symmetric_internals.py
"""K1a internals: the fixed zero point for a symmetric format, at every layer it passes through (the numpy
floor, the torch quantizer, checkpoint read-back and reload), and the two noisy guards that must catch a
drifted or mismatched offset instead of silently publishing it (floor.decode_mismatch,
route.FIXED_EXPORT_BROKEN_STREAK)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.core import stio
from src.core.contract import QuantSpec
from src.core.model import load_model
from src.core.modelspec import read_modelspec
from src.fixed import checkpoint, export, floor, route
from src.fixed.quantizer import QuantLinear, init_grid
from src.fixed.route import FixedState
from tests.synth import make_model_dir
from tests.synth_hf import make_hf_model_dir


def _skewed_weights(out=8, n=256, seed=1):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((out, n)).astype(np.float32) * 0.02)
    w[:, : n // 4] += 0.5  # push one group's max well above |min|: a free zero point would not land on z0
    return w


@pytest.mark.parametrize("bits,group", [(2, 64), (3, 128)])
def test_quantise_linear_symmetric_zero_point_is_fixed(bits, group):
    w = _skewed_weights(n=2 * group)
    bits_arr = stio.to_bf16_bits(w, "F32").reshape(w.shape)
    z0 = 2 ** (bits - 1)
    u, scale_bits, zp = floor.quantise_linear(bits_arr, bits, group, symmetric=True)
    assert zp.shape == (8, 2) and np.array_equal(zp, np.full_like(zp, z0))
    scale = torch.from_numpy(scale_bits.view(np.int16)).view(torch.bfloat16).float().numpy()
    assert np.isfinite(scale).all() and (scale > 0).all()
    assert u.min() >= 0 and u.max() <= 2 ** bits - 1
    w_true = torch.from_numpy(w).to(torch.bfloat16).float().numpy().reshape(8, 2, group)
    w_hat = (u.reshape(8, 2, group).astype(np.float32) - z0) * scale[:, :, None]
    assert ((w_hat - w_true) ** 2).mean() < 0.01  # loose: only "not obviously broken"

    _, _, zp_asym = floor.quantise_linear(bits_arr, bits, group, symmetric=False)
    assert not np.array_equal(zp_asym, np.full_like(zp_asym, z0))  # the free search does not land on z0 here


def test_quantise_linear_all_zero_group_stays_positive_scale_when_symmetric():
    w = np.zeros((4, 128), dtype=np.float32)
    u, scale_bits, zp = floor.quantise_linear(stio.to_bf16_bits(w, "F32").reshape(w.shape), 3, 128, symmetric=True)
    scale = torch.from_numpy(scale_bits.view(np.int16)).view(torch.bfloat16).float().numpy()
    assert (scale > 0).all() and np.isfinite(scale).all() and np.array_equal(u, np.full_like(u, 4))  # z0 = 2**2


@pytest.mark.parametrize("bits,group", [(2, 64), (3, 128)])
def test_init_grid_symmetric_matches_the_numpy_floor(bits, group):
    w = torch.from_numpy(_skewed_weights(out=8, n=2 * group)).to(torch.bfloat16)
    scale, zp = init_grid(w, bits, group, symmetric=True)
    bf16_bits = w.view(torch.int16).numpy().view(np.uint16)
    u_np, scale_np, zp_np = floor.quantise_linear(bf16_bits, bits, group, symmetric=True)
    assert scale.dtype == torch.float32 and zp.dtype == torch.int64
    assert np.array_equal(scale.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16), scale_np)
    assert np.array_equal(zp.numpy(), zp_np) and (zp.numpy() == 2 ** (bits - 1)).all()
    q = QuantLinear(w, None, bits, group, scale, zp, symmetric=True)
    assert q.mode == "latent" and np.array_equal(q.current_codes().numpy(), u_np)
    assert isinstance(q.zero_point, torch.Tensor) and "zero_point" not in dict(q.named_parameters())
    assert "zero_point" in dict(q.named_buffers())


def _checkpoint_setup(tmp_path, spec, tied):
    d = make_hf_model_dir(tmp_path / "m", tied=tied, hidden=128)
    ms = read_modelspec(d)
    model = load_model(d, "cpu")
    quant = checkpoint.quantise_model(model, ms, spec)
    return d, ms, model, quant


def test_read_back_problem_rejects_a_drifted_symmetric_zero_point(tmp_path):
    spec = QuantSpec(2, 64, True, "bf16", "bfloat16", "bfloat16", False)
    d, ms, model, quant = _checkpoint_setup(tmp_path, spec, tied=False)
    path = tmp_path / "model.safetensors"
    checkpoint.export_model(path, model, ms, spec, quant)
    assert checkpoint.read_back_problem(path, model, ms, spec, quant) is None  # correct floor: z0 everywhere

    q = next(iter(quant.values()))
    with torch.no_grad():
        q.zero_point[0, 0] = q.zero_point[0, 0] + 1  # simulate block-AP's thaw() having trained it away from z0
    problem = checkpoint.read_back_problem(path, model, ms, spec, quant)
    assert problem is not None and "zero point" in problem and "symmetric" in problem


def test_load_exported_reconstructs_symmetric_zero_point_without_reading_a_tensor(tmp_path):
    spec = QuantSpec(3, 128, True, "bf16", "bfloat16", "bfloat16", False)
    d, ms, model, quant = _checkpoint_setup(tmp_path, spec, tied=True)
    path = tmp_path / "model.safetensors"
    checkpoint.export_model(path, model, ms, spec, quant)
    header = stio.read_header(path)
    lin = ms.linears[0]
    prefix = lin.name.removesuffix(".weight")
    assert f"{prefix}.weight_zero_point" not in header

    from src.core.data import Example
    from src.core.loss import example_losses
    examples = [Example((1, 2, 3, 4, 5, 6), (-100, -100, 0, 0, 0, 0))]
    before = example_losses(model, examples, "cpu", 4096)
    fresh = load_model(d, "cpu")
    reloaded = checkpoint.load_exported(path, fresh, ms, spec)
    assert torch.equal(reloaded[lin.name].zero_point, torch.full_like(reloaded[lin.name].zero_point, 4.0))
    assert torch.equal(example_losses(fresh, examples, "cpu", 4096), before)


def test_decode_mismatch_passes_a_correct_floor_and_catches_a_tampered_one(tmp_path):
    spec = QuantSpec(2, 64, True, "bf16", "bfloat16", "bfloat16", False)
    model_dir = make_model_dir(tmp_path / "m", tied=False, store_head=True)
    ms = read_modelspec(model_dir)
    path = tmp_path / "floor.safetensors"
    captured: dict = {}
    floor.write_floor(ms, spec, path, workers=1, captured=captured)
    assert floor.decode_mismatch(path, ms, spec, captured) is None

    lin = ms.linears[0]
    u, scale_bits, zp = captured[lin.name]
    tampered = dict(captured)
    tampered[lin.name] = (u, scale_bits, (zp.astype(np.int16) + 1).astype(np.uint8))  # as if a free zp leaked in
    reason = floor.decode_mismatch(path, ms, spec, tampered)
    assert reason is not None and lin.name.removesuffix(".weight") in reason


def _publication(tmp_path, monkeypatch, problem, state=None):
    now = {"t": 100.0}
    monkeypatch.setattr(route, "time", SimpleNamespace(monotonic=lambda: now["t"]))
    monkeypatch.setattr(checkpoint, "export_model", lambda *a, **k: None)
    monkeypatch.setattr(export, "self_check", lambda *a, **k: None)
    monkeypatch.setattr(checkpoint, "read_back_problem", lambda *a, **k: problem)
    monkeypatch.setattr(checkpoint, "output_config", lambda *a, **k: {})
    publisher = SimpleNamespace(best_score=lambda: None, publish_fixed=lambda *a, **k: None)
    task = SimpleNamespace(scratch_dir=tmp_path / "scratch", spec=None)
    state = state or FixedState(None, None, {}, float("inf"), "floor")
    lines = []
    ok = route.publish_if_better(task, None, publisher, state, 0.5, "t", lines.append)
    return ok, state, lines


def test_fixed_export_broken_marker_after_three_consecutive_check_failures(tmp_path, monkeypatch):
    state = FixedState(None, None, {}, float("inf"), "floor")
    for i in range(1, route.FIXED_EXPORT_BROKEN_STREAK):
        ok, state, lines = _publication(tmp_path, monkeypatch, "check broke", state)
        assert not ok and state.check_fail_streak == i
        assert not any("FIXED-EXPORT-BROKEN" in line for line in lines)
    ok, state, lines = _publication(tmp_path, monkeypatch, "check broke", state)
    assert not ok and state.check_fail_streak == route.FIXED_EXPORT_BROKEN_STREAK
    assert any("FIXED-EXPORT-BROKEN" in line for line in lines)


def test_fixed_export_broken_streak_resets_on_a_published_candidate(tmp_path, monkeypatch):
    state = FixedState(None, None, {}, float("inf"), "floor")
    _publication(tmp_path, monkeypatch, "check broke", state)
    _publication(tmp_path, monkeypatch, "check broke", state)
    assert state.check_fail_streak == 2
    ok, state, _ = _publication(tmp_path, monkeypatch, None, state)  # None: read_back_problem reports no problem
    assert ok and state.check_fail_streak == 0


def _attempt(tmp_path, monkeypatch, state, r, best=None, problem=None, export_error=None):
    """One publish_if_better call with the export, the checks and the publisher faked: `best` is the published score
    (None: nothing published), `problem` what the checks report, `export_error` an exception the export raises."""
    monkeypatch.setattr(route, "time", SimpleNamespace(monotonic=lambda: 100.0))

    def export_model(*a, **k):
        if export_error is not None:
            raise export_error

    monkeypatch.setattr(checkpoint, "export_model", export_model)
    monkeypatch.setattr(export, "self_check", lambda *a, **k: None)
    monkeypatch.setattr(checkpoint, "read_back_problem", lambda *a, **k: problem)
    monkeypatch.setattr(checkpoint, "output_config", lambda *a, **k: {})
    publisher = SimpleNamespace(best_score=lambda: best, publish_fixed=lambda *a, **k: None)
    task = SimpleNamespace(scratch_dir=tmp_path / "scratch", spec=None)
    lines = []
    ok = route.publish_if_better(task, None, publisher, state, r, "t", lines.append)
    return ok, lines


def test_not_better_and_not_finite_candidates_neither_reset_nor_extend_the_streak(tmp_path, monkeypatch):
    """Six check failures interleaved with three candidates that are not better than the published one: the marker
    is logged at the third check failure (a "not better" candidate in between used to reset the count, so it never
    appeared), and on every check failure after it."""
    state = FixedState(None, None, {}, float("inf"), "floor")
    marked = []
    for i in range(9):
        if i % 3 == 2:
            ok, lines = _attempt(tmp_path, monkeypatch, state, 0.50, best=0.45)
            assert not ok and any("is not better than the published" in line for line in lines)
        else:
            ok, lines = _attempt(tmp_path, monkeypatch, state, 0.40, best=0.45, problem="check broke")
            assert not ok and any("not published: check failed: check broke" in line for line in lines)
        marked.append(any(line.startswith("FIXED-EXPORT-BROKEN: ") for line in lines))
    assert state.check_fail_streak == 6
    assert marked == [False, False, False, True, True, False, True, True, False]
    ok, lines = _attempt(tmp_path, monkeypatch, state, float("nan"))
    assert not ok and state.check_fail_streak == 6 and not any("FIXED-EXPORT-BROKEN" in line for line in lines)


def test_export_exceptions_count_towards_the_marker(tmp_path, monkeypatch):
    state = FixedState(None, None, {}, float("inf"), "floor")
    for i in range(1, 4):
        ok, lines = _attempt(tmp_path, monkeypatch, state, 0.40, export_error=OSError("disk full (test)"))
        assert not ok and state.check_fail_streak == i
        assert "candidate t not published: export failed: OSError: disk full (test)" in lines
        assert any(line.startswith("FIXED-EXPORT-BROKEN: ") for line in lines) == (i == 3)
    marker = next(line for line in lines if line.startswith("FIXED-EXPORT-BROKEN: "))
    assert marker == ("FIXED-EXPORT-BROKEN: 3 export or check failures since the last publication, latest: "
                      "export failed: OSError: disk full (test)")
    ok, _ = _attempt(tmp_path, monkeypatch, state, 0.40, best=None, problem=None)
    assert ok and state.check_fail_streak == 0
