# tests/test_fixed_symmetric_training.py
"""K1b: the training stages of the fixed track never train or move the zero point of a symmetric format (it is the
fixed 2**(bits-1) the validator decodes with), so a trained candidate, not only the floor, is published for a
symmetric format and passes the read-back guard. The asymmetric zero point is trained exactly as before: same
optimiser groups, same order."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.core import blocks as B
from src.core import constants
from src.core.blocktrain import advance
from src.core.clock import Clock
from src.core.contract import QuantSpec
from src.core.data import Example
from src.core.model import block_modules, load_model
from src.core.modelspec import read_modelspec
from src.core.publish import Publisher, verify_output
from src.fixed import blockap, checkpoint, export, route
from src.fixed.quantizer import QuantLinear, init_grid
from src.fixed.route import FixedState
from src.fixed.trainable import make_trainable
from tests.synth_hf import make_hf_model_dir

SYMMETRIC = [(2, 64), (3, 128)]


def _spec(bits, group, symmetric):
    return QuantSpec(bits, group, symmetric, "bf16", "bfloat16", "bfloat16", False)


def _setup(tmp_path, spec, tied=True, n_seq=40, tokens=24):
    d = make_hf_model_dir(tmp_path / "m", hidden=128, tied=tied)
    ms = read_modelspec(d)
    teacher, student = load_model(d, "cpu"), load_model(d, "cpu")
    quant = checkpoint.quantise_model(student, ms, spec)
    ids = torch.from_numpy(np.random.default_rng(0).integers(5, 30, (n_seq, tokens)))
    tb, sb = block_modules(teacher, ms), block_modules(student, ms)
    calls = B.record_calls(teacher, tb, ids[:1])
    with torch.no_grad():
        fp_in = B.first_hidden(teacher, tb, ids).to(torch.bfloat16)
    return d, ms, teacher, student, quant, tb, sb, calls, fp_in, fp_in.clone()


def _record_adamw(monkeypatch):
    """Every AdamW built while the test runs, as the list of its parameter groups' parameter lists."""
    seen = []
    real = torch.optim.AdamW

    def recording(groups, **kwargs):
        seen.append([list(g["params"]) for g in groups])
        return real(groups, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", recording)
    return seen


@pytest.mark.parametrize("symmetric", [True, False])
def test_thaw_makes_only_an_asymmetric_zero_point_trainable(tmp_path, symmetric):
    d = make_hf_model_dir(tmp_path / "m", hidden=128)
    ms = read_modelspec(d)
    quant = checkpoint.quantise_model(load_model(d, "cpu"), ms, _spec(2, 64, symmetric))
    q = next(iter(quant.values()))
    zp_frozen = q.zero_point.clone()
    q.thaw(torch.zeros(q.out_features, q.in_features))
    names = {n for n, _ in q.named_parameters()}
    if symmetric:
        assert "zero_point" not in names and not isinstance(q.zero_point, torch.nn.Parameter)
        assert q.zero_point.dtype == torch.float32 and bool((q.zero_point == 2.0).all())
    else:
        assert "zero_point" in names and isinstance(q.zero_point, torch.nn.Parameter)
    assert torch.equal(q.zero_point.detach().to(torch.uint8), zp_frozen)
    q.freeze(None)
    assert q.zero_point.dtype == torch.uint8 and torch.equal(q.zero_point, zp_frozen)


@pytest.mark.parametrize("bits,group", SYMMETRIC)
def test_blockap_never_hands_a_symmetric_zero_point_to_the_optimiser(tmp_path, monkeypatch, bits, group):
    spec = _spec(bits, group, True)
    _, ms, _, student, quant, tb, sb, calls, fp_in, q_in = _setup(tmp_path, spec)
    seen = _record_adamw(monkeypatch)
    floor_codes = {n: q.codes.clone() for n, q in quant.items()}
    plan = blockap.BlockPlan(200, 4, 1e-4, 2e-5)
    res = blockap.train_block(sb[0], tb[0], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[0],
                              plan, torch.Generator().manual_seed(0))
    mods = blockap.block_quant(sb[0])
    assert len(seen) == 1
    quant_group = seen[0][0]
    assert len(quant_group) == len(mods) and all(p is m.scale for p, m in zip(quant_group, mods))
    assert res.kept and res.steps == 200 and res.mse_after < res.mse_before
    z0 = 2 ** (bits - 1)
    for q in quant.values():
        assert q.mode == "frozen" and q.zero_point.dtype == torch.uint8 and bool((q.zero_point == z0).all())
    moved = [n for n, q in quant.items() if not torch.equal(q.codes, floor_codes[n])]
    assert moved, "block-AP changed no code: the candidate would be the floor again"
    path = tmp_path / "candidate.safetensors"
    checkpoint.export_model(path, student, ms, spec, quant)
    assert export.self_check(path, ms, spec) is None
    assert checkpoint.read_back_problem(path, student, ms, spec, quant) is None


@pytest.mark.parametrize("bits,group", [(2, 64), (3, 128), (2, 32)])
def test_blockap_still_trains_an_asymmetric_zero_point(tmp_path, monkeypatch, bits, group):
    spec = _spec(bits, group, False)
    _, ms, _, student, quant, tb, sb, calls, fp_in, q_in = _setup(tmp_path, spec)
    seen = _record_adamw(monkeypatch)
    blockap.train_block(sb[0], tb[0], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[0],
                        blockap.BlockPlan(20, 4, 1e-4, 2e-5), torch.Generator().manual_seed(0))
    mods = blockap.block_quant(sb[0])
    quant_group = seen[0][0]
    assert len(quant_group) == 2 * len(mods)
    assert all(p is m.scale for p, m in zip(quant_group[0::2], mods))      # (scale, zero point) per module, in order
    assert all(isinstance(p, torch.nn.Parameter) and p.shape == m.scale.shape for p, m in zip(quant_group[1::2], mods))


class _Stage:
    """The smallest stand-ins run_blockap reads (as tests/test_blockap_stage.Stage), for any spec."""

    def __init__(self, tmp_path, spec, tied=True):
        self.spec = spec
        self.d, self.ms, teacher, student, quant, *_ = _setup(tmp_path, spec, tied=tied)
        rng = np.random.default_rng(1)
        train = [Example(tuple(rng.integers(5, 30, 40).tolist()), (-100,) * 40) for _ in range(100)]
        self.prepared = SimpleNamespace(model=teacher, train=train, device=torch.device("cpu"))
        self.state = FixedState(teacher, student, quant, float("inf"), "floor")
        self.task = SimpleNamespace(spec=spec, track="fixed", scratch_dir=tmp_path / "scratch",
                                    output_dir=tmp_path / "out", task_id="t1")
        self.clock = Clock(1.0, started_at=0.0, now=lambda: 0.0)
        self.lines: list[str] = []


@pytest.mark.parametrize("bits,group", SYMMETRIC)
@pytest.mark.parametrize("tied", [True, False])
def test_a_trained_symmetric_candidate_is_published_after_blockap(tmp_path, monkeypatch, bits, group, tied):
    monkeypatch.setattr(constants, "BLOCKAP_MAX_STEPS", 100)
    monkeypatch.setattr(constants, "BLOCKAP_LR_PROBE_STEPS", 10)
    s = _Stage(tmp_path, _spec(bits, group, True), tied=tied)
    floor_codes = {n: q.codes.clone() for n, q in s.state.quant.items()}
    publisher = Publisher(s.task.output_dir, s.task.scratch_dir, "t1", "fixed", None)
    assert route.publish_if_better(s.task, s.ms, publisher, s.state, 2.0, "floor-measured", s.lines.append)
    report = blockap.run_blockap(s.task, s.ms, s.state, s.prepared, s.clock, s.lines.append, seq_tokens=24)
    assert report is not None and any(r.kept for r in report.results)
    assert any(not torch.equal(q.codes, floor_codes[n]) for n, q in s.state.quant.items())
    z0 = 2 ** (bits - 1)
    assert all(bool((q.zero_point == z0).all()) for q in s.state.quant.values())
    assert route.publish_if_better(s.task, s.ms, publisher, s.state, 1.5, "blockap", s.lines.append)
    assert "published blockap: r 1.5000" in s.lines
    assert not any("not published" in line or "FIXED-EXPORT-BROKEN" in line for line in s.lines)
    assert verify_output(s.task.output_dir, "t1", "fixed", None) is None


@pytest.mark.parametrize("bits,group,symmetric", [(2, 64, True), (3, 128, True), (2, 64, False)])
def test_the_end_to_end_stage_trains_scales_never_zero_points(tmp_path, bits, group, symmetric):
    spec = _spec(bits, group, symmetric)
    d = make_hf_model_dir(tmp_path / "m", hidden=128)
    ms = read_modelspec(d)
    model = load_model(d, "cpu")
    quant = checkpoint.quantise_model(model, ms, spec)
    zp = {n: q.zero_point.clone() for n, q in quant.items()}
    codes = {n: q.codes.clone() for n, q in quant.items()}
    scales = {n: q.scale.detach().clone() for n, q in quant.items()}
    trainable = make_trainable(model, ms, quant)
    try:
        params = trainable.parameters()
        ids = {id(p) for p in params}
        assert not any(id(q.zero_point) in ids for q in quant.values())
        assert all(not isinstance(q.zero_point, torch.nn.Parameter) for q in quant.values())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
        x = torch.from_numpy(np.random.default_rng(3).integers(5, 30, (4, 16)))
        for _ in range(3):
            loss = model(x, use_cache=False).logits.float().pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert all(not q.zero_point.requires_grad and q.zero_point.grad is None for q in quant.values())
            opt.step()
    finally:
        trainable.restore()
    assert all(torch.equal(q.zero_point, zp[n]) for n, q in quant.items())
    assert all(torch.equal(q.codes, codes[n]) for n, q in quant.items())
    assert any(not torch.equal(q.scale.detach(), scales[n]) for n, q in quant.items())
    if symmetric:
        assert all(bool((q.zero_point == 2 ** (bits - 1)).all()) for q in quant.values())


@pytest.mark.parametrize("bits,group", SYMMETRIC)
def test_the_symmetric_zero_point_stays_z0_and_takes_no_gradient_while_blockap_trains(tmp_path, monkeypatch, bits, group):
    """At the end of every block-AP training (the moment freeze() turns the latent weight back into codes), the zero
    point of a symmetric module is still a float32 buffer exactly equal to 2**(bits-1), takes no gradient and has
    none: no step of the training could have moved it, rounded or not."""
    _, ms, _, _, quant, tb, sb, calls, fp_in, q_in = _setup(tmp_path, _spec(bits, group, True))
    seen = []
    real_freeze = QuantLinear.freeze

    def freeze(self, reference=None, keep_residual=False):
        if self.mode == "latent":
            zp = self.zero_point
            seen.append((isinstance(zp, torch.nn.Parameter), zp.requires_grad, zp.grad is None, zp.dtype,
                         bool((zp == 2 ** (bits - 1)).all())))
        return real_freeze(self, reference, keep_residual)

    monkeypatch.setattr(QuantLinear, "freeze", freeze)
    for i in range(len(sb)):
        blockap.train_block(sb[i], tb[i], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[i],
                            blockap.BlockPlan(60, 4, 1e-2, 1e-3), torch.Generator().manual_seed(0))
        if i + 1 < len(sb):
            advance(sb[i], tb[i], fp_in, q_in, calls.kwargs[i], rows_per_call=16)
    assert len(seen) == len(quant)
    assert all(s == (False, False, True, torch.float32, True) for s in seen), seen
    assert all(q.zero_point.dtype == torch.uint8 and bool((q.zero_point == 2 ** (bits - 1)).all()) for q in quant.values())


@pytest.mark.parametrize("bits,group", SYMMETRIC)
def test_the_code_mover_moves_codes_never_the_symmetric_zero_point(bits, group):
    """The code mover of the end-to-end stage moves codes one level at a time in frozen mode; the zero point of a
    symmetric module stays the uint8 buffer 2**(bits-1) throughout."""
    from src.fixed import codemoves
    from tests.test_quantizer import weights

    w = weights(inp=2 * group)
    scale, zp = init_grid(w, bits, group, symmetric=True)
    q = QuantLinear(w, None, bits, group, scale, zp, symmetric=True)
    q.freeze(None)
    zp0 = q.zero_point.clone()
    mover = codemoves.CodeMover({"a": q}, None, projected_steps=16)
    mover.attach()
    codes0 = q.codes.clone()
    x = torch.randn(4, 2 * group)
    for _ in range(2):
        q(x).pow(2).sum().backward()
    assert mover.v_step() > 0 and not torch.equal(q.codes, codes0)
    mover.detach()
    assert not isinstance(q.zero_point, torch.nn.Parameter) and q.zero_point.grad is None
    assert torch.equal(q.zero_point, zp0) and bool((q.zero_point == 2 ** (bits - 1)).all())
