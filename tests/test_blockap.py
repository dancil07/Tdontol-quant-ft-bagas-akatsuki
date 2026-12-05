# tests/test_blockap.py
import copy
import numpy as np, pytest, torch
from src.core import blocks as B
from src.core.contract import QuantSpec
from src.core.model import block_modules, load_model
from src.core.modelspec import read_modelspec
from src.fixed import blockap, checkpoint
from tests.synth_hf import make_hf_model_dir

W2 = QuantSpec(2, 64, False, "bf16", "bfloat16", "bfloat16", False)

def setup(tmp_path, n_seq=40, tokens=24):
    d = make_hf_model_dir(tmp_path / "m", hidden=128); ms = read_modelspec(d)
    teacher, student = load_model(d, "cpu"), load_model(d, "cpu")
    quant = checkpoint.quantise_model(student, ms, W2)
    ids = torch.from_numpy(np.random.default_rng(0).integers(5, 30, (n_seq, tokens)))
    tb, sb = block_modules(teacher, ms), block_modules(student, ms)
    calls = B.record_calls(teacher, tb, ids[:1])
    with torch.no_grad(): fp_in = B.first_hidden(teacher, tb, ids).to(torch.bfloat16)
    return ms, teacher, student, quant, tb, sb, calls, fp_in, fp_in.clone()

def plan(steps=200, lr_scale=1.0):
    return blockap.BlockPlan(steps, 4, 1e-4 * lr_scale, 2e-5 * lr_scale)

def test_capacity_and_budget():
    assert blockap.activation_capacity(40 * 2**30, 1024, 2304) == 4551      # log target, hidden 2304
    assert blockap.activation_capacity(40 * 2**30, 1024, 4096) == 2560      # log target, hidden 4096
    assert blockap.activation_budget(int(70.1 * 2**30)) == 40 * 2**30
    assert blockap.activation_budget(40 * 2**30) == int(0.6 * 40 * 2**30)
    assert blockap.activation_capacity(1000, 1024, 2304) == 0

def test_training_lowers_the_held_mse_and_freezes_the_block(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path)
    train_rows, held_rows = torch.arange(0, 36), torch.arange(36, 40)
    g = torch.Generator().manual_seed(0)
    res = blockap.train_block(sb[0], tb[0], fp_in, q_in, train_rows, held_rows, calls.kwargs[0], plan(), g)
    assert res.kept and res.steps == 200 and res.mse_after < 0.9 * res.mse_before and 0.0 <= res.flips < 0.5
    mods = blockap.block_quant(sb[0])
    assert len(mods) == 7 and all(m.mode == "frozen" for m in mods)
    assert all(p.dtype == torch.bfloat16 for n, p in sb[0].named_parameters() if not n.endswith("scale"))
    assert all(m.scale.dtype == torch.float32 for m in mods)
    assert res.mse_after == pytest.approx(blockap.held_mse(sb[0], tb[0], fp_in, q_in, held_rows, calls.kwargs[0]), rel=1e-6)
    assert all(m.mode == "frozen" for m in blockap.block_quant(sb[1]))        # other blocks are not touched

def test_advance_moves_both_paths(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path, n_seq=10)
    with torch.no_grad():
        want_fp = B.run_block(tb[0], fp_in, calls.kwargs[0]); want_q = B.run_block(sb[0], q_in, calls.kwargs[0])
    blockap.advance(sb[0], tb[0], fp_in, q_in, calls.kwargs[0], rows_per_call=3)
    assert fp_in.dtype == q_in.dtype == torch.bfloat16
    assert torch.allclose(fp_in.float(), want_fp.float(), rtol=2e-2, atol=2e-2) and torch.allclose(q_in.float(), want_q.float(), rtol=2e-2, atol=2e-2)
    assert not torch.equal(fp_in, q_in)

def test_a_diverging_block_is_rolled_back(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path)
    before = {n: p.detach().clone() for n, p in sb[0].named_parameters()}
    codes = [m.codes.clone() for m in blockap.block_quant(sb[0])]
    res = blockap.train_block(sb[0], tb[0], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[0],
                              plan(steps=30, lr_scale=1e5), torch.Generator().manual_seed(0))
    assert not res.kept and res.mse_after == res.mse_before
    assert all(torch.equal(m.codes, c) for m, c in zip(blockap.block_quant(sb[0]), codes))
    assert all(torch.equal(p, before[n]) for n, p in sb[0].named_parameters())

def test_stop_request_ends_training_early(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path)
    count = {"n": 0}
    def stop():
        count["n"] += 1; return count["n"] > 10
    res = blockap.train_block(sb[0], tb[0], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[0],
                              plan(steps=500), torch.Generator().manual_seed(0), should_stop=stop)
    assert res.steps == 10 and all(m.mode == "frozen" for m in blockap.block_quant(sb[0]))
