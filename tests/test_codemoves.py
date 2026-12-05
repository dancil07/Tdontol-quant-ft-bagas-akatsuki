import numpy as np, pytest, torch
from src.core import blocks as B
from src.core.model import block_modules
from src.fixed import blockap, codemoves
from src.fixed.quantizer import QuantLinear, init_grid
from tests import test_blockap as TB
from tests.test_quantizer import weights

def frozen(bits=2, group=64, seed=0):
    w = weights(seed=seed); scale, zp = init_grid(w, bits, group); q = QuantLinear(w, None, bits, group, scale, zp)
    q.freeze(None); return q

def test_k_and_cap_reproduce_the_target_log():
    assert codemoves.units_per_step(1376) == 18
    assert codemoves.cap_per_vstep(1376) == pytest.approx(8.31e-05, rel=3e-3)
    assert codemoves.units_per_step(10 ** 9) == 1

def test_a_steady_gradient_moves_codes_one_level_and_respects_the_cap():
    q = frozen(); mover = codemoves.CodeMover({"a": q}, None, projected_steps=160)       # k = round(6 x 4096 / 160) = 154
    codes0 = q.codes.clone(); g = torch.zeros(48, 256); g[:, :8] = 1.0                    # push the first 8 columns down
    for _ in range(16): mover.accumulate("a", g)
    assert int(mover.acc["a"][0, 0]) == -16 * 154 and int(mover.acc["a"][0, 100]) == 0
    moved = mover.v_step()
    assert moved == 8 and mover.cap_hits == 1 and mover.moved == 8 and mover.v_steps == 1     # floor(0.005 / 7 x 12288) = 8
    diff = q.codes.int() - codes0.int()
    assert int((diff != 0).sum()) == 8 and set(diff[diff != 0].tolist()) == {-1} and (diff[:, 8:] == 0).all()
    assert int((mover.acc["a"] == -16 * 154 + 4096).sum()) == 8 and q.codes.min() >= 0

def test_codes_at_the_edge_of_the_range_do_not_move():
    q = frozen(); mover = codemoves.CodeMover({"a": q}, None, projected_steps=16)        # k = 1536
    top = q.codes == 3; g = -torch.ones(48, 256)                                          # push everything up
    for _ in range(2): mover.accumulate("a", g)
    mover.v_step()
    assert (q.codes[top] == 3).all() and q.codes.max() == 3 and top.any()

def test_total_budget_stops_the_moves():
    q = frozen(); mover = codemoves.CodeMover({"a": q}, None, projected_steps=16); g = torch.ones(48, 256); total = 0
    for _ in range(50):
        mover.accumulate("a", g); mover.accumulate("a", g); total += mover.v_step()
    assert total == mover.moved == int(0.005 * 48 * 256) and mover.total_codes == 48 * 256

def test_v_steps_happen_every_sixteen_steps_inside_the_window():
    q = frozen(); mover = codemoves.CodeMover({"a": q}, None, projected_steps=1000); fired = []
    for step in range(1000):
        if mover.after_step(step, progress=step / 1000) is not None: fired.append(step)
    assert fired[0] == 165 and fired[-1] < 850 and len(fired) == 43 and all(b - a == 16 for a, b in zip(fired, fired[1:]))

def test_seed_is_the_rounding_residual_in_units():
    latent = torch.tensor([[0.26, -0.49, 1.0]]); ones = torch.ones(1, 3)
    out = codemoves.seed(latent, ones, ones, torch.tensor([[1, 1, 2]], dtype=torch.uint8))
    assert out.dtype == torch.int16 and out.tolist() == [[1065, -2007, 0]]
    edge = codemoves.seed(torch.tensor([[9.0]]), torch.ones(1, 1), torch.zeros(1, 1), torch.tensor([[3]], dtype=torch.uint8))
    assert edge.tolist() == [[2048]]                                                       # clamped at half a step
    seeded = codemoves.CodeMover({"a": frozen()}, {"a": torch.full((48, 256), 7, dtype=torch.int16)}, 100)
    assert int(seeded.acc["a"][3, 3]) == 7

def test_freeze_can_keep_the_rounding_residual():
    w = weights(); scale, zp = init_grid(w, 2, 64); q = QuantLinear(w, None, 2, 64, scale, zp)
    with torch.no_grad(): q.latent.add_(0.3 * q.grid()[0].repeat_interleave(64, 1))
    q.freeze(None, keep_residual=True)
    assert q.residual.dtype == torch.int16 and q.residual.shape == (48, 256) and int(q.residual.abs().max()) <= 2048
    plain = QuantLinear(w, None, 2, 64, scale, zp); plain.freeze(None); assert plain.residual is None

def test_wanted_follows_memory():
    assert codemoves.wanted(2_020_000_000, 9216 * 2304, 35 * 2 ** 30) is True        # accumulators 3.77 GiB within 8.75 GiB
    assert codemoves.wanted(6_500_000_000, 11008 * 4096, 30 * 2 ** 30) is False
    assert codemoves.wanted(10, 10, None) is True

def test_attached_mover_receives_weight_gradients_and_changes_the_forward():
    q = frozen(); mover = codemoves.CodeMover({"a": q}, None, projected_steps=16); mover.attach()
    x = torch.randn(4, 256); before = q(x).detach().clone(); kept = mover.codes()
    for _ in range(2): q(x).pow(2).sum().backward()
    assert mover.acc["a"].abs().sum() > 0
    assert mover.v_step() > 0 and not torch.equal(q(x).detach(), before)
    u, _, _ = q.export(); assert np.array_equal(u, q.codes.numpy())
    mover.load_codes(kept); assert torch.equal(q(x).detach(), before)
    mover.detach(); assert q.on_weight_grad is None

def test_thaw_and_a_plain_freeze_clear_the_residual():
    w = weights(); scale, zp = init_grid(w, 2, 64); q = QuantLinear(w, None, 2, 64, scale, zp)
    assert q.residual is None
    q.freeze(None, keep_residual=True); assert q.residual is not None
    q.thaw(w); assert q.residual is None
    q.freeze(None); assert q.residual is None

def test_kept_blocks_carry_an_int16_residual_and_the_default_keeps_none(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = TB.setup(tmp_path)
    res = blockap.train_block(sb[0], tb[0], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[0],
                              TB.plan(), torch.Generator().manual_seed(0), keep_residual=True)
    assert res.kept
    for m in blockap.block_quant(sb[0]):
        assert m.residual.dtype == torch.int16 and m.residual.device.type == "cpu"
        assert m.residual.shape == (m.out_features, m.in_features)
    res = blockap.train_block(sb[1], tb[1], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[1],
                              TB.plan(), torch.Generator().manual_seed(0))
    assert all(m.residual is None for m in blockap.block_quant(sb[1]))

def test_a_rolled_back_block_leaves_no_residual_to_seed_the_mover(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = TB.setup(tmp_path)
    codes = [m.codes.clone() for m in blockap.block_quant(sb[0])]
    res = blockap.train_block(sb[0], tb[0], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[0],
                              TB.plan(steps=30, lr_scale=1e5), torch.Generator().manual_seed(0), keep_residual=True)
    assert not res.kept
    assert all(m.residual is None for m in blockap.block_quant(sb[0]))
    assert all(torch.equal(m.codes, c) for m, c in zip(blockap.block_quant(sb[0]), codes))

def test_first_hidden_in_chunks_is_bit_identical_to_one_call(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = TB.setup(tmp_path, n_seq=10)
    ids = torch.from_numpy(np.random.default_rng(1).integers(5, 30, (10, 24)))
    with torch.no_grad(): whole = B.first_hidden(teacher, tb, ids).to(torch.bfloat16)
    parts = blockap.first_hidden_in_chunks(teacher, tb, ids, rows_per_call=3)
    assert parts.dtype == torch.bfloat16 and parts.shape == whole.shape and torch.equal(parts, whole)
