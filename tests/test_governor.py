import pytest, torch
from src.core.model import block_modules
from src.fixed import governor, trainable
from tests.test_trainable import IDS, setup

GIB = 2 ** 30

def test_margin_reproduces_the_target_log():
    assert governor.margin([136629.2531328321, 151144.91486291485, 146001.1323076923]) == pytest.approx(166259.40634920634, rel=1e-9)
    assert governor.margin([185614.6780141844, 184858.39453125, 185124.38580246916]) == pytest.approx(204176.14581560285, rel=1e-9)

def test_plan_layers():
    assert governor.plan_layers(8192, 48, 26, 162_000.0, 40 * GIB) == (0, 1)        # 26 layers x 1.33 GB fit
    assert governor.plan_layers(8192, 48, 26, 162_000.0, 20 * GIB) == (10, 1)       # 16 layers fit
    assert governor.plan_layers(8192, 48, 32, 199_000.0, 1 * GIB) == (31, 2)        # not even one layer fits whole: the batch is halved
    assert governor.plan_layers(4096, 1, 36, 202_000.0, GIB // 2) == (36, 1)        # one row cannot be split

def test_governor_learns_from_measurements_and_from_oom():
    g = governor.Governor(26, analytic=174_000.0, budget=lambda: 20 * GIB)
    assert g.plan(8192, 48) == governor.StepPlan(11, 1)                              # first estimate: 15 layers fit
    g.observe(8192, 15, 8192 * 16 * 148_000)
    assert g.bytes_per_token_layer == pytest.approx(1.1 * 148_000)
    g.observe(8192, 15, None); g.observe(8192, 15, 8192 * 16 * 140_000); g.observe(8192, 15, 8192 * 16 * 151_000)
    g.observe(8192, 15, 8192 * 16 * 999_000)                                         # the fourth: not used
    assert g.bytes_per_token_layer == pytest.approx(1.1 * 151_000)
    g.on_oom(); assert g.bytes_per_token_layer == pytest.approx(1.25 * 1.1 * 151_000)
    assert governor.Governor(26, 174_000.0, budget=lambda: None).plan(8192, 48) == governor.StepPlan(0, 1)
    assert governor.analytic_bytes_per_token_layer(2304, 9216) == 2 * (16 * 2304 + 6 * 9216)
    assert governor.ram_pressure(100, 91) and not governor.ram_pressure(100, 90) and not governor.ram_pressure(100, None)

def test_checkpointed_blocks_give_the_same_gradients(tmp_path):
    d, ms, model, quant = setup(tmp_path); tr = trainable.make_trainable(model, ms, quant); blocks = block_modules(model, ms)
    def grads(n):
        for p in tr.parameters(): p.grad = None
        with governor.Checkpointed(blocks) as ck:
            ck.choose(n); model(IDS, use_cache=False).logits.float().pow(2).mean().backward()
        return [p.grad.clone() for p in tr.parameters()]
    plain, some, every = grads(0), grads(1), grads(len(blocks))
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-7) for a, b in zip(plain, every))
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-7) for a, b in zip(plain, some))
    assert all("forward" not in vars(b) for b in blocks)                             # the wrappers are gone

def test_the_loss_memory_per_token_leaves_fewer_layers():
    plain = governor.plan_layers(8192, 48, 26, 162_000.0, 40 * GIB)
    with_loss = governor.plan_layers(8192, 48, 26, 162_000.0, 40 * GIB, fixed_bytes_per_token=4_096_000.0)
    assert plain == (0, 1) and with_loss[0] > plain[0] and with_loss[1] == 1
    assert governor.plan_layers(8192, 48, 26, 162_000.0, 40 * GIB, fixed_bytes_per_token=0.0) == plain
    # logits alone exceed the budget: the batch is split until they fit
    assert governor.plan_layers(8192, 48, 26, 162_000.0, 20 * GIB, fixed_bytes_per_token=4_096_000.0)[1] > 1

def test_governor_with_a_fixed_cost_measures_the_same_layers():
    fixed, tokens = 4_096_000.0, 8192
    a = governor.Governor(26, 174_000.0, lambda: 20 * GIB)
    b = governor.Governor(26, 174_000.0, lambda: 20 * GIB, fixed_bytes_per_token=fixed)
    a.observe(tokens, 15, tokens * 16 * 148_000)
    b.observe(tokens, 15, tokens * 16 * 148_000 + tokens * fixed)
    assert b.bytes_per_token_layer == pytest.approx(a.bytes_per_token_layer)
    assert b.plan(tokens, 48).checkpointed >= a.plan(tokens, 48).checkpointed
    b.observe(tokens, 15, 1)                                                      # a peak below the fixed part never goes under 1.0
    c = governor.Governor(26, 174_000.0, lambda: 20 * GIB, fixed_bytes_per_token=fixed); c.observe(tokens, 15, 1)
    assert c.bytes_per_token_layer == pytest.approx(1.1 * 1.0)

def test_checkpointing_and_cached_parametrizations_give_the_same_gradients(tmp_path):
    from torch.nn.utils import parametrize
    d, ms, model, quant = setup(tmp_path); tr = trainable.make_trainable(model, ms, quant); blocks = block_modules(model, ms)
    def grads(n):
        for p in tr.parameters(): p.grad = None
        with governor.Checkpointed(blocks) as ck, parametrize.cached():
            ck.choose(n); model(IDS, use_cache=False).logits.float().pow(2).mean().backward()
        return [p.grad.clone() for p in tr.parameters()]
    plain, every = grads(0), grads(len(blocks))
    for a, b in zip(plain, every):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7), float((a - b).abs().max())
    assert all("forward" not in vars(b) for b in blocks)
