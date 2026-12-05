import numpy as np, pytest, torch
from src.core import constants
from src.core.activations import activation_budget, activation_capacity
from src.core.model import block_modules
from src.freeform import alloc, blockap, measure, route
from src.freeform.codec import container
from tests.test_ff_collect import free_c, invariant, ready           # module fixture: task, ms, prepared, state, first, lines

def test_budget_helpers_moved_to_core():
    from src.fixed import blockap as fixed_blockap
    assert activation_capacity(40 * 2 ** 30, 1024, 2304) == 4551 and fixed_blockap.activation_capacity is activation_capacity
    assert activation_budget(int(70.1 * 2 ** 30)) == 40 * 2 ** 30

@pytest.fixture(scope="module")
def data(ready):
    task, ms, prepared, state, first, lines = ready
    d = blockap.prepare_rounds(state, ms, prepared, seq_tokens=64)
    assert d is not None and len(d.held_rows) >= 1 and len(d.train_rows) >= 8
    assert set(d.train_rows.tolist()).isdisjoint(d.held_rows.tolist())
    return d

def test_a_round_keeps_the_invariant_and_never_raises_a_held_mse(ready, data):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms); out = []
    rnd = blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=60, lr=1e-4, log=out.append)
    assert rnd is not None and rnd.c == c and len(rnd.results) == ms.n_layers
    assert all(r.mse_after <= r.mse_before and r.steps == 60 for r in rnd.results)
    assert set(rnd.summary.coded) == set(first.coded)
    invariant(state, ms, rnd.summary)                                    # student weights = decoder reconstruction
    assert sum("ff block-ap layer" in l for l in out) == ms.n_layers and any("ff block-ap total" in l for l in out)
    plain = route.quantise_model(state, ms, c, alloc.DEFAULT)
    changed = sum(int((rnd.summary.coded[n].levels != plain.coded[n].levels).sum()) for n in plain.coded if n != ms.embed_name)
    assert changed > 0 or not any(r.kept for r in rnd.results)             # an accepted block really changes levels

def test_a_block_that_does_not_improve_keeps_the_gptq_levels(ready, data):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms)
    rnd = blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=20, lr=1e3, log=lambda l: None)   # a learning rate that wrecks
    assert rnd is not None and not any(r.kept for r in rnd.results)
    assert all(r.mse_after == r.mse_before for r in rnd.results)
    invariant(state, ms, rnd.summary)

def test_a_round_cut_by_the_clock_returns_nothing(ready, data):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms); calls = {"n": 0}
    def stop():
        calls["n"] += 1; return calls["n"] > 30
    teacher = {n: p.detach().clone() for n, p in state.teacher.named_parameters()}
    assert blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=60, lr=1e-4, log=lambda l: None, should_stop=stop) is None
    blocks = block_modules(state.student, ms)
    for i, b in enumerate(blocks):                                          # the student is back at the teacher weights in every block
        for n, p in b.named_parameters():
            assert torch.equal(p, teacher[f"model.layers.{i}.{n}"]), (i, n)

def test_layer_seconds_sets_the_steps_from_the_measured_step_time(ready, data):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms)
    rnd = blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=10 ** 6, lr=1e-4, log=lambda l: None, layer_seconds=0.5)
    assert rnd is not None and all(0 < r.steps < 10 ** 6 and r.seconds < 5.0 for r in rnd.results)

def test_lr_probe_picks_from_the_grid_and_restores_the_block(ready, data):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms)
    before = {n: p.detach().clone() for n, p in block_modules(state.student, ms)[0].named_parameters()}
    lr, step_seconds = blockap.find_lr(state, ms, data, c, alloc.DEFAULT, torch.Generator().manual_seed(0))
    assert lr in constants.FF_BLOCKAP_LR_GRID and step_seconds > 0
    assert all(torch.equal(p, before[n]) for n, p in block_modules(state.student, ms)[0].named_parameters())

def test_layer_seconds_covers_everything_a_block_does(ready, data):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms)
    rnd = blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=10 ** 6, lr=1e-4, log=lambda l: None, layer_seconds=0.5)
    assert rnd is not None and all(0 < r.steps < 10 ** 6 and r.seconds < 2.0 for r in rnd.results)
    assert rnd.seconds <= ms.n_layers * 0.5 + 3.0
