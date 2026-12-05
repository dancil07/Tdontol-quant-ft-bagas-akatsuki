import pytest, torch
from src.freeform import alloc, blockap, route
from tests.test_ff_collect import free_c, invariant, ready
from tests.test_ff_blockap import data

def test_a_round_runs_the_gptq_loop_once_for_all_blocks(ready, data, monkeypatch):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms); calls = []
    real = route.quantise_groups
    def counting(state_, ms_, groups, *a, **k):
        calls.append(len(groups)); return real(state_, ms_, groups, *a, **k)
    monkeypatch.setattr(route, "quantise_groups", counting)
    rnd = blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=8, lr=1e-4, log=lambda l: None)
    block_groups = sum(1 for g in state.groups if g.layer < ms.n_layers)
    assert rnd is not None and calls[0] == block_groups and len(calls) <= 2       # one call for all blocks, plus the untied head when there is one
    invariant(state, ms, rnd.summary)

def test_prequantised_results_come_back_on_the_device_and_are_released(ready):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms)
    pre = blockap.prequantise(state, ms, c, alloc.DEFAULT)
    names = [n for g in state.groups if g.layer == 0 for n in g.names]
    got = pre.take(names, state.device)
    assert set(got) == set(names) and pre.hits >= 0
    for q in got.values():
        assert q.levels.dtype == torch.int32 and q.residual.dtype == torch.float32 and q.levels.device == state.device
        assert float(q.residual.abs().max()) <= 0.5 + 1e-3
    with pytest.raises(KeyError):
        pre.take(names, state.device)                                             # already taken
    direct = blockap.quantise_block(state, ms, 0, c, alloc.DEFAULT)
    same = sum(int((direct[n].levels != got[n].levels).sum()) for n in names)
    total = sum(got[n].levels.numel() for n in names)
    assert same <= 0.001 * total                                                   # the batch across layers may differ in serial rounding, no more
