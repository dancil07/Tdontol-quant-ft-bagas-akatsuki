import pytest, torch
from src.core import blocks as B
from src.core.model import block_modules, load_model
from src.core.modelspec import read_modelspec
from tests.synth_hf import make_hf_model_dir

@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = make_hf_model_dir(tmp_path_factory.mktemp("m"), hidden=128, layers=3); ms = read_modelspec(d)
    model = load_model(d, "cpu", torch.float32)
    return model, block_modules(model, ms)

def last_block_output(model, blocks, ids):
    seen = {}
    hook = blocks[-1].register_forward_hook(lambda m, a, o: seen.setdefault("o", o[0] if isinstance(o, tuple) else o))
    with torch.no_grad(): model(ids)
    hook.remove(); return seen["o"]

def test_chained_blocks_reproduce_the_model(setup):
    model, blocks = setup; ids = torch.randint(5, 30, (3, 24))
    calls = B.record_calls(model, blocks, ids[:1])
    assert len(calls.kwargs) == 3
    with torch.no_grad():
        x = B.first_hidden(model, blocks, ids); assert x.shape == (3, 24, 128)
        for blk, kw in zip(blocks, calls.kwargs): x = B.run_block(blk, x, kw)
    assert torch.allclose(x, last_block_output(model, blocks, ids), atol=1e-5)

def test_first_hidden_stops_at_the_first_block(setup):
    model, blocks = setup; ran = []
    hook = blocks[1].register_forward_hook(lambda m, a, o: ran.append(1))
    B.first_hidden(model, blocks, torch.randint(5, 30, (2, 16))); hook.remove()
    assert ran == [] and not any(b._forward_pre_hooks for b in blocks)

def test_recorded_tensors_are_detached_and_batch_is_checked(setup):
    model, blocks = setup; calls = B.record_calls(model, blocks, torch.randint(5, 30, (1, 24)))
    def tensors(v):
        if isinstance(v, torch.Tensor): yield v
        elif isinstance(v, (tuple, list)):
            for i in v: yield from tensors(i)
    assert all(not t.requires_grad for kw in calls.kwargs for v in kw.values() for t in tensors(v))
    assert calls.tokens == 24
    assert "transformers" not in open("src/core/blocks.py").read()
    with pytest.raises(ValueError):
        B.record_calls(model, blocks, torch.randint(5, 30, (2, 24)))

def test_per_block_kwargs_are_kept_apart():
    class Block(torch.nn.Module):
        def forward(self, hidden, scale=None): return (hidden * scale,)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.layers = torch.nn.ModuleList([Block(), Block()])
        def forward(self, ids):
            h = ids.float().unsqueeze(-1)
            for i, layer in enumerate(self.layers): h = layer(h, scale=torch.tensor(float(i + 2)))[0]
            return h
    m = Model(); ids = torch.arange(6).reshape(1, 6); calls = B.record_calls(m, list(m.layers), ids)
    assert [float(kw["scale"]) for kw in calls.kwargs] == [2.0, 3.0]
    x = B.first_hidden(m, list(m.layers), ids)
    for blk, kw in zip(m.layers, calls.kwargs): x = B.run_block(blk, x, kw)
    assert torch.equal(x, m(ids))

def test_replay_error_is_small_for_the_real_model_and_large_when_state_matters(setup):
    model, blocks = setup; ids = torch.randint(5, 30, (3, 24))
    calls = B.record_calls(model, blocks, ids[:1])
    assert B.replay_error(model, blocks, calls, ids) < 1e-4 and isinstance(calls.dropped, list)
    with pytest.raises(ValueError):
        B.replay_error(model, blocks, calls, ids[:, :10])              # another sequence length than the recording
    class Counter:
        calls = 0
    class Block(torch.nn.Module):
        def forward(self, hidden, state=None, scale=None):
            if state is not None:
                state.calls += 1; hidden = hidden + state.calls
            return hidden * scale
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.layers = torch.nn.ModuleList([Block(), Block()]); self.state = Counter()
        def forward(self, ids):
            h = ids.float().unsqueeze(-1)
            for layer in self.layers: h = layer(h, state=self.state, scale=torch.tensor(2.0))
            return h
    m = Model(); ids2 = torch.arange(1, 7).reshape(1, 6); calls2 = B.record_calls(m, list(m.layers), ids2)
    assert calls2.dropped == ["state"] and all(set(kw) == {"scale"} for kw in calls2.kwargs)
    assert B.replay_error(m, list(m.layers), calls2, ids2) > 0.1
