import numpy as np, pytest, torch
from src.core import blocks as B
from src.core.model import block_modules, linear_modules, load_model
from src.core.modelspec import read_modelspec
from src.freeform import stats
from tests.synth_hf import make_hf_model_dir

@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = make_hf_model_dir(tmp_path_factory.mktemp("m"), hidden=128, tied=False); ms = read_modelspec(d)
    model = load_model(d, "cpu", torch.float32)
    ids = torch.from_numpy(np.random.default_rng(0).integers(5, 30, (12, 24)))
    return ms, model, block_modules(model, ms), linear_modules(model, ms), ids

def layer0(linears): return {n: m for n, m in linears.items() if ".layers.0." in n}

def test_input_groups_follow_shared_inputs(setup):
    ms, model, blocks, linears, ids = setup
    calls = B.record_calls(model, blocks, ids[:1]); hidden = B.first_hidden(model, blocks, ids[:2])
    groups = stats.input_groups(blocks[0], layer0(linears), hidden, calls.kwargs[0])
    short = sorted(sorted(n.split(".")[-2] for n in g) for g in groups)
    assert short == [["down_proj"], ["gate_proj", "up_proj"], ["k_proj", "q_proj", "v_proj"], ["o_proj"]]
    assert all(g == sorted(g) for g in groups) and not any(m._forward_pre_hooks for m in linears.values())

def test_hessians_equal_the_second_moment_of_the_inputs(setup):
    ms, model, blocks, linears, ids = setup; mine = layer0(linears)
    calls = B.record_calls(model, blocks, ids[:1]); hidden = B.first_hidden(model, blocks, ids)
    groups = stats.input_groups(blocks[0], mine, hidden[:1], calls.kwargs[0])
    got = stats.accumulate_block(blocks[0], groups, mine, hidden, calls.kwargs[0], rows_per_call=5)
    seen = {}
    def grab(module, args): seen.setdefault("x", args[0].detach())
    hook = mine[next(n for n in mine if n.endswith("q_proj.weight"))].register_forward_pre_hook(grab)
    with torch.no_grad(): B.run_block(blocks[0], hidden, calls.kwargs[0])
    hook.remove(); x = seen["x"].reshape(-1, 128).double()
    key = next(k for k in got if k.endswith("k_proj.weight"))            # first name of the k, q, v group
    assert sorted(got) == sorted(g[0] for g in groups) and len(got) == 4
    assert got[key].dtype == torch.float32 and torch.allclose(got[key].double(), x.T @ x / len(x), rtol=1e-4, atol=1e-6)

def test_dead_columns_and_singular_hessians():
    torch.manual_seed(0); x = torch.randn(40, 64); x[:, 5] = 0; x[:, 9] *= 1e-4        # rank 40 < 64
    u, dead, diag = stats.prepare_hessian(x.T @ x / 40)
    assert dead[5] and dead[9] and int(dead.sum()) == 2 and torch.isfinite(u).all() and u.dtype == torch.float32
    assert torch.equal(u, torch.triu(u)) and (torch.diagonal(u) > 0).all()
    assert torch.allclose(diag, (x * x).mean(0), rtol=1e-4, atol=1e-12)
    assert float(u[5, 5]) == pytest.approx(1.0, rel=1e-3) and (u[5, 6:] == 0).all() and (u[:5, 5] == 0).all()
    with pytest.raises(ValueError):
        stats.prepare_hessian(torch.full((4, 4), float("nan")))

def test_fisher_matches_a_direct_computation(setup):
    ms, model, blocks, linears, ids = setup
    f = stats.collect_fisher(model, ms, ids, rows_per_call=4, generator=torch.Generator().manual_seed(1))
    assert f.tokens == 12 * 24 and set(f.rows) == set(linears)
    assert all(f.rows[n].shape == (m.out_features,) for n, m in linears.items())
    assert f.head_rows.shape == (ms.vocab,) and f.embed_rows.shape == (ms.vocab,)
    assert f.embed_cols.shape == (128,) and f.head_input.shape == (128, 128)
    seen = {}
    def grab(module, args): seen.setdefault("x", args[0].detach())
    hook = model.get_output_embeddings().register_forward_pre_hook(grab)
    with torch.no_grad(): p = torch.softmax(model(ids).logits.float(), -1)
    hook.remove(); x = seen["x"].reshape(-1, 128).double()
    assert torch.allclose(f.head_rows, (p * (1 - p)).mean((0, 1)), rtol=1e-3, atol=1e-7)
    assert torch.allclose(f.head_input.double(), x.T @ x / len(x), rtol=1e-4, atol=1e-6)
    used = ids.unique(); never = torch.ones(ms.vocab, dtype=torch.bool); never[used] = False
    assert (f.embed_rows[never] == 0).all() and (f.embed_rows[used] > 0).all()
    assert torch.allclose(f.embed_rows.sum() * 128, f.embed_cols.sum(), rtol=1e-4)
    assert all((v >= 0).all() and v.sum() > 0 for v in f.rows.values())
    assert all(q.grad is None and not q.requires_grad for q in model.parameters())
    assert not any(m._forward_hooks or m._backward_hooks or m._forward_pre_hooks for m in model.modules())
    again = stats.collect_fisher(model, ms, ids, rows_per_call=12, generator=torch.Generator().manual_seed(2))
    for name in linears:                                                 # other labels, same order of magnitude
        assert 0.5 < float(again.rows[name].sum() / f.rows[name].sum()) < 2.0
