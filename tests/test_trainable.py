import numpy as np, pytest, torch
from src.core.contract import QuantSpec
from src.core.model import load_model
from src.core.modelspec import read_modelspec
from src.fixed import checkpoint, trainable
from tests.synth_hf import make_hf_model_dir

W2 = QuantSpec(2, 64, False, "bf16", "bfloat16", "bfloat16", False)
IDS = torch.from_numpy(np.random.default_rng(0).integers(5, 30, (3, 16)))

def setup(tmp_path, tied=True):
    d = make_hf_model_dir(tmp_path / "m", hidden=128, tied=tied); ms = read_modelspec(d)
    model = load_model(d, "cpu"); quant = checkpoint.quantise_model(model, ms, W2)
    return d, ms, model, quant

@pytest.mark.parametrize("tied", [True, False])
def test_trainable_set_matches_the_formula(tmp_path, tied):
    d, ms, model, quant = setup(tmp_path, tied)
    with torch.no_grad(): before = model(IDS).logits.clone()
    tr = trainable.make_trainable(model, ms, quant)
    scales = sum(q.scale.numel() for q in quant.values())
    one_d = sum(int(np.prod(t.shape)) for t in ms.tensors if len(t.shape) == 1)
    assert tr.n_params == scales + one_d + ms.vocab * ms.hidden * (1 if tied else 2)
    assert set(tr.groups) == {"scales", "embed", "head", "norms"} and (len(tr.groups["head"]) == 0) == tied
    assert len({id(p) for p in tr.parameters()}) == len(tr.parameters())
    assert all(p.requires_grad and p.dtype == torch.float32 for p in tr.parameters())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == tr.n_params
    with torch.no_grad(): assert torch.equal(model(IDS).logits, before)          # the master starts exactly at the BF16 value

def test_masters_take_small_updates_and_gradients_arrive(tmp_path):
    d, ms, model, quant = setup(tmp_path); tr = trainable.make_trainable(model, ms, quant)
    with torch.no_grad(): before = model(IDS).logits.clone()
    emb = tr.groups["embed"][0]; start = emb.detach().clone()
    with torch.no_grad(): emb.mul_(1.0001)                                        # far below half a BF16 step
    with torch.no_grad(): assert torch.equal(model(IDS).logits, before)          # the forward sees bf16(master)
    assert not torch.equal(emb.detach(), start)
    model(IDS).logits.float().pow(2).mean().backward()
    assert all(p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all() for p in tr.parameters())
    assert all(p.grad.abs().sum() > 0 for p in tr.groups["scales"] + tr.groups["norms"] + tr.groups["embed"])

def test_tied_matrix_stays_one_parameter_and_restore_gives_plain_bf16_back(tmp_path):
    d, ms, model, quant = setup(tmp_path, tied=True); tr = trainable.make_trainable(model, ms, quant)
    emb_mod, head_mod = model.get_input_embeddings(), model.get_output_embeddings()
    assert emb_mod.parametrizations.weight.original is head_mod.parametrizations.weight.original
    with torch.no_grad(): tr.groups["embed"][0].mul_(1.05); tr.groups["norms"][0].mul_(1.05)
    want_emb = emb_mod.weight.detach().clone()
    with torch.no_grad(): want_logits = model(IDS).logits.clone()
    tr.restore()
    assert not hasattr(emb_mod, "parametrizations") and emb_mod.weight is head_mod.weight
    assert emb_mod.weight.dtype == torch.bfloat16 and torch.equal(emb_mod.weight, want_emb)
    assert not any(p.requires_grad for p in model.parameters())
    assert all(p.dtype == torch.bfloat16 for n, p in model.named_parameters() if not n.endswith("scale"))
    with torch.no_grad(): assert torch.equal(model(IDS).logits, want_logits)

def test_snapshot_load_and_ema(tmp_path):
    d, ms, model, quant = setup(tmp_path); tr = trainable.make_trainable(model, ms, quant)
    snap = tr.snapshot(); ema = trainable.Ema(tr, decay=0.5)
    with torch.no_grad():
        for p in tr.parameters(): p.add_(1.0)
    ema.update()
    assert ema.updates == 1 and all(torch.allclose(e, s + 0.5) for e, s in zip(ema.values(), snap))
    tr.load(snap)
    assert all(torch.equal(p.detach(), s) for p, s in zip(tr.parameters(), snap))
    tr.load(ema.values())
    assert all(torch.allclose(p.detach(), s + 0.5) for p, s in zip(tr.parameters(), snap))
