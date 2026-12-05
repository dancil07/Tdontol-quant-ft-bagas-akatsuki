import torch
from src.core.model import block_modules, linear_modules, load_model
from src.core.modelspec import read_modelspec
from tests.synth_hf import make_hf_model_dir

def test_load_and_introspect(tmp_path):
    for tied in (True, False):
        d = make_hf_model_dir(tmp_path / str(tied), tied=tied); ms = read_modelspec(d)
        assert ms.tied_head == tied and len(ms.linears) == 14 and ms.n_layers == 2
        model = load_model(d, "cpu")
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        assert next(model.parameters()).dtype == torch.bfloat16
        assert len(block_modules(model, ms)) == 2
        lin = linear_modules(model, ms)
        assert set(lin) == {l.name for l in ms.linears}
        assert all(tuple(lin[l.name].weight.shape) == (l.out_features, l.in_features) for l in ms.linears)
        out = model(torch.tensor([[1, 5, 6]])).logits
        assert out.shape == (1, 3, ms.vocab)
