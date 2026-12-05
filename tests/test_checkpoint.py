# tests/test_checkpoint.py
import copy
import numpy as np, pytest, torch
from src.core import stio
from src.core.contract import QuantSpec
from src.core.data import Example
from src.core.loss import example_losses
from src.core.model import load_model
from src.core.modelspec import read_modelspec
from src.fixed import checkpoint, export
from tests.synth_hf import make_hf_model_dir

W2 = QuantSpec(2, 64, False, "bf16", "bfloat16", "bfloat16", False)
W3 = QuantSpec(3, 128, False, "bf16", "bfloat16", "bfloat16", False)

def examples(n=6):
    rng = np.random.default_rng(0)
    return [Example(tuple([1] + rng.integers(5, 30, 11).tolist()), tuple([-100] * 4 + [0] * 8)) for _ in range(n)]
EXAMPLES = [Example(e.input_ids, e.labels[:4] + e.input_ids[4:]) for e in examples()]

def setup(tmp_path, spec, tied):
    d = make_hf_model_dir(tmp_path / "m", tied=tied, hidden=128); ms = read_modelspec(d)
    model = load_model(d, "cpu"); quant = checkpoint.quantise_model(model, ms, spec)
    return d, ms, model, quant

@pytest.mark.parametrize("spec,tied", [(W2, True), (W2, False), (W3, True), (W3, False)])
def test_export_and_read_back(tmp_path, spec, tied):
    d, ms, model, quant = setup(tmp_path, spec, tied)
    assert set(quant) == {l.name for l in ms.linears} and all(q.mode == "frozen" for q in quant.values())
    path = tmp_path / "model.safetensors"; n = checkpoint.export_model(path, model, ms, spec, quant)
    assert n == path.stat().st_size and export.self_check(path, ms, spec) is None
    header = stio.read_header(path)
    assert {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()} == export.expected_fixed_tensors(ms, spec)
    assert ("lm_head.weight" in header) == (not tied)
    assert checkpoint.read_back_problem(path, model, ms, spec, quant) is None
    cfg = checkpoint.output_config(ms, spec)
    assert cfg["quantization_config"] == export.quantization_config(spec) and {k: v for k, v in cfg.items() if k != "quantization_config"} == ms.config

def test_exported_model_is_the_measured_model(tmp_path):
    d, ms, model, quant = setup(tmp_path, W2, True)
    with torch.no_grad():
        for q in quant.values(): q.scale.mul_(1.013)
        model.get_input_embeddings().weight.add_(0.001)
    before = example_losses(model, EXAMPLES, "cpu", 4096)
    path = tmp_path / "model.safetensors"; checkpoint.export_model(path, model, ms, W2, quant)
    fresh = load_model(d, "cpu"); checkpoint.load_exported(path, fresh, ms, W2)
    assert torch.equal(example_losses(fresh, EXAMPLES, "cpu", 4096), before)

def test_read_back_reports_a_changed_tensor(tmp_path):
    d, ms, model, quant = setup(tmp_path, W2, False)
    path = tmp_path / "model.safetensors"; checkpoint.export_model(path, model, ms, W2, quant)
    with torch.no_grad(): next(iter(quant.values())).scale.mul_(1.5)
    assert checkpoint.read_back_problem(path, model, ms, W2, quant) is not None

def test_export_refuses_latent_modules_and_non_finite_values(tmp_path):
    d, ms, model, quant = setup(tmp_path, W2, True)
    q = next(iter(quant.values())); original = q.quantised_weight().clone(); q.thaw(original)
    with pytest.raises(ValueError):
        checkpoint.export_model(tmp_path / "a.safetensors", model, ms, W2, quant)
    q.freeze(None)
    with torch.no_grad(): model.get_input_embeddings().weight[0, 0] = float("inf")
    with pytest.raises(ValueError):
        checkpoint.export_model(tmp_path / "b.safetensors", model, ms, W2, quant)
    assert not (tmp_path / "b.safetensors").exists()

def test_quantised_model_loss_is_close_to_the_floor_file(tmp_path):
    d, ms, model, quant = setup(tmp_path, W3, True)
    from src.fixed import floor
    floor_path = tmp_path / "floor.safetensors"; floor.write_floor(ms, W3, floor_path, 1)
    fresh = load_model(d, "cpu"); checkpoint.load_exported(floor_path, fresh, ms, W3)
    assert torch.equal(example_losses(fresh, EXAMPLES, "cpu", 4096), example_losses(model, EXAMPLES, "cpu", 4096))
