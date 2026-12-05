import math
import numpy as np, pytest, torch
from src.core import loss
from src.core.contract import QuantTarget
from src.core.data import Example
from src.core.model import load_model
from tests.synth_hf import make_hf_model_dir

TARGET = QuantTarget("org/m", 0.9278, "A100", 1.04, 1.08, 2500.0, 0.9649, 1.0020)

@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return load_model(make_hf_model_dir(tmp_path_factory.mktemp("m"), dtype=torch.float32), "cpu", torch.float32)

def examples(n, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        length = int(rng.integers(3, 40)); ids = [1] + rng.integers(5, 30, length - 1).tolist()
        cut = int(rng.integers(1, length))
        out.append(Example(tuple(ids), tuple([-100] * cut + ids[cut:])))
    return out

def brute(model, ex):
    logp = torch.log_softmax(model(torch.tensor([ex.input_ids])).logits[0].float(), -1)
    return [-logp[t - 1, ex.input_ids[t]].item() for t in range(1, len(ex.labels)) if ex.labels[t] != -100]

def test_batched_losses_equal_one_by_one(model):
    exs = examples(24)
    per_pos = loss.position_losses(model, exs, "cpu", token_budget=64)
    per_ex = loss.example_losses(model, exs, "cpu", token_budget=64)
    assert per_ex.dtype == torch.float64 and per_ex.shape == (24,)
    for ex, pos, mean in zip(exs, per_pos, per_ex):
        want = brute(model, ex)
        assert np.allclose(pos, want, rtol=1e-4, atol=1e-5) and mean.item() == pytest.approx(sum(want) / len(want), rel=1e-4)
    assert torch.allclose(loss.example_losses(model, exs, "cpu", token_budget=10_000), per_ex, rtol=1e-4)

def test_position_zero_is_never_scored(model):
    only_first, with_first = Example((5, 6, 7), (5, -100, -100)), Example((5, 6, 7), (5, 6, -100))
    out = loss.example_losses(model, [only_first, with_first], "cpu", 64)
    assert math.isnan(out[0].item()) and out[1].item() == pytest.approx(brute(model, with_first)[0], rel=1e-4)
    assert len(loss.position_losses(model, [only_first, with_first], "cpu", 64)[1]) == 1

def test_bf16_model_runs(tmp_path):
    m = load_model(make_hf_model_dir(tmp_path), "cpu")
    out = loss.example_losses(m, examples(4), "cpu", 64)
    assert torch.isfinite(out).all()

def test_ratio_and_standard_error():
    ref = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64); stu = ref * 1.1
    r = loss.ratio(stu, ref)
    assert r.r == pytest.approx(1.1) and r.se == pytest.approx(0.0, abs=1e-12) and r.n == 4
    stu = torch.tensor([1.2, 2.0, 3.3, 4.1], dtype=torch.float64); r = loss.ratio(stu, ref)
    d = (stu - r.r * ref).numpy()
    assert r.r == pytest.approx(10.6 / 10.0) and r.se == pytest.approx(d.std(ddof=1) / (2.0 * 2.5))

def test_ratio_ignores_rows_without_a_reference():
    ref = torch.tensor([1.0, float("nan"), 3.0] * 34)[:100].double(); stu = torch.where(torch.isnan(ref), torch.tensor(9.0).double(), ref * 1.05)
    r = loss.ratio(stu, ref)
    assert r.n == int(torch.isfinite(ref).sum()) and r.r == pytest.approx(1.05) and math.isfinite(r.se)

def test_a_non_finite_student_loss_prices_the_candidate_out():
    ref = torch.tensor([1.0, 2.0, 3.0]).double(); stu = torch.tensor([1.0, float("inf"), 3.0]).double()
    r = loss.ratio(stu, ref)
    assert math.isinf(r.r) and math.isinf(loss.priced(r, "normal")) and math.isinf(loss.effective_bytes(10, loss.priced(r, "normal"), TARGET))
    assert math.isinf(loss.ratio(torch.tensor([float("nan"), 2.0, 3.0]).double(), ref).r)

def test_pricing_matches_the_target_log_line():
    p = loss.priced(loss.Ratio(1.03895, 0.00251, 250), "normal")
    assert p == pytest.approx(1.04195) and loss.effective_bytes(400_500_000, p, TARGET) == pytest.approx(404.4e6, abs=0.2e6)
    assert loss.priced(loss.Ratio(1.0, 0.004, 250), "normal") == pytest.approx(1.004)
    assert loss.priced(loss.Ratio(1.0, 0.004, 250), "template") == pytest.approx(1.008)
    assert loss.priced(loss.Ratio(1.0, 0.001, 250), "template") == pytest.approx(1.003)
    assert loss.effective_bytes(1000, 1.03, TARGET) == 1000.0 and math.isinf(loss.effective_bytes(1000, 1.0801, TARGET))
    with pytest.raises(ValueError):
        loss.priced(loss.Ratio(1.0, 0.0, 2), "other")
