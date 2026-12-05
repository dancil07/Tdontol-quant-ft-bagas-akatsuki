import math
import pytest, torch
from src.freeform import alloc
from src.freeform.stats import Fisher

def close(a, b, rtol=1e-5): return torch.allclose(a / b, torch.ones_like(a), rtol=rtol, atol=0)

def test_defaults_and_alternatives_follow_the_target_log():
    assert alloc.DEFAULT == alloc.Allocation(0.25, 0.03)
    assert alloc.alternatives() == (alloc.Allocation(0.15, 0.03), alloc.Allocation(0.35, 0.03),
                                    alloc.Allocation(0.25, 0.1), alloc.Allocation(0.25, 0.01))

def test_row_steps_equalise_the_weighted_distortion():
    s = torch.tensor([1e-6, 4e-6, 1.6e-5]); t = alloc.row_steps(2e-5, s, eps=0.0)
    assert close(s * t * t, torch.full((3,), 4e-10)) and close(t[0] / t[1], torch.tensor(2.0))
    assert close(alloc.smoothed(s, 0.0), s) and close(alloc.smoothed(s, 1.0), torch.full((3,), 7e-6))

def test_zero_sensitivity_rows_get_finite_steps():
    s = torch.tensor([0.0, 0.0, 3e-6, 3e-6]); t = alloc.row_steps(1e-5, s, eps=0.03)
    want = math.sqrt((0.97 * 3e-6 + 0.03 * 1.5e-6) / (0.03 * 1.5e-6))
    assert torch.isfinite(t).all() and t[0] == t[1] and float(t[0] / t[2]) == pytest.approx(want, rel=1e-4)
    with pytest.raises(ValueError):
        alloc.row_steps(1e-5, torch.zeros(4), 0.03)
    with pytest.raises(ValueError):
        alloc.row_steps(1e-5, torch.tensor([1e-6, float("nan")]), 0.03)

def test_col_steps_follow_the_log_formula():
    h = torch.tensor([1.0, 4.0, 16.0, 0.0]); dead = torch.tensor([False, False, False, True])
    a = alloc.col_steps(h, dead, 0.5)
    assert a[3] == 1.0 and close(a[:3], (h[:3] / 7.0) ** -0.5)
    assert torch.equal(alloc.col_steps(h, dead, 0.0), torch.ones(4))
    assert close(alloc.col_steps(h[:3], None, 0.25), (h[:3] / 7.0) ** -0.25)

def test_ceiling_limits_steps_relative_to_the_row_rms():
    w = torch.tensor([[0.1, -0.1, 0.1, -0.1], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]); a = torch.ones(4)
    t, hits = alloc.apply_ceiling(torch.tensor([1.0, 5.0, 2.0]), w, a, 3.0)
    assert torch.allclose(t, torch.tensor([0.3, 1.0, 2.0])) and hits == 1
    t2, _ = alloc.apply_ceiling(torch.tensor([1.0]), torch.tensor([[0.2, 0.2]]), torch.tensor([2.0, 2.0]), 3.0)
    assert torch.allclose(t2, torch.tensor([0.3]))                      # RMS of w / a = 0.1

def test_first_c_from_the_second_order_estimate():
    c = alloc.first_c(1_240_000_000, 0.9278, 0.005)
    assert c == pytest.approx(math.sqrt(24 * 0.005 * 0.9278 / 1.24e9)) and c * c * 1.24e9 / 24 / 0.9278 == pytest.approx(0.005)

def test_embedding_sensitivity_adds_the_head_role_for_a_tied_matrix():
    f = Fisher(rows={}, head_rows=torch.tensor([0.1, 0.2, 0.0]), head_input=torch.diag(torch.tensor([2.0, 4.0])),
               embed_rows=torch.tensor([1.0, 0.0, 0.0]), embed_cols=torch.tensor([3.0, 5.0]), tokens=10)
    s, c = alloc.embedding_sensitivity(f, tied=False)
    assert torch.equal(s, f.embed_rows) and torch.equal(c, f.embed_cols)
    s, c = alloc.embedding_sensitivity(f, tied=True)
    assert torch.allclose(s, torch.tensor([1.3, 0.6, 0.0])) and torch.allclose(c, torch.tensor([3.6, 6.2]))
