# tests/test_teacher.py
import torch
from src.core.teacher import TopKCache, kd_loss

def test_full_k_equals_exact_kl():
    torch.manual_seed(0); t, s = torch.randn(7, 50) * 2, torch.randn(7, 50)
    cache = TopKCache(50, 10**9); assert cache.put(3, t)
    top_logp, top_idx, rest = cache.get(3)
    exact = (torch.softmax(t, -1) * (torch.log_softmax(t, -1) - torch.log_softmax(s, -1))).sum(-1)
    assert top_logp.shape == (7, 50) and top_idx.dtype == torch.int64 and torch.allclose(kd_loss(s, top_logp, top_idx, rest), exact, atol=1e-2)

def test_top_k_with_a_rest_bucket_is_a_lower_bound_and_zero_for_equal_models():
    torch.manual_seed(1); t, s = torch.randn(5, 400) * 3, torch.randn(5, 400)
    cache = TopKCache(64, 10**9); cache.put(0, t); parts = cache.get(0)
    exact = (torch.softmax(t, -1) * (torch.log_softmax(t, -1) - torch.log_softmax(s, -1))).sum(-1)
    approx = kd_loss(s, *parts)
    assert (approx <= exact + 1e-2).all() and (approx > 0).all()
    assert torch.allclose(kd_loss(t, *parts), torch.zeros(5), atol=1e-2)      # log-probabilities are stored as float16
    s.requires_grad_(True); kd_loss(s, *parts).sum().backward(); assert torch.isfinite(s.grad).all()

def test_budget_is_respected():
    cache = TopKCache(64, budget_bytes=64 * 6 * 10 + 2 * 10)       # exactly one entry of 10 positions
    assert cache.put(0, torch.randn(10, 300)) and cache.bytes_used() == 64 * 6 * 10 + 2 * 10
    assert not cache.put(1, torch.randn(10, 300)) and cache.get(1) is None and cache.get(0) is not None
    cache.drop(); assert cache.bytes_used() == 0 and cache.get(0) is None
