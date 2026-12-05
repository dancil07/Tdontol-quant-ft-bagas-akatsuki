import numpy as np, pytest, torch
from src.core.data import Example
from src.core.model import load_model
from src.core.teacher import TopKCache
from src.fixed import e2e
from tests.test_trainable import setup

def test_token_batches_cover_every_row_once_within_the_budget():
    lengths = [5, 9, 30, 30, 7, 100, 12, 64, 3, 8]
    batches = e2e.token_batches(lengths, 64, torch.Generator().manual_seed(0))
    assert sorted(i for b in batches for i in b) == list(range(10)) and [5] in batches     # the 100-token row is alone
    assert all(max(lengths[i] for i in b) * len(b) <= 64 or len(b) == 1 for b in batches)
    assert e2e.token_batches([], 64, torch.Generator().manual_seed(0)) == []

def test_collate_marks_the_positions_whose_next_token_is_labelled():
    exs = [Example((1, 5, 6, 7), (-100, -100, 6, 7)), Example((1, 8), (-100, 8))]
    ids, mask, labelled = e2e.collate(exs, "cpu")
    assert ids.tolist() == [[1, 5, 6, 7], [1, 8, 0, 0]] and mask.tolist() == [[True] * 4, [True, True, False, False]]
    assert labelled.tolist() == [[False, True, True, False], [True, False, False, False]]

def test_step_losses_match_a_direct_computation():
    torch.manual_seed(0); V = 40
    exs = [Example(tuple(range(1, 9)), (-100,) * 4 + tuple(range(5, 9))), Example((1, 2, 3), (-100, 2, 3))]
    ids, mask, labelled = e2e.collate(exs, "cpu"); s = torch.randn(2, 8, V); t = torch.randn(2, 8, V)
    cache = TopKCache(64, 10 ** 9)
    for i, e in enumerate(exs): assert cache.put(i, t[i, :len(e.input_ids)])
    src = e2e.TeacherSource(None, cache, "cpu"); parts = src.parts([0, 1], ids, mask)
    assert src.reused == 1 and src.forwards == 0
    logp_s, logp_t = torch.log_softmax(s, -1), torch.log_softmax(t, -1)
    kl = (logp_t.exp() * (logp_t - logp_s)).sum(-1)                              # k = 64 >= V: the full KL
    kd, ce = e2e.step_losses(s, parts, ids, mask, labelled, every_position=False)
    assert float(kd) == pytest.approx(float(kl[labelled].mean()), rel=2e-2, abs=2e-3)       # the cache stores float16
    want_ce = -logp_s[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)[labelled[:, :-1]].mean()
    assert float(ce) == pytest.approx(float(want_ce), rel=1e-5)
    valid = mask.clone(); valid[:, -1] = False; valid[:, :-1] &= mask[:, 1:]
    kd_all, _ = e2e.step_losses(s, parts, ids, mask, labelled, every_position=True)
    assert float(kd_all) == pytest.approx(float(kl[valid].mean()), rel=2e-2, abs=2e-3)
    assert e2e.kd_all_positions(2_610_000_000) and not e2e.kd_all_positions(6_700_000_000)

def test_teacher_source_fills_and_reuses_the_cache(tmp_path):
    d, ms, model, quant = setup(tmp_path); teacher = load_model(d, "cpu"); rng = np.random.default_rng(0)
    exs = [Example(tuple(int(v) for v in rng.integers(5, 30, n)), (-100,) * n) for n in (6, 9, 4)]
    ids, mask, _ = e2e.collate(exs, "cpu"); cache = TopKCache(64, 10 ** 9)
    src = e2e.TeacherSource(teacher, cache, "cpu")
    a = src.parts([0, 1, 2], ids, mask); b = src.parts([0, 1, 2], ids, mask)
    assert src.forwards == 1 and src.reused == 1 and torch.equal(a[1][mask], b[1][mask])
    assert torch.allclose(a[0][mask].float(), b[0][mask].float(), atol=2e-2)
    live = e2e.TeacherSource(teacher, None, "cpu"); live.parts([0, 1, 2], ids, mask); live.parts([0, 1, 2], ids, mask)
    assert live.forwards == 2 and live.reused == 0
    tight = e2e.TeacherSource(teacher, TopKCache(64, 10), "cpu"); tight.parts([0, 1, 2], ids, mask); tight.parts([0, 1, 2], ids, mask)
    assert tight.forwards == 2
    src.drop_cache(); src.parts([0, 1, 2], ids, mask); assert src.forwards == 2
