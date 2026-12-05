import numpy as np, torch
from src.freeform import embed

TEXT = ["<s>", "hello", "world", "привет", "мир", "你好", "12", " ", None, "day"]
SPECIAL = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
SEEN = np.array([1, 1, 1, 0, 0, 0, 1, 1, 0, 0], dtype=bool)          # train uses tokens 0, 1, 2, 6, 7
CAL = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=bool)           # calibration adds token 4

def test_scripts():
    assert embed.scripts_of("hello") == frozenset({"LATIN"}) and embed.scripts_of("мир!") == frozenset({"CYRILLIC"})
    assert embed.scripts_of("12 ") == frozenset() and embed.scripts_of("aя") == frozenset({"LATIN", "CYRILLIC"})
    assert embed.scripts_of("你好") == frozenset({"CJK"}) and embed.train_scripts(TEXT, SEEN) == frozenset({"LATIN"})

def test_tied_matrix_policy():
    p = embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=True, new_type_rate=0.01)
    assert np.array_equal(np.flatnonzero(p.cap == np.float32(0.7)), [0, 1, 2, 4, 6, 7, 8])       # token 8 has no text: special
    assert np.array_equal(np.flatnonzero(~np.isnan(p.force)), [3, 5]) and (p.force[[3, 5]] == 6.0).all()
    assert np.isinf(p.cap[[3, 5, 9]]).all() and not p.zero.any()
    assert p.counts == {"held": 6, "held_cal": 1, "foreign": 2, "zeroed": 0}

def test_untied_matrix_policy_depends_on_the_new_type_rate():
    closed = embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=False, new_type_rate=0.0003)
    assert np.array_equal(np.flatnonzero(closed.zero), [3, 5, 9]) and np.isnan(closed.force).all()
    assert np.array_equal(np.flatnonzero(closed.cap == np.float32(0.7)), [0, 1, 2, 4, 6, 7, 8])
    assert closed.counts == {"held": 6, "held_cal": 1, "foreign": 0, "zeroed": 3}
    assert not embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=False, new_type_rate=0.004).zero.any()

def test_apply_policy():
    w = torch.arange(1, 11).float()[:, None].repeat(1, 4) * 0.1          # row RMS i = 0.1 x (i + 1)
    p = embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=True, new_type_rate=0.01)
    t = embed.apply_policy(torch.full((10,), 0.5), w, p)
    assert torch.allclose(t[[0, 1, 2, 4]], torch.tensor([0.07, 0.14, 0.21, 0.35])) and torch.allclose(t[[3, 5]], torch.tensor([2.4, 3.6]))
    assert t[7] == 0.5 and t[9] == 0.5                                   # cap 0.56 does not bind; token 9 has no rule
    z = embed.apply_policy(torch.full((10,), 0.5), w, embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=False, new_type_rate=0.0))
    assert torch.isinf(z[[3, 5, 9]]).all() and torch.isfinite(z[[0, 1, 2, 4, 6, 7, 8]]).all()

def test_tokens_without_text():
    p = embed.embedding_policy([None, None, "a"], np.zeros(3, bool), np.array([0, 0, 1], bool), np.zeros(3, bool), tied=True, new_type_rate=0.0)
    assert (p.cap == np.float32(0.7)).all() and np.isnan(p.force).all() and not p.zero.any()
