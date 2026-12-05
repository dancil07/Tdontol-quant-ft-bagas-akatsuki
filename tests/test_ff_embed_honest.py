import numpy as np
from src.freeform import embed

TEXT = ["<s>", "hello", "world", "привет", "мир", "你好", "12", " ", None, "day"]
SPECIAL = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
SEEN = np.array([1, 1, 1, 0, 0, 0, 1, 1, 0, 0], dtype=bool)          # train uses tokens 0, 1, 2, 6, 7
CAL = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=bool)           # calibration adds token 4

# second fixture: the calibration-only token 9 is Latin text, so it is never foreign
CAL_LATIN = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=bool)


def test_tied_calibration_only_types_are_read_as_never_seen():
    p = embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=True, new_type_rate=0.01, calibration_protects=False)
    assert np.array_equal(np.flatnonzero(p.cap == np.float32(0.7)), [0, 1, 2, 6, 7, 8])
    assert np.array_equal(np.flatnonzero(~np.isnan(p.force)), [3, 4, 5]) and (p.force[[3, 4, 5]] == 6.0).all()
    assert np.isinf(p.cap[[3, 4, 5, 9]]).all() and not p.zero.any()
    assert p.counts == {"held": 6, "held_cal": 1, "foreign": 3, "zeroed": 0}


def test_untied_calibration_only_types_are_zeroed_like_the_others():
    p = embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=False, new_type_rate=0.0003, calibration_protects=False)
    assert np.array_equal(np.flatnonzero(p.zero), [3, 4, 5, 9]) and np.isnan(p.force).all()
    assert np.array_equal(np.flatnonzero(p.cap == np.float32(0.7)), [0, 1, 2, 6, 7, 8])
    assert p.counts["held_cal"] == 1 and p.counts["zeroed"] == 4


def test_a_latin_calibration_only_token_is_free():
    p = embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL_LATIN, tied=True, new_type_rate=0.01, calibration_protects=False)
    assert np.isinf(p.cap[9]) and np.isnan(p.force[9]) and not p.zero[9]
    assert p.counts["held_cal"] == 1 and p.counts["foreign"] == 3         # tokens 3, 4, 5


def test_the_default_still_protects():
    a = embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=True, new_type_rate=0.01)
    b = embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=True, new_type_rate=0.01, calibration_protects=True)
    assert np.array_equal(a.cap, b.cap) and a.counts == b.counts == {"held": 6, "held_cal": 1, "foreign": 2, "zeroed": 0}
