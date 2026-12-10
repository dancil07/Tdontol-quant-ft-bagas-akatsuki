# tests/test_ff_search_overflow.py
"""D1: search.next_c no longer raises OverflowError when the power of the exponent fit is too large for a float
(two points with almost the same r give a tiny exponent p and a huge 1/p); it returns what the clamp would give,
c1 * SEARCH_MAX_FACTOR. Every input on which the old rule returned a value gets exactly the same value."""
import math
import random

import pytest

from src.core import constants
from src.freeform import search


def _next_c_2183387(points, r_target, baseline=1.0):
    """search.next_c as it was at 2183387 (src/freeform/search.py:53-74), copied verbatim as the reference."""
    f = constants.SEARCH_MAX_FACTOR
    c1, r1 = points[-1]
    if not math.isfinite(r1):
        return c1 / f
    e1, e_target = r1 - baseline, r_target - baseline
    if e1 <= 0:
        return c1 * f
    if e_target <= 0:
        return c1 / f
    guess = c1 * math.sqrt(e_target / e1)
    partner = search._partner(points, baseline, e_target)
    if partner is not None:
        c0, r0 = partner
        e0 = r0 - baseline
        if (e1 - e0) * (c1 - c0) > 0:
            p = math.log(e1 / e0) / math.log(c1 / c0)
            guess = c1 * (e_target / e1) ** (1 / p)
    return min(max(guess, c1 / f), c1 * f)


def _random_case(rng: random.Random):
    n = rng.randint(1, 5)
    points = []
    for _ in range(n):
        c = 10 ** rng.uniform(-6.5, -3.0)
        kind = rng.random()
        if kind < 0.04:
            r = rng.choice([math.nan, math.inf])
        elif kind < 0.30 and points:                    # almost the r of an earlier point: tiny exponent, huge 1/p
            r = points[rng.randrange(len(points))][1] + rng.choice([1, -1]) * 10 ** rng.uniform(-9, -6)
        else:
            r = rng.uniform(0.99, 1.15)
        points.append((c, r))
    r_target = rng.uniform(0.995, 1.10)
    baseline = 1.0 if rng.random() < 0.7 else rng.uniform(0.98, 1.02)
    return points, r_target, baseline


def test_next_c_equals_the_old_rule_on_10000_seeded_inputs():
    rng = random.Random(20261210)
    f = constants.SEARCH_MAX_FACTOR
    same = overflowed = 0
    for _ in range(10_000):
        points, r_target, baseline = _random_case(rng)
        new = search.next_c(points, r_target, baseline)
        try:
            old = _next_c_2183387(points, r_target, baseline)
        except OverflowError:
            overflowed += 1
            assert new == points[-1][0] * f, (points, r_target, baseline, new)
            continue
        assert repr(new) == repr(old), (points, r_target, baseline, old, new)
        same += 1
    assert same + overflowed == 10_000 and same > 9_000 and overflowed > 0


def test_the_overflowing_case_returns_the_clamp():
    points, r_target = [(1.0e-5, 1.03), (1.1e-5, 1.0300001)], 1.04
    with pytest.raises(OverflowError):
        _next_c_2183387(points, r_target)
    c = search.next_c(points, r_target)
    assert c == 1.1e-5 * constants.SEARCH_MAX_FACTOR
    assert c == pytest.approx(3.3e-05, rel=1e-12)
