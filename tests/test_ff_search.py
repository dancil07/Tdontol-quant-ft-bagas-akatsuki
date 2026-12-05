import math
import pytest
from src.freeform import search
from src.freeform.search import Trial

LOG = {   # a public tournament log: (alpha, r) per allocation, in order
    "default": [(3.371e-07, 1.00658), (8.103e-07, 1.02757), (9.86e-07, 1.03895)],
    "col_power 0.15": [(3.371e-07, 1.00664), (8.063e-07, 1.02827), (9.634e-07, 1.03828)],
    "col_power 0.35": [(3.371e-07, 1.00658), (8.103e-07, 1.02883), (9.545e-07, 1.04275), (9.089e-07, 1.03402)],
    "smooth 0.1": [(3.557e-07, 1.00439), (1.047e-06, 1.04118), (1.007e-06, 1.03949)],
    "smooth 0.01": [(3.315e-07, 1.00537), (8.817e-07, 1.03255), (9.583e-07, 1.03965)],
}

def test_search_reproduces_every_step_of_the_target_log():
    target = search.target_ratio(1.04, 0.003, 2500.0)
    assert target == pytest.approx(1.038)
    for name, points in LOG.items():
        for k in range(1, len(points)):
            assert search.next_c(points[:k], target) == pytest.approx(points[k][0], rel=2e-3), (name, k)
            assert search.wants_more(points[:k], 1.04, target) is True, (name, k)
        assert search.wants_more(points, 1.04, target) is False, name
        assert search.settled(points, 1.04, target) is True, name

def test_target_follows_the_margin_and_the_slope():
    assert search.target_ratio(1.04, 0.006, 2500.0) == pytest.approx(1.035)
    assert search.target_ratio(1.04, 0.003, 2500.0, slope=7.5) == pytest.approx(1.0385)

def test_search_recovers_from_a_bad_start():
    assert search.next_c([(1e-5, 1.5)], 1.038) == pytest.approx(1e-5 / 3.0)               # far above the target
    assert search.next_c([(1e-5, 1.0001)], 1.038) == pytest.approx(3e-5)                 # far below
    assert search.next_c([(1e-5, 0.999)], 1.038) == pytest.approx(3e-5)                  # r below 1
    assert search.next_c([(1e-5, math.inf)], 1.038) == pytest.approx(1e-5 / 3.0)
    assert search.next_c([(1e-5, math.nan)], 1.038) == pytest.approx(1e-5 / 3.0)
    assert search.next_c([(1e-5, 1.01), (2e-5, 1.005)], 1.038) == pytest.approx(2e-5 * math.sqrt(0.038 / 0.005))   # not monotone
    assert search.next_c([(1e-5, math.inf), (5e-6, 1.02)], 1.038) == pytest.approx(5e-6 * math.sqrt(0.038 / 0.02))

def test_wants_more():
    low = [(1e-5, 1.001)] * 3
    assert search.wants_more(low, 1.04, 1.038) is True and search.settled(low, 1.04, 1.038) is False
    assert search.wants_more(low * 2, 1.04, 1.038) is False                              # limit of six evaluations
    assert search.wants_more([(1e-5, math.inf)] * 3, 1.04, 1.038) is True
    assert search.settled([(1e-5, 1.05)] * 3, 1.04, 1.038) is False

def test_run_allocation_follows_the_rules():
    def response(c): r = 1 + 0.02 * (c / 1e-6) ** 1.7; return Trial(c, r, r + 0.003, 1.0 / c)
    seen = []
    def evaluate(c): seen.append(c); return response(c)
    trials = search.run_allocation(evaluate, 3e-7, 1.04, lambda ts: 1.038, lambda: True)
    assert len(trials) == 3 and seen[0] == 3e-7 and seen[1] == pytest.approx(9e-7)        # sqrt gives 3.84 times, clipped to 3
    assert trials[2].r == pytest.approx(1.038, abs=1e-4)                                  # exact power law for a power response
    assert len(search.run_allocation(evaluate, 3e-7, 1.04, lambda ts: 1.038, lambda: False)) == 1
    seen.clear(); first = response(5e-7)
    again = search.run_allocation(evaluate, 3e-7, 1.04, lambda ts: 1.038, lambda: True, first=first)
    assert again[0] is first and 5e-7 not in seen and len(again) == 3
