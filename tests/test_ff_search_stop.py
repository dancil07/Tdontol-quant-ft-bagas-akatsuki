# tests/test_ff_search_stop.py
# Replays the allocations of four public tournament logs.
# Rows are (alpha, r, se, S in bytes) copied from the `gptq alpha=` lines; allocations split at `alternative allocation`.
import math
from math import inf
import pytest
from src.core import constants
from src.core.loss import Ratio, priced
from src.freeform import search
from src.freeform.search import Trial

KNEE, CURVATURE = 1.04, 2500.0
TOP = KNEE + constants.SEARCH_DEFAULT_SLOPE / (2 * CURVATURE)
LOGS = {
    "c1f46a95": [
        [(3.371e-07, 1.00658, 0.00098, 599500000), (8.103e-07, 1.02757, 0.00195, 434300000), (9.86e-07, 1.03895, 0.00251, 404400000)],
        [(3.371e-07, 1.00664, 0.00112, 605700000), (8.063e-07, 1.02827, 0.00184, 441300000), (9.634e-07, 1.03828, 0.0029, 412300000)],
        [(3.371e-07, 1.00658, 0.001, 593300000), (8.103e-07, 1.02883, 0.00227, 428200000), (9.545e-07, 1.04275, 0.00282, 434600000), (9.089e-07, 1.03402, 0.00283, 408400000)],
        [(3.557e-07, 1.00439, 0.00109, 611800000), (1.047e-06, 1.04118, 0.00262, 418800000), (1.007e-06, 1.03949, 0.003, 414400000)],
        [(3.315e-07, 1.00537, 0.00123, 592200000), (8.817e-07, 1.03255, 0.00261, 417100000), (9.583e-07, 1.03965, 0.00226, 409900000)],
    ],
    "783a4147": [
        [(1.229e-07, 1.00289, 0.00061, 3214800000), (3.686e-07, 1.03037, 0.00209, 1986800000), (4.093e-07, 1.03906, 0.00235, 1899200000)],
        [(1.229e-07, 1.00352, 0.00057, 3263700000), (3.686e-07, 1.03104, 0.00194, 2031600000), (4.082e-07, 1.04039, 0.00235, 1981900000)],
        [(1.229e-07, 1.0026, 0.00061, 3169900000), (3.686e-07, 1.0332, 0.00212, 1946700000), (3.907e-07, 1.03734, 0.00223, 1887400000)],
        [(1.301e-07, 1.0031, 0.0006, 3234100000), (3.904e-07, 1.03058, 0.00199, 1993400000), (4.333e-07, 1.03518, 0.00246, 1884500000)],
        [(1.197e-07, 1.00339, 0.00064, 3207500000), (3.591e-07, 1.02639, 0.00195, 1987500000), (4.366e-07, 1.04653, 0.00287, 2245400000), (4.072e-07, 1.03974, 0.00242, 1894400000)],
    ],
    "86a54225": [
        [(2.122e-07, 1.0033, 0.00068, 1284200000), (6.365e-07, 1.02227, 0.00142, 799600000), (8.654e-07, 1.04671, 0.00186, 853100000), (7.944e-07, 1.04041, 0.00162, 729300000)],
        [(2.122e-07, 1.0029, 0.00037, 1316900000), (6.365e-07, 1.02232, 0.00154, 829200000), (8.476e-07, 1.0432, 0.00201, 784100000), (8.017e-07, 1.03856, 0.00191, 739100000)],
        [(2.122e-07, 1.00362, 0.00044, 1252100000), (6.365e-07, 1.02613, 0.00212, 770100000), (7.828e-07, 1.0412, 0.00215, 715900000), (7.545e-07, 1.03919, 0.00172, 708300000)],
        [(2.259e-07, 1.0025, 0.00031, 1332500000), (6.778e-07, 1.02253, 0.00106, 832100000), (8.802e-07, 1.0405, 0.00148, 746700000)],
        [(2.083e-07, 1.00453, 0.00065, 1237300000), (6.034e-07, 1.02609, 0.00169, 784000000), (7.582e-07, 1.04135, 0.0019, 736900000), (7.271e-07, 1.03763, 0.00187, 718000000)],
    ],
    "40e4151f": [
        [(1.199e-07, 0.53827, 0.01955, 3743500000), (3.598e-07, 0.55443, 0.01948, 2345900000), (1.079e-06, 1.84164, 0.06289, inf), (8.206e-07, 0.93454, 0.03579, 1420400000), (8.357e-07, 0.9451, 0.03792, 1401600000), (8.44e-07, 0.97074, 0.0377, 1529300000)],
        [(1.199e-07, 0.5381, 0.01953, 3842700000), (3.598e-07, 0.5561, 0.0192, 2437000000), (1.079e-06, 1.71169, 0.05997, inf), (8.338e-07, 0.8453, 0.03322, 1489300000)],
        [(1.199e-07, 0.53504, 0.01918, 3647600000), (3.598e-07, 0.56611, 0.01915, 2258500000), (9.16e-07, 1.32243, 0.04849, inf), (7.776e-07, 0.96771, 0.03768, 1428500000)],
        [(1.372e-07, 0.53342, 0.01952, 3712700000), (4.117e-07, 0.56552, 0.01896, 2299300000), (1.061e-06, 1.3997, 0.05213, inf), (8.812e-07, 0.86263, 0.03348, 1444900000)],
        [(1.176e-07, 0.53954, 0.01927, 3691000000), (3.528e-07, 0.57366, 0.01982, 2304700000), (8.887e-07, 1.17328, 0.04422, inf), (7.858e-07, 1.02875, 0.03868, inf)],
    ],
}

EXPECTED = {"c1f46a95": [3, 3, 4, 3, 3], "783a4147": [3, 3, 3, 3, 4], "86a54225": [4, 4, 4, 3, 4],
            "40e4151f": [6, 4, 4, 4, 4]}


def _trial(row, regime):
    c, r, se, score = row
    return Trial(c, r, priced(Ratio(r, se, 1), regime), score, se)


def _r_target(regime):
    z = constants.PRICE_Z_TEMPLATE if regime == "template" else constants.PRICE_Z_NORMAL

    def r_target(trials):
        finite = [t for t in trials if math.isfinite(t.r)]
        last = finite[-1] if finite else None
        return search.target_ratio_scaled(KNEE, CURVATURE, z, last.r if last else math.nan, last.se if last else math.nan)
    return r_target


@pytest.mark.parametrize("log_id", list(LOGS))
def test_replayed_allocations_stop_where_the_log_stopped(log_id):
    regime = "template" if log_id == "40e4151f" else "normal"
    got = []
    for k, rows in enumerate(LOGS[log_id]):
        calls = iter(rows)

        def evaluate(c, calls=calls, rows=rows):
            try:
                return _trial(next(calls), regime)
            except StopIteration:
                raise AssertionError(f"evaluated more often than the log's {len(rows)}")
        trials = search.run_allocation(evaluate, rows[0][0], KNEE, _r_target(regime), lambda: True,
                                       alternative=k > 0, top=TOP)
        got.append(len(trials))
    assert got == EXPECTED[log_id]


def test_the_template_default_allocation_that_stopped_early_on_the_gpu_machine():
    rows = [(1.553e-05, 0.93129, 0.00447, 656.5e6), (4.658e-05, 0.94962, 0.00560, 431.0e6),
            (9.866e-05, 1.03771, 0.00917, 564.1e6)]
    trials = [_trial(r, "template") for r in rows]
    r_target = _r_target("template")(trials)
    points = [(t.c, t.r) for t in trials]
    assert trials[-1].priced > TOP + constants.PRICE_MARGIN_MIN
    assert search.more_wanted(trials, TOP, r_target, cap=6) is True
    assert search.wants_more(points, KNEE, r_target) is False       # the old rule: r 1.0377 is under the knee


def test_more_wanted_edges():
    t = Trial(1e-6, 1.0, 1.003, 1.0, 0.001)
    assert search.more_wanted([t, t], TOP, 1.038, cap=6) is True
    assert search.more_wanted([t] * 6, TOP, 1.038, cap=6) is False
    assert search.more_wanted([t] * 4, TOP, 1.038, cap=4) is False
    nan = Trial(1e-6, math.nan, math.nan, math.inf, math.nan)
    assert search.more_wanted([t, t, nan], TOP, 1.038, cap=6) is True
    ok = Trial(1e-6, 1.038, 1.041, 1.0, 0.001)
    assert search.more_wanted([ok, ok, ok], TOP, 1.038, cap=6) is False
