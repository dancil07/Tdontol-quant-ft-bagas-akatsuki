import math
import pytest
from src.freeform import kdrounds

GPTQ = [(1.199e-07, 0.53827, 0.01955), (3.598e-07, 0.55443, 0.01948), (1.079e-06, 1.84164, 0.06289),
        (8.206e-07, 0.93454, 0.03579), (8.357e-07, 0.94510, 0.03792), (8.44e-07, 0.97074, 0.03770)]     # log 40e4151f, default allocation

def test_recovery_reproduces_the_logged_f():
    assert kdrounds.recovery(2.10662, 0.89980, 0.57624) == pytest.approx(0.789, abs=5e-4)
    assert kdrounds.recovery(2.49335, 0.94523, 0.57624) == pytest.approx(0.808, abs=5e-4)

def test_first_round_reproduces_the_logged_alpha():
    p, z_rho = kdrounds.excess_exponent(GPTQ, 0.53672, 2.0)
    assert p == pytest.approx(4.48, rel=5e-3) and z_rho == pytest.approx(2 * 0.06289 / 1.84164, rel=1e-6)
    c = kdrounds.first_kd_c(GPTQ, r_teacher=0.53672, teacher_price=0.57624, knee=1.04, z=2.0, f=0.7)
    assert c == pytest.approx(1.106e-06, rel=5e-3)
    assert kdrounds.target_price(0.57624, 1.04, 0.7) == pytest.approx(2.12211, rel=1e-5)

def test_second_round_is_close_to_the_logged_alpha():
    p, z_rho = kdrounds.excess_exponent(GPTQ, 0.53672, 2.0)
    f = kdrounds.blended(0.7, [kdrounds.recovery(2.10662, 0.89980, 0.57624)])
    assert f == pytest.approx(0.7445, abs=1e-3)
    c = kdrounds.next_kd_c(1.106e-06, 2.10662, p, 0.53672, 0.57624, 1.04, z_rho, f)
    assert c == pytest.approx(1.162e-06, rel=0.015)

def test_gptq_search_in_the_template_regime_follows_the_log():
    from src.freeform import search
    r0 = 0.53672; pts = [(c, r) for c, r, se in GPTQ]
    def target(i): return search.target_ratio_scaled(1.04, 2500.0, 2.0, GPTQ[i][1], GPTQ[i][2])
    assert target(2) == pytest.approx(0.974447, rel=1e-5) and search.target_ratio_scaled(1.04, 2500.0, 1.0, 1.03, 0.0025) == pytest.approx(1.038)
    assert search.target_ratio_scaled(1.04, 2500.0, 1.0, 1.04, 0.00333) == pytest.approx(1.03768, abs=2e-5)
    assert search.target_ratio_scaled(1.04, 2500.0, 2.0, math.nan, 0.01) == pytest.approx(1.038)
    assert search.next_c(pts[:1], target(0), baseline=r0) == pytest.approx(3.598e-07, rel=2e-3)        # factor limit 3
    assert search.next_c(pts[:2], target(1), baseline=r0) == pytest.approx(1.079e-06, rel=2e-3)        # factor limit 3
    assert search.next_c(pts[:3], target(2), baseline=r0) == pytest.approx(8.206e-07, rel=8e-3)
    assert search.next_c(pts[:4], target(3), baseline=r0) == pytest.approx(8.357e-07, rel=2e-3)
    assert search.next_c(pts[:5], target(4), baseline=r0) == pytest.approx(8.44e-07, rel=2e-3)          # exponent from the bracketing points, not the last two
    assert search.next_c([(1e-6, 0.4)], 0.97, baseline=0.5) == pytest.approx(3e-6)                      # below the teacher: up by the limit

def test_degenerate_recovery_values():
    assert kdrounds.recovery(1.0, 1.2, 1.0) == 0.0 and kdrounds.recovery(0.9, 0.8, 0.95) == 0.0
    assert kdrounds.blended(0.7, [math.nan, 5.0]) == pytest.approx(0.95) and kdrounds.blended(0.7, [-3.0]) == 0.0
    assert kdrounds.target_price(1.10, 1.04, 0.7) == 1.10                                         # the teacher is already above the knee
    c = kdrounds.first_kd_c(GPTQ, r_teacher=1.2, teacher_price=1.25, knee=1.04, z=2.0, f=0.7)
    assert c == pytest.approx(1.079e-06 / 3.0)
    assert kdrounds.excess_exponent(GPTQ[:1], 0.53672, 2.0)[0] == 2.0
