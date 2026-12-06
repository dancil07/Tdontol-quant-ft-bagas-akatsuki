import math
import pytest
from src.core import constants
from src.freeform import recovery

A = [(5.666e-06, 1.00086), (1.7e-05, 1.01630), (2.313e-05, 1.03565)]                       # run 783a4147
B = [(9.486e-06, 1.00193), (2.846e-05, 1.01641), (4.306e-05, 1.03911), (4.046e-05, 1.03468)]   # run c1f46a95

def test_fit_exponent_follows_the_two_runs():
    assert recovery.fit_exponent(A) == pytest.approx(2.541541, rel=1e-4)
    assert recovery.fit_exponent(B) == pytest.approx(2.107388, rel=1e-4)

def test_fit_exponent_gives_none_without_a_usable_fit():
    assert recovery.fit_exponent([(2e-05, 1.02)]) is None
    assert recovery.fit_exponent([(2e-05, 1.02), (2e-05, 1.03)]) is None            # the same c twice
    assert recovery.fit_exponent([(2e-05, 1.02), (2.05e-05, 1.03)]) is None         # range under 5 %
    assert recovery.fit_exponent([(1e-05, 1.02), (4e-05, 1.022)]) is None           # p far under 1.2
    assert recovery.fit_exponent([(1e-05, 1.001), (4e-05, 1.002)]) is None          # excess under the floor
    assert recovery.fit_exponent([(1e-05, 1.01), (4e-05, math.inf)]) is None

def test_recovery_and_pre_error():
    e_pre = recovery.pre_error(2.474e-05, 2.313e-05, 0.03565, 2.541541)
    assert recovery.recovery(0.0197, e_pre) == pytest.approx(0.534272, rel=1e-4)
    assert recovery.recovery(0.05, 0.04) == 0.0 and recovery.recovery(0.0, 0.04) == 0.9      # clamp both ends
    assert recovery.recovery(0.01, 0.0) == 0.0 and recovery.recovery(math.inf, 0.04) == 0.0

def test_blend():
    assert recovery.blend(0.30, [0.5], 0.5, 0.6) == pytest.approx(0.433333, rel=1e-4)
    assert recovery.blend(0.30, [0.335, 0.403], 0.5, 0.6) == pytest.approx(0.3552, rel=1e-4)
    assert recovery.blend(0.30, [0.9, 0.9], 0.5, 0.6) == pytest.approx(0.6)
    assert recovery.blend(0.30, [], 0.5, 0.6) == pytest.approx(0.30)

def test_aim_c_is_clamped():
    c, g = recovery.aim_c(4.046e-05, 0.03468, 0.0355, 0.60, 2.0, 1.075, 1.35)
    assert c == pytest.approx(4.046e-05 * 1.35) and g == pytest.approx(1.35)
    c, g = recovery.aim_c(2.313e-05, 0.03565, 0.0200, 0.0, 2.5, 1.075, 1.35)
    assert c == pytest.approx(2.313e-05 * 1.075) and g == pytest.approx(1.075)
    c, g = recovery.aim_c(2.313e-05, 0.03565, 0.0355, 0.30, 2.541541, 1.075, 1.35)
    assert g == pytest.approx(1.148755, rel=1e-4) and c == pytest.approx(2.657071e-05, rel=1e-4)

def test_constants_are_the_planned_ones():
    assert (constants.FF_AIM_F0, constants.FF_AIM_W0, constants.FF_AIM_F_MAX) == (0.30, 0.5, 0.6)
    assert (constants.FF_AIM_G_MIN, constants.FF_AIM_G_MAX, constants.FF_AIM_FIT_MIN_E) == (1.075, 1.35, 0.005)
    assert constants.FF_AIM_P_RANGE == (1.2, 4.0) and constants.FF_AIM_EVAL_GAP == 0.0045
