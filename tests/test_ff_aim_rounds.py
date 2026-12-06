import math
import pytest
from src.core import constants
from src.freeform import recovery, rounds

A = [(5.666e-06, 1.00086), (1.7e-05, 1.01630), (2.313e-05, 1.03565)]                       # run 783a4147
B = [(9.486e-06, 1.00193), (2.846e-05, 1.01641), (4.306e-05, 1.03911), (4.046e-05, 1.03468)]   # run c1f46a95

def landing(aim, c, f):
    return 1 + (1 - f) * recovery.pre_error(c, aim.c_s, aim.e_s, aim.p)

def test_aim_from():
    aim = rounds.aim_from(A, 2.313e-05, 1.03565)
    assert aim.p == pytest.approx(2.541541, rel=1e-4) and aim.c_s == 2.313e-05 and aim.e_s == pytest.approx(0.03565) and aim.measured == []
    assert rounds.aim_from(A[:1], 2.313e-05, 1.03565) is None                            # no fit
    assert rounds.aim_from(A, 2.313e-05, 1.003) is None                                  # the winner's excess is too small
    assert rounds.aim_from(A, 2.313e-05, float("inf")) is None

def test_aim_target():
    assert rounds.aim_target(1.0376, 1.04) == pytest.approx(min(1.0376, 1.04 - 0.0045) - 1)
    assert rounds.aim_target(1.038, 1.0395) == pytest.approx(0.0350, abs=1e-9)

def test_sequence_of_run_783a4147():
    aim = rounds.aim_from(A, 2.313e-05, 1.03565); e_t = 0.0355
    c1, g1, f1 = rounds.aimed_c(aim, e_t)
    assert (f1, g1, c1) == (pytest.approx(0.30), pytest.approx(1.148755, rel=1e-4), pytest.approx(2.657071e-05, rel=1e-4))
    pts = [(c1, landing(aim, c1, 0.5))]
    assert rounds.observe(aim, c1, pts[-1][1]) == pytest.approx(0.5)
    c2, g2, f2 = rounds.next_aimed_c(aim, e_t, pts)
    assert (f2, g2, c2) == (pytest.approx(0.433333, rel=1e-4), pytest.approx(1.248348, rel=1e-4), pytest.approx(2.887429e-05, rel=1e-4))
    pts.append((c2, landing(aim, c2, 0.5))); rounds.observe(aim, c2, pts[-1][1])
    c3, g3, f3 = rounds.next_aimed_c(aim, e_t, pts)
    assert f3 == pytest.approx(0.46) and c3 == pytest.approx(2.942714e-05, rel=1e-4) and c3 / c2 - 1 == pytest.approx(0.019, abs=1e-3)
    pts.append((c3, landing(aim, c3, 0.5))); rounds.observe(aim, c3, pts[-1][1])
    assert rounds.aimed_c(aim, e_t)[0] == pytest.approx(2.967586e-05, rel=1e-4)
    assert rounds.next_aimed_c(aim, e_t, pts) is None                                    # 0.85 % from round 3

def test_sequence_of_run_c1f46a95():
    aim = rounds.aim_from(B, 4.046e-05, 1.03468); e_t = 0.0355; f_true = 0.35
    assert aim.p == pytest.approx(2.107388, rel=1e-4)
    c, g, f = rounds.aimed_c(aim, e_t); assert c == pytest.approx(4.845584e-05, rel=1e-4)
    pts = []
    want = [4.845584e-05, 4.959078e-05]
    for w in want:
        assert c == pytest.approx(w, rel=1e-4)
        pts.append((c, landing(aim, c, f_true))); rounds.observe(aim, c, pts[-1][1])
        nxt = rounds.next_aimed_c(aim, e_t, pts)
        if len(pts) < len(want): c = nxt[0]
    assert rounds.aimed_c(aim, e_t)[0] == pytest.approx(4.982785e-05, rel=1e-4)
    assert rounds.next_aimed_c(aim, e_t, pts) is None                                    # 0.48 % from round 2

def test_a_round_that_lands_above_the_target_forces_a_lower_proposal():
    aim = rounds.aim_from(A, 2.313e-05, 1.03565); e_t = 0.0355
    c1 = rounds.aimed_c(aim, e_t)[0]
    r = landing(aim, c1, 0.15)
    assert rounds.observe(aim, c1, r) == pytest.approx(0.15)
    assert r - 1 > e_t
    nxt = rounds.next_aimed_c(aim, e_t, [(c1, r)])
    assert nxt is None or nxt[0] < c1                                                     # never a higher c after a miss above
    aim2 = rounds.aim_from(A, 2.313e-05, 1.03565)
    # the same state with a proposal that would be higher than the round's c: the rounds are done
    assert rounds.next_aimed_c(aim2, e_t, [(rounds.aimed_c(aim2, e_t)[0] * 0.9, 1 + 2 * e_t)]) is None

def test_observe_clamps_the_recovery():
    aim = rounds.aim_from(A, 2.313e-05, 1.03565)
    assert rounds.observe(aim, 2.5e-05, 1.5) == 0.0 and aim.measured == [0.0]


def test_the_reason_of_a_missing_aim_is_named():
    assert "fewer than 2 points" in rounds.aim_or_reason(A[:1], 2.313e-05, 1.03565)[1]
    assert "c range" in rounds.aim_or_reason([(2e-05, 1.02), (2.05e-05, 1.03)], 2.05e-05, 1.03)[1]
    assert "outside [1.2, 4]" in rounds.aim_or_reason([(1e-05, 1.02), (4e-05, 1.022)], 4e-05, 1.022)[1]
    assert "r_s - 1" in rounds.aim_or_reason(A, 2.313e-05, 1.003)[1]
    aim, why = rounds.aim_or_reason(A, 2.313e-05, 1.03565)
    assert aim is not None and why == ""

def test_a_target_that_is_not_positive_gives_a_reason_not_an_exception():
    aim = rounds.aim_from(A, 2.313e-05, 1.03565)
    assert rounds.aim_off_reason(aim, -0.009) is not None and rounds.aim_off_reason(aim, 0.0) is not None
    assert rounds.aim_off_reason(aim, float("nan")) is not None and rounds.aim_off_reason(aim, 0.0355) is None
    with pytest.raises(ValueError):
        recovery.aim_c(2.313e-05, 0.03565, -0.009, 0.3, 2.5, 1.075, 1.35)


# ---- follow-up rounds (RESCOPE-2, section 4)

AIM_B = lambda: rounds.aim_from(B, 4.046e-05, 1.03468)
E_T = 0.0355

def lands(aim, c, f):
    return (c, 1 + (1 - f) * recovery.pre_error(c, aim.c_s, aim.e_s, aim.p))

def follow(points, aim=None):
    aim = aim or AIM_B()
    return rounds.follow_up_c(aim, E_T, points)

def check(res, c, step, f_use):
    got, why = res
    assert got is not None, why
    assert got[0] == pytest.approx(c, rel=1e-4) and got[1] == pytest.approx(step, rel=1e-4) and got[2] == pytest.approx(f_use, rel=1e-4)
    return got

def test_t1_f035():
    a = AIM_B(); check(follow([lands(a, 4.845584e-05, .35), lands(a, 4.959078e-05, .35)], a), 5.019015e-05, 1.012086, .35)

def test_t2_f05():
    a = AIM_B()
    check(follow([lands(a, 4.845584e-05, .5), lands(a, 5.356648e-05, .5), lands(a, 5.462100e-05, .5)], a), 5.684431e-05, 1.040704, .5)

def test_t3_f06_climbs_by_the_follow_max_then_by_the_aim():
    a = AIM_B(); pts = [lands(a, 4.845584e-05, .6), lands(a, 5.462100e-05, .6)]
    check(follow(pts, a), 5.735205e-05, 1.05, .6)
    pts.append(lands(a, 5.735205e-05, .6)); check(follow(pts, a), 6.021965e-05, 1.05, .6)
    pts.append(lands(a, 6.021965e-05, .6)); check(follow(pts, a), 6.319356e-05, 1.049384, .6)

def test_t4_the_last_f_when_it_is_lower_than_the_mean():
    a = AIM_B(); check(follow([lands(a, 4.845584e-05, .6), lands(a, 5.4621e-05, .5)], a), 5.684431e-05, 1.040704, .5)

def test_t5_the_mean_when_it_is_lower_than_the_last():
    a = AIM_B(); check(follow([lands(a, 4.845584e-05, .35), lands(a, 4.959078e-05, .45)], a), 5.207032e-05, 1.05, .40)

def test_t6_an_infinite_landing_is_not_in_the_mean():
    a = AIM_B()
    check(follow([(6.0e-05, math.inf), lands(a, 4.845584e-05, .35), lands(a, 4.959078e-05, .35)], a), 5.019015e-05, 1.012086, .35)

def test_t7_the_aim_reaches_a_c_that_landed_over_the_target():
    a = AIM_B(); got, why = follow([lands(a, 4.845584e-05, .6), (4.990952e-05, 1.0356)], a)
    assert got is None and "did not land at or under the target" in why

def test_t8_a_landing_over_the_target_lowers_f_use():
    a = AIM_B(); check(follow([lands(a, 4.845584e-05, .5), (5.0e-05, 1.037)], a), 4.902767e-05, 1.011801, 0.317094)

def test_t9_no_round_landed_under_the_target():
    a = AIM_B(); got, why = follow([lands(a, 4.845584e-05, 0.0), lands(a, 4.349450e-05, 0.0)], a)
    assert got is None and "no round landed at or under the target" in why

def test_t10_a_step_under_one_percent_is_not_run():
    a = AIM_B(); got, why = follow([lands(a, 4.845584e-05, .31)], a)
    assert got is None and "not more than 1%" in why

def test_t11_f_is_capped_and_the_step_at_the_follow_max():
    a = AIM_B(); check(follow([(4.845584e-05, 0.999)], a), 4.845584e-05 * 1.05, 1.05, 0.9)

def test_t12_only_a_nan_landing_ends_the_rounds():
    a = AIM_B(); got, why = follow([(4.845584e-05, math.nan)], a)
    assert got is None

def test_t13_the_other_task():
    a = rounds.aim_from(A, 2.313e-05, 1.03565)
    pts = [lands(a, c, .5) for c in (2.657071e-05, 2.887429e-05, 2.942714e-05)]
    check(rounds.follow_up_c(a, 0.0355, pts), 3.033186e-05, 1.030744, .5)

def test_the_follow_max_constant():
    assert constants.FF_AIM_FOLLOW_MAX == 1.05
