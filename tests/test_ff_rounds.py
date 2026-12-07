import math
import pytest
from src.freeform import rounds

GPTQ = {   # points (alpha, r) of the winning allocation of the gptq stage, evaluation order; public tournament logs
    "A": [(3.371e-07, 1.00658), (8.103e-07, 1.02757), (9.86e-07, 1.03895)],
    "B": [(2.122e-07, 1.00362), (6.365e-07, 1.02613), (7.828e-07, 1.04120), (7.545e-07, 1.03919)],
    "C": [(1.301e-07, 1.00310), (3.904e-07, 1.03058), (4.333e-07, 1.03518)],
}

def test_first_round_follows_the_three_logs():
    for name, want in (("A", 1.042e-06), ("B", 7.951e-07), ("C", 4.984e-07)):
        assert rounds.first_round_c(GPTQ[name], 1.038) == pytest.approx(want, rel=0.012), name

def test_single_candidate_rounds_follow_log_a():
    pts = [(1.042e-06, 1.02510)]
    c, ladder = rounds.next_round_c(pts, 1.0372, 0); assert c == pytest.approx(1.269e-06, rel=2e-3) and ladder == 0
    pts.append((1.269e-06, 1.03739))
    c, ladder = rounds.next_round_c(pts, 1.0376, 0); assert c == pytest.approx(1.295e-06, rel=2e-3) and ladder == 1     # the proposal 1.2725e-06 is too close
    for r, want in ((1.03995, 1.308e-06), (1.04473, 1.321e-06), (1.04271, 1.334e-06)):
        pts.append((c, r)); c, ladder = rounds.next_round_c(pts, 1.0376, ladder)
        assert c == pytest.approx(want, rel=2e-3)
    assert ladder == 4

def test_single_candidate_rounds_follow_log_b():
    pts = [(7.951e-07, 1.02372)]
    c, ladder = rounds.next_round_c(pts, 1.038, 0); assert c == pytest.approx(1.004e-06, rel=3e-3) and ladder == 0
    pts.append((1.004e-06, 1.03576))
    c, ladder = rounds.next_round_c(pts, 1.038, 0); assert c == pytest.approx(1.04e-06, rel=2e-3) and ladder == 0
    pts.append((1.04e-06, 1.03813))
    c, ladder = rounds.next_round_c(pts, 1.038, 0); assert c == pytest.approx(1.061e-06, rel=2e-3) and ladder == 1

def test_pairs_follow_log_c():
    centre, _ = rounds.next_round_c([(4.984e-07, 1.01862), (5.287e-07, 1.02325)], 1.0370, 0)
    lo, hi = rounds.pair(centre)
    assert lo == pytest.approx(5.811e-07, rel=2e-3) and hi == pytest.approx(6.165e-07, rel=2e-3)
    centre, _ = rounds.next_round_c([(5.811e-07, 1.03326), (6.165e-07, 1.04017)], 1.0380, 0)
    lo, hi = rounds.pair(centre)
    assert lo == pytest.approx(5.882e-07, rel=2e-3) and hi == pytest.approx(6.24e-07, rel=2e-3)
    assert hi / lo == pytest.approx(1.061)

def test_round_target_matches_most_of_the_printed_targets():
    assert rounds.round_target(1.04, 2500.0, None) == pytest.approx(1.0380)
    assert rounds.round_target(1.04, 2500.0, 0.00245) == pytest.approx(1.0380)      # B: se under 0.003
    assert rounds.round_target(1.04, 2500.0, 0.00333) == pytest.approx(1.0376, abs=1e-4)   # A rounds 3 to 6

def test_budgets_steps_and_trimming_follow_the_logs():
    assert rounds.first_layers_budget(2316.0) == pytest.approx(694.8, rel=0.03)
    assert rounds.first_layers_budget(2595.0) == pytest.approx(778.5, rel=0.03)
    assert rounds.steps_for(888.0, 16, 0.0123) == 1488 and rounds.steps_for(1017.0, 32, 0.0519) == 612
    assert rounds.steps_for(1.0, 32, 0.05) == 0 and rounds.steps_for(100.0, 4, 0.0) == 1488
    assert rounds.next_layers_budget(630.0, 754.0, 44.0) == pytest.approx(586.0)    # C: 690 s left including the 60 s reserve
    assert rounds.next_layers_budget(498.0, 741.0, 21.0) is None                    # B: 558 s left, 477 of 741
    assert rounds.next_layers_budget(2000.0, 309.0, 11.0) == 309.0

def test_bad_points_do_not_poison_the_schedule():
    c, ladder = rounds.next_round_c([(1.0e-06, 1.02), (1.3e-06, math.inf)], 1.038, 0)
    assert c == pytest.approx(1.3e-06 / 3.0) and ladder == 0                          # back off by the search limit
    c, ladder = rounds.next_round_c([(1.0e-06, 1.02), (1.3e-06, 1.2)], 1.038, 0)
    assert 0.9e-06 < c < 1.3e-06
