import dataclasses
import math
from types import SimpleNamespace
import pytest
from src.core import ablate, constants
from src.core.clock import Clock
from src.core.loss import Ratio
from src.freeform import blockap, measure, recovery, rounds, route
from src.freeform.search import Trial
from tests.test_ff_collect import ready
from tests.test_ff_rounds_stage import staged

POINTS = [(9.486e-06, 1.00193), (2.846e-05, 1.01641), (4.306e-05, 1.03911), (4.046e-05, 1.03468)]   # run c1f46a95
F_TRUE, KNEE, CURV = 0.35, 1.04, 2500.0

@pytest.fixture(autouse=True)
def fresh_reading():
    ablate.reset(); yield; ablate.reset()

def run(ready, tmp_path, monkeypatch, points=POINTS, rounds_max=6, se=0.002, landing=None, none_at=None):
    """The block-AP rounds with fakes for the heavy parts: a round lands where the model of the target says."""
    monkeypatch.setattr(constants, "FF_ROUND_MAX", rounds_max)
    task, ms, prepared, state, pub = staged(ready, tmp_path)
    task = dataclasses.replace(task, target=SimpleNamespace(knee=KNEE, penalty_curvature=CURV))
    state.trials = {state.best.alloc: [Trial(c, r, r, 1e9) for c, r in points]}
    state.best = dataclasses.replace(state.best, c=points[-1][0], ratio=Ratio(points[-1][1], se, 100))
    aim = rounds.aim_from([(c, r) for c, r in points], state.best.c, state.best.ratio.r)
    ran, lines = [], []
    monkeypatch.setattr(blockap, "prepare_rounds", lambda *a, **k: object())
    monkeypatch.setattr(blockap, "find_lr", lambda *a, **k: (1e-3, 0.01))
    def run_round(state, ms, data, c, alloc, steps, lr, log, layer_seconds=None, should_stop=None):
        ran.append(c)
        if none_at is not None and len(ran) == none_at:
            return None
        return SimpleNamespace(summary=None, seconds=1.0, train_seconds=1.0)
    monkeypatch.setattr(blockap, "run_round", run_round)
    p = recovery.fit_exponent(points)
    def measurer(summary, c, alloc, seconds, tag="blockap"):
        if landing is not None:
            r = landing(c, len(ran))
        else:
            r = 1 + (1 - F_TRUE) * (state.best.ratio.r - 1) * (c / state.best.c) ** p if p else 1.03
        return SimpleNamespace(ratio=Ratio(r, se, 100), score=r if math.isfinite(r) else math.inf, c=c, published=False)
    measurer.longest = {"evaluate": 0.0, "publish": 0.0}
    route.run_blockap_rounds(task, ms, pub, Clock(10.0), prepared, state, lines.append, seq_tokens=64, measurer=measurer)
    return ran, lines, state, task

def test_the_aim_path_uses_aimed_c_and_logs_every_round(ready, tmp_path, monkeypatch):
    ran, lines, state, task = run(ready, tmp_path, monkeypatch)
    aim_lines = [l for l in lines if l.startswith("qc.aim:")]
    assert len(ran) >= 2 and aim_lines[0].startswith("qc.aim: round 1 c=")
    for key in ("g=", "f_hat=", "p=", "e_target="): assert key in aim_lines[0]
    assert sum("landed r=" in l and "recovery=" in l for l in aim_lines) == len(ran)
    assert aim_lines[-1].startswith("qc.aim: rounds done after round") or len(ran) == 6
    aim = rounds.aim_from(POINTS, POINTS[-1][0], POINTS[-1][1])
    assert ran[0] == pytest.approx(float(aim_lines[0].split("c=")[1].split()[0]), rel=1e-3)
    assert ran[0] > POINTS[-1][0] * constants.FF_AIM_G_MIN * 0.999
    print("\n".join(aim_lines))

def test_ablation_and_a_missing_fit_give_the_head_sequence(ready, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_ABLATE", "aim_recovery"); ablate.reset()
    ablated, lines_a, state, _ = run(ready, tmp_path / "a", monkeypatch, rounds_max=3)
    assert any(l == "qc.aim: off: ablation aim_recovery" for l in lines_a) and not any("qc.aim: round" in l for l in lines_a)
    monkeypatch.delenv("QT_ABLATE"); ablate.reset()
    one = [POINTS[-1]]                                                                   # one point: no fit
    nofit, lines_n, _, _ = run(ready, tmp_path / "n", monkeypatch, points=one, rounds_max=3)
    assert any(l.startswith("qc.aim: off: no usable fit") for l in lines_n)
    # HEAD's sequence for the ablated run, built from rounds.py's old functions on the same landings
    from src.core.loss import price_z
    r_target = rounds.round_target(KNEE, CURV, 0.002, price_z("normal"))
    c = rounds.first_round_c([(c, r) for c, r in POINTS], r_target)
    assert ablated[0] == pytest.approx(c)
    p = recovery.fit_exponent(POINTS); c_s, e_s = POINTS[-1][0], POINTS[-1][1] - 1
    pts, ladder, seq = [], 0, [c]
    for _ in range(2):
        pts.append((seq[-1], 1 + (1 - F_TRUE) * e_s * (seq[-1] / c_s) ** p))
        r_target = rounds.round_target(KNEE, CURV, 0.002, price_z("normal"))
        nxt, ladder = rounds.next_round_c(pts, r_target, ladder); seq.append(nxt)
    assert ablated == pytest.approx(seq[:len(ablated)]) and len(ablated) == 3
    assert len(nofit) == 3 and nofit[0] > 0


def test_a_target_not_above_the_baseline_switches_the_aim_off_with_a_line(ready, tmp_path, monkeypatch):
    """se 0.06 at knee 1.04: the margin eats the whole excess, e_target <= 0. No exception; the rounds go on on HEAD's path."""
    ran, lines, state, task = run(ready, tmp_path, monkeypatch, rounds_max=3, se=0.06)
    assert any(l.startswith("qc.aim: off: e_target=") and "not above 0" in l for l in lines)
    assert not any(l.startswith("qc.aim: round") for l in lines)
    assert len(ran) == 3 and all(c > 0 for c in ran)

def test_the_fit_failure_line_names_its_reason(ready, tmp_path, monkeypatch):
    ran, lines, state, task = run(ready, tmp_path, monkeypatch, points=[POINTS[-1]], rounds_max=2)
    assert any(l.startswith("qc.aim: off: no usable fit: fewer than 2 points") for l in lines)


# ---- follow-up rounds (RESCOPE-2, section 4): `ran` per landing model, old = 8b51bd1 / fb0fe45

CS, ES = POINTS[-1][0], POINTS[-1][1] - 1
P = recovery.fit_exponent(POINTS)

def model(f):
    return lambda c, n: 1 + (1 - f) * ES * (c / CS) ** P

TABLE = [
    (0.35, [4.845584e-05, 4.959078e-05, 5.019015e-05]),
    (0.40, [4.845584e-05, 5.081262e-05, 5.132825e-05, 5.213313e-05]),
    (0.50, [4.845584e-05, 5.356648e-05, 5.462100e-05, 5.684431e-05]),
    (0.60, [4.845584e-05, 5.462100e-05, 5.735205e-05, 6.021965e-05, 6.319356e-05]),
    (0.0, [4.845584e-05, 4.349450e-05]),
    (0.22, [4.845584e-05, 4.679658e-05]),
]

@pytest.mark.parametrize("f,want", TABLE)
def test_ran_per_landing_model(ready, tmp_path, monkeypatch, f, want):
    ran, lines, state, task = run(ready, tmp_path, monkeypatch, landing=model(f))
    assert ran == pytest.approx(want, rel=1e-4), ran

def test_infinite_landing_in_round_1_then_f035_is_unchanged(ready, tmp_path, monkeypatch):
    land = lambda c, n: math.inf if n == 1 else model(0.35)(c, n)
    ran, lines, state, task = run(ready, tmp_path, monkeypatch, landing=land)
    assert ran == pytest.approx([4.845584e-05, 4.349450e-05, 4.548077e-05, 4.668470e-05, 4.739791e-05], rel=1e-4), ran

def test_f06_log_lines(ready, tmp_path, monkeypatch):
    ran, lines, state, task = run(ready, tmp_path, monkeypatch, landing=model(0.60))
    aim = [l for l in lines if l.startswith("qc.aim:")]
    assert sum(l.startswith("qc.aim: aim settled after round 2") for l in aim) == 1
    follow = [l for l in aim if "follow-up c=" in l]
    assert [l.split("round ")[1].split()[0] for l in follow] == ["3", "4", "5"]
    assert aim[-1].startswith("qc.aim: rounds done after round 5")
    assert sum("landed r=" in l for l in aim) == len(ran) == 5

def test_an_infinite_landing_in_a_follow_up_round_ends_without_error(ready, tmp_path, monkeypatch):
    land = lambda c, n: math.inf if n == 3 else model(0.60)(c, n)
    ran, lines, state, task = run(ready, tmp_path, monkeypatch, landing=land)
    assert len(ran) == 3 and [l for l in lines if l.startswith("qc.aim:")][-1].startswith("qc.aim: rounds done after round 3")

def test_f09_runs_to_the_round_limit(ready, tmp_path, monkeypatch):
    ran, lines, state, task = run(ready, tmp_path, monkeypatch, landing=model(0.90))
    assert len(ran) == 6 and all(b / a <= 1.05 + 1e-9 for a, b in zip(ran[2:], ran[3:]))

def test_a_follow_up_round_cut_by_the_clock_ends_without_error(ready, tmp_path, monkeypatch):
    ran, lines, state, task = run(ready, tmp_path, monkeypatch, landing=model(0.60), none_at=3)
    assert len(ran) == 3 and any("block-ap round 3 cut by the clock" in l for l in lines)
