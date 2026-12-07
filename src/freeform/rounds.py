"""Scheduling of block-AP rounds: which c each round tries, how long its layers may take and when to stop.
Pure Python; the numbers follow the target's logs."""
import math
from dataclasses import dataclass, field

from src.core import constants
from src.freeform import recovery, search


def first_round_c(gptq_points: list[tuple[float, float]], r_target: float) -> float:
    return search.next_c(gptq_points, r_target) * constants.FF_ROUND_FIRST_FACTOR


def next_round_c(points: list[tuple[float, float]], r_target: float, ladder: int) -> tuple[float, int]:
    """The c of the next round and the ladder length so far. `points` are (c, r) of all block-AP candidates in
    evaluation order; a point with an infinite r counts as evaluated, and search.next_c backs off from it."""
    last = points[-1][0]
    if ladder > 0:
        return last * (1 + constants.FF_ROUND_LADDER_NEXT), ladder + 1
    proposal = search.next_c(points, r_target)
    if any(abs(proposal / c - 1) <= constants.FF_ROUND_MIN_STEP for c, _ in points):
        return last * (1 + constants.FF_ROUND_LADDER_FIRST), 1
    return proposal, 0


def pair(centre: float) -> tuple[float, float]:
    half = math.sqrt(constants.FF_ROUND_PAIR_RATIO)
    return centre / half, centre * half


def round_target(knee: float, curvature: float, best_se: float | None, z: float = constants.PRICE_Z_NORMAL) -> float:
    """The target of a round: the margin is max(PRICE_MARGIN_MIN, z x se) of the best candidate, z of its regime."""
    return search.target_ratio(knee, max(constants.PRICE_MARGIN_MIN, z * (best_se or 0.0)), curvature)


def first_layers_budget(remaining_seconds: float) -> float:
    return constants.FF_ROUND_FIRST_SHARE * remaining_seconds


def planned_first_budget(remaining_seconds: float, post_seconds: float) -> tuple[float, int]:
    """(layer seconds of the first round, rounds planned). Three rounds at FF_ROUND_THREE_SHARE when, by the budgets of
    next_layers_budget with the slack of tail_slack, the second round is a full one and the third gets at least
    FF_ROUND_PLAN_TRIM of it; else the two-round share FF_ROUND_FIRST_SHARE. `post_seconds` is one measurement plus one
    publication."""
    two = constants.FF_ROUND_FIRST_SHARE * remaining_seconds
    three = constants.FF_ROUND_THREE_SHARE * remaining_seconds
    slack = tail_slack(post_seconds)
    left = remaining_seconds - three - post_seconds
    second = next_layers_budget(left, three, slack)
    if second is not None and second >= three:
        third = next_layers_budget(left - second - post_seconds, second, slack)
        if third is not None and third >= constants.FF_ROUND_PLAN_TRIM * second:
            return three, 3
    return two, 2


def steps_for(layers_seconds: float, n_layers: int, step_seconds: float) -> int:
    """Steps per block that fit the layer time, in multiples of 4, at most FF_BLOCKAP_MAX_STEPS."""
    if step_seconds <= 0:
        return constants.FF_BLOCKAP_MAX_STEPS
    fit = int(math.floor(layers_seconds / (n_layers * step_seconds) / 4)) * 4
    return min(constants.FF_BLOCKAP_MAX_STEPS, fit)


def tail_slack(post_seconds: float) -> float:
    """Seconds kept back after a round's layers for measuring and publishing: `post_seconds` (the caller passes the
    larger of the post time just measured and the longest measurement plus the longest publication seen) times
    FF_ROUND_POST_FACTOR, at least FF_ROUND_POST_FLOOR."""
    return max(constants.FF_ROUND_POST_FLOOR, post_seconds * constants.FF_ROUND_POST_FACTOR)


def next_layers_budget(remaining_seconds: float, last_layers_seconds: float, post_seconds: float) -> float | None:
    """Layer seconds of the next round: the last round's when it fits with the post-processing, a trimmed budget when
    that is at least FF_ROUND_MIN_TRIM of it, else None. `remaining_seconds` already excludes the exit reserve."""
    if remaining_seconds >= last_layers_seconds + post_seconds:
        return last_layers_seconds
    if remaining_seconds - post_seconds >= constants.FF_ROUND_MIN_TRIM * last_layers_seconds:
        return remaining_seconds - post_seconds
    return None


@dataclass
class Aim:
    """What Bidik-Pulih knows: the gptq winner (c_s, excess e_s), the exponent p of the pre-training error in c, and the
    recovery f measured after each round so far."""
    c_s: float
    e_s: float
    p: float
    measured: list[float] = field(default_factory=list)


def aim_from(gptq_points: list[tuple[float, float]], c_s: float, r_s: float) -> Aim | None:
    return aim_or_reason(gptq_points, c_s, r_s)[0]


def aim_or_reason(gptq_points: list[tuple[float, float]], c_s: float, r_s: float) -> tuple[Aim | None, str]:
    """(the Aim, "") or (None, why the aim is off): too few points, the c range, p outside its range, or r_s."""
    p, why = recovery.fit_exponent_why(gptq_points)
    if p is None:
        return None, why
    if not math.isfinite(r_s) or r_s - 1.0 < constants.FF_AIM_FIT_MIN_E:
        return None, f"the gptq winner's excess r_s - 1 = {r_s - 1.0:.5f} is under {constants.FF_AIM_FIT_MIN_E:g}"
    return Aim(c_s, r_s - 1.0, p), ""


def aim_off_reason(aim: Aim, e_target: float) -> str | None:
    """Why no step can be aimed at e_target (None when one can): the target excess is not above 0 or is not a real number."""
    if not (math.isfinite(e_target) and e_target > 0):
        return f"e_target={e_target:.5f} is not above 0 (margin over the knee)"
    return None


def aim_target(r_target: float, knee: float) -> float:
    """The excess the landed r should have: the round target, or the knee less the evaluator's gap when that is lower."""
    return min(r_target, knee - constants.FF_AIM_EVAL_GAP) - 1.0


def aimed_c(aim: Aim, e_target: float) -> tuple[float, float, float]:
    """(c, g, f_hat) of the next round."""
    f_hat = recovery.blend(constants.FF_AIM_F0, aim.measured, constants.FF_AIM_W0, constants.FF_AIM_F_MAX)
    c, g = recovery.aim_c(aim.c_s, aim.e_s, e_target, f_hat, aim.p, constants.FF_AIM_G_MIN, constants.FF_AIM_G_MAX)
    return c, g, f_hat


def observe(aim: Aim, c: float, r_post: float) -> float:
    """Adds the recovery of a round that ran at c and landed at r_post; returns it."""
    f = recovery.recovery(r_post - 1.0, recovery.pre_error(c, aim.c_s, aim.e_s, aim.p))
    aim.measured.append(f)
    return f


def next_aimed_c(aim: Aim, e_target: float, points: list[tuple[float, float]]) -> tuple[float, float, float] | None:
    """The next round as `aimed_c`, or None (the rounds are done) when its c is within FF_ROUND_MIN_STEP of a c already
    run, or the last round landed above the target and the proposal is not below that round's c."""
    c, g, f_hat = aimed_c(aim, e_target)
    if any(abs(c / run - 1) <= constants.FF_ROUND_MIN_STEP for run, _ in points):
        return None
    if points:
        c_last, r_last = points[-1]
        if r_last - 1.0 > e_target and c >= c_last:
            return None
    return c, g, f_hat


def follow_up_c(aim: Aim, e_target: float, points: list[tuple[float, float]]) -> tuple[tuple[float, float, float] | None, str]:
    """((c, step, f_use), "") of a follow-up round, or (None, why) when the rounds are done."""
    finite = [(c, r) for c, r in points if math.isfinite(r)]
    under = [c for c, r in finite if r - 1.0 <= e_target]
    if not under:
        return None, "no round landed at or under the target"
    fs = [recovery.recovery(r - 1.0, recovery.pre_error(c, aim.c_s, aim.e_s, aim.p)) for c, r in finite]
    f_use = min(sum(fs) / len(fs), fs[-1])
    base = max(under)
    c = min(aim.c_s * (e_target / ((1.0 - f_use) * aim.e_s)) ** (1.0 / aim.p), base * constants.FF_AIM_FOLLOW_MAX)
    if not math.isfinite(c) or c <= base * (1 + constants.FF_ROUND_MIN_STEP):
        return None, (f"the aimed c={c:.4g} is not more than {constants.FF_ROUND_MIN_STEP:.0%} above c={base:.4g}, "
                      f"the highest c that landed at or under the target (f_use {f_use:.4f})")
    over = [c0 for c0, r0 in points if not (math.isfinite(r0) and r0 - 1.0 <= e_target)]
    if over and c >= min(over) * (1 - constants.FF_ROUND_MIN_STEP):
        return None, (f"the aimed c={c:.4g} reaches c={min(over):.4g}, which did not land at or under the target "
                      f"(f_use {f_use:.4f})")
    return (c, c / base, f_use), ""
