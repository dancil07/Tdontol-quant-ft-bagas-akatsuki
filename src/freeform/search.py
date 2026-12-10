"""Rules of the search over the step scale c: pure Python, no torch."""
import math
from dataclasses import dataclass
from typing import Callable

from src.core import constants


@dataclass
class Trial:
    c: float
    r: float
    priced: float
    score: float
    se: float = math.nan      # standard error of r; NaN when it was not recorded


def target_ratio(knee: float, margin: float, curvature: float, slope: float | None = None) -> float:
    s = constants.SEARCH_DEFAULT_SLOPE if slope is None else slope
    return knee - margin + s / (2 * curvature)


def target_ratio_scaled(knee: float, curvature: float, z: float, r_last: float, se_last: float,
                        slope: float | None = None) -> float:
    """The target of the search when the price is r + z x se: the margin scales with the point's own relative error
    (se / r). Without a usable last point it is the target with the minimum margin."""
    s = constants.SEARCH_DEFAULT_SLOPE if slope is None else slope
    top = knee + s / (2 * curvature)
    plain = top - constants.PRICE_MARGIN_MIN
    if not (math.isfinite(r_last) and math.isfinite(se_last) and r_last > 0 and se_last > 0):
        return plain
    return min(plain, top / (1 + z * se_last / r_last))


def _partner(points: list[tuple[float, float]], baseline: float, e_target: float) -> tuple[float, float] | None:
    """The point the exponent is taken from: the nearest point on the other side of the target from the last one
    (smallest excess above it, or largest excess at or below it); without one, the latest earlier point with a finite
    excess above zero."""
    c1, r1 = points[-1]
    e1 = r1 - baseline
    others = [(c, r) for c, r in points[:-1] if math.isfinite(r) and r - baseline > 0 and c != c1]
    if e1 <= e_target:
        across = [(c, r) for c, r in others if r - baseline > e_target]
        best = min(across, key=lambda p: p[1]) if across else None
    else:
        across = [(c, r) for c, r in others if r - baseline <= e_target]
        best = max(across, key=lambda p: p[1]) if across else None
    if best is not None:
        return best
    return others[-1] if others else None


def next_c(points: list[tuple[float, float]], r_target: float, baseline: float = 1.0) -> float:
    """The next c for a ratio target. `baseline` is the ratio of the model the grid is added to (1 for the original
    model, the fitted teacher's r when a template fit changed the teacher): the excess r - baseline grows as a power
    of c. The exponent comes from the last point and its nearest partner across the target."""
    f = constants.SEARCH_MAX_FACTOR
    c1, r1 = points[-1]
    if not math.isfinite(r1):
        return c1 / f
    e1, e_target = r1 - baseline, r_target - baseline
    if e1 <= 0:
        return c1 * f
    if e_target <= 0:                           # the target is not above the baseline: nothing to aim for, back off
        return c1 / f
    guess = c1 * math.sqrt(e_target / e1)
    partner = _partner(points, baseline, e_target)
    if partner is not None:
        c0, r0 = partner
        e0 = r0 - baseline
        if (e1 - e0) * (c1 - c0) > 0:
            p = math.log(e1 / e0) / math.log(c1 / c0)
            try:
                guess = c1 * (e_target / e1) ** (1 / p)
            except OverflowError:               # a power too large for a float: the clamp below would give c1 * f
                guess = c1 * f
    return min(max(guess, c1 / f), c1 * f)


def _low(r: float, r_target: float) -> bool:
    return (r - 1) < constants.SEARCH_LOW_FRACTION * (r_target - 1)


def wants_more(points: list[tuple[float, float]], knee: float, r_target: float) -> bool:
    if len(points) >= constants.SEARCH_MAX_EVALUATIONS:
        return False
    if len(points) < constants.SEARCH_EVALUATIONS:
        return True
    r = points[-1][1]
    return (not math.isfinite(r)) or r > knee or _low(r, r_target)


def more_wanted(trials: list[Trial], top: float, r_target: float, cap: int) -> bool:
    """Whether an allocation gets another evaluation: at least SEARCH_EVALUATIONS, then on while the last point's
    priced ratio is above `top` plus the minimum margin (the ratio itself when no priced value exists), not finite,
    or low; never more than `cap`."""
    if len(trials) >= cap:
        return False
    if len(trials) < constants.SEARCH_EVALUATIONS:
        return True
    last = trials[-1]
    if not math.isfinite(last.r):
        return True
    over = last.priced > top + constants.PRICE_MARGIN_MIN if math.isfinite(last.priced) else last.r > top
    return over or _low(last.r, r_target)


def settled(points: list[tuple[float, float]], knee: float, r_target: float) -> bool:
    r = points[-1][1]
    return math.isfinite(r) and r <= knee and not _low(r, r_target)


def alternatives_fit(evaluate_seconds: float, publish_seconds: float, remaining_seconds: float,
                     n_alternatives: int) -> tuple[bool, float]:
    """(whether the alternative allocations are cheap enough to try, their estimated cost in seconds): each takes
    SEARCH_MAX_EVALUATIONS_ALTERNATIVE evaluations and one publication; together they may take FF_ALT_TIME_SHARE of
    the time left."""
    cost = n_alternatives * (constants.SEARCH_MAX_EVALUATIONS_ALTERNATIVE * max(evaluate_seconds, 0.0)
                             + max(publish_seconds, 0.0))
    return cost <= constants.FF_ALT_TIME_SHARE * max(remaining_seconds, 0.0), cost


def run_allocation(evaluate: Callable[[float], Trial], c0: float, knee: float,
                   r_target: Callable[[list[Trial]], float], enough_time: Callable[[], bool],
                   first: Trial | None = None, baseline: float = 1.0, alternative: bool = False,
                   top: float | None = None) -> list[Trial]:
    trials = [first if first is not None else evaluate(c0)]
    while True:
        points = [(t.c, t.r) for t in trials]
        target = r_target(trials)
        if top is None:
            more = wants_more(points, knee, target)
        else:
            cap = constants.SEARCH_MAX_EVALUATIONS_ALTERNATIVE if alternative else constants.SEARCH_MAX_EVALUATIONS
            more = more_wanted(trials, top, target, cap)
        if not (more and enough_time()):
            return trials
        trials.append(evaluate(next_c(points, target, baseline)))
