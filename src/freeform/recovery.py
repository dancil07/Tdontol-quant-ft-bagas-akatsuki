"""Bidik-Pulih: what block-AP recovers of the error a coarser c adds, and the c that lands on the target after it.
Pure Python (no torch, no numpy); the numbers follow the target's logs."""
import math
from typing import Sequence

from src.core import constants


def fit_exponent(points: Sequence[tuple[float, float]]) -> float | None:
    """Least-squares slope of ln e on ln c over the points (c, r) with e = r - 1 >= FF_AIM_FIT_MIN_E and finite; None
    with fewer than two such points, a c range under 5 %, or a slope outside FF_AIM_P_RANGE."""
    xs, ys = [], []
    for c, r in points:
        if not (math.isfinite(c) and math.isfinite(r) and c > 0):
            continue
        e = r - 1.0
        if e >= constants.FF_AIM_FIT_MIN_E:
            xs.append(math.log(c))
            ys.append(math.log(e))
    if len(xs) < 2 or math.exp(max(xs) - min(xs)) < 1.05:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    p = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    lo, hi = constants.FF_AIM_P_RANGE
    return p if math.isfinite(p) and lo <= p <= hi else None


def pre_error(c: float, c_s: float, e_s: float, p: float) -> float:
    return e_s * (c / c_s) ** p


def recovery(e_post: float, e_pre: float) -> float:
    """1 - e_post / e_pre, clamped to [0, 0.9]; 0 for a non-positive e_pre or a non-finite e_post."""
    if not (math.isfinite(e_pre) and e_pre > 0 and math.isfinite(e_post)):
        return 0.0
    return min(max(1.0 - e_post / e_pre, 0.0), 0.9)


def blend(f0: float, measured: Sequence[float], w0: float, f_max: float) -> float:
    return min(f_max, (w0 * f0 + sum(measured)) / (w0 + len(measured)))


def aim_c(c_s: float, e_s: float, e_target: float, f_hat: float, p: float, g_min: float, g_max: float) -> tuple[float, float]:
    """(c, g): c = c_s x g, g the step over the gptq winner's c at which block-AP, recovering f_hat, lands on e_target."""
    g = (e_target / ((1.0 - f_hat) * e_s)) ** (1.0 / p)
    g = min(max(g, g_min), g_max)
    return c_s * g, g
