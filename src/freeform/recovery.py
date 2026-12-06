"""Bidik-Pulih: what block-AP recovers of the error a coarser c adds, and the c that lands on the target after it.
Pure Python (no torch, no numpy); the numbers follow the target's logs."""
import math
from typing import Sequence

from src.core import constants


def fit_exponent_why(points: Sequence[tuple[float, float]]) -> tuple[float | None, str]:
    """(p, "") on a usable fit, else (None, the reason): the fit of fit_exponent and what stopped it."""
    xs, ys = [], []
    for c, r in points:
        if not (math.isfinite(c) and math.isfinite(r) and c > 0):
            continue
        e = r - 1.0
        if e >= constants.FF_AIM_FIT_MIN_E:
            xs.append(math.log(c))
            ys.append(math.log(e))
    if len(xs) < 2:
        return None, f"fewer than 2 points with an excess of at least {constants.FF_AIM_FIT_MIN_E:g} ({len(xs)})"
    if math.exp(max(xs) - min(xs)) < 1.05:
        return None, f"the c range of the points is {math.exp(max(xs) - min(xs)) - 1:.1%}, under 5 %"
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None, "the points have one c"
    p = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    lo, hi = constants.FF_AIM_P_RANGE
    if not (math.isfinite(p) and lo <= p <= hi):
        return None, f"exponent p={p:.3f} outside [{lo:g}, {hi:g}]"
    return p, ""


def fit_exponent(points: Sequence[tuple[float, float]]) -> float | None:
    """Least-squares slope of ln e on ln c over the points (c, r) with e = r - 1 >= FF_AIM_FIT_MIN_E and finite; None
    with fewer than two such points, a c range under 5 %, or a slope outside FF_AIM_P_RANGE."""
    return fit_exponent_why(points)[0]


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
    """(c, g): c = c_s x g, g the step over the gptq winner's c at which block-AP, recovering f_hat, lands on e_target.
    ValueError when no real step exists (e_target, e_s or 1 - f_hat not positive and finite): callers check `aim_off_reason`."""
    if not all(math.isfinite(v) and v > 0 for v in (e_target, e_s, 1.0 - f_hat)):
        raise ValueError(f"no real step: e_target={e_target}, e_s={e_s}, f_hat={f_hat}")
    g = (e_target / ((1.0 - f_hat) * e_s)) ** (1.0 / p)
    g = min(max(g, g_min), g_max)
    return c_s * g, g
