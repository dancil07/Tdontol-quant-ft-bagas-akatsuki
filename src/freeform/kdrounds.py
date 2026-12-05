"""Rounds of scale distillation after the gptq stage: which c each round tries, from the recovery the rounds measured.

A gptq point (c, r) has an excess over the teacher's own ratio that grows as a power of c. Scale distillation recovers a
share f of the price above the teacher's price, so a round aims at the gptq price that lands on the knee after the
recovery. The pure rules are here; `run_kd_rounds` drives them. The numbers follow the target's logs."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Sequence

from src.core import constants
from src.core.loss import price_z

if TYPE_CHECKING:
    from src.freeform.measure import Candidate
    from src.freeform.route import FreeformState


def recovery(price_before: float, price_after: float, teacher_price: float) -> float:
    """The share of the price above the teacher's that the round recovered; zero when there was nothing above it."""
    gap = price_before - teacher_price
    if not (math.isfinite(gap) and gap > 0 and math.isfinite(price_after)):
        return 0.0
    return (price_before - price_after) / gap


def blended(prior: float, measured: Sequence[float]) -> float:
    """The mean of the prior and every finite measured recovery, kept in [0, 0.95]."""
    values = [prior] + [f for f in measured if math.isfinite(f)]
    return min(max(sum(values) / len(values), 0.0), 0.95)


def target_price(teacher_price: float, knee: float, f: float) -> float:
    """The gptq price that, after a recovery of f, falls on the knee."""
    if teacher_price >= knee:
        return teacher_price
    return teacher_price + (knee - teacher_price) / (1.0 - f)


def _largest(points: Sequence[tuple[float, float, float]], r_teacher: float) -> tuple[float, float, float] | None:
    """The finite point with the largest c among those above the teacher's ratio; else the last finite point."""
    finite = [p for p in points if math.isfinite(p[1])]
    above = [p for p in finite if p[1] > r_teacher]
    if above:
        return max(above, key=lambda p: p[0])
    return finite[-1] if finite else None


def excess_exponent(points: Sequence[tuple[float, float, float]], r_teacher: float, z: float) -> tuple[float, float]:
    """(exponent, z x rho): the power of c the excess over the teacher follows, from the two finite points with the
    largest c above the teacher, and the relative error of the one with the largest c. Fewer than two points, or an
    exponent that is not positive: (2.0, z x rho of the last point, or 0)."""
    finite = [p for p in points if math.isfinite(p[1])]
    above = sorted((p for p in finite if p[1] > r_teacher), key=lambda p: p[0])
    last = above[-1] if above else (finite[-1] if finite else None)
    rho = last[2] / last[1] if last is not None and math.isfinite(last[2]) and last[1] > 0 else 0.0
    if len(above) >= 2:
        (c0, r0, _), (c1, r1, _) = above[-2], above[-1]
        if c1 > c0:
            p = math.log((r1 - r_teacher) / (r0 - r_teacher)) / math.log(c1 / c0)
            if math.isfinite(p) and p > 0:
                return p, z * rho
    return 2.0, z * rho


def _clamp(c: float, c_from: float) -> float:
    f = constants.SEARCH_MAX_FACTOR
    return min(max(c, c_from / f), c_from * f)


def _aim(c_from: float, r_from: float, exponent: float, r_teacher: float, teacher_price: float, knee: float,
         z_rho: float, f: float) -> float:
    """The c whose excess over the teacher is the target's, from the point (c_from, r_from)."""
    f_max = constants.SEARCH_MAX_FACTOR
    r_target = target_price(teacher_price, knee, f) / (1.0 + z_rho)
    wanted = r_target - r_teacher
    if wanted <= 0:                                         # the teacher is already above the knee
        return c_from / f_max
    have = r_from - r_teacher
    if have <= 0:                                           # the point is not above the teacher: go as far as allowed
        return c_from * f_max
    return _clamp(c_from * (wanted / have) ** (1.0 / exponent), c_from)


def first_kd_c(points: Sequence[tuple[float, float, float]], r_teacher: float, teacher_price: float, knee: float,
               z: float, f: float) -> float:
    """c of the first round. `points` are (c, r, se) of the gptq stage."""
    anchor = _largest(points, r_teacher)
    if anchor is None:
        return points[-1][0] / constants.SEARCH_MAX_FACTOR
    exponent, z_rho = excess_exponent(points, r_teacher, z)
    return _aim(anchor[0], anchor[1], exponent, r_teacher, teacher_price, knee, z_rho, f)


def next_kd_c(c_last: float, price_before_last: float, exponent: float, r_teacher: float, teacher_price: float,
              knee: float, z_rho: float, f: float) -> float:
    """c of the next round, from the last round's c and the price its quantised model had before the distillation."""
    r_last = price_before_last / (1.0 + z_rho)
    return _aim(c_last, r_last, exponent, r_teacher, teacher_price, knee, z_rho, f)


def run_kd_rounds(task, ms, publisher, clock, prepared, state: FreeformState, teacher_price: float, r_teacher: float,
                  regime: str, log: Callable[[str], None], on_step: Callable[[int], None] | None = None,
                  measurer=None) -> list[Candidate]:
    """Scale-distillation rounds after the gptq stage, for as long as the clock allows: each round quantises the
    best allocation at a coarser c than the gptq winner, trains its scales against the teacher, and is measured and
    published like a gptq candidate (tag `kd`). Returns the round candidates. With the gptq stage's `measurer`, a
    round is never given more time than the clock holds minus STAGE_RESERVE_FACTOR x (the longest measurement plus the
    longest publication the task has seen): the end of the round needs one of each before the exit; the quantisation
    time belongs to the gptq stage's own rule."""
    from src.freeform import kd, route

    def skip(why: str) -> list[Candidate]:
        log(f"qc.freeform: kd skipped: {why}")
        return []

    if state.best is None:
        return skip("no published gptq candidate")
    labelled = len(kd._labelled_rows(prepared.train))
    if labelled < constants.RECOVERY_MIN_ROWS:
        return skip(f"{labelled} labelled train rows, at least {constants.RECOVERY_MIN_ROWS} are needed")
    alloc = state.best.alloc
    points = [(t.c, t.r, t.se) for t in state.trials.get(alloc, [])]
    if not points:
        return skip("no gptq points for the best allocation")

    z = price_z(regime)
    knee = task.target.knee
    exponent, z_rho = excess_exponent(points, r_teacher, z)
    shared = measurer is not None
    if not shared:
        measurer = route._Measurer(task, ms, publisher, prepared, state, log)
    measurer.regime = regime

    def reserve() -> float:
        """Seconds to keep back for the end of a round; nothing without the shared measurer (its record starts empty)."""
        if not shared:
            return 0.0
        longest = measurer.longest
        return constants.STAGE_RESERVE_FACTOR * (longest.get("measure", longest["evaluate"]) + longest["publish"])

    out: list[Candidate] = []
    measured: list[float] = []
    first_budget = constants.KD_FIRST_SHARE * clock.remaining()
    last_price_before, last_c = math.nan, math.nan
    post_seconds, overhead = 0.0, 0.0
    for n in range(1, constants.KD_MAX_ROUNDS + 1):
        if n == 1:
            budget = min(first_budget, clock.remaining() - reserve())
            if budget <= 0:
                log(f"qc.freeform: kd stopped before round 1: {clock.remaining():.0f}s left, {reserve():.0f}s are kept "
                    f"for one evaluation and one publication")
                break
        else:
            budget = clock.remaining() - max(post_seconds, reserve())
            if budget <= 0 or budget < constants.FF_ROUND_MIN_TRIM * first_budget:
                log(f"qc.freeform: kd stopped after round {n - 1}: {clock.remaining():.0f}s left, the first round had "
                    f"{first_budget:.0f}s and the last round's measure and publish {post_seconds:.0f}s, "
                    f"{reserve():.0f}s kept for one evaluation and one publication")
                break
        f = blended(constants.KD_RECOVERY_PRIOR, measured)
        if n == 1:
            c = first_kd_c(points, r_teacher, teacher_price, knee, z, f)
        else:
            c = next_kd_c(last_c, last_price_before, exponent, r_teacher, teacher_price, knee, z_rho, f)
        log(f"qc.freeform: kd round {n} at c={c:.4g} for a recovery of f={f:.3f} ({budget:.0f}s)")
        began = clock.elapsed()
        tensors = route.quantise_for_kd(state, ms, c, alloc)
        quantise_seconds = clock.elapsed() - began
        overhead = max(overhead, quantise_seconds)
        state.kd_keep_seconds = max(post_seconds, reserve())      # what the end of the round needs after its loop
        res = kd.run_kd(state, ms, prepared, tensors, state.teacher, regime, clock, log,
                        budget_seconds=budget - overhead, on_step=on_step)
        del tensors
        if res is None:
            log(f"qc.freeform: kd round {n} not run or cut short")
            break
        round_f = recovery(res.price_before, res.price_after, teacher_price)
        measured.append(round_f)
        log(f"qc.freeform: kd c={c:.4g}: price {res.price_before:.5f} -> {res.price_after:.5f} (f={round_f:.3f})")
        post_began = clock.elapsed()
        cand = measurer(res.summary, c, alloc, quantise_seconds + res.seconds, tag="kd")
        post_seconds = clock.elapsed() - post_began
        out.append(cand)
        last_price_before, last_c = res.price_before, c
    best = state.best
    if out and best is not None:
        log(f"qc: final: c={best.c:.4g} alloc={best.alloc} r={best.ratio.r:.5f} priced at {best.priced:.5f} "
            f"bytes={best.bytes / 1e6:.1f}MB")
    return out
