"""Scheduling of block-AP rounds: which c each round tries, how long its layers may take and when to stop.
Pure Python; the numbers follow the target's logs."""
import math

from src.core import constants
from src.freeform import search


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
