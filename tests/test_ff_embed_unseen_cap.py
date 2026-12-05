"""Unseen input-embedding rows are capped like held rows and never zeroed (S12-F7, S12-R11)."""

import numpy as np

from src.core import constants
from src.freeform import embed, route
from tests.test_ff_embed import CAL, SEEN, SPECIAL, TEXT


def _untied(rate, **kw):
    return embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=False, new_type_rate=rate, **kw)


def test_with_unseen_cap_replaces_the_zeroed_rows_by_a_cap():
    p = _untied(0.0003)
    zeroed = np.flatnonzero(p.zero)
    assert zeroed.size > 0
    q = embed.with_unseen_cap(p, 0.7)
    assert not q.zero.any()
    assert (q.cap[zeroed] == np.float32(0.7)).all()
    others = np.setdiff1d(np.arange(len(p.cap)), zeroed)
    assert np.array_equal(q.cap[others], p.cap[others])
    assert q.counts == p.counts and q.counts["zeroed"] == zeroed.size
    assert q.foreign is p.foreign
    assert np.array_equal(q.force, p.force, equal_nan=True)


def test_with_unseen_cap_leaves_its_input_unchanged():
    p = _untied(0.0003)
    zero, cap, force = p.zero.copy(), p.cap.copy(), p.force.copy()
    embed.with_unseen_cap(p, 0.7)
    assert np.array_equal(p.zero, zero) and np.array_equal(p.cap, cap) and np.array_equal(p.force, force, equal_nan=True)


def test_above_the_rate_nothing_changes():
    p = _untied(0.004)
    q = embed.with_unseen_cap(p, 0.7)
    assert not q.zero.any() and np.array_equal(q.cap, p.cap) and np.isinf(q.cap[[3, 5, 9]]).all()


def _route_policy(rate, tied, log):
    return route.build_row_policy(TEXT, SPECIAL, SEEN, CAL, tied, rate, log)


def test_the_route_policy_has_no_zero_rows_under_the_rate_and_logs_it():
    lines = []
    p = _route_policy(0.0003, False, lines.append)
    assert not p.zero.any() and p.counts["zeroed"] == 4          # calibration-only token 4 is read as never seen
    assert (p.cap[[3, 4, 5, 9]] == np.float32(constants.EMBED_HELD_CAP)).all()
    text = "\n".join(lines)
    assert (f"qc.freeform: 4 unseen embedding rows capped at {constants.EMBED_HELD_CAP:g} of their RMS instead of "
            f"zeroed, at new-type rate 0.0003 (the old rule zeroed under {constants.EMBED_ZERO_RATE:g})") in text


def test_the_route_logs_no_capped_line_when_no_row_was_zeroed():
    lines = []
    p = _route_policy(0.004, False, lines.append)
    assert not p.zero.any() and np.isinf(p.cap[[3, 5, 9]]).all()
    assert not any("instead of zeroed" in l for l in lines)


def test_the_tied_branch_is_unchanged():
    lines = []
    p = _route_policy(0.0003, True, lines.append)
    assert np.array_equal(np.flatnonzero(~np.isnan(p.force)), [3, 4, 5]) and not p.zero.any()
    assert any("foreign to the train text" in l for l in lines)
