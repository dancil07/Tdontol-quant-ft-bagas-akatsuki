# tests/test_ff_rounds_done_line.py
"""D3: the line that ends the aimed block-AP rounds says how much of the clock is left unused,
`qc.aim: rounds done after round {n}: {why}; {left:.0f}s of {window:.0f}s unused`, where `left` is clock.remaining()
and `window` is clock.elapsed() + clock.remaining() (the whole window of the clock: hours x 3600 minus the exit
reserve). Nothing else changes: the same rounds run at the same c."""
import re

import pytest

from tests.test_ff_collect import ready  # noqa: F401  (fixture)
from tests.test_ff_integ_aim_clock import LAYERS, POST, fresh_reading, run  # noqa: F401  (fresh_reading: fixture)

DONE = re.compile(r"qc\.aim: rounds done after round (\d+): (.+); (\d+)s of (\d+)s unused")


def test_the_rounds_done_line_names_the_unused_seconds_of_the_window(ready, tmp_path, monkeypatch):  # noqa: F811
    ran, lines, state, out, clock = run(ready, tmp_path, monkeypatch, remaining0=10_000.0)
    done = [line for line in lines if line.startswith("qc.aim: rounds done after round")]
    assert len(done) == 1 and lines.index(done[0]) > max(i for i, l in enumerate(lines) if "landed r=" in l)
    m = DONE.fullmatch(done[0])
    assert m is not None, done[0]
    n, why, left, window = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
    assert n == len(ran) == len(out) == 3                       # f 0.35: three rounds, then follow_up_c says no
    spent = n * (LAYERS + POST)                                   # the fakes move the clock by exactly this much
    assert left == round(clock.remaining()) == round(10_000.0 - spent) == 8380
    assert window == 10_000
    assert why and "unused" not in why and not why.endswith(";")


def test_the_same_rounds_run_with_the_new_line(ready, tmp_path, monkeypatch):  # noqa: F811
    """The c of every round under the fake clock equals what the f 0.35 landing model gives without a clock limit
    (tests/test_ff_aim_route.py TABLE): the line reads the clock, it does not move it or end the rounds."""
    ran, lines, state, out, clock = run(ready, tmp_path, monkeypatch, remaining0=10_000.0)
    assert ran == pytest.approx([4.845584e-05, 4.959078e-05, 5.019015e-05], rel=1e-4)
