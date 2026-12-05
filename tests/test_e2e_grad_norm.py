"""The end-to-end progress line shows the median gradient norm of the interval beside the clipped share."""
import re
import statistics
from types import SimpleNamespace

from src.core import constants
from src.fixed import e2e
from tests.test_e2e_loop import Stage


def test_the_step_line_prints_the_median_norm_after_the_share(tmp_path):
    s = Stage(tmp_path)
    assert s.run() is not None
    lines = [l for l in s.lines if l.startswith("e2e step ")]
    assert lines
    for l in lines:
        assert re.search(r"clipped \d\.\d\d \(median norm [0-9.e+-]+\) ckpt \d+$", l), l


def test_line_prints_the_median_of_the_interval_and_resets_it():
    iv = e2e._Interval()
    iv.kd, iv.n, iv.clipped, iv.norms = 0.4, 3, 2, [1.0, 3.2, 100.0]
    out = []
    loop = SimpleNamespace(interval=iv, in_label=False, step=3, tokens=1e6, log=out.append, stage_seconds=lambda: 5.0)
    e2e._Loop.line(loop, 0.5)
    assert "clipped 0.67 (median norm 3.2) ckpt 0" in out[0]
    assert loop.interval.norms == [] and statistics.median([1.0, 3.2, 100.0]) == 3.2
    assert constants.E2E_CLIP_NORM > 0
