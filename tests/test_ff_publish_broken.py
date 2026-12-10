# tests/test_ff_publish_broken.py
"""D2: consecutive "writing failed" outcomes of the freeform publication are counted; from the second one each also
logs the FREEFORM-PUBLISH-BROKEN marker (a run-legality marker), a successful publication resets the count, and the
artifact published before the failures stays intact."""
import hashlib
import re

import pytest

from src.core.publish import Publisher, verify_output
from src.freeform import measure
from tests.test_ff_measure import candidate, coded_model, task_for, tiny  # noqa: F401  (tiny is a fixture)

MARKER = re.compile(r"FREEFORM-PUBLISH-BROKEN: (\d+) consecutive write failures, latest: OSError: disk full \(test\)")


@pytest.fixture(autouse=True)
def fresh_count(monkeypatch):
    monkeypatch.setattr(measure, "_write_failures", 0)


def _digest(directory):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir()) if p.is_file()}


def _failing_writer(*args, **kwargs):
    raise OSError("disk full (test)")


def _better(s, ms, tmp_path, published):
    """A candidate whose estimated score is below the published one, so that publish() goes on to write it."""
    cand = candidate(s, ms, tmp_path)
    cand.score = published.score / 2
    return cand


def test_the_second_write_failure_in_a_row_logs_the_marker_and_keeps_the_published_artifact(tiny, tmp_path, monkeypatch):
    d, ms = tiny
    _, student, s = coded_model(d, ms)
    task = task_for(tmp_path, d)
    pub = Publisher(task.output_dir, task.scratch_dir, "t1", "freeform", None)
    lines: list[str] = []
    first = candidate(s, ms, tmp_path)
    assert measure.publish(task, ms, pub, first, student, lines.append, 1) is True
    before, best = _digest(task.output_dir), pub.best_score()

    monkeypatch.setattr(measure, "_write_artifact", _failing_writer)
    lines.clear()
    assert measure.publish(task, ms, pub, _better(s, ms, tmp_path, first), student, lines.append, 1) is False
    assert "qc.freeform: not published: writing failed: OSError: disk full (test)" in lines
    assert not any("FREEFORM-PUBLISH-BROKEN" in line for line in lines)

    lines.clear()
    assert measure.publish(task, ms, pub, _better(s, ms, tmp_path, first), student, lines.append, 1) is False
    marks = [MARKER.fullmatch(line) for line in lines if "FREEFORM-PUBLISH-BROKEN" in line]
    assert len(marks) == 1 and marks[0] is not None and marks[0].group(1) == "2"

    lines.clear()
    assert measure.publish(task, ms, pub, _better(s, ms, tmp_path, first), student, lines.append, 1) is False
    assert [MARKER.fullmatch(line).group(1) for line in lines if "FREEFORM-PUBLISH-BROKEN" in line] == ["3"]

    assert _digest(task.output_dir) == before and pub.best_score() == best
    assert verify_output(task.output_dir, "t1", "freeform", None) is None
    assert not list(task.scratch_dir.glob("ff-*"))


def test_a_successful_publication_resets_the_count(tiny, tmp_path, monkeypatch):
    d, ms = tiny
    _, student, s = coded_model(d, ms)
    task = task_for(tmp_path, d)
    pub = Publisher(task.output_dir, task.scratch_dir, "t1", "freeform", None)
    lines: list[str] = []
    real_writer = measure._write_artifact
    monkeypatch.setattr(measure, "_write_artifact", _failing_writer)
    assert measure.publish(task, ms, pub, candidate(s, ms, tmp_path), student, lines.append, 1) is False
    assert measure._write_failures == 1
    monkeypatch.setattr(measure, "_write_artifact", real_writer)
    published = candidate(s, ms, tmp_path)
    assert measure.publish(task, ms, pub, published, student, lines.append, 1) is True
    assert measure._write_failures == 0
    monkeypatch.setattr(measure, "_write_artifact", _failing_writer)
    lines.clear()
    assert measure.publish(task, ms, pub, _better(s, ms, tmp_path, published), student, lines.append, 1) is False
    assert measure._write_failures == 1 and not any("FREEFORM-PUBLISH-BROKEN" in line for line in lines)


def test_a_candidate_that_is_not_better_neither_counts_nor_resets(tiny, tmp_path, monkeypatch):
    d, ms = tiny
    _, student, s = coded_model(d, ms)
    task = task_for(tmp_path, d)
    pub = Publisher(task.output_dir, task.scratch_dir, "t1", "freeform", None)
    lines: list[str] = []
    first = candidate(s, ms, tmp_path)
    assert measure.publish(task, ms, pub, first, student, lines.append, 1) is True
    monkeypatch.setattr(measure, "_write_artifact", _failing_writer)
    assert measure.publish(task, ms, pub, _better(s, ms, tmp_path, first), student, lines.append, 1) is False
    worse = candidate(s, ms, tmp_path)
    worse.score = 2 * pub.best_score()                            # not below the published score: never written
    assert measure.publish(task, ms, pub, worse, student, lines.append, 1) is False
    assert any("not published: estimated score" in line for line in lines)
    assert measure._write_failures == 1
    lines.clear()
    assert measure.publish(task, ms, pub, _better(s, ms, tmp_path, first), student, lines.append, 1) is False
    assert [MARKER.fullmatch(line).group(1) for line in lines if "FREEFORM-PUBLISH-BROKEN" in line] == ["2"]
