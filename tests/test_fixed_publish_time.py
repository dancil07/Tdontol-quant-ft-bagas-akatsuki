from types import SimpleNamespace

from src.fixed import checkpoint, export, route
from src.fixed.route import FixedState
from tests.test_e2e_loop import Stage


def publication(tmp_path, monkeypatch, problem=None, seen=0.0):
    """publish_if_better with every step of the publication replaced by a stub that advances a fake clock."""
    now = {"t": 100.0}
    monkeypatch.setattr(route, "time", SimpleNamespace(monotonic=lambda: now["t"]))

    def stub(seconds, result=None):
        def run(*a, **k):
            now["t"] += seconds
            return result
        return run

    monkeypatch.setattr(checkpoint, "export_model", stub(4))
    monkeypatch.setattr(export, "self_check", stub(1))
    monkeypatch.setattr(checkpoint, "read_back_problem", stub(2, problem))
    monkeypatch.setattr(checkpoint, "output_config", lambda *a, **k: {})
    publisher = SimpleNamespace(best_score=lambda: None, publish_fixed=stub(6))
    task = SimpleNamespace(scratch_dir=tmp_path / "scratch", spec=None)
    state = FixedState(None, None, {}, float("inf"), "floor", export_seconds=seen)
    lines = []
    ok = route.publish_if_better(task, None, publisher, state, 0.5, "t", lines.append)
    return ok, state


def test_the_whole_publication_is_timed(tmp_path, monkeypatch):
    ok, state = publication(tmp_path, monkeypatch)
    assert ok and state.export_seconds == 13


def test_a_rejected_candidate_records_export_and_checks(tmp_path, monkeypatch):
    ok, state = publication(tmp_path, monkeypatch, problem="bad")
    assert not ok and state.export_seconds == 7


def test_the_longest_publication_is_kept(tmp_path, monkeypatch):
    ok, state = publication(tmp_path, monkeypatch, seen=30.0)
    assert ok and state.export_seconds == 30.0


def test_e2e_keeps_the_publication_and_a_step_back(tmp_path):
    s = Stage(tmp_path)
    s.state.export_seconds = 13.0
    report = s.run()
    assert report is not None
    eval_cost = 0.0                      # the fake clock only moves in on_step: an evaluation costs nothing
    assert s.clock.remaining() >= 2 * 13 + 2 * eval_cost + 1.0    # 1 s is one training step on this clock
