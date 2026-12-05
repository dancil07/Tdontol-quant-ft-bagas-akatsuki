# tests/test_clock.py
from src.core.clock import Clock

def test_remaining_subtracts_reserve_and_elapsed():
    t = [1000.0]
    c = Clock(1.0, started_at=1000.0, now=lambda: t[0])
    assert c.exit_time() == 1000.0 + 3600.0 - 60.0
    t[0] = 1100.0
    assert c.elapsed() == 100.0 and c.remaining() == 3440.0
    assert c.share(0.5) == 1720.0 and not c.expired()
    t[0] = 5000.0
    assert c.remaining() == 0.0 and c.expired()

def test_started_at_defaults_to_now():
    c = Clock(0.5, now=lambda: 42.0)
    assert c.started_at == 42.0
