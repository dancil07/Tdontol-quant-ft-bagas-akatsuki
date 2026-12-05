"""Deadline clock. No torch, no transformers."""
from __future__ import annotations

import time
from typing import Callable

from src.core.constants import EXIT_RESERVE_SECONDS


class Clock:
    def __init__(self, hours: float, started_at: float | None = None,
                 now: Callable[[], float] = time.time):
        self._now = now
        self.hours = hours
        self.started_at = now() if started_at is None else started_at

    def exit_time(self) -> float:
        """Epoch second by which the process must have exited."""
        return self.started_at + self.hours * 3600.0 - EXIT_RESERVE_SECONDS

    def elapsed(self) -> float:
        return self._now() - self.started_at

    def remaining(self) -> float:
        return max(0.0, self.exit_time() - self._now())

    def share(self, fraction: float) -> float:
        """A fraction of the time that remains now."""
        return fraction * self.remaining()

    def expired(self) -> bool:
        return self.remaining() <= 0.0
