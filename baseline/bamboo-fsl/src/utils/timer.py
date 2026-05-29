"""Timing utilities: wall-clock timer and ETA estimator."""

from __future__ import annotations

import time
from typing import Optional


class Timer:
    """Simple wall-clock timer with lap support.

    Example::

        t = Timer()
        do_work()
        print(f"Elapsed: {t.elapsed():.2f}s")
        print(f"Lap: {t.lap():.2f}s")
    """

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self._lap = self._start

    def elapsed(self) -> float:
        """Total seconds since construction."""
        return time.perf_counter() - self._start

    def lap(self) -> float:
        """Seconds since last lap() call (or construction). Resets the lap timer."""
        now = time.perf_counter()
        delta = now - self._lap
        self._lap = now
        return delta

    def reset(self) -> None:
        """Reset both overall and lap timers."""
        self._start = time.perf_counter()
        self._lap = self._start

    @staticmethod
    def format(seconds: float) -> str:
        """Format seconds as HH:MM:SS string."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f"{h:02d}:{m:02d}:{s:02d}"


class ETA:
    """Estimates time remaining for an iterative process.

    Uses exponential moving average of per-step duration for stability.

    Args:
        total: Total number of steps expected.
        alpha: EMA smoothing factor (0 < alpha ≤ 1). Higher = more weight on
            recent steps. 1.0 gives purely the last step's duration.

    Example::

        eta = ETA(total=100)
        for i in range(100):
            do_work()
            eta.step()
            print(f"ETA: {eta.remaining_seconds():.0f}s")
    """

    def __init__(self, total: int, alpha: float = 0.3) -> None:
        self.total = total
        self.alpha = alpha
        self._done = 0
        self._ema_duration: Optional[float] = None
        self._last_time = time.perf_counter()

    def step(self) -> None:
        """Record completion of one step."""
        now = time.perf_counter()
        duration = now - self._last_time
        self._last_time = now
        self._done += 1

        if self._ema_duration is None:
            self._ema_duration = duration
        else:
            self._ema_duration = (
                self.alpha * duration + (1 - self.alpha) * self._ema_duration
            )

    def lap(self) -> float:
        """Record step and return step duration."""
        now = time.perf_counter()
        duration = now - self._last_time
        self.step()
        return duration

    def remaining_seconds(self) -> float:
        """Estimated seconds until completion."""
        if self._ema_duration is None or self._done == 0:
            return float("inf")
        remaining_steps = max(0, self.total - self._done)
        return remaining_steps * self._ema_duration

    def remaining_str(self) -> str:
        """ETA formatted as HH:MM:SS."""
        return Timer.format(self.remaining_seconds())

    @property
    def progress(self) -> float:
        """Fraction of steps completed in [0, 1]."""
        return self._done / max(1, self.total)
