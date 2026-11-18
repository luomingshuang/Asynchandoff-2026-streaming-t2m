"""Causal reservation using completed construction times only; no evaluation scores."""

from collections import deque
import math


class ReservationPolicy:
    def __init__(self, adaptive=True, fps=20):
        self.adaptive = adaptive
        self.fps = fps
        self.history = deque(maxlen=32)

    def frames(self):
        if not self.adaptive:
            return 16
        # Conservative synthetic-initial budget, then causal empirical P95 + two ticks.
        ordered = sorted(self.history)
        p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0.20
        return max(4, min(12, math.ceil(self.fps * p95) + 2))

    def observe(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid completed timing")
        self.history.append(seconds)
