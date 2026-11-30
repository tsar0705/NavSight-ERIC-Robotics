"""Per-track EMA with gap reset; rejected observations never return stale values."""

import math


class DistanceEMA:
    def __init__(self, alpha=0.35, max_gap=1):
        if not 0 < alpha <= 1 or max_gap < 1:
            raise ValueError("EMA alpha must be in (0,1] and max_gap positive")
        self.alpha, self.max_gap = alpha, max_gap
        self.states = {}

    def update(self, track_id, value, frame_id, valid=True):
        if not valid or value is None or not math.isfinite(value) or value <= 0:
            self.states.pop(track_id, None)
            return None
        previous = self.states.get(track_id)
        if previous is None or not 0 < frame_id - previous[1] <= self.max_gap:
            filtered = float(value)
        else:
            filtered = self.alpha * value + (1 - self.alpha) * previous[0]
        self.states[track_id] = (filtered, frame_id)
        return filtered

    def retain(self, track_ids):
        self.states = {k: v for k, v in self.states.items() if k in track_ids}

    def reset(self):
        self.states.clear()
