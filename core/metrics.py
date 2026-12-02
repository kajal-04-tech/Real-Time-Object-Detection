"""core/metrics.py – Rolling metrics tracker."""

from __future__ import annotations
from collections import Counter, deque
import numpy as np


class MetricsTracker:
    """Tracks per-session detection stats."""

    def __init__(self, fps_window: int = 30) -> None:
        self._fps_deque: deque[float] = deque(maxlen=fps_window)
        self.class_counter: Counter = Counter()
        self.conf_history: list[float] = []
        self.inference_times: list[float] = []  # ms

    def update(self, detections: list[dict], inference_ms: float) -> None:
        self.inference_times.append(inference_ms)
        for d in detections:
            self.class_counter[d["class"]] += 1
            self.conf_history.append(d["confidence"])

    @property
    def avg_inference_ms(self) -> float:
        if not self.inference_times:
            return 0.0
        return float(np.mean(self.inference_times[-50:]))

    @property
    def live_fps(self) -> float:
        ms = self.avg_inference_ms
        return round(1000 / ms, 1) if ms > 0 else 0.0

    @property
    def total_detections(self) -> int:
        return sum(self.class_counter.values())

    @property
    def avg_confidence(self) -> float:
        if not self.conf_history:
            return 0.0
        return float(np.mean(self.conf_history[-200:]))

    def reset(self) -> None:
        self.class_counter.clear()
        self.conf_history.clear()
        self.inference_times.clear()
