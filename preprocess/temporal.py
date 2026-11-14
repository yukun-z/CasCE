from __future__ import annotations

import numpy as np


def make_uniform_boundaries(start_time: float, end_time: float, segments: int) -> np.ndarray:
    if segments <= 0:
        raise ValueError("segments must be positive")
    if end_time <= start_time:
        raise ValueError("end_time must be greater than start_time")
    return np.linspace(start_time, end_time, segments + 1, dtype=np.float64)


def count_events_by_segment(
    event_times,
    start_time: float,
    end_time: float,
    segments: int,
) -> list[float]:
    boundaries = make_uniform_boundaries(start_time, end_time, segments)
    times = np.asarray(event_times, dtype=np.float64)
    if times.size == 0:
        return [0.0] * segments
    valid = times[(times >= start_time) & (times < end_time)]
    counts, _ = np.histogram(valid, bins=boundaries)
    return counts.astype(np.float32).tolist()
