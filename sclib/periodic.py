"""Geometry in a periodic box."""

import numpy as np


def periodic_displacement(a: np.ndarray, b: np.ndarray, box_size: float):
    """Minimum-image displacement a-b for a periodic box."""
    d = a - b
    return d - box_size * np.rint(d / box_size)


def periodic_bbox_size(values: np.ndarray, box_size: float) -> float:
    """Smallest 1-D periodic interval containing all values."""
    if len(values) <= 1:
        return 0.0

    x = np.sort(values % box_size)
    gaps = np.diff(x)
    wrap_gap = x[0] + box_size - x[-1]

    # Remove the largest empty interval; the remainder is the minimum
    # periodic interval containing all points.
    largest_gap = max(gaps.max(initial=0.0), wrap_gap)
    return box_size - largest_gap


def periodic_bbox(positions: np.ndarray, box_size: float):
    """Return the minimum periodic bounding-box lengths (dx, dy, dz)."""
    return np.array([
        periodic_bbox_size(positions[:, 0], box_size),
        periodic_bbox_size(positions[:, 1], box_size),
        periodic_bbox_size(positions[:, 2], box_size),
    ])
