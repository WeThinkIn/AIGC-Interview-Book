"""Pixel-exact uint8 comparison after the caller aligns shape and color space."""

from __future__ import annotations

import math

import numpy as np


def difference_box(first: np.ndarray, second: np.ndarray, threshold: float = 0):
    """Return (left, top, right, bottom), exclusive right/bottom, or None.

    All channels, including alpha when present, participate. A pixel differs if
    any channel's absolute difference is strictly greater than threshold.
    """
    if first.shape != second.shape or first.ndim not in (2, 3):
        raise ValueError("need identical HxW or HxWxC shapes")
    if first.dtype != np.uint8 or second.dtype != np.uint8:
        raise TypeError("need uint8 arrays")
    if first.ndim == 3 and first.shape[2] == 0:
        raise ValueError("channel dimension must be nonempty")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be nonnegative and finite")
    difference = np.abs(first.astype(np.int16) - second.astype(np.int16))
    changed = difference > threshold
    if changed.ndim == 3:
        changed = changed.any(axis=2)
    rows, columns = np.nonzero(changed)
    if not rows.size:
        return None
    return (
        int(columns.min()),
        int(rows.min()),
        int(columns.max()) + 1,
        int(rows.max()) + 1,
    )
