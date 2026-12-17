"""Map image pixels to millimetres so that every drawn dimension comes out exact.

Hand sketches are rarely to scale. Instead of one scale factor per image, each image axis
gets a piecewise-linear map: the axis is cut at every dimension endpoint, each piece gets its
own mm-per-pixel factor, and the factors are solved so all dimensions on that axis hold
exactly, while staying as close to one common scale as possible (so undimensioned regions keep
the proportions you drew).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AxisMap:
    breaks: np.ndarray   # pixel positions (sorted)
    mm: np.ndarray       # mm position at each break
    base: float          # mm per pixel used outside the dimensioned range

    @classmethod
    def uniform(cls, scale: float) -> "AxisMap":
        return cls(np.array([0.0]), np.array([0.0]), scale)

    def __call__(self, px):
        px = np.asarray(px, float)
        b, m = self.breaks, self.mm
        out = np.interp(px, b, m)
        out = np.where(px < b[0], m[0] + (px - b[0]) * self.base, out)
        out = np.where(px > b[-1], m[-1] + (px - b[-1]) * self.base, out)
        return out

    def inverse(self, mm):
        """mm -> pixel (the map is increasing, so this is well defined)."""
        mm = np.asarray(mm, float)
        b, m = self.breaks, self.mm
        out = np.interp(mm, m, b)
        out = np.where(mm < m[0], b[0] + (mm - m[0]) / self.base, out)
        out = np.where(mm > m[-1], b[-1] + (mm - m[-1]) / self.base, out)
        return out

    def mean_scale(self) -> float:
        if len(self.breaks) < 2:
            return self.base
        return float((self.mm[-1] - self.mm[0]) / (self.breaks[-1] - self.breaks[0]))


def solve_axis(intervals: list[tuple[float, float, float]], base_hint: float | None = None,
               reg: float = 0.05) -> AxisMap:
    """intervals: (px_a, px_b, value_mm). Returns a map that meets every interval exactly
    (least squares if the dimensions contradict each other)."""
    iv = [(min(a, b), max(a, b), v) for a, b, v in intervals if abs(b - a) > 1e-6 and v > 0]
    if not iv:
        raise ValueError("no usable dimensions on this axis")
    breaks = np.array(sorted({p for a, b, _ in iv for p in (a, b)}))
    seg_len = np.diff(breaks)
    n = len(seg_len)
    base = base_hint or float(np.median([v / (b - a) for a, b, v in iv]))
    rows, rhs = [], []
    W = 1000.0
    for a, b, v in iv:
        row = np.zeros(n)
        for i in range(n):
            lo, hi = breaks[i], breaks[i + 1]
            if lo >= a - 1e-9 and hi <= b + 1e-9:
                row[i] = seg_len[i]
        rows.append(W * row / v)
        rhs.append(W)
    for i in range(n):  # pull every piece toward the common scale
        row = np.zeros(n)
        row[i] = reg
        rows.append(row)
        rhs.append(reg * base)
    for i in range(n - 1):  # and neighbours toward each other
        row = np.zeros(n)
        row[i], row[i + 1] = reg, -reg
        rows.append(row)
        rhs.append(0.0)
    s, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    s = np.clip(s, base * 0.05, None)
    mm = np.concatenate([[0.0], np.cumsum(s * seg_len)])
    return AxisMap(breaks, mm, base)
