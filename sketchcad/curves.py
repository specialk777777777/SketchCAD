"""Turn a traced outline (a closed polygon in mm) into clean CAD curves.

Hand-drawn outlines have pixel stair-steps and pen wobble, but they also have deliberate
corners and straight runs. The fitter:

1. resamples the outline evenly and smooths out wobble (a circular Gaussian, so the closed loop
   has no seam),
2. finds corners: points where the direction turns by more than `corner_angle` over a short
   window, keeping only the strongest turn in each neighbourhood,
3. splits the loop at the corners; each piece becomes a straight line if it is straight within
   tolerance, otherwise an interpolating spline. Corner points come from the unsmoothed outline,
   so corners stay where you drew them.

Modes: "corners" (above), "smooth" (one periodic spline, no corners), "lines" (polyline).
The result is a list of 2D segments; geometry.py places them on a view's plane.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    kind: str            # "line", "spline" (open, through pts) or "loop" (periodic spline)
    pts: np.ndarray      # (N, 2)


def perimeter(pts: np.ndarray) -> float:
    closed = np.vstack([pts, pts[:1]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def resample_closed(pts: np.ndarray, n: int) -> np.ndarray:
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return pts.copy()
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], 1)


def smooth_closed(pts: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return pts.copy()
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    n = len(pts)
    if r >= n:
        return np.repeat(pts.mean(0, keepdims=True), n, 0)
    pad = np.vstack([pts[-r:], pts, pts[:r]])
    return np.stack([np.convolve(pad[:, i], k, "valid") for i in range(2)], 1)


def signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def turning(pts: np.ndarray, w: int) -> np.ndarray:
    """Absolute direction change (degrees) at each point, measured over +-w samples."""
    a = pts - np.roll(pts, w, 0)
    b = np.roll(pts, -w, 0) - pts
    ang = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    return np.abs(ang)


def find_corners(pts: np.ndarray, corner_angle: float, w: int) -> list[int]:
    """Corners at several scales: a pen rounds corners over a short distance, so the turn is
    measured over windows up to ~0.4 mm, but never so wide that a small circle looks cornered
    (a window of 1/24 of the loop sees 30 degrees of a circle)."""
    n = len(pts)
    w_max = max(w, min(10, n // 24))
    t = np.max([turning(pts, k) for k in sorted({w, (w + w_max) // 2, w_max})], axis=0)
    w = w_max
    cand = [i for i in np.argsort(-t) if t[i] >= corner_angle]
    taken = np.zeros(n, bool)
    corners = []
    for i in cand:
        if taken[i]:
            continue
        corners.append(int(i))
        for d in range(-2 * w, 2 * w + 1):
            taken[(i + d) % n] = True
    return sorted(corners)


def _is_straight(piece: np.ndarray, tol: float) -> bool:
    a, b = piece[0], piece[-1]
    d = b - a
    L = np.linalg.norm(d)
    if L < 1e-9:
        return False
    nrm = np.array([-d[1], d[0]]) / L
    return float(np.abs((piece - a) @ nrm).max()) <= tol


def _decimate(piece: np.ndarray, max_pts: int) -> np.ndarray:
    if len(piece) <= max_pts:
        return piece
    idx = np.unique(np.round(np.linspace(0, len(piece) - 1, max_pts)).astype(int))
    return piece[idx]


def fit_outline(pts: np.ndarray, mode: str = "corners", smoothing: int = 3,
                corner_angle: float = 35.0, scale: float = 1.0, px_mm: float = 0.0) -> list[Segment]:
    """Fit a closed outline (N x 2) with clean curve segments, counter-clockwise.
    scale = mm per input unit (1 for mm; e.g. 0.05 to fit pixel outlines for a preview).
    px_mm = size of one image pixel in mm, so pen wobble of a couple of pixels is tolerated."""
    if scale != 1.0:
        segs = fit_outline(np.asarray(pts, float) * scale, mode, smoothing, corner_angle, px_mm=scale)
        return [Segment(sg.kind, sg.pts / scale) for sg in segs]
    pts = np.asarray(pts, float)
    if signed_area(pts) < 0:
        pts = pts[::-1]
    P = perimeter(pts)
    n = int(np.clip(P / 0.04, 120, 720))          # ~0.04 mm spacing, bounded
    base = resample_closed(pts, n)
    sm = smooth_closed(base, sigma=0.6 + 1.2 * smoothing)
    if mode == "lines":
        from cv2 import approxPolyDP
        tol = max(0.005, 0.0008 * P * (1 + smoothing))
        poly = approxPolyDP(sm.astype(np.float32).reshape(-1, 1, 2), tol, True)[:, 0, :].astype(float)
        return [Segment("line", np.array([poly[i], poly[(i + 1) % len(poly)]])) for i in range(len(poly))]
    if mode == "smooth":
        k = int(np.clip(P / 0.6, 24, 160))
        return [Segment("loop", resample_closed(sm, k))]

    # corners mode
    w = max(3, int(n * 0.012))
    corners = find_corners(smooth_closed(base, 1.0 + 0.5 * smoothing), corner_angle, w)
    if len(corners) < 2:
        k = int(np.clip(P / 0.6, 24, 160))
        return [Segment("loop", resample_closed(sm, k))]
    straight_tol = max(0.01, 0.004 * P, 2.5 * px_mm)
    # corner positions: the drawn (unsmoothed) point, slightly denoised
    soft = smooth_closed(base, 1.0)
    pieces = []
    for j, c0 in enumerate(corners):
        c1 = corners[(j + 1) % len(corners)]
        idx = np.arange(c0, c1 + (n if c1 <= c0 else 0) + 1) % n
        piece = sm[idx].copy()
        piece[0], piece[-1] = soft[c0], soft[c1]
        straight = len(piece) < 3 or _is_straight(piece, straight_tol)
        line = _fit_line(soft[idx]) if straight and len(idx) >= 6 else None
        pieces.append([piece, straight, line])
    # A pen can't draw a perfectly sharp corner: where two straight runs meet, put the corner
    # where the lines through them cross, not on the rounded ink.
    m = len(pieces)
    for j in range(m):
        prev, cur = pieces[j - 1], pieces[j]
        if prev[2] is not None and cur[2] is not None:
            x = _intersect(prev[2], cur[2])
            if x is not None and np.linalg.norm(x - cur[0][0]) < 0.05 * P:
                prev[0][-1] = x
                cur[0][0] = x
    segs: list[Segment] = []
    for piece, straight, _ in pieces:
        if straight:
            segs.append(Segment("line", np.array([piece[0], piece[-1]])))
        else:
            L = perimeter(piece) / 2
            k = int(np.clip(L / 0.6, 4, 60))
            segs.append(Segment("spline", _decimate(piece, k)))
    return segs


def _fit_line(pts: np.ndarray):
    """Least-squares line through the middle 80% of a run: (point, unit direction)."""
    k = len(pts)
    core = pts[int(k * 0.1): max(int(k * 0.9), int(k * 0.1) + 2)]
    c = core.mean(0)
    _, _, vt = np.linalg.svd(core - c)
    return c, vt[0]


def _intersect(l1, l2):
    (p, d), (q, e) = l1, l2
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 0.05:          # nearly parallel: no real corner
        return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return p + t * d


def segments_to_polyline(segs: list[Segment], per_spline: int = 30) -> np.ndarray:
    """Densified closed polyline of fitted segments (for previews and analysis)."""
    out = []
    for s in segs:
        if s.kind == "loop":
            return s.pts
        out.append(s.pts[:-1])
    return np.vstack(out)
