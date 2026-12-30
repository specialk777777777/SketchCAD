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

import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass
class Segment:
    kind: str            # "line", "spline" (open) or "loop" (closed, periodic)
    pts: np.ndarray      # (N, 2): line end points, or a dense polyline along the curve
    bs: "BSpline | None" = None   # the fitted curve itself (splines and loops)
    # A loop snapped to an exact ellipse or circle: (cx, cy, a, b, angle_rad), a >= b.
    ellipse: "tuple | None" = None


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


SMALL_P = 8.0     # mm: outlines with a smaller perimeter are fitted enlarged to this


def _scaled(sg: "Segment", k: float) -> "Segment":
    bs = replace(sg.bs, poles=sg.bs.poles * k) if sg.bs is not None else None
    e = (*(x * k for x in sg.ellipse[:4]), sg.ellipse[4]) if sg.ellipse is not None else None
    return Segment(sg.kind, sg.pts * k, bs, e)


def fit_outline(pts: np.ndarray, mode: str = "corners", smoothing: int = 3,
                corner_angle: float = 35.0, scale: float = 1.0, px_mm: float = 0.0,
                snap: bool = True) -> list[Segment]:
    """Fit a closed outline (N x 2) with clean curve segments, counter-clockwise.
    scale = mm per input unit (1 for mm; e.g. 0.05 to fit pixel outlines for a preview).
    px_mm = size of one image pixel in mm, so pen wobble of a couple of pixels is tolerated."""
    if scale != 1.0:
        segs = fit_outline(np.asarray(pts, float) * scale, mode, smoothing, corner_angle, px_mm=scale, snap=snap)
        return [Segment(sg.kind, sg.pts / scale) for sg in segs]
    pts = np.asarray(pts, float)
    if signed_area(pts) < 0:
        pts = pts[::-1]
    P = perimeter(pts)
    if 0 < P < SMALL_P:      # tiny shapes: the mm-sized limits below would swallow their detail
        k = SMALL_P / P
        return [_scaled(sg, 1 / k) for sg in
                fit_outline(pts * k * (1 + 1e-9), mode, smoothing, corner_angle, px_mm=px_mm * k, snap=snap)]
    n = int(np.clip(P / 0.04, 120, 720))          # ~0.04 mm spacing, bounded
    base = resample_closed(pts, n)
    sm = smooth_closed(base, sigma=0.6 + 1.2 * smoothing)
    if mode == "lines":
        from cv2 import approxPolyDP
        tol = max(0.005, 0.0008 * P * (1 + smoothing))
        poly = approxPolyDP(sm.astype(np.float32).reshape(-1, 1, 2), tol, True)[:, 0, :].astype(float)
        return [Segment("line", np.array([poly[i], poly[(i + 1) % len(poly)]])) for i in range(len(poly))]
    tol, fair, spacing = fit_params(P, smoothing, px_mm)
    fs = smooth_closed(base, 1.5)    # just takes the pixel stair-steps off; the fit does the rest
    if snap and mode != "lines":
        e = snap_ellipse(fs, tol)
        if e is not None:
            return [e]
    if mode == "smooth":
        return [_loop(fs, tol, fair, spacing)]

    # corners mode
    w = max(3, int(n * 0.012))
    corners = find_corners(smooth_closed(base, 1.0 + 0.5 * smoothing), corner_angle, w)
    if len(corners) < 2:
        return [_loop(fs, tol, fair, spacing)]
    straight_tol = max(0.01, 0.004 * P, 2.5 * px_mm)
    k_snap = 0.5 + max(0, smoothing) / 6.0          # 1.0 at the default smoothing of 3
    # corner positions: the drawn (unsmoothed) point, slightly denoised
    soft = smooth_closed(base, 1.0)
    pieces = []
    for j, c0 in enumerate(corners):
        c1 = corners[(j + 1) % len(corners)]
        idx = np.arange(c0, c1 + (n if c1 <= c0 else 0) + 1) % n
        piece = fs[idx].copy()
        piece[0], piece[-1] = soft[c0], soft[c1]
        tol_here = straight_tol
        if snap:   # a freehand straight line bows a little: allow ~2.5 % of its length, or ~6 px
            chord = float(np.linalg.norm(piece[-1] - piece[0]))
            tol_here = max(straight_tol, 1.5 * tol, k_snap * max(0.025 * chord, 6.0 * px_mm))
        straight = len(piece) < 3 or _is_straight(piece, tol_here)
        line = _fit_line(soft[idx]) if straight and len(idx) >= 6 else None
        if line is not None and snap:
            line = _snap_axis(line, 3.0 * k_snap)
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
    if snap:
        # Ends of a snapped line that meet a curve: put them on the line too (the curve is
        # fitted afterwards, from the same point), so the line is exactly horizontal/vertical.
        for j in range(m):
            cur = pieces[j]
            if cur[2] is None or not cur[2][2]:
                continue
            (c, d, _) = cur[2]
            for end, nb in ((0, pieces[j - 1]), (-1, pieces[(j + 1) % m])):
                q = cur[0][end]
                q2 = c + d * float(np.dot(q - c, d))
                cur[0][end] = q2
                nb[0][-1 if end == 0 else 0] = q2
    segs: list[Segment] = []
    for piece, straight, _ in pieces:
        if straight:
            segs.append(Segment("line", np.array([piece[0], piece[-1]])))
        else:
            bs = fair_fit(piece, False, tol, fair, spacing)
            segs.append(Segment("spline", eval_bspline(bs, max(16, len(piece) // 2)), bs))
    return segs


def fit_params(P: float, smoothing: int, px_mm: float):
    """(tolerance mm, fairness, pole spacing mm) for an outline of perimeter P.
    The tolerance covers pixel steps and pen tremor (a couple of pixels); more smoothing
    allows more deviation and asks for a fairer curve."""
    s = max(0, smoothing)
    tol = max(0.012, 0.0015 * P, 1.5 * px_mm) * (0.6 + 0.2 * s)
    fair = 0.05 * 2.0 ** s
    spacing = float(max(P / 10, 0.5))     # start coarse: poles are added only where needed
    return tol, fair, spacing


def snap_ellipse(pts: np.ndarray, tol: float) -> "Segment | None":
    """An exact circle or ellipse when the outline is one within the drawing's tolerance
    (RMS within ~tol, nowhere off by more than 3 tol), else None. Hand-drawn round shapes
    come out perfectly round instead of keeping every tremor of the pen."""
    import cv2
    if len(pts) < 12:
        return None
    (cx, cy), (w, h), ang = cv2.fitEllipseDirect(pts.astype(np.float32))
    a, b, phi = w / 2.0, h / 2.0, np.radians(ang)
    if not (np.isfinite([a, b, cx, cy]).all() and a > 0 and b > 0):
        return None
    if b > a:
        a, b, phi = b, a, phi + np.pi / 2
    if abs(a - b) <= 0.015 * a:                  # within 1.5 %: a circle
        a = b = 0.5 * (a + b)
        phi = 0.0
    t = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    c, s_ = np.cos(phi), np.sin(phi)
    ex = np.stack([cx + a * np.cos(t) * c - b * np.sin(t) * s_, cy + a * np.cos(t) * s_ + b * np.sin(t) * c], 1)
    # distance from each outline point to the ellipse (dense sampling is plenty here)
    d = np.sqrt(((pts[:, None, :] - ex[None, ::4, :]) ** 2).sum(2)).min(1)
    rms, mx = float(np.sqrt((d ** 2).mean())), float(d.max())
    if rms > max(1.2 * tol, 0.004 * b) or mx > max(3.0 * tol, 0.012 * b):
        return None
    if signed_area(ex) < 0:
        ex = ex[::-1]
    return Segment("loop", ex[::4], None, (float(cx), float(cy), float(a), float(b), float(phi)))


def _loop(sm: np.ndarray, tol: float, fair: float, spacing: float) -> Segment:
    bs = fair_fit(sm, True, tol, fair, spacing)
    return Segment("loop", eval_bspline(bs, max(64, len(sm) // 2)), bs)


def _fit_line(pts: np.ndarray):
    """Least-squares line through the middle 80% of a run: (point, unit direction, snapped)."""
    k = len(pts)
    core = pts[int(k * 0.1): max(int(k * 0.9), int(k * 0.1) + 2)]
    c = core.mean(0)
    _, _, vt = np.linalg.svd(core - c)
    return c, vt[0], False


def _snap_axis(line, max_deg: float):
    """A line within max_deg of horizontal or vertical becomes exactly that. In a view, those
    directions are the model's axes: a flat top, a straight shank side, a seat floor."""
    c, d, _ = line
    ang = math.degrees(math.atan2(d[1], d[0])) % 180.0
    for axis_ang, nd in ((0.0, (1.0, 0.0)), (90.0, (0.0, 1.0)), (180.0, (1.0, 0.0))):
        if abs(ang - axis_ang) <= max_deg:
            return c, np.array(nd), True
    return line


def _intersect(l1, l2):
    (p, d, _), (q, e, _) = l1, l2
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


# ----------------------------------------------------------------------------- fair B-splines
# Interpolating a spline through hundreds of traced points copies every pixel step and pen
# tremor into the surface, which then shows as ripples in reflections. Instead each curve is a
# cubic B-spline with few control points, fitted by least squares with a fairness penalty
# (the bending of its control polygon), and the control points are added only where the curve
# would otherwise stray from the drawing by more than the tolerance. That's how CAD tools for
# jewellery build "class A"-looking curves: few poles, smooth curvature.

@dataclass
class BSpline:
    poles: np.ndarray    # (M, 2)
    knots: np.ndarray    # distinct knots
    mults: np.ndarray    # their multiplicities
    degree: int
    periodic: bool


def _periodic_basis(t: np.ndarray, m: int) -> np.ndarray:
    """N x m collocation matrix of a uniform periodic cubic B-spline with m poles, t in [0, 1)."""
    u = (t % 1.0) * m
    i = np.floor(u).astype(int)
    s = u - i
    w = np.stack([(1 - s) ** 3, 3 * s ** 3 - 6 * s ** 2 + 4, -3 * s ** 3 + 3 * s ** 2 + 3 * s + 1, s ** 3], 1) / 6
    A = np.zeros((len(t), m))
    for k in range(4):
        np.add.at(A, (np.arange(len(t)), (i + k) % m), w[:, k])
    return A


def _clamped_knots(m: int, p: int = 3) -> np.ndarray:
    inner = np.linspace(0, 1, m - p + 1)
    return np.concatenate([[0] * p, inner, [1] * p])


def _clamped_basis(t: np.ndarray, m: int, p: int = 3, deriv: bool = False) -> np.ndarray:
    """N x m collocation matrix of a clamped B-spline with uniform interior knots (Cox-de Boor)."""
    U = _clamped_knots(m, p)
    t = np.clip(t, 0, 1)
    nk = len(U) - 1
    B = np.zeros((len(t), nk))
    span = np.clip(np.searchsorted(U, t, side="right") - 1, p, m - 1)
    B[np.arange(len(t)), span] = 1.0
    for d in range(1, p + 1):
        if deriv and d == p:
            D = np.zeros((len(t), nk - d))
            for j in range(nk - d):
                a = U[j + d] - U[j]
                b = U[j + d + 1] - U[j + 1]
                if a > 0:
                    D[:, j] += d * B[:, j] / a
                if b > 0:
                    D[:, j] -= d * B[:, j + 1] / b
            return D[:, :m]
        nb = np.zeros((len(t), nk - d))
        for j in range(nk - d):
            a = U[j + d] - U[j]
            b = U[j + d + 1] - U[j + 1]
            if a > 0:
                nb[:, j] += (t - U[j]) / a * B[:, j]
            if b > 0:
                nb[:, j] += (U[j + d + 1] - t) / b * B[:, j + 1]
        B = nb
    return B[:, :m]


def _chord_params(pts: np.ndarray, closed: bool) -> np.ndarray:
    q = np.vstack([pts, pts[:1]]) if closed else pts
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    return s[:-1] / s[-1] if closed else s / s[-1]


def _diff_matrix(m: int, order: int, periodic: bool) -> np.ndarray:
    D = np.eye(m)
    for _ in range(order):
        D = (np.roll(D, -1, 0) - D) if periodic else np.diff(D, axis=0)
    return D


def eval_bspline(bs: BSpline, n: int = 200) -> np.ndarray:
    m = len(bs.poles)
    if bs.periodic:
        t = np.linspace(0, 1, n, endpoint=False)
        return _periodic_basis(t, m) @ bs.poles
    t = np.linspace(0, 1, n)
    return _clamped_basis(t, m) @ bs.poles


def fair_fit(pts: np.ndarray, closed: bool, tol: float, fairness: float = 1.0,
             spacing: float = 1.0, max_poles: int = 200) -> BSpline:
    """Least-squares cubic B-spline through `pts` (mm) with a fairness penalty.

    Starts from about one pole per `spacing` mm and adds poles until the curve stays within
    `tol` of every point. `fairness` scales the penalty on the third difference of the poles
    (a jump in curvature), which is what the eye reads as a bump. Open curves keep their end
    points exactly (they are corners shared with the neighbouring piece)."""
    pts = np.asarray(pts, float)
    L = perimeter(pts) if closed else float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    m = int(np.clip(round(L / max(spacing, 1e-6)), 8 if closed else 4, max_poles))
    best = None
    while True:
        t = _chord_params(pts, closed)
        for it in range(4):
            if closed:
                A = _periodic_basis(t, m)
            else:
                A = _clamped_basis(t, m)
            n = len(pts)
            D = _diff_matrix(m, 3, closed)
            lam = fairness * n / m * 0.02
            if closed:
                M = A.T @ A + lam * D.T @ D
                P = np.linalg.solve(M + 1e-12 * np.eye(m), A.T @ pts)
            else:
                # Fixed end poles = the end points; solve for the inner ones.
                fixed = np.zeros((m, 2))
                fixed[0], fixed[-1] = pts[0], pts[-1]
                Ai = A[:, 1:-1]
                Di = D[:, 1:-1]
                rhs = pts - A @ fixed
                M = Ai.T @ Ai + lam * Di.T @ Di
                inner = np.linalg.lstsq(M, Ai.T @ rhs - lam * Di.T @ (D @ fixed), rcond=None)[0]
                P = fixed.copy()
                P[1:-1] = inner
            # Parameter correction: slide each sample's parameter to its foot point.
            C = A @ P
            if closed:
                h = 1e-4
                dC = (_periodic_basis(t + h, m) - _periodic_basis(t - h, m)) @ P / (2 * h)
            else:
                dC = _clamped_basis(t, m, deriv=True) @ P
            dt = ((pts - C) * dC).sum(1) / np.maximum((dC * dC).sum(1), 1e-12)
            t = t + np.clip(dt, -0.5 / m, 0.5 / m)
            if closed:
                t = t % 1.0
            else:
                t = np.clip(t, 0, 1)
                t[0], t[-1] = 0.0, 1.0
        err = float(np.linalg.norm(pts - (_periodic_basis(t, m) if closed else _clamped_basis(t, m)) @ P,
                                   axis=1).max())
        best = (P, m)
        if err <= tol or m >= max_poles or m >= len(pts) // 3:
            break
        m = min(max_poles, int(m * 1.25) + 1)
    P, m = best
    if closed:
        return BSpline(P, np.arange(m + 1, dtype=float), np.ones(m + 1, int), 3, True)
    U = _clamped_knots(m)
    k, mult = np.unique(U, return_counts=True)
    return BSpline(P, k, mult, 3, False)
