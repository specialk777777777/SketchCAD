"""Sweeps: one drawing carried along another.

A *path* drawing is a single line drawn in a front, side or top plane: open (a wire, a bypass
shank, a curl of filigree) or closed (a ring's circumference, a bezel's outline). Its centre
line is traced from the ink, so it is drawn as one stroke, not as an outline. One or more
*profile* drawings (sections set to "sweep") are carried along it:

* the profile's origin (marked, or the middle of its outline) rides on the path;
* the profile's horizontal runs across the path's plane (along the plane's normal), its
  vertical points away from the path to the left of travel; on a closed path that is outward,
  so a ring shank's profile is drawn upright with the outside of the ring at the top;
* several profiles are blended along the path at their stations (% of the path's length from
  its start: 12 o'clock going clockwise on a closed path, the left-hand end on an open one);
* the path can twist the profile (degrees over the whole path; whole turns on a closed path)
  and taper it (size at the end, or at the far side of a closed path, in %).

A single profile with no twist or taper is swept exactly (OpenCASCADE pipe along the fitted path
curve, sharp path corners kept as mitred corners); otherwise the profiles are placed at many
stations and lofted.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import cadquery as cq

from .curves import fair_fit, fit_outline, fit_params, eval_bspline, segments_to_polyline, signed_area


class SweepError(Exception):
    pass


# ----------------------------------------------------------------------------- tracing
def skeleton(mask: np.ndarray) -> np.ndarray:
    """One-pixel-wide centre lines of a binary mask (Zhang-Suen thinning), bool."""
    img = (mask > 0).astype(np.uint8)
    img = np.pad(img, 1)
    while True:
        changed = False
        for step in (0, 1):
            P = img
            p2, p3, p4 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:]
            p5, p6, p7 = P[2:, 2:], P[2:, 1:-1], P[2:, :-2]
            p8, p9 = P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(n.astype(np.int16) for n in nb)
            seq = nb + [p2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int16) for i in range(8))
            if step == 0:
                c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                c = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            rm = (P[1:-1, 1:-1] == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if rm.any():
                img[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _graph(sk: np.ndarray):
    ys, xs = np.nonzero(sk)
    idx = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(ys, xs))}
    nbrs = [[] for _ in range(len(ys))]
    for (y, x), i in idx.items():
        for dy, dx in _N8:
            j = idx.get((y + dy, x + dx))
            if j is not None:
                nbrs[i].append(j)
    return np.stack([xs, ys], 1).astype(float), nbrs


def _bfs(nbrs, start, alive):
    from collections import deque
    dist = {start: 0.0}
    prev = {start: None}
    q = deque([start])
    while q:
        a = q.popleft()
        for b in nbrs[a]:
            if alive[b] and b not in dist:
                dist[b] = dist[a] + 1
                prev[b] = a
                q.append(b)
    return dist, prev


def trace_centerline(ink: np.ndarray) -> tuple[np.ndarray, bool]:
    """(points (N, 2) x right / y down, closed) along the centre of the biggest stroke."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), connectivity=8)
    if n < 2:
        raise SweepError("No line found in the path drawing.")
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return _trace_stroke((lab == big).astype(np.uint8))


def trace_lines(ink: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """The biggest stroke traced, plus a second one if the drawing has two lines of about the same
    size (two rails). Small marks (a flick, a note) are left out."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), connectivity=8)
    if n < 2:
        raise SweepError("No line found in the path drawing.")
    order = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])
    first = _trace_stroke((lab == order[0]).astype(np.uint8))
    out = [first]
    if len(order) > 1 and stats[order[1], cv2.CC_STAT_AREA] >= 0.25 * stats[order[0], cv2.CC_STAT_AREA]:
        try:
            second = _trace_stroke((lab == order[1]).astype(np.uint8))
        except SweepError:
            return out
        if _length(second[0], second[1]) >= 0.4 * _length(first[0], first[1]) and second[1] == first[1]:
            out.append(second)
    return out


def _length(pts: np.ndarray, closed: bool) -> float:
    p = np.vstack([pts, pts[:1]]) if closed else pts
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _resample(pts: np.ndarray, closed: bool, n: int) -> np.ndarray:
    p = np.vstack([pts, pts[:1]]) if closed else pts
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(2)], 1)


def midline(a: np.ndarray, b: np.ndarray, closed: bool, n: int = 800) -> np.ndarray:
    """The line halfway between two rails: each point of rail a paired with the nearest point of
    rail b. Follows a's order."""
    A, B = _resample(a, closed, n), _resample(b, closed, 4 * n)
    d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    M = 0.5 * (A + B[np.argmin(d, axis=1)])
    k = 7                       # smooth the pairing's small jumps
    if closed:
        M = np.stack([np.convolve(np.pad(M[:, j], k, mode="wrap"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
                      for j in range(2)], 1)
    else:
        M = np.stack([np.convolve(np.pad(M[:, j], k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
                      for j in range(2)], 1)
    return M


def _trace_stroke(stroke: np.ndarray) -> tuple[np.ndarray, bool]:
    # A loop drawn as one stroke encloses paper: its centre line is the middle of the band.
    holes = _enclosed(stroke)
    sk = skeleton(stroke)
    pts, nbrs = _graph(sk)
    if len(pts) < 4:
        raise SweepError("The path drawing's line is too short.")
    if holes is not None:
        return holes, True
    # An open stroke: the longest route through its centre line (the geodesic diameter), which
    # leaves out short spurs (a pen flick, a blob) on the way.
    alive = np.ones(len(pts), bool)
    d1, _ = _bfs(nbrs, 0, alive)
    far = max(d1, key=d1.get)
    d2, prev = _bfs(nbrs, far, alive)
    other = max(d2, key=d2.get)
    path = [other]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return pts[path], False


def _enclosed(stroke: np.ndarray) -> np.ndarray | None:
    """For a stroke that closes on itself: the loop along the middle of the stroke (contour of the
    enclosed paper grown by half the stroke width), else None."""
    h, w = stroke.shape
    ff = np.pad(1 - stroke, 1, constant_values=1).astype(np.uint8)
    cv2.floodFill(ff, None, (0, 0), 2)
    inside = (ff[1:-1, 1:-1] == 1).astype(np.uint8)
    if inside.sum() < 0.002 * h * w:
        return None
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inside, connectivity=4)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    hole = (lab == k).astype(np.uint8)
    dist = cv2.distanceTransform(stroke, cv2.DIST_L2, 5)
    half = float(np.median(dist[skeleton(stroke)])) if stroke.any() else 1.0
    grown = cv2.distanceTransform(1 - hole, cv2.DIST_L2, 5) <= half
    cs, _ = cv2.findContours(grown.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
    return c


def path_lines(view, gray: np.ndarray) -> tuple[np.ndarray, bool, list[np.ndarray] | None]:
    """(centre line, closed, rails) in full-image pixel coords. A path drawn as one line is its own
    centre line (rails None). Drawn as two lines (two rails: the inside and outside of a band, the
    two edges of a shank), the centre line runs halfway between them and the rails are returned."""
    from .silhouette import view_ink
    ink, f = view_ink(view, gray)
    if view.close_gaps > 0:
        g = view.close_gaps
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
    lines = trace_lines(ink)
    if len(lines) == 1:
        pts, closed = lines[0]
        return pts / f, closed, None
    (a, closed), (b, _) = lines
    return midline(a, b, closed) / f, closed, [a / f, b / f]


def path_pixels(view, gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """The path drawing's centre line in full-image pixel coords, and whether it is closed."""
    pts, closed, _ = path_lines(view, gray)
    return pts, closed


# ----------------------------------------------------------------------------- path geometry
class PathCurve:
    """A path in model space, oriented as the module docstring says.

    The drawn line lies in its plane (poly2, in the drawing's centred mm). It can climb out of
    that plane: `turns` repeats a closed path (a coil), `rise` lifts it steadily along the plane's
    normal from start to end, and a height graph (another path drawing: left end = path start,
    right end = path end, up = higher) lifts it by any profile (a wave around a band). Then the
    path is 3D and its frames are rotation-minimising, so a profile doesn't spin as it climbs."""

    def __init__(self, pv, warnings: list[str], project=None):
        from .geometry import AXIS_VEC, segments_wire
        self.pv = pv
        right, up, nrm = (AXIS_VEC[a] for a in pv.frame)
        self.right, self.up, self.nrm = right, up, nrm
        pts = pv.outlines_mm[0][0]
        self.closed = bool(pv.path_closed)
        px = 0.5 * (pv.umap.mean_scale() + pv.vmap.mean_scale())
        v = pv.view
        if self.closed:
            if signed_area(pts) > 0:          # clockwise as seen in the drawing
                pts = pts[::-1]
            segs = fit_outline(pts, v.fit if v.smooth else "lines", v.smoothing, v.corner_angle,
                               px_mm=px, snap=v.snap)
            poly = segments_to_polyline(segs, per_spline=200)
            if signed_area(poly) > 0:
                poly = poly[::-1]
            # start at 12 o'clock
            c = poly.mean(0)
            ang = np.arctan2(poly[:, 0] - c[0], poly[:, 1] - c[1])
            poly = np.roll(poly, -int(np.argmin(np.abs(ang))), 0)
            self.wire = segments_wire(segs, right, up)
            self.poly2 = np.vstack([poly, poly[:1]])
            self.sharp = any(s.kind == "line" for s in segs) and len(segs) > 1
        else:
            if pts[0, 0] > pts[-1, 0] + 1e-9 or (abs(pts[0, 0] - pts[-1, 0]) <= 1e-9 and pts[0, 1] < pts[-1, 1]):
                pts = pts[::-1]
            L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            tol, fair, spacing = fit_params(L, v.smoothing, px)
            bs = fair_fit(pts, False, tol, fair, spacing)
            from .geometry import bspline_edge
            self.wire = cq.Wire.assembleEdges([bspline_edge(bs, right, up)])
            self.poly2 = eval_bspline(bs, 1200)
            self.sharp = False
        seg = np.linalg.norm(np.diff(self.poly2, axis=0), axis=1)
        s2 = np.concatenate([[0], np.cumsum(seg)])
        if s2[-1] <= 0:
            raise SweepError(f"{pv.label}: the path has no length.")
        self.s2 = s2

        # ---- out of the plane
        turns = float(getattr(v, "turns", 1.0) or 1.0) if self.closed else 1.0
        rise = float(getattr(v, "rise", 0.0) or 0.0)
        graph = self._graph(project, warnings) if getattr(v, "height_graph", "") else None
        self.planar = abs(turns - 1.0) < 1e-9 and abs(rise) < 1e-12 and graph is None
        if self.planar:
            base = self.poly2
        else:
            n1 = len(self.poly2) - 1 if self.closed else len(self.poly2)
            if self.closed:
                m = max(2, int(math.ceil(turns * n1)))
                f2 = np.linspace(0, turns, m + 1)               # in loops of the drawn path
                q = (f2 % 1.0) * s2[-1]
                q[-1] = (turns % 1.0 or 1.0) * s2[-1]
                base = np.stack([np.interp(q, s2, self.poly2[:, k]) for k in range(2)], 1)
                frac = f2 / turns
            else:
                base = self.poly2
                frac = s2 / s2[-1]
            h = rise * frac
            if graph is not None:
                g = np.interp(frac, *graph)
                gap = g[-1] - g[0]
                if bool(pv.path_closed) and abs(turns - 1.0) < 1e-9 and abs(rise) < 1e-9 and \
                        abs(gap) <= max(0.1, 0.05 * float(np.ptp(g))):
                    g = g - gap * frac        # a hand-drawn graph's ends never quite meet: close it
                h = h + g
            # still a closed loop if it comes back to where it started
            self.closed = self.closed and abs(turns - 1.0) < 1e-9 and abs(rise) < 1e-9 and \
                abs(h[-1] - h[0]) < 1e-6
            if graph is not None and bool(pv.path_closed) and abs(turns - 1.0) < 1e-9 and not self.closed \
                    and abs(rise) < 1e-9:
                warnings.append(f"{pv.label}: its height graph ends at a different height than it starts, "
                                "so the closed path doesn't meet itself; it is swept as an open path.")
            self._h = h
        P3 = base[:, 0:1] * right + base[:, 1:2] * up
        if not self.planar:
            P3 = P3 + self._h[:, None] * nrm
        self.P3 = P3
        seg3 = np.linalg.norm(np.diff(P3, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(seg3)])
        self.length = float(self.s[-1])
        self._frames()
        self._turns = turns
        # ---- rails
        self.rails = None
        if len(pv.outlines_mm) >= 3:
            self.rails = self._rail_offsets([pv.outlines_mm[1][0], pv.outlines_mm[2][0]])
        self.width = self._width_rails(project, warnings) if getattr(v, "width_rails", "") else None

    def _rail_offsets(self, rails):
        """(lo, hi) per poly2 point: where the two rails cross the line through the path point at
        right angles to it, measured along the profile's up direction (Nl, in the drawing's plane)."""
        P2 = self.poly2
        if self.closed or bool(self.pv.path_closed):
            T2 = np.roll(P2[:-1], -1, 0) - np.roll(P2[:-1], 1, 0)
            T2 = np.vstack([T2, T2[:1]])
        else:
            T2 = np.gradient(P2, axis=0)
        T2 /= np.maximum(np.linalg.norm(T2, axis=1, keepdims=True), 1e-12)
        T3 = T2[:, 0:1] * self.right + T2[:, 1:2] * self.up
        Nl3 = np.cross(T3, self.nrm)
        Nl2 = np.stack([Nl3 @ self.right, Nl3 @ self.up], 1)
        offs = []
        px = 0.5 * (self.pv.umap.mean_scale() + self.pv.vmap.mean_scale())
        for r in rails:
            closed = bool(self.pv.path_closed)
            R = _resample(_fair_rail(r, closed, self.pv.view, px), closed, 3000)
            t = np.empty(len(P2))
            for i0 in range(0, len(P2), 200):
                sl = slice(i0, i0 + 200)
                D = R[None, :, :] - P2[sl, None, :]                     # (m, 3000, 2)
                dist = np.linalg.norm(D, axis=2)
                along = np.abs((D * T2[sl, None, :]).sum(2))
                near = dist <= 1.5 * dist.min(1, keepdims=True) + 1e-9
                j = np.argmin(np.where(near, along, np.inf), axis=1)
                t[sl] = (D[np.arange(len(j)), j] * Nl2[sl]).sum(1)
            offs.append(t)
        lo, hi = np.minimum(*offs), np.maximum(*offs)
        return self.s2 / self.s2[-1], lo, hi

    def _width_rails(self, project, warnings):
        """(fractions, lo, hi) in mm across the path's plane, from the width-rails drawing."""
        gid = self.pv.view.width_rails
        gv = project.view_by_id(gid) if project is not None else None
        label = self.pv.label
        if gv is None or gv.kind != "path":
            warnings.append(f"{label}: its width rails must be a path drawing (Kind: path).")
            return None
        from .geometry import prepare
        try:
            gp = prepare(project, [gv])[0]
        except Exception as ex:
            warnings.append(f"{label}: couldn't read its width rails ({ex}).")
            return None
        if len(gp.outlines_mm) >= 3:
            a, b = gp.outlines_mm[1][0], gp.outlines_mm[2][0]
        elif gp.path_closed:
            a = b = None                    # one closed outline: its top and bottom at each x
            c = gp.outlines_mm[0][0]
        else:
            warnings.append(f"{label}: width rails are two lines (or one closed outline), drawn left to "
                            "right along the path.")
            return None
        px = 0.5 * (gp.umap.mean_scale() + gp.vmap.mean_scale())
        f = np.linspace(0, 1, 400)
        if a is None:
            c = _fair_rail(c, True, gv, px)
            x0, x1 = c[:, 0].min(), c[:, 0].max()
            # an outline's ends are its short sides, rounded over by the pen and the curve fit:
            # read it away from them and bridge the ends (round the loop on a closed path)
            lo, hi = _crossings(c, x0 + f * (x1 - x0))
            keep = (f >= 0.03) & (f <= 0.97)
            per = 1.0 if bool(self.pv.path_closed) else None
            lo = np.interp(f, f[keep], lo[keep], period=per)
            hi = np.interp(f, f[keep], hi[keep], period=per)
        else:
            a, b = _fair_rail(a, False, gv, px), _fair_rail(b, False, gv, px)
            x0 = min(a[:, 0].min(), b[:, 0].min())
            x1 = max(a[:, 0].max(), b[:, 0].max())
            xs = x0 + f * (x1 - x0)
            ya = np.interp(xs, *_sorted_xy(a))
            yb = np.interp(xs, *_sorted_xy(b))
            lo, hi = np.minimum(ya, yb), np.maximum(ya, yb)
        if not gv.origin:              # no origin marked: the width is centred on the path
            m = 0.5 * (lo + hi)
            lo, hi = lo - m, hi - m
        return f, lo, hi

    def _frac2(self, frac: float) -> float:
        """Fraction along the drawn (first) loop for a fraction of the whole path."""
        if bool(self.pv.path_closed) and not self.planar:
            return (frac * self._turns) % 1.0 if self._turns != 1.0 else frac
        return frac

    def rails_at(self, frac: float):
        """((lo, hi) along the profile's up, (lo, hi) along its horizontal) in mm, either None."""
        up = across = None
        if self.rails is not None:
            f2, lo, hi = self.rails
            g = self._frac2(frac)
            up = (float(np.interp(g, f2, lo)), float(np.interp(g, f2, hi)))
        if self.width is not None:
            f, lo, hi = self.width
            across = (float(np.interp(frac, f, lo)), float(np.interp(frac, f, hi)))
        return up, across

    def _graph(self, project, warnings):
        """(fractions, heights mm) of the height graph drawing, or None."""
        gid = self.pv.view.height_graph
        gv = project.view_by_id(gid) if project is not None else None
        if gv is None or gv.kind != "path":
            warnings.append(f"{self.pv.label}: its height graph must be a path drawing (Kind: path).")
            return None
        from .geometry import prepare
        try:
            gp = prepare(project, [gv])[0]
        except Exception as ex:
            warnings.append(f"{self.pv.label}: couldn't read its height graph ({ex}).")
            return None
        g = gp.outlines_mm[0][0]
        if gp.path_closed:
            warnings.append(f"{self.pv.label}: a height graph is an open line, left to right.")
            return None
        g = g[np.argsort(g[:, 0])]
        u = (g[:, 0] - g[0, 0]) / max(g[-1, 0] - g[0, 0], 1e-9)
        # height 0 at the graph drawing's origin if one is marked, else at its left end
        z = g[:, 1] if gv.origin else g[:, 1] - g[0, 1]
        k = max(3, len(u) // 200)
        z = np.convolve(np.pad(z, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
        return u, z

    def _frames(self):
        """Tangent, profile-horizontal (N) and profile-up (Nl) at every polyline point."""
        P = self.P3
        n = len(P)
        T = np.zeros_like(P)
        if self.closed:
            T[:-1] = np.roll(P[:-1], -1, 0) - np.roll(P[:-1], 1, 0)
            T[-1] = T[0]
        else:
            T[1:-1] = P[2:] - P[:-2]
            T[0], T[-1] = P[1] - P[0], P[-1] - P[-2]
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        N = np.zeros_like(P)
        if self.planar:
            N[:] = self.nrm
        else:
            # rotation-minimising frame by double reflection (Wang et al. 2008)
            r = self.nrm - (self.nrm @ T[0]) * T[0]
            N[0] = r / max(np.linalg.norm(r), 1e-12)
            for i in range(n - 1):
                v1 = P[i + 1] - P[i]
                c1 = v1 @ v1
                if c1 < 1e-20:
                    N[i + 1] = N[i]
                    continue
                rL = N[i] - (2 / c1) * (v1 @ N[i]) * v1
                tL = T[i] - (2 / c1) * (v1 @ T[i]) * v1
                v2 = T[i + 1] - tL
                c2 = v2 @ v2
                N[i + 1] = rL - (2 / c2) * (v2 @ rL) * v2 if c2 > 1e-20 else rL
            if self.closed:
                # a closed 3D loop's frame comes back turned a little: spread that over the loop
                a = math.atan2(np.cross(N[-1], N[0]) @ T[0], N[-1] @ N[0])
                for i in range(n):
                    t = -a * self.s[i] / self.length
                    B = np.cross(T[i], N[i])
                    N[i] = math.cos(t) * N[i] + math.sin(t) * B
        self.T, self.N = T, N
        self.Nl = np.cross(T, N)

    def frame_at(self, frac: float):
        """(point, tangent, profile up, profile horizontal) at a fraction 0..1 of the length."""
        L = self.length
        t = (frac % 1.0 if self.closed else min(max(frac, 0.0), 1.0)) * L
        i = int(np.clip(np.searchsorted(self.s, t, side="right") - 1, 0, len(self.s) - 2))
        w = (t - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-12)
        lerp = lambda A: (1 - w) * A[i] + w * A[i + 1]
        unit = lambda x: x / max(np.linalg.norm(x), 1e-12)
        P, T, N = lerp(self.P3), unit(lerp(self.T)), unit(lerp(self.N))
        N = unit(N - (N @ T) * T)
        return P, T, np.cross(T, N), N

    def station_of(self, p2: np.ndarray) -> float:
        """% along the path of the path point nearest p2 (centred drawing mm), first loop."""
        d = np.linalg.norm(self.poly2 - p2, axis=1)
        f = self.s2[int(np.argmin(d))] / self.s2[-1]
        if not self.planar and self.pv.path_closed:
            f /= max(float(getattr(self.pv.view, "turns", 1.0) or 1.0), 1.0)
        return float(100.0 * f)


def _fair_rail(r: np.ndarray, closed: bool, view, px: float) -> np.ndarray:
    """A hand-drawn rail as a fair curve (pen tremor would otherwise show as lumps)."""
    L = _length(r, closed)
    tol, fair, spacing = fit_params(L, view.smoothing, px)
    try:
        return eval_bspline(fair_fit(r, closed, tol, fair, spacing), 1500)
    except Exception:
        return r


def _crossings(loop: np.ndarray, xs: np.ndarray):
    """Lowest and highest y where a closed outline crosses each vertical line x."""
    p, q = loop, np.roll(loop, -1, 0)
    lo, hi = np.empty(len(xs)), np.empty(len(xs))
    for k, x in enumerate(xs):
        m = (np.minimum(p[:, 0], q[:, 0]) <= x) & (np.maximum(p[:, 0], q[:, 0]) > x)
        if not m.any():
            lo[k] = hi[k] = np.nan
            continue
        t = (x - p[m, 0]) / (q[m, 0] - p[m, 0])
        y = p[m, 1] + t * (q[m, 1] - p[m, 1])
        lo[k], hi[k] = y.min(), y.max()
    ok = ~np.isnan(lo)
    idx = np.arange(len(xs))
    return np.interp(idx, idx[ok], lo[ok]), np.interp(idx, idx[ok], hi[ok])


def _sorted_xy(c: np.ndarray):
    o = np.argsort(c[:, 0], kind="stable")
    return c[o, 0], c[o, 1]


# ----------------------------------------------------------------------------- sweeping
def _profile_loops(pv):
    """The profile's outer loop and holes (centred mm, profile's own u right / v up)."""
    outer, holes = max(pv.outlines_mm, key=lambda oh: abs(signed_area(oh[0])))
    return outer, holes


def _place(q2: np.ndarray, P, N, Nl) -> np.ndarray:
    return P[None, :] + q2[:, 0:1] * N[None, :] + q2[:, 1:2] * Nl[None, :]


def sweep_body(path_pv, profiles: list, project, warnings: list[str]) -> cq.Shape:
    path = PathCurve(path_pv, warnings, project)
    v = path_pv.view
    twist = float(v.twist)
    taper = float(v.taper) / 100.0
    if path.closed and abs(twist) > 1e-9 and abs(twist / 360.0 - round(twist / 360.0)) > 1e-6:
        new = 360.0 * round(twist / 360.0)
        warnings.append(f"{path_pv.label}: a closed path can only twist in whole turns; "
                        f"{twist:g}° was rounded to {new:g}°.")
        twist = new
    profiles = sorted(profiles, key=lambda p: p.station)
    if len(profiles) == 1 and abs(twist) < 1e-9 and abs(taper - 1.0) < 1e-9 and path.planar \
            and path.rails is None and path.width is None:
        try:
            return _pipe(path, profiles[0], warnings)
        except Exception as ex:                       # fall back to the lofted sweep
            warnings.append(f"{path_pv.label}: the exact sweep failed ({ex}); a lofted sweep was used.")
    return _lofted(path, profiles, project, twist, taper, warnings)


def _pipe(path: PathCurve, pf, warnings: list[str]) -> cq.Shape:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_RightCorner, BRepBuilderAPI_RoundCorner
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
    from OCP.gp import gp_Dir
    from .geometry import _outline_wire
    outer, holes = _profile_loops(pf)
    P, T, Nl, N = path.frame_at(0.0)
    px = 0.5 * (pf.umap.mean_scale() + pf.vmap.mean_scale())
    zero = np.zeros(3)

    def wire_at_start(loop):
        w = _outline_wire(loop, pf.view, N, Nl, px, pf)
        return w.translate(cq.Vector(*P)) if np.linalg.norm(P - zero) > 0 else w

    def pipe(w: cq.Wire) -> cq.Shape:
        mk = BRepOffsetAPI_MakePipeShell(path.wire.wrapped)
        mk.SetMode(gp_Dir(*N))
        mk.SetTransitionMode(BRepBuilderAPI_RightCorner if path.sharp else BRepBuilderAPI_RoundCorner)
        mk.Add(w.wrapped, False, False)
        mk.Build()
        if not mk.IsDone():
            raise SweepError("pipe not built")
        mk.MakeSolid()
        s = cq.Shape.cast(mk.Shape())
        sol = s.Solids()
        if not sol:
            raise SweepError("no solid")
        s = sol[0] if len(sol) == 1 else cq.Compound.makeCompound(sol)
        if not s.isValid():
            s = s.fix()
        if not s.isValid():
            raise SweepError("invalid solid")
        if s.Volume() < 0:
            raise SweepError("inside out")
        return s

    body = pipe(wire_at_start(outer))
    for h in holes:
        body = body.cut(pipe(wire_at_start(h)))
    return body


def periodic_tube(G: np.ndarray) -> cq.Shape:
    """A closed sweep as one smooth surface, periodic both ways (round the profile and round the
    path), so it has no seam where the loft would start and end. G: (stations, profile points, 3),
    interpolated exactly by a cubic B-spline whose poles are found by FFT (the periodic cubic
    B-spline's pole-to-point matrix is circulant)."""
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfReal, TColStd_Array1OfInteger
    from OCP.gp import gp_Pnt
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Shell
    from OCP.ShapeFix import ShapeFix_Solid
    n, m, _ = G.shape
    lu = (4 + 2 * np.cos(2 * np.pi * np.arange(n) / n)) / 6
    lv = (4 + 2 * np.cos(2 * np.pi * np.arange(m) / m)) / 6
    F = np.fft.fft2(G, axes=(0, 1)) / (lu[:, None, None] * lv[None, :, None])
    P = np.real(np.fft.ifft2(F, axes=(0, 1)))
    poles = TColgp_Array2OfPnt(1, n, 1, m)
    for i in range(n):
        for j in range(m):
            poles.SetValue(i + 1, j + 1, gp_Pnt(*map(float, P[i, j])))
    def knots(k):
        K = TColStd_Array1OfReal(1, k + 1); M = TColStd_Array1OfInteger(1, k + 1)
        for i in range(k + 1):
            K.SetValue(i + 1, float(i)); M.SetValue(i + 1, 1)
        return K, M
    uk, um = knots(n); vk, vm = knots(m)
    surf = Geom_BSplineSurface(poles, uk, vk, um, vm, 3, 3, True, True)
    face = BRepBuilderAPI_MakeFace(surf, 1e-6).Face()
    sh = TopoDS_Shell(); b = BRep_Builder(); b.MakeShell(sh); b.Add(sh, face)
    so = BRepBuilderAPI_MakeSolid(sh).Solid()
    fx = ShapeFix_Solid(so); fx.Perform()
    s = cq.Shape.cast(fx.Solid())
    if s.Volume() < 0:
        s = cq.Shape.cast(s.wrapped.Reversed())
    return s


N_SWEEP_PROFILE = 96


def _loft(wires: list[cq.Wire], ruled: bool) -> cq.Shape:
    """Loft through sections whose points already correspond one to one. (OpenCASCADE's
    compatibility check re-picks each section's start point, which scrambles a twisted sweep.)"""
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    mk = BRepOffsetAPI_ThruSections(True, ruled, 1e-6)
    for w in wires:
        mk.AddWire(w.wrapped)
    mk.CheckCompatibility(False)
    mk.Build()
    return cq.Shape.cast(mk.Shape())


def _lofted(path: PathCurve, profiles: list, project, twist: float, taper: float,
            warnings: list[str]) -> cq.Shape:
    from .geometry import _canonical_profile, _faired, _wire_from_pts, blend
    st = project.settings
    xs = [float(p.station) for p in profiles]
    if len(set(xs)) < len(xs):
        raise SweepError("Two sweep profiles on the same path have the same station. Give each its own %.")
    outers, holes = [], []
    for pf in profiles:
        o, hs = _profile_loops(pf)
        outers.append(_canonical_profile(_faired(o, pf), N_SWEEP_PROFILE))
        holes.append([_canonical_profile(_faired(h, pf), N_SWEEP_PROFILE) for h in hs])
    hole_n = min(len(h) for h in holes)
    if any(len(h) != hole_n for h in holes):
        warnings.append(f"{path.pv.label}: the profiles have different numbers of holes; only "
                        f"{hole_n} hole(s) are swept.")
    # a station every ~1/3 of the profile size along the path, within sensible bounds
    size = max(float(np.ptp(o, 0).max()) for o in outers)
    n = int(np.clip(path.length / max(size / 3.0, 1e-3), max(16, st.loft_samples), 160 if path.planar else 480))
    period = 100.0 if path.closed else None
    fracs = np.linspace(0, 1, n, endpoint=not path.closed)

    uniform = getattr(path.pv.view, "rail_fit", "stretch") == "uniform"

    def section(loops, f):
        pc = 100.0 * f
        prof = blend(xs, loops, pc, st.blend, period=period) if len(loops) > 1 else loops[0]
        if path.closed:
            k = 1.0 + (taper - 1.0) * 0.5 * (1 - math.cos(2 * math.pi * f))
        else:
            k = 1.0 + (taper - 1.0) * f
        q = prof * k
        up, across = path.rails_at(f)
        if up is not None or across is not None:
            # fit the profile between the rails, by the outer loop's extent (holes follow it)
            ref = (blend(xs, outers, pc, st.blend, period=period) if len(outers) > 1 else outers[0]) * k
            (u0, v0), (u1, v1) = ref.min(0), ref.max(0)
            su = sv = None
            if up is not None:
                sv = (up[1] - up[0]) / max(v1 - v0, 1e-9)
                q = np.stack([q[:, 0], up[0] + (q[:, 1] - v0) * sv], 1)
            if across is not None:
                su = (across[1] - across[0]) / max(u1 - u0, 1e-9)
                q = np.stack([across[0] + (q[:, 0] - u0) * su, q[:, 1]], 1)
            if uniform and (su is None) != (sv is None):
                if su is None:                     # rails across the band only: scale the width too
                    q = np.stack([q[:, 0] * sv, q[:, 1]], 1)
                else:
                    vm = 0.5 * (v0 + v1)
                    q = np.stack([q[:, 0], vm + (q[:, 1] - vm) * su], 1)
        a = math.radians(twist * f)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        q = q @ R.T
        P, T, Nl, N = path.frame_at(f)
        return _place(q, P, N, Nl)

    def loft(loops) -> cq.Shape:
        if path.closed and st.loft_smooth:
            try:
                tube = periodic_tube(np.stack([section(loops, f) for f in fracs]))
                if tube.isValid() and tube.Volume() > 0:
                    return tube
            except Exception:
                pass                      # fall back to a lofted ring of sections
        wires = [_wire_from_pts(section(loops, f), True) for f in fracs]
        if path.closed:
            wires.append(wires[0])
        s = _loft(wires, not st.loft_smooth)
        if not s.isValid():
            s = s.fix()
        return s

    try:
        body = loft(outers)
        for j in range(hole_n):
            body = body.cut(loft([h[j] for h in holes]))
    except Exception as ex:
        raise SweepError(f"Couldn't sweep along {path.pv.label} ({ex}). A tight bend for the profile's size "
                         "is the usual cause: smooth the path, or make the profile smaller.")
    return body
