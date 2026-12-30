"""Where a click on a drawing should land: corners, edges, centres, drawn lines, the grid. No Qt."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Snap:
    x: float
    y: float
    label: str = ""      # what it caught ("" = nothing, the point is free)


@dataclass
class Feature:
    """Something on the drawing that can be measured with one click."""
    kind: str            # "line", "circle" or "loop" (any other closed curve)
    pts: np.ndarray      # line: its two ends; circle: points on opposite sides; loop: its width
    centre: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    outline: np.ndarray | None = None    # loop: points along it


def fit_circle(p: np.ndarray) -> tuple[float, float, float, float]:
    """(cx, cy, r, worst relative error) of the least-squares circle through points."""
    A = np.column_stack([2 * p, np.ones(len(p))])
    sol, *_ = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)
    r = math.sqrt(max(1e-12, sol[2] + sol[0] ** 2 + sol[1] ** 2))
    err = np.abs(np.hypot(p[:, 0] - sol[0], p[:, 1] - sol[1]) - r).max() / r
    return float(sol[0]), float(sol[1]), r, float(err)


class SnapEngine:
    def __init__(self):
        self.clear()

    def clear(self):
        self.keys: list[tuple[float, float, str]] = []    # exact points
        self.a = np.zeros((0, 2))                          # outline as short straight pieces a -> b
        self.b = np.zeros((0, 2))
        self.features: list[Feature] = []
        self.guides: list[tuple[str, float, str]] = []     # see layout.guides
        self._ridge: np.ndarray | None = None              # middle of every pen stroke
        self._f = 1.0

    def set_ink(self, ink: np.ndarray | None, f: float = 1.0):
        """Ink mask (0/255) and its scale from full resolution."""
        self._ridge, self._f = None, f
        if ink is None or not ink.any():
            return
        pad = cv2.copyMakeBorder((ink > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        d = cv2.distanceTransform(pad, cv2.DIST_L2, 5)
        self._ridge = ((d > 0) & (d >= cv2.dilate(d, np.ones((3, 3), np.uint8)) - 1e-3))[1:-1, 1:-1]

    def set_curves(self, fitted, points=()):
        """fitted: the fitted outlines (lists of curves.Segment, pixels). points: named points."""
        self.keys = [(float(x), float(y), n) for x, y, n in points]
        self.features = []
        aa, bb = [], []
        for segs in fitted or []:
            loop = []
            for sg in segs:
                p = np.asarray(sg.pts, float)
                if sg.kind == "line":
                    self.keys.append((*map(float, p.mean(0)), "middle of line"))
                    self.features.append(Feature("line", p.copy()))
                if sg.kind != "loop":
                    self.keys += [(*map(float, p[0]), "corner"), (*map(float, p[-1]), "corner")]
                else:
                    p = np.vstack([p, p[:1]])
                    cx, cy, r, err = fit_circle(p[:-1])
                    if err < 0.03:
                        self.features.append(Feature("circle", np.array([[cx - r, cy], [cx + r, cy]]), (cx, cy), r))
                    else:
                        lo, hi = p.min(0), p.max(0)
                        my = (lo[1] + hi[1]) / 2
                        self.features.append(Feature("loop", np.array([[lo[0], my], [hi[0], my]]), outline=p))
                aa.append(p[:-1])
                bb.append(p[1:])
                loop.append(p)
            if loop:
                p = np.concatenate(loop)
                for idx, name in ((p[:, 0].argmin(), "left edge"), (p[:, 0].argmax(), "right edge"),
                                  (p[:, 1].argmin(), "top edge"), (p[:, 1].argmax(), "bottom edge")):
                    self.keys.append((float(p[idx, 0]), float(p[idx, 1]), name))
        self.a = np.concatenate(aa) if aa else np.zeros((0, 2))
        self.b = np.concatenate(bb) if bb else np.zeros((0, 2))

    # ---- lookups (pixels of the drawing; tol too)
    def _on_outline(self, x, y):
        if not len(self.a):
            return None
        d = self.b - self.a
        t = np.clip(((x - self.a[:, 0]) * d[:, 0] + (y - self.a[:, 1]) * d[:, 1])
                    / np.maximum((d ** 2).sum(1), 1e-12), 0, 1)
        q = self.a + t[:, None] * d
        dist = np.hypot(q[:, 0] - x, q[:, 1] - y)
        i = int(dist.argmin())
        return float(dist[i]), float(q[i, 0]), float(q[i, 1])

    def _on_ink(self, x, y, tol):
        if self._ridge is None:
            return None
        f, r = self._f, int(math.ceil(tol * self._f)) + 1
        cx, cy = x * f, y * f
        x0, y0 = max(0, int(cx) - r), max(0, int(cy) - r)
        win = self._ridge[y0:max(0, int(cy) + r + 1), x0:max(0, int(cx) + r + 1)]
        ys, xs = np.nonzero(win)
        if not len(xs):
            return None
        dist = np.hypot(xs + x0 - cx, ys + y0 - cy)
        i = int(dist.argmin())
        return float(dist[i] / f), float((xs[i] + x0) / f), float((ys[i] + y0) / f)

    def lines(self, x: float, y: float, tol: float) -> Snap | None:
        """Snap to what's drawn: named points first, then guides from the other view, then the
        outline the program reads, then the middle of any pen line."""
        if self.keys:
            k = min(self.keys, key=lambda s: (s[0] - x) ** 2 + (s[1] - y) ** 2)
            if math.hypot(k[0] - x, k[1] - y) <= tol:
                return Snap(*k)
        gx = [g for g in self.guides if g[0] == "x" and abs(g[1] - x) <= tol * 0.7]
        gy = [g for g in self.guides if g[0] == "y" and abs(g[1] - y) <= tol * 0.7]
        gx = min(gx, key=lambda g: abs(g[1] - x)) if gx else None
        gy = min(gy, key=lambda g: abs(g[1] - y)) if gy else None
        hit = self._on_outline(x, y)
        if hit and hit[0] <= tol:
            if not (gx or gy):
                return Snap(hit[1], hit[2], "outline")
            # an outline crossing a guide line: slide along the guide to the outline
            for g in (gx, gy):
                if g is None:
                    continue
                i = 0 if g[0] == "x" else 1
                lo, hi = self.a[:, i], self.b[:, i]
                cross = np.nonzero((lo - g[1]) * (hi - g[1]) <= 0)[0]
                if len(cross):
                    den = hi[cross] - lo[cross]
                    t = np.where(np.abs(den) > 1e-12, (g[1] - lo[cross]) / np.where(den == 0, 1, den), 0.5)
                    q = self.a[cross] + t[:, None] * (self.b[cross] - self.a[cross])
                    d = np.hypot(q[:, 0] - x, q[:, 1] - y)
                    n = int(d.argmin())
                    if d[n] <= tol:
                        return Snap(float(q[n, 0]), float(q[n, 1]), f"outline at {g[2]}")
            return Snap(hit[1], hit[2], "outline")
        ink = self._on_ink(x, y, tol)
        if ink and ink[0] <= tol:
            return Snap(ink[1], ink[2], "drawn line")
        if gx or gy:
            return Snap(gx[1] if gx else x, gy[1] if gy else y, " + ".join(g[2] for g in (gx, gy) if g))
        return None

    def feature_at(self, x: float, y: float, tol: float) -> Feature | None:
        """The straight edge or circle under the pointer."""
        best, bd = None, tol
        for ft in self.features:
            if ft.kind == "circle":
                d = abs(math.hypot(x - ft.centre[0], y - ft.centre[1]) - ft.radius)
            elif ft.kind == "loop":
                d = float(np.hypot(ft.outline[:, 0] - x, ft.outline[:, 1] - y).min())
            else:
                a, b = ft.pts
                t = np.clip(np.dot([x - a[0], y - a[1]], b - a) / max(1e-12, float(((b - a) ** 2).sum())), 0, 1)
                q = a + t * (b - a)
                d = math.hypot(x - q[0], y - q[1])
            if d <= bd:
                best, bd = ft, d
        return best


def to_grid(frame, x: float, y: float, step: float) -> Snap:
    """The nearest grid crossing (frame: layout.Frame; the grid runs through its origin)."""
    mm = np.round(frame.to_mm([[x, y]])[0] / step) * step
    px = frame.to_px([mm])[0]
    return Snap(float(px[0]), float(px[1]), "grid")


# ----------------------------------------------------------------------------- typed sizes
UNITS = {"": 1.0, "mm": 1.0, "cm": 10.0, "m": 1000.0, "um": 0.001, "µm": 0.001, "in": 25.4, "inch": 25.4,
         '"': 25.4, "ft": 304.8, "'": 304.8}
_NUM = r"\d+(?:\.\d*)?|\.\d+"
_TERM = re.compile(rf"\s*(?:({_NUM})\s+(?=\d+\s*/))?({_NUM})(?:\s*/\s*({_NUM}))?\s*(mm|cm|um|µm|inch|in|ft|m|\"|')?\s*",
                   re.IGNORECASE)


def parse_length(text: str) -> float | None:
    """A typed size in mm: "12.5", "12,5", "2 cm", "1 1/2 in", '3/8"', "20 + 1.5", "24 - 2x1.8".
    None if it can't be read or isn't above zero."""
    t = text.strip().lower().replace("×", "x").replace("*", "x").replace("−", "-").replace("ø", "")
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    if not t:
        return None
    total, sign, pos = 0.0, 1.0, 0
    while True:
        product = 1.0
        while True:
            m = _TERM.match(t, pos)
            if not m:
                return None
            whole, num, den, unit = m.groups()
            if den is not None and float(den) == 0:
                return None
            val = float(whole or 0) + float(num) / float(den or 1)
            product *= val * UNITS[(unit or "").lower()]
            pos = m.end()
            if pos < len(t) and t[pos] == "x":
                pos += 1
                continue
            break
        total += sign * product
        if pos >= len(t):
            break
        if t[pos] not in "+-":
            return None
        sign = 1.0 if t[pos] == "+" else -1.0
        pos += 1
    return total if total > 0 and math.isfinite(total) else None
