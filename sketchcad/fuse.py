"""Combine matched parts (see parts.py) into one solid.

Pushing each outline straight through and keeping the overlap gives boxy shapes: a domed band comes
out with square edges, a pebble with ridges. Here every part gets a shape that fits all its drawings
*and* rounds over the way they show:

- a part with an opening (band, loop, tag): columns through its main drawing. How the edge rounds
  over is read off the ends of the other drawings: the bottom of a ring's side view IS the cross
  section of the band there.
- any other part: the outline seen along one axis, carried along that axis and scaled at every
  level to the width and depth the other two drawings show there (an oval head with flared sides,
  a drop, a dome, a leaf).

Parts melt into each other with a small fillet, openings are cut, and nothing is left sticking out
of the drawn outlines. The solid is a distance field, so the mesh is always closed."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .parts import AXES, Drawing, Part, Reading, outline

SHAPES = ("auto", "box", "columns", "along x", "along y", "along z")


@dataclass
class Fused:
    verts: np.ndarray
    faces: np.ndarray
    field: np.ndarray           # mm, positive inside, [x, y, z]
    axes: list[np.ndarray]      # mm position of the samples along x, y, z
    methods: dict[str, str]
    off: dict[str, float]       # per drawing: share of the outline the model misses or adds
    notes: list[str] = field(default_factory=list)
    keep_open: list = field(default_factory=list)   # (axis number, 2D distance field) of each hole right through

    @property
    def step(self) -> float:
        return float(self.axes[0][1] - self.axes[0][0])


class _Grid:
    def __init__(self, size: dict, res: int):
        L = max(hi - lo for lo, hi in size.values())
        self.h = L / res
        self.a = {k: np.arange(lo - 3 * self.h, hi + 3.01 * self.h, self.h) for k, (lo, hi) in size.items()}

    def raster(self, loops, axes, over: int = 4) -> np.ndarray:
        """Signed distance (mm, + inside) of an even-odd set of outlines, [first axis, second axis]."""
        a, b = (self.a[k] for k in axes)
        img = np.zeros((len(a) * over, len(b) * over), np.uint8)
        S = 256
        polys = [np.round((np.stack([(p[:, 1] - b[0]) / self.h + .5, (p[:, 0] - a[0]) / self.h + .5], 1) * over - .5) * S).astype(np.int32)
                 for p in loops]
        if polys:
            cv2.fillPoly(img, polys, 1, shift=8)
        if not img.any():
            return np.full((len(a), len(b)), -1e3)
        big = max(img.shape)
        d = cv2.distanceTransform(img, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - img, cv2.DIST_L2, 5)
        d = np.clip(d - np.sign(d) * .5, -big, big) * self.h / over
        d = d.reshape(len(a), over, len(b), over).mean((1, 3))
        # close to the line, measure to the line itself: pixel steps would show as ripples
        pts, nrm = [], []
        for p in loops:
            q = np.vstack([p, p[:1]])
            seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
            s = np.r_[0, np.cumsum(seg)]
            t = np.linspace(0, s[-1], max(16, int(s[-1] / (self.h * .2))), endpoint=False)
            e = np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)
            tan = np.roll(e, -1, 0) - np.roll(e, 1, 0)
            n = np.stack([tan[:, 1], -tan[:, 0]], 1) / (np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12)
            pts.append(e); nrm.append(n)
        sizes = [len(q) for q in pts]
        pts, nrm = np.concatenate(pts), np.concatenate(nrm)
        i, j = np.nonzero(np.abs(d) < 2.5 * self.h)
        g = np.stack([a[i], b[j]], 1)
        dist, k = cKDTree(pts).query(g)
        off = np.abs(((g - pts[k]) * nrm[k]).sum(1))
        flat = dist - off < .15 * self.h        # beside a smooth stretch, not past a corner
        mag = np.where(flat, off, dist)
        side = np.sign(((g - pts[k]) * nrm[k]).sum(1))
        far = np.abs(d[i, j]) > .4 * self.h
        # which way the normal points on this loop: learn it from the samples whose side is certain
        owner = np.repeat(np.arange(len(loops)), sizes)[k]
        flip = np.array([np.sign((side * np.sign(d[i, j]))[far & (owner == q)].sum() or 1) for q in range(len(loops))])
        d[i, j] = np.where(far, np.sign(d[i, j]), side * flip[owner]) * mag
        return d


def _span(sd: np.ndarray, grid: np.ndarray, h: float):
    """For a drawing's distance field [u, level]: (seen, lo, hi) of the shape at every level."""
    ins = sd > 0
    ok, n, k = ins.any(0), len(grid), np.arange(sd.shape[1])
    i, j = ins.argmax(0), n - 1 - ins[::-1].argmax(0)
    def cross(a, b):
        va, vb = sd[a, k], sd[np.clip(b, 0, n - 1), k]
        return np.clip(va / np.maximum(va - vb, 1e-9), 0, 1) * h
    return ok, grid[i] - cross(i, i - 1), grid[j] + cross(j, j + 1)


def _fill(ok, *arrs):
    """Carry widths across levels where the part is hidden behind another one."""
    k = np.arange(len(ok))
    return [np.interp(k, k[ok], a[ok]) for a in arrs] if ok.any() else list(arrs)


def _smooth_max(a, b, r):
    if r <= 0:
        return np.maximum(a, b)
    h = np.clip(r - np.abs(a - b), 0, None) / r
    return np.maximum(a, b) + h * h * r * .25


def _roundness(sd: np.ndarray) -> float:
    """Overlap with the ellipse of the same spread: 1 for an ellipse, 0.85 for a box, less for the rest."""
    m = (sd > 0).astype(np.uint8)
    if m.sum() < 30:
        return 0.0
    M = cv2.moments(m, True)
    mu = np.array([[M["mu20"], M["mu11"]], [M["mu11"], M["mu02"]]]) / M["m00"]
    y, x = np.nonzero(m)
    q = np.stack([x - M["m10"] / M["m00"], y - M["m01"] / M["m00"]])
    r = (q * np.linalg.solve(mu + 1e-9 * np.eye(2), q)).sum(0)
    inside = int((r <= 4.0).sum())
    whole = np.pi * 4 * np.sqrt(max(np.linalg.det(mu), 0))
    return float(inside / max(len(r) + whole - inside, 1))


class Shaper:
    """Builds one part's distance field from its distance fields in up to three drawings."""

    def __init__(self, g: _Grid, part: Part, sds: dict[str, np.ndarray | None], hull: dict[str, np.ndarray],
                 ends: dict[str, tuple], holed: list[str], partly=()):
        self.g, self.p, self.sd, self.hull, self.ends, self.holed, self.partly = g, part, sds, hull, ends, holed, partly

    def _profile(self, axis: str, along: str, hidden: bool = False):
        """lo, hi of the part along `axis` at every level of `along`; None if no drawing shows it."""
        k = next(q for q, ax in AXES.items() if set(ax) == {axis, along})
        sd = self.sd.get(k)
        if sd is None:
            return None
        if AXES[k][0] != axis:
            sd = sd.T
        ok, lo, hi = _span(sd, self.g.a[axis], self.g.h)
        if not ok.any():
            return None
        if hidden:      # where its edge is another part's edge, it really carries on behind it
            full = self.hull[k] if AXES[k][0] == axis else self.hull[k].T
            _, flo, fhi = _span(full, self.g.a[axis], self.g.h)
            e = np.maximum(3 * self.g.h, .06 * (hi - lo).max())
            clear = ok & (np.abs(lo - flo) < e) & (np.abs(hi - fhi) < e)
            if clear.sum() > .2 * ok.sum():
                l2, h2 = _fill(clear, lo, hi)
                lo, hi = np.where(clear, lo, l2), np.where(clear, hi, h2)
                wide = max(2.0, .05 * len(lo))      # a band's width changes gradually: take out more wobble
                at = np.nonzero(ok)[0]
                room = np.minimum(np.arange(len(lo)) - at[0], at[-1] - np.arange(len(lo)))
                w = np.clip(room / (.12 * len(at)) - 1, 0, 1)       # the ends show how the band rounds over: keep those
                return tuple(w * self._calm(q, wide, .12) + (1 - w) * self._calm(q) for q in (lo, hi))
        return tuple(self._calm(q) for q in _fill(ok, lo, hi))

    @staticmethod
    def _calm(q, sigma=2.0, step=.03):
        """Iron what's left of the pen's wobble out of a width, keeping real steps."""
        s = nd.gaussian_filter1d(q, sigma, mode="nearest")
        jump = np.abs(nd.gaussian_filter1d(q, sigma, order=2, mode="nearest"))
        keep = nd.maximum_filter1d(jump, int(4 * sigma) | 1) > step * max(np.ptp(q), 1e-9)
        w = nd.gaussian_filter1d((~keep).astype(float), sigma)
        return q * (1 - w) + s * w

    def _box(self):
        out = None
        for k, ax in AXES.items():
            sd = self.sd.get(k)
            if sd is None:
                continue
            e = np.expand_dims(sd, "xyz".index(({"x", "y", "z"} - set(ax)).pop()))
            out = e if out is None else np.minimum(out, e)
        shown = {a for k, ax in AXES.items() if self.sd.get(k) is not None for a in ax}
        for a in "xyz":     # a direction no drawing of this part covers
            if a in self.p.lo and a not in shown:
                v = self.g.a[a]
                e = np.minimum(v - self.p.lo[a], self.p.hi[a] - v)
                out = np.minimum(out, e.reshape([-1 if b == a else 1 for b in "xyz"]))
        return np.broadcast_to(out, [len(self.g.a[a]) for a in "xyz"]).astype(np.float32)

    def along(self, axis: str):
        """The outline seen along `axis`, scaled at each level to the drawn width and depth there."""
        k = next(q for q, ax in AXES.items() if axis not in ax)
        u, v = AXES[k]
        O = self.sd.get(k)
        U, V, W = (self.g.a[a] for a in (u, v, axis))
        pu, pv = self._profile(u, axis), self._profile(v, axis)
        if pu is None and pv is None:
            return None
        lo, hi = self.p.lo, self.p.hi
        own = {}
        if O is not None:       # the carried outline's own extent, so that it is scaled to fit exactly
            for a, sd in ((u, O), (v, O.T)):
                ok, l_, h_ = _span(sd, self.g.a[a], self.g.h)
                if ok.any():
                    own[a] = (l_[ok].min(), h_[ok].max())
        def frame(p, a):
            e0, e1 = own.get(a, (lo[a], hi[a]))
            c0, r0 = (e0 + e1) / 2, max((e1 - e0) / 2, 1e-6)
            return None if p is None else ((p[0] + p[1]) / 2, np.maximum((p[1] - p[0]) / 2, 1e-3)), c0, r0
        fu, cu, ru = frame(pu, u)
        fv, cv_, rv = frame(pv, v)
        if fu is None:
            fu = (np.full(len(W), cu), ru * fv[1] / rv)
        if fv is None:
            fv = (np.full(len(W), cv_), rv * fu[1] / ru)
        if O is None:       # nobody drew this side of it: round
            uu, vv = np.meshgrid((U - cu) / ru, (V - cv_) / rv, indexing="ij")
            O = (1 - np.hypot(uu, vv)) * min(ru, rv)
        # sample the outline at the positions each level maps back to
        h = self.g.h
        iu = ((U[:, None] - fu[0]) / fu[1] * ru + cu - U[0]) / h       # [u, level]
        iv = ((V[:, None] - fv[0]) / fv[1] * rv + cv_ - V[0]) / h
        out = np.empty((len(U), len(V), len(W)), np.float32)
        O32 = np.asarray(O, np.float32)
        for w in range(len(W)):
            mx = np.broadcast_to(iv[None, :, w], (len(U), len(V))).astype(np.float32)
            my = np.broadcast_to(iu[:, None, w], (len(U), len(V))).astype(np.float32)
            s = min(fu[1][w] / ru, fv[1][w] / rv, 1.0)
            out[:, :, w] = cv2.remap(O32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-9) * s
        out = np.moveaxis(out, [0, 1, 2], ["xyz".index(u), "xyz".index(v), "xyz".index(axis)])
        return np.minimum(out, self._box())

    def columns(self, main: str):
        """Columns through the main drawing; edges round over as the other drawings' ends show."""
        u, v = AXES[main]
        w = ({"x", "y", "z"} - {u, v}).pop()
        g, h = self.g, self.g.h
        U, V, W = g.a[u], g.a[v], g.a[w]
        F = self.sd[main]
        pv, pu = self._profile(w, v, True), self._profile(w, u, True)       # extent along w at each v, each u
        if pu is None and pv is None:
            return None
        solid = nd.binary_fill_holes(F > 0)
        hole = solid & ~(F > 0)
        near = nd.distance_transform_edt(solid) * h - h / 2
        dhole = nd.distance_transform_edt(~hole) * h if hole.any() else np.full(F.shape, 1e9)
        # distance to the outer edge: exact beside it, evened out further in
        mix = np.clip(near / (2 * h) - .5, 0, 1) * (near < 1e8)
        mix = np.where(dhole < 3 * h, 1.0, mix)
        soft = nd.gaussian_filter(np.where(solid, near, F), 1.5)
        do = np.where(F > 0, (1 - mix) * F + mix * soft, F)
        # local thickness: from the outer edge to the opening, or across
        if hole.any():
            dh = nd.distance_transform_edt(~hole) * h
            t = np.where(F > 0, do + dh, 0)
            t = np.minimum(t, 2 * nd.maximum_filter(np.minimum(do, dh) * (F > 0), int(max(3, 2 * np.median(t[F > 0]) / h))) + h)
        else:
            t = np.where(F > 0, nd.maximum_filter(do, int(max(3, np.max(do) / h))), 0)
        wt = nd.gaussian_filter((F > 0).astype(float), 2)
        t = np.maximum(np.where(F > 0, nd.gaussian_filter(t, 2) / np.maximum(wt, .05), 1), 2 * h)
        gu, gv = np.gradient(nd.gaussian_filter(np.where(solid, near, -nd.distance_transform_edt(~solid) * h), 2))
        n = np.hypot(gu, gv) + 1e-9
        nu, nv = -gu / n, -gv / n
        c = (self.p.lo[w] + self.p.hi[w]) / 2
        us, vs = np.nonzero((F > 0).any(1))[0], np.nonzero((F > 0).any(0))[0]
        K = np.arange(33) / 32
        halves = []
        for sgn in (1, -1):
            prof = {}
            for a, p in ((u, pu), (v, pv)):
                prof[a] = None if p is None else np.maximum((p[1] - c) if sgn > 0 else (c - p[0]), 0)
            Q, wq, widths = [], [], {}
            for a, along, idx, nn, e in ((u, U, us, nu, 0), (v, V, vs, nv, 1)):
                arr = prof[a]
                if arr is None:
                    continue
                k = next(q for q, ax in AXES.items() if set(ax) == {a, w})
                j = 2 * AXES[k].index(a)
                line = (lambda s: F[s, :]) if a == u else (lambda s: F[:, s])
                tl = (lambda s: t[s, :]) if a == u else (lambda s: t[:, s])
                b = arr.copy()
                for end, s0, dirn in ((0, idx[0], 1), (1, idx[-1], -1)):
                    on = line(s0 + dirn) > 0
                    tt = float(np.median(tl(s0 + dirn)[on])) if on.any() else h * 4
                    edge = self.p.lo[a] if end == 0 else self.p.hi[a]
                    if self.ends.get(k, (True,) * 4)[j + end]:
                        q = np.maximum.accumulate(np.interp(edge + dirn * K * tt, along, arr))
                        Q.append(q / max(q[-1], 1e-6))
                        wq.append(np.clip(nn * (-1 if end == 0 else 1), 0, 1) ** 2)
                    # past where the rounding is done, that is the width; don't apply it twice
                    i1 = int(np.clip(s0 + dirn * tt / h, 0, len(b) - 1))
                    sl = slice(0, i1) if end == 0 else slice(i1, len(b))
                    b[sl] = np.maximum(arr[i1], arr[sl])
                widths[a] = b
            lim = [prof[a][:, None] if a == u else prof[a][None, :] for a in prof if prof[a] is not None]
            wid = [widths[a][:, None] if a == u else widths[a][None, :] for a in widths]
            cap = np.broadcast_to(lim[0] if len(lim) == 1 else np.minimum(*lim), F.shape)
            top = np.broadcast_to(wid[0] if len(wid) == 1 else np.minimum(*wid), F.shape)
            if Q:
                wq = np.array(wq) + 1e-4
                wq = nd.gaussian_filter(wq, (0, 3, 3)); wq /= wq.sum(0)
                s = np.clip(do / t, 0, 1)
                p = sum(wq[i] * np.interp(s, K, Q[i]) for i in range(len(Q)))
            else:
                p = 1.0
            D = np.minimum(top * p, cap)
            for _ in range(6):      # stretch columns until every drawn width is reached
                for a in prof:
                    if prof[a] is None:
                        continue
                    ax = 1 if a == u else 0
                    have = np.where(F > 0, D, 0).max(ax)
                    r = nd.gaussian_filter1d(np.clip(prof[a] / np.maximum(have, 1e-6), 1, 1.4), 1.5)
                    D = np.minimum(D * (r[:, None] if a == u else r[None, :]), cap)
            # squared heights run straight into a rounded edge, so they can be evened out right up to it
            m = (F > 0).astype(float)
            sg = max(1.6, .01 * max(F.shape))
            even = nd.gaussian_filter(np.where(F > 0, D, 0) ** 2, sg) / np.maximum(nd.gaussian_filter(m, sg), .05)
            inner = np.clip(np.minimum(do, dhole + 3 * h) / (2 * h) - .5, 0, 1)
            halves.append(np.where(F > 0, inner * np.sqrt(even) + (1 - inner) * D, 0))
        # carry the heights on past the edge: where the solid ends sideways is for the outline to say
        out_ = nd.distance_transform_edt(F <= 0, return_distances=False, return_indices=True)
        D1, D0 = (halves[i][tuple(out_)][:, :, None] for i in (0, 1))
        def col(D, H):      # height difference -> roughly the distance to the slanted surface
            gx, gy = np.gradient(D[:, :, 0], h)
            return (D - H) / np.sqrt(1 + np.minimum(nd.gaussian_filter(gx * gx + gy * gy, 1), 25))[:, :, None]
        f = np.minimum(col(D1, W[None, None] - c), col(D0, c - W[None, None]))
        f = np.minimum(f, np.where(F > 0, np.maximum(F, 0), F)[:, :, None])
        f = np.moveaxis(f, [0, 1, 2], ["xyz".index(u), "xyz".index(v), "xyz".index(w)])
        return f.astype(np.float32)

    def build(self, how: str = "auto"):
        if how == "auto":
            how = self.choose()
        f = None
        if how == "columns" or how.startswith("columns:"):
            main = how.split(":")[1] if ":" in how else (self.holed or [k for k in ("front", "top", "side") if self.sd.get(k) is not None])[0]
            f = self.columns(main) if self.sd.get(main) is not None else None
        elif how.startswith("along "):
            f = self.along(how[-1])
        if f is None:
            how, f = "box", self._box()
        return f, how

    def choose(self) -> str:
        if self.holed:
            return f"columns:{self.holed[0]}"
        seen = [k for k in AXES if self.sd.get(k) is not None]
        rd = {k: _roundness(self.sd[k]) for k in seen}
        self.rd = rd
        if len(seen) < 2:
            return "box"
        if max(rd.values()) < 0.9 and len(seen) == 3:
            return "box"
        if len(seen) == 2:      # the missing drawing decides nothing: assume it is round that way
            missing = next(k for k in AXES if k not in seen)
            u, v = (self.p.hi[a] - self.p.lo[a] for a in AXES[missing])
            if max(rd.values()) < 0.9 and max(u, v) > 1.25 * min(u, v):
                return "box"        # clearly wider than deep: a bar, not a round post
            if max(rd.values()) < 0.9:
                return "along " + ({"x", "y", "z"} - set(AXES[missing])).pop()
        # carry the roundest outline; when several are round, along the longest side
        size = {a: self.p.hi[a] - self.p.lo[a] for a in self.p.lo}
        L = max(size.values())
        best = max(seen, key=lambda k: min(rd[k], .97) - .1 * (k in self.partly) + .08 * size[({"x", "y", "z"} - set(AXES[k])).pop()] / L)
        return "along " + ({"x", "y", "z"} - set(AXES[best])).pop()


def _complete(sd: np.ndarray, loops: list[np.ndarray], h: float):
    """A round part partly hidden behind another (a band behind its bezel): carry its circle on
    underneath. sd: the visible piece, loops: its outlines."""
    own = np.concatenate(loops)
    if len(own) < 30:
        return sd
    # its outside only: the points near the convex hull
    ch = cv2.convexHull(own.astype(np.float32))
    size = np.ptp(own, 0).max()
    own = own[[abs(cv2.pointPolygonTest(ch, (float(x), float(y)), True)) < .025 * size for x, y in own]]
    if len(own) < 20:
        return sd
    c = own.mean(0)
    A = np.c_[own[:, 0] - c[0], own[:, 1] - c[1]]
    best, hit = None, 0
    rng = np.random.default_rng(0)
    tol = max(1.2 * h, .012 * np.ptp(own, 0).max())
    for _ in range(150):        # circle through three points that most of the outline agrees with
        q = A[rng.choice(len(A), 3, replace=False)]
        M = np.c_[2 * q, np.ones(3)]
        if abs(np.linalg.det(M)) < 1e-6:
            continue
        x, y, k = np.linalg.solve(M, (q ** 2).sum(1))
        R = np.sqrt(max(k + x * x + y * y, 0))
        n = (np.abs(np.hypot(A[:, 0] - x, A[:, 1] - y) - R) < tol).mean()
        if n > hit and R < .7 * size:
            best, hit = (x + c[0], y + c[1], R), n
    if hit < .55:
        return sd
    for _ in range(3):      # settle it on all the points that agree
        e = np.hypot(own[:, 0] - best[0], own[:, 1] - best[1]) - best[2]
        q = own[np.abs(e) < 1.5 * tol] - c
        x, y, k = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q ** 2).sum(1), rcond=None)[0]
        best = (x + c[0], y + c[1], float(np.sqrt(max(k + x * x + y * y, 1e-9))))
    off = np.abs(np.hypot(own[:, 0] - best[0], own[:, 1] - best[1]) - best[2])
    return best, sd, bool((off < .03 * size).mean() > .9)


def _pinches() -> np.ndarray:
    """For each of the 256 in/out patterns of a cell's corners: does the solid (or the space around
    it) only hang together there by an edge or a point? Such spots make a mesh that isn't a solid."""
    near = [[b for b in range(8) if bin(a ^ b).count("1") == 1] for a in range(8)]
    bad = np.zeros(256, bool)
    for c in range(256):
        for want in (1, 0):
            left = {k for k in range(8) if (c >> k & 1) == want}
            if left:
                todo = [left.pop()]
                while todo:
                    for b in near[todo.pop()]:
                        if b in left:
                            left.discard(b); todo.append(b)
                bad[c] |= bool(left)
    return bad


def solid_field(f: np.ndarray) -> np.ndarray:
    """Close the pinch points in a distance field with the least possible change."""
    f = np.where(f == 0, 1e-7, f).astype(np.float32)
    bad = _pinches()
    off = np.array([(k & 1, k >> 1 & 1, k >> 2 & 1) for k in range(8)])
    eps = 1e-3 * max(float(np.abs(f).max()), 1e-6)
    for it in range(60):
        s = (f > 0).astype(np.uint8)
        c = np.zeros(tuple(n - 1 for n in f.shape), np.uint8)
        for k, o in enumerate(off):
            c |= s[tuple(slice(o[d], f.shape[d] - 1 + o[d]) for d in range(3))] << k
        q = np.argwhere(bad[c])
        if not len(q):
            break
        at = q[:, None] + off[None]
        v = f[at[..., 0], at[..., 1], at[..., 2]]
        # flip the corner nearest the surface; if that keeps going round, only ever add metal
        w = np.abs(v) if it < 25 else np.where(v < 0, -v, np.inf)
        at = at[np.arange(len(q)), w.argmin(1)]
        at = np.unique(at, axis=0)
        old = f[at[:, 0], at[:, 1], at[:, 2]]
        f[at[:, 0], at[:, 1], at[:, 2]] = np.where(old > 0, -eps, eps)
    return f


def surface_nets(f: np.ndarray, axes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Closed triangle mesh of f = 0 (positive inside), one vertex per boundary cell."""
    f = solid_field(f)
    s = f > 0
    c = np.zeros(tuple(n - 1 for n in f.shape), np.int8)
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    def at(a, o):
        return a[tuple(slice(o[d], a.shape[d] - 1 + o[d]) for d in range(3))]
    for o in corners:
        c += at(s, o)
    cell = (c > 0) & (c < 8)
    idx = np.full(c.shape, -1, np.int64)
    idx[cell] = np.arange(cell.sum())
    p0 = np.argwhere(cell)
    vals = np.stack([at(f, o)[cell] for o in corners], 1)
    acc, cnt = np.zeros((len(p0), 3)), np.zeros(len(p0))
    for a, ca in enumerate(corners):
        for b, cb in enumerate(corners):
            if b > a and sum(abs(x - y) for x, y in zip(ca, cb)) == 1:
                va, vb = vals[:, a], vals[:, b]
                m = (va > 0) != (vb > 0)
                t = np.where(m, va / np.where(m, va - vb, 1), 0)
                acc += m[:, None] * (np.array(ca) + t[:, None] * (np.array(cb) - np.array(ca)))
                cnt += m
    v = p0 + acc / cnt[:, None]
    faces = []
    for d in range(3):
        e1, e2 = [(1, 2), (2, 0), (0, 1)][d]
        sl0, sl1 = [slice(1, -1)] * 3, [slice(1, -1)] * 3
        sl0[d], sl1[d] = slice(0, -1), slice(1, None)
        A, B = s[tuple(sl0)], s[tuple(sl1)]
        for want in (True, False):
            q = np.argwhere(A & ~B if want else ~A & B)
            if not len(q):
                continue
            q = q + [0 if k == d else 1 for k in range(3)]
            def cid(o1, o2):
                r = q.copy(); r[:, e1] -= o1; r[:, e2] -= o2
                return idx[r[:, 0], r[:, 1], r[:, 2]]
            Q = np.stack([cid(1, 1), cid(0, 1), cid(0, 0), cid(1, 0)], 1)
            if not want:
                Q = Q[:, ::-1]
            # split each quad along its shorter diagonal
            d1 = np.linalg.norm(v[Q[:, 0]] - v[Q[:, 2]], axis=1)
            d2 = np.linalg.norm(v[Q[:, 1]] - v[Q[:, 3]], axis=1)
            Q = np.where((d1 <= d2)[:, None], Q, np.roll(Q, -1, 1))
            faces += [Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]
    h = np.array([a[1] - a[0] for a in axes])
    return v * h + [a[0] for a in axes], np.concatenate(faces).astype(np.int64)


def fuse(r: Reading, res: int = 160, blend: float | None = None, shapes: dict[str, str] | None = None,
         progress=None) -> Fused:
    """Build the solid. res: samples across the longest side. blend: fillet where parts meet (mm).
    shapes: part name -> one of SHAPES to overrule the automatic choice."""
    g, h = _Grid(r.size, res), None
    h = g.h
    shapes = shapes or {}
    L = max(hi for _, hi in r.size.values())
    blend = 0.02 * L if blend is None else blend
    through = {k: [o.region for o in r.openings if o.kind == k and r.clear(o)] for k in r.drawings}
    # every drawing's whole outline, minus what you can see through
    hull = {k: g.raster(outline(d, [i for i in d.regions if i not in through[k]]), AXES[k]) for k, d in r.drawings.items()}
    body, methods, notes = None, {}, []
    fields = []
    for j, p in enumerate(r.parts):
        if progress:
            progress(f"Shaping {p.name.lower()}")
        sds, ends, partly = {}, {}, set()
        for k, d in r.drawings.items():
            ids = p.seen.get(k)
            if not ids:
                sds[k] = None
                continue
            loops = outline(d, ids, open_=through[k], join=True)
            sd = g.raster(loops, AXES[k])
            got = _complete(sd, loops, h) if len(d.regions) > 1 and loops else sd
            if isinstance(got, tuple):
                (x, y, R), sd, neat = got
                A, B = np.meshgrid(g.a[AXES[k][0]], g.a[AXES[k][1]], indexing="ij")
                disc = R - np.hypot(A - x, B - y)
                # only under other parts, and never into an opening
                t = max(h, .03 * R)     # slivers along the edge are only the hand's wobble
                new = (disc > t) & (sd < -t)
                hidden = new & (hull[k] > 0)
                # what's missing must lie under other parts (or in the part's own opening), not on bare paper
                through_it = (hull[k] <= 0) & nd.binary_fill_holes(hull[k] > 0) & new
                if hidden.sum() + through_it.sum() >= .93 * new.sum():
                    sd = np.maximum(sd, np.minimum(disc, hull[k]))
                    if neat and through[k]:     # a ring's outside: the true circle, all the way round
                        inner = g.raster(outline(d, through[k]), AXES[k])
                        sd = np.minimum(disc, -inner)
                        hull[k] = np.maximum(hull[k], sd)
                    if hidden.sum() > .02 * (sd > 0).sum():
                        partly.add(k)
            sds[k] = sd
            seen = [d.regions[i] for i in ids]
            lo, hi = np.min([q.lo for q in seen], 0), np.max([q.hi for q in seen], 0)
            ends[k] = tuple(any(q.open_ends[e] and abs((q.lo if e % 2 == 0 else q.hi)[e // 2] - (lo if e % 2 == 0 else hi)[e // 2]) < 2 * h
                                for q in seen) for e in range(4))
        holed = [o.kind for o in r.openings if o.parent == j and r.clear(o) and sds.get(o.kind) is not None]
        # a loop drawn as a ring around an opening shared with a neighbour counts too
        f, how = Shaper(g, p, sds, hull, ends, holed, partly).build(shapes.get(p.name, "auto"))
        methods[p.name] = how
        for o in r.openings:        # drilled through this part only
            if o.parent == j and o.through and not r.clear(o):
                sd = g.raster(outline(r.drawings[o.kind], [o.region]), AXES[o.kind])
                f = np.minimum(f, -np.expand_dims(sd, "xyz".index(({"x", "y", "z"} - set(AXES[o.kind])).pop())))
        fields.append(f)
        body = f if body is None else _smooth_max(body, f, blend)
    for k, sd in hull.items():
        ax = "xyz".index(({"x", "y", "z"} - set(AXES[k])).pop())
        # the base drawing's outline rules; the others disagree with it by a pen's width here and there
        body = np.minimum(body, np.expand_dims(sd + (.35 * h if k == r.base else max(.35 * h, .012 * L)), ax))
    for o in r.openings:
        if o.through:
            continue
        d = r.drawings[o.kind]
        sd = g.raster(outline(d, [o.region]), AXES[o.kind])
        a = ({"x", "y", "z"} - set(AXES[o.kind])).pop()
        p = r.parts[o.parent]
        face = p.hi[a]
        dep = g.a[a] - (face - o.depth)
        cut = np.minimum(np.expand_dims(sd, "xyz".index(a)), dep.reshape([-1 if b == a else 1 for b in "xyz"]))
        body = np.minimum(body, -cut)
    if progress:
        progress("Making the surface")
    body = np.asarray(body, np.float32)
    for ax in range(3):
        for e in (0, -1):
            sl = [slice(None)] * 3; sl[ax] = e
            body[tuple(sl)] = np.minimum(body[tuple(sl)], -h)
    lab, n = nd.label(body > 0)
    if n > 1:       # crumbs from the drawing's pixels
        vol = np.bincount(lab.ravel())[1:]
        for i in np.nonzero(vol < .002 * vol.max())[0]:
            body[lab == i + 1] = -h
        n = int((vol >= .002 * vol.max()).sum())
        if n > 1:
            notes.append(f"The model is in {n} separate pieces: some parts don't touch.")
    if not (body > 0).any():
        raise ValueError("The drawings don't overlap anywhere, so there is no solid. Check which is front, side and top.")
    axes = [g.a[a] for a in "xyz"]
    v, f = surface_nets(body, axes)
    off = {}
    for k, sd in hull.items():
        sil = (body > 0).any("xyz".index(({"x", "y", "z"} - set(AXES[k])).pop()))
        want = sd > 0
        edge = (sil ^ want) & (np.abs(sd) > .75 * h)
        for o in r.openings:    # a hole drilled through one part may or may not show what lies behind it
            if o.kind == k and o.through and not r.clear(o):
                edge &= g.raster(outline(r.drawings[k], [o.region]), AXES[k]) < -h
        off[k] = float(edge.sum() / max(1, want.sum()))
    clear = [("xyz".index(({"x", "y", "z"} - set(AXES[o.kind])).pop()),
              g.raster(outline(r.drawings[o.kind], [o.region]), AXES[o.kind]).astype(np.float32)) for o in r.openings if r.clear(o)]
    return Fused(v, f, body, axes, methods, off, notes, clear)
