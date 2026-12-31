"""Make a fused solid castable: thicken what is too thin, fill trapped hollows, report the rest.

Works on the distance field from fuse.py, where growing a thin wire is just adding metal around its
middle, so nothing needs remodelling by hand. The default minimum of 0.8 mm for walls follows
common casting-house guidelines (0.5 mm for claws and small bezels)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as nd

from .fuse import Fused, surface_nets


@dataclass
class CastReport:
    min_wall: float
    thin_mm: float = 0.0        # thinnest place that was found (0 = nothing too thin)
    thickened: float = 0.0      # mm^3 of metal added
    hollows: int = 0
    pieces: int = 1
    thickest: float = 0.0       # mm; heavy sections shrink and go porous
    thickest_at: tuple = (0., 0., 0.)
    volume: float = 0.0
    size: tuple = (0., 0., 0.)
    notes: list[tuple[str, str]] = field(default_factory=list)      # (level, text): ok, warning, error

    @property
    def ok(self) -> bool:
        return not any(l == "error" for l, _ in self.notes)


def _depth(f: np.ndarray, h: float) -> np.ndarray:
    """Depth below the surface (mm), finer than the grid."""
    return nd.distance_transform_edt(f > 0) * h - .5 * h * (f > 0)


def _thin(f, h, min_wall):
    """(mask of the places thinner than min_wall, their middle, depth below the surface, how thin in mm)"""
    r, solid, D = min_wall / 2, f > 0, _depth(f, h)
    core = D >= r - .25 * h
    reach = nd.distance_transform_edt(~core) * h if core.any() else np.full(f.shape, 1e3)
    # out of reach of any ball min_wall across. An ordinary outside corner is within about 1.4 r.
    thin = solid & (reach > 1.6 * r + h)
    lab, n = nd.label(thin, np.ones((3, 3, 3)))
    if n:
        count = np.bincount(lab.ravel())[1:]
        thin = np.isin(lab, np.nonzero(count * h ** 3 > (.6 * min_wall) ** 3)[0] + 1)
    ridge = thin & (D >= nd.maximum_filter(D, 3) - .3 * h)
    return thin, ridge, D, float(max(h, 2 * np.percentile(D[ridge], 15))) if ridge.any() else min_wall


def make_castable(m: Fused, min_wall: float = 0.8, thicken: bool = True) -> tuple[Fused, CastReport]:
    """Thickening never grows into the holes that go right through: a ring keeps its finger size."""
    h, f = m.step, m.field.copy()
    rep = CastReport(min_wall)
    # hollows no investment or metal can reach
    lab, n = nd.label(f <= 0)
    outside = lab[0, 0, 0]
    if n > 1:
        shut = (lab > 0) & (lab != outside)
        rep.hollows = n - 1
        f[shut] = np.maximum(f[shut], h)
        rep.notes.append(("ok", f"Filled {n - 1} closed hollow{'s' * (n > 2)} that nothing could drain from."))
    r = min_wall / 2
    solid = f > 0
    thin, ridge, D, how_thin = _thin(f, h, min_wall)
    if thin.any():
        rep.thin_mm = how_thin
        if thicken:
            # push the surface out by what is missing, spread evenly, so the shape stays as drawn
            away, near = nd.distance_transform_edt(~ridge, return_indices=True)
            w = np.clip(2 - away * h / r, 0, 1)
            lack = np.clip(r - D, 0, r)[tuple(near)]
            sig = max(2.0, r / h)
            lack = nd.gaussian_filter(lack * w, sig) / np.maximum(nd.gaussian_filter(w, sig), .05) * nd.gaussian_filter(w, 1.0)
            dist = np.where(np.abs(f) < 1.5 * h, f, _depth(f, h) - (nd.distance_transform_edt(~solid) * h - .5 * h) * ~solid)
            fat = dist + lack * 1.1
            fat = np.where(lack > .02 * r, fat, -np.inf)
            for ax, sd in m.keep_open:
                fat = np.minimum(fat, -np.expand_dims(sd, ax))
            for ax in range(3):         # typed overall sizes stay as typed; a flat piece may still grow
                lo, hi = m.verts[:, ax].min(), m.verts[:, ax].max()
                if hi - lo > 4 * min_wall:
                    x = m.axes[ax]
                    fat = np.minimum(fat, np.minimum(x - lo, hi - x).reshape([-1 if q == ax else 1 for q in range(3)]))
            before = solid.sum()
            f = np.where(np.isfinite(fat) & (fat > f), fat, f).astype(f.dtype)
            for ax in range(3):         # the grid leaves room; never touch its border
                for e in (0, -1):
                    sl = [slice(None)] * 3; sl[ax] = e
                    f[tuple(sl)] = np.minimum(f[tuple(sl)], -h)
            rep.thickened = float(((f > 0).sum() - before) * h ** 3)
            rep.notes.append(("ok", f"Thickened places as thin as {rep.thin_mm:.1f} mm to {min_wall:g} mm "
                                    f"(added {rep.thickened:.0f} mm³)."))
            left, _, _, mm = _thin(f, h, min_wall)
            if left.any() and mm < .8 * min_wall:
                rep.notes.append(("warning", f"A few places are still about {mm:.1f} mm thick: there was no room to thicken "
                                             "them inside the drawn size or beside a hole."))
        else:
            rep.notes.append(("warning", f"Some places are only about {rep.thin_mm:.1f} mm thick; casting needs {min_wall:g} mm."))
    lab, n = nd.label(f > 0)
    if n > 1:
        vol = np.bincount(lab.ravel())[1:]
        rep.pieces = int((vol > .002 * vol.max()).sum())
        if rep.pieces > 1:
            rep.notes.append(("error", f"The model is in {rep.pieces} separate pieces. Draw the parts touching or overlapping."))
    D = _depth(f, h)
    k = np.unravel_index(D.argmax(), D.shape)
    rep.thickest, rep.thickest_at = float(2 * D[k]), tuple(float(m.axes[a][k[a]]) for a in range(3))
    typical = 2 * float(np.median(D[(D >= nd.maximum_filter(D, 3)) & (f > 0)]))
    where = _where(rep.thickest_at, m)
    if rep.thickest > 5:
        rep.notes.append(("warning", f"The {where} is {rep.thickest:.1f} mm of solid metal. Over about 5 mm castings can turn "
                                     "porous: feed the sprue there, or hollow it."))
    else:
        rep.notes.append(("ok", f"Attach the sprue at the {where}, the heaviest place ({rep.thickest:.1f} mm)"
                                + (", well over the rest." if rep.thickest > 2 * typical else ".")))
    v, t = surface_nets(f, m.axes)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    rep.volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
    rep.size = tuple(float(x) for x in np.ptp(v, 0))
    return Fused(v, t, f, m.axes, m.methods, m.off, m.notes, m.keep_open), rep


def _where(p, m: Fused) -> str:
    out = []
    for a, (lo, hi) in ((2, ("bottom", "top")), (0, ("left", "right")), (1, ("front", "back"))):
        ax = m.axes[a]
        t = (p[a] - ax[0]) / (ax[-1] - ax[0])
        if t < .33:
            out.append(lo)
        elif t > .67:
            out.append(hi)
    return " ".join(out[:2]) or "middle"
