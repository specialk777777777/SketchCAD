"""Puffed (inflated) drawings: one outline becomes a rounded, organic body.

A leaf, a heart, a petal or a pebble has no straight sides for front/side/top views to cut, so
the visual hull of a few views comes out boxy. Instead a view can *puff*: its outline is blown up
like a cushion, thickest where it is furthest from the edge. The height over each point follows
how far that point is from the outline:

    full    a fuller cushion: rises faster at the edge, then flattens
    soft    a gentle parabola: a thinner, softer edge, like a leaf or a petal
    rim     flat on top, its rim rounded over `puff_edge` mm (0 = half the thickness: a pillow)

For full and soft, `puff_edge` > 0 makes the dome rise over that width and stay flat beyond
it; 0 domes all the way to the middle. The heights are fitted with a smooth
B-spline surface, so the result is a true CAD surface (STEP keeps it) rather than a mesh: the
surface is extruded down into a slab, cut at the drawing's plane and to the outline, and
mirrored for the back (or left flat, `puff_side` = "front": a flat-backed pendant or cabochon).
"""
from __future__ import annotations

import cv2
import numpy as np
import cadquery as cq

PUFF_PROFILES = ("full", "soft", "rim")
PUFF_SIDES = ("both", "front")


def _profile(t: np.ndarray, kind: str) -> np.ndarray:
    """Height fraction 0..1 for distance fraction t (0 at the outline, 1 at the top). Outside the
    outline (t < 0) the curve carries on down in a straight line, so the outline's walls cut the
    surface cleanly. "soft": a parabola. "full": a fuller cushion that rises faster at the edge."""
    p = 3.0 if kind == "full" else 2.0
    a = np.clip(t, 0, 1)
    f = 1 - (1 - a) ** p
    return np.where(t >= 0, f, p * t)


def signed_distance(outlines_mm, res: float, margin: float):
    """Signed distance (mm, + inside) to the outline on a regular grid. Returns (sd, x0, y0, res)."""
    allp = np.concatenate([o for o, _ in outlines_mm])
    lo, hi = allp.min(0) - margin, allp.max(0) + margin
    nx, ny = (np.ceil((hi - lo) / res).astype(int) + 1)
    mask = np.zeros((ny, nx), np.uint8)
    to_px = lambda p: np.round((p - lo) / res * (1 << 3)).astype(np.int32).reshape(-1, 1, 2)
    for outer, holes in outlines_mm:
        cv2.fillPoly(mask, [to_px(outer)], 1, cv2.LINE_8, 3)
        for h in holes:
            cv2.fillPoly(mask, [to_px(h)], 0, cv2.LINE_8, 3)
    din = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dout = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sd = (np.where(mask > 0, din - 0.5, -(dout - 0.5))) * res
    return sd, lo[0], lo[1], res


def puff_solid(pv, warnings: list[str]) -> cq.Shape:
    """The puffed body of a view, in model coordinates."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TColgp import TColgp_Array2OfPnt
    from .geometry import AXIS_VEC
    v = pv.view
    right, up, nrm = (AXIS_VEC[a] for a in pv.frame)
    out = np.cross(right, up)                  # toward the viewer: "front" of the drawing
    total = float(v.puff)
    H = total / 2 if v.puff_side == "both" else total
    allp = np.concatenate([o for o, _ in pv.outlines_mm])
    size = float(np.ptp(allp, 0).max())
    res = max(size / 500.0, 0.005)
    sd, x0, y0, res = signed_distance(pv.outlines_mm, res, margin=0.08 * size + 4 * res)
    # The distance has a crease along the outline's middle line (its "spine"); a blur of a few
    # percent of the size rounds it over so the dome reads as one smooth surface.
    sd = cv2.GaussianBlur(sd.astype(np.float32), (0, 0), max(1.2, 0.015 * size / res)).astype(float)
    D = float(v.puff_edge) if (v.puff_edge > 0 and v.puff_profile != "rim") else float(sd.max())
    if D <= 0:
        raise ValueError("the outline has no inside to puff")
    # A sliver of edge (e) keeps the outline's walls crossing the surface cleanly instead of
    # grazing it, which the CAD kernel can't always resolve.
    e = max(0.004, 0.01 * H)
    z = e + H * _profile(sd / D, v.puff_profile)
    # Fit a smooth surface through a coarser grid of the heights.
    ny, nx = z.shape
    k = max(1, int(round(max(nx, ny) / 60)))
    zs = z[::k, ::k]
    gy, gx = zs.shape
    arr = TColgp_Array2OfPnt(1, gx, 1, gy)
    for i in range(gx):
        for j in range(gy):
            arr.SetValue(i + 1, j + 1, gp_Pnt(x0 + i * k * res, y0 + j * k * res, float(zs[j, i])))
    fit = GeomAPI_PointsToBSplineSurface(arr, 3, 5, GeomAbs_C2, max(0.003, 0.004 * H))
    face = BRepBuilderAPI_MakeFace(fit.Surface(), 1e-6).Face()
    big = 4 * H + 2
    under = cq.Shape.cast(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, -big)).Shape())   # below the top

    from OCP.gp import gp_Trsf
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform

    def tf(shape, M):
        t = gp_Trsf()
        t.SetValues(*[float(x) for x in np.hstack([M, np.zeros((3, 1))]).reshape(-1)])
        return cq.Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, t, True).Shape())

    if v.puff_side == "both":
        over = tf(under, np.diag([1.0, 1.0, -1.0]))                                   # above the back
    else:
        over = cq.Solid.makeBox(nx * res + 2, ny * res + 2, big, cq.Vector(x0 - 1, y0 - 1, 0))
    # the outline, straight through (local coords: x right, y up, z toward the viewer)
    from .geometry import _outline_wire
    px = 0.5 * (pv.umap.mean_scale() + pv.vmap.mean_scale())
    X, Y = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    walls = []
    for outer, holes in pv.outlines_mm:
        ow = _outline_wire(outer, v, X, Y, px, pv)
        iws = [_outline_wire(h, v, X, Y, px, pv) for h in holes]
        off = cq.Vector(0, 0, -big / 2)
        walls.append(cq.Solid.extrudeLinear(ow.translate(off), [w.translate(off) for w in iws], cq.Vector(0, 0, big)))
    ext = walls[0]
    for w in walls[1:]:
        ext = ext.fuse(w)
    from .geometry import _robust_intersect
    if v.puff_profile == "rim":
        # A slab with its rim rounded over: flat top (and back), edges a quarter round.
        z0, z1 = (-H, H) if v.puff_side == "both" else (0.0, H)
        body = ext.intersect(cq.Solid.makeBox(nx * res + 2, ny * res + 2, z1 - z0, cq.Vector(x0 - 1, y0 - 1, z0)))
        r = min(float(v.puff_edge) if v.puff_edge > 0 else H, H * (0.999 if v.puff_side == "front" else 0.999))
        edges = [ed for ed in body.Edges() if abs(ed.Center().z - z1) < 1e-6
                 or (v.puff_side == "both" and abs(ed.Center().z - z0) < 1e-6)]
        for rr in (r, 0.8 * r, 0.6 * r):
            try:
                f = body.fillet(rr, edges)
                if f.isValid():
                    body = f
                    if rr < r:
                        warnings.append(f"{pv.label}: the rim could only be rounded to {rr:.2f} mm.")
                    break
            except Exception:
                continue
        else:
            warnings.append(f"{pv.label}: the rim couldn't be rounded (tight corners in the outline?); "
                            "it was left square.")
        return tf(body, np.stack([right, up, out], 1))
    body = _robust_intersect(ext, under, size, warnings)
    body = _robust_intersect(body, over, size, warnings)
    body = tf(body, np.stack([right, up, out], 1))
    sol = body.Solids()
    if not sol:
        raise ValueError("puffing left nothing")
    body = sol[0] if len(sol) == 1 else cq.Compound.makeCompound(sol)
    if not body.isValid():
        body = body.fix()
    return body
