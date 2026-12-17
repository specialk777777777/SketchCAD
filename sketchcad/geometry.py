"""Build a 3D solid from a project.

Every orthographic view (front / side / top, or a section without an axis) is extruded straight
through along its viewing direction; a section with a revolve axis is revolved 360 degrees.
The model is the intersection of all of those bodies, so each view trims the shape to what it
shows (the classic "visual hull" of orthographic drawings).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import cadquery as cq

from .model import Project, View
from .scaling import AxisMap, solve_axis
from .silhouette import Outline, filled_mask, outlines

AXIS_VEC = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}
GEOMETRY_KINDS = ("front", "side", "top", "section")


class BuildError(Exception):
    pass


@dataclass
class PreparedView:
    view: View
    outlines_px: list[Outline]
    umap: AxisMap | None = None
    vmap: AxisMap | None = None
    revolve_axis: tuple[str, float] | None = None   # ("h" or "v", pixel coordinate)
    outlines_mm: list[tuple[np.ndarray, list[np.ndarray]]] | None = None

    @property
    def frame(self):
        return self.view.frame()


def _orient_px(view: View, pts: np.ndarray, shape) -> np.ndarray:
    """Pixel coords -> (u, v) pixel coords with u to the right and v upward, applying flips."""
    h, w = shape
    u = pts[:, 0].copy()
    v = (h - pts[:, 1]).copy()
    if view.flip_h:
        u = w - u
    if view.flip_v:
        v = h - v
    return np.stack([u, v], 1)


def _dim_intervals(view: View, shape):
    h, w = shape
    hs, vs, hints = [], [], []
    for d in view.dimensions:
        p = _orient_px(view, np.array([[d.x1, d.y1], [d.x2, d.y2]], float), shape)
        if d.orient == "h":
            hs.append((p[0, 0], p[1, 0], d.value))
        elif d.orient == "v":
            vs.append((p[0, 1], p[1, 1], d.value))
        if d.pixel_length() > 0:
            hints.append(d.value / d.pixel_length())
    return hs, vs, hints


def prepare(project: Project) -> list[PreparedView]:
    views = [v for v in project.views if v.use_in_model and v.kind in GEOMETRY_KINDS]
    if not views:
        raise BuildError("No views are marked for the model. Label at least a front, side or top view.")
    preps: list[PreparedView] = []
    for v in views:
        gray = cv2.imread(v.image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise BuildError(f"Could not read image {v.image_path}")
        mask = filled_mask(v, gray)
        rev = None
        if v.kind == "section" and v.axis:
            x1, y1, x2, y2 = v.axis
            if abs(x2 - x1) >= abs(y2 - y1):  # horizontal axis line in the image
                yc = int(round((y1 + y2) / 2))
                above, below = mask[:yc].sum(), mask[yc:].sum()
                if above >= below:
                    mask[yc:] = 0
                else:
                    mask[:yc] = 0
                rev = ("h", (y1 + y2) / 2)
            else:
                xc = int(round((x1 + x2) / 2))
                left, right = mask[:, :xc].sum(), mask[:, xc:].sum()
                if right >= left:
                    mask[:, :xc] = 0
                else:
                    mask[:, xc:] = 0
                rev = ("v", (x1 + x2) / 2)
        ols = outlines(mask)
        if not ols:
            raise BuildError(f"No closed outline found in view '{v.name or v.kind}'. "
                             "Try a crop, a lower threshold or more gap closing.")
        oriented = [Outline(_orient_px(v, o.outer, gray.shape), [_orient_px(v, hh, gray.shape) for hh in o.holes])
                    for o in ols]
        pv = PreparedView(v, oriented, revolve_axis=rev)
        pv._shape = gray.shape
        preps.append(pv)

    # 1) Axes that carry dimensions.
    extents: dict[str, float] = {}
    pending = []
    all_scales = []
    for pv in preps:
        hs, vs, hints = _dim_intervals(pv.view, pv._shape)
        all_scales += hints
        pts = np.concatenate([o.outer for o in pv.outlines_px])
        for which, iv, col in (("u", hs, 0), ("v", vs, 1)):
            if iv:
                m = solve_axis(iv)
                setattr(pv, which + "map", m)
                axis = pv.frame[0 if which == "u" else 1]
                ext = float(np.ptp(m(pts[:, col])))
                extents[axis] = max(extents.get(axis, 0.0), ext)
            else:
                pending.append((pv, which, col))
    if not all_scales:
        raise BuildError("Add at least one dimension so the model has a real size.")
    global_scale = float(np.median(all_scales))

    # 2) Axes without dimensions: match the same model axis in another view, else reuse this
    #    view's other axis scale, else the median scale of everything.
    for pv, which, col in pending:
        axis = pv.frame[0 if which == "u" else 1]
        pts = np.concatenate([o.outer for o in pv.outlines_px])
        px_ext = float(np.ptp(pts[:, col]))
        if axis in extents and px_ext > 0:
            scale = extents[axis] / px_ext
        else:
            other = pv.vmap if which == "u" else pv.umap
            scale = other.mean_scale() if other else global_scale
        setattr(pv, which + "map", AxisMap.uniform(scale))
        extents.setdefault(axis, px_ext * scale)

    # 3) Map outlines to mm and centre them (revolve axis sits at 0).
    for pv in preps:
        mapped = []
        for o in pv.outlines_px:
            f = lambda p: np.stack([pv.umap(p[:, 0]), pv.vmap(p[:, 1])], 1)
            mapped.append((f(o.outer), [f(h) for h in o.holes]))
        allp = np.concatenate([m[0] for m in mapped])
        cu = (allp[:, 0].min() + allp[:, 0].max()) / 2
        cv_ = (allp[:, 1].min() + allp[:, 1].max()) / 2
        if pv.revolve_axis:
            kind, c = pv.revolve_axis
            h, w = pv._shape
            ap = _orient_px(pv.view, np.array([[c, c]], float), pv._shape)[0]
            if kind == "h":
                cv_ = float(pv.vmap(ap[1]))
            else:
                cu = float(pv.umap(ap[0]))
            pv.revolve_axis = (kind, 0.0)
        pv.outlines_mm = [(o - [cu, cv_], [h - [cu, cv_] for h in hs]) for o, hs in mapped]
    return preps


def _resample(pts: np.ndarray, n: int) -> np.ndarray:
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] == 0:
        return pts
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], 1)


def _wire(pts2d: np.ndarray, right, up, smooth: bool) -> cq.Wire:
    approx = cv2.approxPolyDP(pts2d.astype(np.float32).reshape(-1, 1, 2), 0.01, True)[:, 0, :]
    if smooth:
        n = int(np.clip(len(pts2d) / 3, 24, 160))
        sm = _resample(pts2d, n * 4)
        # light smoothing to remove pixel stair-steps before fitting
        k = 5
        pad = np.vstack([sm[-k:], sm, sm[:k]])
        ker = np.ones(2 * k + 1) / (2 * k + 1)
        sm = np.stack([np.convolve(pad[:, i], ker, "valid") for i in range(2)], 1)
        sm = _resample(sm, n)
        vecs = [cq.Vector(*(p[0] * right + p[1] * up)) for p in sm]
        return cq.Wire.assembleEdges([cq.Edge.makeSpline(vecs, periodic=True)])
    pts = _resample(pts2d, max(12, min(400, len(approx) * 2))) if len(approx) > 400 else approx
    vecs = [cq.Vector(*(p[0] * right + p[1] * up)) for p in pts]
    return cq.Wire.makePolygon(vecs, close=True)


def _view_solid(pv: PreparedView, depth: float) -> cq.Shape | None:
    r, u, n = (AXIS_VEC[a] for a in pv.frame)
    solids = []
    for outer, holes in pv.outlines_mm:
        ow = _wire(outer, r, u, pv.view.smooth)
        iws = [_wire(h, r, u, pv.view.smooth) for h in holes]
        if pv.revolve_axis:
            kind, _ = pv.revolve_axis
            axis_dir = r if kind == "h" else u
            s = cq.Solid.revolve(ow, iws, 360.0, cq.Vector(0, 0, 0), cq.Vector(*axis_dir))
        else:
            off = -n * depth
            ow = ow.translate(cq.Vector(*off))
            iws = [w.translate(cq.Vector(*off)) for w in iws]
            s = cq.Solid.extrudeLinear(ow, iws, cq.Vector(*(n * 2 * depth)))
        solids.append(s)
    if not solids:
        return None
    body = solids[0]
    for s in solids[1:]:
        body = body.fuse(s)
    return body


def build(project: Project) -> cq.Shape:
    preps = prepare(project)
    extent = max(float(np.abs(np.concatenate([o for o, _ in pv.outlines_mm])).max()) for pv in preps)
    depth = extent * 2 + 10
    bodies = [b for b in (_view_solid(pv, depth) for pv in preps) if b is not None]
    has_revolve = any(pv.revolve_axis for pv in preps)
    normals = {pv.frame[2] for pv in preps if not pv.revolve_axis}
    if not has_revolve and len(normals) < 2:
        raise BuildError("One view alone has no depth. Add a second view (e.g. side or top), "
                         "or a section with a revolve axis.")
    result = bodies[0]
    for b in bodies[1:]:
        result = result.intersect(b)
    solids = result.Solids()
    if not solids:
        raise BuildError("The views don't overlap in 3D. Check each view's label and flips.")
    return cq.Compound.makeCompound(solids) if len(solids) > 1 else solids[0]


def export(shape: cq.Shape, path: str, tolerance: float = 0.01) -> None:
    lower = path.lower()
    if lower.endswith((".step", ".stp")):
        cq.exporters.export(cq.Workplane().add(shape), path, exportType="STEP")
    elif lower.endswith(".stl"):
        cq.exporters.export(cq.Workplane().add(shape), path, exportType="STL",
                            tolerance=tolerance, angularTolerance=0.1)
    else:
        raise ValueError("Export as .stl or .step")


def mesh(shape: cq.Shape, tolerance: float = 0.05):
    """Triangles for an on-screen preview: (vertices Nx3, faces Mx3)."""
    verts, tris = shape.tessellate(tolerance, 0.2)
    return np.array([v.toTuple() for v in verts]), np.array(tris, dtype=np.int32)


def volume(shape: cq.Shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, g, 1e-6, False, False)
    return g.Mass()


def bbox(shape: cq.Shape):
    b = shape.BoundingBox()
    return b.xlen, b.ylen, b.zlen
