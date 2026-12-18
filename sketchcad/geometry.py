"""Build a 3D solid from a project.

Bodies, one per view or loft group, all intersected:

* front / side / top views, and sections in "extrude" mode, are extruded straight through
  along their viewing direction (the visual hull of orthographic drawings);
* sections in "revolve" mode are spun 360 degrees around their drawn axis;
* sections in "loft" mode are stations of a loft. With an axis, stations are angles around it
  (a ring shank that is thick at the top and thin at the bottom); profiles are blended between
  stations and can follow the inner outline of the front view (an oval or shaped finger hole).
  Without an axis, stations are offsets along the plane's normal.

Every view trims the result to what it shows. Optionally all edges are rounded at the end.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import cadquery as cq

from .curves import Segment, fit_outline, resample_closed, signed_area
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
    shape_px: tuple
    umap: AxisMap | None = None
    vmap: AxisMap | None = None
    revolve_axis: tuple[str, float] | None = None   # ("h" or "v", pixel coordinate)
    outlines_mm: list[tuple[np.ndarray, list[np.ndarray]]] = field(default_factory=list)

    @property
    def frame(self):
        return self.view.frame()

    @property
    def mode(self) -> str:
        m = self.view.effective_section_mode()
        if m == "revolve" and not self.revolve_axis:
            return "extrude"
        return m

    @property
    def label(self) -> str:
        return self.view.name or self.view.kind


@dataclass
class BuildResult:
    shape: cq.Shape
    warnings: list[str]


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


def view_mask(v: View, gray: np.ndarray) -> tuple[np.ndarray, tuple[str, float] | None]:
    """Filled mask for a view; for an axis section, only the larger side of the axis is kept."""
    mask = filled_mask(v, gray)
    rev = None
    if v.kind == "section" and v.axis:
        x1, y1, x2, y2 = v.axis
        if abs(x2 - x1) >= abs(y2 - y1):  # horizontal axis line in the image
            yc = int(round((y1 + y2) / 2))
            if mask[:yc].sum() >= mask[yc:].sum():
                mask[yc:] = 0
            else:
                mask[:yc] = 0
            rev = ("h", (y1 + y2) / 2)
        else:
            xc = int(round((x1 + x2) / 2))
            if mask[:, xc:].sum() >= mask[:, :xc].sum():
                mask[:, :xc] = 0
            else:
                mask[:, xc:] = 0
            rev = ("v", (x1 + x2) / 2)
    return mask, rev


def _sizes_axis(pv: PreparedView, col: int) -> bool:
    """Whether this view's full outline extent along image axis col (0=u, 1=v) is the part's
    extent. Loft stations vary on purpose, and a revolve profile shows only one side radially."""
    if pv.mode == "loft":
        return False
    if pv.mode == "revolve" and pv.revolve_axis:
        radial_col = 1 if pv.revolve_axis[0] == "h" else 0
        return col != radial_col
    return True


def prepare(project: Project) -> list[PreparedView]:
    views = [v for v in project.views if v.use_in_model and v.kind in GEOMETRY_KINDS]
    if not views:
        raise BuildError("No views are marked for the model. Label at least a front, side or top view.")
    min_area = project.settings.min_area_frac
    preps: list[PreparedView] = []
    for v in views:
        gray = cv2.imread(v.image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise BuildError(f"Could not read image {v.image_path}")
        mask, rev = view_mask(v, gray)
        ols = outlines(mask, min_area)
        if not ols:
            raise BuildError(f"No closed outline found in view '{v.name or v.kind}'. "
                             "Try a crop, a lower threshold or more gap closing.")
        oriented = [Outline(_orient_px(v, o.outer, gray.shape), [_orient_px(v, hh, gray.shape) for hh in o.holes])
                    for o in ols]
        preps.append(PreparedView(v, oriented, gray.shape, revolve_axis=rev))

    # 1) Axes that carry dimensions.
    extents: dict[str, float] = {}
    pending = []
    all_scales = []
    for pv in preps:
        hs, vs, hints = _dim_intervals(pv.view, pv.shape_px)
        all_scales += hints
        pts = np.concatenate([o.outer for o in pv.outlines_px])
        for which, iv, col in (("u", hs, 0), ("v", vs, 1)):
            if iv:
                m = solve_axis(iv)
                setattr(pv, which + "map", m)
                axis = pv.frame[0 if which == "u" else 1]
                ext = float(np.ptp(m(pts[:, col])))
                if _sizes_axis(pv, col):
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
        if axis in extents and px_ext > 0 and _sizes_axis(pv, col):
            scale = extents[axis] / px_ext
        else:
            other = pv.vmap if which == "u" else pv.umap
            scale = other.mean_scale() if other else global_scale
        setattr(pv, which + "map", AxisMap.uniform(scale))
        if _sizes_axis(pv, col):
            extents.setdefault(axis, px_ext * scale)

    # 3) Map outlines to mm and centre them (an axis sits at 0).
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
            ap = _orient_px(pv.view, np.array([[c, c]], float), pv.shape_px)[0]
            if kind == "h":
                cv_ = float(pv.vmap(ap[1]))
            else:
                cu = float(pv.umap(ap[0]))
            pv.revolve_axis = (kind, 0.0)
        pv.outlines_mm = [(o - [cu, cv_], [h - [cu, cv_] for h in hs]) for o, hs in mapped]
    return preps


# ----------------------------------------------------------------------------- wires
def _v3(p2, right, up) -> cq.Vector:
    return cq.Vector(*(p2[0] * right + p2[1] * up))


def segments_wire(segs: list[Segment], right, up) -> cq.Wire:
    edges = []
    for s in segs:
        vecs = [_v3(p, right, up) for p in s.pts]
        if s.kind == "loop":
            return cq.Wire.assembleEdges([cq.Edge.makeSpline(vecs, periodic=True)])
        if s.kind == "line":
            if (vecs[0] - vecs[1]).Length > 1e-7:
                edges.append(cq.Edge.makeLine(vecs[0], vecs[1]))
        else:
            edges.append(cq.Edge.makeSpline(vecs))
    return cq.Wire.assembleEdges(edges)


def _outline_wire(pts2d: np.ndarray, view: View, right, up) -> cq.Wire:
    mode = view.fit if view.smooth else "lines"
    return segments_wire(fit_outline(pts2d, mode, view.smoothing, view.corner_angle), right, up)


def _view_solid(pv: PreparedView, depth: float) -> cq.Shape | None:
    r, u, n = (AXIS_VEC[a] for a in pv.frame)
    solids = []
    for outer, holes in pv.outlines_mm:
        ow = _outline_wire(outer, pv.view, r, u)
        iws = [_outline_wire(h, pv.view, r, u) for h in holes]
        if pv.mode == "revolve":
            kind, _ = pv.revolve_axis
            axis_dir = r if kind == "h" else u
            s = cq.Solid.revolve(ow, iws, 360.0, cq.Vector(0, 0, 0), cq.Vector(*axis_dir))
        else:
            off = cq.Vector(*(-n * depth))
            s = cq.Solid.extrudeLinear(ow.translate(off), [w.translate(off) for w in iws],
                                       cq.Vector(*(n * 2 * depth)))
        solids.append(s)
    if not solids:
        return None
    body = solids[0]
    for s in solids[1:]:
        body = body.fuse(s)
    return body


# ----------------------------------------------------------------------------- lofts
N_PROFILE = 48


def _canonical_profile(pts: np.ndarray, n: int = N_PROFILE) -> np.ndarray:
    """Resample a closed profile to n points, counter-clockwise, starting at the point straight
    'above' its centre, so profiles from different stations correspond point by point."""
    if signed_area(pts) < 0:
        pts = pts[::-1]
    p = resample_closed(pts, n * 4)
    c = p.mean(0)
    ang = np.arctan2(p[:, 0] - c[0], p[:, 1] - c[1])  # 0 = straight up
    p = np.roll(p, -int(np.argmin(np.abs(ang))), 0)
    return resample_closed(p, n)


def blend(xs: list[float], profiles: list[np.ndarray], x: float, method: str,
          period: float | None = None) -> np.ndarray:
    """Profile at position x, blended from station profiles at positions xs (sorted)."""
    k = len(xs)
    if k == 1:
        return profiles[0]
    if period:
        x = x % period
        below = [j for j in range(k) if xs[j] <= x]
        if below:
            i = below[-1]
            x0 = xs[i]
        else:                       # before the first station: wrap from the last one
            i = k - 1
            x0 = xs[i] - period
        x1 = xs[i + 1] if i + 1 < k else xs[0] + period

        def idx(j):
            return profiles[j % k]
    else:
        x = min(max(x, xs[0]), xs[-1])
        i = min(max(j for j in range(k) if xs[j] <= x), k - 2)
        x0, x1 = xs[i], xs[i + 1]

        def idx(j):
            return profiles[min(max(j, 0), k - 1)]
    t = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
    P1, P2 = idx(i), idx(i + 1)
    if method == "linear":
        return (1 - t) * P1 + t * P2
    if method == "smoothstep":
        s = t * t * (3 - 2 * t)
        return (1 - s) * P1 + s * P2
    P0, P3 = idx(i - 1), idx(i + 2)   # Catmull-Rom through all stations
    t2, t3 = t * t, t * t * t
    return 0.5 * (2 * P1 + (-P0 + P2) * t + (2 * P0 - 5 * P1 + 4 * P2 - P3) * t2
                  + (-P0 + 3 * P1 - 3 * P2 + P3) * t3)


def _ray_hit(poly: np.ndarray, d: np.ndarray) -> float | None:
    """Distance from the origin along unit direction d to the nearest crossing of a closed poly."""
    a = poly
    b = np.roll(poly, -1, 0)
    e = b - a
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    ok = np.abs(den) > 1e-12
    t = np.where(ok, (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / np.where(ok, den, 1), -1)
    s = np.where(ok, (a[:, 0] * d[1] - a[:, 1] * d[0]) / np.where(ok, den, 1), -1)
    hit = ok & (t > 0) & (s >= 0) & (s <= 1)
    return float(t[hit].min()) if hit.any() else None


def _wire_from_pts(pts3: np.ndarray, smooth: bool) -> cq.Wire:
    vecs = [cq.Vector(*p) for p in pts3]
    if smooth:
        return cq.Wire.assembleEdges([cq.Edge.makeSpline(vecs, periodic=True)])
    return cq.Wire.makePolygon(vecs, close=True)


def _axis_loft(group: list[PreparedView], preps: list[PreparedView], project: Project,
               warnings: list[str]) -> cq.Shape:
    st = project.settings
    first = group[0]
    r_ax, u_ax, _ = first.frame
    kind = first.revolve_axis[0]
    A_letter = r_ax if kind == "h" else u_ax
    R0_letter = u_ax if kind == "h" else r_ax
    A, R0 = AXIS_VEC[A_letter], AXIS_VEC[R0_letter]
    B = np.cross(A, R0)

    stations, profiles = [], []
    for pv in sorted(group, key=lambda p: p.view.station % 360):
        outer = max((o for o, _ in pv.outlines_mm), key=lambda o: abs(signed_area(o)))
        if pv.outlines_mm[0][1]:
            warnings.append(f"{pv.label}: holes inside a loft profile are ignored.")
        prof = np.stack([outer[:, 0], np.abs(outer[:, 1])], 1) if pv.revolve_axis[0] == "h" \
            else np.stack([outer[:, 1], np.abs(outer[:, 0])], 1)
        if pv.frame[0 if pv.revolve_axis[0] == "h" else 1] != A_letter:
            warnings.append(f"{pv.label}: its axis runs along {pv.frame[0]}, not {A_letter}; "
                            "all around-axis sections must share one axis.")
            continue
        stations.append(float(pv.view.station % 360))
        profiles.append(_canonical_profile(prof))

    # Optional path: the inner outline of the view that looks along the axis.
    path = None
    if any(p.view.follow_path for p in group):
        for pv in preps:
            if pv.frame[2] == A_letter and pv.mode == "extrude" and pv.outlines_mm:
                outer, holes = max(pv.outlines_mm, key=lambda oh: abs(signed_area(oh[0])))
                if holes:
                    path = (pv, max(holes, key=lambda h: abs(signed_area(h))))
                break
        if path is None:
            warnings.append("Around-axis loft: no inner outline (hole) found in the view along the axis, "
                            "so the profiles keep their own radius.")

    n = max(8, int(st.loft_samples))
    wires = []
    for k in range(n):
        theta = 360.0 * k / n
        prof = blend(stations, profiles, theta, st.blend, period=360.0)
        a, r = prof[:, 0], prof[:, 1].copy()
        th = math.radians(theta)
        R = R0 * math.cos(th) + B * math.sin(th)
        if path is not None:
            pv, hole = path
            right, up, _ = (AXIS_VEC[x] for x in pv.frame)
            d2 = np.array([R @ right, R @ up])
            d2 /= np.linalg.norm(d2)
            rp = _ray_hit(hole, d2)
            if rp is not None:
                r = r - r.min() + rp
        pts3 = a[:, None] * A + r[:, None] * R
        wires.append(_wire_from_pts(pts3, True))
    wires.append(wires[0])
    try:
        solid = cq.Solid.makeLoft(wires, not st.loft_smooth)
    except Exception as ex:
        raise BuildError(f"Couldn't loft the around-axis sections ({ex}). Try fewer stations or 'linear' blending.")
    if not solid.isValid():
        solid = solid.fix()
    return solid


def _linear_loft(group: list[PreparedView], project: Project, warnings: list[str]) -> cq.Shape:
    st = project.settings
    r, u, nrm = (AXIS_VEC[a] for a in group[0].frame)
    items = sorted(group, key=lambda p: p.view.station)
    xs = [float(p.view.station) for p in items]
    if len(set(xs)) < len(xs):
        raise BuildError("Two loft sections in the same plane have the same station. Give each its own offset (mm).")
    profs = []
    for pv in items:
        outer = max((o for o, _ in pv.outlines_mm), key=lambda o: abs(signed_area(o)))
        profs.append(_canonical_profile(outer))
    if len(items) == 1:
        warnings.append(f"{items[0].label}: a loft needs at least two sections in the same plane; "
                        "it was extruded instead.")
        return None
    n = max(len(xs), int(st.loft_samples))
    wires = []
    for x in np.linspace(xs[0], xs[-1], n):
        p = blend(xs, profs, float(x), st.blend)
        pts3 = p[:, 0:1] * r + p[:, 1:2] * u + x * nrm
        wires.append(_wire_from_pts(pts3, True))
    return cq.Solid.makeLoft(wires, not st.loft_smooth)


# ----------------------------------------------------------------------------- build
def _robust_intersect(a: cq.Shape, b: cq.Shape, extent: float, warnings: list[str] | None = None) -> cq.Shape:
    """Intersect, retrying with small fuzzy tolerances until the result is a valid solid.
    Views often share exactly coincident or tangent faces (two views giving the same width),
    which can trip up the exact boolean."""
    fallback = None
    for tol in (None, 1e-4 * max(extent, 1), 1e-3 * max(extent, 1), 3e-3 * max(extent, 1)):
        try:
            r = a.intersect(b, tol=tol)
        except Exception:
            continue
        if not r.Solids():
            continue
        if r.isValid():
            return r
        fixed = r.fix()
        if fixed.isValid() and fixed.Solids():
            return fixed
        fallback = fallback or r
    if fallback is not None:
        if warnings is not None:
            warnings.append("The CAD kernel reported a small defect where two views meet. The STL is "
                            "usually fine; if a STEP import complains, change a view's curve fit slightly.")
        return fallback
    raise BuildError("Combining the views failed in the CAD kernel. Try 'smooth' curve fitting on the "
                     "straight-sided views, or check that the views overlap.")


def build_report(project: Project) -> BuildResult:
    preps = prepare(project)
    warnings: list[str] = []
    extent = max(float(np.abs(np.concatenate([o for o, _ in pv.outlines_mm])).max()) for pv in preps)
    depth = extent * 2 + 10

    bodies = []
    axis_groups: dict[str, list[PreparedView]] = {}
    plane_groups: dict[str, list[PreparedView]] = {}
    for pv in preps:
        if pv.mode == "loft":
            if pv.revolve_axis:
                kind = pv.revolve_axis[0]
                axis_groups.setdefault(pv.frame[0] if kind == "h" else pv.frame[1], []).append(pv)
            else:
                plane_groups.setdefault(pv.frame[2], []).append(pv)
        else:
            bodies.append(_view_solid(pv, depth))
    for grp in axis_groups.values():
        bodies.append(_axis_loft(grp, preps, project, warnings))
    for grp in plane_groups.values():
        b = _linear_loft(grp, project, warnings)
        bodies.append(b if b is not None else _view_solid(grp[0], depth))
    bodies = [b for b in bodies if b is not None]

    has_3d = any(pv.mode in ("revolve", "loft") for pv in preps)
    normals = {pv.frame[2] for pv in preps if pv.mode == "extrude"}
    if not has_3d and len(normals) < 2:
        raise BuildError("One view alone has no depth. Add a second view (e.g. side or top), "
                         "or a section with a revolve axis.")
    # Intersect smallest first: cheaper booleans.
    bodies.sort(key=lambda b: b.BoundingBox().xlen * b.BoundingBox().ylen * b.BoundingBox().zlen)
    result = bodies[0]
    for b in bodies[1:]:
        result = _robust_intersect(result, b, extent, warnings)
    solids = result.Solids()
    if not solids:
        raise BuildError("The views don't overlap in 3D. Check each view's kind, flips and section plane.")
    shape = cq.Compound.makeCompound(solids) if len(solids) > 1 else solids[0]
    if len(solids) > 1:
        warnings.append(f"The result is {len(solids)} separate pieces; views may disagree about where things are.")

    if project.settings.fillet > 0:
        try:
            rounded = shape.fillet(project.settings.fillet, shape.Edges())
            if rounded.isValid():
                shape = rounded
            else:
                raise ValueError("invalid result")
        except Exception:
            warnings.append(f"Edge rounding of {project.settings.fillet:g} mm failed (some edges are too "
                            "short or too tight for that radius); the model is shown without it.")
    return BuildResult(shape, warnings)


def build(project: Project) -> cq.Shape:
    return build_report(project).shape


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


def volume(shape: cq.Shape, tolerance: float = 0.01) -> float:
    """Volume in mm^3 from a fine triangulation. (OpenCASCADE's exact integration is very slow
    on lofted B-spline surfaces; this is within a fraction of a percent and takes milliseconds.)"""
    v, f = mesh(shape, tolerance)
    if len(f) == 0:
        return 0.0
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def bbox(shape: cq.Shape):
    b = shape.BoundingBox()
    return b.xlen, b.ylen, b.zlen
