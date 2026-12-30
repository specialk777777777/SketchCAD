"""Build a 3D solid from a project.

Bodies, one per view or loft group, all intersected:

* front / side / top views, and sections in "extrude" mode, are extruded straight through
  along their viewing direction (the visual hull of orthographic drawings);
* sections in "revolve" mode are spun 360 degrees around their drawn axis;
* sections in "loft" mode are stations of a loft. With an axis, stations are angles around it
  (a ring shank that is thick at the top and thin at the bottom); profiles are blended between
  stations and can follow the inner outline of the front view (an oval or shaped finger hole).
  Without an axis, stations are offsets along the plane's normal.

Every view trims the result to what it shows (views that agree within drawing noise are
skipped). That makes one step's body. Steps are then added, cut or intersected in order, each
step's body cached by a fingerprint of its drawings so only edited steps are rebuilt.
Optionally all edges are rounded at the end. Depth maps are projected onto the finished
model, or (per map) right after their own step.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
import cadquery as cq

from .curves import Segment, fit_outline, resample_closed, signed_area
from .model import Dimension, Project, Step, View
from .scaling import AxisMap, solve_axis
from .cleanup import Reading
from .silhouette import Outline, filled_mask, outlines, symmetrize, view_ink

AXIS_VEC = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}
GEOMETRY_KINDS = ("front", "side", "top", "section", "path")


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
    center: tuple[float, float] = (0.0, 0.0)          # mm subtracted to centre the outline
    station: float = 0.0                              # loft station (from the view or its marker)
    station_from_marker: bool = False
    # Where dimension end points sit, in centred mm: u (horizontal) and v (vertical) positions.
    dim_u: list[float] = field(default_factory=list)
    dim_v: list[float] = field(default_factory=list)
    diameters: list[float] = field(default_factory=list)
    path_closed: bool = False                         # path drawings: a closed loop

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

    def to_mm(self, pts_px: np.ndarray) -> np.ndarray:
        """Raw image pixel coords -> centred model-plane mm coords (u, v)."""
        o = _orient_px(self.view, np.asarray(pts_px, float).reshape(-1, 2), self.shape_px)
        return np.stack([self.umap(o[:, 0]) - self.center[0], self.vmap(o[:, 1]) - self.center[1]], 1)


@dataclass
class StepResult:
    step_id: str
    name: str
    shape: cq.Shape | None
    warnings: list[str]
    cached: bool = False
    error: str | None = None


@dataclass
class BuildResult:
    shape: cq.Shape
    warnings: list[str]
    steps: list[StepResult] = field(default_factory=list)
    # With depth maps applied: the final model as a triangle mesh (verts Nx3, faces Mx3).
    # `shape` is then the smooth B-rep without the relief (used for STEP).
    relief_mesh: tuple | None = None
    stones: list = field(default_factory=list)      # stones.StonePiece: shown, never part of the metal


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


# ----------------------------------------------------------------------------- details
def detail_transform(parent: View, detail: View):
    """2x3 affine taking detail-image pixels to parent-image pixels (circle to circle), or None."""
    if not (detail.marker and detail.boundary):
        return None
    pcx, pcy, pr = detail.marker
    dcx, dcy, dr = detail.boundary
    if dr <= 0 or pr <= 0:
        return None
    k = pr / dr
    return np.array([[k, 0, pcx - k * dcx], [0, k, pcy - k * dcy]], float)


def _linked_details(project: Project | None, v: View) -> list[View]:
    if project is None:
        return []
    return [c for c in project.children(v) if c.kind == "detail" and c.use_in_model
            and c.marker and c.boundary]


def _dims_with_details(project: Project | None, v: View):
    """This view's dimensions plus those of linked detail views, moved into this image."""
    dims = list(v.dimensions)
    for d in _linked_details(project, v):
        M = detail_transform(v, d)
        for dm in d.dimensions:
            pts = np.array([[dm.x1, dm.y1, 1], [dm.x2, dm.y2, 1], [dm.x3, dm.y3, 1]]) @ M.T
            dims.append(Dimension(pts[0, 0], pts[0, 1], pts[1, 0], pts[1, 1], dm.value, dm.orient,
                                  dm.label, pts[2, 0], pts[2, 1]))
    return dims


def _dim_intervals(view: View, shape, project: Project | None = None):
    """Split dimensions into horizontal intervals, vertical intervals, scale hints and angles,
    all in oriented pixel coords (u right, v up)."""
    hs, vs, hints, angles = [], [], [], []
    for d in _dims_with_details(project, view):
        p = _orient_px(view, np.array([[d.x1, d.y1], [d.x2, d.y2], [d.x3, d.y3]], float), shape)
        if d.orient == "h":
            hs.append((p[0, 0], p[1, 0], d.value))
        elif d.orient == "v":
            vs.append((p[0, 1], p[1, 1], d.value))
        elif d.orient in ("d", "r"):
            if d.orient == "d":
                c, r_px, span = (p[0] + p[1]) / 2, np.linalg.norm(p[1] - p[0]) / 2, d.value
            else:
                c, r_px, span = p[0], np.linalg.norm(p[1] - p[0]), 2 * d.value
            if r_px > 0:
                hs.append((c[0] - r_px, c[0] + r_px, span))
                vs.append((c[1] - r_px, c[1] + r_px, span))
        elif d.orient == "ang":
            angles.append((p[1] - p[0], p[2] - p[0], d.value))
            continue
        L = d.pixel_length()
        if L > 0:
            hints.append(d.value / L)
    return hs, vs, hints, angles


def _angle_ratio(angles, su: float | None, sv: float | None):
    """Use angle dimensions to find the missing axis scale. Returns (su, sv) with the missing one
    filled in, or None if no angle can decide it."""
    if not angles or (su is None) == (sv is None):
        return None
    known = su if su is not None else sv
    ks = np.exp(np.linspace(np.log(0.05), np.log(20), 600)) * known

    def err(k):
        a_u, a_v = (known, k) if su is not None else (k, known)
        tot = 0.0
        for a, b, val in angles:
            A = np.array([a[0] * a_u, a[1] * a_v])
            B = np.array([b[0] * a_u, b[1] * a_v])
            cosang = A @ B / max(1e-12, np.linalg.norm(A) * np.linalg.norm(B))
            tot += np.degrees(np.arccos(np.clip(cosang, -1, 1))) - val
        return tot

    e = np.array([err(k) for k in ks])
    roots = [i for i in range(len(ks) - 1) if np.sign(e[i]) != np.sign(e[i + 1])]
    if not roots:
        return None
    i = min(roots, key=lambda j: abs(np.log(ks[j] / known)))
    k = float(ks[i] - e[i] * (ks[i + 1] - ks[i]) / (e[i + 1] - e[i]))
    return (known, k) if su is not None else (k, known)


_MASK_CACHE: dict[str, tuple] = {}


# What a view's mask depends on; its dimensions, name and so on don't change it.
_MASK_FIELDS = ("id", "image_path", "kind", "crop", "axis", "threshold", "close_gaps", "cleanup",
                "drop_colour", "touch", "holes", "symmetry", "origin")


def _mask_key(v: View, project: Project | None, extra: str = "") -> str:
    parts = [{k: getattr(v, k) for k in _MASK_FIELDS}, _file_sig(v.image_path), extra]
    for d in _linked_details(project, v):
        parts += [asdict(d), _file_sig(d.image_path)]
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def view_mask(v: View, gray: np.ndarray | None, project: Project | None = None, keep_both_sides=False
              ) -> tuple[np.ndarray, tuple[str, float] | None]:
    """Filled mask for a view, with linked detail drawings spliced in; for an axis section only the
    larger side of the axis is kept (unless keep_both_sides). Results are memoised, since the
    checker, the canvas preview and the build all ask for the same masks."""
    key = _mask_key(v, project, f"both={keep_both_sides}")
    if key in _MASK_CACHE:
        m, rev, _ = _MASK_CACHE[key]
        return m.copy(), rev
    if gray is None:
        gray = cv2.imread(v.image_path, cv2.IMREAD_GRAYSCALE)
    reading = Reading()
    out = _view_mask(v, gray, project, keep_both_sides, reading)
    _MASK_CACHE[key] = (out[0].copy(), out[1], reading)
    if len(_MASK_CACHE) > 48:
        _MASK_CACHE.pop(next(iter(_MASK_CACHE)))
    return out


def view_reading(v: View, project: Project | None = None) -> Reading:
    """What the clean-up did on this view: joined breaks and so on (see cleanup.Reading), in the
    working pixels of silhouette.view_ink."""
    key = _mask_key(v, project, "both=False")
    if key not in _MASK_CACHE:
        view_mask(v, None, project)
    return _MASK_CACHE[key][2]


def _view_mask(v: View, gray: np.ndarray, project: Project | None, keep_both_sides: bool, reading: Reading):
    details = _linked_details(project, v)

    def splice(ink: np.ndarray, f: float) -> np.ndarray:
        # Detail strokes replace the parent's strokes inside the detail circle.
        for d in details:
            dgray = cv2.imread(d.image_path, cv2.IMREAD_GRAYSCALE)
            if dgray is None:
                continue
            dink, fd = view_ink(d, dgray)
            dcx, dcy, dr = d.boundary
            circ = np.zeros_like(dink)
            cv2.circle(circ, (int(round(dcx * fd)), int(round(dcy * fd))), max(1, int(round(dr * fd))), 255, -1)
            dink &= circ
            M = detail_transform(v, d).copy()
            # detail working px -> detail full px -> parent full px -> parent working px
            M[:, :2] *= f / fd
            M[:, 2] *= f
            warped = cv2.warpAffine(dink, M, (ink.shape[1], ink.shape[0]), flags=cv2.INTER_LINEAR)
            warped = np.where(warped > 60, 255, 0).astype(np.uint8)
            # keep shrunken strokes at least about as thick as the parent's own
            if M[0, 0] < 0.7:
                warped = cv2.dilate(warped, np.ones((3, 3), np.uint8))
            pcx, pcy, pr = d.marker
            region = np.zeros_like(ink)
            cv2.circle(region, (int(round(pcx * f)), int(round(pcy * f))), max(1, int(round(pr * f))), 255, -1)
            ink = np.where(region > 0, warped, ink).astype(np.uint8)
        return ink

    mask = filled_mask(v, gray, splice if details else None, reading)
    if v.symmetry != "none":
        mask = symmetrize(mask, v.symmetry, tuple(v.origin) if v.origin else None)
    rev = None
    if v.kind == "section" and v.axis and not keep_both_sides:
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
    extent. Loft stations vary on purpose, and a revolve profile shows only one side radially.
    A path is the centre line of a sweep (the profile adds to it), and a sweep profile is a
    cross-section, so neither gives the part's extent."""
    if pv.mode in ("loft", "path", "sweep"):
        return False
    if pv.mode == "revolve" and pv.revolve_axis:
        radial_col = 1 if pv.revolve_axis[0] == "h" else 0
        return col != radial_col
    return True


def geometry_views(project: Project, step=None) -> list[View]:
    vs = [v for v in project.views if v.use_in_model and v.kind in GEOMETRY_KINDS]
    if step is not None:
        vs = [v for v in vs if project.step_of(v) is step]
    return vs


def _has_size(project: Project | None, v: View) -> bool:
    return v.px_scale() > 0 or any(d.value > 0 and d.orient != "ang" for d in _dims_with_details(project, v))


def _base_scale(project: Project, views: list[View]) -> float | None:
    """The base drawing's mm per pixel, for a step that has no size of its own."""
    base = project.base_view()
    if base is None or any(v is base for v in views):
        return None
    try:
        pv = next(p for p in prepare(project, geometry_views(project, project.step_of(base))) if p.view is base)
    except (BuildError, StopIteration):
        return None
    return (pv.umap.mean_scale() + pv.vmap.mean_scale()) / 2


def prepare(project: Project, views: list[View] | None = None, fallback_scale: float | None = None
            ) -> list[PreparedView]:
    """Read outlines and map them to mm for a set of views that are sized together (one step).
    A view without a size on an axis takes it from the base drawing if that shows the same axis, else
    from another view that does. fallback_scale (mm per px) is used if there is no size anywhere
    (to line drawings up before any size is known); without it that is an error."""
    views = geometry_views(project) if views is None else views
    if not views:
        raise BuildError("No views are marked for the model. Label at least a front, side or top view.")
    min_area = project.settings.min_area_frac
    preps: list[PreparedView] = []
    for v in views:
        gray = cv2.imread(v.image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise BuildError(f"Could not read image {v.image_path}")
        if v.kind == "path":
            from .sweep import SweepError, path_lines
            try:
                ppx, closed, rails = path_lines(v, gray)
            except SweepError as ex:
                raise BuildError(f"{v.name or v.kind}: {ex}") from ex
            # outlines: the centre line, then the two rails if it was drawn as two lines
            ols = [Outline(_orient_px(v, p, gray.shape), []) for p in [ppx] + (rails or [])]
            preps.append(PreparedView(v, ols, gray.shape, station=float(v.station), path_closed=closed))
            continue
        mask, rev = view_mask(v, gray, project)
        ols = outlines(mask, min_area)
        if not ols:
            raise BuildError(f"No closed outline found in view '{v.name or v.kind}'. "
                             "Try a crop, a lower threshold or more gap closing.")
        oriented = [Outline(_orient_px(v, o.outer, gray.shape), [_orient_px(v, hh, gray.shape) for hh in o.holes])
                    for o in ols]
        preps.append(PreparedView(v, oriented, gray.shape, revolve_axis=rev, station=float(v.station)))

    # 1) Axes that carry dimensions.
    extents: dict[str, float] = {}
    pending = []
    all_scales = []
    view_angles = {}
    base = project.base_view()
    base_axes: set[str] = set()     # axes whose size the base drawing has settled
    by_base = sorted(preps, key=lambda pv: pv.view is not base)
    for pv in by_base:
        own = pv.view.px_scale()
        if own:
            all_scales.append(own)
        hs, vs, hints, angles = _dim_intervals(pv.view, pv.shape_px, project)
        all_scales += hints
        view_angles[id(pv)] = angles
        pts = np.concatenate([o.outer for o in pv.outlines_px])
        for which, iv, col in (("u", hs, 0), ("v", vs, 1)):
            if iv or own:
                m = solve_axis(iv, own or None) if iv else AxisMap.uniform(own)
                setattr(pv, which + "map", m)
                axis = pv.frame[col]
                ext = float(np.ptp(m(pts[:, col])))
                if _sizes_axis(pv, col) and axis not in base_axes:
                    extents[axis] = max(extents.get(axis, 0.0), ext)
                    if pv.view is base:
                        base_axes.add(axis)
            else:
                pending.append((pv, which, col))
    if not all_scales:
        s = _base_scale(project, views) or fallback_scale
        if s:
            all_scales = [s]
    if not all_scales:
        raise BuildError("Add at least one dimension so the model has a real size.")
    global_scale = float(np.median(all_scales))

    # 2) Axes without dimensions: match the same model axis in another view, else an angle
    #    dimension in this view, else this view's other axis scale, else the median scale.
    def settled(item) -> int:
        """Best known first, so a drawing sized along one axis passes that scale to its other one."""
        pv, which, col = item
        if pv.frame[col] in extents and _sizes_axis(pv, col):
            return 0
        return 1 if (pv.vmap if which == "u" else pv.umap) is not None else 2

    while pending:
        item = min(pending, key=settled)
        pending.remove(item)
        pv, which, col = item
        axis = pv.frame[col]
        pts = np.concatenate([o.outer for o in pv.outlines_px])
        px_ext = float(np.ptp(pts[:, col]))
        other = pv.vmap if which == "u" else pv.umap
        scale = None
        if axis in extents and px_ext > 0 and _sizes_axis(pv, col):
            scale = extents[axis] / px_ext
        elif other is not None and view_angles[id(pv)]:
            sol = _angle_ratio(view_angles[id(pv)], other.mean_scale() if which == "v" else None,
                               other.mean_scale() if which == "u" else None)
            if sol:
                scale = sol[0] if which == "u" else sol[1]
        if scale is None:
            scale = other.mean_scale() if other else global_scale
        setattr(pv, which + "map", AxisMap.uniform(scale))
        if _sizes_axis(pv, col):
            extents.setdefault(axis, px_ext * scale)

    # 3) Map outlines to mm and centre them: on the marked origin if there is one, an axis sits at
    #    0, otherwise the middle of the outline.
    base_mid: dict[str, float] = {}     # where the middle of the base's outline lies, from its origin
    for pv in by_base:
        mapped = []
        for o in pv.outlines_px:
            f = lambda p: np.stack([pv.umap(p[:, 0]), pv.vmap(p[:, 1])], 1)
            mapped.append((f(o.outer), [f(h) for h in o.holes]))
        allp = np.concatenate([m[0] for m in mapped])
        cu = (allp[:, 0].min() + allp[:, 0].max()) / 2
        cv_ = (allp[:, 1].min() + allp[:, 1].max()) / 2
        has_origin = bool(pv.view.origin)
        if has_origin:
            op = _orient_px(pv.view, np.array([pv.view.origin], float), pv.shape_px)[0]
            cu, cv_ = float(pv.umap(op[0])), float(pv.vmap(op[1]))
        elif base_mid:
            # No origin of its own: line it up with the base drawing along the axes both show.
            if pv.frame[0] in base_mid and _sizes_axis(pv, 0):
                cu -= base_mid[pv.frame[0]]
            if pv.frame[1] in base_mid and _sizes_axis(pv, 1):
                cv_ -= base_mid[pv.frame[1]]
        if pv.view is base and has_origin:
            mids = (allp.min(0) + allp.max(0)) / 2 - [cu, cv_]
            base_mid = {pv.frame[c]: float(mids[c]) for c in (0, 1) if _sizes_axis(pv, c)}
        if pv.revolve_axis:
            kind, c = pv.revolve_axis
            ap = _orient_px(pv.view, np.array([[c, c]], float), pv.shape_px)[0]
            a_mm = float(pv.vmap(ap[1])) if kind == "h" else float(pv.umap(ap[0]))
            if has_origin:
                # The marked origin wins: the axis keeps its own distance from it, so a revolve
                # whose centre line isn't through the origin still lands where it was drawn.
                off = a_mm - (cv_ if kind == "h" else cu)
                if abs(off) < 1e-6:
                    off = 0.0
            else:
                if kind == "h":
                    cv_ = a_mm
                else:
                    cu = a_mm
                off = 0.0
            pv.revolve_axis = (kind, off)
        pv.center = (cu, cv_)
        hs, vs, _, _ = _dim_intervals(pv.view, pv.shape_px, project)
        pv.dim_u = sorted({float(pv.umap(x)) - cu for a, b, _ in hs for x in (a, b)})
        pv.dim_v = sorted({float(pv.vmap(y)) - cv_ for a, b, _ in vs for y in (a, b)})
        pv.diameters = [d.value if d.orient == "d" else 2 * d.value
                        for d in _dims_with_details(project, pv.view) if d.orient in ("d", "r") and d.value > 0]
        pv.outlines_mm = [(o - [cu, cv_], [h - [cu, cv_] for h in hs]) for o, hs in mapped]
    return preps


def _around_axis(pv: PreparedView):
    """(A, R0, B, A_letter) for a section with a revolve axis."""
    r_ax, u_ax, _ = pv.frame
    kind = pv.revolve_axis[0]
    A_letter = r_ax if kind == "h" else u_ax
    R0_letter = u_ax if kind == "h" else r_ax
    A, R0 = AXIS_VEC[A_letter], AXIS_VEC[R0_letter]
    return A, R0, np.cross(A, R0), A_letter


def resolve_markers(project: Project, preps_by_id: dict[str, PreparedView], warnings: list[str]):
    """Set loft stations from cutting lines drawn on parent views."""
    for pv in preps_by_id.values():
        v = pv.view
        if v.kind != "section" or not v.parent or not v.marker or pv.mode not in ("loft", "sweep"):
            continue
        par = preps_by_id.get(v.parent)
        if par is None:
            pview = project.view_by_id(v.parent)
            if pview is None:
                warnings.append(f"{pv.label}: its section line is on a view that no longer exists.")
                continue
            try:
                par = prepare(project, [pview])[0]
            except BuildError as ex:
                warnings.append(f"{pv.label}: couldn't read its parent view ({ex}).")
                continue
            preps_by_id[pview.id] = par
        x1, y1, x2, y2 = v.marker
        if pv.mode == "sweep":
            if par.view.kind != "path":
                warnings.append(f"{pv.label}: a sweep profile's section line goes on its path drawing.")
                continue
            from .sweep import PathCurve
            mid = par.to_mm(np.array([[(x1 + x2) / 2, (y1 + y2) / 2]]))[0]
            pv.station = PathCurve(par, warnings, project).station_of(mid)
            pv.station_from_marker = True
            continue
        if pv.revolve_axis:
            A, R0, B, A_letter = _around_axis(pv)
            if par.frame[2] != A_letter:
                warnings.append(f"{pv.label}: a section line for an around-axis loft must be drawn on the "
                                f"view that looks along the axis ({A_letter}).")
                continue
            o = _orient_px(par.view, np.array([[x1, y1], [x2, y2]], float), par.shape_px)
            d2 = o[1] - o[0]
            right, up, _ = (AXIS_VEC[a] for a in par.frame)
            d3 = d2[0] * right + d2[1] * up
            pv.station = float(np.degrees(np.arctan2(d3 @ B, d3 @ R0)) % 360)
        else:
            n = pv.frame[2]
            if n not in par.frame[:2]:
                warnings.append(f"{pv.label}: its section line is on a view that doesn't show the "
                                f"{n} direction, so it can't place the section.")
                continue
            col = par.frame.index(n)
            mid = par.to_mm(np.array([[(x1 + x2) / 2, (y1 + y2) / 2]]))[0]
            pv.station = float(mid[col])
        pv.station_from_marker = True


# ----------------------------------------------------------------------------- wires
def _v3(p2, right, up) -> cq.Vector:
    return cq.Vector(*(p2[0] * right + p2[1] * up))


def bspline_edge(bs, right, up) -> cq.Edge:
    """An exact OpenCASCADE B-spline edge from a fitted curve (poles in the view plane)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BSplineCurve
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    poles = TColgp_Array1OfPnt(1, len(bs.poles))
    for i, p in enumerate(bs.poles):
        poles.SetValue(i + 1, gp_Pnt(*_v3(p, right, up).toTuple()))
    knots = TColStd_Array1OfReal(1, len(bs.knots))
    mults = TColStd_Array1OfInteger(1, len(bs.mults))
    for i, (k, m) in enumerate(zip(bs.knots, bs.mults)):
        knots.SetValue(i + 1, float(k))
        mults.SetValue(i + 1, int(m))
    curve = Geom_BSplineCurve(poles, knots, mults, bs.degree, bs.periodic)
    return cq.Edge(BRepBuilderAPI_MakeEdge(curve).Edge())


def ellipse_edge(e, right, up) -> cq.Edge:
    """Exact circle or ellipse edge in the view plane, from (cx, cy, a, b, angle)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Elips, gp_Pnt
    cx, cy, a, b, phi = e
    right, up = np.asarray(right, float), np.asarray(up, float)
    nrm = np.cross(right, up)
    xdir = math.cos(phi) * right + math.sin(phi) * up
    ax = gp_Ax2(gp_Pnt(*(cx * right + cy * up)), gp_Dir(*nrm), gp_Dir(*xdir))
    geom = gp_Circ(ax, a) if abs(a - b) < 1e-12 else gp_Elips(ax, a, b)
    return cq.Edge(BRepBuilderAPI_MakeEdge(geom).Edge())


def segments_wire(segs: list[Segment], right, up) -> cq.Wire:
    edges = []
    for s in segs:
        if s.kind == "loop":
            if s.ellipse is not None:
                return cq.Wire.assembleEdges([ellipse_edge(s.ellipse, right, up)])
            if s.bs is not None:
                return cq.Wire.assembleEdges([bspline_edge(s.bs, right, up)])
            return cq.Wire.assembleEdges([cq.Edge.makeSpline([_v3(p, right, up) for p in s.pts], periodic=True)])
        vecs = [_v3(p, right, up) for p in s.pts]
        if s.kind == "line":
            if (vecs[0] - vecs[1]).Length > 1e-7:
                edges.append(cq.Edge.makeLine(vecs[0], vecs[1]))
        elif s.bs is not None:
            edges.append(bspline_edge(s.bs, right, up))
        else:
            edges.append(cq.Edge.makeSpline(vecs))
    return cq.Wire.assembleEdges(edges)


def _outline_wire(pts2d: np.ndarray, view: View, right, up, px_mm: float = 0.0,
                  pv: "PreparedView | None" = None) -> cq.Wire:
    mode = view.fit if view.smooth else "lines"
    segs = fit_outline(pts2d, mode, view.smoothing, view.corner_angle, px_mm=px_mm, snap=view.snap)
    if view.snap and pv is not None:
        snap_to_dimensions(segs, pv, max(3.0 * px_mm, 0.05))
    return segments_wire(segs, right, up)


def snap_to_dimensions(segs: list[Segment], pv: "PreparedView", tol: float) -> None:
    """Put clean shapes exactly on the dimensions drawn for them (in place).

    The fitted curve runs down the middle of the ink, which can be a few hundredths of a mm
    from where a dimension's end point was clicked. A snapped circle gets the diameter of a
    matching Ø/R dimension; a level or upright line within `tol` of a dimension end point is
    moved onto it, and its neighbours' shared corners move with it."""
    if len(segs) == 1 and segs[0].ellipse is not None:
        cx, cy, a, b, phi = segs[0].ellipse
        if a == b:
            if pv.diameters:
                d = min(pv.diameters, key=lambda x: abs(x / 2 - a))
                if abs(d / 2 - a) <= max(0.03 * a, tol):
                    a = b = d / 2
        else:
            # An ellipse within a few degrees of level/upright is made exactly so, and its
            # extents land on the dimensions drawn across it.
            k = round(phi / (math.pi / 2))
            if abs(phi - k * math.pi / 2) <= math.radians(3.0):
                ru, rv = (a, b) if k % 2 == 0 else (b, a)
                phi = 0.0
                for axis, targets in ((0, pv.dim_u), (1, pv.dim_v)):
                    c0, r0 = (cx, ru) if axis == 0 else (cy, rv)
                    lo = min(targets, key=lambda x: abs(x - (c0 - r0)), default=None)
                    hi = min(targets, key=lambda x: abs(x - (c0 + r0)), default=None)
                    if lo is not None and abs(lo - (c0 - r0)) <= tol and abs(hi - (c0 + r0)) <= tol and hi > lo:
                        c0, r0 = (lo + hi) / 2, (hi - lo) / 2
                    if axis == 0:
                        cx, ru = c0, r0
                    else:
                        cy, rv = c0, r0
                if ru >= rv:
                    a, b = ru, rv
                else:
                    a, b, phi = rv, ru, math.pi / 2
        segs[0].ellipse = (cx, cy, a, b, phi)
        return
    m = len(segs)

    def move_end(seg: Segment, first: bool, axis: int, val: float):
        i = 0 if first else -1
        seg.pts[i, axis] = val
        if seg.bs is not None:
            seg.bs.poles[i, axis] = val

    for axis, targets in ((1, pv.dim_v), (0, pv.dim_u)):
        if not targets:
            continue
        other = 1 - axis
        for j, sg in enumerate(segs):
            if sg.kind != "line":
                continue
            p0, p1 = sg.pts[0], sg.pts[1]
            # a level line (constant v) for axis 1, an upright one (constant u) for axis 0
            if abs(p0[axis] - p1[axis]) > 1e-9 or abs(p0[other] - p1[other]) < 1e-9:
                continue
            t = min(targets, key=lambda x: abs(x - p0[axis]))
            if abs(t - p0[axis]) > tol:
                continue
            sg.pts[:, axis] = t
            move_end(segs[j - 1], False, axis, t)
            move_end(segs[(j + 1) % m], True, axis, t)


def _faired(pts2d: np.ndarray, pv: "PreparedView") -> np.ndarray:
    """A traced outline replaced by points along its fitted (faired) curve, for lofts, which
    blend profiles point by point."""
    v = pv.view
    mode = v.fit if v.smooth else "lines"
    px = 0.5 * (pv.umap.mean_scale() + pv.vmap.mean_scale())
    segs = fit_outline(pts2d, mode, v.smoothing, v.corner_angle, px_mm=px, snap=v.snap)
    out = []
    for sg in segs:
        if sg.kind == "loop":
            return sg.pts
        p = sg.pts if sg.kind == "spline" else np.linspace(sg.pts[0], sg.pts[1], 8)
        out.append(p[:-1])
    return np.vstack(out)


def _view_solid(pv: PreparedView, depth: float) -> cq.Shape | None:
    r, u, n = (AXIS_VEC[a] for a in pv.frame)
    solids = []
    for outer, holes in pv.outlines_mm:
        px = 0.5 * (pv.umap.mean_scale() + pv.vmap.mean_scale())
        ow = _outline_wire(outer, pv.view, r, u, px, pv)
        iws = [_outline_wire(h, pv.view, r, u, px, pv) for h in holes]
        if pv.mode == "revolve":
            kind, off = pv.revolve_axis
            axis_dir = r if kind == "h" else u
            start = (u if kind == "h" else r) * off       # the axis' distance from the origin
            ang = float(min(max(pv.view.revolve_angle, 1.0), 360.0))
            s = cq.Solid.revolve(ow, iws, ang, cq.Vector(*start), cq.Vector(*(start + axis_dir)))
            if ang < 360.0:   # centred on the drawn profile: an open cuff's gap sits opposite it
                s = s.rotate(cq.Vector(*start), cq.Vector(*(start + axis_dir)), -ang / 2)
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
    A, R0, B, A_letter = _around_axis(group[0])

    stations, profiles = [], []
    for pv in sorted(group, key=lambda p: p.station % 360):
        outer = _faired(max((o for o, _ in pv.outlines_mm), key=lambda o: abs(signed_area(o))), pv)
        if pv.outlines_mm[0][1]:
            warnings.append(f"{pv.label}: holes inside a loft profile are ignored.")
        # Radius is measured from the drawn axis; along the axis, from the origin. The axis itself
        # goes through the model origin (mark the ring's centre as the origin in the front view).
        off = pv.revolve_axis[1]
        prof = np.stack([outer[:, 0], np.abs(outer[:, 1] - off)], 1) if pv.revolve_axis[0] == "h" \
            else np.stack([outer[:, 1], np.abs(outer[:, 0] - off)], 1)
        if pv.frame[0 if pv.revolve_axis[0] == "h" else 1] != A_letter:
            warnings.append(f"{pv.label}: its axis runs along {pv.frame[0]}, not {A_letter}; "
                            "all around-axis sections must share one axis.")
            continue
        stations.append(float(pv.station % 360))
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
    items = sorted(group, key=lambda p: p.station)
    xs = [float(p.station) for p in items]
    if len(set(xs)) < len(xs):
        raise BuildError("Two loft sections in the same plane have the same station. Give each its own offset (mm).")
    profs = []
    for pv in items:
        outer = _faired(max((o for o, _ in pv.outlines_mm), key=lambda o: abs(signed_area(o))), pv)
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
def _contains(pv: PreparedView, shape: cq.Shape, tol: float | None = None) -> bool:
    """True if every point of shape (sampled from a fine mesh) lies within pv's outline, seen
    along pv's direction, give or take tol mm. Then extruding pv would trim nothing."""
    right, up, _ = (AXIS_VEC[a] for a in pv.frame)
    try:
        verts, _ = mesh(shape, 0.02)
    except Exception:
        return False
    if len(verts) == 0:
        return False
    uv = np.stack([verts @ right, verts @ up], 1).astype(np.float32)
    allp = np.concatenate([o for o, _ in pv.outlines_mm])
    if tol is None:
        # Two drawings of the same edge never agree exactly; differences under 1% of the
        # view's size are drawing noise, not a deliberate trim. (Applied, such a near-miss
        # leaves a flat sliver on a curved surface, which shows badly on polished metal.)
        tol = max(0.01, 0.01 * float(np.ptp(allp, 0).max()))
    inside = np.zeros(len(uv), bool)
    for outer, holes in pv.outlines_mm:
        # Test against the fitted curves (what would actually be extruded), not the raw trace:
        # a trace's pen tremor pokes out here and there and would make a view look like it
        # trims, leaving flat slivers where two views nearly agree.
        try:
            outer, holes = _faired(outer, pv), [_faired(h, pv) for h in holes]
        except Exception:
            pass
        oc = outer.astype(np.float32).reshape(-1, 1, 2)
        d_out = np.array([cv2.pointPolygonTest(oc, (float(x), float(y)), True) for x, y in uv])
        ok = d_out >= -tol
        for h in holes:
            hc = h.astype(np.float32).reshape(-1, 1, 2)
            d_h = np.array([cv2.pointPolygonTest(hc, (float(x), float(y)), True) for x, y in uv])
            ok &= d_h <= tol
        inside |= ok
    return bool(inside.all())


def _robust_intersect(a: cq.Shape, b: cq.Shape, extent: float, warnings: list[str] | None = None,
                      strict: bool = False) -> cq.Shape:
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
    if fallback is not None and not strict:
        if warnings is not None:
            warnings.append("The CAD kernel reported a small defect where two views meet. The STL is "
                            "usually fine; if a STEP import complains, change a view's curve fit slightly.")
        return fallback
    raise BuildError("Combining the views failed in the CAD kernel. Try 'smooth' curve fitting on the "
                     "straight-sided views, or check that the views overlap.")


def _step_body(preps: list[PreparedView], project: Project, warnings: list[str]) -> cq.Shape:
    """The body of one step: every view's body (or loft group) intersected."""
    extent = max(float(np.abs(np.concatenate([o for o, _ in pv.outlines_mm])).max()) for pv in preps)
    depth = extent * 2 + 10

    shaped = []      # (body, None): revolves and lofts, which give the shape
    trimmers = []    # (body, pv): straight-through extrusions, which trim it
    axis_groups: dict[str, list[PreparedView]] = {}
    plane_groups: dict[str, list[PreparedView]] = {}
    graphs = {g for v in project.views if v.kind == "path"
              for g in (v.height_graph, v.width_rails) if g}
    paths = [pv for pv in preps if pv.mode == "path" and pv.view.id not in graphs]
    sweeps: dict[str, list[PreparedView]] = {}
    for pv in preps:
        if pv.mode == "path":
            continue
        if pv.mode == "sweep":
            par = next((p for p in paths if p.view.id == pv.view.parent), None) or (paths[0] if paths else None)
            if par is None:
                raise BuildError(f"{pv.label} is a sweep profile, but this step has no path drawing. "
                                 "Add one (Kind: path) and draw the line to sweep along.")
            sweeps.setdefault(par.view.id, []).append(pv)
            continue
        if pv.mode == "loft":
            if pv.revolve_axis:
                axis_groups.setdefault(_around_axis(pv)[3], []).append(pv)
            else:
                plane_groups.setdefault(pv.frame[2], []).append(pv)
        elif pv.mode == "revolve":
            shaped.append((_view_solid(pv, depth), None))
        elif pv.mode == "extrude" and pv.view.puff > 0:
            from .puff import puff_solid
            try:
                shaped.append((puff_solid(pv, warnings), None))
            except Exception as ex:
                raise BuildError(f"{pv.label}: couldn't puff the outline ({ex}).") from ex
        else:
            trimmers.append((_view_solid(pv, depth), pv))
    for grp in axis_groups.values():
        shaped.append((_axis_loft(grp, preps, project, warnings), None))
    for p in paths:
        prof = sweeps.get(p.view.id)
        if not prof:
            warnings.append(f"{p.label}: no profile is swept along this path. Add a section, set it to "
                            "'sweep' and link it to the path with a section line (or keep one path per step).")
            continue
        from .sweep import SweepError, sweep_body
        try:
            shaped.append((sweep_body(p, prof, project, warnings), None))
        except SweepError as ex:
            raise BuildError(str(ex)) from ex
    for grp in plane_groups.values():
        b = _linear_loft(grp, project, warnings)
        if b is not None:
            shaped.append((b, None))
        else:
            trimmers.append((_view_solid(grp[0], depth), grp[0]))
    shaped = [x for x in shaped if x[0] is not None]
    trimmers = [x for x in trimmers if x[0] is not None]

    has_3d = bool(shaped)
    normals = {pv.frame[2] for _, pv in trimmers}
    if not has_3d and len(normals) < 2:
        raise BuildError("One view alone has no depth. Add a second view (e.g. side or top), "
                         "or a section with a revolve axis.")

    def bbox_vol(b):
        bb = b.BoundingBox()
        return bb.xlen * bb.ylen * bb.zlen

    shaped.sort(key=lambda x: bbox_vol(x[0]))
    trimmers.sort(key=lambda x: bbox_vol(x[0]))
    order = shaped + trimmers
    result = order[0][0]
    for body, pv in order[1:]:
        # A view that doesn't cut anything off (very common: two views agreeing on a width) is
        # skipped. That's faster, and it avoids the CAD kernel's trouble with surfaces that touch.
        if pv is not None and _contains(pv, result):
            continue
        try:
            result = _robust_intersect(result, body, extent, None, strict=True)
        except BuildError:
            if pv is None:
                raise
            warnings.append(f"{pv.label}: couldn't be combined cleanly with the other views (their edges "
                            "nearly coincide), so it was left out of this step. If it should trim the "
                            "shape, make the difference clearer or adjust its dimensions.")
    solids = result.Solids()
    if not solids:
        raise BuildError("The views don't overlap in 3D. Check each view's kind, flips and section plane.")
    if len(solids) > 1:
        warnings.append(f"This step is {len(solids)} separate pieces; views may disagree about where things are.")
    body = cq.Compound.makeCompound(solids) if len(solids) > 1 else solids[0]
    if not body.isValid():
        fixed = body.fix()
        if fixed.isValid():
            body = fixed
        else:
            warnings.append("The CAD kernel reports a small defect in this step's solid; the STL is usually "
                            "fine, but check it.")
    return body


# ----------------------------------------------------------------------------- cache
_MEM_CACHE: dict[str, tuple[cq.Shape, list[str]]] = {}


def _file_sig(path: str) -> str:
    try:
        st = os.stat(path)
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return "missing"


_CODE_VERSION = None


def _code_version() -> str:
    """Hash of the geometry code itself, so a cached body from an older version is never reused."""
    global _CODE_VERSION
    if _CODE_VERSION is None:
        here = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.sha1()
        for fn in ("geometry.py", "curves.py", "silhouette.py", "cleanup.py", "scaling.py", "model.py", "sweep.py", "puff.py"):  # noqa: E501
            with open(os.path.join(here, fn), "rb") as f:
                h.update(f.read())
        _CODE_VERSION = h.hexdigest()[:12]
    return _CODE_VERSION


def step_key(project: Project, step: Step) -> str:
    """Fingerprint of everything a step's body depends on: its views, their linked views, the
    image files and the settings. Same fingerprint = same body, so it can be reused."""
    related = {}
    for v in project.views:
        if project.step_of(v) is step or v.kind == "detail":
            related[v.id] = v
    base = project.base_view()
    own = [v for v in project.views if project.step_of(v) is step]
    if base is not None and base not in own and not any(_has_size(project, v) for v in own):
        for v in project.views_in_step(project.step_of(base)):     # this step is sized by the base
            related[v.id] = v
    for v in list(related.values()):
        if v.parent and project.view_by_id(v.parent):
            related[v.parent] = project.view_by_id(v.parent)
    data = {
        "settings": asdict(project.settings),
        "step": {"op": step.op, "id": step.id},
        "base": base.id if base is not None and base.id in related else "",
        # Depth maps are applied after the body is built, so they don't change it.
        "views": sorted([dict({k: x for k, x in asdict(v).items() if k != "reliefs"},
                              _img=_file_sig(v.image_path)) for v in related.values()],
                        key=lambda d: d["id"]),
        "code": _code_version(),
    }
    return hashlib.sha1(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _cache_dir(project: Project) -> str | None:
    if not project.path:
        return None
    return os.path.join(os.path.dirname(os.path.abspath(project.path)), ".sketchcad_cache")


def _cache_get(project: Project, key: str):
    # Booleans can adjust tolerances of their inputs in place, so hand out copies.
    if key in _MEM_CACHE:
        shape, warns = _MEM_CACHE[key]
        return shape.copy(), warns
    d = _cache_dir(project)
    if d and os.path.exists(os.path.join(d, key + ".brep")):
        try:
            shape = cq.Shape.importBrep(os.path.join(d, key + ".brep"))
            with open(os.path.join(d, key + ".json")) as f:
                warns = json.load(f)
            _MEM_CACHE[key] = (shape, warns)
            return shape.copy(), warns
        except Exception:
            return None
    return None


def _cache_put(project: Project, key: str, shape: cq.Shape, warns: list[str]):
    shape = shape.copy()
    _MEM_CACHE[key] = (shape, warns)
    if len(_MEM_CACHE) > 64:
        _MEM_CACHE.pop(next(iter(_MEM_CACHE)))
    d = _cache_dir(project)
    if d:
        try:
            os.makedirs(d, exist_ok=True)
            shape.exportBrep(os.path.join(d, key + ".brep"))
            with open(os.path.join(d, key + ".json"), "w") as f:
                json.dump(warns, f)
        except OSError:
            pass


def clear_cache(project: Project | None = None):
    _MEM_CACHE.clear()
    d = _cache_dir(project) if project else None
    if d and os.path.isdir(d):
        for fn in os.listdir(d):
            if fn.endswith((".brep", ".json")):
                os.remove(os.path.join(d, fn))


# ----------------------------------------------------------------------------- placing steps
def step_transforms(project: Project, st: Step, warnings: list[str] | None = None) -> list[np.ndarray]:
    """4x4 transforms (model mm) for each copy of a step's body: its rotation and move, then the
    repeat around an axis or along a path."""
    def rot(axis, deg):
        a = math.radians(deg)
        k = np.asarray(axis, float) / np.linalg.norm(axis)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        M = np.eye(4)
        M[:3, :3] = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
        return M

    def move(v):
        M = np.eye(4)
        M[:3, 3] = v
        return M

    rx, ry, rz = (list(st.rotate) + [0, 0, 0])[:3]
    base = move(st.offset) @ rot((0, 0, 1), rz) @ rot((0, 1, 0), ry) @ rot((1, 0, 0), rx)
    n = max(1, int(st.copies))
    if st.repeat in ("around X", "around Y", "around Z") and n > 1:
        ax = AXIS_VEC[st.repeat[-1]]
        if abs(st.span) >= 360 - 1e-9:
            angs = [360.0 * k / n for k in range(n)]
        else:
            angs = list(np.linspace(-st.span / 2, st.span / 2, n))
        return [rot(ax, a) @ base for a in angs]
    if st.repeat.startswith("row along") and n > 1:
        ax = AXIS_VEC[st.repeat[-1]]
        return [move(ax * (k - (n - 1) / 2) * st.spacing) @ base for k in range(n)]
    if st.repeat.startswith("mirror"):
        Mm = np.eye(4)
        i = "XYZ".index(st.repeat[-1])
        Mm[i, i] = -1.0
        return [base, Mm @ base]
    if st.repeat == "along path" and n >= 1:
        pv = project.view_by_id(st.repeat_path)
        if pv is None or pv.kind != "path":
            if warnings is not None:
                warnings.append(f"{st.name}: 'repeat along path' needs a path drawing; pick one in the step's settings.")
            return [base]
        from .sweep import PathCurve
        try:
            pp = prepare(project, [pv])[0]
            pc = PathCurve(pp, [], project)
        except Exception as ex:
            if warnings is not None:
                warnings.append(f"{st.name}: couldn't read the path for the repeat ({ex}).")
            return [base]
        fr = [k / n for k in range(n)] if pc.closed else (list(np.linspace(0, 1, n)) if n > 1 else [0.0])
        _, T0, U0, N0 = pc.frame_at(fr[0])
        F0 = np.stack([T0, U0, N0], 1)                    # the frame at the first copy
        out = []
        for k, f in enumerate(fr):
            P, T, U, N = pc.frame_at(f)
            M = move(P)
            if st.path_align:
                R = np.eye(4)
                R[:3, :3] = np.stack([T, U, N], 1) @ F0.T   # turn the first frame onto this one
                M = M @ R
            if k % 2 == 1 and abs(st.alternate) > 1e-9:  # every other copy turned about the path
                M = M @ rot(T if st.path_align else T0, st.alternate)
            out.append(M @ base)
        return out
    return [base]


def _apply_tf(shape: cq.Shape, M: np.ndarray) -> cq.Shape:
    if np.allclose(M, np.eye(4)):
        return shape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    t = gp_Trsf()
    t.SetValues(*[float(x) for x in M[:3, :].reshape(-1)])
    return cq.Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, t, True).Shape())


def place_step_body(project: Project, st: Step, body: cq.Shape, warnings: list[str]) -> cq.Shape:
    """The step's body turned, moved and repeated as the step says (one shape)."""
    tfs = step_transforms(project, st, warnings)
    copies = [_apply_tf(body, M) for M in tfs]
    if len(copies) == 1:
        return copies[0]
    out = copies[0].fuse(*copies[1:]).clean()
    return out


# ----------------------------------------------------------------------------- build
def build_report(project: Project, upto: str | None = None, progress=None) -> BuildResult:
    """Build step by step. upto = a step id to stop after (for 'build to here').
    progress(text) is called before each step. Unchanged steps come from the cache."""
    steps = [s for s in project.steps if s.enabled]
    if upto:
        ids = [s.id for s in project.steps]
        if upto in ids:
            steps = [s for s in steps if ids.index(s.id) <= ids.index(upto)]
    steps = [s for s in steps if s.stone or geometry_views(project, s)]
    if not steps:
        raise BuildError("No step has views for the model. Label at least a front, side or top view.")

    results: list[StepResult] = []
    all_warnings: list[str] = []
    model = None
    final_plans = []    # depth maps applied once to the finished model
    man = None          # mesh model, once a per-step depth map has been applied
    tol = project.settings.stl_tolerance
    stones: list = []
    for i, st in enumerate(steps):
        if progress:
            progress(f"Step {i + 1}/{len(steps)}: {st.name}")
        if st.stone:
            from .stones import apply_stone, summary
            try:
                model, cutters, metal, new = apply_stone(model, st.stone, step_transforms(project, st, all_warnings),
                                                         st.name, all_warnings)
            except ValueError as ex:
                raise BuildError(f"Step '{st.name}': {ex}") from ex
            if model is None:
                raise BuildError(f"Step '{st.name}': a {st.stone.setting} setting needs a model to be cut into. "
                                 "Move this step below the one that makes the body.")
            if man is not None:
                from .relief import shape_to_manifold
                for c in cutters:
                    man = man - shape_to_manifold(c, tol)
                for m in metal:
                    man = man + shape_to_manifold(m, tol)
            stones += new
            results.append(StepResult(st.id, f"{st.name}: {summary(new)}", None, []))
            continue
        key = step_key(project, st)
        hit = _cache_get(project, key)
        preps = None
        if hit:
            body, warns = hit
            results.append(StepResult(st.id, st.name, body, list(warns), cached=True))
        else:
            warns: list[str] = []
            try:
                preps = prepare(project, geometry_views(project, st))
                resolve_markers(project, {pv.view.id: pv for pv in preps}, warns)
                body = _step_body(preps, project, warns)
            except BuildError as ex:
                raise BuildError(f"Step '{st.name}': {ex}") from ex
            _cache_put(project, key, body, warns)
            results.append(StepResult(st.id, st.name, body.copy(), warns))
        all_warnings += [f"{st.name}: {w}" if len(steps) > 1 else w for w in warns]
        # A fresh copy: a body straight out of earlier booleans can carry adjusted tolerances that
        # make the next boolean silently lose material.
        body = body.copy()
        if st.hollow > 0 or st.round_edges > 0:
            from .finishing import hollow, round_edges
            if progress:
                progress(f"Step {i + 1}/{len(steps)}: {st.name} (finishing)")
            if st.round_edges > 0:
                body = round_edges(body, st.round_edges, all_warnings, st.name)
            if st.hollow > 0:
                body = hollow(body, st.hollow, st.hollow_open, all_warnings, st.name)
        body = place_step_body(project, st, body, all_warnings)
        before = model
        if model is None:
            if st.op != "add":
                all_warnings.append(f"{st.name}: the first step can only add material; treated as 'add'.")
            model = body
        elif st.op == "add":
            model = model.fuse(body).clean()
        elif st.op == "cut":
            model = model.cut(body).clean()
        else:
            model = _robust_intersect(model, body, 50.0, all_warnings)
        if st.round_join > 0 and before is not None and man is None:
            from .finishing import round_seam
            if progress:
                progress(f"Step {i + 1}/{len(steps)}: {st.name} (rounding the join)")
            model = round_seam(model, before, body, st.round_join, all_warnings, st.name)
        if not model.Solids():
            raise BuildError(f"After step '{st.name}' nothing is left. Check its kind (add/cut) and position.")
        if man is not None:
            # A per-step depth map is already in: carry this step's boolean on the mesh too.
            from .relief import shape_to_manifold
            if progress:
                progress(f"Step {i + 1}/{len(steps)}: {st.name} (relief mesh)")
            b = shape_to_manifold(body, tol)
            man = man + b if st.op == "add" else (man - b if st.op == "cut" else man ^ b)
        if any(r.applied and r.enabled for v in project.views_in_step(st) for r in v.reliefs):
            # Keep where this step's drawings sit (their scale and position) for the depth maps.
            from .relief import ReliefError, apply_reliefs, plans_for_step, shape_to_manifold
            if preps is None:
                preps = prepare(project, geometry_views(project, st))
                resolve_markers(project, {pv.view.id: pv for pv in preps}, [])
            plans = plans_for_step(project, st, preps)
            final_plans += [p for p in plans if p.relief.stage != "step"]
            now = [p for p in plans if p.relief.stage == "step"]
            if now:
                if progress:
                    progress(f"Step {i + 1}/{len(steps)}: {st.name} (depth maps)")
                try:
                    if man is None:
                        man = shape_to_manifold(model, tol)
                    man = apply_reliefs(man, now, all_warnings)
                except (ReliefError, ImportError) as ex:
                    all_warnings.append(f"{st.name}: depth maps skipped ({ex}).")

    solids = model.Solids()
    shape = cq.Compound.makeCompound(solids) if len(solids) > 1 else solids[0]
    if len(solids) > 1:
        all_warnings.append(f"The result is {len(solids)} separate pieces.")
    if project.settings.fillet > 0 and man is not None:
        all_warnings.append("Edge rounding is skipped on a model with a depth map applied per step "
                            "(set its 'Apply to' to the finished model to keep the rounding).")
    elif project.settings.fillet > 0:
        try:
            rounded = shape.fillet(project.settings.fillet, shape.Edges())
            if rounded.isValid():
                shape = rounded
            else:
                raise ValueError("invalid result")
        except Exception:
            all_warnings.append(f"Edge rounding of {project.settings.fillet:g} mm failed (some edges are too "
                                "short or too tight for that radius); the model is shown without it.")
    # "Finished model" depth maps go on last, onto the merged (and rounded) model: each is
    # projected along its drawing's view direction onto whatever surface the whole model shows.
    if final_plans:
        from .relief import ReliefError, apply_reliefs, shape_to_manifold
        if progress:
            progress(f"Depth maps on the finished model ({len(final_plans)})")
        try:
            if man is None:
                man = shape_to_manifold(shape, tol)
            man = apply_reliefs(man, final_plans, all_warnings)
        except (ReliefError, ImportError) as ex:
            all_warnings.append(f"Depth maps skipped ({ex}).")
    relief_mesh = None
    if man is not None:
        from .relief import from_manifold
        relief_mesh = from_manifold(man)
    return BuildResult(shape, all_warnings, results, relief_mesh, stones)


def build(project: Project) -> cq.Shape:
    return build_report(project).shape


def mesh_tolerance(shape: cq.Shape, tolerance: float) -> float:
    """The chord tolerance to cut the model into triangles with. The setting is kept up to about
    200 mm; beyond that it grows with the model (1/20,000 of its size), or a chair at 0.01 mm would
    need tens of millions of triangles that no printer can tell apart."""
    x, y, z = bbox(shape)
    return max(tolerance, 5e-5 * math.sqrt(x * x + y * y + z * z))


def export(shape: cq.Shape, path: str, tolerance: float = 0.01, relief_mesh=None,
           angular: float = 0.1, print_settings=None, name: str = "SketchCAD part",
           step_relief: bool = False):
    """STEP: the B-rep as modelled, smooth but without depth maps; or with step_relief, the model
    with its depth maps as flat facets (returns (facets, deviation mm)). STL and 3MF:
    print-ready (one clean closed mesh, the relief included, turned, scaled for shrinkage and
    put on the build plate as print_settings say). Returns the PrintExport for STL/3MF."""
    lower = path.lower()
    if lower.endswith((".step", ".stp")):
        if step_relief and relief_mesh is not None:
            from .relief import write_step_mesh
            return write_step_mesh(path, *relief_mesh)
        cq.exporters.export(cq.Workplane().add(shape), path, exportType="STEP")
        return None
    if lower.endswith((".stl", ".3mf")):
        from .model import PrintSettings
        from .printprep import export_print, print_mesh
        tolerance = mesh_tolerance(shape, tolerance)
        pm = print_mesh(shape, relief_mesh, tolerance, angular)
        return export_print(shape, relief_mesh, path, print_settings or PrintSettings(), tolerance, name, pm=pm)
    raise ValueError("Export as .stl, .3mf or .step")


def mesh(shape: cq.Shape, tolerance: float = 0.05, angular: float = 0.2):
    """Triangles for an on-screen preview: (vertices Nx3, faces Mx3)."""
    verts, tris = shape.tessellate(tolerance, angular)
    return np.array([v.toTuple() for v in verts]), np.array(tris, dtype=np.int32)


def preview_tolerance(shape: cq.Shape) -> tuple[float, float]:
    """(chord tolerance mm, angular tolerance rad) fine enough that the on-screen model shows
    its true surface rather than its triangles: about 1/1500 of the model's size, and at most
    ~4.5 degrees between neighbouring triangles."""
    x, y, z = bbox(shape)
    return max(0.001, 0.0007 * math.sqrt(x * x + y * y + z * z)), 0.08


def volume(shape: cq.Shape, tolerance: float = 0.01) -> float:
    """Volume in mm^3 from a fine triangulation. (OpenCASCADE's exact integration is very slow
    on lofted B-spline surfaces; this is within a fraction of a percent and takes milliseconds.)"""
    v, f = mesh(shape, tolerance)
    if len(f) == 0:
        return 0.0
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def bbox(shape: cq.Shape):
    """Tight bounding box size (x, y, z) in mm. (The quick box OpenCASCADE gives by default can be
    a millimetre or more too big around B-spline surfaces.)"""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return x1 - x0, y1 - y0, z1 - z0
