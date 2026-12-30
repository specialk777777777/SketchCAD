"""Check a drawing set before building and say what's missing or doubtful.

Each finding is an Issue with a level:
  error    the model can't be built until this is fixed
  warning  it will build, but a size or shape is being guessed or two views disagree
  info     worth knowing; nothing is wrong
"""
from __future__ import annotations

import os

from dataclasses import dataclass

import cv2
import numpy as np

from .model import Project
from .cleanup import sheet_in, tilted
from .silhouette import load_gray, view_ink

AXIS_NAME = {"X": "width (X)", "Y": "depth (Y)", "Z": "height (Z)"}


@dataclass
class Issue:
    level: str
    view: str | None
    message: str

    def __str__(self):
        where = f"{self.view}: " if self.view else ""
        return f"[{self.level}] {where}{self.message}"


def check(project: Project) -> list[Issue]:
    from .geometry import (GEOMETRY_KINDS, BuildError, _dim_intervals, _dims_with_details, _has_size, geometry_views,
                           prepare, view_mask, view_reading)
    from .scaling import solve_axis

    issues: list[Issue] = []
    views = [v for v in project.views if v.use_in_model and v.kind in GEOMETRY_KINDS]
    for v in project.views:
        name = v.name or v.kind
        if v.kind == "detail":
            if not v.parent or not v.marker:
                issues.append(Issue("warning", name, "This detail isn't linked to a view yet. Select the "
                                    "main view, use the Detail circle tool around the area it enlarges, "
                                    "and pick this detail."))
            elif not v.boundary:
                issues.append(Issue("warning", name, "Draw the detail's own circle (Detail boundary tool) "
                                    "around the same area on this image, so it can be lined up."))
        if v.parent and not project.view_by_id(v.parent):
            issues.append(Issue("warning", name, "It's linked to a view that was removed."))
        for r in v.reliefs:
            rn = f"Depth map '{r.name or os.path.basename(r.image_path)}'"
            if not os.path.isfile(r.image_path):
                issues.append(Issue("warning", name, f"{rn}: the image file is missing ({r.image_path})."))
            elif v.kind not in ("front", "side", "top") or not v.use_in_model:
                issues.append(Issue("warning", name, f"{rn} is ignored: depth maps go on a front, side or top "
                                    "view that is used in the model."))
            elif r.enabled and not r.applied:
                issues.append(Issue("info", name, f"{rn} isn't applied yet, so the build leaves it out. "
                                    "Press Apply once it's in place."))
            elif r.enabled and r.height == 0 and r.offset == 0 and r.pierce == 0:
                issues.append(Issue("info", name, f"{rn} has zero height and offset, so it changes nothing."))
        if v.kind == "section" and v.section_mode == "loft" and not v.parent:
            issues.append(Issue("info", name, f"Loft station is typed in ({v.station:g}). Drawing a section "
                                "line on the main view sets it for you and keeps it in sync."))
    if not views:
        issues.append(Issue("error", None, "No view is used for the model. Set a view's kind to "
                            "front, side, top or section."))
        return issues
    if not any(_has_size(project, v) for v in views):
        issues.append(Issue("error", None, "There are no dimensions, so the model has no real size. Draw a "
                            "Scale line or add at least one dimension."))
    base = project.base_view()

    # Which model axes are shown and dimensioned.
    shown: dict[str, int] = {"X": 0, "Y": 0, "Z": 0}
    dimensioned: dict[str, int] = {"X": 0, "Y": 0, "Z": 0}
    extrude_normals = set()
    has_3d = False
    for v in views:
        r, u, n = v.frame()
        mode = v.effective_section_mode()
        if (mode in ("revolve", "loft") and v.axis) or mode == "sweep" or v.puff > 0:
            has_3d = True
        if mode == "extrude":
            extrude_normals.add(n)
        shown[r] += 1
        shown[u] += 1
        if v.px_scale():
            dimensioned[r] += 1
            dimensioned[u] += 1
        for d in _dims_with_details(project, v):
            if d.orient in ("h", "d", "r"):
                dimensioned[r] += 1
            if d.orient in ("v", "d", "r"):
                dimensioned[u] += 1
        if v.kind == "section" and mode == "revolve" and not v.axis:
            issues.append(Issue("warning", v.name or v.kind, "Set to revolve but no axis is drawn, "
                                "so it is extruded instead. Draw the centre line with the Revolve axis tool."))
        if v.kind == "section" and v.section_mode == "loft" and not v.axis:
            pass  # linear loft, checked below
    for st in project.steps:
        sv = geometry_views(project, st) if st.enabled else []
        if not sv:
            continue
        # (a sweep profile's origin is only the point that rides on its path, and a path's is
        # where it sits: neither has to match the other drawings)
        missing = [v.name or v.kind for v in sv if not v.origin
                   and v.effective_section_mode() not in ("sweep",)]
        placed = [v for v in sv if v.effective_section_mode() != "sweep"]
        where = f" in step '{st.name}'" if len(project.steps) > 1 else ""
        if not any(_has_size(project, v) for v in sv) and base is not None and base not in sv:
            issues.append(Issue("warning", None, f"No size is given{where}, so it uses the base drawing's "
                                "scale. That's right only if it was drawn and scanned at the same scale. "
                                "Otherwise draw a Scale line on it or add a dimension."))
        if missing and base is not None and base.origin and base in sv:
            issues.append(Issue("info", None, f"Lined up with the base drawing{where} by outline, without "
                                f"an origin of their own: {', '.join(missing)}."))
        elif missing and len(missing) < len(placed):
            issues.append(Issue("warning", None, f"Some drawings{where} have an origin and some don't "
                                f"({', '.join(missing)}). Those are centred on their outline instead, so "
                                "they can land in the wrong place. Mark the origin on each (Model ▸ Set "
                                "origins)."))
        elif missing and len(project.steps) > 1:
            issues.append(Issue("info", None, f"No drawing{where} has an origin, so its body is centred on "
                                "its outline. Mark the origins so the steps line up (Model ▸ Set origins)."))
        modes = [v.effective_section_mode() for v in sv]
        if "sweep" in modes and "path" not in modes:
            issues.append(Issue("error", None, f"There's a sweep profile{where} but no path drawing to sweep it "
                                "along. Add the path (Kind: path), drawn as one line."))
        if "path" in modes and "sweep" not in modes:
            issues.append(Issue("warning", None, f"There's a path drawing{where} but no profile to sweep along "
                                "it. Add a section drawing and set 'Section makes' to sweep."))
        s3d = any(v.effective_section_mode() in ("revolve", "loft") and v.axis for v in sv) or \
            ("sweep" in modes and "path" in modes) or any(v.puff > 0 for v in sv)
        sn = {v.frame()[2] for v in sv if v.effective_section_mode() == "extrude"}
        if not s3d and len(sn) < 2:
            where = f"step '{st.name}'" if len(project.steps) > 1 else "the model"
            issues.append(Issue("error", None, f"Only one viewing direction is used in {where}, so it has "
                                "no depth. Add a second view (front + side, or front + top), or a "
                                "section with a revolve axis."))
    for ax in "XYZ":
        if shown[ax] and not dimensioned[ax]:
            issues.append(Issue("warning", None, f"No dimension sets the {AXIS_NAME[ax]}. Its size comes "
                                "from your drawn proportions. Add one if that size matters."))
        if shown[ax] == 0 and not has_3d:
            issues.append(Issue("warning", None, f"No view shows the {AXIS_NAME[ax]}."))

    # Loft groups.
    lin_groups: dict[str, list] = {}
    axis_lofts = []
    for v in views:
        if v.kind == "section" and v.section_mode == "loft":
            if v.axis:
                axis_lofts.append(v)
            else:
                lin_groups.setdefault(v.frame()[2], []).append(v)
    for n, grp in lin_groups.items():
        st = [v.station for v in grp]
        if len(grp) == 1:
            issues.append(Issue("warning", grp[0].name or "section", "A straight loft needs at least two "
                                "sections in the same plane at different stations (mm)."))
        elif len(set(st)) < len(st):
            issues.append(Issue("error", None, f"Loft sections along {n} share a station. Give each a "
                                "different offset in mm."))
    if len(axis_lofts) == 2:
        issues.append(Issue("info", None, "Two around-axis stations blend symmetrically. Add sections at "
                            "the sides (90° and 270°) for more control over the shank."))
    # Per-view image checks: outline found, stray ink, conflicting dimensions.
    for v in views:
        name = v.name or v.kind
        try:
            gray = load_gray(v.image_path)
        except FileNotFoundError as ex:
            issues.append(Issue("error", name, str(ex)))
            continue
        if v.kind == "path":
            from .sweep import SweepError, path_lines, path_pixels
            try:
                path_pixels(v, gray)
            except SweepError as ex:
                issues.append(Issue("error", name, f"{ex} Crop to the line, or raise 'Close gaps' if it has breaks."))
            wv = project.view_by_id(v.width_rails) if v.width_rails else None
            if v.width_rails and (wv is None or wv.kind != "path"):
                issues.append(Issue("warning", name, "Its width rails must be a path drawing (Kind: path)."))
            elif wv is not None:
                try:
                    _, wclosed, wrails = path_lines(wv, load_gray(wv.image_path))
                    if wrails is None and not wclosed:
                        issues.append(Issue("warning", name, f"Its width rails ({wv.name or 'path'}) show one "
                                            "open line: draw two lines (the two edges), or one closed outline, "
                                            "left to right along the path."))
                except (SweepError, FileNotFoundError) as ex:
                    issues.append(Issue("warning", name, f"Its width rails can't be read: {ex}"))
            continue
        mask, _ = view_mask(v, gray, project)
        if not mask.any():
            issues.append(Issue("error", name, "No closed outline found. Crop to the drawing, raise "
                                "'Close gaps' if lines have breaks, or lower the ink threshold."))
            continue
        reading = view_reading(v, project)
        if reading.bridges:
            n = len(reading.bridges)
            issues.append(Issue("info", name, f"{n} break{'s' if n > 1 else ''} in the lines joined by guesswork "
                                "(dotted violet on the drawing). Use Draw line or Erase where a guess is wrong."))
        if v.cleanup != "off" and tilted(sheet_in(v.image_path, gray)):
            issues.append(Issue("info", name, "The photo looks taken at an angle, which skews the shape. "
                                "Use Straighten photo before you dimension it."))
        ink, f = view_ink(v, gray)
        if f < 1:
            ink = cv2.resize(ink, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        full, _ = view_mask(v, gray, project, keep_both_sides=True)
        edge = cv2.morphologyEx(full, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        near = cv2.dilate(edge, np.ones((15, 15), np.uint8))
        inside = cv2.dilate(full, np.ones((5, 5), np.uint8))
        stray = (ink > 0) & (near == 0) & (inside == 0)
        frac = stray.sum() / max(1, (ink > 0).sum())
        if frac > 0.25:
            issues.append(Issue("warning", name, f"{frac:.0%} of the ink lies outside the outline and is "
                                "ignored (notes, hatching, or an outline that doesn't close). Crop it out "
                                "or raise 'Close gaps' if part of the shape is missing."))
        hs, vs, _, _ = _dim_intervals(v, gray.shape, project)
        for label, iv in (("horizontal", hs), ("vertical", vs)):
            if len(iv) < 2:
                continue
            m = solve_axis(iv)
            worst = max(abs((m(max(a, b)) - m(min(a, b))) - val) / val for a, b, val in iv)
            if worst > 0.01:
                issues.append(Issue("warning", name, f"The {label} dimensions contradict each other "
                                    f"(off by up to {worst:.0%}). Check for a typo or a dimension that "
                                    "spans the wrong points."))

    # Cross-view agreement on shared axes (only where both views are dimensioned on that axis).
    for st in project.steps:
        sv = geometry_views(project, st) if st.enabled else []
        if not sv or any(i.level == "error" for i in issues):
            continue
        try:
            preps = prepare(project, sv)
        except BuildError as ex:
            issues.append(Issue("error", None, str(ex)))
            return issues
        from .geometry import resolve_markers
        link_warn: list[str] = []
        resolve_markers(project, {pv.view.id: pv for pv in preps}, link_warn)
        issues += [Issue("warning", None, w) for w in link_warn]
        angles = sorted(pv.station % 360 for pv in preps if pv.mode == "loft" and pv.revolve_axis)
        if len(angles) >= 2:
            gaps = np.diff(angles + [angles[0] + 360])
            if gaps.max() > 180:
                issues.append(Issue("warning", None, f"Around-axis stations leave a {gaps.max():.0f}° gap. "
                                    "The shape there is guessed; add a section in the gap."))
            if len(set(np.round(angles, 1))) < len(angles):
                issues.append(Issue("warning", None, "Two around-axis sections sit at the same angle. "
                                    "Check their section lines or stations."))
        ext: dict[str, list] = {}
        span: dict[str, list] = {}
        for pv in preps:
            if pv.mode != "extrude":
                continue
            hs, vs, _, _ = _dim_intervals(pv.view, pv.shape_px, project)
            pts = np.concatenate([o for o, _ in pv.outlines_mm])
            for col, iv in ((0, hs), (1, vs)):
                ax = pv.frame[col]
                span.setdefault(ax, []).append((pv.label, float(pts[:, col].min()), float(pts[:, col].max())))
                if iv:
                    ext.setdefault(ax, []).append((pv.label, float(np.ptp(pts[:, col]))))
        # Where each view puts the outline along a shared axis, measured from its origin. Views that
        # agree on the size but not the place have origins that don't mark the same point.
        for ax, lst in span.items():
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    (na, a0, a1), (nb, b0, b1) = lst[i], lst[j]
                    size = max(a1 - a0, b1 - b0, 1e-6)
                    if abs((a1 - a0) - (b1 - b0)) > 0.04 * size:
                        continue        # a size disagreement: reported below
                    shift = ((a0 + a1) - (b0 + b1)) / 2
                    if abs(shift) > max(0.05, 0.02 * size):
                        issues.append(Issue("warning", None, f"{na} and {nb} place the outline "
                                            f"{abs(shift):.2f} mm apart along the {AXIS_NAME[ax]} "
                                            f"({a0:+.2f}…{a1:+.2f} vs {b0:+.2f}…{b1:+.2f} mm from the "
                                            "origin). Check that the Origin marks the same point on both."))
        for ax, lst in ext.items():
            if len(lst) < 2:
                continue
            lo, hi = min(lst, key=lambda t: t[1]), max(lst, key=lambda t: t[1])
            if hi[1] > lo[1] * 1.04:
                issues.append(Issue("warning", None, f"{hi[0]} and {lo[0]} disagree on the "
                                    f"{AXIS_NAME[ax]}: {hi[1]:.2f} vs {lo[1]:.2f} mm. The model takes the "
                                    "smaller. Check the dimensions on both."))
    return issues
