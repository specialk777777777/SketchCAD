"""Drawings in, castable solid out: the whole chain behind one call, for the app, the command line
and the browser version.

    reading = read_views(project)            # parts matched across the drawings (about a second)
    result = build(project, reading)         # the solid, thickened for casting, with its report
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .castable import CastReport, make_castable
from .fuse import Fused, fuse
from .model import PartsSettings, Project, View
from .parts import AXES, Reading, guess_kinds, read, read_drawing, split_sheet

KINDS = ("front", "side", "top")


@dataclass
class Built:
    reading: Reading
    model: Fused
    cast: CastReport


def usable_views(project: Project) -> dict[str, View]:
    """The first front, side and top drawing in use (base drawing first)."""
    out = {}
    vs = sorted((v for v in project.views if v.use_in_model and v.kind in KINDS), key=lambda v: v.id != project.base)
    for v in vs:
        out.setdefault(v.kind, v)
    return out


def views_from_photos(paths: list[str]) -> tuple[list[View], str]:
    """Views for a set of photos: one drawing each, or a single sheet with several drawings on it.
    Works out which is front, side and top. Returns the views and how it could tell."""
    views, boxes = [], None
    if len(paths) == 1:
        sheet = View(paths[0], "front")
        crops = split_sheet(sheet)[:3]
        boxes = crops if len(crops) > 1 else None
        views = [View(paths[0], "front", crop=c) for c in crops] if boxes else [sheet]
    else:
        views = [View(p, "front") for p in paths[:3]]
    named = [next((k for k in KINDS if k in os.path.basename(v.image_path).lower()), None) for v in views]
    if boxes is None and all(named) and len(set(named)) == len(named):
        kinds, why = named, "their file names"
    else:
        kinds, why = guess_kinds([read_drawing(v) for v in views], boxes)
    for v, k in zip(views, kinds):
        v.kind, v.name = k, k.title()
    views.sort(key=lambda v: KINDS.index(v.kind))
    return views, why


def read_views(project: Project) -> Reading:
    vs = usable_views(project)
    if len(vs) < 2:
        raise ValueError("Two drawings from different sides are needed at least (front and side, say).")
    ps = project.parts
    ds = {}
    for k, v in vs.items():
        d = read_drawing(v, k)
        for vid, x, y, what, depth in ps.marks:
            i = d.region_at(x, y) if vid == v.id else 0
            if i:
                d.marks[i] = (what, float(depth))
        ds[k] = d
    base = next((k for k, v in vs.items() if v.id == project.base), "front" if "front" in vs else next(iter(vs)))
    return read(ds, base, ps.size)


def _to_size(m: Fused, size: dict) -> None:
    """Rounding on the grid leaves a typed overall size a fraction of a percent off: scale that away."""
    got = {a: float(np.ptp(m.verts[:, i])) for i, a in enumerate("xyz")}
    k = {a: size[a] / got[a] for a in "xyz" if size.get(a) and got[a] > 0}
    if not k or max(abs(v - 1) for v in k.values()) > .03:
        return      # nothing typed, or the drawings really disagree: leave that visible
    rest = float(np.mean(list(k.values())))     # the other directions along with it, so circles stay round
    for i, a in enumerate("xyz"):
        f = k.get(a, rest)
        m.verts[:, i] *= f
        m.axes[i] = m.axes[i] * f


def build(project: Project, reading: Reading | None = None, progress=None, detail: int | None = None) -> Built:
    ps: PartsSettings = project.parts
    r = reading or read_views(project)
    m = fuse(r, detail or ps.detail, None if ps.blend < 0 else ps.blend, ps.shapes, progress)
    _to_size(m, ps.size)
    if progress:
        progress("Checking it can be cast")
    m, rep = make_castable(m, ps.min_wall, ps.thicken)
    for k, share in m.off.items():
        if share > .04:
            rep.notes.insert(0, ("warning", f"The model misses the {k} drawing by {100 * share:.0f} % of its area: "
                                            "check that its parts are matched right."))
    return Built(r, m, rep)


def export(b: Built, path: str, ps=None):
    """Write the solid as a print-ready STL or 3MF, with the project's shrinkage and orientation."""
    from .model import PrintSettings
    from .printprep import PrintMesh, export_print
    pm = PrintMesh(b.model.verts, b.model.faces, True, b.cast.pieces)
    return export_print(None, None, path, ps or PrintSettings(), pm=pm)
