"""Finishing a step's body: rounded edges, a rounded seam where it joins the model, hollowing.

All of these are OpenCASCADE operations that can refuse a shape (a fillet bigger than the room
it has, a shell through a tight spot). Each tries the size asked for, then smaller ones, and
says so in the warnings instead of failing the build.
"""
from __future__ import annotations

import itertools

import numpy as np
import cadquery as cq

HOLLOW_OPEN = ("closed", "top", "bottom", "front", "back", "left", "right")
_OPEN_DIR = {"top": (0, 0, 1), "bottom": (0, 0, -1), "front": (0, -1, 0), "back": (0, 1, 0),
             "left": (-1, 0, 0), "right": (1, 0, 0)}


def _try_fillet(shape: cq.Shape, r: float, edges, warnings: list[str], what: str) -> cq.Shape:
    if not edges:
        return shape
    for k in (1.0, 0.75, 0.5, 0.3):
        try:
            out = shape.fillet(r * k, edges)
        except Exception:
            continue
        if out.isValid() and out.Solids():
            if k < 1.0:
                warnings.append(f"{what}: only {r * k:.2f} mm of rounding fits (asked {r:g} mm).")
            return out
    warnings.append(f"{what}: the edges couldn't be rounded (too tight for {r:g} mm, or surfaces the "
                    "CAD kernel can't round); left sharp.")
    return shape


def round_edges(body: cq.Shape, r: float, warnings: list[str], label: str) -> cq.Shape:
    """Round every edge of a step's own body."""
    return _try_fillet(body, r, body.Edges(), warnings, f"{label}: rounding its edges")


def seam_edges(result: cq.Shape, a: cq.Shape, b: cq.Shape, tol: float = 1e-3) -> list:
    """Edges of result that lie on both a and b: where a step's body met the model."""
    out = []
    for e in result.Edges():
        try:
            p = cq.Vertex.makeVertex(*e.positionAt(0.5).toTuple())
            if p.distance(a) < tol and p.distance(b) < tol:
                q = cq.Vertex.makeVertex(*e.positionAt(0.25).toTuple())
                if q.distance(a) < tol and q.distance(b) < tol:
                    out.append(e)
        except Exception:
            continue
    return out


def round_seam(result: cq.Shape, model: cq.Shape, body: cq.Shape, r: float, warnings: list[str],
               label: str) -> cq.Shape:
    """Round the seam where body joined (or was cut from) model: a smooth blend, the way a
    jeweller files a head into a shank."""
    edges = seam_edges(result, model, body, max(1e-3, 1e-4 * r))
    if not edges:
        warnings.append(f"{label}: no seam with the model was found to round.")
        return result
    return _try_fillet(result, r, edges, warnings, f"{label}: rounding where it joins")


def _thick(solid: cq.Shape, faces, offset: float) -> cq.Shape:
    """OpenCASCADE's thick solid: remove `faces`, offset the rest inward to a wall."""
    from OCP.BRepOffset import BRepOffset_Skin
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
    from OCP.GeomAbs import GeomAbs_Arc
    from OCP.TopTools import TopTools_ListOfShape
    lst = TopTools_ListOfShape()
    for f in faces:
        lst.Append(f.wrapped)
    mk = BRepOffsetAPI_MakeThickSolid()
    if faces:
        mk.MakeThickSolidByJoin(solid.wrapped, lst, offset, 1e-4, BRepOffset_Skin, True, False, GeomAbs_Arc)
        mk.Build()
        return cq.Shape.cast(mk.Shape())
    # closed hollow: the inward offset of the whole body, cut out of it
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
    off = BRepOffsetAPI_MakeOffsetShape()
    off.PerformByJoin(solid.wrapped, offset, 1e-4, BRepOffset_Skin, True, False, GeomAbs_Arc)
    inner = cq.Shape.cast(off.Shape())
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.TopoDS import TopoDS
    if inner.ShapeType() == "Shell":
        inner = cq.Shape.cast(BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(inner.wrapped)).Solid())
    elif inner.Shells() and not inner.Solids():
        inner = cq.Shape.cast(BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(inner.Shells()[0].wrapped)).Solid())
    if abs(inner.Volume()) < 1e-9:
        raise ValueError("empty offset")
    if inner.Volume() < 0:
        inner = cq.Shape.cast(inner.wrapped.Reversed())
    return solid.cut(inner)


_DIRS = [np.array(d, float) / np.linalg.norm(d)
         for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]
_DIR_COS = 0.89   # every surface normal is within ~27 degrees of one of the 26 directions


def _eroded_hollow(body: cq.Shape, wall: float, open_dir) -> cq.Shape:
    """Fallback hollow for shapes OpenCASCADE can't offset: the inside is the body shrunk by
    intersecting copies of it shifted 26 ways (walls come out between 1 and 1.12 x wall).
    An open side is made by also cutting the inside shifted out through that side."""
    w = wall / _DIR_COS
    inner = body
    for d in _DIRS:
        inner = inner.intersect(body.translate(cq.Vector(*(d * w))))
    if not inner.Solids() or inner.Volume() < 1e-6:
        raise ValueError("nothing left inside")
    out = body.cut(inner)
    if open_dir is not None:
        out = out.cut(inner.translate(cq.Vector(*(np.array(open_dir, float) * (1.5 * w + 0.05)))))
    return out


def hollow(body: cq.Shape, wall: float, open_side: str, warnings: list[str], label: str) -> cq.Shape:
    """Hollow a body to a wall thickness, open on one side (the faces furthest that way) or closed."""
    faces = []
    if open_side in _OPEN_DIR:
        d = np.array(_OPEN_DIR[open_side], float)
        ext = max(float(np.dot(f.Center().toTuple(), d)) for f in body.Faces())
        span = float(np.ptp([np.dot(v.toTuple(), d) for v in body.Vertices()] or [0.0])) or 1.0
        for f in body.Faces():
            try:
                n = np.array(f.normalAt().toTuple())
            except Exception:
                continue
            if float(np.dot(f.Center().toTuple(), d)) > ext - 0.02 * span and n @ d > 0.5:
                faces.append(f)
        if not faces:
            warnings.append(f"{label}: no face looks {open_side}ward to open; the hollow was left closed.")
    vol = body.Volume()

    def hollowed(out):   # OCC sometimes reports success and hands the body back untouched
        return (out is not None and out.isValid() and out.Solids()
                and 1e-6 < out.Volume() < 0.98 * vol)

    for k in (1.0, 0.8, 0.6):
        try:
            sol = body.Solids()[0] if body.Solids() else body
            out = _thick(sol, faces, -wall * k)
        except Exception:
            out = None
        if hollowed(out):
            if k < 1.0:
                warnings.append(f"{label}: hollowed with a {wall * k:.2f} mm wall ({wall:g} mm didn't fit).")
            if not faces:
                warnings.append(f"{label}: the hollow is closed inside. For casting or resin printing add a "
                                "drain hole (a small cut step), or open one side.")
            return out
    try:
        out = _eroded_hollow(body, wall, _OPEN_DIR.get(open_side) if faces else None)
    except Exception:
        out = None
    if hollowed(out):
        if not faces:
            warnings.append(f"{label}: the hollow is closed inside. For casting or resin printing add a "
                            "drain hole (a small cut step), or open one side.")
        return out
    warnings.append(f"{label}: couldn't be hollowed to {wall:g} mm (the CAD kernel can't offset this "
                    "shape: tight curves or thin spots); left solid.")
    return body
