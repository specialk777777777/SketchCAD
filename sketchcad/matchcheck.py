"""Lay the finished model back over each drawing and measure where they differ.

A step's body is the overlap of its drawings, so where two drawings disagree one of them silently
loses material. For every front, side and top drawing the body's silhouette is compared with the
outline read from that drawing, in mm, and painted onto the drawing itself: green where they agree,
red where the drawing shows material the model doesn't have, blue where the model has extra.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import AXIS_VEC, geometry_views, mesh, preview_tolerance, prepare, resolve_markers
from .model import Project

GREEN, RED, BLUE = (60, 170, 90), (225, 45, 35), (50, 100, 235)


@dataclass
class ViewMatch:
    view_id: str
    name: str
    step: str
    overlap: float        # 0..1: shared area / area covered by either
    missing: float        # mm: how far the drawing reaches past the model, at worst
    extra: float          # mm: how far the model reaches past the drawing, at worst
    where: str            # where the worst difference is, in words
    tolerance: float      # mm: differences under this are drawing noise
    image: np.ndarray     # RGB: the drawing with the comparison painted on it

    @property
    def ok(self) -> bool:
        return max(self.missing, self.extra) <= self.tolerance

    def text(self) -> str:
        t = f"{self.name}: {100 * self.overlap:.1f} % match"
        if self.ok:
            return f"{t}, everywhere within {self.tolerance:.2g} mm."
        if self.missing >= self.extra:
            return (f"{t}. The model stops up to {self.missing:.2f} mm short of this drawing at the {self.where}: "
                    "another drawing in the step trims it there.")
        return f"{t}. The model reaches up to {self.extra:.2f} mm past this drawing at the {self.where}."


def silhouette(verts: np.ndarray, faces: np.ndarray, right, up, lo, px: float, shape) -> np.ndarray:
    """The mesh's shadow along right × up, as a mask (row 0 = lowest v)."""
    img = np.zeros(shape, np.uint8)
    p = np.stack([verts @ right, verts @ up], 1)
    q = np.round((p - lo) / px * 16).astype(np.int32)[faces]
    d1, d2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    for t in q[(d1[:, 0].astype(np.int64) * d2[:, 1] - d1[:, 1].astype(np.int64) * d2[:, 0]) != 0]:
        cv2.fillConvexPoly(img, t.reshape(-1, 1, 2), 1, cv2.LINE_8, 4)
    return img


def _where(at, lo, hi) -> str:
    f = (np.asarray(at) - lo) / np.maximum(hi - lo, 1e-9)
    v = "top" if f[1] > 0.67 else "bottom" if f[1] < 0.33 else ""
    h = "right" if f[0] > 0.67 else "left" if f[0] < 0.33 else ""
    return " ".join(x for x in (v, h) if x) or "middle"


def match_views(project: Project, steps, pixels: int = 900) -> list[ViewMatch]:
    """Compare every front / side / top drawing with its step's body. steps = BuildResult.steps."""
    from scipy import ndimage
    out = []
    bodies = {r.step_id: r.shape for r in steps if r.shape is not None}
    for st in project.steps:
        body = bodies.get(st.id)
        views = geometry_views(project, st)
        if body is None or not any(v.kind in ("front", "side", "top") for v in views):
            continue
        preps = prepare(project, views)
        resolve_markers(project, {p.view.id: p for p in preps}, [])
        verts, faces = mesh(body, *preview_tolerance(body))
        for pv in preps:
            if pv.view.kind not in ("front", "side", "top"):
                continue
            right, up = AXIS_VEC[pv.frame[0]], AXIS_VEC[pv.frame[1]]
            allp = np.concatenate([o for o, _ in pv.outlines_mm])
            sh = np.stack([verts @ right, verts @ up], 1)
            dlo, dhi = allp.min(0), allp.max(0)
            lo, hi = np.minimum(dlo, sh.min(0)), np.maximum(dhi, sh.max(0))
            px = float((hi - lo).max()) / pixels
            lo = lo - 4 * px
            shape = tuple(int(n) for n in np.ceil((hi - lo) / px + 5))[::-1]
            model = silhouette(verts, faces, right, up, lo, px, shape).astype(bool)
            drawn = np.zeros(shape, np.uint8)
            for outer, holes in pv.outlines_mm:
                one = np.zeros(shape, np.uint8)
                for poly, val in [(outer, 1)] + [(h, 0) for h in holes]:
                    cv2.fillPoly(one, [np.round((poly - lo) / px * 16).astype(np.int32).reshape(-1, 1, 2)], val, cv2.LINE_8, 4)
                drawn |= one
            drawn = drawn.astype(bool)

            def worst(a, b):       # how deep a reaches outside b, and where
                only = a & ~b
                if not only.any():
                    return 0.0, (0, 0)
                D = ndimage.distance_transform_edt(~b) * only
                i = np.unravel_index(np.argmax(D), D.shape)
                return max(0.0, float(D[i]) - 1.0) * px, (i[1] * px + lo[0], i[0] * px + lo[1])
            miss, at_m = worst(drawn, model)
            ext, at_e = worst(model, drawn)
            tol = 0.02 * float((dhi - dlo).max())
            union = (drawn | model).sum()
            out.append(ViewMatch(pv.view.id, pv.label, st.name, float((drawn & model).sum() / max(union, 1)), miss, ext,
                                 _where(at_m if miss >= ext else at_e, dlo, dhi), tol,
                                 _overlay(pv, drawn, model, lo, px)))
    return out


def _overlay(pv, drawn, model, lo, px) -> np.ndarray:
    gray = cv2.imread(pv.view.image_path, cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    k = min(1.0, 1400 / max(h, w))
    ow, oh = max(1, round(w * k)), max(1, round(h * k))
    xs, ys = (np.arange(ow) + 0.5) / k, (np.arange(oh) + 0.5) / k
    # Each image column is one u and each row one v, so mapping the two edges is enough.
    u = pv.to_mm(np.stack([xs, np.zeros(ow)], 1))[:, 0]
    v = pv.to_mm(np.stack([np.zeros(oh), ys], 1))[:, 1]
    mx = np.tile(((u - lo[0]) / px).astype(np.float32), (oh, 1))
    my = np.tile(((v - lo[1]) / px).astype(np.float32)[:, None], (1, ow))
    get = lambda m: cv2.remap(m.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0).astype(bool)
    d, m = get(drawn), get(model)
    img = np.repeat(cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA)[:, :, None], 3, 2).astype(np.float32)
    for mask, col, a in ((d & m, GREEN, 0.28), (d & ~m, RED, 0.65), (m & ~d, BLUE, 0.6)):
        img[mask] = img[mask] * (1 - a) + np.array(col, np.float32) * a
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    img[edge] = (30, 110, 60)
    return np.clip(img, 0, 255).astype(np.uint8)
