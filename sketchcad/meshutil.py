"""Mesh helpers for the 3D preview: smooth shading with sharp creases kept.

Flat shading (one normal per triangle) makes every facet visible, so a fine model still looks
"pixelated" on screen. Here each triangle corner gets the average normal of the triangles
around that vertex that bend away from it by less than the crease angle; across a sharper
edge (a real corner of the model) the shading stays crisp.
"""
from __future__ import annotations

import math

import numpy as np


def weld(v: np.ndarray, f: np.ndarray, tol: float = 1e-6):
    """Merge vertices closer than tol; drop triangles that collapse."""
    key = np.round(v / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    nf = inv[f]
    keep = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    return v[first], nf[keep]


def shaded(v: np.ndarray, f: np.ndarray, crease_deg: float = 30.0):
    """(corner vertices (3M, 3), faces (M, 3), corner normals (3M, 3)) for smooth shading.
    Vertices are welded first, so faces of the B-rep that meet tangentially shade as one."""
    v, f = weld(np.asarray(v, float), np.asarray(f, np.int64))
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])     # area-weighted
    fu = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    # Corner c of face F gets the sum of the (area-weighted) normals of every face G around its
    # vertex that is within the crease angle of F. Built as (corner, neighbour face) pairs.
    m = len(f)
    cv_ = f.reshape(-1)                                  # vertex of each corner
    cf_ = np.repeat(np.arange(m), 3)                     # face of each corner
    order = np.argsort(cv_, kind="stable")
    sv, sf = cv_[order], cf_[order]                      # incidences grouped by vertex
    starts = np.searchsorted(sv, np.arange(len(v)), "left")
    deg = np.bincount(cv_, minlength=len(v))
    cnt = deg[cv_]                                       # neighbours of each corner
    ci = np.repeat(np.arange(3 * m), cnt)
    first = np.repeat(starts[cv_], cnt)
    within = np.arange(len(ci)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    nf = sf[first + within]                              # neighbour face for each pair
    ok = (fu[nf] * fu[cf_[ci]]).sum(1) >= math.cos(math.radians(crease_deg))
    acc = np.zeros((3 * m, 3))
    np.add.at(acc, ci[ok], fn[nf[ok]])
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    cn = np.where(ln > 0, acc / np.maximum(ln, 1e-30), np.repeat(fu, 3, 0))
    corners = v[f].reshape(-1, 3)
    faces = np.arange(len(corners), dtype=np.int64).reshape(-1, 3)
    return corners, faces, cn
