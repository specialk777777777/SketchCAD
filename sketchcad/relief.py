"""Depth-map relief: filigree, engraving and textures from a grayscale height image.

A depth map is laid over a drawing (front, side or top view) as an overlay: moved, scaled and
turned until it sits where it should, then applied. At build time it is projected straight
along that drawing's viewing direction onto the model surface that faces the viewer (or the far
side, with "from back"):

    new surface = old surface + offset + height * brightness        (mm, white = high)

so `height` sets the height difference between black and white and `offset` sets where the
base plane (black) sits relative to the surface: 0 keeps black on the surface and raises the
light parts, a negative offset sinks the base in, so dark parts become engraving.

The relief is built as a fine height-field mesh and merged with the model by robust mesh
booleans (manifold3d). Raised parts are unioned with the model, sunk parts are cut out of it.
The result is a triangle mesh (for STL, the 3D preview, volume and size); the STEP export
stays the smooth B-rep without relief.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .model import Project, Relief, View

MAX_NODES = 600_000       # cap on height samples per relief (keeps memory and time in check)
RELIEF_KINDS = ("front", "side", "top")
_AXIS = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}


class ReliefError(Exception):
    pass


# ----------------------------------------------------------------------------- placement
def relief_affine(r: Relief, depth_shape) -> np.ndarray:
    """2x3 affine: depth-map pixels -> drawing pixels (y down). Rotation is CCW on screen."""
    h, w = depth_shape[:2]
    t = math.radians(r.rotation)
    c, s = math.cos(t) * r.scale, math.sin(t) * r.scale
    m = np.array([[c, s], [-s, c]])
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    tr = np.array([r.x, r.y]) - m @ np.array([cx, cy])
    return np.hstack([m, tr[:, None]])


def relief_corners(r: Relief, depth_shape) -> np.ndarray:
    """The depth map's four corners in drawing pixels."""
    h, w = depth_shape[:2]
    a = relief_affine(r, depth_shape)
    c = np.array([[0, 0], [w, 0], [w, h], [0, h]], float) - 0.5
    return c @ a[:, :2].T + a[:, 2]


def load_depth(path: str):
    """(gray 0..1 float32, alpha 0..1 float32 or None). 16-bit images keep their precision."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ReliefError(f"Could not read depth map {path}")
    scale = 65535.0 if img.dtype == np.uint16 else (1.0 if img.dtype.kind == "f" else 255.0)
    alpha = None
    if img.ndim == 3:
        if img.shape[2] == 4:
            alpha = img[:, :, 3].astype(np.float32) / scale
            img = img[:, :, :3]
        img = img.astype(np.float32).mean(axis=2)
    return img.astype(np.float32) / scale, alpha


def _height_image(r: Relief):
    g, a = load_depth(r.image_path)
    if r.blur > 0:
        g = cv2.GaussianBlur(g, (0, 0), r.blur)
    if r.invert:
        g = 1.0 - g
    return np.clip(g, 0, 1), a


# ----------------------------------------------------------------------------- meshes
def shape_mesh(shape, tolerance: float):
    """B-rep -> (verts, faces) with shared vertices, ready to become a manifold."""
    verts, tris = shape.tessellate(tolerance, 0.15)
    v = np.array([p.toTuple() for p in verts], float)
    f = np.array(tris, np.int64)
    return weld(v, f)


def weld(v: np.ndarray, f: np.ndarray, tol: float = 1e-6):
    key = np.round(v / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    nv = v[first]
    nf = inv[f]
    keep = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    return nv, nf[keep]


def to_manifold(v: np.ndarray, f: np.ndarray):
    import manifold3d as m3
    mesh = m3.Mesh(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.uint32))
    man = m3.Manifold(mesh)
    if man.status() != m3.Error.NoError:
        man = m3.Manifold(mesh.merge())
    if man.status() != m3.Error.NoError:
        raise ReliefError(f"The model mesh is not closed ({man.status()}); cannot merge the relief.")
    return man


def from_manifold(man):
    mesh = man.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3].astype(float), np.asarray(mesh.tri_verts).astype(np.int64)


def shape_to_manifold(shape, tolerance: float):
    return to_manifold(*shape_mesh(shape, tolerance))


def surface_heights(v: np.ndarray, f: np.ndarray, right, up, out, u0, v0, step, nu, nv):
    """Z-buffer: for each node of a regular (u, v) grid, the highest point of the mesh along
    `out` (NaN where the line of sight misses the model)."""
    pu, pv_, pz = v @ right, v @ up, v @ out
    a, b, c = f[:, 0], f[:, 1], f[:, 2]
    # Triangles that face the viewer (and are not edge-on).
    cross = (pu[b] - pu[a]) * (pv_[c] - pv_[a]) - (pu[c] - pu[a]) * (pv_[b] - pv_[a])
    gu, gv = (pu - u0) / step, (pv_ - v0) / step
    tri = np.stack([a, b, c], 1)
    tu, tv = gu[tri], gv[tri]
    i0 = np.maximum(np.ceil(tu.min(1)).astype(np.int64), 0)
    i1 = np.minimum(np.floor(tu.max(1)).astype(np.int64), nu - 1)
    j0 = np.maximum(np.ceil(tv.min(1)).astype(np.int64), 0)
    j1 = np.minimum(np.floor(tv.max(1)).astype(np.int64), nv - 1)
    ok = (np.abs(cross) > 1e-14) & (i1 >= i0) & (j1 >= j0)
    idx = np.nonzero(ok)[0]
    zb = np.full(nu * nv, -np.inf)
    if len(idx) == 0:
        return np.full((nv, nu), np.nan)
    ni = (i1 - i0 + 1)[idx]
    nj = (j1 - j0 + 1)[idx]
    counts = ni * nj
    # Process in chunks so a large triangle count doesn't blow up memory.
    chunk_ends = np.searchsorted(np.cumsum(counts), np.arange(1, 1 + counts.sum() // 4_000_000 + 1) * 4_000_000)
    start = 0
    for end in list(chunk_ends) + [len(idx)]:
        end = int(min(end + 1, len(idx)))
        if end <= start:
            continue
        sel = idx[start:end]
        cnt = counts[start:end]
        rep = np.repeat(np.arange(len(sel)), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        nis = ni[start:end][rep]
        ii = i0[sel][rep] + off % nis
        jj = j0[sel][rep] + off // nis
        t = sel[rep]
        x1, y1 = tu[t, 0], tv[t, 0]
        x2, y2 = tu[t, 1], tv[t, 1]
        x3, y3 = tu[t, 2], tv[t, 2]
        den = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        l1 = ((y2 - y3) * (ii - x3) + (x3 - x2) * (jj - y3)) / den
        l2 = ((y3 - y1) * (ii - x3) + (x1 - x3) * (jj - y3)) / den
        l3 = 1 - l1 - l2
        e = -1e-9
        inside = (l1 >= e) & (l2 >= e) & (l3 >= e)
        z = l1 * pz[a[t]] + l2 * pz[b[t]] + l3 * pz[c[t]]
        np.maximum.at(zb, (jj * nu + ii)[inside], z[inside])
        start = end
    zb[~np.isfinite(zb)] = np.nan
    return zb.reshape(nv, nu)


def _no_pinch(cells: np.ndarray) -> np.ndarray:
    """Drop cells until no two cells of the set touch only at a corner (that would make a
    non-manifold vertex in the slab mesh). Costs at most a few isolated cells."""
    c = cells.copy()
    for _ in range(50):
        a, b = c[:-1, :-1], c[1:, 1:]
        d1 = a & b & ~c[:-1, 1:] & ~c[1:, :-1]
        a2, b2 = c[:-1, 1:], c[1:, :-1]
        d2 = a2 & b2 & ~c[:-1, :-1] & ~c[1:, 1:]
        if not (d1.any() or d2.any()):
            break
        c[1:, 1:] &= ~d1
        c[1:, :-1] &= ~d2
    return c


def slab_mesh(cells: np.ndarray, top: np.ndarray, bottom: np.ndarray, P0, du, dv, dn):
    """Closed mesh over a set of grid cells (nv-1, nu-1) between two height fields (nv, nu).
    Node (j, i) sits at P0 + i*du + j*dv + h*dn."""
    nv, nu = top.shape
    jj, ii = np.mgrid[0:nv, 0:nu]
    base = P0 + ii[..., None] * du + jj[..., None] * dv
    vt = (base + top[..., None] * dn).reshape(-1, 3)
    vb = (base + bottom[..., None] * dn).reshape(-1, 3)
    n = nv * nu
    verts = np.vstack([vt, vb])
    cj, ci = np.nonzero(cells)
    p00 = cj * nu + ci
    p10 = p00 + 1
    p01 = p00 + nu
    p11 = p01 + 1
    # Orientation: (du x dv) is along dn for a right-handed frame, so top faces counter-
    # clockwise in (u, v) point out of the slab.
    sgn = np.sign(np.dot(np.cross(du, dv), dn))
    tops = np.concatenate([np.stack([p00, p10, p11], 1), np.stack([p00, p11, p01], 1)])
    if sgn < 0:
        tops = tops[:, ::-1]
    bots = tops[:, ::-1] + n
    faces = [tops, bots]
    # Walls along cell edges that border a cell outside the set.
    pad = np.zeros((nv + 1, nu + 1), bool)
    pad[1:-1, 1:-1] = cells
    walls = []
    # edge between node (j,i)-(j,i+1): below = cell (j-1,i), above = cell (j,i)
    below, above = pad[:-1, 1:-1], pad[1:, 1:-1]   # shape (nv, nu-1)
    for mask, flip in ((above & ~below, False), (below & ~above, True)):
        j, i = np.nonzero(mask)
        a = j * nu + i
        b = a + 1
        walls.append((a, b, flip))
    # edge between node (j,i)-(j+1,i): left = cell (j,i-1), right = cell (j,i)
    left, right = pad[1:-1, :-1], pad[1:-1, 1:]    # shape (nv-1, nu)
    for mask, flip in ((right & ~left, True), (left & ~right, False)):
        j, i = np.nonzero(mask)
        a = j * nu + i
        b = a + nu
        walls.append((a, b, flip))
    for a, b, flip in walls:
        if flip:
            a, b = b, a
        q = np.concatenate([np.stack([a, b + n, b], 1), np.stack([a, a + n, b + n], 1)])
        faces.append(q if sgn > 0 else q[:, ::-1])
    f = np.concatenate(faces)
    used = np.unique(f)
    remap = np.full(len(verts), -1, np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[f]


# ----------------------------------------------------------------------------- apply
@dataclass
class ReliefPlan:
    relief: Relief
    view: View
    pv: object          # geometry.PreparedView of the drawing, mapped as in its step
    offset: tuple       # step offset (mm)


RELIEF_STAGES = ("final", "step")


def plans_for_step(project: Project, step, preps) -> list[ReliefPlan]:
    by_id = {pv.view.id: pv for pv in preps}
    out = []
    for v in project.views_in_step(step):
        rs = [r for r in v.reliefs if r.applied and r.enabled]  # both stages; caller splits
        if not rs:
            continue
        pv = by_id.get(v.id)
        if pv is None or v.kind not in RELIEF_KINDS:
            continue
        out += [ReliefPlan(r, v, pv, tuple(step.offset)) for r in rs]
    return out


def apply_reliefs(man, plans: list[ReliefPlan], warnings: list[str]):
    """Apply depth maps to a manifold model; returns the new manifold."""
    for pl in plans:
        try:
            man = _apply_one(man, pl, warnings)
        except ReliefError as e:
            warnings.append(f"Depth map '{pl.relief.name or pl.relief.image_path}': {e}")
    return man


def _apply_one(man, pl: ReliefPlan, warnings: list[str]):
    r, pv = pl.relief, pl.pv
    label = r.name or pl.view.name or pl.view.kind
    g, alpha = _height_image(r)
    ra, ua, _ = pv.frame
    right, up = _AXIS[ra], _AXIS[ua]
    out = np.cross(right, up)
    if r.from_back:
        out = -out
    off = np.array(pl.offset, float)

    # Footprint of the depth map in model-plane mm.
    corners = pv.to_mm(relief_corners(r, g.shape))
    v, f = from_manifold(man)
    vu, vv = (v - off) @ right, (v - off) @ up
    u_lo = max(corners[:, 0].min(), vu.min())
    u_hi = min(corners[:, 0].max(), vu.max())
    v_lo = max(corners[:, 1].min(), vv.min())
    v_hi = min(corners[:, 1].max(), vv.max())
    if u_hi <= u_lo or v_hi <= v_lo:
        raise ReliefError("it does not overlap the model.")
    step = max(r.resolution, 1e-3)
    area_nodes = ((u_hi - u_lo) / step + 1) * ((v_hi - v_lo) / step + 1)
    if area_nodes > MAX_NODES:
        new = step * math.sqrt(area_nodes / MAX_NODES)
        warnings.append(f"Depth map '{label}': resolution coarsened from {step:.3f} to {new:.3f} mm "
                        "to keep the mesh a workable size.")
        step = new
    nu = int(math.floor((u_hi - u_lo) / step)) + 2
    nv = int(math.floor((v_hi - v_lo) / step)) + 2
    u0, v0 = u_lo - step * 0.5, v_lo - step * 0.5

    # Sample the depth map at every node: mm -> drawing px -> depth px.
    U, V = np.meshgrid(u0 + np.arange(nu) * step, v0 + np.arange(nv) * step)
    ou = pv.umap.inverse(U.ravel() + pv.center[0])
    ov = pv.vmap.inverse(V.ravel() + pv.center[1])
    h_img, w_img = pv.shape_px
    x = (w_img - ou) if pv.view.flip_h else ou
    y = ov if pv.view.flip_v else (h_img - ov)
    inv = cv2.invertAffineTransform(relief_affine(r, g.shape))
    dx = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]
    dy = inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
    mx = dx.reshape(nv, nu).astype(np.float32)
    my = dy.reshape(nv, nu).astype(np.float32)
    gs = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = np.ones_like(g) if alpha is None else alpha
    wgt = cv2.remap(inside.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    d = (r.offset + r.height * gs.astype(float)) * np.clip(wgt, 0, 1)

    # Surface under every node, along the projection direction.
    proj_v = v - off
    h0 = surface_heights(proj_v, f, right, up, out, u0, v0, step, nu, nv)
    hit = np.isfinite(h0)
    if not hit.any():
        raise ReliefError("its footprint does not land on the model.")
    h0f = np.where(hit, h0, 0.0)
    q = lambda a: np.stack([a[:-1, :-1], a[1:, :-1], a[:-1, 1:], a[1:, 1:]])
    hq = q(h0f)
    cell_ok = q(hit).all(0) & ((hq.max(0) - hq.min(0)) < 3.0 * step)
    dq = q(d)
    eps = 1e-4
    sink = 0.02 + 0.05 * step
    P0 = off + u0 * right + v0 * up
    du, dv = step * right, step * up

    raise_cells = _no_pinch(cell_ok & (dq.max(0) > eps))
    # Cuts also reach the cells along the rim of a surface (one corner on it, others falling
    # away), on the highest surface nearby, so no thin uncut lip is left at the edge.
    hd = cv2.dilate(np.where(hit, h0, -1e9).astype(np.float64), np.ones((3, 3), np.uint8))
    hdq = q(hd)
    rim_ok = q(hit).any(0) & ((hdq.max(0) - hdq.min(0)) < 3.0 * step)
    cut_cells = _no_pinch(rim_ok & (dq.min(0) < -eps))
    n_raise, n_cut = int(raise_cells.sum()), int(cut_cells.sum())
    if n_raise == 0 and n_cut == 0:
        warnings.append(f"Depth map '{label}' changes nothing (flat image, or zero height and offset).")
        return man

    if n_cut:
        hc = np.where(hd > -1e8, hd, 0.0)
        top = hc + max(sink, 0.05)
        bot = np.minimum(hc + np.minimum(d, 0), top - 1e-3)
        cv_, cf = slab_mesh(cut_cells, top, bot, P0, du, dv, out)
        man = man - to_manifold(cv_, cf)
    if n_raise:
        top = h0f + np.maximum(d, 0)
        bot = np.minimum(h0f - sink, top - 1e-3)
        rv, rf = slab_mesh(raise_cells, top, bot, P0, du, dv, out)
        man = man + to_manifold(rv, rf)
    if man.is_empty():
        raise ReliefError("nothing is left after the relief; check its offset.")
    return man


def mesh_volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def write_stl(path: str, v: np.ndarray, f: np.ndarray) -> None:
    """Binary STL."""
    tri = v[f].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.maximum(ln, 1e-30), 0).astype(np.float32)
    rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as fh:
        fh.write(b"SketchCAD relief mesh".ljust(80, b" "))
        fh.write(np.uint32(len(f)).tobytes())
        fh.write(rec.tobytes())
