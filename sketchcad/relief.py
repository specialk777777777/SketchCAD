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


def _height_image(r: Relief, blur: bool = True):
    g, a = load_depth(r.image_path)
    if blur and r.blur > 0:
        g = cv2.GaussianBlur(g, (0, 0), r.blur)
    if r.invert:
        g = 1.0 - g
    return np.clip(g, 0, 1), a


# ----------------------------------------------------------------------------- meshes
def shape_mesh(shape, tolerance: float):
    """B-rep -> (verts, faces) with shared vertices, ready to become a manifold."""
    # A fine angular tolerance too: the relief sits on this mesh, so its facets would show
    # through as flat patches on a curved surface.
    verts, tris = shape.tessellate(tolerance, 0.05)
    v = np.array([p.toTuple() for p in verts], float)
    f = np.array(tris, np.int64)
    return weld(v, f)


from .meshutil import weld  # noqa: E402  (kept here for older imports)


def to_manifold(v: np.ndarray, f: np.ndarray):
    import manifold3d as m3

    def attempt(f, merge=False):
        mesh = m3.Mesh(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.uint32))
        try:
            man = m3.Manifold(mesh.merge() if merge else mesh)
        except getattr(m3, "ManifoldError", ()) as ex:       # version 4 raises where 3 set a status
            return None, str(ex)
        ok = man.status() == m3.Error.NoError
        return (man, "") if ok else (None, str(man.status()))
    man, why = attempt(f)
    if man is None:
        man, why = attempt(f, merge=True)
    if man is None:
        man, _ = attempt(fill_cracks(v, f))
    if man is None:
        raise ReliefError(f"The model mesh is not closed ({why}); cannot merge the relief.")
    return man


def fill_cracks(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Close hairline openings in a mesh: where three surfaces meet, the CAD kernel's triangles now
    and then miss each other by a few microns. Only tiny loops are filled; a real hole stays open."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype(np.int64)
    n = int(f.max()) + 1
    one_sided = ~np.isin(e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0])
    nxt: dict[int, list[int]] = {}
    for a, b in e[one_sided].tolist():
        nxt.setdefault(b, []).append(a)       # the filling triangles run along the edge the other way
    size, new = float(np.linalg.norm(np.ptp(v, axis=0))), []
    while nxt:
        start = next(iter(nxt))
        loop, at = [start], start
        while at in nxt and len(loop) < 40:
            to = nxt[at].pop()
            if not nxt[at]:
                del nxt[at]
            if to in loop:                    # closed (perhaps after a tail, which then stays open)
                loop = loop[loop.index(to):]
                p = v[loop]
                if len(loop) >= 3 and np.linalg.norm(np.ptp(p, axis=0)) < 0.01 * size:
                    # Fan from the corner that gives the shortest cuts across the loop
                    k = min(range(len(loop)), key=lambda i: float(np.linalg.norm(p - p[i], axis=1).sum()))
                    loop = loop[k:] + loop[:k]
                    new += [(loop[0], loop[i], loop[i + 1]) for i in range(1, len(loop) - 1)]
                break
            loop.append(to)
            at = to
    return np.concatenate([f, np.array(new, f.dtype)]) if new else f


def from_manifold(man):
    mesh = man.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3].astype(float), np.asarray(mesh.tri_verts).astype(np.int64)


def shape_to_manifold(shape, tolerance: float):
    return to_manifold(*shape_mesh(shape, tolerance))


def surface_heights(v: np.ndarray, f: np.ndarray, right, up, out, u0, v0, step, nu, nv,
                    below: np.ndarray | None = None, front: float = 0.0):
    """Z-buffer: for each node of a regular (u, v) grid, the highest point of the mesh along
    `out` (NaN where the line of sight misses the model).

    With `below` (nv, nu), only points lower than it count, and with `front` (+1 or -1, the
    sign of the projected area of a triangle that faces `out`) only triangles facing away:
    together, that is where the material under `below` ends, the first exit downwards."""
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
    if front:
        ok &= cross * front < 0
    lim = None if below is None else np.where(np.isfinite(below), below, -np.inf).ravel()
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
        node = jj * nu + ii
        if lim is not None:
            inside &= z < lim[node] - 1e-6
        np.maximum.at(zb, node[inside], z[inside])
        start = end
    zb[~np.isfinite(zb)] = np.nan
    return zb.reshape(nv, nu)


def _no_pinch(cells: np.ndarray, periodic: bool = False) -> np.ndarray:
    """Drop cells until no two cells of the set touch only at a corner (that would make a
    non-manifold vertex in the slab mesh). Costs at most a few isolated cells. With
    `periodic`, the last column of cells is next to the first (a band wrapped all the way)."""
    c = cells.copy()
    for _ in range(50):
        nb = np.roll(c, -1, 1) if periodic else None
        if periodic:
            # (j, i) & (j+1, i+1) without (j, i+1) and (j+1, i); and the other diagonal.
            d1 = c[:-1] & nb[1:] & ~nb[:-1] & ~c[1:]
            d2 = nb[:-1] & c[1:] & ~c[:-1] & ~nb[1:]
        else:
            d1 = c[:-1, :-1] & c[1:, 1:] & ~c[:-1, 1:] & ~c[1:, :-1]
            d2 = c[:-1, 1:] & c[1:, :-1] & ~c[:-1, :-1] & ~c[1:, 1:]
        if not (d1.any() or d2.any()):
            break
        if periodic:
            c[1:] &= ~np.roll(d1, 1, 1)
            c[1:] &= ~d2
        else:
            c[1:, 1:] &= ~d1
            c[1:, :-1] &= ~d2
    return c


def grid_mesh(cells: np.ndarray, top: np.ndarray, bot: np.ndarray, periodic: bool = False):
    """Closed mesh over a set of grid cells between two sheets of nodes, top and bot (nv, nu, 3).
    Cells are (nv-1, nu-1), or (nv-1, nu) with `periodic` (the band closes around, the last
    column of cells joining node column 0). Faces point out of the slab."""
    nv, nu = top.shape[:2]
    n = nv * nu
    verts = np.vstack([top.reshape(-1, 3), bot.reshape(-1, 3)])
    nc = cells.shape[1]
    cj, ci = np.nonzero(cells)
    ci1 = (ci + 1) % nu
    p00, p10 = cj * nu + ci, cj * nu + ci1
    p01, p11 = p00 + nu, p10 + nu
    tops = np.concatenate([np.stack([p00, p10, p11], 1), np.stack([p00, p11, p01], 1)])
    faces = [tops, tops[:, ::-1] + n]
    # Walls along every boundary edge, each walked the way the top faces walk it.
    pad = np.zeros((cells.shape[0] + 2, nc + 2), bool)
    pad[1:-1, 1:-1] = cells
    if periodic:
        pad[1:-1, 0], pad[1:-1, -1] = cells[:, -1], cells[:, 0]
    inner = pad[1:-1, 1:-1]
    for nbr, a, b in ((pad[:-2, 1:-1], p00, p10), (pad[1:-1, 2:], p10, p11),
                      (pad[2:, 1:-1], p11, p01), (pad[1:-1, :-2], p01, p00)):
        m = (inner & ~nbr)[cj, ci]
        a, b = a[m], b[m]
        faces.append(np.concatenate([np.stack([b, a, a + n], 1), np.stack([b, a + n, b + n], 1)]))
    f = np.concatenate(faces)
    used = np.unique(f)
    remap = np.full(len(verts), -1, np.int64)
    remap[used] = np.arange(len(used))
    v, f = verts[used], remap[f]
    if len(f) and _signed_volume(v, f) < 0:
        f = f[:, ::-1]
    return v, f


def _signed_volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def slab_mesh(cells: np.ndarray, top: np.ndarray, bottom: np.ndarray, P0, du, dv, dn):
    """Closed mesh over a set of grid cells (nv-1, nu-1) between two height fields (nv, nu).
    Node (j, i) sits at P0 + i*du + j*dv + h*dn."""
    nv, nu = top.shape
    jj, ii = np.mgrid[0:nv, 0:nu]
    base = P0 + ii[..., None] * np.asarray(du) + jj[..., None] * np.asarray(dv)
    dn = np.asarray(dn, float)
    return grid_mesh(cells, base + top[..., None] * dn, base + bottom[..., None] * dn)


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


def _sampler(r: Relief, pv, g, alpha):
    """sample(U, V) -> (brightness 0..1, coverage 0..1) of the depth map at drawing mm (U, V)."""
    h_img, w_img = pv.shape_px
    inv = cv2.invertAffineTransform(relief_affine(r, g.shape))
    inside = (np.ones_like(g) if alpha is None else alpha).astype(np.float32)

    def sample(U, V, period=None):
        """period: (dU, dV) mm step along which the map repeats seamlessly (one image length)."""
        def px(U, V):
            ou = pv.umap.inverse(U.ravel() + pv.center[0])
            ov = pv.vmap.inverse(V.ravel() + pv.center[1])
            x = (w_img - ou) if pv.view.flip_h else ou
            y = ov if pv.view.flip_v else (h_img - ov)
            return (inv[0, 0] * x + inv[0, 1] * y + inv[0, 2], inv[1, 0] * x + inv[1, 1] * y + inv[1, 2])
        shp = U.shape
        mx, my = px(U, V)
        gg, ins = g, inside
        if period is not None:
            # Repeat along the image axis the period runs along: wrap that coordinate into the
            # image and pad the image with its own other end, so copies join without a seam.
            ax, ay = px(U.ravel()[:1] + np.array([0.0, period[0]]), V.ravel()[:1] + np.array([0.0, period[1]]))
            k = 0 if abs(ax[1] - ax[0]) >= abs(ay[1] - ay[0]) else 1
            n = g.shape[1 - k]
            pad = 3 + int(math.ceil(3 * r.blur))
            if k == 0:
                mx = (mx + 0.5) % n - 0.5 + pad
                gg, ins = (np.pad(a, ((0, 0), (pad, pad)), mode="wrap") for a in (g, inside))
            else:
                my = (my + 0.5) % n - 0.5 + pad
                gg, ins = (np.pad(a, ((pad, pad), (0, 0)), mode="wrap") for a in (g, inside))
        if r.blur > 0:   # after the padding, so a repeating map stays seamless
            gg = cv2.GaussianBlur(gg, (0, 0), r.blur)
        mx = mx.reshape(shp).astype(np.float32)
        my = my.reshape(shp).astype(np.float32)
        # Bicubic: smooth slopes between depth-map pixels instead of little linear ramps.
        gs = np.clip(cv2.remap(gg, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1)
        wgt = cv2.remap(ins, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return gs.astype(float), np.clip(wgt, 0, 1).astype(float)
    return sample


@dataclass
class _Grid:
    """Where the relief goes: node (j, i) of the surface is B + h0 * D (D a unit direction out of
    the surface); h0 is NaN where the model isn't there. `exit_below(h)` gives, per node, where
    the material under height h ends (the next surface down along D)."""
    h0: np.ndarray
    B: np.ndarray
    D: np.ndarray
    U: np.ndarray           # drawing mm of each node, for sampling the depth map
    V: np.ndarray
    step: float
    periodic: bool
    exit_below: object
    period: tuple | None = None   # (dU, dV) drawing mm of one depth-map copy, when it repeats
    place: object = None          # place(i, j, h): 3D points at fractional node (i, j), height h


def _coarsen(step, nodes, label, warnings):
    if nodes > MAX_NODES:
        new = step * math.sqrt(nodes / MAX_NODES)
        warnings.append(f"Depth map '{label}': resolution coarsened from {step:.3f} to {new:.3f} mm "
                        "to keep the mesh a workable size.")
        return new
    return step


def _project_grid(man, pl: ReliefPlan, g, label, warnings) -> _Grid:
    """Straight projection along the drawing's viewing direction."""
    r, pv = pl.relief, pl.pv
    ra, ua, _ = pv.frame
    right, up = _AXIS[ra], _AXIS[ua]
    out = np.cross(right, up)
    if r.from_back:
        out = -out
    front = float(np.sign(np.dot(np.cross(right, up), out)))
    off = np.array(pl.offset, float)
    corners = pv.to_mm(relief_corners(r, g.shape))
    v, f = from_manifold(man)
    v = v - off
    vu, vv = v @ right, v @ up
    u_lo, u_hi = max(corners[:, 0].min(), vu.min()), min(corners[:, 0].max(), vu.max())
    v_lo, v_hi = max(corners[:, 1].min(), vv.min()), min(corners[:, 1].max(), vv.max())
    if u_hi <= u_lo or v_hi <= v_lo:
        raise ReliefError("it does not overlap the model.")
    step = max(r.resolution, 1e-3)
    step = _coarsen(step, ((u_hi - u_lo) / step + 1) * ((v_hi - v_lo) / step + 1), label, warnings)
    nu = int(math.floor((u_hi - u_lo) / step)) + 2
    nv = int(math.floor((v_hi - v_lo) / step)) + 2
    u0, v0 = u_lo - step * 0.5, v_lo - step * 0.5
    U, V = np.meshgrid(u0 + np.arange(nu) * step, v0 + np.arange(nv) * step)
    h0 = surface_heights(v, f, right, up, out, u0, v0, step, nu, nv)
    B = off + U[..., None] * right + V[..., None] * up
    D = np.broadcast_to(out, B.shape)
    ex = lambda h: surface_heights(v, f, right, up, out, u0, v0, step, nu, nv, below=h, front=front)

    def place(i, j, h):
        return off + (u0 + i * step)[:, None] * right + (v0 + j * step)[:, None] * up + h[:, None] * out
    return _Grid(h0, B, D, U, V, step, False, ex, None, place)


def _polygon_props(poly):
    p = np.asarray(poly, float)
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    area = cr.sum() / 2.0
    if abs(area) < 1e-12:
        return area, p.mean(0), p
    c = np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6.0 * area)
    # evenly spaced along the outline, so dense patches of vertices don't skew the radius
    seg = np.hypot(x1 - x, y1 - y)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], 361)[:-1]
    loop = np.vstack([p, p[:1]])
    even = np.stack([np.interp(t, s, loop[:, 0]), np.interp(t, s, loop[:, 1])], 1)
    return area, c, even


_PERP = {"X": ("Y", "Z"), "Y": ("Z", "X"), "Z": ("X", "Y")}


def band_axis_info(man, letter: str, at: float):
    """Slice the model across axis `letter` at coordinate `at`. Returns (centre (3,), outer
    radius, inner radius or None, hole area) of the band there: the centre is that of the
    largest hole (the finger hole), or of the largest piece when there is no hole."""
    e1, e2 = (_AXIS[x] for x in _PERP[letter])
    a = _AXIS[letter]
    M = np.vstack([e1, e2, a]).astype(float)
    mat = np.hstack([M, [[0.0], [0.0], [-at]]])
    polys = man.transform(mat).slice(0.0).to_polygons()
    props = [_polygon_props(p) for p in polys if len(p) >= 3]
    holes = [p for p in props if p[0] < 0]
    outers = [p for p in props if p[0] > 0]
    if not outers:
        return None
    if holes:
        hole = max(holes, key=lambda p: -p[0])
        c2 = hole[1]
        r_in = float(np.median(np.hypot(*(hole[2] - c2).T)))
        hole_area = -hole[0]
    else:
        c2, r_in, hole_area = max(outers, key=lambda p: p[0])[1], None, 0.0
    # the piece around the centre (with a hole: the outline holding it; else the largest)
    holds = [p for p in outers if cv2.pointPolygonTest(p[2].astype(np.float32), (float(c2[0]), float(c2[1])),
                                                        False) >= 0]
    ring = max(holds or outers, key=lambda p: p[0])
    r_out = float(np.median(np.hypot(*(ring[2] - c2).T)))
    centre = c2[0] * e1 + c2[1] * e2 + at * a
    return centre, r_out, r_in, hole_area


def _wrap_grid(man, pl: ReliefPlan, g, label, warnings) -> _Grid:
    """The depth map wrapped around a band. Seen in this drawing, the band's axis lies along
    one image direction; along the other, distance from the axis is unrolled into distance
    around the band (arc length at the surface), so a map placed on the middle of the band sits
    on the side facing the viewer and anything wider wraps on around it. Heights go out along
    the radius (in, on the inside of the band)."""
    r, pv = pl.relief, pl.pv
    ra, ua, na = pv.frame
    letters = [ra, ua]
    off = np.array(pl.offset, float)
    corners = pv.to_mm(relief_corners(r, g.shape))
    v, f = from_manifold(man)
    want = (r.wrap_axis or "auto").upper()
    if want in ("X", "Y", "Z") and want not in letters:
        raise ReliefError(f"its wrap axis {want} points straight out of this drawing; wrap it on a drawing "
                          "that shows the band from the side, where the axis lies in the picture.")
    cand = [want] if want in letters else letters
    best = None
    for L in cand:
        k = letters.index(L)
        a = _AXIS[L]
        va = (v - off) @ a
        lo, hi = max(corners[:, k].min(), va.min()), min(corners[:, k].max(), va.max())
        if hi <= lo:
            continue
        info = band_axis_info(man, L, (lo + hi) / 2 + off @ a)
        if info is None:
            continue
        score = (info[3], -np.ptp(va))   # a finger hole wins, then the shorter direction
        if best is None or score > best[0]:
            best = (score, L, k, lo, hi, info)
    if best is None:
        raise ReliefError("it does not overlap the model.")
    _, L, k, z_lo, z_hi, (ctr, r_out, r_in, _) = best
    inside = bool(r.from_back)
    if inside and r_in is None:
        raise ReliefError("the model has no hole there to wrap the inside of.")
    R = r_in if inside else r_out
    if not R or R < 1e-3:
        raise ReliefError("could not find the band's radius.")
    s = -1.0 if inside else 1.0
    a = _AXIS[L]
    chat = _AXIS[letters[1 - k]]          # the image direction that is unrolled
    o = np.cross(_AXIS[ra], _AXIS[ua])    # towards the viewer: angle 0
    cb = chat * s                          # inside, turned so the map reads right from within
    front = s * float(np.sign(np.dot(cb, np.cross(a, o))))
    c_axis = float((ctr - off) @ chat)
    cc = corners[:, 1 - k]
    c_mid = float(cc.mean())
    s_c = c_mid - c_axis
    th_c = s_c / R
    circ = 2 * math.pi * R
    periodic = r.repeat > 0 or (cc.max() - cc.min()) >= circ
    step = max(r.resolution, 1e-3)
    if periodic:
        x_lo, x_hi = -circ / 2, circ / 2
    else:
        x_lo, x_hi = max(cc.min() - c_mid, -circ / 2), min(cc.max() - c_mid, circ / 2)
    step = _coarsen(step, ((x_hi - x_lo) / step + 1) * ((z_hi - z_lo) / step + 1), label, warnings)
    if periodic:
        nu = max(int(math.ceil(circ / step)), 8)
        step = circ / nu
        x0 = -circ / 2
    else:
        nu = int(math.floor((x_hi - x_lo) / step)) + 2
        x0 = x_lo - step * 0.5
    nv = int(math.floor((z_hi - z_lo) / step)) + 2
    z0 = z_lo - step * 0.5
    X, Z = np.meshgrid(x0 + np.arange(nu) * step, z0 + np.arange(nv) * step)

    # The model in band coordinates: (arc at radius R, along the axis, radius).
    q = v - ctr
    th = np.arctan2(q @ cb, q @ o) - th_c
    th = (th + math.pi) % (2 * math.pi) - math.pi
    rho = np.hypot(q @ cb, q @ o)
    P = np.stack([th * R, (v - off) @ a, s * rho], 1)
    T = P[f]                                       # per-triangle copies, to unwrap the seam
    tx = T[:, :, 0]
    seam = np.ptp(tx, 1) > circ / 2
    T[seam] = np.where((tx[seam] < 0)[..., None], T[seam] + [circ, 0, 0], T[seam])
    T = np.concatenate([T, T[seam] - [circ, 0, 0]])
    Pv, Pf = T.reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3)
    ex_, ey_, ez_ = np.eye(3)
    h0 = surface_heights(Pv, Pf, ex_, ey_, ez_, x0, z0, step, nu, nv)
    thn = X / R + th_c
    B = ctr - (ctr @ a) * a + (off @ a + Z)[..., None] * a
    D = s * (np.cos(thn)[..., None] * o + np.sin(thn)[..., None] * cb)
    period = None
    if r.repeat > 0:
        per = circ / r.repeat
        width = float(cc.max() - cc.min())
        C = c_mid + X * width / per      # stretched to fit; the sampler repeats the image
        period = (0.0, width) if k == 0 else (width, 0.0)
        if abs(per / width - 1) > 0.02:
            warnings.append(f"Depth map '{label}': {r.repeat} copies around the band (radius {R:.2f} mm), "
                            f"each {'stretched' if per > width else 'squeezed'} {abs(per / width - 1) * 100:.0f}% "
                            "around to fit.")
    else:
        C = c_mid + X
    U, V = (Z, C) if k == 0 else (C, Z)
    ex = lambda h: surface_heights(Pv, Pf, ex_, ey_, ez_, x0, z0, step, nu, nv, below=h, front=front)

    def place(i, j, h):
        t = (x0 + i * step) / R + th_c
        z = off @ a + z0 + j * step
        dirs = s * (np.cos(t)[:, None] * o + np.sin(t)[:, None] * cb)
        return ctr - (ctr @ a) * a + z[:, None] * a + h[:, None] * dirs
    return _Grid(h0, B, D, U, V, step, periodic, ex, period, place)


def _cells(a, periodic):
    """The four corner values of every cell."""
    a1 = np.roll(a, -1, 1) if periodic else a[:, 1:]
    a0 = a if periodic else a[:, :-1]
    return np.stack([a0[:-1], a0[1:], a1[:-1], a1[1:]])


def _pad_cols(a, n, periodic):
    if periodic:
        return np.concatenate([a[:, -n:], a, a[:, :n]], 1)
    return np.pad(a, ((0, 0), (n, n)), mode="edge")


def _dilate(a, periodic):
    p = _pad_cols(a, 1, periodic).astype(np.float64)
    return cv2.dilate(p, np.ones((3, 3), np.uint8))[:, 1:-1]


def _normals(G: _Grid, h):
    """Unit surface normals at the nodes (towards D), from the lightly smoothed heights."""
    p = _pad_cols(h, 4, G.periodic)
    p = cv2.GaussianBlur(p, (0, 0), 1.0, borderType=cv2.BORDER_REPLICATE)[:, 4:-4]
    S = G.B + p[..., None] * G.D
    if G.periodic:
        Si = (np.roll(S, -1, 1) - np.roll(S, 1, 1)) / 2
    else:
        Si = np.gradient(S, axis=1)
    Sj = np.gradient(S, axis=0)
    n = np.cross(Si, Sj)
    n *= np.sign(np.einsum("...k,...k->...", n, G.D))[..., None]
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    # never tip more than ~70 degrees away from the projection direction
    c = np.einsum("...k,...k->...", n, G.D)[..., None]
    n = np.where(c < 0.35, n + (0.35 - c) * G.D, n)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def _fill_nearest(a, periodic):
    """NaNs take the value of the nearest finite node (by repeated 3x3 spreading)."""
    a = a.copy()
    for _ in range(200):
        bad = ~np.isfinite(a)
        if not bad.any() or bad.all():
            break
        p = _pad_cols(np.where(bad, 0.0, a), 1, periodic)
        w = _pad_cols((~bad).astype(float), 1, periodic)
        k = np.ones((3, 3))
        sm = cv2.filter2D(p, -1, k, borderType=cv2.BORDER_CONSTANT)[:, 1:-1]
        cnt = cv2.filter2D(w, -1, k, borderType=cv2.BORDER_CONSTANT)[:, 1:-1]
        fill = bad & (cnt > 0)
        a[fill] = sm[fill] / cnt[fill]
    return np.where(np.isfinite(a), a, 0.0)


def _bilinear(a, i, j, periodic):
    nv, nu = a.shape
    i0 = np.floor(i).astype(np.int64)
    j0 = np.clip(np.floor(j).astype(np.int64), 0, nv - 2)
    fi, fj = i - i0, np.clip(j - j0, 0, 1)
    if periodic:
        ia, ib = i0 % nu, (i0 + 1) % nu
    else:
        i0 = np.clip(i0, 0, nu - 2)
        fi = np.clip(i - i0, 0, 1)
        ia, ib = i0, i0 + 1
    return ((1 - fi) * (1 - fj) * a[j0, ia] + fi * (1 - fj) * a[j0, ib]
            + (1 - fi) * fj * a[j0 + 1, ia] + fi * fj * a[j0 + 1, ib])


def _solid_parts(man, min_volume: float = 1e-3):
    return [p for p in man.decompose() if p.volume() > min_volume]


def _hole_cutters(G: _Grid, F, top, bot, up: int = 4):
    """Solids that cut right through where F < 0: the outline of each hole is traced between
    the nodes (so the walls are smooth, not stepped like the grid) and pushed through the
    material from above `top` to below `bot`, both heights along D."""
    import manifold3d as m3
    nv, nu = F.shape
    pad = 2 if G.periodic else 0
    Fp = _pad_cols(F, 2, True)[:, 2 - pad:nu + 2 + pad] if G.periodic else F
    big = cv2.resize(Fp.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    mask = np.zeros((big.shape[0] + 2, big.shape[1] + 2), np.uint8)
    mask[1:-1, 1:-1] = big < 0
    cons, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    def grid_pts(c):
        # The traced outline steps from pixel to pixel; smooth it along its length first (about
        # a node's spacing), or the hole walls catch the light in stripes.
        c = c.reshape(-1, 2).astype(np.float32)
        if len(c) >= 8:
            k = int(2 * up + 1)
            c = cv2.GaussianBlur(np.concatenate([c[-k:], c, c[:k]])[:, None, :], (1, 0), sigmaX=0,
                                 sigmaY=up * 0.75)[k:-k, 0, :]
        c = cv2.approxPolyDP(c[:, None, :], 0.12, True).reshape(-1, 2).astype(float) - 1.0
        pts = (c + 0.5) / up - 0.5
        pts[:, 0] -= pad
        x, y = pts[:, 0], pts[:, 1]
        if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:   # counter-clockwise for manifold
            pts = pts[::-1]
        return pts
    region = m3.CrossSection()
    for k, c in enumerate(cons):
        if hier[0][k][3] != -1 or len(c) < 3:
            continue
        piece = m3.CrossSection(grid_pts(c))
        ch = hier[0][k][2]
        while ch != -1:
            if len(cons[ch]) >= 3:
                piece = piece - m3.CrossSection(grid_pts(cons[ch]))
            ch = hier[0][ch][0]
        region = region + piece
    if region.is_empty():
        return []
    if G.periodic:
        boxes = [(0.0, nu / 2), (nu / 2, float(nu))]
    else:
        boxes = [(0.0, nu - 1.0)]
    out = []
    for a, b in boxes:
        clip = m3.CrossSection([np.array([[a, 0], [b, 0], [b, nv - 1.0], [a, nv - 1.0]], float)])
        part = region ^ clip
        if part.is_empty():
            continue
        solid = part.extrude(1.0).refine_to_length(3.0)
        mesh = solid.to_mesh()
        vp = np.asarray(mesh.vert_properties)[:, :3].astype(float)
        fc = np.asarray(mesh.tri_verts).astype(np.int64)
        i, j, t = vp[:, 0], vp[:, 1], vp[:, 2]
        h = (1 - t) * _bilinear(bot, i, j, G.periodic) + t * _bilinear(top, i, j, G.periodic)
        v3 = G.place(i, j, h)
        if _signed_volume(v3, fc) < 0:
            fc = fc[:, ::-1]
        out.append(to_manifold(v3, fc))
    return out


def _apply_one(man, pl: ReliefPlan, warnings: list[str]):
    r = pl.relief
    label = r.name or pl.view.name or pl.view.kind
    g, alpha = _height_image(r, blur=False)
    G = (_wrap_grid if r.mapping == "wrap" else _project_grid)(man, pl, g, label, warnings)
    gs, wgt = _sampler(r, pl.pv, g, alpha)(G.U, G.V, G.period)
    d = (r.offset + r.height * gs) * wgt
    h0, step, per = G.h0, G.step, G.periodic

    hit = np.isfinite(h0)
    if not hit.any():
        raise ReliefError("its footprint does not land on the model.")
    h0f = np.where(hit, h0, 0.0)
    q = lambda x: _cells(x, per)
    hq = q(h0f)
    cell_ok = q(hit).all(0) & ((hq.max(0) - hq.min(0)) < 3.0 * step)
    dq = q(d)
    eps = 1e-4
    sink = 0.02 + 0.05 * step
    hd = _dilate(np.where(hit, h0, -1e9), per)
    hc = np.where(hd > -1e8, hd, 0.0)
    N = _normals(G, np.where(hit, h0, hc)) if r.along_normal else G.D
    pos = lambda h: G.B + h[..., None] * G.D

    holes = None
    if r.pierce > 0:
        hx = G.exit_below(np.where(hit, h0 - 1e-4, np.nan))
        ok = hit & np.isfinite(hx) & (wgt > 0.5)
        F = np.where(ok, gs - r.pierce, 1.0)          # < 0: cut right through
        if (F < 0).any():
            top = _dilate(np.where(hit, h0f + np.maximum(d, 0), -1e9), per)
            top = np.where(top > -1e8, top, h0f) + max(sink, 0.05) + 0.05
            bot = _fill_nearest(np.where(ok, hx, np.nan), per) - max(sink, 0.05)
            holes = (F, top, bot)
    full_hole = q(F < 0).all(0) if holes is not None else np.zeros_like(cell_ok)
    raise_cells = _no_pinch(cell_ok & (dq.max(0) > eps) & ~full_hole, per)
    # Cuts also reach the cells along the rim of a surface (one corner on it, others falling
    # away), on the highest surface nearby, so no thin uncut lip is left at the edge.
    hdq = q(hd)
    rim_ok = q(hit).any(0) & ((hdq.max(0) - hdq.min(0)) < 3.0 * step)
    cut_cells = _no_pinch(rim_ok & (dq.min(0) < -eps) & ~full_hole, per)
    n_raise, n_cut, n_pierce = int(raise_cells.sum()), int(cut_cells.sum()), int(holes is not None)
    if n_raise == 0 and n_cut == 0 and n_pierce == 0:
        warnings.append(f"Depth map '{label}' changes nothing (flat image, or zero height and offset).")
        return man

    if n_cut:
        top = pos(hc + max(sink, 0.05))
        bot = pos(hc) + np.minimum(d, 0)[..., None] * N
        man = man - to_manifold(*grid_mesh(cut_cells, top, bot, per))
    if n_raise:
        top = pos(h0f) + np.maximum(d, 0)[..., None] * N
        bot = pos(h0f - sink)
        man = man + to_manifold(*grid_mesh(raise_cells, top, bot, per))
    if n_pierce:
        pieces = len(_solid_parts(man))
        for cutter in _hole_cutters(G, *holes):
            man = man - cutter
        parts = _solid_parts(man)
        if len(parts) < len(man.decompose()):     # drop slivers of nothing left by the cuts
            import manifold3d as m3
            man = m3.Manifold.batch_boolean(parts, m3.OpType.Add) if parts else man
        loose = len(parts) - pieces
        if loose > 0:
            warnings.append(f"Depth map '{label}': cutting through left {loose} loose piece(s) that nothing "
                            "holds any more (parts of the pattern not joined to the rest).")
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


def write_step_mesh(path: str, v: np.ndarray, f: np.ndarray, max_faces: int = 20000) -> tuple[int, float]:
    """A STEP solid from a triangle mesh: flat facets, joined where they lie in one plane, so CAD
    programs that can't read a mesh still get the depth maps. The mesh is thinned out first until
    it has at most max_faces triangles (STEP needs about 1 KB per face). Returns (triangles, how
    far the thinned surface may lie from the full one, mm)."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeShapeOnMesh, BRepBuilderAPI_MakeSolid
    from OCP.gp import gp_Pnt
    from OCP.Poly import Poly_Triangle, Poly_Triangulation
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    man = to_manifold(v, f)
    size = float(np.linalg.norm(np.ptp(v, 0)))
    tol, m = 0.0, man
    while m.num_tri() > max_faces:
        tol = size * 2e-5 if tol == 0 else tol * 1.5
        if tol > 0.02 * size:
            break
        m = man.simplify(tol)
    v2, f2 = from_manifold(m)
    solids = []
    for part in m.decompose():
        pv, pf = from_manifold(part)
        tri = Poly_Triangulation(len(pv), len(pf), False)
        for i, p in enumerate(pv, 1):
            tri.SetNode(i, gp_Pnt(*map(float, p)))
        for i, t in enumerate(pf, 1):
            tri.SetTriangle(i, Poly_Triangle(*(int(x) + 1 for x in t)))
        mk = BRepBuilderAPI_MakeShapeOnMesh(tri)
        mk.Build()
        ex = TopExp_Explorer(mk.Shape(), TopAbs_SHELL)
        if ex.More():
            shell = TopoDS.Shell_s(ex.Current())
        else:                                        # loose faces that already share their edges
            from OCP.BRep import BRep_Builder
            from OCP.TopAbs import TopAbs_FACE
            from OCP.TopoDS import TopoDS_Shell
            shell, bb = TopoDS_Shell(), BRep_Builder()
            bb.MakeShell(shell)
            ex = TopExp_Explorer(mk.Shape(), TopAbs_FACE)
            while ex.More():
                bb.Add(shell, ex.Current())
                ex.Next()
            shell.Closed(True)
        solids.append(cq.Shape.cast(BRepBuilderAPI_MakeSolid(shell).Solid()))
    shape = cq.Compound.makeCompound(solids) if len(solids) > 1 else solids[0]
    cq.exporters.export(cq.Workplane().add(shape), path, exportType="STEP")
    return len(f2), tol


def stamp_png(mask: np.ndarray, path: str) -> str:
    """Save a black / white mask (255 = the shape) as a depth map that only touches the shape:
    white, with the same shape as its alpha channel. Cropped, edges smoothed. path gets a number
    if the file exists. Returns the path written."""
    import os
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ReliefError("nothing to stamp: the image is empty")
    m = cv2.copyMakeBorder(mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 8, 8, 8, 8, cv2.BORDER_CONSTANT)
    m = cv2.GaussianBlur(m, (0, 0), 1.0)             # a 1-2 px ramp: the relief's walls come out clean
    base, ext = os.path.splitext(path)
    k = 1
    while os.path.exists(path):
        k += 1
        path = f"{base}{k}{ext}"
    ok, data = cv2.imencode(".png", cv2.merge([m, m, m, m]))
    with open(path, "wb") as fh:                     # not cv2.imwrite: it can't open every path on Windows
        fh.write(data.tobytes())
    return path


LETTERING_STYLES = ("raised", "engraved", "cut through")


def lettering(image_path: str, text: str, height_px: float, height_mm: float, depth: float, style: str,
              mm_per_px: float, at, wrap_axis: str = "", across: bool = False, inside: bool = False) -> Relief:
    """A depth map that puts a stamped line of text on a drawing. height_px: height of the capitals
    in the image; height_mm: their real height; at: centre on the drawing (px). wrap_axis: a band's
    axis ("X", "Y", "Z", "auto") to run the text round it; across: that axis runs left to right in
    the drawing, so the text is turned to go round."""
    r = Relief(image_path, x=float(at[0]), y=float(at[1]), scale=height_mm / height_px / mm_per_px, name=f"“{text}”",
               blur=0.5, resolution=float(np.clip(height_mm / 60, 0.01, 0.05 if height_mm < 8 else height_mm / 60)))
    if style == "raised":
        r.height, r.offset = depth, 0.0
    elif style == "engraved":
        r.height, r.offset = 0.0, -depth
    else:
        r.height, r.offset, r.invert, r.pierce = 0.0, 0.0, True, 0.5
    if wrap_axis:
        r.mapping, r.wrap_axis = "wrap", wrap_axis
        r.rotation = 90.0 if across else 0.0
        r.from_back = inside
    r.applied = True
    return r
