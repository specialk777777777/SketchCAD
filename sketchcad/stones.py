"""Gemstones and their settings, made from sizes instead of drawings.

Local frame: the stone's girdle lies in z = 0, its table faces +Z, its length runs along X. A step
with a `stone` cuts the seat out of the model and adds the setting (prongs, a bezel or beads). The
stones themselves aren't part of the metal: they come back separately, for the 3D view, the
shared 3D page and the carat weight.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cadquery as cq
import numpy as np

from .model import Stone

# name: (density g/cm3, colour)
GEMS = {
    "diamond": (3.52, (0.88, 0.95, 1.0)), "moissanite": (3.21, (0.90, 0.96, 0.93)),
    "cubic zirconia": (5.80, (0.93, 0.95, 1.0)), "sapphire": (4.00, (0.10, 0.22, 0.75)),
    "ruby": (4.00, (0.80, 0.05, 0.16)), "emerald": (2.72, (0.05, 0.58, 0.32)),
    "aquamarine": (2.70, (0.55, 0.85, 0.92)), "amethyst": (2.65, (0.52, 0.25, 0.75)),
    "citrine": (2.65, (0.95, 0.68, 0.15)), "garnet": (3.90, (0.50, 0.03, 0.10)),
    "topaz": (3.53, (0.35, 0.68, 0.92)), "peridot": (3.34, (0.55, 0.75, 0.15)),
    "tourmaline": (3.10, (0.85, 0.30, 0.50)), "opal": (2.10, (0.90, 0.90, 0.86)),
    "turquoise": (2.75, (0.25, 0.75, 0.72)), "onyx": (2.65, (0.06, 0.06, 0.07)),
}
STEP_CUTS = ("princess", "emerald")
STEP_PAVILION = ((0.72, 0.36), (0.38, 0.72))     # (size, depth) of the facet lines below the girdle
V = cq.Vector


@dataclass
class StonePiece:
    """One stone in place: a mesh in model mm."""
    verts: np.ndarray
    faces: np.ndarray
    colour: tuple
    gem: str
    carats: float
    label: str


@dataclass
class Proportions:
    crown: float
    girdle: float
    pavilion: float
    table: float     # table size / stone size


def size(s: Stone) -> tuple[float, float]:
    L = max(0.2, float(s.length))
    return (L, L) if s.cut in ("round", "princess") else (L, max(0.2, float(s.width)))


def proportions(s: Stone) -> Proportions:
    w = min(size(s))
    if s.cut == "cabochon":
        return Proportions(0.40 * w, 0.05 * w, 0.0, 0.0)
    if s.cut in STEP_CUTS:
        return Proportions(0.13 * w, 0.03 * w, 0.48 * w, 0.66)
    return Proportions(0.155 * w, 0.03 * w, 0.43 * w, 0.57)


# ----------------------------------------------------------------------------- outlines
def outline(s: Stone) -> list[tuple]:
    """The girdle outline, counter-clockwise: ("line", a, b), ("arc", a, middle, b), or one
    ("ellipse", half length, half width)."""
    L, W = size(s)
    a, b = L / 2, W / 2
    m = min(a, b)
    if s.cut in ("round", "oval", "cabochon"):
        return [("ellipse", a, b)]
    if s.cut in ("princess", "emerald", "cushion"):
        c = {"princess": 0.04, "emerald": 0.32, "cushion": 0.55}[s.cut] * m
        segs = []
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):     # each corner, then the side after it
            p = (sx * a, sy * (b - c)) if sx * sy > 0 else (sx * (a - c), sy * b)
            q = (sx * (a - c), sy * b) if sx * sy > 0 else (sx * a, sy * (b - c))
            if s.cut == "cushion":
                k = c * (1 - math.sqrt(0.5))
                segs.append(("arc", p, (sx * (a - k), sy * (b - k)), q))
            else:
                segs.append(("line", p, q))
        out = []
        for i, sg in enumerate(segs):
            out += [sg, ("line", sg[-1], segs[(i + 1) % 4][1])]
        return out

    def arc(p, q, bulge):       # a circular arc bowing out to the left of q - p by `bulge`
        p, q = np.array(p, float), np.array(q, float)
        d = (q - p) / np.linalg.norm(q - p)
        return ("arc", tuple(p), tuple((p + q) / 2 + bulge * np.array([d[1], -d[0]])), tuple(q))
    if s.cut == "marquise":
        return [arc((a, 0), (-a, 0), b), arc((-a, 0), (a, 0), b)]
    # pear: a round end (radius b) at -X, two arcs tangent to it that meet at the point at +X
    if a <= b * 1.05:
        return [("ellipse", a, b)]
    cx = -a + b
    k = a - cx                                      # from the round end's centre to the point
    R = (k * k + b * b) / (2 * b)                   # an arc that leaves (cx, b) level and hits the point
    half = math.asin(min(1.0, k / R)) / 2
    up = (cx + R * math.sin(half), b - R * (1 - math.cos(half)))
    return [("arc", (a, 0.0), up, (cx, b)), ("arc", (cx, b), (-a, 0.0), (cx, -b)),
            ("arc", (cx, -b), (up[0], -up[1]), (a, 0.0))]


def _arc_pts(p, m, q, n):
    (x1, y1), (x2, y2), (x3, y3) = p, m, q
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:
        return np.linspace(p, q, n, endpoint=False)
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    c = np.array([(s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d,
                  (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d])
    ang = [math.atan2(*(np.array(t) - c)[::-1]) for t in (p, m, q)]
    a1 = (ang[1] - ang[0]) % (2 * math.pi)
    a2 = (ang[2] - ang[0]) % (2 * math.pi)
    sweep = a2 if a1 <= a2 else a2 - 2 * math.pi
    t = ang[0] + np.linspace(0, sweep, n, endpoint=False)
    return c + np.hypot(*(np.array(p) - c)) * np.stack([np.cos(t), np.sin(t)], 1)


def outline_points(s: Stone, n: int = 64) -> np.ndarray:
    """The girdle outline as points (straight sides only at their ends)."""
    segs = outline(s)
    if segs[0][0] == "ellipse":
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return np.stack([segs[0][1] * np.cos(t), segs[0][2] * np.sin(t)], 1)
    k = max(4, n // max(1, sum(g[0] == "arc" for g in segs)))
    return np.concatenate([np.array([g[1]]) if g[0] == "line" else _arc_pts(g[1], g[2], g[3], k) for g in segs])


def _wire(s: Stone, k: float, z: float, grow: float = 0.0) -> cq.Wire:
    """The outline scaled by k and widened by `grow` mm, at height z."""
    segs = outline(s)
    if segs[0][0] == "ellipse":
        a, b = segs[0][1] * k + grow, segs[0][2] * k + grow
        if abs(a - b) < 1e-9:
            return cq.Wire.makeCircle(a, V(0, 0, z), V(0, 0, 1))
        x, y = (V(1, 0, 0), max(a, b)) if a > b else (V(0, 1, 0), max(a, b))
        return cq.Wire.assembleEdges([cq.Edge.makeEllipse(y, min(a, b), pnt=V(0, 0, z), dir=V(0, 0, 1), xdir=x)])
    es = []
    for g in segs:
        p = [V(x * k, y * k, z) for x, y in g[1:]]
        es.append(cq.Edge.makeLine(*p) if g[0] == "line" else cq.Edge.makeThreePointArc(*p))
    w = cq.Wire.assembleEdges(es)
    if grow > 1e-9:
        w = w.offset2D(grow, "arc")[0]
    return w


def _prism(w: cq.Wire, h: float) -> cq.Solid:
    return cq.Solid.extrudeLinear(w, [], V(0, 0, h))


# ----------------------------------------------------------------------------- the stone
def gem_mesh(s: Stone) -> tuple[np.ndarray, np.ndarray]:
    """A faceted stone, as the convex hull of its facet corners (closed, outward faces)."""
    from scipy.spatial import ConvexHull
    pr = proportions(s)
    curved = s.cut not in STEP_CUTS
    ring = outline_points(s, 64)
    pts = [np.c_[ring, np.zeros(len(ring))], np.c_[ring, np.full(len(ring), pr.girdle)]]

    def at(k, z, n=8, turn=0.0):
        """The outline scaled by k at height z: n points on curved cuts, the corners on step cuts."""
        if not curved:
            p = ring * k
        else:
            i = (np.arange(n) / n * len(ring) + turn * len(ring) / n).astype(int) % len(ring)
            p = ring[i] * k
        pts.append(np.c_[p, np.full(len(p), z)])
    if s.cut == "cabochon":
        for t in np.linspace(0, math.pi / 2, 14)[1:]:
            pts.append(np.c_[ring * math.cos(t), np.full(len(ring), pr.girdle + pr.crown * math.sin(t))])
    else:
        top = pr.girdle + pr.crown
        at(pr.table, top)
        if curved:
            at((1 + pr.table) / 2, pr.girdle + 0.58 * pr.crown, turn=0.5)
            at(0.495, -0.52 * pr.pavilion, turn=0.0)
            at(0.79, -0.215 * pr.pavilion, 16, turn=0.5)
        else:
            at(0.86, pr.girdle + 0.52 * pr.crown)
            for q, z in STEP_PAVILION:
                at(q, -z * pr.pavilion)
        pts.append(np.array([[0.0, 0.0, -pr.pavilion]]))
    p = np.concatenate(pts)
    hull = ConvexHull(p)
    f = hull.simplices.astype(np.int64)
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    flip = np.einsum("ij,ij->i", n, hull.equations[:, :3]) < 0
    f[flip] = f[flip][:, ::-1]
    used, inv = np.unique(f, return_inverse=True)
    return p[used], inv.reshape(-1, 3).astype(np.int64)


def carats(s: Stone) -> float:
    v, f = gem_mesh(s)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())) / 6.0        # mm3
    return vol * GEMS.get(s.gem, GEMS["diamond"])[0] / 1000.0 / 0.2


# ----------------------------------------------------------------------------- the metal
def wire_mm(s: Stone) -> float:
    w = min(size(s))
    if s.wire > 0:
        return s.wire
    return float(np.clip(0.14 * w, min(0.35, 0.3 * w), 0.25 * w)) if s.setting == "beads" else max(0.17 * w, min(0.7, 0.3 * w))


def wall_mm(s: Stone) -> float:
    w = min(size(s))
    return s.wall if s.wall > 0 else max(0.09 * w, min(0.5, 0.2 * w))


def _room_k(s: Stone) -> float:
    return 1 + 2 * s.clearance / min(size(s))


def _stone_solids(s: Stone) -> list[cq.Shape]:
    """The room the stone needs, clearance included."""
    pr, k = proportions(s), _room_k(s)
    out = [_prism(_wire(s, k, 0), pr.girdle + s.clearance)]
    if pr.pavilion > 0:
        mid = [_wire(s, q + k - 1, -z * pr.pavilion) for q, z in STEP_PAVILION] if s.cut in STEP_CUTS else []
        out.append(cq.Solid.makeLoft([_wire(s, k, 0), *mid, _wire(s, 0.03, -pr.pavilion - s.clearance)], True))
    return out


def seat_cutter(s: Stone) -> cq.Shape:
    """What comes out of the model: the stone's room, open above it, and the hole behind it."""
    pr = proportions(s)
    w = min(size(s))
    up = pr.girdle + pr.crown + 0.6 * w
    parts = _stone_solids(s)
    parts[0] = _prism(_wire(s, _room_k(s), 0), up)
    if s.hole > 0:
        r = min(s.hole, 0.9 * w) / 2
        parts.append(cq.Solid.makeCylinder(r, pr.pavilion + 1.2 * w, V(0, 0, 0), V(0, 0, -1)))
    return parts[0].fuse(*parts[1:]) if len(parts) > 1 else parts[0]


def prong_places(s: Stone) -> list[tuple[np.ndarray, np.ndarray]]:
    """(point on the girdle, outward direction) for each prong: corners and points first."""
    ring = outline_points(s, 360)
    segs = outline(s)
    if segs[0][0] != "ellipse":                       # even out the spacing on straight sides
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[ring, ring[:1]], axis=0), axis=1))]
        t = np.linspace(0, d[-1], 720, endpoint=False)
        cl = np.r_[ring, ring[:1]]
        ring = np.stack([np.interp(t, d, cl[:, 0]), np.interp(t, d, cl[:, 1])], 1)
    n = max(2, int(s.prongs))
    ang = np.arctan2(ring[:, 1], ring[:, 0])
    L, W = size(s)
    if s.cut in ("marquise", "pear"):
        # the point(s) need holding; the rest are spread over what's left
        want = [2 * math.pi * k / n for k in range(n)]
    elif s.cut in ("princess", "emerald", "cushion") and n % 4 == 0:
        c = math.atan2(W, L)
        want = [c, math.pi - c, math.pi + c, -c]
        for k in range(1, n // 4):                    # extra ones along the long sides
            x = L * (k / (n // 4) - 0.5) if n > 4 else 0
            want += [math.atan2(W / 2, x), math.atan2(-W / 2, x), *([0.0, math.pi] if k == 1 else [])]
        want = want[:n]
    else:
        want = [math.pi / n + 2 * math.pi * k / n for k in range(n)]
    out = []
    for a in want:
        i = int(np.argmin(np.abs((ang - a + math.pi) % (2 * math.pi) - math.pi)))
        tan = ring[(i + 3) % len(ring)] - ring[i - 3]
        nrm = np.array([tan[1], -tan[0]])
        if np.linalg.norm(nrm) < 1e-9 or s.cut in ("marquise", "pear") and i in (0,):
            nrm = ring[i]
        nrm = nrm / np.linalg.norm(nrm)
        out.append((ring[i], nrm))
    return out


def _rod(p, q, r) -> cq.Shape:
    p, q = V(*p), V(*q)
    return cq.Solid.makeCylinder(r, (q - p).Length, p, q - p)


def _ball(p, r) -> cq.Shape:
    return cq.Solid.makeSphere(r, V(*p), V(0, 0, 1), -90, 90, 360)


def _rail(s: Stone, k: float, z: float, r: float) -> cq.Shape:
    """A gallery rail: a wire following the stone's outline, k times its size."""
    if s.cut == "round" or (outline(s)[0][0] == "ellipse" and abs(size(s)[0] - size(s)[1]) < 1e-9):
        return cq.Solid.makeTorus(size(s)[0] / 2 * k, r, V(0, 0, z), V(0, 0, 1))
    outer = _wire(s, k, z - r, r)
    inner_k = k - 2 * r / min(size(s))
    ring = _prism(outer, 2 * r)
    if inner_k > 0.12:
        ring = ring.cut(_prism(_wire(s, inner_k, z - 2 * r), 4 * r))
    return ring


FOOT = 0.5      # a prong basket's foot is this fraction of the stone's size


def setting_solid(s: Stone, base: float) -> cq.Shape | None:
    """The metal added round the stone, reaching `base` mm below the girdle."""
    pr = proportions(s)
    room = _stone_solids(s)
    if s.setting == "flush":
        return None
    if s.setting == "bezel":
        top = pr.girdle + (0.45 if s.cut != "cabochon" else 0.35) * pr.crown
        tube = _prism(_wire(s, 1, -base, s.clearance + wall_mm(s)), base + top)
        tools = [_prism(_wire(s, _room_k(s), 0), top + 1.0 + pr.crown), *room[1:]]
        if s.hole > 0:
            tools.append(cq.Solid.makeCylinder(min(s.hole, 0.9 * min(size(s))) / 2, base + 1, V(0, 0, 0), V(0, 0, -1)))
        return tube.cut(*tools)
    r = wire_mm(s) / 2
    if s.setting == "beads":
        parts = []
        for p, n in prong_places(s):
            q = p + n * 0.45 * r
            zt = pr.girdle + 0.55 * pr.crown
            parts += [_rod((*q, -base), (*q, zt), r), _ball((*q, zt), r * 1.001)]
        metal = parts[0].fuse(*parts[1:])
    else:
        parts = []
        zt = pr.girdle + 0.95 * pr.crown
        for p, n in prong_places(s):
            q = p + n * 0.35 * r
            foot = p * FOOT
            parts += [_rod((*foot, -base), (*q, 0), r), _ball((*q, 0), r * 1.002), _rod((*q, 0), (*q, zt), r),
                      _ball((*q, zt), r * 1.001)]
        parts.append(_rail(s, FOOT, -base + 0.6 * r, 0.95 * r))
        parts.append(_rail(s, FOOT + (1 - FOOT) * 0.55, -base * 0.45, 0.72 * r))
        metal = parts[0].fuse(*parts[1:])
    return metal.cut(*room)


# ----------------------------------------------------------------------------- on the model
def _hits(shape: cq.Shape, p: np.ndarray, d: np.ndarray, far: float) -> list[float]:
    """Distances from p along d where the ray meets the shape, nearest first."""
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    it = IntCurvesFace_ShapeIntersector()
    it.Load(shape.wrapped, 1e-6)
    it.Perform(gp_Lin(gp_Pnt(*map(float, p)), gp_Dir(*map(float, d))), 0.0, float(far))
    return sorted(it.WParameter(i) for i in range(1, it.NbPnt() + 1))


def _place(s: Stone, model, M: np.ndarray, label: str, warnings: list[str]) -> tuple[float, float]:
    """(girdle height, how far the setting reaches below the girdle) in the copy's own frame."""
    pr = proportions(s)
    w = min(size(s))
    need = {"prong": pr.pavilion + 0.05 * w, "bezel": 0.55 * pr.pavilion + 0.02 * w, "flush": -pr.crown - pr.girdle,
            "beads": -0.35 * pr.crown - pr.girdle}[s.setting]
    lift = need if s.lift is None else s.lift
    loose = max(lift, 1.05 * pr.pavilion) + 0.1 * w
    if not s.sit or model is None:
        return 0.0, loose
    b = model.BoundingBox()
    far = 2 * b.DiagonalLength + 4 * w + float(np.linalg.norm(M[:3, 3]))
    up = M[:3, 2]

    def drop(x, y):
        h = _hits(model, (M @ np.array([x, y, far / 2, 1.0]))[:3], -up, far)
        z = [far / 2 - t for t in h]                 # a hit on a seam between faces counts once
        return [a for i, a in enumerate(z) if i == 0 or z[i - 1] - a > 1e-4]
    mid = drop(0, 0)
    k = {"prong": FOOT, "bezel": 1 + 2 * wall_mm(s) / w, "flush": 1.0, "beads": 1.0}[s.setting]
    ring = outline_points(s, 16)
    ring = ring[:: max(1, len(ring) // 16)] * k
    hits = [drop(*q) for q in ring]
    rim = [h[0] for h in hits if h]
    if not mid and not rim:
        warnings.append(f"{label}: there is no model under the stone, so it was left where the step puts it. "
                        "Turn or move the step so the stone's back faces the model.")
        return 0.0, loose
    if len(rim) < len(ring) and s.setting in ("flush", "beads"):
        warnings.append(f"{label}: the stone reaches past the edge of the metal under it, so its seat is open there "
                        "(and beads there hold nothing). Use a smaller stone or widen the metal.")
    top = mid[0] if mid else max(rim)
    low = min(rim + [top])
    z0 = top + lift
    if s.setting in ("flush", "beads") and s.lift is None:
        z0 = min(z0, low - 0.25 * pr.crown - pr.girdle)      # a curved top: the whole girdle goes under
    base = max(z0 - low, 0.0) + max(0.04 * w, 0.4 * wire_mm(s) if s.setting != "bezel" else 0.0)
    if s.setting == "beads":
        base = 0.6 * w
    elif s.setting == "bezel":
        base = max(base, 0.35 * pr.pavilion)
    if len(mid) > 1:
        thick = mid[0] - mid[1]
        deep = max(base, pr.pavilion if s.setting == "flush" else 0) - (z0 - mid[0])
        if deep > thick:
            warnings.append(f"{label}: the setting goes {deep - thick:.2f} mm further than the {thick:.2f} mm of metal "
                            "under it, so it shows on the inside. Use a smaller stone, raise it, or thicken the metal there.")
    return z0, base


def _checked(what: str, a: cq.Shape, tools: list[cq.Shape]) -> tuple[cq.Shape | None, bool]:
    """a.cut / a.fuse with every tool, retried with a small tolerance until the result is sound:
    (the shape, whether it is)."""
    best = None
    for tol in (None, 1e-5, 1e-4, 1e-3):
        try:
            out = getattr(a.copy(), what)(*[t.copy() for t in tools], tol=tol)
            if not out.Solids():
                continue
            c = out.clean()
            out = c if c.isValid() and c.Solids() else out
        except Exception:
            continue
        if out.isValid():
            return out, True
        best = best or out
    return best, False


def apply_stone(model, s: Stone, tfs: list[np.ndarray], label: str, warnings: list[str]):
    """Set the stone (once per transform) into the model. Returns (model, cutters, metal, stones);
    the cutters and the settings' metal also come separately, so a mesh model can be carried along."""
    from .geometry import _apply_tf
    gv, gf = gem_mesh(s)
    ct = carats(s)
    colour = GEMS.get(s.gem, GEMS["diamond"])[1]
    L, W = size(s)
    notes: list[str] = []
    placed, stones = [], []
    for M in tfs:
        z0, base = _place(s, model, M, label, notes)
        T = np.array(M, float)
        T[:3, 3] += T[:3, 2] * z0
        placed.append((T, round(base, 3)))
        f = gf if np.linalg.det(T[:3, :3]) > 0 else gf[:, ::-1]
        stones.append(StonePiece(gv @ T[:3, :3].T + T[:3, 3], f, colour, s.gem, ct,
                                 f"{s.cut} {s.gem} {L:g}" + ("" if L == W else f" x {W:g}") + " mm"))
    warnings += list(dict.fromkeys(notes))
    seat = seat_cutter(s)
    cutters = [_apply_tf(seat, T) for T, _ in placed]
    cut_ok = True
    if model is not None:
        model, cut_ok = _checked("cut", model, cutters)
        if model is None:
            raise ValueError("the stone's seat takes the whole model away; use a smaller stone.")
    # Surfaces that just touch can defeat the kernel: try again with the wire and wall a hair
    # thicker or thinner (a few hundredths of a mm) before giving up.
    best = None
    for k in (1.0, 1.03, 0.97, 1.06, 0.93):
        t = replace(s, wire=wire_mm(s) * k, wall=wall_mm(s) * k)
        try:
            made = {b: setting_solid(t, b) for b in {b for _, b in placed}}
        except Exception:
            continue
        metal = [_apply_tf(made[b], T) for T, b in placed if made[b] is not None]
        if not metal:
            best = (model, [], cut_ok)
            break
        if any(not m.isValid() or not m.Solids() for m in metal):
            continue
        out, ok = (_checked("fuse", model, metal) if model is not None else
                   _checked("fuse", metal[0], metal[1:]) if len(metal) > 1 else (metal[0], True))
        if out is not None and (best is None or ok):
            best = (out, metal, ok and cut_ok)
        if ok:
            break
    if best is None:
        raise ValueError("the CAD kernel couldn't make this setting; try a slightly different size.")
    if not best[2]:
        warnings.append(f"{label}: the CAD kernel had trouble joining the setting; check it in the 3D view "
                        "(a slightly different size or height usually clears it).")
    return best[0], cutters, best[1], stones


def summary(stones: list[StonePiece]) -> str:
    """'12 x round diamond 1.5 mm (0.17 ct)' per kind."""
    seen: dict = {}
    for p in stones:
        n, c = seen.get(p.label, (0, 0.0))
        seen[p.label] = (n + 1, c + p.carats)
    return ", ".join(f"{n} × {k} (about {c:.2f} ct{' in all' if n > 1 else ''})" for k, (n, c) in seen.items())
