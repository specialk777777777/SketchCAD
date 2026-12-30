"""Print files for parts bigger than the printer, and casting sprues. Both work on the closed print
mesh (manifold3d), after it has been turned and scaled for the plate."""
from __future__ import annotations

import math

import numpy as np

AXES = "XYZ"


def _man(v, f):
    from .relief import to_manifold
    return to_manifold(np.asarray(v, float), np.asarray(f, np.int64))


def _arrays(man):
    from .relief import from_manifold
    return from_manifold(man)


def add_sprue(v: np.ndarray, f: np.ndarray, dia: float, length: float):
    """A rod under the lowest point, flared where it meets the part so metal flows in freely."""
    import manifold3d as m3
    lo = v[:, 2].min()
    low = v[v[:, 2] < lo + max(1e-3, 0.02 * dia)]
    c = (low.min(0) + low.max(0)) / 2
    c = low[np.argmin(np.linalg.norm(low[:, :2] - c[:2], axis=1))]      # a point that is on the part
    r = dia / 2
    sink = min(0.5 * dia, 0.25 * float(np.ptp(v[:, 2])))
    rod = m3.Manifold.cylinder(length + 0.02 * dia, r, r, 48).translate([c[0], c[1], lo - length])
    flare = m3.Manifold.cylinder(sink + 0.6 * dia, r, 1.25 * r, 48).translate([c[0], c[1], lo - 0.6 * dia])
    return _arrays(_man(v, f) + rod + flare)


def _peg_spots(section, peg: float, avoid=(), want: int = 4) -> list[np.ndarray]:
    """Places on a cut face with room for a peg hole, far from the edge and from each other.
    avoid = (column, position, distance): other cuts to keep clear of, so holes never meet."""
    import cv2
    polys = [np.asarray(p, float) for p in section.to_polygons() if len(p) >= 3]
    if not polys:
        return []
    allp = np.concatenate(polys)
    lo, hi = allp.min(0), allp.max(0)
    px = max(float((hi - lo).max()) / 700, peg / 12)
    size = np.ceil((hi - lo) / px).astype(int) + 5
    img = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(img, [np.round((p - lo) / px + 2).astype(np.int32).reshape(-1, 1, 2) for p in polys], 1)
    D = cv2.distanceTransform(img, cv2.DIST_L2, 5) * px
    need = 0.5 * peg + max(0.35 * peg, 0.8)                   # the hole, and wall left around it
    ok = D >= need
    for col, at, keep in avoid:
        c = (np.arange(img.shape[1 - col]) - 2) * px + lo[col]
        near = np.abs(c - at) < keep
        ok[(slice(None), near) if col == 0 else (near, slice(None))] = False
    spots: list[np.ndarray] = []
    if not ok.any():
        return spots
    ys, xs = np.nonzero(ok)
    P = np.stack([(xs - 2) * px + lo[0], (ys - 2) * px + lo[1]], 1)
    room = D[ok]
    spots.append(P[np.argmax(room)])
    while len(spots) < want:                                  # next: furthest from the ones chosen
        d = np.min([np.linalg.norm(P - s, axis=1) for s in spots], axis=0)
        if d.max() < 3 * peg:
            break
        spots.append(P[np.argmax(d)])
    return spots


def split_for_bed(v: np.ndarray, f: np.ndarray, bed, peg: float = 5.0):
    """Cut the part into equal slabs along each axis that is too long for the printer. Returns
    ([(name, v, f)], notes); one part back unchanged if it fits. Pegs are a separate object."""
    import manifold3d as m3
    ext = np.ptp(v, 0)
    bed = [float(b) for b in (list(bed) + [0, 0, 0])[:3]]
    counts = [int(math.ceil(e / b - 1e-6)) if b > 0 else 1 for e, b in zip(ext, bed)]
    if max(counts) <= 1:
        return [("part", v, f)], []
    if int(np.prod(counts)) > 400:
        raise ValueError(f"The part would need {int(np.prod(counts))} pieces for this printer; check its size "
                         "and the build volume in Print settings.")
    lo = v.min(0)
    pieces = [((0, 0, 0), _man(v, f))]
    npegs, depth, plain = 0, 1.5 * peg, 0
    for a in range(3):
        if counts[a] == 1:
            continue
        w = ext[a] / counts[a]
        # Where the other axes' cuts run across this cut's face, in the turned face's own coordinates.
        face_axes = {0: ((2, -1), (1, 1)), 1: ((0, 1), (2, -1)), 2: ((0, 1), (1, 1))}[a]
        avoid = [(col, sg * (lo[b] + k * ext[b] / counts[b]), depth + 0.8 * peg)
                 for col, (b, sg) in enumerate(face_axes) for k in range(1, counts[b])]
        out = []
        for idx, m in pieces:
            for k in range(1, counts[a]):
                at = lo[a] + k * w
                n = [0.0, 0.0, 0.0]
                n[a] = 1.0
                over, under = m.split_by_plane(n, at)
                if peg > 0 and not over.is_empty() and not under.is_empty():
                    # Turn the cut's normal to +Z to read the cut face, and turn the holes back.
                    turn = {0: [0, -90, 0], 1: [90, 0, 0], 2: [0, 0, 0]}[a]
                    face = under.rotate(turn).slice(at - 1e-4 * max(1.0, w))
                    spots = _peg_spots(face, peg, avoid)
                    plain += not spots
                    npegs += len(spots)
                    for p in spots:
                        r = peg / 2 + 0.1                      # 0.1 mm of play for glue
                        d = min(depth, 0.4 * w)
                        hole = (m3.Manifold.cylinder(2 * d, r, r, 40).translate([p[0], p[1], at - d])
                                .rotate([-t for t in turn]))
                        over, under = over - hole, under - hole
                if not under.is_empty():
                    out.append((tuple(k - 1 if i == a else c for i, c in enumerate(idx)), under))
                m = over
                if m.is_empty():
                    break
            if not m.is_empty():
                out.append((tuple(counts[a] - 1 if i == a else c for i, c in enumerate(idx)), m))
        pieces = out
    parts = [("piece " + "-".join(str(i + 1) for i, c in zip(idx, counts) if c > 1), *_arrays(m)) for idx, m in pieces]
    notes = [f"Cut into {len(parts)} pieces ({' × '.join(map(str, counts))}) to fit {bed[0]:g} × {bed[1]:g} × {bed[2]:g} mm."
             .replace("× 0 ", "× any ")]
    if npegs:
        L = 2 * min([depth] + [0.4 * ext[a] / counts[a] for a in range(3) if counts[a] > 1]) - 0.5
        one = m3.Manifold.cylinder(L, peg / 2 - 0.05, peg / 2 - 0.05, 40)
        pegs = m3.Manifold()
        side = int(math.ceil(math.sqrt(npegs)))
        for i in range(npegs):
            pegs = pegs + one.translate([(i % side) * 1.8 * peg, (i // side) * 1.8 * peg, 0])
        parts.append(("pegs", *_arrays(pegs)))
        notes.append(f"{npegs} pegs Ø{peg:g} × {L:.1f} mm are included; glue them into the matching holes.")
    if plain and peg > 0:
        notes.append(f"{plain} cut(s) are too narrow for a {peg:g} mm peg and are left plain.")
    return parts, notes


def arrange(parts: list, gap: float = 5.0) -> list:
    """The pieces set out in rows on the plate, none overlapping, each standing at height 0."""
    total = sum(float(np.prod(np.ptp(v, 0)[:2] + gap)) for _, v, _ in parts)
    width = max(1.3 * math.sqrt(total), max(float(np.ptp(v[:, 0])) for _, v, _ in parts))
    x = y = row = 0.0
    out = []
    for name, v, f in parts:
        e = np.ptp(v, 0)
        if x > 0 and x + e[0] > width:
            x, y, row = 0.0, y + row + gap, 0.0
        out.append((name, v - v.min(0) + [x, y, 0], f))
        x += e[0] + gap
        row = max(row, e[1])
    return out
