"""Read front, side and top drawings as *parts*, and find the same part in every drawing.

A drawing isn't just a silhouette: its inner lines show where one part stops and the next begins.
Each closed area is a region; a part (band, bezel, bail...) shows up as a region in several
drawings, spanning the same height in front and side, the same width in front and top, the same
depth in side and top. That is how a person reads a drafting sheet, and what `match` does.

Coordinates: x right, y depth (away from the front viewer = right in the side view = up in the top
view), z up. World units are mm once `size` is known, otherwise the base drawing's own proportions.
No Qt in here, only numpy, OpenCV and scipy, so it also runs in the browser version."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as nd

from .curves import fit_outline, segments_to_polyline
from .model import View
from .scaling import solve_axis
from .cleanup import flip_points
from .silhouette import close_ink, load_gray, view_ink

AXES = {"front": ("x", "z"), "side": ("y", "z"), "top": ("x", "y")}
WORK = 900          # drawings are read at about this many pixels across


@dataclass
class Region:
    """One closed area of a drawing. lo/hi: extents along the drawing's two world axes."""
    index: int
    mask: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    inside: int = 0         # enclosed by the drawing: its main neighbour (0 = borders the paper)
    open_ends: tuple = (True, True, True, True)   # left, right, bottom, top end lies on the outline

    @property
    def area(self) -> int:
        return int(self.mask.sum())


@dataclass
class Drawing:
    """A drawing read into regions. `labels` is in image orientation; 0 = paper outside."""
    kind: str
    labels: np.ndarray
    regions: dict[int, Region]
    origin: np.ndarray      # pixel (x, y) of the outline's lower left corner
    scale: np.ndarray       # world units per pixel, horizontally and vertically
    warp: list = field(default_factory=lambda: [None, None])    # per axis: (from, to) knots
    notes: list[str] = field(default_factory=list)
    px: float = 1.0         # label pixels per picture pixel
    mirrored: tuple = (False, False)
    marks: dict = field(default_factory=dict)   # region -> ("solid" | "hole" | "recess", depth) as told by the user
    round: set = field(default_factory=set)     # areas with a typed diameter: exact circles
    exact: bool = False     # has typed sizes: outlines keep their measured extent to the letter
    trim: dict = field(default_factory=dict)    # axis number -> (start, factor), makes an overall size exact
    maps: list = field(default_factory=lambda: [None, None])    # AxisMap (label px, up = +) from typed dimensions

    def region_at(self, x: float, y: float) -> int:
        """Region under a point of the picture (picture pixels), 0 = paper."""
        H, W = self.labels.shape
        i, j = int(y * self.px), int(x * self.px)
        if self.mirrored[1]:
            i = H - 1 - i
        if self.mirrored[0]:
            j = W - 1 - j
        return int(self.labels[i, j]) if 0 <= i < H and 0 <= j < W else 0

    def pixel_span(self, r: "Region", k: int) -> tuple[float, float]:
        q = np.nonzero(r.mask.any(k))[0]       # k = 0: columns, 1: rows
        H = self.labels.shape[0]
        return (float(q[0]), float(q[-1] + 1)) if k == 0 else (float(H - q[-1] - 1), float(H - q[0]))

    def world(self, pts: np.ndarray) -> np.ndarray:
        """Pixel points (x, y) -> world coordinates along the drawing's axes."""
        p = (np.asarray(pts, float) - self.origin) * self.scale * [1, -1]
        for k in (0, 1):
            if self.warp[k] is not None:
                p[:, k] = _bend(p[:, k], *self.warp[k])
            if k in self.trim:
                p[:, k] = (p[:, k] - self.trim[k][0]) * self.trim[k][1]
        return p


def _bend(v, a, b):
    out = np.interp(v, a, b)
    out = np.where(v < a[0], v - a[0] + b[0], out)
    return np.where(v > a[-1], v - a[-1] + b[-1], out)


@dataclass
class Part:
    """The same piece of the item in each drawing: kind -> region numbers (empty = not seen there)."""
    seen: dict[str, list[int]]
    lo: dict[str, float] = field(default_factory=dict)
    hi: dict[str, float] = field(default_factory=dict)
    name: str = ""


@dataclass
class Opening:
    """A region with no counterpart elsewhere: a hole right through, or a recess `depth` deep."""
    kind: str
    region: int
    through: bool = True
    depth: float = 0.0
    parent: int = -1        # index of the part it is cut into
    sure: bool = True


@dataclass
class Reading:
    drawings: dict[str, Drawing]
    parts: list[Part]
    openings: list[Opening]
    size: dict[str, tuple[float, float]]
    notes: list[str]
    questions: list[str]
    base: str = "front"

    def clear(self, o: Opening) -> bool:
        """Whether you can see right through the item there. A hole marked in another drawing (a stone's
        opening, from the top) only goes through its own part: the band under it stays whole."""
        return o.through and (o.kind == self.base or o.parent < 0 or len(self.parts) == 1)


# --------------------------------------------------------------------------- one drawing

def read_regions(ink: np.ndarray, close: int = 5) -> np.ndarray:
    """Label every closed area of an ink mask. Pen lines are shared out between the areas on either
    side, so neighbours meet halfway across the line. 0 is the paper outside the drawing."""
    if close > 1:
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    pad = cv2.copyMakeBorder(ink, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((pad == 0).astype(np.uint8), connectivity=4)
    outside = lab[0, 0]
    ys, xs = np.nonzero(pad)
    if not len(ys):
        return np.zeros(ink.shape, int)
    whole = np.ptp(xs) * np.ptp(ys)
    pen = 2 * np.percentile(cv2.distanceTransform((pad > 0).astype(np.uint8), cv2.DIST_L2, 3)[pad > 0], 90)
    keep = np.zeros(n, int)
    thick = nd.maximum(cv2.distanceTransform((pad == 0).astype(np.uint8), cv2.DIST_L2, 3), lab, range(n))
    for i in range(1, n):
        # slivers between double strokes and specks inside a line are ink, not areas
        if i != outside and stats[i, 4] > 0.0006 * whole and thick[i] > max(1.5, 0.8 * pen, 0.006 * whole ** .5):
            keep[i] = keep.max() + 1
    out = keep[lab]
    known = (out > 0) | (lab == outside)
    idx = nd.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return out[tuple(idx)][3:-3, 3:-3]


def _view_labels(view: View, gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Regions of a view's picture (cleaned up, gaps joined), and labels-pixels per picture-pixel."""
    ink, f = view_ink(view, gray)
    ink = close_ink(view, ink)
    k = min(1.0, WORK / max(ink.shape))
    if k < 1:
        ink = np.where(cv2.resize(ink, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) > 60, 255, 0).astype(np.uint8)
    return read_regions(ink, 1), f * k


def read_drawing(view: View, kind: str | None = None, gray: np.ndarray | None = None) -> Drawing:
    gray = load_gray(view.image_path) if gray is None else gray
    lab, f = _view_labels(view, gray)
    d = from_labels(lab, kind or view.kind, (view.flip_h, view.flip_v))
    d.px = f
    for x, y in flip_points(view.touch, f):     # switched by hand between hole and solid
        i = d.region_at(x / f, y / f)
        if i:
            d.marks[i] = ("solid", 0.0) if d.regions[i].inside else ("hole", 0.0)
    _dimensions(d, view)
    return d


def _dimensions(d: Drawing, view: View) -> None:
    """The sizes typed on this drawing, as an exact pixel -> mm map per direction."""
    iv = ([], [])
    H, W = d.labels.shape
    for q in view.dimensions:
        if q.orient == "ang" or q.value <= 0:
            continue
        p = np.array([[q.x1, q.y1], [q.x2, q.y2]], float) * d.px
        p = np.stack([W - p[:, 0] if view.flip_h else p[:, 0], p[:, 1] if view.flip_v else H - p[:, 1]], 1)
        if q.orient == "h":
            iv[0].append((p[0, 0], p[1, 0], q.value))
        elif q.orient == "v":
            iv[1].append((p[0, 1], p[1, 1], q.value))
        elif q.orient in ("d", "r"):
            L = np.linalg.norm(p[1] - p[0])
            c, r, span = ((p[0] + p[1]) / 2, L / 2, q.value) if q.orient == "d" else (p[0], L, 2 * q.value)
            for k in (0, 1):
                iv[k].append((c[k] - r, c[k] + r, span))
            for i, a in d.regions.items():
                e = [d.pixel_span(a, k) for k in (0, 1)]
                if all(abs(e[k][0] - c[k] + r) < .06 * r and abs(e[k][1] - c[k] - r) < .06 * r for k in (0, 1)):
                    d.round.add(i)
        else:       # a slanted size fixes the scale, not two positions
            L = np.linalg.norm(p[1] - p[0])
            for k in (0, 1):
                if abs(p[1, k] - p[0, k]) > .5 * L:
                    iv[k].append((p[0, k], p[1, k], q.value * abs(p[1, k] - p[0, k]) / max(L, 1e-9)))
    for k in (0, 1):
        ok = [t for t in iv[k] if abs(t[1] - t[0]) > 2]
        # measured to the drawn line's edge or middle: take the outline's own edge when it's close
        if ok:
            ends = [v for r in d.regions.values() for v in d.pixel_span(r, k)]
            tol = .012 * max(H, W)
            snap = lambda v: min(ends, key=lambda e: abs(e - v)) if min(abs(e - v) for e in ends) < tol else v
            d.exact = True
            d.maps[k] = solve_axis([(snap(a), snap(b), v) for a, b, v in ok])


def from_labels(lab: np.ndarray, kind: str, flip=(False, False)) -> Drawing:
    n, comp, stats, _ = cv2.connectedComponentsWithStats((lab > 0).astype(np.uint8), connectivity=8)
    if n < 2:
        raise ValueError(f"No closed outline found in the {kind} drawing: check its lines join up.")
    main = 1 + np.argmax(stats[1:, 4])
    keep = [i for i in range(1, n) if stats[i, 4] > 0.02 * stats[main, 4]]     # stray notes go
    lab = np.where(np.isin(comp, keep), lab, 0)
    ids = np.unique(lab)
    lab = np.searchsorted(ids, lab) if ids[0] == 0 else lab
    if flip[0]:
        lab = lab[:, ::-1]
    if flip[1]:
        lab = lab[::-1]
    ys, xs = np.nonzero(lab)
    d = Drawing(kind, lab, {}, np.array([xs.min(), ys.max() + 1.0]), np.ones(2))
    d.mirrored = tuple(flip)
    if len(keep) < n - 1:
        d.notes.append(f"Ignored {n - 1 - len(keep)} small mark(s) away from the {kind} drawing.")
    _measure(d)
    return d


def _measure(d: Drawing) -> None:
    lab, H, W = d.labels, *d.labels.shape
    d.regions = {}
    pad = np.pad(lab, 1)
    for i in range(1, lab.max() + 1):
        m = lab == i
        if not m.any():
            continue
        ys, xs = np.nonzero(m)
        p = d.world(np.array([[xs.min(), ys.max() + 1], [xs.max() + 1, ys.min()]], float))
        ring = cv2.dilate(np.pad(m, 1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        around = np.bincount(pad[ring & (pad != i)], minlength=lab.max() + 1)
        def free(sel):      # does this end of the region border the paper outside?
            q = np.zeros_like(m); q[sel] = m[sel]
            r = cv2.dilate(np.pad(q, 1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            v = pad[r & (pad != i)]
            return len(v) == 0 or (v == 0).mean() > .5
        k = 2
        ends = (free(np.s_[:, xs.min():xs.min() + k]), free(np.s_[:, xs.max() - k + 1:xs.max() + 1]),
                free(np.s_[ys.max() - k + 1:ys.max() + 1, :]), free(np.s_[ys.min():ys.min() + k, :]))
        d.regions[i] = Region(i, m, p[0], p[1], 0 if around[0] else int(around.argmax()), ends)


# --------------------------------------------------------------------------- which drawing is which

def split_sheet(view: View, gray: np.ndarray | None = None) -> list[list[float]]:
    """Crop boxes (x, y, w, h in picture pixels) of the separate drawings on one sheet, largest first."""
    gray = load_gray(view.image_path) if gray is None else gray
    lab, f = _view_labels(view, gray)
    solid = nd.binary_fill_holes(lab > 0).astype(np.uint8)
    n, comp, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n < 2:
        return []
    keep = [i for i in range(1, n) if st[i, 4] > .04 * st[1:, 4].max()]
    m = .012 * max(lab.shape)
    out = []
    for i in sorted(keep, key=lambda i: -st[i, 4]):
        x, y, w, h = st[i, :4]
        out.append([float(max(0, (x - m) / f)), float(max(0, (y - m) / f)), float((w + 2 * m) / f), float((h + 2 * m) / f)])
    return out


def guess_kinds(drawings: list[Drawing], boxes: list | None = None) -> tuple[list[str], str]:
    """Which of up to three drawings is front, side and top, from where they sit on the sheet
    (top above or below the front, side beside it) or, failing that, from which sizes agree and
    which one shows the opening. Returns the kinds and the reason."""
    n = len(drawings)
    if n == 1:
        return ["front"], "only one drawing"
    if boxes:
        c = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for b in boxes])
        wh = np.array([[b[2], b[3]] for b in boxes])
        for i in range(n):
            got = {i: "front"}
            for j in range(n):
                if j != i:
                    d = np.abs(c[j] - c[i]) / np.maximum(wh[i], wh[j])
                    if d[0] < .2 and d[1] > .5 and "top" not in got.values():
                        got[j] = "top"
                    elif d[1] < .2 and d[0] > .5 and "side" not in got.values():
                        got[j] = "side"
            if len(got) == n and (n == 3 or drawings[i].labels.max() >= drawings[1 - i].labels.max()):
                return [got[j] for j in range(n)], "where they sit on the sheet"
    from itertools import permutations
    best = None
    for ks in permutations(("front", "side", "top"), n):
        ext = {k: np.ptp(np.array(np.nonzero(d.labels))[::-1], axis=1) + 1. for k, d in zip(ks, drawings)}
        cost = 0.0
        if n == 3:          # width/height must equal (width/depth) x (depth/height)
            cost += abs(np.log(ext["front"][0] / ext["front"][1] * ext["side"][1] / ext["side"][0] * ext["top"][1] / ext["top"][0])) * 4
        cost += 0 if "front" in ks else 1.0
        for k, d in zip(ks, drawings):
            hole = max([r.area for r in d.regions.values() if r.inside] or [0]) / (d.labels > 0).sum()
            cost -= 1.2 * hole if k == "front" else 0
            if k == "side":
                cost += .25 * max(0, np.log(ext[k][0] / ext[k][1]))
            if k == "top":
                cost += .25 * max(0, np.log(ext[k][1] / ext[k][0]))
        if best is None or cost < best[0]:
            best = (cost, ks)
    return list(best[1]), "which sizes agree"


# --------------------------------------------------------------------------- lining drawings up

def register(ds: dict[str, Drawing], base: str = "front", size: dict[str, float] | None = None) -> dict:
    """Give all drawings one scale and place. The base drawing's proportions rule (sizes typed for x,
    y or z rule over those); the others are stretched to agree, then bent slightly so that lines
    that show the same thing (the top of the band, the foot of the bezel) land on the same height."""
    size = {a: float(v) for a, v in (size or {}).items() if v}
    ext = {k: np.ptp(np.array(np.nonzero(d.labels))[::-1], axis=1) + 1.0 for k, d in ds.items()}
    b = ds[base]
    order = [base] + [k for k in ds if k != base]
    # which drawing sets each direction: the first one with a typed size there, else the base first
    rules, spans = {}, {}
    for a in "xyz":
        has = [k for k in order if a in AXES[k]]
        with_map = [k for k in has if ds[k].maps[AXES[k].index(a)] is not None]
        if has:
            rules[a] = (with_map or has)[0]
        if with_map:
            k = with_map[0]
            i = AXES[k].index(a)
            lo = ds[k].origin[0] if i == 0 else ds[k].labels.shape[0] - ds[k].origin[1]
            px = np.linspace(lo, lo + ext[k][i], 49)
            mm = ds[k].maps[i](px)
            spans[a] = mm - mm[0]
    known = {a: float(m[-1]) for a, m in spans.items()}
    for a, v in size.items():           # an overall size typed for the model rules over everything
        known[a] = v
        if a in spans:
            spans[a] = spans[a] * (v / spans[a][-1])
    typed = set(known)
    if not known:
        known[AXES[base][1]] = 20.0 * ext[base][1] / ext[base].max()
    for _ in range(3):
        for k in order:
            u, v = AXES[k]
            if u in known and v not in known:
                known[v] = known[u] * ext[k][1] / ext[k][0]
            elif v in known and u not in known:
                known[u] = known[v] * ext[k][0] / ext[k][1]
        if len(known) == 3:
            break
    # depth is drawn twice (side and top): meet in the middle unless it was typed
    if "side" in ds and "top" in ds and "y" not in typed and base == "front":
        ys = known["z"] * ext["side"][0] / ext["side"][1]
        yt = known["x"] * ext["top"][1] / ext["top"][0]
        known["y"] = float(np.sqrt(ys * yt))
        if max(ys / yt, yt / ys) > 1.15:
            b.notes.append(f"The side drawing makes it {ys:.1f} deep and the top drawing {yt:.1f}; using {known['y']:.1f}.")
    for k, d in ds.items():
        d.scale = np.array([known[a] for a in AXES[k]]) / ext[k]
        d.warp, d.trim = [None, None], {}
        for i, a in enumerate(AXES[k]):
            if rules.get(a) == k and a in spans:
                d.warp[i] = (np.linspace(0, known[a], 49), spans[a])
        _measure(d)
    # bend the others onto the drawing that rules each direction
    for a, ref in rules.items():
        for k in order:
            if k != ref and a in AXES[k]:
                _conform(ds[ref], ds[k], a, known[a])
    for a in size:          # the smoothed outline, not the wobble's outermost point, gets the typed size
        k = rules.get(a)
        if k and not ds[k].exact:
            i = AXES[k].index(a)
            e = np.concatenate(outline(ds[k], list(ds[k].regions)))[:, i]
            for d in ds.values():
                if a in AXES[d.kind]:
                    d.trim[AXES[d.kind].index(a)] = (e.min(), known[a] / max(np.ptp(e), 1e-9))
    for d in ds.values():
        _measure(d)
    return known


def _marks(d: Drawing, axis: str) -> np.ndarray:
    k = AXES[d.kind].index(axis)
    return np.unique(np.round([v for r in d.regions.values() for v in (r.lo[k], r.hi[k])], 6))


def _conform(ref: Drawing, d: Drawing, axis: str, length: float, tol: float = 0.055) -> None:
    A, B = _marks(ref, axis), _marks(d, axis)
    D = np.abs(A[:, None] - B[None])
    pairs = [(A[i], B[j]) for i, j in np.argwhere(D <= tol * length)
             if D[i, j] == D[i].min() and D[i, j] == D[:, j].min()]
    knots = {0.0: 0.0, length: length}
    for a, b in sorted(pairs, key=lambda p: abs(p[0] - p[1])):
        if all((a - y) * (b - x) > 0 and abs(b - x) > 0.04 * length and .6 < (a - y) / (b - x) < 1.6
               for x, y in knots.items()):
            knots[float(b)] = float(a)
    if len(knots) > 2:
        x = np.array(sorted(knots))
        d.warp[AXES[d.kind].index(axis)] = (x, np.array([knots[v] for v in x]))


# --------------------------------------------------------------------------- matching parts

def _candidates(d: Drawing, length: dict) -> list[tuple[frozenset, np.ndarray, np.ndarray, tuple, float]]:
    """Ways a part can appear in a drawing: a region, or regions that carry on behind another part
    (a band seen from above on both sides of the bezel). (regions, lo, hi, ends free, oddness)"""
    out = [(frozenset([i]), r.lo, r.hi, r.open_ends, 0.0) for i, r in d.regions.items()]
    L = np.array([length[a] for a in AXES[d.kind]])
    # areas the user called a hole or a recess are not parts
    cut = {i for i, m in d.marks.items() if m[0] != "solid"}
    out = [c for c in out if not c[0] & cut]
    rs = [r for i, r in d.regions.items() if i not in cut]
    for i, a in enumerate(rs):
        for b in rs[i + 1:]:
            for k in (0, 1):
                gap = max(a.lo[k], b.lo[k]) - min(a.hi[k], b.hi[k])
                same = np.abs([a.lo[1 - k] - b.lo[1 - k], a.hi[1 - k] - b.hi[1 - k]]).max() / L[1 - k]
                # a loop drawn across the middle can pinch the area around it in two: those halves touch
                lo, hi = np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi)
                pinched = gap > -.02 * L[k] and any(
                    q is not a and q is not b and (q.lo > lo).all() and (q.hi < hi).all()
                    and q.lo[k] < min(a.hi[k], b.hi[k]) < q.hi[k] for q in d.regions.values())
                if (gap > 0.02 * L[k] or pinched) and same < 0.15:
                    p, q = (a, b) if a.lo[k] < b.lo[k] else (b, a)
                    ends = [False] * 4
                    ends[2 * k], ends[2 * k + 1] = p.open_ends[2 * k], q.open_ends[2 * k + 1]
                    for e in (2 - 2 * k, 3 - 2 * k):
                        ends[e] = a.open_ends[e] and b.open_ends[e]
                    out.append((frozenset([a.index, b.index]), np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi),
                                tuple(ends), 0.15))
    if len(rs) > 1:      # the whole outline: its inner lines are only decoration
        out.append((frozenset(d.regions), np.min([r.lo for r in rs], 0), np.max([r.hi for r in rs], 0), (True,) * 4, .4))
    return out


def _pair_cost(ka, a, kb, b, length, tol=0.05) -> float:
    axis = (set(AXES[ka]) & set(AXES[kb])).pop()
    i, j = AXES[ka].index(axis), AXES[kb].index(axis)
    cost = 0.0
    for end in (0, 1):
        va, vb = a[1 + end][i], b[1 + end][j]
        fa, fb = a[3][2 * i + end], b[3][2 * j + end]
        diff = abs(va - vb) / length[axis] / tol
        # the shorter one may simply disappear behind (or into) its neighbour there
        shorter_free = fa if (va > vb) == (end == 0) else fb
        cost += diff * (1.0 if shorter_free else 0.3) + (0.15 if fa != fb else 0)
    return cost


def match(ds: dict[str, Drawing], length: dict) -> list[Part]:
    """Pair up regions across drawings so that as much as possible is explained by parts that agree
    on their heights, widths and depths."""
    kinds = list(ds)
    cands = {k: _candidates(ds[k], length) + [None] for k in kinds}
    opts = []
    # slivers between lines count for little: they needn't mean anything
    worth = {(k, i): min(1.0, r.area / (.02 * (ds[k].labels > 0).sum())) * (.5 if r.inside else 1.0)
             for k in kinds for i, r in ds[k].regions.items()}

    def grow(k, chosen, cost):
        if cost > 5:
            return
        if k == len(kinds):
            seen = [(q, c) for q, c in zip(kinds, chosen) if c is not None]
            if len(seen) >= min(2, len(kinds)):
                # areas enclosed by another may well be holes, so leaving them over is no great loss
                n = sum(1.0 if c[4] >= .4 else sum(worth[q, i] for i in c[0]) for q, c in seen)
                miss = 0.55 * (len(kinds) - len(seen))
                area = sum(sum(ds[q].regions[i].area for i in c[0] if not ds[q].regions[i].inside)
                           / (ds[q].labels > 0).sum() for q, c in seen)
                opts.append((n * 1.0 + area - 0.42 * cost - miss - sum(c[4] for _, c in seen) - 0.5, dict(seen)))
            return
        for c in cands[kinds[k]]:
            extra = 0.0 if c is None else sum(_pair_cost(kinds[k], c, kinds[q], chosen[q], length)
                                              for q in range(k) if chosen[q] is not None)
            grow(k + 1, chosen + [c], cost + extra)
    grow(0, [], 0.0)
    opts = sorted((o for o in opts if o[0] > 0), key=lambda o: -o[0])[:400]
    if not opts:
        opts = [(1.0, {k: cands[k][-2] for k in kinds if len(cands[k]) > 1})]
    keys = [frozenset((k, i) for k, c in o[1].items() for i in c[0]) for o in opts]
    best = [-1.0, []]

    def pick(start, used, score, chosen, budget=[60000]):
        budget[0] -= 1
        if score > best[0]:
            best[:] = [score, chosen]
        if budget[0] < 0 or len(chosen) > 9:
            return
        for j in range(start, len(opts)):
            if opts[j][0] * 9 + score <= best[0] and opts[j][0] <= 0:
                break
            if not keys[j] & used:
                pick(j + 1, used | keys[j], score + opts[j][0], chosen + [j])
    pick(0, frozenset(), 0.0, [], [60000])
    parts = []
    for j in best[1]:
        seen = {k: sorted(c[0]) for k, c in opts[j][1].items()}
        p = Part({k: seen.get(k, []) for k in kinds})
        parts += _split(p, ds)
    parts.sort(key=lambda p: -np.prod([p.hi[a] - p.lo[a] for a in "xyz" if a in p.lo]))
    return parts


def _split(p: Part, ds) -> list[Part]:
    """Two separate shapes with the same gap between them in two drawings are two parts (a stone on
    either side), not one that carries on behind something."""
    gaps = {}
    for k, ids in p.seen.items():
        if len(ids) == 2:
            a, b = (ds[k].regions[i] for i in ids)
            for q, ax in enumerate(AXES[k]):
                if max(a.lo[q], b.lo[q]) > min(a.hi[q], b.hi[q]):
                    gaps.setdefault(ax, []).append((k, ids if a.lo[q] < b.lo[q] else ids[::-1]))
    for ax, where in gaps.items():
        if len(where) == 2:
            pair = [Part({k: list(v) for k, v in p.seen.items()}) for _ in (0, 1)]
            for k, ids in where:
                for t in (0, 1):
                    pair[t].seen[k] = [ids[t]]
            for q in pair:
                _extent(q, ds)
            return pair
    _extent(p, ds)
    return [p]


def _twins(parts, ds, length) -> None:
    """Two alike parts one behind the other (side stones, claws) share one shape in the drawing
    that looks along them: let the hidden one use its twin's."""
    for p in parts:
        for k in ds:
            if p.seen[k]:
                continue
            best = None
            for i, r in ds[k].regions.items():
                e = max(abs(v[q] - w[a]) / length[a] for v, w in ((r.lo, p.lo), (r.hi, p.hi))
                        for q, a in enumerate(AXES[k]) if a in w) if set(AXES[k]) <= set(p.lo) else 1
                if e < .07 and (best is None or e < best[0]):
                    best = (e, i)
            if best:
                p.seen[k] = [best[1]]


def _extent(p: Part, ds) -> None:
    p.lo, p.hi = {}, {}
    for k, ids in p.seen.items():
        for i in ids:
            r = ds[k].regions[i]
            for q, a in enumerate(AXES[k]):
                p.lo[a] = min(p.lo.get(a, np.inf), float(r.lo[q]))
                p.hi[a] = max(p.hi.get(a, -np.inf), float(r.hi[q]))


def read(ds: dict[str, Drawing], base: str = "front", size: dict | None = None) -> Reading:
    """Drawings -> parts and openings, with a note for every guess and a question for what the
    drawings leave open."""
    length = register(ds, base, size)
    parts = match(ds, length)
    _twins(parts, ds, length)
    openings, questions = [], []
    notes = [n for d in ds.values() for n in d.notes]
    used = {(k, i) for p in parts for k, ids in p.seen.items() for i in ids}
    for k, d in ds.items():
        for i, r in d.regions.items():
            if (k, i) in used:
                continue
            if r.inside or i in d.marks:
                par = next((j for j, p in enumerate(parts) if r.inside in p.seen[k]), -1)
                told, depth = d.marks.get(i, (None, 0.0))
                if told == "solid":
                    j = par if par >= 0 else 0
                    parts[j].seen[k] = sorted(parts[j].seen[k] + [i])
                elif told == "hole":
                    openings.append(Opening(k, i, True, 0.0, par, True))
                else:
                    o = _opening(k, r, par, parts, ds, length)
                    if told == "recess":
                        o = Opening(k, i, False, depth or .45 * length[({"x", "y", "z"} - set(AXES[k])).pop()] * .3, max(par, 0), True)
                    openings.append(o)
                continue
            # not enclosed: part of whichever neighbour it shares most of its edge with
            ring = (cv2.dilate(r.mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~r.mask
            near = d.labels[ring]
            def beyond(p):      # how far it would push the part past what the other drawings show of it
                return max(max(p.lo[a] - r.lo[q], r.hi[q] - p.hi[a], 0) / length[a] for q, a in enumerate(AXES[k]))
            scores = [(np.isin(near, p.seen[k]).sum() * (1 - min(beyond(p) * 3, .9)), j) for j, p in enumerate(parts) if p.seen[k]]
            if scores and max(scores)[0] > 0:
                j = max(scores)[1]
                # a gap you can see through (between shank and head) borders no paper but matches nothing
                if (near == 0).sum() < 3 and k == base:
                    openings.append(Opening(k, i, True, 0.0, j, False))
                elif r.area > .25 * sum(d.regions[q].area for q in parts[j].seen[k]):
                    parts[j].seen[k] = sorted(parts[j].seen[k] + [i])
                    _extent(parts[j], ds)
    if not size and not any(m is not None for d in ds.values() for m in d.maps):
        questions.append(f"No real size is given yet, so the height is set to {length['z']:.0f} mm. Type a size here, "
                         "or add a dimension to a drawing.")
    # a head and a band drawn as one outline can't be told apart: the band comes out as wide as the head
    if len(parts) == 1 and "side" in ds and any(o.through for o in openings):
        m = np.isin(ds["side"].labels, parts[0].seen["side"])
        w = m.sum(1)[m.any(1)].astype(float)
        if len(w) and w.max() > 1.5 * np.median(w):
            questions.append("The drawings show one single shape that gets much wider in places. If that is a head on a band, "
                             "draw the line where they meet, in every drawing: without it the band can come out as wide as the head.")
    for o in openings:
        if not o.sure:
            r = ds[o.kind].regions[o.region]
            questions.append(f"The closed shape inside the {o.kind} drawing is read as "
                             + ("a hole right through" if o.through else f"a recess {o.depth:.1f} deep")
                             + "; no other drawing shows its depth. Click it on the drawing to change that.")
    names(parts, ds, openings, length)
    for p in parts:
        gone = [k for k, ids in p.seen.items() if not ids]
        if gone:
            notes.append(f"{p.name}: not visible in the {' or '.join(gone)} drawing.")
    size = {a: (0.0, length[a]) for a in "xyz" if a in length}
    return Reading(ds, parts, openings, size, notes, questions, base)


def _opening(kind, r: Region, par: int, parts, ds, length) -> Opening:
    if kind == "front" or par < 0:
        return Opening(kind, r.index, True, 0.0, par, True)
    normal = ({"x", "y", "z"} - set(AXES[kind])).pop()
    p = parts[par]
    tall = p.hi.get(normal, length[normal]) - p.lo.get(normal, 0.0)
    return Opening(kind, r.index, False, 0.45 * tall, par, False)


def names(parts, ds, openings, length) -> None:
    """Friendly names from what the parts look like."""
    count = {}
    for j, p in enumerate(parts):
        w = {a: p.hi[a] - p.lo[a] for a in p.lo}
        holed = any(o.parent == j and o.kind == "front" for o in openings)
        big = max(w.values()) > 0.6 * max(length.values())
        n = "Band" if holed and big and w.get("x", 0) > .5 * w.get("z", 1) else "Loop" if holed and not big else "Body" if j == 0 else "Part"
        count[n] = count.get(n, 0) + 1
        p.name = n if n != "Part" and count[n] == 1 else f"{n} {count[n] + (n == 'Part')}"


# --------------------------------------------------------------------------- clean outlines

def outline(d: Drawing, ids: list[int], smoothing: int = 4, open_: list[int] | None = None,
            join: bool = False) -> list[np.ndarray]:
    """Fair, wobble-free outlines (world coordinates) of a set of regions, holes included.
    open_: only these regions count as holes; anything else enclosed is filled in (a bail standing
    in front of the leaf, a stone seat)."""
    m = np.isin(d.labels, ids)
    n, comp = cv2.connectedComponents(m.astype(np.uint8))
    pinched = False
    if join and n == 2 and len(ids) > 1:     # two halves that just touch around something standing in the middle
        rs = [d.regions[i] for i in ids]
        lo, hi = np.min([r.lo for r in rs], 0), np.max([r.hi for r in rs], 0)
        pinched = any((q.lo > lo).all() and (q.hi < hi).all() for i, q in d.regions.items() if i not in ids)
    if n > 2 or pinched:       # seen on both sides of something in front of it: it carries on behind
        ys, xs = np.nonzero(m)
        hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
        img = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(img, hull, 1)
        m |= (img > 0) & (d.labels > 0) & ~np.isin(d.labels, open_ or [])
    if n > 1 and join:      # run on a little under the neighbours, so parts overlap instead of just touching
        r = max(2, int(.012 * max(np.ptp(np.array(np.nonzero(d.labels)), axis=1))))
        near = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        m |= near & (d.labels > 0) & ~np.isin(d.labels, open_ or [])
    if open_ is not None:
        m = nd.binary_fill_holes(m) & ~np.isin(d.labels, open_)
    m = m.astype(np.uint8)
    cs, _ = cv2.findContours(np.pad(m, 2), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    big = max(cv2.contourArea(c) for c in cs)
    for c in cs:
        if len(c) < 12 or cv2.contourArea(c) < max(20, 0.002 * big):
            continue
        # contour runs through pixel centres; move it to the pixels' outer edge
        p = d.world(_offset(c[:, 0, :].astype(float) - 2 + 0.5))
        try:
            q = segments_to_polyline(fit_outline(p, smoothing=smoothing, px_mm=float(d.scale.mean())))
        except Exception:
            q = p
        q = np.asarray(q, float)
        for i in d.round:
            r = d.regions.get(i)
            if r is not None and np.abs(np.r_[p.min(0) - r.lo, p.max(0) - r.hi]).max() < .04 * (r.hi - r.lo).max():
                t = np.linspace(0, 2 * np.pi, 361)[:-1]
                q = (r.lo + r.hi) / 2 + np.stack([np.cos(t), np.sin(t)], 1) * (r.hi - r.lo) / 2
                break
        else:
            q = _round_off(q)
        if d.exact:           # smoothing pulls a shape in a little: give it back its drawn (and typed) size
            lo, hi, a, b = q.min(0), q.max(0), p.min(0), p.max(0)
            q = a + (q - lo) * (b - a) / np.maximum(hi - lo, 1e-9)
        out.append(q)
    return out


def _round_off(q: np.ndarray, tol: float = .045) -> np.ndarray:
    """An outline that is a circle or oval as near as a hand can draw it becomes exactly that."""
    r = q
    t = np.linalg.norm(np.diff(np.vstack([r, r[:1]]), axis=0), axis=1)
    s = np.r_[0, np.cumsum(t)]
    u = np.linspace(0, s[-1], 240, endpoint=False)
    r = np.stack([np.interp(u, s, np.r_[q[:, k], q[0, k]]) for k in (0, 1)], 1)
    c = r.mean(0)
    size = np.ptp(r, 0).max()
    A = (r - c) / size
    # least squares conic, axes along the drawing's own (ovals are drawn upright)
    M = np.c_[A[:, 0] ** 2, A[:, 1] ** 2, A[:, 0], A[:, 1]]
    a, b, e, f = np.linalg.lstsq(M, np.ones(len(A)), rcond=None)[0]
    if a <= 0 or b <= 0:
        return q
    x, y = -e / (2 * a), -f / (2 * b)
    k = 1 + a * x * x + b * y * y
    ra, rb = np.sqrt(k / a), np.sqrt(k / b)
    if abs(ra - rb) < .05 * max(ra, rb):
        ra = rb = np.sqrt(ra * rb)
    g = np.hypot((A[:, 0] - x) / ra, (A[:, 1] - y) / rb)
    miss = np.abs(g - 1)        # as a share of the radius
    if miss.max() > tol or np.sqrt((miss ** 2).mean()) > tol / 2:
        return q
    w = np.linspace(0, 2 * np.pi, 361)[:-1]
    return c + size * np.stack([x + ra * np.cos(w), y + rb * np.sin(w)], 1)


def _offset(p):
    t = np.roll(p, -2, 0) - np.roll(p, 2, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1) / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    a = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    return p + n * (0.5 if a > 0 else -0.5)
