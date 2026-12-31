"""Read messy sketches: find the pen lines on imperfect paper and mend the way hands draw.

Ink (`find_ink`): even out shadows, take off graph-paper ruling, ignore broad smudges and shading,
and keep lines that are clearly darker than the paper's own noise and than rubbed-out earlier tries.

Lines (`mend`): a line gone over several times becomes one line (the slivers of paper between the
passes are closed), and breaks are joined: each loose end looks for the end it was heading for and
the gap is bridged with a smooth curve, or with a corner where two straight runs were meant to meet.

Touch-ups (`touch_ink`) are the user's own Erase / Draw strokes. They are stored with the drawing
(the photo itself is never changed) and are applied after the automatic part, so they always win.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

CLEANUP_MODES = ("off", "auto", "strong")


@dataclass
class Reading:
    """What the clean-up did, for the canvas and the journal. Lengths are in working pixels."""
    stroke: float = 0.0                 # typical pen line width
    bridges: list[np.ndarray] = field(default_factory=list)   # joined breaks, (N, 2) polylines
    merged: int = 0                     # slivers closed between repeated strokes
    ruling: bool = False                # graph paper or ruled lines were taken off
    ignored: int = 0                    # small closed shapes away from the drawing (notes)

    def text(self) -> str:
        out = []
        if self.ruling:
            out.append("took off the paper's ruling")
        if self.merged:
            out.append("merged repeated strokes")
        if self.bridges:
            n = len(self.bridges)
            out.append(f"joined {n} break{'s' if n > 1 else ''}")
        if self.ignored:
            out.append(f"ignored {self.ignored} small shape{'s' if self.ignored > 1 else ''} beside the drawing")
        return ", ".join(out)


def _disc(r: float) -> np.ndarray:
    r = max(0, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


# ----------------------------------------------------------------------------- thinning
def _thin_tables():
    """Zhang-Suen's two removal rules as 256-entry tables over the 8 neighbours p2..p9."""
    t = np.zeros((2, 256), np.uint8)
    for c in range(256):
        p = [(c >> k) & 1 for k in range(8)]          # p2 (north), then clockwise
        b = sum(p)
        a = sum(p[k] == 0 and p[(k + 1) % 8] == 1 for k in range(8))
        if 2 <= b <= 6 and a == 1:
            n, e, s, w = p[0], p[2], p[4], p[6]
            t[0, c] = n * e * s == 0 and e * s * w == 0
            t[1, c] = n * e * w == 0 and n * s * w == 0
    return t


_THIN = _thin_tables()
_NB_KERNEL = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)


def skeleton(mask: np.ndarray) -> np.ndarray:
    """One-pixel-wide centre lines of a binary mask (Zhang-Suen thinning), bool."""
    img = np.pad((mask > 0).astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            code = cv2.filter2D(img, cv2.CV_32F, _NB_KERNEL, borderType=cv2.BORDER_CONSTANT).astype(np.uint8)
            rm = cv2.bitwise_and(_THIN[step][code], img)
            if rm.any():
                img -= rm
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


# ----------------------------------------------------------------------------- ink
def _darkness(gray: np.ndarray) -> np.ndarray:
    """How much darker than the paper around it each pixel is, 0..255 (float)."""
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    h, w = gray.shape
    small = cv2.resize(blur, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    k = max(9, (min(small.shape) // 8) | 1)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, _disc(k // 2))
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), 1.5), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(255.0 - 255.0 * blur.astype(np.float32) / np.maximum(bg, 1), 0, 255).astype(np.float32)


def _noise(dark: np.ndarray) -> float:
    """Spread of the bare paper's darkness (most of any sheet is bare)."""
    sub = dark[::3, ::3].ravel()
    lo = sub[sub <= np.percentile(sub, 60)]
    return max(1.0, float(lo.std()) * 1.8)


def _line_response(dark: np.ndarray, width: float) -> np.ndarray:
    """Keep dark marks narrower than about `width`; broad smudges and shading go to zero."""
    k = max(4, int(round(width)))
    return cv2.subtract(dark, cv2.morphologyEx(dark, cv2.MORPH_OPEN, _disc(k)))


def _ruling(dark: np.ndarray, sigma: float) -> np.ndarray | None:
    """Mask of printed ruling (graph paper, lined paper): many long, straight, evenly spaced lines in
    one direction. None if there is none. Pen lines crossing the ruling are left alone."""
    h, w = dark.shape
    weak = np.where(dark > 4 * sigma, 255, 0).astype(np.uint8)
    out = None
    for upright in (False, True):
        img = weak.T if upright else weak
        src = dark.T if upright else dark
        H, W = img.shape
        best = None
        # find the tilt whose row sums are the most spiky (coarse at reduced size, then fine)
        q = max(1, max(H, W) // 700)
        small = cv2.resize(img, (W // q, H // q), interpolation=cv2.INTER_AREA).astype(np.float32)
        sh, sw = small.shape

        def spiky(a, s=small, sw=sw, sh=sh):
            M = np.float32([[1, 0, 0], [-math.tan(math.radians(a)), 1, math.tan(math.radians(a)) * sw / 2]])
            r = cv2.warpAffine(s, M, (sw, sh)).mean(1)
            return float(np.square(np.diff(r)).sum())
        for step, span in ((0.5, 6.0), (0.1, 0.5)):
            c = best or 0.0
            best = max(np.arange(c - span, c + span + 1e-6, step), key=spiky)
        slope = math.tan(math.radians(best))
        M = np.float32([[1, 0, 0], [-slope, 1, slope * W / 2]])
        flat = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_NEAREST)
        # A sheet that shows its edges, a drawing on top: judge coverage by how much of the width is inked.
        # What the crossing lines and the drawing add everywhere is taken off with a running median.
        cover = (flat > 0).mean(1).astype(np.float32)
        base = cv2.medianBlur((cover * 255).astype(np.uint8).reshape(-1, 1), 31).ravel() / 255.0
        rows = np.flatnonzero(cover - base > 0.3)
        if len(rows) == 0:
            continue
        groups = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)
        centres = np.array([g.mean() for g in groups])
        if len(centres) < 6:
            continue
        gaps = np.diff(centres)
        pitch = float(np.median(gaps))
        even = np.abs(gaps / pitch - np.round(gaps / pitch)) < 0.15
        if pitch < 6 or even.mean() < 0.75 or max(len(g) for g in groups) > 0.5 * pitch:
            continue
        band = np.zeros((H, W), np.uint8)
        for g in groups:
            band[max(0, int(g[0]) - 1):int(g[-1]) + 2] = 255
        band = cv2.warpAffine(band, M, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        on = (band > 0) & (img > 0)
        vals = src[on]
        level = float(np.median(vals))
        spread = float(np.median(np.abs(vals - level))) * 1.48
        # anything clearly darker than the ruling is a pen line crossing or running along it
        m = np.where((band > 0) & (src < level + max(3.5 * spread, 0.45 * level)), 255, 0).astype(np.uint8)
        m = m.T if upright else m
        out = m if out is None else cv2.bitwise_or(out, m)
    return out


def drop_colour(bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """The grey image with coloured marks (red notes, blue ruling, highlighter) painted over with
    paper, leaving pencil and black pen."""
    f = bgr.astype(np.float32)
    # white balance on the paper first, so a warm lamp doesn't make everything "coloured"
    for c in range(3):
        f[..., c] *= 235.0 / max(1.0, float(np.percentile(f[::4, ::4, c], 70)))
    f = cv2.GaussianBlur(np.clip(f, 0, 255), (0, 0), 1.0)
    chroma = f.max(2) - f.min(2)
    m = np.where(chroma > 38, 255, 0).astype(np.uint8)
    m = cv2.dilate(m, _disc(2))
    black = f.max(2) < 95            # black pen stays, even inside a coloured mark
    m[black] = 0
    k = max(9, (min(gray.shape) // 20) | 1)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, _disc(k // 2))
    return np.where(m > 0, paper, gray).astype(np.uint8)


def stroke_width(ink: np.ndarray) -> float:
    """Typical width of the drawn lines, in pixels."""
    if not ink.any():
        return 1.0
    dist = cv2.distanceTransform((ink > 0).astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist > 0)
    return max(1.0, 2.0 * float(np.median(dist[ridge])) - 0.5)


def find_ink(gray: np.ndarray, reading: Reading | None = None, strong: bool = False) -> np.ndarray:
    """Ink mask (0/255) of the pen lines, without shadows, smudges, ruling or faint leftovers."""
    dark = _darkness(gray)
    sigma = _noise(dark)
    rule = _ruling(dark, sigma)
    floor = 5.0 * sigma
    if rule is not None:
        dark = np.where(rule > 0, 0, dark).astype(np.float32)
        # close the nicks the ruling leaves where it crossed a pen line
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, _disc(2))
        if reading is not None:
            reading.ruling = True

    def level_of(d):
        """Typical darkness along the middle of the drawn lines, weighted towards long marks."""
        cand = np.where(d > floor, 255, 0).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        if n < 2:
            return None
        size = np.maximum(st[:, 2], st[:, 3])
        size[0] = 0
        big = size >= max(12, 0.15 * size.max())
        big[0] = False
        ridge = big[lab] & (d >= cv2.dilate(d, np.ones((3, 3), np.uint8)))
        return float(np.percentile(d[ridge], 65)) if ridge.any() else None

    lv = level_of(dark)
    if lv is None:
        return np.zeros_like(gray)
    # Smudges and shading are much wider than a pen line. First with a generous guess of the pen, then
    # with its measured width; a thick marker, whose lines the guess would eat, is left whole.
    lines = _line_response(dark, max(8.0, min(gray.shape) / 90.0))
    lv1 = level_of(lines)
    if lv1 is None or lv1 < 0.5 * lv:
        lines, lv1 = dark, lv
    sw = stroke_width(np.where(lines > max(floor, 0.5 * lv1), 255, 0).astype(np.uint8))
    lines = _line_response(dark, max(6.0, (2.0 if strong else 3.0) * sw))
    lv = level_of(lines) or lv1
    ink = np.where(lines > max(floor, 0.45 * lv), 255, 0).astype(np.uint8)
    # specks: marks no longer than a couple of pen widths
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.maximum(st[:, 2], st[:, 3]) > (4.0 if strong else 2.0) * sw
    keep[0] = False
    return np.where(keep[lab], 255, 0).astype(np.uint8)


# ----------------------------------------------------------------------------- the sheet of paper
def find_sheet(img: np.ndarray) -> np.ndarray | None:
    """The four corners of a sheet of paper photographed on something darker (top left, top right,
    bottom right, bottom left; full-image pixels), or None if the paper fills the picture."""
    gray = img if img.ndim == 2 else img.min(2)      # white paper is bright in every colour
    h, w = gray.shape
    f = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(gray, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    # pen lines off, then paper against desk
    small = cv2.medianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, _disc(5)), 7)
    if float(np.percentile(small, 97)) - float(np.percentile(small, 3)) < 45:
        return None
    # A shadow may fall across the paper, so several levels are tried and the biggest quadrilateral
    # with a crisp paper-to-desk step along all four sides wins; a shadow's soft edge isn't one.
    otsu, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = np.percentile(small, [3, 97])
    best, size = None, 0.0
    for level in sorted({float(otsu), *np.linspace(lo, hi, 10)[1:-1]}):
        q = _sheet_at(small, level)
        if q is not None:
            a = float(cv2.contourArea(q.astype(np.float32)))
            if a > size:
                best, size = q, a
    return None if best is None else (best + 0.5) / f


def sheet_in(path: str, gray: np.ndarray) -> np.ndarray | None:
    """find_sheet for a picture file already read as grey (colour tells paper from desk better)."""
    mode = cv2.IMREAD_REDUCED_COLOR_4 if max(gray.shape) >= 2400 else cv2.IMREAD_COLOR
    img = cv2.imread(path, mode)
    if img is None:
        return find_sheet(gray)
    q = find_sheet(img)
    return None if q is None else q * [gray.shape[1] / img.shape[1], gray.shape[0] / img.shape[0]]


def _sheet_at(small: np.ndarray, level: float) -> np.ndarray | None:
    m = cv2.morphologyEx(np.where(small > level, 255, 0).astype(np.uint8), cv2.MORPH_OPEN, _disc(6))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    big = max(cs, key=cv2.contourArea)
    c = cv2.convexHull(big)
    area = cv2.contourArea(c)
    if not 0.08 * small.size < area < 0.97 * small.size or cv2.contourArea(big) < 0.9 * area:
        return None
    peri = cv2.arcLength(c, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        q = cv2.approxPolyDP(c, eps * peri, True)[:, 0, :].astype(float)
        if len(q) <= 4:
            break
    if len(q) != 4 or cv2.contourArea(q.astype(np.float32)) < 0.88 * area:
        return None
    # Sharpen the corners: a straight line through the middle of each side, crossed with the next.
    edge = big[:, 0, :].astype(float)
    q = order_corners(q)
    h, w = small.shape
    sides = []
    for a, b in zip(q, np.roll(q, -1, 0)):
        length = max(1e-9, float(np.linalg.norm(b - a)))
        d = (b - a) / length
        out = np.array([d[1], -d[0]])                   # corners run clockwise on screen: this points outwards
        t, off = (edge - a) @ d, np.abs((edge - a) @ out)
        near = edge[(off < 5) & (t > 0.12 * length) & (t < 0.88 * length)]
        if len(near) < 8:
            return None
        vx, vy, x0, y0 = cv2.fitLine(near.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        sides.append(np.cross([x0, y0, 1.0], [x0 + vx, y0 + vy, 1.0]))
        ends = near[:: max(1, len(near) // 40)]
        inn, outn = np.round(ends - 3 * out).astype(int), np.round(ends + 3 * out).astype(int)
        ok = ((outn >= 0) & (outn < [w, h]) & (inn >= 0) & (inn < [w, h])).all(1)
        if ok.mean() < 0.5:
            return None                                  # the sheet runs out of the picture on this side
        paper = small[inn[ok, 1], inn[ok, 0]].astype(float)
        step = paper - small[outn[ok, 1], outn[ok, 0]]
        if (step > np.maximum(10, 0.15 * paper)).mean() < 0.75:
            return None
    fine = []
    for k in range(4):
        c = np.cross(sides[k - 1], sides[k])
        if abs(c[2]) < 1e-9:
            return q
        fine.append(c[:2] / c[2])
    fine = np.array(fine)
    return q if np.abs(fine - q).max() > 0.08 * max(small.shape) else fine


def tilted(quad: np.ndarray | None) -> bool:
    """Whether the sheet's corners are clearly off square (opposite sides or corner angles differ)."""
    if quad is None:
        return False
    side = np.roll(quad, -1, 0) - quad
    n = np.linalg.norm(side, axis=1)
    u = side / np.maximum(n[:, None], 1e-9)
    skew = np.abs((u * np.roll(u, -1, 0)).sum(1)).max()          # cosine of the worst corner
    return bool(skew > 0.035 or max(n[0] / n[2], n[2] / n[0], n[1] / n[3], n[3] / n[1]) > 1.03)


def order_corners(q: np.ndarray) -> np.ndarray:
    """Top left, top right, bottom right, bottom left."""
    q = np.asarray(q, float)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def sheet_mask(shape, quad: np.ndarray) -> np.ndarray:
    """Mask of the paper inside its edges, a little in from them."""
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(quad).astype(np.int32), 255)
    return cv2.erode(m, _disc(max(3, 0.012 * max(shape[:2]))), borderValue=255)


SHEET_RATIOS = {"A-series": 2 ** 0.5, "Letter": 11 / 8.5, "square": 1.0}


def straighten(img: np.ndarray, quad: np.ndarray, ratio: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Flatten the sheet with these corners to a straight-on picture. ratio: long side / short side of
    the paper; 0 = work it out from the corners, taking a standard paper size if one is close.
    Returns (picture, 3 x 3 matrix from old to new pixels)."""
    q = order_corners(quad)
    h, w = img.shape[:2]
    # The real width : height of a flat rectangle seen in perspective (camera centred on the picture).
    k = q - np.array([w / 2, h / 2])
    m1, m4, m3, m2 = (np.append(p, 1.0) for p in k)          # TL, TR, BR, BL
    top = float(np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    side = float(np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    wh = top / max(side, 1e-6)
    try:
        k2 = np.cross(m1, m3) @ m4 / (np.cross(m2, m3) @ m4)
        k3 = np.cross(m1, m3) @ m2 / (np.cross(m4, m3) @ m2)
        n2, n3 = k2 * m2 - m1, k3 * m4 - m1                  # along the height, along the width
        f2 = 0.0                                             # focal length squared, in pixels
        if abs(n2[2]) > 0.05 and abs(n3[2]) > 0.05:
            f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
        if not (0.5 * max(w, h)) ** 2 < f2 < (3 * max(w, h)) ** 2:
            f2 = (0.8 * max(w, h)) ** 2                      # a phone's main camera, near enough
        wh = math.sqrt((n3[:2] @ n3[:2] / f2 + n3[2] ** 2) / (n2[:2] @ n2[:2] / f2 + n2[2] ** 2))
    except (ZeroDivisionError, FloatingPointError):
        pass
    long = max(wh, 1 / wh)
    if ratio > 0:
        long = ratio
    else:
        near = min(SHEET_RATIOS.values(), key=lambda r: abs(r / long - 1))
        if abs(near / long - 1) < 0.05:
            long = near
    W = max(top, side * wh) if wh >= 1 else max(side, top / wh) / long
    H = W / long if wh >= 1 else W * long
    W, H = max(16, int(round(W))), max(16, int(round(H)))
    M = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_AREA if W < top else cv2.INTER_CUBIC), M


def move_marks(view, M: np.ndarray, children=()) -> None:
    """Carry everything marked on a drawing over to its straightened photo. children: the views whose
    section line or detail circle is drawn on this one."""
    def at(x, y):
        q = cv2.perspectiveTransform(np.float64([[[x, y]]]), M)[0, 0]
        return float(q[0]), float(q[1])

    def grow(x, y):              # how much a small length near (x, y) is enlarged
        a, b, c = np.array(at(x, y)), np.array(at(x + 1, y)), np.array(at(x, y + 1))
        return math.sqrt(abs(float(np.cross(np.append(b - a, 0), np.append(c - a, 0))[2])))

    def marks(m):
        if m is None:
            return None
        if len(m) == 3:          # circle: centre and radius
            return [*at(m[0], m[1]), m[2] * grow(m[0], m[1])]
        return [*at(m[0], m[1]), *at(m[2], m[3]), *m[4:]]

    for d in view.dimensions:
        d.x1, d.y1 = at(d.x1, d.y1)
        d.x2, d.y2 = at(d.x2, d.y2)
        if d.orient == "ang":
            d.x3, d.y3 = at(d.x3, d.y3)
    if view.crop:
        x, y, w, h = view.crop
        q = np.array([at(x, y), at(x + w, y), at(x + w, y + h), at(x, y + h)])
        lo, hi = q.min(0), q.max(0)
        view.crop = [float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])]
    if view.scale > 0:           # mm per pixel, judged at the middle of the marks or the origin
        x, y = view.origin or (0.0, 0.0)
        view.scale /= max(1e-9, grow(x, y))
    view.axis, view.boundary, view.scale_line = marks(view.axis), marks(view.boundary), marks(view.scale_line)
    if view.origin:
        view.origin = list(at(*view.origin))
    for r in view.reliefs:
        r.scale *= grow(r.x, r.y)
        r.x, r.y = at(r.x, r.y)
    view.touch = [[kind, r * grow(xy[0], xy[1]), [c for i in range(0, len(xy), 2) for c in at(xy[i], xy[i + 1])]]
                  for kind, r, xy in view.touch if len(xy) >= 2]
    for c in children:
        c.marker = marks(c.marker)


# ----------------------------------------------------------------------------- mending lines
def merge_strokes(ink: np.ndarray, sw: float, reading: Reading | None = None, strong: bool = False) -> np.ndarray:
    """Close the slivers of paper between repeated passes of the same line. A thin region is only a
    sliver if a much bigger one lies beside it: a thin wall drawn on its own stays a wall."""
    paper = np.pad((ink == 0).astype(np.uint8), 1, constant_values=1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)
    if n < 3:
        return ink
    dist = cv2.distanceTransform(paper, cv2.DIST_L2, 5)
    width = np.zeros(n)
    area = st[:, cv2.CC_STAT_AREA].astype(float)
    outside = lab[0, 0]
    inner = [i for i in range(1, n) if i != outside]
    biggest = max(area[i] for i in inner)
    fill = np.zeros(n, bool)
    lim = (6.0 if strong else 3.6) * sw
    for i in inner:
        if area[i] > 0.2 * biggest and area[i] > 60 * sw * sw:
            continue
        x, y, bw, bh = st[i, :4]
        box = (slice(y, y + bh), slice(x, x + bw))
        width[i] = 2 * float(dist[box][lab[box] == i].max())
        length = area[i] / max(1.0, 0.7 * width[i])
        # a ring-shaped sliver (its box is far larger than itself) may be a real thin wall
        ringlike = st[i, 2] * st[i, 3] > 12 * area[i] and _has_inside(lab == i)
        if width[i] <= 1.3 * sw or (not ringlike and width[i] <= lim and length > 3 * width[i]):
            fill[i] = True
    if not fill.any():
        return ink
    if reading is not None:
        reading.merged += int(fill.sum())
    out = ink.copy()
    out[fill[lab][1:-1, 1:-1]] = 255
    return out


def _has_inside(region: np.ndarray) -> bool:
    cs, hier = cv2.findContours(region.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    total = float(region.sum())
    return any(hier[0][k][3] >= 0 and cv2.contourArea(c) > total for k, c in enumerate(cs))


def _ends(ink: np.ndarray, sw: float):
    """Loose line ends: [(point, outward unit direction, component, length of that component)]."""
    sk = skeleton(ink).astype(np.uint8)
    nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - sk
    n, lab, st, mid = cv2.connectedComponentsWithStats(sk, connectivity=8)
    h, w = sk.shape
    out = []
    tips = np.zeros(n, int)
    np.add.at(tips, lab[(sk > 0) & (nb == 1)], 1)
    reach = max(10, int(round(7 * sw)))
    spur = max(3, int(round(1.6 * sw)))
    for k in range(1, n):          # a dot: can be joined on both sides
        if tips[k] == 0 and st[k, cv2.CC_STAT_AREA] < 4 * sw:
            e = (np.round(mid[k]), np.zeros(2), k, 4 * sw)
            out += [e, e]
    for y, x in zip(*np.nonzero((sk > 0) & (nb == 1))):
        # walk back along the line to find where it was heading
        path = [(int(y), int(x))]
        seen = {path[0]}
        forked = False
        while len(path) <= reach:
            cy, cx = path[-1]
            nxt = [(cy + dy, cx + dx) for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
                   if 0 <= cy + dy < h and 0 <= cx + dx < w and sk[cy + dy, cx + dx] and (cy + dy, cx + dx) not in seen]
            if not nxt:
                break
            if len(nxt) > 2:
                forked = True
                break
            path.append(nxt[0])
            seen.update(nxt)
        if forked and len(path) <= spur:
            continue                      # thinning whisker, not a line end
        p = np.array(path, float)[:, ::-1]
        skip = min(len(p) - 1, int(round(sw)))      # the very tip often hooks
        tail = p[skip:] if len(p) - skip >= 3 else p
        if len(tail) >= 2:
            while True:        # look only as far back as the line runs straight, not round a corner
                c = tail.mean(0)
                _, _, vt = np.linalg.svd(tail - c, full_matrices=False)
                d = vt[0]
                if len(tail) <= 2.5 * sw or np.abs((tail - c) @ vt[1]).max() <= 0.35 * sw:
                    break
                tail = tail[:max(3, int(0.75 * len(tail)))]
            if d @ (p[0] - p[-1]) < 0:
                d = -d
        else:
            d = np.zeros(2)
        length = float(st[lab[y, x], cv2.CC_STAT_AREA])
        if length < 4 * sw:
            d, length = np.zeros(2), 4 * sw
        out.append((p[0], d, int(lab[y, x]), length))
    return out


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 25.0             # a dot or tiny dash has no direction of its own: it may go either way
    return math.degrees(math.acos(float(np.clip(a @ b / (na * nb), -1, 1))))


def bridge_gaps(ink: np.ndarray, sw: float, reading: Reading | None = None, strong: bool = False,
                path: bool = False) -> np.ndarray:
    """Join breaks in the lines. Every pair of loose ends that point at each other (or whose lines
    meet in a corner) is a candidate; the best fits are joined first, each end once. path: the
    drawing is a line that may be open on purpose, so only its separate pieces are joined."""
    ends = _ends(ink, sw)
    if len(ends) < 2:
        return ink
    ys, xs = np.nonzero(ink)
    diag = math.hypot(float(np.ptp(xs)), float(np.ptp(ys)))
    reach = (0.28 if strong else 0.14) * diag
    share = 0.8 if strong else 0.45            # of the shorter line's own length
    cands = []
    for i, (p, dp, ci, li) in enumerate(ends):
        for j in range(i + 1, len(ends)):
            q, dq, cj, lj = ends[j]
            v = q - p
            d = float(np.linalg.norm(v))
            if ci == cj and (path or d > 0.4 * li or not dp.any()):      # not the two ends of one dash
                continue
            if d < 1 or d > max(3 * sw, reach):
                continue
            a, b = _angle(dp, v), _angle(dq, -v)
            # a short dash between two breaks may be joined over more than its own length, if it lines up
            if d > max(3 * sw, (2.0 if a < 30 and b < 30 else share) * min(li, lj)):
                continue
            curve, bend = None, 0.0
            sharp = not path and d > 2.5 * sw and a + b > 60 and dp.any() and dq.any()      # a corner, not a curve
            if d <= 2.5 * sw or (a < 50 and b < 50 and not sharp):
                k = 0.4 * d
                t = np.linspace(0, 1, max(8, int(d / 2)))[:, None]
                p1, q1 = (p + k * dp, q + k * dq) if a < 50 and b < 50 else (p + v / 3, q - v / 3)
                curve = (1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * q1 + t ** 3 * q
                bend = (a + b) / 90.0
            elif not path:
                # do the two lines, carried on, meet at a corner between the ends?
                den = dp[0] * dq[1] - dp[1] * dq[0]
                if abs(den) > 0.25:
                    s = (v[0] * dq[1] - v[1] * dq[0]) / den
                    u = (v[0] * dp[1] - v[1] * dp[0]) / den
                    if -2 * sw < s < 1.6 * d and -2 * sw < u < 1.6 * d:
                        curve = np.array([p, p + s * dp, q])
                        bend = 0.8
            if curve is None and sharp and a < 50 and b < 50:
                curve, bend = np.array([p, q]), (a + b) / 90.0
            if curve is None and strong and not path and d < 0.5 * reach and a < 100 and b < 100:
                curve, bend = np.array([p, q]), 3.0
            if curve is not None:
                cands.append((d * (1 + bend), i, j, curve))
    cands.sort(key=lambda c: c[0])
    used: set[int] = set()
    out = ink.copy()
    piece = list(range(max(e[2] for e in ends) + 1))

    def root(k):
        while piece[k] != k:
            k = piece[k]
        return k
    for _, i, j, curve in cands:
        if i in used or j in used:
            continue
        if path and root(ends[i][2]) == root(ends[j][2]):
            continue
        if _crosses(ink, curve):
            continue
        used |= {i, j}
        piece[root(ends[i][2])] = root(ends[j][2])
        cv2.polylines(out, [np.round(curve * 16).astype(np.int32)], False, 255, max(1, int(round(sw))), cv2.LINE_8, 4)
        if reading is not None:
            reading.bridges.append(curve)
    if not path:
        _run_on(out, ink, ends, used, sw, reach, share, reading, strong)
    return out


def _crosses(ink: np.ndarray, curve: np.ndarray) -> bool:
    """Whether a bridge would run through another line on its way."""
    c = curve
    if len(c) < 8:
        c = np.concatenate([a + (b - a) * np.linspace(0, 1, 30)[:, None] for a, b in zip(c[:-1], c[1:])])
    h, w = ink.shape
    c = np.round(c).astype(int)
    c = c[(c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 0] < w) & (c[:, 1] < h)]
    paper = np.flatnonzero(ink[c[:, 1], c[:, 0]] == 0)
    if not len(paper):
        return False
    # ink before the first and after the last bare pixel is the two lines being joined
    return bool((ink[c[paper[0]:paper[-1], 1], c[paper[0]:paper[-1], 0]] > 0).any())


def _run_on(out, ink, ends, used, sw, reach, share, reading, strong):
    """An end that stops just short of another line (a T or a corner) is carried on until it meets it."""
    h, w = ink.shape
    for i, (p, d, _, length) in enumerate(ends):
        if i in used or not d.any():
            continue
        far = min((0.6 if strong else 0.3) * reach, 0.5 * share * length)
        t = np.arange(0.0, max(far, 3 * sw), 1.0)
        c = np.round(p + t[:, None] * d).astype(int)
        ok = (c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 0] < w) & (c[:, 1] < h)
        on = (ink[np.clip(c[:, 1], 0, h - 1), np.clip(c[:, 0], 0, w - 1)] > 0) & ok
        hit = np.flatnonzero(on & (np.cumsum(~on) > 0))       # after leaving its own line
        if len(hit) == 0:
            continue
        q = c[hit[0]].astype(float)
        cv2.line(out, tuple(np.round(p).astype(int).tolist()), tuple(q.astype(int).tolist()), 255,
                 max(1, int(round(sw))))
        if reading is not None:
            reading.bridges.append(np.array([p, q]))


def mend(ink: np.ndarray, mode: str, reading: Reading | None = None, path: bool = False) -> np.ndarray:
    """Merge repeated strokes and join breaks."""
    if mode == "off" or not ink.any():
        return ink
    strong = mode == "strong"
    sw = stroke_width(ink)
    if reading is not None:
        reading.stroke = sw
    ink = merge_strokes(ink, sw, reading, strong)
    ink = bridge_gaps(ink, sw, reading, strong, path)
    return merge_strokes(ink, sw, reading, strong)


# ----------------------------------------------------------------------------- filling
def fill_regions(ink: np.ndarray, holes: bool, depth: dict[int, int], paper_lbl: np.ndarray,
                 flips: list[tuple[int, int]] = ()) -> np.ndarray:
    """Solid mask from paper regions and their nesting depth. Each ink pixel goes to the region it is
    nearest to, so the edge runs along the middle of the line however thick it is there, and a stub
    that overshoots a corner belongs to the outside. flips: points whose region is switched between
    solid and empty by hand."""
    n = int(paper_lbl.max()) + 1
    solid = np.zeros(n, np.uint8)
    for r, d in depth.items():
        if d > 0 and (d % 2 == 1 or not holes):
            solid[r] = 1
    _, near = cv2.distanceTransformWithLabels((ink > 0).astype(np.uint8), cv2.DIST_L2, 5,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    # DIST_LABEL_PIXEL numbers every paper pixel: look up which region that pixel is in
    region = np.zeros(int(near.max()) + 1, np.int32)
    bare = ink == 0
    region[near[bare]] = paper_lbl[bare]
    owner = region[near]
    h, w = ink.shape
    for x, y in flips:
        if 0 <= x < w and 0 <= y < h:
            solid[owner[y, x]] ^= 1
    return np.where(solid[owner] > 0, 255, 0).astype(np.uint8)


def drop_small(mask: np.ndarray, keep: list[tuple[int, int]], frac: float = 0.006, bridges=()) -> tuple[np.ndarray, int]:
    """Leave out solid bits far smaller than the drawing (loops in handwriting). A small shape that
    only closed because breaks in it were joined (bridges) is a written word, up to a larger size."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=4)
    if n < 3:
        return mask, 0
    a = st[:, cv2.CC_STAT_AREA]
    ok = a >= frac * a[1:].max()
    ok[0] = False
    h, w = mask.shape
    for b in bridges:
        x, y = np.round(np.asarray(b)[len(b) // 2]).astype(int)
        for i in set(lab[max(0, y - 3):y + 4, max(0, x - 3):x + 4].ravel().tolist()) - {0}:
            ok[i] &= a[i] >= 0.03 * a[1:].max()
    for x, y in keep:
        if 0 <= x < w and 0 <= y < h:
            ok[lab[y, x]] = lab[y, x] > 0
    dropped = int((~ok[1:] & (a[1:] > 0.00005 * h * w)).sum())
    return np.where(ok[lab], 255, 0).astype(np.uint8), dropped


# ----------------------------------------------------------------------------- touch-ups
def touch_ink(ink: np.ndarray, touch: list, f: float) -> np.ndarray:
    """Apply the user's Erase / Draw strokes: [["erase" | "draw", radius, [x, y, x, y, ...]], ...] in
    full-image pixels. "flip" entries are for the fill (see fill_regions)."""
    if not touch:
        return ink
    ink = ink.copy()
    for kind, r, xy in touch:
        if kind not in ("erase", "draw") or len(xy) < 2:
            continue
        p = np.round(np.asarray(xy, float).reshape(-1, 2) * f * 16).astype(np.int32)
        if len(p) == 1:
            p = np.vstack([p, p])
        cv2.polylines(ink, [p], False, 0 if kind == "erase" else 255, max(1, int(round(2 * r * f))), cv2.LINE_8, 4)
    return ink


def flip_points(touch: list, f: float) -> list[tuple[int, int]]:
    return [(int(round(xy[0] * f)), int(round(xy[1] * f))) for kind, _, xy in touch if kind == "flip"]
