"""Turn a photographed or scanned line drawing into a filled outline (silhouette).

Pipeline: grayscale -> ink mask (Otsu or fixed threshold) -> bridge small gaps ->
label the paper regions enclosed by strokes -> fill by even-odd nesting
(outer outline is solid, a closed curve inside it is a hole, a curve inside that is solid again)
-> contours in pixel coordinates.

With View.cleanup "auto" or "strong" the ink mask and the gap bridging come from cleanup.py, which
copes with messy sketches; "off" is the plain pipeline above, as older projects were made with.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import cleanup
from .cleanup import Reading
from .model import View


@dataclass
class Outline:
    outer: np.ndarray            # (N, 2) float pixel coords, image space (x right, y down)
    holes: list[np.ndarray]


def load_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def ink_mask(gray: np.ndarray, threshold: int = 0) -> np.ndarray:
    """Binary mask (uint8 0/255) of drawn strokes. Handles uneven lighting in photos."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Flatten uneven lighting: divide by a heavily blurred background estimate.
    # (estimated at quarter size: a big closing is slow and the background is smooth anyway)
    h, w = gray.shape
    q = 4
    small = cv2.resize(blur, (max(1, w // q), max(1, h // q)), interpolation=cv2.INTER_AREA)
    k = max(9, (min(small.shape) // 8) | 1)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.resize(cv2.GaussianBlur(bg, (5, 5), 0), (w, h), interpolation=cv2.INTER_LINEAR)
    norm = cv2.divide(blur, bg, scale=255)
    if threshold > 0:
        _, m = cv2.threshold(norm, threshold, 255, cv2.THRESH_BINARY_INV)
    else:
        _, m = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Drop specks.
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m


MAX_WORK_PX = 1800


def work_scale(shape) -> float:
    """Big photos are processed at reduced size; this is the factor (<= 1)."""
    return min(1.0, MAX_WORK_PX / max(shape))


_INK_CACHE: dict[tuple, tuple] = {}


def view_ink(view: View, gray: np.ndarray, reading: Reading | None = None) -> tuple[np.ndarray, float]:
    """Ink mask at working resolution, cropped, with the user's touch-ups. Returns (ink, scale factor
    from full res). reading, if given, collects what the clean-up did. The ink before touch-ups is
    remembered, so a brush stroke doesn't read the photo again."""
    key = (view.image_path, view.threshold, view.cleanup, view.drop_colour,
           tuple(view.crop) if view.crop else None, gray.shape, hash(gray[::7, ::7].tobytes()))
    if key not in _INK_CACHE:
        found = Reading()
        ink, f = _read_ink(view, gray, found)
        _INK_CACHE[key] = (ink, f, found.ruling)
        if len(_INK_CACHE) > 24:
            _INK_CACHE.pop(next(iter(_INK_CACHE)))
    ink, f, ruling = _INK_CACHE[key]
    if reading is not None:
        reading.ruling = ruling
    return cleanup.touch_ink(ink.copy(), view.touch, f), f


def _read_ink(view: View, gray: np.ndarray, reading: Reading) -> tuple[np.ndarray, float]:
    if view.drop_colour:
        bgr = cv2.imread(view.image_path, cv2.IMREAD_COLOR)
        if bgr is not None and bgr.shape[:2] == gray.shape:
            gray = cleanup.drop_colour(bgr, gray)
    f = work_scale(gray.shape)
    if f < 1.0:
        h0, w0 = gray.shape
        gray = cv2.resize(gray, (int(w0 * f), int(h0 * f)), interpolation=cv2.INTER_AREA)
    box = None
    if view.crop:
        x, y, w, h = [int(round(c * f)) for c in view.crop]
        box = (slice(max(0, y), max(0, y + h)), slice(max(0, x), max(0, x + w)))
    if view.cleanup == "off" or view.threshold > 0:
        ink = ink_mask(gray, view.threshold)
        if box:
            keep = np.zeros_like(ink)
            keep[box] = 255
            ink = cv2.bitwise_and(ink, keep)
    else:
        # Only the cropped part is looked at, so what lies outside can't sway the ink level.
        sheet = None
        if not box:                 # paper on a desk: only the paper counts
            q = cleanup.sheet_in(view.image_path, gray)
            if q is not None:
                sheet = cleanup.sheet_mask(gray.shape, q)
                x, y, w, h = cv2.boundingRect(sheet)
                box = (slice(y, y + h), slice(x, x + w))
                bare = int(np.median(gray[sheet > 0])) if sheet.any() else 255
                gray = np.where(sheet > 0, gray, bare).astype(np.uint8)
        part = gray[box] if box else gray
        ink = np.zeros_like(gray)
        if min(part.shape) >= 8:
            got = cleanup.find_ink(part, reading, view.cleanup == "strong")
            ink[box if box else slice(None)] = got
        if sheet is not None:       # the paper's own edge (the fill beyond it is a guess) isn't a line
            ink[cv2.erode(sheet, np.ones((9, 9), np.uint8)) == 0] = 0
    return ink, f


def close_ink(view: View, ink: np.ndarray, reading: Reading | None = None) -> np.ndarray:
    """Bridge gaps: the fixed Close gaps distance everywhere, then the clean-up's own mending."""
    if view.close_gaps > 0:
        g = view.close_gaps
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
    return cleanup.mend(ink, view.cleanup, reading, path=view.kind == "path")


def fill_ink(view: View, ink: np.ndarray, full_shape, reading: Reading | None = None) -> np.ndarray:
    """Close gaps and fill an ink mask; returns the filled mask at full resolution."""
    reading = reading if reading is not None else Reading()
    ink = close_ink(view, ink, reading)
    f = ink.shape[1] / full_shape[1]
    flips = cleanup.flip_points(view.touch, f)
    m = fill_even_odd(ink, holes=view.holes, centred=view.cleanup != "off", flips=flips)
    if view.cleanup != "off":
        m, dropped = cleanup.drop_small(m, flips, bridges=reading.bridges)
        if reading is not None:
            reading.ignored = dropped
            # only joins that shape the outline are worth reporting, not those inside handwriting
            edge = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), np.ones((7, 7), np.uint8))
            h, w = m.shape
            reading.bridges = [b for b in reading.bridges
                               if edge[min(h - 1, max(0, int(b[len(b) // 2][1]))), min(w - 1, max(0, int(b[len(b) // 2][0])))]]
    if m.shape != tuple(full_shape):
        big = cv2.resize(m, (full_shape[1], full_shape[0]), interpolation=cv2.INTER_LINEAR)
        m = np.where(big > 127, 255, 0).astype(np.uint8)
    return m


def filled_mask(view: View, gray: np.ndarray | None = None, splice=None,
                reading: Reading | None = None) -> np.ndarray:
    """Filled silhouette mask (uint8 0/255) for a view, in full-image coordinates.
    splice(ink, f) may replace parts of the ink (detail views) before filling."""
    if gray is None:
        gray = load_gray(view.image_path)
    ink, f = view_ink(view, gray, reading)
    if splice is not None:
        ink = splice(ink, f)
    return fill_ink(view, ink, gray.shape, reading)


def symmetrize(mask: np.ndarray, mode: str, centre: tuple[float, float] | None = None) -> np.ndarray:
    """Make a filled mask mirror-symmetric. Both halves count equally: the signed distance to the
    edge is averaged with its mirror image, so wobble on either side cancels instead of one side
    simply being copied. mode: left-right (mirror line upright), top-bottom (level) or both.
    centre: (x, y) the mirror lines go through; default the middle of the outline."""
    if mode not in ("left-right", "top-bottom", "both") or not mask.any():
        return mask
    if centre is None:
        ys, xs = np.nonzero(mask)
        centre = ((xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0)
    h, w = mask.shape
    m = (mask > 0).astype(np.uint8)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    sd = (inside - outside).astype(np.float32)
    far = -float(h + w)
    if mode in ("left-right", "both"):
        M = np.float32([[-1, 0, 2 * centre[0]], [0, 1, 0]])
        sd = 0.5 * (sd + cv2.warpAffine(sd, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=far))
    if mode in ("top-bottom", "both"):
        M = np.float32([[1, 0, 0], [0, -1, 2 * centre[1]]])
        sd = 0.5 * (sd + cv2.warpAffine(sd, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=far))
    return np.where(sd > 0, 255, 0).astype(np.uint8)


def fill_even_odd(ink: np.ndarray, holes: bool = True, centred: bool = False, flips=()) -> np.ndarray:
    """Fill the paper regions by nesting depth. centred: the edge runs along the middle of the line at
    every point (see cleanup.fill_regions); otherwise solid parts grow by one typical half line width.
    flips: points (x, y) whose region is switched between solid and empty."""
    h, w = ink.shape
    # Pad so the outside paper is one connected region touching the border.
    pad = cv2.copyMakeBorder(ink, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    paper = (pad == 0).astype(np.uint8)
    n_paper, paper_lbl = cv2.connectedComponents(paper, connectivity=4)
    n_ink, ink_lbl = cv2.connectedComponents((pad > 0).astype(np.uint8), connectivity=8)

    # Adjacency between paper regions and ink components: look at every pixel pair one step apart.
    adj_paper_ink: dict[int, set[int]] = {i: set() for i in range(n_paper)}
    adj_ink_paper: dict[int, set[int]] = {i: set() for i in range(n_ink)}
    pairs = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a_p, b_p = _shift_pair(paper_lbl, dy, dx)
        a_i, b_i = _shift_pair(ink_lbl, dy, dx)
        m1 = (a_p > 0) & (b_i > 0)
        m2 = (b_p > 0) & (a_i > 0)
        pairs.append(np.stack([a_p[m1], b_i[m1]], 1))
        pairs.append(np.stack([b_p[m2], a_i[m2]], 1))
    allp = np.unique(np.concatenate(pairs), axis=0) if pairs else np.zeros((0, 2), int)
    for pi, ii in allp:
        adj_paper_ink[int(pi)].add(int(ii))
        adj_ink_paper[int(ii)].add(int(pi))

    # BFS depth from the outside paper region (the one at the corner).
    outside = paper_lbl[0, 0]
    depth = {outside: 0}
    frontier = [outside]
    while frontier:
        nxt = []
        for pi in frontier:
            for ii in adj_paper_ink[pi]:
                for pj in adj_ink_paper[ii]:
                    if pj not in depth:
                        depth[pj] = depth[pi] + 1
                        nxt.append(pj)
        frontier = nxt

    if centred or flips:
        m = cleanup.fill_regions(pad, holes, depth, paper_lbl, [(x + 2, y + 2) for x, y in flips])
        return m[2:2 + h, 2:2 + w]
    lut = np.zeros(n_paper, np.uint8)
    for pi, d in depth.items():
        if d > 0 and (d % 2 == 1 or not holes):
            lut[pi] = 255
    solid = lut[paper_lbl]
    # Claim half of each stroke: grow solid regions into adjacent ink by the stroke half-width.
    dist = cv2.distanceTransform((pad > 0).astype(np.uint8), cv2.DIST_L2, 3)
    half = int(np.ceil(np.percentile(dist[pad > 0], 90))) if (pad > 0).any() else 1
    grown = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half + 1, 2 * half + 1)))
    solid = np.where((pad > 0) & (grown > 0), 255, solid).astype(np.uint8)
    if holes:
        # Re-open holes where growth from the solid side overran a thin hole boundary.
        hole_lut = np.zeros(n_paper, np.uint8)
        for pi, d in depth.items():
            if d > 0 and d % 2 == 0:
                hole_lut[pi] = 255
        hole = hole_lut[paper_lbl]
        solid[hole > 0] = 0
    return solid[2:2 + h, 2:2 + w]


def _shift_pair(arr: np.ndarray, dy: int, dx: int):
    """Two aligned views of arr: a[p] and b[p] are pixels (y, x) and (y+dy, x+dx)."""
    H, W = arr.shape
    ys_a = slice(0, H - dy)
    ys_b = slice(dy, H)
    if dx >= 0:
        xs_a, xs_b = slice(0, W - dx), slice(dx, W)
    else:
        xs_a, xs_b = slice(-dx, W), slice(0, W + dx)
    return arr[ys_a, xs_a], arr[ys_b, xs_b]


def outlines(mask: np.ndarray, min_area_frac: float = 0.002) -> list[Outline]:
    """Outer contours with their holes, largest first. Tiny blobs are dropped."""
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    total = mask.shape[0] * mask.shape[1]
    out = []
    for i, c in enumerate(contours):
        if hier[i][3] != -1:
            continue
        area = cv2.contourArea(c)
        if area < min_area_frac * total:
            continue
        holes = []
        child = hier[i][2]
        while child != -1:
            hc = contours[child]
            if cv2.contourArea(hc) >= min_area_frac * total * 0.25:
                holes.append(hc[:, 0, :].astype(float))
            child = hier[child][0]
        out.append(Outline(outer=c[:, 0, :].astype(float), holes=holes))
    out.sort(key=lambda o: -cv2.contourArea(o.outer.astype(np.float32)))
    return out


def view_outlines(view: View) -> list[Outline]:
    return outlines(filled_mask(view))
