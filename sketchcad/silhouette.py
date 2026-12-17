"""Turn a photographed or scanned line drawing into a filled outline (silhouette).

Pipeline: grayscale -> ink mask (Otsu or fixed threshold) -> bridge small gaps ->
label the paper regions enclosed by strokes -> fill by even-odd nesting
(outer outline is solid, a closed curve inside it is a hole, a curve inside that is solid again)
-> contours in pixel coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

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
    k = max(31, (min(gray.shape) // 8) | 1)
    bg = cv2.morphologyEx(blur, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    norm = cv2.divide(blur, bg, scale=255)
    if threshold > 0:
        _, m = cv2.threshold(norm, threshold, 255, cv2.THRESH_BINARY_INV)
    else:
        _, m = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Drop specks.
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m


MAX_WORK_PX = 1800


def filled_mask(view: View, gray: np.ndarray | None = None) -> np.ndarray:
    """Filled silhouette mask (uint8 0/255) for a view, in full-image coordinates.
    Big photos are processed at reduced size and scaled back up."""
    if gray is None:
        gray = load_gray(view.image_path)
    h0, w0 = gray.shape
    f = min(1.0, MAX_WORK_PX / max(h0, w0))
    if f < 1.0:
        small = cv2.resize(gray, (int(w0 * f), int(h0 * f)), interpolation=cv2.INTER_AREA)
        import copy
        v2 = copy.copy(view)
        v2.crop = [c * f for c in view.crop] if view.crop else None
        m = _filled_mask_work(v2, small)
        big = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_LINEAR)
        return np.where(big > 127, 255, 0).astype(np.uint8)
    return _filled_mask_work(view, gray)


def _filled_mask_work(view: View, gray: np.ndarray) -> np.ndarray:
    ink = ink_mask(gray, view.threshold)
    if view.crop:
        x, y, w, h = [int(round(c)) for c in view.crop]
        keep = np.zeros_like(ink)
        keep[max(0, y):y + h, max(0, x):x + w] = 255
        ink = cv2.bitwise_and(ink, keep)
    if view.close_gaps > 0:
        g = view.close_gaps
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
    return fill_even_odd(ink, holes=view.holes)


def fill_even_odd(ink: np.ndarray, holes: bool = True) -> np.ndarray:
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
