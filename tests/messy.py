"""Synthetic messy sketches with a known right answer, for testing the ink clean-up.

Each drawing is a set of closed loops (outline first, then holes) drawn the way a hand does it:
wobbly, in several overlapping strokes, with gaps, uneven pressure, overshot corners, on paper with
shadows, smudges, rubbed-out lines, graph ruling or notes. `make(shape, *flaws)` returns the photo
(BGR) and the filled mask a perfect reader would produce."""
from __future__ import annotations

import cv2
import numpy as np

W, H = 1400, 1100
FLAWS = ("clean", "gaps", "corner_gaps", "double", "faint", "shadow", "smudge", "ghost", "graph", "notes",
         "overshoot", "everything")
SHAPES = ("ring", "plate", "leaf", "signet")


def _circle(cx, cy, r, ry=None, n=400):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.4
    return np.stack([cx + r * np.cos(t), cy + (ry or r) * np.sin(t)], 1)


def _poly(pts, n=100):
    pts = np.asarray(pts, float)
    return np.concatenate([a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None]
                           for a, b in zip(pts, np.roll(pts, -1, 0))])


def loops(shape):
    """[(points, corner indices)], outline first, then holes."""
    cx, cy = W / 2, H / 2
    if shape == "ring":
        return [(_circle(cx, cy, 400), []), (_circle(cx, cy + 15, 310), [])]
    if shape == "plate":
        p = _poly([(300, 250), (1100, 250), (1100, 850), (520, 850), (300, 640)])
        return [(p, [0, 100, 200, 300, 400]), (_circle(820, 540, 110), [])]
    if shape == "leaf":
        t = np.linspace(0, 1, 250, endpoint=False)
        up = np.stack([250 + 900 * t, cy - 280 * np.sin(np.pi * t) ** 0.9], 1)
        dn = np.stack([1150 - 900 * t, cy + 200 * np.sin(np.pi * t) ** 1.1], 1)
        return [(np.vstack([up, dn]), [0, 250])]
    top = _poly([(420, 330), (560, 210), (840, 210), (980, 330)])[:300]
    a = np.linspace(-0.62, np.pi + 0.62, 400)
    arc = np.stack([cx + 344 * np.cos(a), 530 + 344 * np.sin(a)], 1)
    return [(np.vstack([top, arc]), [0, 100, 200, 300]), (_circle(cx, 560, 230), [])]


def truth(shape):
    ls = loops(shape)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(ls[0][0]).astype(np.int32)], 255)
    for p, _ in ls[1:]:
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 0)
    return m


def _wobble(n, rng, amp, waves=14):
    f = np.fft.rfftfreq(n, 1.0 / n)
    spec = (rng.normal(size=(2, len(f))) + 1j * rng.normal(size=(2, len(f)))) * np.exp(-(f / waves) ** 2)
    spec[:, 0] = 0
    w = np.fft.irfft(spec, n)
    return (amp * w / (w.std() + 1e-9)).T


def _stroke(dark, pts, width, level, rng, pressure=0.0):
    """Draw a polyline into the darkness map (0 = paper, 1 = black), darkest wins."""
    n = len(pts)
    press = np.ones(n)
    if pressure:
        press = 1 - pressure * (0.5 + 0.5 * np.sin(np.linspace(0, rng.uniform(5, 9), n) + rng.uniform(0, 6)))
    lay = np.zeros_like(dark)
    q = np.round(pts * 16).astype(int)
    for i in range(n - 1):
        cv2.line(lay, tuple(map(int, q[i])), tuple(map(int, q[i + 1])), float(level * press[i]), width, cv2.LINE_AA, 4)
    np.maximum(dark, lay, out=dark)


def make(shape, *flaws, seed=1):
    rng = np.random.default_rng(seed + 100 * SHAPES.index(shape))
    fl = set(flaws)
    if "everything" in fl:
        fl |= {"gaps", "double", "shadow", "smudge", "ghost", "notes", "overshoot"}
    level = 0.22 if "faint" in fl else 0.7
    width = 4
    dark = np.zeros((H, W), np.float32)
    for li, (p, corners) in enumerate(loops(shape)):
        n = len(p)
        passes = 3 if "double" in fl else 1
        for k in range(passes):
            q = p + _wobble(n, rng, 1.6 if passes == 1 else 3.2)
            if passes > 1:           # each pass sits a little off the last
                q = q + rng.normal(0, 3.0, 2)
            keep = np.ones(n, bool)
            if "gaps" in fl:
                for c in rng.choice(n, 4 if li == 0 else 2, replace=False):
                    g = rng.uniform(18, 46) / (np.linalg.norm(np.diff(p, axis=0), axis=1).mean())
                    keep[(c + np.arange(int(g))) % n] = False
            if "corner_gaps" in fl:
                for c in corners:
                    d = np.linalg.norm(p - p[c], axis=1)
                    keep[d < rng.uniform(12, 26)] = False
            if keep.all():
                runs = [np.arange(n + 1) % n]
            else:
                s = int(np.flatnonzero(~keep)[0])
                order = (np.arange(n) + s) % n
                runs = [r for r in np.split(order, np.flatnonzero(np.diff(keep[order].astype(int))) + 1) if keep[r[0]]]
            for r in runs:
                if len(r) > 2:
                    _stroke(dark, q[r], width, level, rng, 0.35)
        if "overshoot" in fl:
            for c in corners:
                for a, b in ((c - 6, c), (c + 6, c)):
                    d = p[b % n] - p[a % n]
                    d /= np.linalg.norm(d) + 1e-9
                    _stroke(dark, np.array([p[c], p[c] + d * rng.uniform(20, 40)]), width, level, rng)
    if "ghost" in fl:             # a rubbed-out earlier try, still faintly there
        p = loops(shape)[0][0]
        c = p.mean(0)
        _stroke(dark, (p[: int(len(p) * 0.6)] - c) * 0.93 + c + 12, width, 0.16, rng)
    if "notes" in fl:
        for txt, x, y, s in (("R 12.5", 60, 90, 1.6), ("Kell ring v2", 60, 1050, 1.5), ("18.0 mm", 1120, 1030, 1.3)):
            lay = np.zeros(dark.shape, np.uint8)
            cv2.putText(lay, txt, (x, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, s, 255, 3, cv2.LINE_AA)
            np.maximum(dark, lay.astype(np.float32) / 255 * level, out=dark)
    paper = np.full((H, W, 3), (232, 238, 240), np.float32)
    if "graph" in fl:
        rot = cv2.getRotationMatrix2D((W / 2, H / 2), 1.2, 1.15)
        g = np.zeros((H, W), np.float32)
        g[::36, :] = g[1::36, :] = 1
        g[:, ::36] = g[:, 1::36] = 1
        g = cv2.warpAffine(g, rot, (W, H), flags=cv2.INTER_AREA)
        paper -= g[..., None] * np.array([30, 62, 82], np.float32)
    if "smudge" in fl:
        for _ in range(5):
            s = np.zeros((H, W), np.float32)
            cv2.ellipse(s, (int(rng.uniform(250, 1150)), int(rng.uniform(200, 900))),
                        (int(rng.uniform(40, 110)), int(rng.uniform(15, 40))), rng.uniform(0, 180), 0, 360, 1.0, -1)
            paper *= 1 - 0.22 * cv2.GaussianBlur(s, (0, 0), 7)[..., None]
    img = paper * (1 - cv2.GaussianBlur(dark, (0, 0), 0.8))[..., None]
    if "shadow" in fl:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        sh = 1 / (1 + np.exp(-(xx * 0.8 + yy * 0.6 - 900) / 25))
        img *= (1 - 0.45 * sh - 0.15 * yy / H)[..., None]
    img += rng.normal(0, 4.0, (H, W, 1))
    return np.clip(img, 0, 255).astype(np.uint8), truth(shape)


def score(mask, want):
    """(overlap 0..1, pieces, holes) of what was read against the truth."""
    from sketchcad.silhouette import outlines
    ols = outlines(mask)
    iou = float(((mask > 0) & (want > 0)).sum() / max(1, ((mask > 0) | (want > 0)).sum()))
    return iou, len(ols), sum(len(o.holes) for o in ols)
