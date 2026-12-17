"""Generate a fake 'hand-drawn' ring drawing set (front, side, top, section) plus a project file.

Run:  python examples/make_ring_example.py examples/ring
Then: python -m sketchcad build examples/ring/ring.sketchcad.json -o ring.stl
Ring: inner diameter 17 mm, outer 21 mm, band 4 mm wide, comfort-fit (domed) outside.
The drawings are deliberately not to scale; the dimensions fix that.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sketchcad.model import Dimension, Project, View  # noqa: E402

rng = np.random.default_rng(1)


def paper(w=900, h=900):
    img = np.full((h, w), 235, np.uint8)
    img = img + rng.normal(0, 6, img.shape)
    # uneven lighting like a phone photo
    yy, xx = np.mgrid[0:h, 0:w]
    img = img - 25 * (xx / w) - 15 * (yy / h)
    return np.clip(img, 0, 255).astype(np.uint8)


def wobble(pts, amp=1.5):
    pts = np.asarray(pts, float)
    n = len(pts)
    t = np.linspace(0, 2 * np.pi, n)
    off = amp * np.stack([np.sin(3 * t + 1), np.cos(5 * t)], 1)
    return (pts + off).astype(np.int32)


def stroke(img, pts, closed=True):
    cv2.polylines(img, [wobble(pts).reshape(-1, 1, 2)], closed, 40, 3, cv2.LINE_AA)


def ellipse_pts(cx, cy, rx, ry, n=360):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


def rect_pts(x0, y0, x1, y1, n=80):
    top = np.stack([np.linspace(x0, x1, n), np.full(n, y0)], 1)
    right = np.stack([np.full(n, x1), np.linspace(y0, y1, n)], 1)
    bot = np.stack([np.linspace(x1, x0, n), np.full(n, y1)], 1)
    left = np.stack([np.full(n, x0), np.linspace(y1, y0, n)], 1)
    return np.vstack([top, right, bot, left])


def domed_band(x0, x1, y_in, y_out, n=60):
    """Band cross-section: flat inner edge at y_in, domed outer edge peaking at y_out."""
    xs = np.linspace(x0, x1, n)
    shoulder = y_in + (y_out - y_in) * 0.55
    t = (xs - (x0 + x1) / 2) / ((x1 - x0) / 2)
    dome = shoulder + (y_out - shoulder) * np.sqrt(np.clip(1 - t ** 2, 0, 1))
    inner = np.stack([xs[::-1], np.full(n, y_in)], 1)
    outer = np.stack([xs, dome], 1)
    return np.vstack([outer, inner])


def main(out):
    os.makedirs(out, exist_ok=True)
    s = 30  # px per mm, roughly; each view is drawn a bit off-scale on purpose
    views = []

    # FRONT: looking down the finger hole. Concentric circles, slightly squashed.
    img = paper()
    c = 450
    stroke(img, ellipse_pts(c, c, 10.5 * s * 1.08, 10.5 * s))
    stroke(img, ellipse_pts(c, c, 8.5 * s * 1.08, 8.5 * s * 0.97))
    cv2.imwrite(f"{out}/front.png", img)
    views.append(View(f"{out}/front.png", "front", "Front", dimensions=[
        Dimension(c - 10.5 * s * 1.08, c - 10.5 * s - 40, c + 10.5 * s * 1.08, c - 10.5 * s - 40, 21.0, "h", "OD"),
        Dimension(c - 8.5 * s * 1.08, c + 120, c + 8.5 * s * 1.08, c + 120, 17.0, "h", "ID"),
        Dimension(c + 10.5 * s * 1.08 + 40, c - 10.5 * s, c + 10.5 * s * 1.08 + 40, c + 10.5 * s, 21.0, "v", "OD"),
    ]))

    # SIDE: band seen edge-on, 4 mm wide x 21 tall, drawn too wide.
    img = paper()
    x0, x1 = 450 - 2 * s * 1.3, 450 + 2 * s * 1.3
    stroke(img, rect_pts(x0, 450 - 10.5 * s, x1, 450 + 10.5 * s))
    cv2.imwrite(f"{out}/side.png", img)
    views.append(View(f"{out}/side.png", "side", "Side", dimensions=[
        Dimension(x0, 120, x1, 120, 4.0, "h", "width")]))

    # TOP: 21 x 4, no dimensions: sized from the other views.
    img = paper()
    stroke(img, rect_pts(450 - 10.5 * s * 0.9, 450 - 2 * s, 450 + 10.5 * s * 0.9, 450 + 2 * s))
    cv2.imwrite(f"{out}/top.png", img)
    views.append(View(f"{out}/top.png", "top", "Top"))

    # SECTION through the ring axis, in the side plane: two domed band profiles.
    img = paper()
    sx = 4.0  # section drawn larger
    x0, x1 = 450 - 2 * s * sx / 2, 450 + 2 * s * sx / 2
    cy = 450
    k = 18  # px per mm vertically in the section (not to scale with horizontal)
    top = domed_band(x0, x1, cy - 8.5 * k, cy - 10.5 * k)
    bot = top.copy()
    bot[:, 1] = 2 * cy - bot[:, 1]
    stroke(img, top)
    stroke(img, bot)
    cv2.line(img, (60, cy), (840, cy), 120, 1)  # light centre line, ignored by thresholding
    cv2.imwrite(f"{out}/section.png", img)
    views.append(View(f"{out}/section.png", "section", "Section A-A", section_plane="side",
                      axis=[60, cy, 840, cy], dimensions=[
        Dimension(x0, cy - 10.5 * k - 30, x1, cy - 10.5 * k - 30, 4.0, "h", "width"),
        Dimension(x1 + 40, cy - 10.5 * k, x1 + 40, cy + 10.5 * k, 21.0, "v", "OD"),
        Dimension(x0 - 40, cy - 10.5 * k, x0 - 40, cy - 8.5 * k, 2.0, "v", "thickness"),
    ]))

    p = Project(views)
    p.save(f"{out}/ring.sketchcad.json")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "ring"))
