"""A harder example: a tapered, domed ring with an oval finger hole, built by lofting four
cross-sections around the ring axis and following the front view's inner outline.

Run:  python examples/make_tapered_ring.py examples/tapered
Then: python -m sketchcad build examples/tapered/tapered.sketchcad.json -o tapered.stl

Top of the shank: 6 mm wide, 3 mm thick. Sides: 3.5 x 2. Bottom: 2.5 x 1.6.
Finger hole: 17.5 mm wide x 16.5 mm tall (slightly oval, a comfort shape).
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from make_ring_example import domed_band, paper, stroke  # noqa: E402
from sketchcad.model import Dimension, Project, View  # noqa: E402

STATIONS = {0: (6.0, 3.0), 90: (3.5, 2.0), 180: (2.5, 1.6), 270: (3.5, 2.0)}  # width, thickness
HOLE = (17.5 / 2, 16.5 / 2)


def thickness_at(theta):
    """Rough thickness around the ring, for drawing the front view's outer outline."""
    ks = sorted(STATIONS)
    th = theta % 360
    for i, a in enumerate(ks):
        b = ks[(i + 1) % len(ks)] + (360 if i + 1 == len(ks) else 0)
        if a <= th < b:
            t = (th - a) / (b - a)
            s = t * t * (3 - 2 * t)
            return STATIONS[a][1] * (1 - s) + STATIONS[ks[(i + 1) % len(ks)]][1] * s
    return STATIONS[0][1]


def main(out):
    os.makedirs(out, exist_ok=True)
    s = 24
    c = 450
    views = []

    # FRONT: oval hole + outer outline (thick at the top, thin at the bottom).
    img = paper()
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    hole = np.stack([c + HOLE[0] * s * np.sin(t), c - HOLE[1] * s * np.cos(t)], 1)
    outer = []
    for ti in t:
        th = math.degrees(ti)
        d = np.array([math.sin(ti), -math.cos(ti)])
        # outer = hole radius in this direction + thickness
        r_h = 1 / math.sqrt((math.sin(ti) / HOLE[0]) ** 2 + (math.cos(ti) / HOLE[1]) ** 2)
        outer.append([c, c] + d * (r_h + thickness_at(th)) * s)
    stroke(img, hole)
    stroke(img, np.array(outer))
    cv2.imwrite(f"{out}/front.png", img)
    views.append(View(f"{out}/front.png", "front", "Front", dimensions=[
        Dimension(c - HOLE[0] * s, c, c + HOLE[0] * s, c, 17.5, "h", "hole W"),
        Dimension(c, c - HOLE[1] * s, c, c + HOLE[1] * s, 16.5, "v", "hole H"),
    ]))

    # SECTIONS: one per station, half profile above a horizontal axis, side plane.
    k = 60  # sections drawn big: 60 px per mm
    for ang, (w, th) in STATIONS.items():
        img = paper()
        cy = 700
        y_in = cy - 120  # profile floats above the axis; its radius comes from the front view
        x0, x1 = 450 - w / 2 * k, 450 + w / 2 * k
        stroke(img, domed_band(x0, x1, y_in, y_in - th * k))
        cv2.line(img, (60, cy), (840, cy), 120, 1)
        name = f"section_{ang:03d}"
        cv2.imwrite(f"{out}/{name}.png", img)
        # The station angle comes from a section line drawn on the front view, from the centre
        # outward (clockwise from 12 o'clock), not from a typed number.
        a = math.radians(ang)
        line = [c, c, c + 300 * math.sin(a), c - 300 * math.cos(a)]
        views.append(View(f"{out}/{name}.png", "section", f"Section {ang}°", section_plane="side",
                          axis=[60, cy, 840, cy], section_mode="loft", parent=views[0].id, marker=line,
                          dimensions=[
                              Dimension(x0, y_in - th * k - 40, x1, y_in - th * k - 40, w, "h", "width"),
                              Dimension(x1 + 40, y_in, x1 + 40, y_in - th * k, th, "v", "thickness"),
                          ]))
    p = Project(views)
    p.save(f"{out}/tapered.sketchcad.json")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "tapered"))
