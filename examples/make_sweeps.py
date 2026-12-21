"""Sweep examples: a profile drawing carried along a path drawing.

  twisted.sketchcad.json  a ring of square wire, twisted two full turns: closed path (the wire's
                          centre line, Ø 19 mm) + a 1.8 mm square profile with rounded corners
  bypass.sketchcad.json   an open S-shaped wire that tapers to 40 %: open path + round profile
  beaded.sketchcad.json   a round-wire ring (sweep) with 20 beads repeated along the same path,
                          each sitting on the outside of the wire (step 2: repeat along path)
  shank.sketchcad.json    a ring whose shank is wide on top and slim underneath: closed path on
                          the finger hole + two profiles placed with section lines (0 % and 50 %)

Run:  python examples/make_sweeps.py examples/sweeps
Then: python -m sketchcad build examples/sweeps/twisted.sketchcad.json -o twisted.3mf
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from make_ring_example import ellipse_pts, paper, rect_pts, stroke  # noqa: E402
from sketchcad.model import Dimension, Project, Step, View  # noqa: E402


def rounded_rect(cx, cy, w, h, r, n=24):
    pts = []
    for (x, y, a0) in ((cx + w / 2 - r, cy - h / 2 + r, -90), (cx + w / 2 - r, cy + h / 2 - r, 0),
                       (cx - w / 2 + r, cy + h / 2 - r, 90), (cx - w / 2 + r, cy - h / 2 + r, 180)):
        t = np.radians(np.linspace(a0, a0 + 90, n))
        pts.append(np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1))
    return np.vstack(pts)


def save(out, name, img):
    cv2.imwrite(f"{out}/{name}.png", img)
    return f"{out}/{name}.png"


def twisted(out):
    img = paper()
    c, R = 450, 300
    stroke(img, ellipse_pts(c, c, R, R))
    path = View(save(out, "twist_path", img), "path", "Wire path", section_plane="front", twist=720.0,
                dimensions=[Dimension(c - R, c, c + R, c, 19.0, "d", "centre line")], origin=[c, c])
    img = paper()
    stroke(img, rounded_rect(450, 450, 360, 360, 50))
    prof = View(save(out, "twist_profile", img), "section", "Square wire", section_plane="side",
                section_mode="sweep", parent=path.id, origin=[450, 450], dimensions=[
                    Dimension(270, 220, 630, 220, 1.8, "h", "w"), Dimension(680, 270, 680, 630, 1.8, "v", "h")])
    Project([path, prof]).save(f"{out}/twisted.sketchcad.json")


def bypass(out):
    img = paper()
    t = np.linspace(0, 1, 200)
    x = 120 + 660 * t
    y = 450 + 220 * np.sin(2 * np.pi * t) * (1 - 0.3 * t)
    stroke(img, np.stack([x, y], 1), closed=False)
    path = View(save(out, "bypass_path", img), "path", "S wire", section_plane="front", taper=40.0,
                dimensions=[Dimension(x[0], 800, x[-1], 800, 30.0, "h", "length")])
    img = paper()
    stroke(img, ellipse_pts(450, 450, 200, 200))
    prof = View(save(out, "bypass_profile", img), "section", "Round wire", section_plane="side",
                section_mode="sweep", parent=path.id, dimensions=[Dimension(250, 450, 650, 450, 2.0, "d", "wire")])
    Project([path, prof]).save(f"{out}/bypass.sketchcad.json")


def shank(out):
    img = paper()
    c, R = 450, 280
    stroke(img, ellipse_pts(c, c, R, R))
    path = View(save(out, "shank_path", img), "path", "Finger hole", section_plane="front", origin=[c, c],
                dimensions=[Dimension(c - R, c, c + R, c, 17.3, "d", "size 7")])
    # top profile: 6 mm wide, 2.4 thick, domed; sits on the finger hole (origin = bottom middle)
    profs = []
    for name, w, h, st_xy in (("Top", 6.0, 2.4, (c, c - R)), ("Bottom", 2.6, 1.5, (c, c + R))):
        img = paper()
        s = 60
        x0, x1, yb = 450 - w / 2 * s, 450 + w / 2 * s, 600
        xs = np.linspace(x0, x1, 80)
        tt = (xs - 450) / (w / 2 * s)
        top = yb - h * s * (0.55 + 0.45 * np.sqrt(np.clip(1 - tt ** 2, 0, 1)))
        stroke(img, np.vstack([np.stack([xs, top], 1), [[x1, yb], [x0, yb]]]))
        v = View(save(out, f"shank_{name.lower()}", img), "section", f"{name} profile", section_plane="side",
                 section_mode="sweep", parent=path.id, origin=[450, yb],
                 marker=[st_xy[0], st_xy[1] - 40, st_xy[0], st_xy[1] + 40],
                 dimensions=[Dimension(x0, 700, x1, 700, w, "h", "width"),
                             Dimension(x1 + 50, top.min(), x1 + 50, yb, h, "v", "thickness")])
        profs.append(v)
    Project([path, *profs]).save(f"{out}/shank.sketchcad.json")


def beaded(out):
    band, beads = Step("Wire band"), Step("Beads", repeat="along path", copies=20)
    img = paper()
    c, R = 450, 300
    stroke(img, ellipse_pts(c, c, R, R))
    path = View(save(out, "beaded_path", img), "path", "Band centre line", section_plane="front", origin=[c, c],
                step=band.id, dimensions=[Dimension(c - R, c, c + R, c, 18.5, "d", "centre line")])
    beads.repeat_path = path.id
    img = paper()
    stroke(img, ellipse_pts(450, 450, 150, 150))
    prof = View(save(out, "beaded_wire", img), "section", "Wire", section_plane="side", section_mode="sweep",
                parent=path.id, step=band.id, dimensions=[Dimension(300, 450, 600, 450, 1.5, "d", "wire")])
    # A bead: a circle spun about its upright diameter (a ball), its origin 0.9 mm below its centre
    # so it sits on the outside of the wire once it's carried along the band's centre line.
    img = paper()
    stroke(img, ellipse_pts(450, 450, 200, 200))
    cv2.line(img, (450, 150), (450, 750), 150, 1)
    bead = View(save(out, "beaded_bead", img), "section", "Bead", section_plane="front", section_mode="revolve",
                axis=[450, 150, 450, 750], origin=[450, 450 + 0.9 * 200 / 1.0], step=beads.id,
                dimensions=[Dimension(250, 450, 650, 450, 2.0, "d", "bead")])
    Project([path, prof, bead], steps=[band, beads]).save(f"{out}/beaded.sketchcad.json")


def main(out):
    os.makedirs(out, exist_ok=True)
    twisted(out)
    beaded(out)
    bypass(out)
    shank(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "sweeps"))
