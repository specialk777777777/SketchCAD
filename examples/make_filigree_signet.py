"""Depth-map example: the signet ring from make_signet_ring.py with a filigree depth map laid
over the top view of its head. The pattern (a twisted rope around the stone seat with a ring of
beads) is raised 0.4 mm, and the plate between is engraved 0.1 mm deep (offset -0.1). It is
applied to its own step (the head), so the stone seat cut afterwards goes cleanly through it.

Run:  python examples/make_filigree_signet.py examples/filigree
Then: python -m sketchcad build examples/filigree/signet.sketchcad.json -o filigree.stl
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import make_signet_ring as base  # noqa: E402
from sketchcad.model import Project, Relief  # noqa: E402

PX_MM = 40   # depth map pixels per mm


def filigree(path, w_mm=12.0, h_mm=10.0):
    w, h = int(w_mm * PX_MM), int(h_mm * PX_MM)
    img = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    x = (xx - w / 2) / PX_MM
    y = (yy - h / 2) / PX_MM
    r = np.hypot(x / 1.0, y / (h_mm / w_mm))
    t = np.arctan2(y, x)
    # Twisted rope: two strands winding around the seat at about r = 3.8 mm.
    for ph in (0, math.pi):
        rc = 3.8 + 0.35 * np.sin(14 * t + ph)
        img = np.maximum(img, np.clip(1 - np.abs(r - rc) / 0.22, 0, 1) ** 0.5)
    # Beads near the rim.
    for k in range(24):
        a = 2 * math.pi * k / 24
        bx, by = 5.1 * math.cos(a), 5.1 * math.sin(a) * h_mm / w_mm
        d = np.hypot(x - bx, y - by)
        img = np.maximum(img, np.sqrt(np.clip(1 - (d / 0.3) ** 2, 0, 1)))
    cv2.imwrite(path, (img * 255).astype(np.uint8))
    return w, h


def main(out):
    base.main(out)
    proj = Project.load(f"{out}/signet.sketchcad.json")
    top = next(v for v in proj.views if v.name == "Head Top")
    filigree(f"{out}/filigree_depth.png")
    # The head top drawing is about base.S px per mm; centre the map on the ring centre.
    top.reliefs.append(Relief(f"{out}/filigree_depth.png", x=base.C[0], y=base.C[1],
                              scale=base.S / PX_MM, height=0.4, offset=-0.1, resolution=0.03,
                              applied=True, name="Filigree",
                              stage="step"))   # before the seat cut, so the seat stays clean
    proj.save(f"{out}/signet.sketchcad.json")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "filigree"))
