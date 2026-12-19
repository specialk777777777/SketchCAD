"""Wrapped depth-map example: the comfort-fit band from make_ring_example.py with depth maps
wrapped around it instead of projected flat.

* wrapped_band: a vine scroll repeated 10 times all the way around the outside (raised 0.3 mm),
  and an inscription engraved 0.12 mm deep on the inside of the band.
* openwork_band: the vine swinging out to the edges, with the background between it cut right
  through the band (pierce), leaving a solid rim along both edges.

Both maps sit on the side view, where the band is seen edge-on: across the picture is along the
ring's axis, up the picture is unrolled into the distance around the band.

Run:  python examples/make_wrapped_band.py examples/wrapped
Then: python -m sketchcad build examples/wrapped/wrapped_band.sketchcad.json -o band.stl
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import make_ring_example as base  # noqa: E402
from sketchcad.model import Project, Relief  # noqa: E402

PX_MM = 60          # depth-map pixels per mm along the band's axis
BAND_W = 4.0        # mm
REPEATS = 10
# The side drawing is not to scale (drawn too wide): about 39 px per mm across, 30.15 up.
SIDE_PX_MM = (39.0, 30.15)
SQUASH = SIDE_PX_MM[1] / SIDE_PX_MM[0]   # so a map drawn true to size lands true to size


def to_drawing_aspect(img):
    h, w = img.shape[:2]
    return cv2.resize(img, (w, max(1, round(h * SQUASH))), interpolation=cv2.INTER_AREA)


def vine_tile(path, rim=0.0, background=0.0, period=2 * math.pi * 10.5 / REPEATS, curls=True,
              swing=0.75):
    """One repeat of a vine scroll: a wave running around the band with a curl and a leaf in
    each half-wave. Image across = along the axis (band width), image down = around."""
    w, h = int(BAND_W * PX_MM), int(period * PX_MM)
    yy, xx = np.mgrid[0:h, 0:w]
    x = (xx + 0.5) / PX_MM - BAND_W / 2      # mm across the band
    y = (yy + 0.5) / PX_MM                    # mm around
    t = 2 * math.pi * y / period
    img = np.full((h, w), background, np.float32)
    edge = np.abs(x) > BAND_W / 2 - 0.35
    img[edge] = rim
    def tube(dist, r):
        return np.sqrt(np.clip(1 - (dist / r) ** 2, 0, 1))
    stem = swing * np.sin(t)
    img = np.maximum(img, tube(np.abs(x - stem) * np.cos(np.arctan(swing * 2 * math.pi / period * np.cos(t))), 0.16))
    for k, sgn in ((0.25, 1), (0.75, -1)):
        cx, cy = -sgn * 0.55, k * period
        if not curls:   # openwork: a curl would come loose, nothing joins it to the stem
            cx = 1e3
        d = np.hypot(x - cx, y - cy)
        ang = np.arctan2(y - cy, x - cx)
        spiral = 0.42 * (1 - ((ang * sgn) % (2 * math.pi)) / (2 * math.pi) * 0.6)
        img = np.maximum(img, tube(np.abs(d - spiral), 0.09) * (d < 0.5))
        lx, ly = sgn * 0.7, (k + 0.18) * period
        u, v = (x - lx) / 0.45, (y - ly) / 0.22
        img = np.maximum(img, np.sqrt(np.clip(1 - u ** 2 - v ** 2, 0, 1)) * 0.9)
    img[edge] = np.maximum(img[edge], rim)
    cv2.imwrite(path, to_drawing_aspect((np.clip(img, 0, 1) * 255).astype(np.uint8)))
    return w, h


def inscription(path, text="SKETCHCAD  *  MMXXVI"):
    """White plate, black letters, written to run around the band (so turned a quarter)."""
    h_px = 120
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_TRIPLEX, 2.0, 4)
    img = np.full((h_px, tw + 60), 255, np.uint8)
    cv2.putText(img, text, (30, (h_px + th) // 2), cv2.FONT_HERSHEY_TRIPLEX, 2.0, 0, 4, cv2.LINE_AA)
    cv2.imwrite(path, to_drawing_aspect(np.ascontiguousarray(np.rot90(img, -1))))
    return img.shape[::-1]


def main(out):
    os.makedirs(out, exist_ok=True)
    base.main(out)
    src = f"{out}/ring.sketchcad.json"
    side_scale = SIDE_PX_MM[0] / PX_MM          # drawing px per depth px, right across the band

    # Outside vine, raised, 10 repeats; inside inscription, engraved.
    vine_tile(f"{out}/vine.png")
    inscription(f"{out}/inscription.png")
    p = Project.load(src)
    side = next(v for v in p.views if v.kind == "side")
    side.reliefs.append(Relief(f"{out}/vine.png", x=450, y=450, scale=side_scale, height=0.3, offset=0.0,
                               resolution=0.03, blur=1.5, mapping="wrap", repeat=REPEATS, applied=True,
                               name="Vine"))
    side.reliefs.append(Relief(f"{out}/inscription.png", x=450, y=450, scale=SIDE_PX_MM[0] / 50,
                               height=0.12, offset=-0.12, resolution=0.025, mapping="wrap", from_back=True,
                               applied=True, name="Inscription"))
    p.save(f"{out}/wrapped_band.sketchcad.json")

    # Openwork: rims (0.2) stay at the surface, the vine rises 0.3 mm, the background (0) is cut through.
    vine_tile(f"{out}/vine_openwork.png", rim=0.2, background=0.0, curls=False, swing=1.6)
    p = Project.load(src)
    side = next(v for v in p.views if v.kind == "side")
    side.reliefs.append(Relief(f"{out}/vine_openwork.png", x=450, y=450, scale=side_scale, height=0.375,
                               offset=-0.075, resolution=0.03, blur=1.5, mapping="wrap", repeat=REPEATS, pierce=0.08,
                               applied=True, name="Openwork vine"))
    p.save(f"{out}/openwork_band.sketchcad.json")
    os.remove(src)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "wrapped"))
