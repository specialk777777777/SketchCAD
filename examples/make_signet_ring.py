"""Step-by-step example: a signet ring built in three steps.

  1. Band  (add):  front view with Ø dimensions + a revolved band section
  2. Head  (add):  front, side and top views of the signet plate, each with the ring centre
                   marked as the origin so the plate sits in the right place
  3. Seat  (cut):  a Ø6 mm, 1 mm deep stone seat cut into the top of the plate

Run:  python examples/make_signet_ring.py examples/signet
Then: python -m sketchcad build examples/signet/signet.sketchcad.json -o signet.stl
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from make_ring_example import ellipse_pts, paper, rect_pts, stroke  # noqa: E402
from sketchcad.model import Dimension, Project, Step, View  # noqa: E402

S = 25          # px per mm (roughly; drawings needn't be to scale)
C = (450, 520)  # ring centre in every image


def P(x_mm, z_mm):
    return C[0] + x_mm * S, C[1] - z_mm * S


def draw(out, name, shapes, dims, kind, step, **kw):
    img = paper()
    for sh in shapes:
        stroke(img, sh)
    cv2.circle(img, C, 4, 150, 1)   # faint centre mark, like a drafter's
    cv2.imwrite(f"{out}/{name}.png", img)
    return View(f"{out}/{name}.png", kind, name.replace("_", " ").title(), dimensions=dims, step=step.id, **kw)


def main(out):
    os.makedirs(out, exist_ok=True)
    band, head, seat = Step("Band", "add"), Step("Head", "add"), Step("Stone seat", "cut")
    views = []

    # 1. Band: Ø dimensions set both width and height of each circle at once.
    views.append(draw(out, "band_front", [ellipse_pts(*C, 10.5 * S, 10.5 * S), ellipse_pts(*C, 8.5 * S, 8.5 * S)],
                      [Dimension(*P(-10.5, 0), *P(10.5, 0), 21.0, "d", "OD"),
                       Dimension(*P(-6, -6), *P(6, 6), 17.0, "d", "ID")], "front", band))
    # Ø17 drawn as a diagonal across the hole: 8.5*sqrt(2) ~ 12 mm each way
    views[-1].dimensions[1] = Dimension(*P(-8.5 * 0.7071, -8.5 * 0.7071), *P(8.5 * 0.7071, 8.5 * 0.7071), 17.0, "d", "ID")
    views.append(draw(out, "band_section", [rect_pts(*P(-1.5, 10.5), *P(1.5, 8.5))],
                      [Dimension(*P(-1.5, 11.5), *P(1.5, 11.5), 3.0, "h", "width"),
                       Dimension(*P(2.5, 10.5), *P(2.5, 0), 10.5, "v", "R outer")],
                      "section", band, section_plane="side", axis=[60, C[1], 840, C[1]], section_mode="revolve"))

    # 2. Head: a 12 x 10 mm oval plate from 9 to 12.5 mm above the centre.
    org = list(C)
    views.append(draw(out, "head_front", [rect_pts(*P(-6, 12.5), *P(6, 9))],
                      [Dimension(*P(-6, 13.5), *P(6, 13.5), 12.0, "h", "plate"),
                       Dimension(*P(7, 12.5), *P(7, 0), 12.5, "v", "top")], "front", head, origin=org))
    views.append(draw(out, "head_side", [rect_pts(*P(-5, 12.5), *P(5, 9))],
                      [Dimension(*P(-5, 13.5), *P(5, 13.5), 10.0, "h", "plate"),
                       Dimension(*P(6, 9), *P(6, 0), 9.0, "v", "base")], "side", head, origin=org))
    views.append(draw(out, "head_top", [ellipse_pts(*C, 6 * S, 5 * S)],
                      [Dimension(*P(-6, -6), *P(6, -6), 12.0, "h", "")], "top", head))

    # 3. Stone seat: Ø6, from 11.5 mm up through the top.
    views.append(draw(out, "seat_top", [ellipse_pts(*C, 3 * S, 3 * S)],
                      [Dimension(*P(-3, 0), *P(3, 0), 6.0, "d", "seat")], "top", seat))
    views.append(draw(out, "seat_front", [rect_pts(*P(-3, 14), *P(3, 11.5))],
                      [Dimension(*P(-3, 15), *P(3, 15), 6.0, "h", ""),
                       Dimension(*P(4, 11.5), *P(4, 0), 11.5, "v", "seat floor")], "front", seat, origin=org))

    p = Project(views, steps=[band, head, seat])
    p.save(f"{out}/signet.sketchcad.json")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "signet"))
