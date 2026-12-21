"""More shapes from drawings: climbing paths, chains, open cuffs, puffed outlines, hollows, joins.

  coil.sketchcad.json    a spring: a closed path (Ø 8 centre line) round 6 times, rising 12 mm
  wave.sketchcad.json    a ring whose band waves up and down: a closed path + a height graph
  chain.sketchcad.json   oval links (a sweep) repeated along a straight guide line, every other one
                         turned 90° so they interlock
  cuff.sketchcad.json    an open cuff: a revolved profile, 300° round
  leaf.sketchcad.json    a leaf pendant: one outline, puffed (soft, flat back)
  cup.sketchcad.json     a band with a bezel cup: the cup step is hollowed (0.6 mm wall, open on
                         top) and its join with the band rounded
  flare.sketchcad.json   a two-rail sweep: a ring drawn as its inside and outside circles (the outside
                         set high, so the band thickens toward the top) and width rails that widen it
                         from 2.5 mm at the bottom to 6 mm at the top
  horn.sketchcad.json    an open two-rail sweep: a round wire fitted between two diverging lines,
                         scaled uniformly, so it swells from under 1 mm to 4 mm

Run:  python examples/make_shapes.py examples/shapes
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from make_ring_example import ellipse_pts, paper, rect_pts, stroke  # noqa: E402
from sketchcad.model import Dimension, Project, Step, View  # noqa: E402

C = 450


def save(out, name, img):
    cv2.imwrite(f"{out}/{name}.png", img)
    return f"{out}/{name}.png"


def circle_path(out, name, d_mm, step=None, **kw):
    img = paper()
    R = 300
    stroke(img, ellipse_pts(C, C, R, R))
    return View(save(out, name, img), "path", name.replace("_", " ").title(), section_plane="front",
                origin=[C, C], step=step.id if step else "",
                dimensions=[Dimension(C - R, C, C + R, C, d_mm, "d", "centre line")], **kw)


def round_profile(out, name, d_mm, parent, step=None):
    img = paper()
    stroke(img, ellipse_pts(C, C, 160, 160))
    return View(save(out, name, img), "section", "Wire", section_plane="side", section_mode="sweep",
                parent=parent.id, step=step.id if step else "",
                dimensions=[Dimension(C - 160, C, C + 160, C, d_mm, "d", "wire")])


def coil(out):
    path = circle_path(out, "coil_path", 8.0, turns=6.0, rise=12.0)
    Project([path, round_profile(out, "coil_wire", 1.2, path)]).save(f"{out}/coil.sketchcad.json")


def wave(out):
    img = paper()
    t = np.linspace(0, 1, 300)
    x, y = 100 + 700 * t, C - 120 * np.sin(2 * np.pi * 3 * t)
    stroke(img, np.stack([x, y], 1), closed=False)
    graph = View(save(out, "wave_graph", img), "path", "Wave (height graph)", use_in_model=False,
                 origin=[100, C], dimensions=[Dimension(x[0], 650, x[-1], 650, 30.0, "h", "any length"),
                                              Dimension(820, C - 120, 820, C + 120, 3.0, "v", "wave")])
    path = circle_path(out, "wave_path", 18.5, height_graph=graph.id)
    img = paper()
    stroke(img, rect_pts(C - 200, C - 150, C + 200, C + 150))
    prof = View(save(out, "wave_profile", img), "section", "Band", section_plane="side", section_mode="sweep",
                parent=path.id, dimensions=[Dimension(C - 200, 260, C + 200, 260, 1.6, "h", "w"),
                                            Dimension(680, C - 150, 680, C + 150, 1.2, "v", "t")])
    Project([graph, path, prof]).save(f"{out}/wave.sketchcad.json")


def chain(out):
    links = Step("Links", repeat="along path", copies=8, alternate=90.0)
    img = paper()
    stroke(img, ellipse_pts(C, C, 330, 190))
    link = View(save(out, "chain_link", img), "path", "Link", section_plane="front", origin=[C, C], step=links.id,
                dimensions=[Dimension(C - 330, C, C + 330, C, 7.0, "h", "link length"),
                            Dimension(C, C - 190, C, C + 190, 4.2, "v", "link width")])
    wire = round_profile(out, "chain_wire", 1.0, link, links)
    img = paper()
    stroke(img, np.array([[80, C], [820, C]], float), closed=False)
    guide = View(save(out, "chain_guide", img), "path", "Chain line", section_plane="front", use_in_model=False,
                 dimensions=[Dimension(80, 600, 820, 600, 5.4 * 7, "h", "7 pitches")])
    links.repeat_path = guide.id
    Project([link, wire, guide], steps=[links]).save(f"{out}/chain.sketchcad.json")


def cuff(out):
    img = paper()
    # profile above a horizontal axis: 8 mm wide, 2 mm thick, 30 mm above the axis (Ø 60 bangle)
    s, cy = 40, 820
    x0, x1 = C - 4 * s, C + 4 * s
    xs = np.linspace(x0, x1, 80)
    tt = (xs - C) / (4 * s)
    top = cy - 30 * 12 - 2 * s * np.sqrt(np.clip(1 - tt ** 2, 0, 1))
    stroke(img, np.vstack([np.stack([xs, top], 1), [[x1, cy - 30 * 12], [x0, cy - 30 * 12]]]))
    cv2.line(img, (60, cy), (840, cy), 150, 1)
    v = View(save(out, "cuff_section", img), "section", "Cuff section", section_plane="side",
             section_mode="revolve", axis=[60, cy, 840, cy], revolve_angle=300.0,
             dimensions=[Dimension(x0, cy - 30 * 12 - 2 * s - 40, x1, cy - 30 * 12 - 2 * s - 40, 8.0, "h", "width"),
                         Dimension(x1 + 40, cy - 30 * 12, x1 + 40, cy, 30.0, "v", "inner radius"),
                         Dimension(x0 - 40, cy - 30 * 12 - 2 * s, x0 - 40, cy - 30 * 12, 2.0, "v", "thickness")])
    Project([v]).save(f"{out}/cuff.sketchcad.json")


def leaf(out):
    img = paper()
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    x = C + 330 * np.cos(t)
    y = C + 150 * np.sin(t) * (1 - 0.25 * np.cos(t))
    stroke(img, np.stack([x, y], 1))
    v = View(save(out, "leaf", img), "front", "Leaf", puff=2.5, puff_profile="soft", puff_side="front",
             dimensions=[Dimension(C - 330, 700, C + 330, 700, 30.0, "h", "length")])
    Project([v]).save(f"{out}/leaf.sketchcad.json")


def cup(out):
    band, head = Step("Band"), Step("Cup", hollow=0.6, hollow_open="top", round_join=0.5)
    # band: front view rings + revolved section, origin at the ring's centre
    img = paper()
    stroke(img, ellipse_pts(C, C, 315, 315))
    stroke(img, ellipse_pts(C, C, 255, 255))
    front = View(save(out, "cup_band_front", img), "front", "Band front", origin=[C, C], step=band.id,
                 dimensions=[Dimension(C - 315, C, C + 315, C, 21.0, "d", "OD"),
                             Dimension(C - 255, C + 40, C + 255, C + 40, 17.0, "d", "ID")])
    img = paper()
    stroke(img, rect_pts(C - 150, C - 315, C + 150, C + 315))
    side = View(save(out, "cup_band_side", img), "side", "Band side", origin=[C, C], step=band.id,
                dimensions=[Dimension(C - 150, 100, C + 150, 100, 3.0, "h", "width")])
    # cup: Ø 7 x 4 mm cylinder whose bottom sits 9.6 mm above the ring's centre (into the band)
    s = 30
    img = paper()
    stroke(img, rect_pts(C - 3.5 * s, C - 13.6 * s, C + 3.5 * s, C - 9.6 * s))
    cfront = View(save(out, "cup_front", img), "front", "Cup front", origin=[C, C], step=head.id,
                  dimensions=[Dimension(C - 3.5 * s, 30, C + 3.5 * s, 30, 7.0, "h", "Ø"),
                              Dimension(C + 3.5 * s + 30, C - 13.6 * s, C + 3.5 * s + 30, C, 13.6, "v", "top")])
    img = paper()
    stroke(img, ellipse_pts(C, C, 3.5 * s, 3.5 * s))
    ctop = View(save(out, "cup_top", img), "top", "Cup top", origin=[C, C], step=head.id,
                dimensions=[Dimension(C - 3.5 * s, C, C + 3.5 * s, C, 7.0, "d", "Ø")])
    Project([front, side, cfront, ctop], steps=[band, head]).save(f"{out}/cup.sketchcad.json")


def flare(out):
    img = paper()
    stroke(img, ellipse_pts(C, C, 255, 255))                # inside, Ø 17 at 30 px/mm
    stroke(img, ellipse_pts(C, C - 24, 315, 315))           # outside Ø 21, 0.8 mm high
    band = View(save(out, "flare_rails", img), "path", "Band rails", section_plane="front", origin=[C, C],
                dimensions=[Dimension(C - 255, C, C + 255, C, 17.0, "d", "inside")])
    # width along the band, left (12 o'clock) to right (back to 12 o'clock): 6 mm, 2.5 at the bottom
    img = paper()
    t = np.linspace(0, 1, 200)
    w = 2.5 + 3.5 * (np.cos(2 * np.pi * t) + 1) / 2
    x, s = 100 + 700 * t, 40
    stroke(img, np.vstack([np.stack([x, C - w / 2 * s], 1), np.stack([x[::-1], (C + w / 2 * s)[::-1]], 1)]))
    width = View(save(out, "flare_width", img), "path", "Band width (rails)", use_in_model=False,
                 dimensions=[Dimension(60, C - 3 * s, 60, C + 3 * s, 6.0, "v", "width at the top"),
                             Dimension(100, 750, 800, 750, 66.0, "h", "any length")])
    band.width_rails = width.id
    img = paper()
    xs = np.linspace(C - 150, C + 150, 60)
    top = C + 100 - 200 * np.sqrt(np.clip(1 - ((xs - C) / 150) ** 2, 0, 1))
    stroke(img, np.vstack([np.stack([xs, top], 1), [[C + 150, C + 100], [C - 150, C + 100]]]))
    prof = View(save(out, "flare_profile", img), "section", "Band profile (D shape)", section_plane="side",
                section_mode="sweep", parent=band.id,
                dimensions=[Dimension(C - 150, C + 160, C + 150, C + 160, 3.0, "h", "w"),
                            Dimension(C + 200, C - 100, C + 200, C + 100, 2.0, "v", "t")])
    Project([band, width, prof]).save(f"{out}/flare.sketchcad.json")


def horn(out):
    img = paper()
    x = np.linspace(100, 800, 200)
    stroke(img, np.stack([x, np.full_like(x, C)], 1), closed=False)
    stroke(img, np.stack([x, C + 15 + 55 * ((x - 100) / 700) ** 1.5], 1), closed=False)
    rails = View(save(out, "horn_rails", img), "path", "Horn rails", section_plane="front",
                 dimensions=[Dimension(100, 300, 800, 300, 40.0, "h", "length")])
    wire = round_profile(out, "horn_wire", 1.0, rails)
    rails.rail_fit = "uniform"
    Project([rails, wire]).save(f"{out}/horn.sketchcad.json")


def main(out):
    os.makedirs(out, exist_ok=True)
    for f in (coil, wave, chain, cuff, leaf, cup, flare, horn):
        f(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "shapes"))
