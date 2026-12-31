"""Drawings to model: parts are found, matched and built into a closed, castable solid."""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import fuse_pieces as FP  # noqa: E402
from sketchcad import parts as P, pipeline as L  # noqa: E402
from sketchcad.model import Dimension, Project, View  # noqa: E402

trimesh = pytest.importorskip("trimesh")


def sheet(tmp_path, name, seed=1):
    """One photo with the front, side and top drawing on it, as a project."""
    im, H = FP.drawings(name, seed=seed), 760
    s = np.full((2 * H, 2 * H), 244, np.uint8)
    s[:H, :H], s[H:, :H], s[H:, H:] = im["top"], im["front"], im["side"]
    f = str(tmp_path / "sheet.png")
    cv2.imwrite(f, s)
    views, _ = L.views_from_photos([f])
    p = Project(views)
    p.base = views[0].id
    p.parts.detail = 96
    return p


def solid(b):
    m = trimesh.Trimesh(b.model.verts, b.model.faces, process=False)
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0
    return m


@pytest.mark.parametrize("name,parts", [("bezel ring", 2), ("leaf pendant", 2), ("domed band", 1), ("stud", 2)])
def test_sheet_to_solid(tmp_path, name, parts):
    p = sheet(tmp_path, name)
    assert [v.kind for v in p.views] == ["front", "side", "top"]
    p.parts.size = {"z": 24.0}
    b = L.build(p)
    m = solid(b)
    assert len(b.reading.parts) == parts
    assert b.cast.pieces == 1
    assert abs(np.ptp(m.vertices[:, 2]) - 24) < .02
    assert max(b.model.off.values()) < .06


def test_typed_bore_is_exact(tmp_path):
    p = sheet(tmp_path, "domed band")
    d = L.read_drawing(p.views[0])
    hole = max((r for r in d.regions.values() if r.inside), key=lambda r: r.area)
    ys, xs = np.nonzero(hole.mask)
    cx, cy, R = xs.mean() / d.px, ys.mean() / d.px, np.ptp(xs) / 2 / d.px
    p.views[0].dimensions = [Dimension(cx - R, cy, cx + R, cy, 17.35, "d")]
    b = L.build(p)
    v = solid(b).vertices
    o = next(o for o in b.reading.openings if o.kind == "front")
    r = b.reading.drawings["front"].regions[o.region]
    c = (r.lo + r.hi) / 2       # the hole's own middle: hand drawn, it is a little off the ring's
    assert abs(2 * np.hypot(*(v[:, [0, 2]] - c).T).min() - 17.35) < .12


def test_loop_in_front_does_not_cut_the_disc():
    """Seen from above, the loop's outline pinches the disc's in two: still one whole disc."""
    ds = {k: P.read_drawing(View("", k, cleanup="auto"), k, im) for k, im in FP.drawings("disc pendant", seed=0).items()}
    r = P.read(ds)
    disc = r.parts[0]
    assert len(disc.seen["top"]) == 2 and len(r.parts) == 3
    loop = next(p for p in r.parts if p.name == "Loop")
    assert loop.hi["x"] - loop.lo["x"] < .5 * (disc.hi["x"] - disc.lo["x"])


def test_thin_walls_are_thickened_and_marks_count(tmp_path):
    p = sheet(tmp_path, "bezel ring")
    p.parts.size = {"z": 24.0}
    p.parts.thicken = False
    thin = L.build(p)
    p.parts.thicken = True
    thick = L.build(p)
    assert thick.cast.volume > thin.cast.volume
    assert abs(thick.cast.size[2] - 24) < .02     # typed sizes stay
    r = thin.reading
    o = next(o for o in r.openings if not o.through)
    d = r.drawings[o.kind]
    ys, xs = np.nonzero(d.regions[o.region].mask)
    vid = L.usable_views(p)[o.kind].id
    p.parts.thicken = False
    p.parts.marks = [(vid, xs.mean() / d.px, ys.mean() / d.px, "solid", 0.0)]
    assert L.build(p).cast.volume > thin.cast.volume


def test_settings_are_saved_and_exported(tmp_path):
    p = sheet(tmp_path, "domed band")
    p.parts.size, p.parts.min_wall = {"z": 21.0}, 1.1
    f = str(tmp_path / "p.json")
    p.save(f)
    q = Project.load(f)
    assert q.parts.size == {"z": 21.0} and q.parts.min_wall == 1.1 and q.parts.detail == 96
    b = L.build(q)
    for ext in ("stl", "3mf"):
        out = str(tmp_path / f"m.{ext}")
        L.export(b, out)
        assert os.path.getsize(out) > 1000


def test_command_line(tmp_path, capsys):
    from sketchcad.cli import main
    sheet(tmp_path, "stud")
    out = str(tmp_path / "stud.stl")
    assert main(["cast", str(tmp_path / "sheet.png"), "-o", out, "--height", "12", "--detail", "80"]) == 0
    v = trimesh.load(out).vertices
    assert abs(np.ptp(v[:, 2]) - 12) < .05
    assert "front, side, top" in capsys.readouterr().out


def test_missing_part_lines_are_pointed_out():
    def ask(name, lines):
        ims = FP.drawings(name, seed=0, part_lines=lines)
        return " ".join(P.read({k: P.read_drawing(View("", k, cleanup="auto"), k, im) for k, im in ims.items()}).questions)
    assert "line where they meet" in ask("bezel ring", False)
    assert "line where they meet" not in ask("bezel ring", True) + ask("domed band", True)
