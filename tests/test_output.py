"""Stones, lettering, match check, drawing sheets, shared 3D views, big prints, STEP with relief."""
import json
import os
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile

import cadquery as cq
import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sketchcad.geometry import bbox, build_report, export, mesh, mesh_tolerance  # noqa: E402
from sketchcad.model import (Dimension, PrintSettings, Project, Step, Stone, STONE_CUTS, View)  # noqa: E402
from sketchcad.printprep import export_print, print_mesh  # noqa: E402
from sketchcad import bigprint, matchcheck, relief, share, sheet, stones  # noqa: E402

I4 = np.eye(4)


def _band(r=10.5, inner=8.5, w=5.0):
    return cq.Workplane("XZ").circle(r).circle(inner).extrude(w / 2, both=True).val()


def _drawing(tmp, name, draw, size=(500, 500)):
    img = np.full(size, 255, np.uint8)
    draw(img)
    p = str(tmp / f"{name}.png")
    cv2.imwrite(p, img)
    return p


def _block(tmp, w=20.0, h=20.0, d=10.0):
    """Front 300 x 300 px = w x h mm, side 150 px = d mm."""
    f = _drawing(tmp, "front", lambda i: cv2.rectangle(i, (100, 100), (400, 400), 0, 3))
    s = _drawing(tmp, "side", lambda i: cv2.rectangle(i, (175, 100), (325, 400), 0, 3))
    return Project(views=[
        View(f, "front", "Front", [Dimension(100, 250, 400, 250, w, "h"), Dimension(250, 100, 250, 400, h, "v")]),
        View(s, "side", "Side", [Dimension(175, 250, 325, 250, d, "h"), Dimension(250, 100, 250, 400, h, "v")])])


# ---- stones
@pytest.mark.parametrize("cut", STONE_CUTS)
def test_gem_is_closed_and_the_right_size(cut):
    s = Stone(cut=cut, length=6, width=4)
    v, f = stones.gem_mesh(s)
    m = relief.to_manifold(v, f)
    assert m.volume() > 0                                     # closed, faces outward
    assert np.ptp(v[:, 0]) == pytest.approx(6, abs=0.03)
    assert np.ptp(v[:, 1]) == pytest.approx(6 if cut == "princess" or cut == "round" else 4, abs=0.03)


def test_carats_match_the_trade_tables():
    assert stones.carats(Stone(length=6.5)) == pytest.approx(1.0, rel=0.08)     # a 6.5 mm brilliant is 1 ct
    assert stones.carats(Stone(length=3.0)) == pytest.approx(0.10, rel=0.12)


@pytest.mark.parametrize("cut", STONE_CUTS)
@pytest.mark.parametrize("setting", ["prong", "bezel"])
def test_settings_join_the_band_and_leave_room(cut, setting):
    band, warn = _band(), []
    s = Stone(cut=cut, length=5, width=4, setting=setting)
    out, cutters, metal, st = stones.apply_stone(band, s, [I4], "s", warn)
    assert out.isValid() and len(out.Solids()) == 1 and not warn
    # the stone itself fits: no metal inside it (its clearance is outside the gem)
    body = relief.shape_to_manifold(out, 0.01)
    gem = relief.to_manifold(st[0].verts, st[0].faces)
    assert (body ^ gem).volume() < 0.01 * gem.volume()
    assert st[0].verts[:, 2].max() > 10.5


def test_flush_stones_repeat_round_the_band():
    band, warn = _band(), []
    from sketchcad.geometry import step_transforms
    step = Step(repeat="around Y", copies=8, stone=Stone(length=1.5, setting="flush"))
    out, _, metal, st = stones.apply_stone(band, step.stone, step_transforms(Project(), step), "s", warn)
    assert out.isValid() and len(st) == 8 and not metal and not warn
    assert out.Volume() < band.Volume()
    r = [np.hypot(p.verts[:, 0], p.verts[:, 2]).max() for p in st]
    assert max(r) < 10.55 and np.ptp(r) < 1e-6                # sunk level with the metal, all alike


def test_stone_warnings():
    warn = []
    stones.apply_stone(_band(), Stone(length=5, setting="flush"), [I4], "deep", warn)
    assert any("shows on the inside" in w for w in warn)
    warn = []
    stones.apply_stone(_band(w=2), Stone(length=3, setting="beads"), [I4], "wide", warn)
    assert any("past the edge" in w for w in warn)


def test_stone_step_builds_and_survives_save(tmp_path):
    pr = _block(tmp_path)
    pr.steps.append(Step("Stone", stone=Stone(length=4, setting="bezel", gem="ruby")))
    p = str(tmp_path / "a.sketchcad.json")
    pr.save(p)
    pr = Project.load(p)
    assert pr.steps[1].stone == Stone(length=4, setting="bezel", gem="ruby")
    res = build_report(pr)
    assert len(res.stones) == 1 and res.shape.isValid() and len(res.shape.Solids()) == 1
    assert bbox(res.shape)[2] > 20.5                          # the bezel stands on the top face
    json.loads(json.dumps(pr.snapshot()))


# ---- match check
def test_match_check_finds_a_disagreement(tmp_path):
    pr = _block(tmp_path)
    ms = matchcheck.match_views(pr, build_report(pr).steps)
    assert len(ms) == 2 and all(m.ok for m in ms), [m.text() for m in ms]
    _drawing(tmp_path, "top", lambda i: cv2.rectangle(i, (100, 175), (400, 325), 0, 3))
    # A top view that is too narrow trims the front view on both sides, which the check reports.
    pr = _block(tmp_path)
    pr.views.append(View(str(tmp_path / "top.png"), "top", "Top", [Dimension(100, 250, 400, 250, 14, "h")]))
    ms = {m.name: m for m in matchcheck.match_views(pr, build_report(pr).steps)}
    assert not ms["Front"].ok and ms["Front"].missing == pytest.approx(3.0, abs=0.15)
    assert ms["Top"].ok and ms["Front"].image.shape[2] == 3


# ---- any size
@pytest.mark.parametrize("k", [0.05, 100.0])
def test_models_of_any_size(tmp_path, k):
    pr = _block(tmp_path, 20 * k, 20 * k, 10 * k)
    res = build_report(pr)
    assert bbox(res.shape) == pytest.approx((20 * k, 10 * k, 20 * k), rel=0.01)
    pe = export(res.shape, str(tmp_path / "x.3mf"), 0.01)
    assert pe.size == pytest.approx((20 * k, 10 * k, 20 * k), rel=0.01) and not pe.notes
    sheet.export_sheet(res.shape, str(tmp_path / "x.svg"), "x")


def test_accuracy_follows_size():
    assert mesh_tolerance(cq.Workplane().box(20, 20, 20).val(), 0.01) == 0.01
    assert mesh_tolerance(cq.Workplane().box(2000, 20, 20).val(), 0.01) == pytest.approx(0.1, rel=0.01)


def test_big_parts_are_cut_to_fit_with_pegs(tmp_path):
    pm = print_mesh(cq.Workplane().box(400, 90, 300).val(), None, 0.1)
    ps = PrintSettings(bed=[210, 210, 200], peg=6)
    p = str(tmp_path / "big.3mf")
    pe = export_print(None, None, p, ps, pm=pm)
    assert pe.pieces == 5                                     # 2 x 1 x 2 blocks and the pegs
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    root = ET.fromstring(zipfile.ZipFile(p).read("3D/3dmodel.model"))
    objs = root.findall(".//m:object", ns)
    assert len(objs) == 5 == len(root.findall(".//m:item", ns))
    vol, boxes = 0.0, []
    for o in objs:
        v = np.array([[float(q.get(k)) for k in "xyz"] for q in o.iterfind(".//m:vertex", ns)])
        f = np.array([[int(q.get(k)) for k in ("v1", "v2", "v3")] for q in o.iterfind(".//m:triangle", ns)])
        assert (np.ptp(v, 0) <= [210.01, 210.01, 200.01]).all() and v[:, 2].min() == pytest.approx(0, abs=1e-3)
        boxes.append((v.min(0), v.max(0)))
        if o.get("name").endswith("pegs"):
            assert len(relief.to_manifold(v, f).decompose()) >= 8
        else:
            vol += relief.to_manifold(v, f).volume()
    # nothing lost but the peg holes
    assert 0.98 * 400 * 90 * 300 < vol < 400 * 90 * 300
    for i, (a0, a1) in enumerate(boxes):
        for b0, b1 in boxes[i + 1:]:
            assert (a1[:2] <= b0[:2]).any() or (b1[:2] <= a0[:2]).any()   # no overlap on the plate


def test_peg_holes_line_up_across_a_cut():
    for ax, ext in ((0, (300, 60, 40)), (1, (60, 300, 40)), (2, (60, 40, 300))):
        pm = print_mesh(cq.Workplane().box(*ext).val(), None, 0.1)
        bed = [0, 0, 0]
        bed[ax] = 200
        parts, notes = bigprint.split_for_bed(pm.v, pm.f, bed, 6)
        a, b = [relief.to_manifold(v, f) for n, v, f in parts if n != "pegs"]
        assert (a ^ b).volume() == pytest.approx(0, abs=1e-6)
        d = np.zeros(3)
        d[ax] = 1.0
        whole = a + b                                         # the cut faces are open at the holes, on both sides
        gap = relief.to_manifold(pm.v, pm.f) - whole
        holes = gap.decompose()
        assert len(holes) >= 2
        for h in holes:
            bb = np.array(h.bounding_box())
            mid = (bb[:3] + bb[3:]) / 2
            assert mid[ax] == pytest.approx(0, abs=1e-3)      # each hole is centred on the cut
            assert bb[3 + ax] - bb[ax] == pytest.approx(18, abs=0.1)


def test_sprue_is_one_piece_with_the_part(tmp_path):
    pm = print_mesh(_band(), None, 0.01)
    v, f = bigprint.add_sprue(*_placed(pm), 2.5, 12)
    m = relief.to_manifold(v, f)
    assert len(m.decompose()) == 1
    assert np.ptp(v[:, 2]) == pytest.approx(21 + 12, abs=0.05)


def _placed(pm):
    from sketchcad.printprep import placed
    return placed(pm, PrintSettings())[0], pm.f


# ---- sheets and shared views
def test_sheet_sizes_scale_and_files(tmp_path):
    shape = cq.Workplane().box(40, 20, 30).faces("<Y").workplane().hole(10).val()
    pg, k = sheet.make_sheet(shape, "Bracket", "A4")
    texts = {it[3] for it in pg.items if it[0] == "t"}
    assert {"40", "20", "30", "Ø10"} <= texts and k in sheet.SCALES
    pts = np.concatenate([it[1] for it in pg.items if it[0] == "l"])
    assert pts.min() >= 0 and pts[:, 0].max() <= 297 and pts[:, 1].max() <= 210
    front = sheet.project(shape, "front")
    lo, hi = front.bounds()
    assert hi - lo == pytest.approx([40, 30], abs=1e-3) and front.circles[0][2] == pytest.approx(5)
    assert sheet.project(shape, "top").hidden                 # the hole is dashed from above
    for ext in ("pdf", "svg", "dxf"):
        sheet.export_sheet(shape, str(tmp_path / f"s.{ext}"), "Bracket (a\\b)")
    assert (tmp_path / "s.pdf").read_bytes().startswith(b"%PDF-1.4")
    ET.parse(tmp_path / "s.svg")
    import ezdxf
    d = ezdxf.readfile(tmp_path / "s.dxf")
    assert {e.dxf.layer for e in d.modelspace()} == {"VISIBLE", "HIDDEN"}


def test_shared_views(tmp_path):
    band, warn = _band(), []
    shape, _, _, st = stones.apply_stone(band, Stone(length=4), [I4], "s", warn)
    v, f = mesh(shape, 0.05)
    for ext in ("glb", "usdz", "html"):
        share.export_view(str(tmp_path / f"m.{ext}"), v, f, st, "Ring </script><b>", "21 mm")
    raw = (tmp_path / "m.glb").read_bytes()
    magic, ver, total = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and ver == 2 and total == len(raw)
    n = struct.unpack("<I", raw[12:16])[0]
    js = json.loads(raw[20:20 + n])
    assert len(js["meshes"]) == 2
    a = js["accessors"][0]
    assert np.subtract(a["max"], a["min"]) * 1000 == pytest.approx(np.ptp(v, 0)[[0, 2, 1]], abs=1e-3)   # metres, Y up
    with zipfile.ZipFile(tmp_path / "m.usdz") as z:
        i = z.infolist()[0]
        assert i.compress_type == zipfile.ZIP_STORED
        raw = (tmp_path / "m.usdz").read_bytes()
        nl, xl = struct.unpack("<HH", raw[i.header_offset + 26:i.header_offset + 30])
        assert (i.header_offset + 30 + nl + xl) % 64 == 0
    page = (tmp_path / "m.html").read_text()
    assert "<b>" not in page and "http" not in page.replace("http-equiv", "")


# ---- depth maps
def test_step_can_carry_depth_maps(tmp_path):
    pr = _block(tmp_path)
    dm = np.zeros((60, 60), np.uint8)
    cv2.circle(dm, (30, 30), 20, 255, -1)
    cv2.imwrite(str(tmp_path / "d.png"), dm)
    from sketchcad.model import Relief
    pr.views[0].reliefs.append(Relief(str(tmp_path / "d.png"), x=250, y=250, scale=3, height=1.0, resolution=0.2, applied=True))
    res = build_report(pr)
    p = str(tmp_path / "r.step")
    n, tol = export(res.shape, p, relief_mesh=res.relief_mesh, step_relief=True)
    back = cq.importers.importStep(p).val()
    assert back.isValid() and len(back.Solids()) == 1 and n <= 20000
    assert back.Volume() == pytest.approx(relief.mesh_volume(*res.relief_mesh), rel=2e-3)
    assert back.Volume() > res.shape.Volume() + 45      # a 4 mm radius disc, 1 mm high


def test_lettering_round_a_band_and_cut_through(tmp_path):
    pr = _block(tmp_path)
    mask = np.zeros((120, 200), np.uint8)
    cv2.putText(mask, "I", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 16)
    png = relief.stamp_png(mask, str(tmp_path / "t.png"))
    assert relief.stamp_png(mask, str(tmp_path / "t.png")) != png        # never overwrites
    base = build_report(pr).shape.Volume()
    vols = {}
    for style in relief.LETTERING_STYLES:
        pr.views[0].reliefs = [relief.lettering(png, "I", 80, 8.0, 0.5, style, 20 / 300, (250, 250))]
        vols[style] = relief.mesh_volume(*build_report(pr).relief_mesh) - base
    assert vols["raised"] > 1 and vols["engraved"] < -1
    assert vols["cut through"] == pytest.approx(20 * vols["engraved"], rel=0.15)     # 10 mm deep instead of 0.5
    r = relief.lettering(png, "I", 80, 8.0, 0.5, "engraved", 0.1, (0, 0), "Y", True, True)
    assert (r.mapping, r.wrap_axis, r.rotation, r.from_back) == ("wrap", "Y", 90.0, True)


def test_hairline_cracks_are_closed_and_real_holes_are_not():
    from sketchcad.relief import ReliefError, to_manifold
    n = 120                                   # a finely divided cube, so one triangle is a tiny opening
    import manifold3d as m3
    m = m3.Manifold.cube([10, 10, 10]).refine_to_length(10 / n).to_mesh()
    v, f = np.asarray(m.vert_properties, float)[:, :3], np.asarray(m.tri_verts, np.int64)
    assert to_manifold(v, np.delete(f, 100, 0)).volume() == pytest.approx(1000, rel=1e-4)
    with pytest.raises(ReliefError):
        to_manifold(v, f[v[f][:, :, 2].min(1) < 10 - 1e-6])      # no lid


@pytest.mark.parametrize("size", [2.0, 3.0, 4.0])
def test_bezel_on_the_example_ring_prints_closed(tmp_path, size):
    import subprocess
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.check_call([sys.executable, os.path.join(here, "examples", "make_ring_example.py"), str(tmp_path)])
    p = Project.load(str(tmp_path / "ring.sketchcad.json"))
    p.steps.append(Step("Stone", stone=Stone(setting="bezel", length=size)))
    res = build_report(p)
    from sketchcad.printprep import print_mesh
    assert print_mesh(res.shape, None, 0.01).closed
