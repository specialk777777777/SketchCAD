"""Print output (3MF, clean meshes, thin walls), sweeps and repeated steps."""
import math
import os
import sys
import zipfile
import xml.etree.ElementTree as ET

import cadquery as cq
import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples"))

from sketchcad.geometry import bbox, build_report, step_transforms  # noqa: E402
from sketchcad.model import PrintSettings, Project, Step  # noqa: E402
from sketchcad.printprep import export_print, print_mesh, thin_walls  # noqa: E402
from sketchcad.sweep import trace_centerline  # noqa: E402


def _box_with_fin(t):
    return cq.Workplane().box(10, 10, 3).union(cq.Workplane().box(t, 8, 6).translate((0, 0, 4.5))).val()


def test_print_mesh_is_closed_and_3mf_is_valid(tmp_path):
    shape = _box_with_fin(1.0)
    pm = print_mesh(shape, None, 0.01)
    assert pm.closed and pm.pieces == 1
    assert pm.volume == pytest.approx(10 * 10 * 3 + 1.0 * 8 * 6, rel=1e-4)
    p = str(tmp_path / "part.3mf")
    pe = export_print(shape, None, p, PrintSettings(orient="upside down", shrink_pct=2.0), pm=pm)
    with zipfile.ZipFile(p) as z:
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"} <= set(z.namelist())
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    assert root.get("unit") == "millimeter"
    vs = np.array([[float(v.get(k)) for k in "xyz"] for v in root.iterfind(".//m:vertex", ns)])
    tris = root.findall(".//m:triangle", ns)
    assert len(tris) == len(pm.f)
    assert vs[:, 2].min() == pytest.approx(0.0, abs=1e-4)          # on the plate
    assert np.ptp(vs[:, 2]) == pytest.approx(9.0 * 1.02, abs=1e-3)  # upside down, scaled 2 %
    assert pe.scale == pytest.approx(1.02)


def test_thin_walls_found_and_measured():
    for t, expect in ((0.35, True), (0.5, True), (0.9, False)):
        rep = thin_walls(print_mesh(_box_with_fin(t), None, 0.01), 0.6)
        assert (rep.areas > 0) == expect, t
        if expect:
            assert rep.thinnest == pytest.approx(t, abs=0.05)
            pts = np.array([[t / 2, 0, 6.0], [5.0, 0, 0.0]])   # on the fin / on the base's side
            nrm = np.array([[1.0, 0, 0], [1.0, 0, 0]])
            assert rep.sample(pts, nrm).tolist() == [True, False]


def test_auto_orientation_puts_a_flat_face_down(tmp_path):
    shape = cq.Workplane().box(2, 2, 10).val()           # a post: largest flat face is a side
    pe = export_print(shape, None, str(tmp_path / "a.stl"), PrintSettings(orient="auto (largest flat side down)"))
    assert min(pe.size) == pytest.approx(2.0, abs=1e-3) and pe.size[2] == pytest.approx(2.0, abs=1e-3)


def test_trace_centerline_open_and_closed():
    img = np.zeros((400, 400), np.uint8)
    cv2.circle(img, (200, 200), 150, 255, 5)
    pts, closed = trace_centerline(img)
    r = np.linalg.norm(pts - 200, axis=1)
    assert closed and r.mean() == pytest.approx(150, abs=1.5)
    img = np.zeros((400, 400), np.uint8)
    cv2.line(img, (40, 300), (360, 100), 255, 6)
    cv2.line(img, (200, 200), (205, 215), 255, 4)        # a little spur
    pts, closed = trace_centerline(img)
    assert not closed
    ends = sorted([tuple(np.round(pts[0])), tuple(np.round(pts[-1]))])
    assert np.allclose(ends[0], (40, 300), atol=6) and np.allclose(ends[1], (360, 100), atol=6)


@pytest.fixture(scope="module")
def sweeps(tmp_path_factory):
    import make_sweeps
    d = tmp_path_factory.mktemp("sweeps")
    make_sweeps.main(str(d))
    return str(d)


def test_twisted_closed_sweep(sweeps):
    res = build_report(Project.load(os.path.join(sweeps, "twisted.sketchcad.json")))
    x, y, z = bbox(res.shape)
    # 19 mm centre line + a 1.8 mm square wire, twisted: its diagonal shows at the outside
    assert 20.6 < x < 21.7 and 20.6 < z < 21.7 and 1.8 < y < 2.6
    assert res.shape.isValid()


def test_open_sweep_tapers(sweeps):
    res = build_report(Project.load(os.path.join(sweeps, "bypass.sketchcad.json")))
    x, y, z = bbox(res.shape)
    assert x == pytest.approx(31.0, abs=0.4)        # 30 mm path + the 2 mm wire at its thick end
    assert y == pytest.approx(2.0, abs=0.05)


def test_sweep_blends_profiles_and_repeat_along_path(sweeps):
    res = build_report(Project.load(os.path.join(sweeps, "shank.sketchcad.json")))
    x, y, z = bbox(res.shape)
    assert z == pytest.approx(17.3 + 2.4 + 1.5, abs=0.15)    # thick top, thin bottom
    assert y == pytest.approx(6.0, abs=0.1)
    res = build_report(Project.load(os.path.join(sweeps, "beaded.sketchcad.json")))
    x, y, z = bbox(res.shape)
    assert x == pytest.approx(18.5 + 2 * (0.9 + 1.0), abs=0.15)
    assert len(res.shape.Solids()) == 1


def test_step_transforms_around_axis():
    p = Project()
    st = Step(repeat="around Z", copies=4, span=360.0, offset=[5.0, 0.0, 0.0])
    tfs = step_transforms(p, st)
    pts = [tuple(np.round((M @ [0, 0, 0, 1])[:3], 6)) for M in tfs]
    assert sorted(pts) == sorted([(5, 0, 0), (0, 5, 0), (-5, 0, 0), (0, -5, 0)])
    st = Step(repeat="around Y", copies=3, span=90.0, rotate=[0, 0, 90])
    angs = [math.degrees(math.atan2(M[0, 2], M[2, 2])) for M in step_transforms(p, st)]
    assert np.allclose(sorted(angs), [-45, 0, 45])
