"""Round-2 shapes: climbing paths, height graphs, puffs, mirrors/rows, partial revolves, hollows, joins."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))
from sketchcad.geometry import bbox, build_report, step_transforms  # noqa: E402
from sketchcad.model import Project, Step  # noqa: E402


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    import make_shapes
    d = tmp_path_factory.mktemp("shapes")
    make_shapes.main(str(d))
    return lambda name: build_report(Project.load(os.path.join(str(d), f"{name}.sketchcad.json")))


def test_coil_climbs(shapes):
    res = shapes("coil")
    x, y, z = bbox(res.shape)
    assert x == pytest.approx(8 + 1.2, abs=0.2) and z == pytest.approx(8 + 1.2, abs=0.2)
    assert y == pytest.approx(12 + 1.2, abs=0.2)       # rises 12 mm along the front-view normal
    assert res.shape.isValid() and len(res.shape.Solids()) == 1


def test_height_graph_waves_the_band(shapes):
    res = shapes("wave")
    x, y, z = bbox(res.shape)
    assert x == pytest.approx(18.5 + 1.2, abs=0.3)
    assert y == pytest.approx(3.0 + 1.6, abs=0.3)      # 3 mm wave + the band's width
    assert res.shape.isValid()


def test_partial_revolve_leaves_a_gap(shapes):
    res = shapes("cuff")
    x, y, z = bbox(res.shape)
    assert y == pytest.approx(8.0, abs=0.15)
    assert x == pytest.approx(64.0, abs=0.3)            # full width at the sides
    assert z < x - 3                                     # the 60° opening cuts off one end
    assert res.shape.isValid()


def test_puff_is_domed_with_a_flat_back(shapes):
    res = shapes("leaf")
    x, y, z = bbox(res.shape)
    assert x == pytest.approx(30.0, abs=0.2)
    assert 2.2 < y < 2.8
    assert res.shape.isValid() and len(res.shape.Solids()) == 1


def test_hollow_cup_and_rounded_join(shapes):
    res = shapes("cup")
    assert res.shape.isValid() and len(res.shape.Solids()) == 1
    import cadquery as cq
    solid_cup = cq.Solid.makeCylinder(3.5, 4.0).Volume()
    # band (Ø21/Ø17 x 3) + a cup whose inside is mostly hollow
    band = np.pi * (10.5 ** 2 - 8.5 ** 2) * 3.0
    assert res.shape.Volume() < band + 0.6 * solid_cup


def test_chain_links_alternate(shapes):
    res = shapes("chain")
    assert len(res.shape.Solids()) == 8
    x, y, z = bbox(res.shape)
    assert x == pytest.approx(5.4 * 7 + 7.0 + 1.0, abs=0.5)
    assert y > 4.0                                       # turned links stand out of the plane


def test_mirror_and_row_transforms():
    p = Project()
    tfs = step_transforms(p, Step(repeat="mirror X", offset=[4.0, 1.0, 0.0]))
    pts = sorted(tuple(np.round((M @ [0, 0, 0, 1])[:3], 6)) for M in tfs)
    assert pts == [(-4, 1, 0), (4, 1, 0)]
    assert any(np.isclose(np.linalg.det(M[:3, :3]), -1) for M in tfs)
    tfs = step_transforms(p, Step(repeat="row along Y", copies=3, spacing=5.0))
    ys = sorted(round(float((M @ [0, 0, 0, 1])[1]), 6) for M in tfs)
    assert ys == [-5, 0, 5]


def test_two_rail_band_follows_its_rails(shapes):
    import cadquery as cq
    res = shapes("flare")
    s = res.shape
    assert s.isValid() and len(s.Solids()) == 1
    x, y, z = bbox(s)
    assert x == pytest.approx(21.0, abs=0.2) and z == pytest.approx(21.0, abs=0.2)
    top = s.intersect(cq.Solid.makeBox(4, 20, 6, cq.Vector(-2, -10, 7)))
    bot = s.intersect(cq.Solid.makeBox(4, 20, 6, cq.Vector(-2, -10, -13)))
    (_, ty, _), (_, by, _) = bbox(top), bbox(bot)
    assert ty == pytest.approx(6.0, abs=0.25) and by == pytest.approx(2.5, abs=0.25)    # width rails
    bb_t, bb_b = top.BoundingBox(), bot.BoundingBox()
    assert bb_t.zmax - 8.5 == pytest.approx(2.8, abs=0.2)       # thick at the top
    assert -8.5 - bb_b.zmin == pytest.approx(1.2, abs=0.2)      # thin at the bottom


def test_open_rails_scale_the_profile_uniformly(shapes):
    res = shapes("horn")
    x, y, z = bbox(res.shape)
    assert x == pytest.approx(40.0, abs=0.4)
    assert y == pytest.approx(z, abs=0.3) and 3.6 < y < 4.4


def test_midline_between_rails():
    from sketchcad.sweep import midline
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    a = np.stack([100 * np.cos(t), 100 * np.sin(t)], 1)
    b = np.stack([80 * np.cos(t), 80 * np.sin(t)], 1)
    m = midline(a, b, True)
    assert np.allclose(np.linalg.norm(m, axis=1), 90, atol=0.5)
