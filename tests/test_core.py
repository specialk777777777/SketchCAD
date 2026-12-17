import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sketchcad.model import Dimension, Project, View  # noqa: E402
from sketchcad.scaling import solve_axis  # noqa: E402
from sketchcad.silhouette import fill_even_odd, outlines  # noqa: E402


def test_axis_map_meets_every_dimension():
    # overall 21 mm over 600 px, but the left 100 px should be 2 mm (drawn too big)
    m = solve_axis([(0, 600, 21.0), (0, 100, 2.0)])
    assert m(600) - m(0) == pytest.approx(21.0, abs=1e-3)
    assert m(100) - m(0) == pytest.approx(2.0, abs=1e-3)


def test_even_odd_fill_makes_holes():
    ink = np.zeros((300, 300), np.uint8)
    cv2.circle(ink, (150, 150), 120, 255, 3)
    cv2.circle(ink, (150, 150), 60, 255, 3)
    solid = fill_even_odd(ink)
    assert solid[150, 150] == 0          # inside the inner circle: hole
    assert solid[150, 60] == 255         # in the band: solid
    assert solid[5, 5] == 0              # outside
    ols = outlines(solid)
    assert len(ols) == 1 and len(ols[0].holes) == 1


def test_project_roundtrip(tmp_path):
    img = tmp_path / "a.png"
    cv2.imwrite(str(img), np.full((10, 10), 255, np.uint8))
    p = Project([View(str(img), "front", "F", [Dimension(0, 0, 5, 0, 3.0, "h", "w")])])
    p.save(str(tmp_path / "p.json"))
    q = Project.load(str(tmp_path / "p.json"))
    assert q.views[0].image_path == str(img)
    assert q.views[0].dimensions[0].value == 3.0


@pytest.fixture(scope="module")
def ring(tmp_path_factory):
    d = tmp_path_factory.mktemp("ring")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "examples", "make_ring_example.py"), str(d)])
    from sketchcad.geometry import build
    return build(Project.load(str(d / "ring.sketchcad.json")))


def test_ring_follows_dimensions(ring):
    from sketchcad.geometry import bbox, volume
    x, y, z = bbox(ring)
    assert x == pytest.approx(21.0, abs=0.25)
    assert z == pytest.approx(21.0, abs=0.25)
    assert y == pytest.approx(4.0, abs=0.15)
    # comfort-fit band: less than a flat 2 x 4 mm band (477 mm^3), more than half of it
    assert 300 < volume(ring) < 477
    assert ring.isValid()
