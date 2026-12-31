"""One-file projects: what goes in comes out, and a hostile zip can't write outside its folder."""
import json
import os
import sys
import zipfile

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sketchcad.bundle import BundleError, open_bundle, save_bundle  # noqa: E402
from sketchcad.model import Dimension, Project, Relief, View  # noqa: E402


def _img(path, v):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(str(path), np.full((20, 30), v, np.uint8))
    return str(path)


def test_round_trip_keeps_images_with_the_same_name_apart(tmp_path):
    a, b = _img(tmp_path / "a" / "front.png", 10), _img(tmp_path / "b" / "front.png", 200)
    p = Project([View(a, "front", "F", dimensions=[Dimension(0, 0, 9, 0, 5.0)]), View(b, "side", "S", reliefs=[Relief(a)])])
    p.settings.fillet = 0.3
    out = str(tmp_path / "ring.sketchcad")
    assert save_bundle(p, out) == []
    q = Project.load(open_bundle(out))
    assert os.path.dirname(q.path) == str(tmp_path / "ring")
    assert [cv2.imread(v.image_path, 0)[0, 0] for v in q.views] == [10, 200]
    assert cv2.imread(q.views[1].reliefs[0].image_path, 0)[0, 0] == 10
    assert q.views[0].dimensions[0].value == 5.0 and q.settings.fillet == 0.3
    assert os.path.dirname(Project.load(open_bundle(out)).path) == str(tmp_path / "ring-2")   # never overwrites


def test_missing_images_are_reported_and_bad_files_refused(tmp_path):
    out = str(tmp_path / "x.sketchcad")
    assert save_bundle(Project([View(str(tmp_path / "gone.png"))]), out) == [str(tmp_path / "gone.png")]
    bad = tmp_path / "bad.sketchcad"
    bad.write_bytes(b"not a zip")
    with pytest.raises(BundleError):
        open_bundle(str(bad))
    assert not (tmp_path / "bad").is_dir() or not os.listdir(tmp_path / "bad")


def test_a_hostile_zip_stays_in_its_folder(tmp_path):
    f = tmp_path / "in" / "evil.sketchcad"
    f.parent.mkdir()
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("project.json", json.dumps({"version": 3, "views": []}))
        for n in ("../out.png", "images/../../out2.png", "/tmp/out3-sketchcad.png", "images/ok.png"):
            z.writestr(n, b"x")
    folder = os.path.dirname(open_bundle(str(f)))
    assert os.listdir(os.path.join(folder, "images")) == ["ok.png"]
    assert sorted(os.listdir(tmp_path)) == ["in"] and not os.path.exists("/tmp/out3-sketchcad.png")
