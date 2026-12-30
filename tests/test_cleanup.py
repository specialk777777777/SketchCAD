"""Messy sketches: what is read must match the shape that was meant (see messy.py)."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import messy  # noqa: E402
from sketchcad import cleanup  # noqa: E402
from sketchcad.model import Dimension, Project, View  # noqa: E402
from sketchcad.silhouette import Reading, filled_mask, load_gray, view_ink  # noqa: E402


def read(tmp_path, img, **kw):
    p = str(tmp_path / "d.png")
    cv2.imwrite(p, img)
    v, r = View(p, **kw), Reading()
    return filled_mask(v, reading=r), r


@pytest.mark.parametrize("flaw", messy.FLAWS)
def test_messy_drawings_are_read(tmp_path, flaw):
    for shape in messy.SHAPES:
        img, want = messy.make(shape, flaw, seed=2)
        mask, _ = read(tmp_path, img)
        iou, pieces, holes = messy.score(mask, want)
        assert iou > 0.94 and pieces == 1 and holes == messy.score(want, want)[2], (shape, flaw, iou, pieces, holes)


def test_reading_says_what_was_done(tmp_path):
    img, _ = messy.make("ring", "gaps", seed=2)
    _, r = read(tmp_path, img)
    assert r.bridges and "joined" in r.text()
    img, _ = messy.make("ring", "graph", seed=2)
    assert read(tmp_path, img)[1].ruling


def test_thin_wall_drawn_on_its_own_stays(tmp_path):
    im = np.full((800, 800), 240, np.uint8)
    u = np.array([[200, 200], [200, 600], [600, 600], [600, 200], [585, 200], [585, 585], [215, 585], [215, 200]])
    cv2.polylines(im, [u], True, 40, 3, cv2.LINE_AA)
    mask, _ = read(tmp_path, im)
    want = np.zeros_like(im)
    cv2.fillPoly(want, [u], 255)
    assert messy.score(mask, want)[0] > 0.85


def test_paper_on_a_desk_with_a_shadow(tmp_path):
    img, want = messy.make("signet", "gaps", "shadow", seed=2)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [1400, 0], [1400, 1100], [0, 1100]]),
                                    np.float32([[230, 150], [1600, 230], [1700, 1380], [150, 1290]]))
    desk = np.full((1500, 1900, 3), (60, 75, 95), np.uint8)
    cv2.warpPerspective(img, M, (1900, 1500), dst=desk, borderMode=cv2.BORDER_TRANSPARENT)
    q = cleanup.find_sheet(desk)
    assert np.abs(q - [[230, 150], [1600, 230], [1700, 1380], [150, 1290]]).max() < 8
    assert cleanup.tilted(q)
    mask, _ = read(tmp_path, desk)
    iou, pieces, holes = messy.score(mask, cv2.warpPerspective(want, M, (1900, 1500)))
    assert iou > 0.93 and (pieces, holes) == (1, 1)


def test_straighten_restores_proportions_and_moves_marks():
    # an A4 sheet seen by a tilted camera
    a, b = np.radians([25, 5])
    R = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]]) @ \
        np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

    def cam(x, y):
        p = R @ [x, y, 0] + [0, 0, 560]
        return p[:2] / p[2] * 2600 + [1500, 1125]
    quad = np.array([cam(-148.5, -105), cam(148.5, -105), cam(148.5, 105), cam(-148.5, 105)])
    img = np.full((2250, 3000, 3), 60, np.uint8)
    cv2.fillConvexPoly(img, np.round(quad).astype(np.int32), (235, 238, 240))
    flat, M = cleanup.straighten(img, quad)
    assert flat.shape[1] / flat.shape[0] == pytest.approx(2 ** 0.5, rel=0.01)
    p, q, o = cam(-50, 0), cam(50, 0), cam(0, 40)
    v = View("x.png", origin=[*o], dimensions=[Dimension(*p, *q, 100.0)], touch=[["flip", 0, [*o]]])
    child = View("y.png", kind="section", parent=v.id, marker=[*p, *q])
    cleanup.move_marks(v, M, [child])
    k = flat.shape[1] / 297
    assert v.dimensions[0].pixel_length() / k == pytest.approx(100, rel=0.01)
    assert v.origin == pytest.approx([148.5 * k, 145 * k], abs=0.01 * flat.shape[1])
    assert v.touch[0][2] == pytest.approx(v.origin) and child.marker[:2] == pytest.approx([v.dimensions[0].x1, v.dimensions[0].y1])


def test_touch_ups(tmp_path):
    im = np.full((600, 800), 245, np.uint8)
    cv2.circle(im, (400, 300), 200, 40, 4, cv2.LINE_AA)
    cv2.circle(im, (400, 300), 90, 40, 4, cv2.LINE_AA)
    hole = [["flip", 0, [400, 300]]]
    assert read(tmp_path, im)[0][300, 400] == 0
    assert read(tmp_path, im, touch=hole)[0][300, 400] == 255
    ring = [c for t in np.linspace(0, 7, 60) for c in (400 + 90 * np.cos(t), 300 + 90 * np.sin(t))]
    assert read(tmp_path, im, touch=[["erase", 10, ring]])[0][300, 400] == 255
    line = [["draw", 2, [400, 210, 400, 390]], ["flip", 0, [440, 300]]]
    m = read(tmp_path, im, touch=line)[0]
    assert m[300, 440] == 255 and m[300, 360] == 0       # half the hole filled


def test_coloured_marks_can_be_ignored(tmp_path):
    im = np.full((600, 800, 3), (235, 240, 242), np.uint8)
    cv2.circle(im, (400, 300), 200, (45, 45, 45), 4, cv2.LINE_AA)
    cv2.circle(im, (400, 300), 70, (40, 40, 210), 5, cv2.LINE_AA)       # a red note
    assert read(tmp_path, im)[0][280, 400] == 0       # read as a hole
    cv2.line(im, (150, 300), (650, 300), (200, 90, 40), 5, cv2.LINE_AA)  # a blue line across
    m = read(tmp_path, im, drop_colour=True)[0]
    want = np.zeros((600, 800), np.uint8)
    cv2.circle(want, (400, 300), 200, 255, -1)
    assert messy.score(m, want)[0] > 0.97


def test_path_pieces_join_but_an_open_path_stays_open(tmp_path):
    from sketchcad.sweep import path_pixels
    im = np.full((600, 900), 245, np.uint8)
    t = np.linspace(0.15, 2 * np.pi - 0.15, 300)            # nearly closed on purpose
    p = np.stack([450 + 220 * np.cos(t), 300 + 220 * np.sin(t)], 1).astype(np.int32)
    cv2.polylines(im, [p[:140]], False, 40, 4, cv2.LINE_AA)
    cv2.polylines(im, [p[152:]], False, 40, 4, cv2.LINE_AA)
    f = str(tmp_path / "p.png")
    cv2.imwrite(f, im)
    pts, closed = path_pixels(View(f, kind="path"), load_gray(f))
    assert not closed
    assert np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() == pytest.approx(220 * (t[-1] - t[0]), rel=0.08)


def test_older_projects_keep_reading_the_old_way(tmp_path):
    p = Project(views=[View(str(tmp_path / "a.png"))])
    d = p.to_json()
    assert Project.from_json(d).views[0].cleanup == "auto"
    del d["views"][0]["cleanup"]
    assert Project.from_json(d).views[0].cleanup == "off"


def test_crop_and_ink_scale(tmp_path):
    img, _ = messy.make("ring", "clean")
    f = str(tmp_path / "b.png")
    cv2.imwrite(f, cv2.resize(img, (2800, 2200)))
    v = View(f, crop=[200, 200, 1200, 1800])
    ink, k = view_ink(v, load_gray(f))
    assert k == pytest.approx(1800 / 2800) and ink.shape == (1414, 1800)
    assert ink[:, int(1400 * k) + 2:].max() == 0 and ink.max() == 255


def test_messy_views_build_a_solid(tmp_path):
    from sketchcad.geometry import build
    pr = Project()
    a, _ = messy.make("plate", "everything", seed=2)
    b, _ = messy.make("plate", "corner_gaps", "double", "graph", seed=3)
    for img, kind in ((a, "front"), (b, "top")):
        f = str(tmp_path / f"{kind}.png")
        cv2.imwrite(f, img)
        dims = [Dimension(300, 250, 1100, 250, 40, "h")] + ([Dimension(300, 250, 300, 850, 12, "v")] if kind == "top" else [])
        pr.views.append(View(f, kind, step=pr.steps[0].id, dimensions=dims))
    shape = build(pr)
    shape = shape[0] if isinstance(shape, tuple) else getattr(shape, "shape", shape)
    bb = shape.BoundingBox() if hasattr(shape, "BoundingBox") else shape.val().BoundingBox()
    assert bb.xlen == pytest.approx(40, abs=1.0)
