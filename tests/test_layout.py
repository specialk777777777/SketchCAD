"""Base drawing, line-up between views, grid, snapping and typed sizes."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sketchcad.advisor import check  # noqa: E402
from sketchcad.curves import Segment, fit_outline  # noqa: E402
from sketchcad.geometry import BuildError, bbox, build, prepare, step_key  # noqa: E402
from sketchcad.layout import (aligned_origin, compare, frames, ghost, grid_step, guides, nice,  # noqa: E402
                              visible_grid)
from sketchcad.model import Dimension, Project, Step, View  # noqa: E402
from sketchcad.snapping import SnapEngine, parse_length, to_grid  # noqa: E402


def sheet(path, rects, size=(800, 800)):
    img = np.full(size, 255, np.uint8)
    for x0, y0, x1, y1 in rects:
        cv2.rectangle(img, (x0, y0), (x1, y1), 0, 3)
    cv2.imwrite(str(path), img)
    return str(path)


@pytest.fixture
def block(tmp_path):
    """A 40 x 30 x 20 mm block (X, Z, Y): the front at 10 px/mm, the side drawn smaller and off centre."""
    front = View(sheet(tmp_path / "front.png", [(200, 200, 600, 500)]), "front", "front")
    side = View(sheet(tmp_path / "side.png", [(100, 300, 200, 450)]), "side", "side")
    p = Project([front, side], base=front.id)
    front.scale_line = [200, 600, 600, 600, 40.0]
    front.origin = [200, 500]                   # the bottom left corner
    return p


def test_scale_line_sizes_the_base_and_the_others_follow(block):
    f = frames(block)
    fr, sd = (f[v.id] for v in block.views)
    assert fr.hi - fr.lo == pytest.approx([40, 30], abs=0.5)
    assert sd.hi - sd.lo == pytest.approx([20, 30], abs=0.7)      # 5 px/mm, found from the shared height
    # no origin of its own: it stands on the base drawing's zero
    assert sd.lo[1] == pytest.approx(fr.lo[1], abs=1e-6)
    x, y, z = bbox(build(block))
    assert (x, y, z) == pytest.approx((40, 20, 30), abs=0.7)
    assert not [i for i in check(block) if i.level == "error"]


def test_base_wins_over_other_views_and_dimensions_win_over_scale(block):
    front, side = block.views
    side.dimensions = [Dimension(100, 500, 200, 500, 12.0, "h")]
    f = frames(block)
    assert np.ptp([f[side.id].lo[0], f[side.id].hi[0]]) == pytest.approx(12, abs=0.4)
    assert np.ptp([f[side.id].lo[1], f[side.id].hi[1]]) == pytest.approx(30, abs=0.5)
    front.dimensions = [Dimension(200, 100, 600, 100, 50.0, "h")]
    f = frames(block)
    assert np.ptp([f[front.id].lo[0], f[front.id].hi[0]]) == pytest.approx(50, abs=0.6)
    assert np.ptp([f[front.id].lo[1], f[front.id].hi[1]]) == pytest.approx(30, abs=0.5)     # still the scale line


def test_unsized_step_takes_the_base_scale(block, tmp_path):
    st = Step(name="Peg")
    block.steps.append(st)
    peg = [View(sheet(tmp_path / f"{k}.png", [(300, 300, 400, 400)]), k, k, step=st.id) for k in ("front", "top")]
    block.views += peg
    pv = prepare(block, peg)[0]
    assert np.ptp(pv.outlines_mm[0][0][:, 0]) == pytest.approx(10, abs=0.4)
    assert any("base drawing's scale" in i.message for i in check(block))
    k0, own = step_key(block, st), step_key(block, block.steps[0])
    block.views[0].scale_line[4] = 80.0
    assert step_key(block, st) != k0 and step_key(block, block.steps[0]) != own
    block.base = ""
    with pytest.raises(BuildError):
        prepare(block, peg)


def test_line_up_and_compare(block):
    front, side = block.views
    side.origin = [150, 400]
    f = frames(block)
    assert not compare(f[side.id], f[front.id])[0].ok()
    side.origin = aligned_origin(f[side.id], f[front.id])
    assert side.origin[0] == pytest.approx(150, abs=1e-3) and side.origin[1] == pytest.approx(450, abs=2)
    f = frames(block)
    m = compare(f[side.id], f[front.id])
    assert [x.axis for x in m] == ["Z"] and m[0].ok()
    ys = sorted(g[1] for g in guides(f[side.id], f[front.id]))
    assert ys == pytest.approx([300, 450], abs=2)


@pytest.mark.parametrize("cur,ref,where", [("front", "side", (1, 0)), ("front", "top", (0, -1)),
                                           ("side", "front", (-1, 0)), ("side", "top", (0, -1)),
                                           ("top", "front", (0, 1)), ("top", "side", (1, 0))])
def test_ghost_sits_like_a_third_angle_sheet(tmp_path, cur, ref, where):
    dims = {"front": (400, 300), "side": (200, 300), "top": (400, 200)}
    vs = {k: View(sheet(tmp_path / f"{k}.png", [(200, 200, 200 + w, 200 + h)]), k, k) for k, (w, h) in dims.items()}
    p = Project(list(vs.values()), base=vs["front"].id)
    vs["front"].scale = 0.1
    f = frames(p)
    a, b = f[vs[cur].id], f[vs[ref].id]
    g = ghost(a, b)
    ys, xs = np.nonzero(g.alpha > 128)
    box = np.array([[xs.min(), ys.min()], [xs.max(), ys.max()]]) * g.scale + [g.x, g.y]
    w, h = dims[cur]
    mid, here = box.mean(0), np.array([200 + w / 2, 200 + h / 2])
    along = int(where[0] == 0)                # the shared direction: 0 = x, 1 = y
    shared = 0 if where[0] == 0 else 1
    assert mid[shared] == pytest.approx(here[shared], abs=2)
    assert np.ptp(box[:, shared]) == pytest.approx(dims[cur][shared], abs=5)
    assert np.sign(mid[along] - here[along]) == where[along]
    # clear of this drawing's outline
    assert abs(mid[along] - here[along]) > dims[cur][along] / 2 + np.ptp(box[:, along]) / 2


def test_frames_without_any_size_are_provisional(block):
    block.views[0].scale_line = None
    f = frames(block)
    assert len(f) == 2 and all(x.provisional for x in f.values())
    assert compare(f[block.views[1].id], f[block.views[0].id])[0].ok()       # still lines up in proportion


def test_mirrored_drawing_maps_both_ways(block):
    block.views[0].flip_h = True
    fr = frames(block)[block.views[0].id]
    p = np.array([[333.0, 222.0], [10.0, 700.0]])
    assert fr.to_px(fr.to_mm(p)) == pytest.approx(p, abs=0.05)


def test_grid():
    assert [nice(x) for x in (0.9, 1.4, 1.5, 3.3, 7.5, 130)] == [1, 1, 2, 5, 10, 100]
    p = Project()
    p.workspace.item_size = 25
    assert grid_step(p, {}) == 1
    p.workspace.item_size = 2000
    assert grid_step(p, {}) == 100
    assert visible_grid(1, 5, 50) == (1, 0.2)        # zoomed in: subdivisions
    assert visible_grid(1, 5, 20) == (1, 1)
    assert visible_grid(1, 5, 2)[0] == 5             # zoomed out: fewer lines


def test_snap_to_grid_goes_through_the_origin(block):
    fr = frames(block)[block.views[0].id]
    s = to_grid(fr, 212, 487, 1.0)
    assert (s.x, s.y) == pytest.approx((210, 490), abs=0.05)
    assert fr.to_mm([[s.x, s.y]])[0] == pytest.approx([1, 1], abs=1e-3)


def test_snapping_order():
    e = SnapEngine()
    sq = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], float)
    e.set_curves([[Segment("line", np.array([sq[i], sq[(i + 1) % 4]])) for i in range(4)]])
    assert e.lines(104, 97, 8).label == "corner"
    s = e.lines(150, 104, 8)
    assert (s.x, s.y, s.label) == (150, 100, "outline")
    assert "middle" in e.lines(202, 102, 8).label
    e.guides = [("x", 152.0, "side edge")]
    s = e.lines(150, 104, 8)
    assert (s.x, s.y) == (152, 100) and "side edge" in s.label
    assert e.lines(200, 200, 8) is None
    ink = np.zeros((400, 400), np.uint8)
    cv2.line(ink, (50, 200), (350, 200), 255, 9)
    e.set_ink(ink)
    s = e.lines(200, 206, 8)
    assert s.label == "drawn line" and s.y == pytest.approx(200, abs=1)
    assert e.feature_at(180, 102, 8).kind == "line"
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    e.set_curves([[Segment("loop", np.stack([200 + 50 * np.cos(t), 200 + 50 * np.sin(t)], 1))]])
    f = e.feature_at(200, 151, 8)
    assert f.kind == "circle" and f.radius == pytest.approx(50, abs=0.1)


@pytest.mark.parametrize("text,mm", [("12.5", 12.5), ("12,5", 12.5), ("2 cm", 20), ("1.2m", 1200), ("1 1/2 in", 38.1),
                                     ('3/8"', 9.525), ("20 + 1.5", 21.5), ("24 - 2x1.8", 20.4), (".5", 0.5),
                                     ("", None), ("abc", None), ("0", None), ("3-5", None), ("1/0", None), ("5 5", None)])
def test_parse_length(text, mm):
    got = parse_length(text)
    assert got is None if mm is None else got == pytest.approx(mm)


@pytest.mark.parametrize("k", [0.02, 0.05])
def test_tiny_outlines_keep_their_shape(k):
    """The same outline drawn for a 1 mm part and a 20 mm part gives the same curves."""
    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    r = 10 + 1.5 * np.cos(5 * t)
    p = np.stack([r * np.cos(t), r * np.sin(t)], 1)
    small = np.concatenate([s.pts for s in fit_outline(p * k, px_mm=0.02 * k)]) / k
    d = np.hypot(small[:, None, 0] - p[None, :, 0], small[:, None, 1] - p[None, :, 1]).min(1)
    assert d.max() < 0.25


def test_project_keeps_base_grid_and_scale(block, tmp_path):
    block.workspace.grid = 2.5
    block.save(str(tmp_path / "p.json"))
    q = Project.load(str(tmp_path / "p.json"))
    assert q.base_view().name == "front" and q.workspace.grid == 2.5
    assert q.views[0].px_scale() == pytest.approx(0.1)
