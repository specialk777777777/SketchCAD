import math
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


def test_corner_fit_keeps_a_square_square():
    from sketchcad.curves import fit_outline
    t = np.linspace(0, 1, 50, endpoint=False)
    sq = np.vstack([np.stack([t * 10, 0 * t], 1), np.stack([10 + 0 * t, t * 10], 1),
                    np.stack([10 - t * 10, 10 + 0 * t], 1), np.stack([0 * t, 10 - t * 10], 1)])
    sq += np.random.default_rng(0).normal(0, 0.03, sq.shape)
    segs = fit_outline(sq, "corners")
    assert [s.kind for s in segs] == ["line"] * 4
    corners = np.array([s.pts[0] for s in segs])
    for c in ([0, 0], [10, 0], [10, 10], [0, 10]):
        assert np.min(np.linalg.norm(corners - c, axis=1)) < 0.1


def test_smooth_fit_of_circle_is_one_loop():
    from sketchcad.curves import fit_outline
    t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    segs = fit_outline(np.stack([5 * np.cos(t), 5 * np.sin(t)], 1), "corners")
    assert len(segs) == 1 and segs[0].kind == "loop"


def test_blend_hits_stations_and_wraps():
    from sketchcad.geometry import blend
    profs = [np.full((4, 2), v) for v in (1.0, 2.0, 3.0, 2.0)]
    xs = [0.0, 90.0, 180.0, 270.0]
    for m in ("linear", "smoothstep", "catmull-rom"):
        for x, v in zip(xs, (1, 2, 3, 2)):
            assert blend(xs, profs, x, m, period=360)[0, 0] == pytest.approx(v)
        assert 1.0 < blend(xs, profs, 315, m, period=360)[0, 0] < 2.0


def test_ring_sizes():
    from sketchcad.ringsizes import ring_size_to_diameter
    assert ring_size_to_diameter(0, "7") == pytest.approx(17.32, abs=0.05)
    assert ring_size_to_diameter(2, "54") == pytest.approx(17.19, abs=0.05)
    assert ring_size_to_diameter(1, "O") == pytest.approx(17.73, abs=0.3)


def test_advisor_flags_missing_dimensions(tmp_path):
    from sketchcad.advisor import check
    img = tmp_path / "f.png"
    a = np.full((200, 200), 240, np.uint8)
    cv2.rectangle(a, (50, 50), (150, 150), 20, 3)
    cv2.imwrite(str(img), a)
    issues = check(Project([View(str(img), "front"), View(str(img), "side")]))
    assert any(i.level == "error" and "dimension" in i.message for i in issues)


def test_tapered_ring_loft(tmp_path):
    subprocess.check_call([sys.executable, os.path.join(ROOT, "examples", "make_tapered_ring.py"), str(tmp_path)])
    from sketchcad.geometry import bbox, build_report
    res = build_report(Project.load(str(tmp_path / "tapered.sketchcad.json")))
    x, y, z = bbox(res.shape)
    assert y == pytest.approx(6.0, abs=0.3)            # widest at the top station
    assert x == pytest.approx(17.5 + 2 * 2.0, abs=0.4)  # hole + side thickness both sides
    assert z == pytest.approx(16.5 + 3.0 + 1.6, abs=0.4)
    assert res.shape.isValid()


def test_signet_steps_and_cache(tmp_path):
    subprocess.check_call([sys.executable, os.path.join(ROOT, "examples", "make_signet_ring.py"), str(tmp_path)])
    from sketchcad.geometry import _MEM_CACHE, bbox, build_report, volume
    p = Project.load(str(tmp_path / "signet.sketchcad.json"))
    _MEM_CACHE.clear()
    res = build_report(p)
    x, y, z = bbox(res.shape)
    assert x == pytest.approx(21.0, abs=0.005)         # band Ø21: snapped circle on its Ø dimension
    assert y == pytest.approx(10.0, abs=0.3)           # signet plate depth
    assert z == pytest.approx(10.5 + 12.5, abs=0.3)    # band bottom to plate top, placed by origins
    assert [s.cached for s in res.steps] == [False, False, False]
    # Clean drawings make clean surfaces: exact planes and cylinders, no freeform patches.
    kinds = {f.geomType() for f in res.shape.Faces()}
    assert kinds <= {"PLANE", "CYLINDER", "EXTRUSION"}, kinds
    full = volume(res.shape)
    # Build only up to the head: no seat cut, so more material.
    head = build_report(p, upto=p.steps[1].id)
    assert volume(head.shape) > full + 20              # seat: pi*3^2*1 ~ 28 mm^3
    # Second build: every step comes from the cache (memory, then disk after a restart).
    again = build_report(p)
    assert all(s.cached for s in again.steps)
    _MEM_CACHE.clear()
    assert all(s.cached for s in build_report(p).steps)
    # Editing one step rebuilds only that step.
    p.views[-1].dimensions[0].value = 7.0
    edited = build_report(p)
    assert [s.cached for s in edited.steps] == [True, True, False]


def test_angle_dimension_sets_missing_axis_scale():
    from sketchcad.geometry import _angle_ratio
    # A 45 degree corner drawn squashed: arms (10, 0) and (10, 5) px; u scale 1 mm/px known.
    su, sv = _angle_ratio([(np.array([10.0, 0]), np.array([10.0, 5.0]), 45.0)], 1.0, None)
    assert sv == pytest.approx(2.0, rel=0.02)


def test_detail_drawing_is_spliced_into_its_parent(tmp_path):
    from sketchcad.geometry import view_mask
    par = np.full((300, 300), 240, np.uint8)
    cv2.rectangle(par, (50, 50), (250, 250), 20, 3)     # plain square; the corner has no notch
    det = np.full((300, 300), 240, np.uint8)
    # Detail: the top-right corner, 3x bigger, with a square notch cut into it.
    # In detail px, the parent's corner (250, 50) sits at (150, 150); scale 3.
    pts = np.array([[0, 150], [90, 150], [90, 210], [150, 210], [150, 300]], np.int32)
    cv2.polylines(det, [pts], False, 20, 6)
    cv2.imwrite(str(tmp_path / "p.png"), par)
    cv2.imwrite(str(tmp_path / "d.png"), det)
    pv = View(str(tmp_path / "p.png"), "front", "P")
    dv = View(str(tmp_path / "d.png"), "detail", "D", parent=pv.id, marker=[250, 50, 40], boundary=[150, 150, 120])
    proj = Project([pv, dv])
    plain, _ = view_mask(View(str(tmp_path / "p.png"), "front"), None)
    spliced, _ = view_mask(pv, None, proj)
    # The notch (detail x 90..150, y 150..210 -> parent x 230..250, y 50..70) is now empty.
    assert plain[60, 245] == 255 and spliced[60, 245] == 0
    assert spliced[150, 150] == 255


def test_depth_map_relief(tmp_path):
    """A filigree depth map on the signet head's top view: raised parts add material and lift the
    top by `height`, a sunk base plane removes material (applied to the finished model, so the
    seat floor too), and moving the depth map doesn't rebuild any step body."""
    subprocess.check_call([sys.executable, os.path.join(ROOT, "examples", "make_filigree_signet.py"),
                           str(tmp_path)])
    from sketchcad.geometry import bbox, build_report, export, volume
    from sketchcad.relief import mesh_volume, relief_affine, relief_corners
    p = Project.load(str(tmp_path / "signet.sketchcad.json"))
    top = next(v for v in p.views if v.reliefs)
    r = top.reliefs[0]
    assert r.applied and os.path.isabs(r.image_path)
    # Placement maths: the centre pixel lands on (x, y); corners turn counter-clockwise on screen.
    a = relief_affine(r, (400, 480))
    assert a @ [239.5, 199.5, 1] == pytest.approx([r.x, r.y])
    r.resolution = 0.06
    assert r.stage == "step"         # the example applies it before the seat cut
    r.stage = "final"

    r.offset, r.height = 0.0, 0.4
    raised = build_report(p)
    base_vol = volume(raised.shape)
    v, f = raised.relief_mesh
    assert np.ptp(v[:, 2]) == pytest.approx(bbox(raised.shape)[2] + 0.4, abs=0.03)
    assert mesh_volume(v, f) > base_vol + 3

    r.x += 5          # moving the map: step bodies are reused, only the relief is redone
    moved = build_report(p)
    assert all(s.cached for s in moved.steps)

    r.x -= 5
    r.offset, r.height = -0.2, 0.0   # base plane sunk 0.2 mm over the whole footprint
    sunk = build_report(p)
    v2, f2 = sunk.relief_mesh
    # (the 12 x 10 plate exactly fills the 12 x 10 map, so judge the top away from its very rim)
    inner = (np.abs(v2[:, 0]) < 5.5) & (np.abs(v2[:, 1]) < 4.5)
    zb = v2[:, 2].min()
    assert v2[inner, 2].max() - zb == pytest.approx(bbox(sunk.shape)[2] - 0.2, abs=0.03)
    # Applied to the finished model: the whole 12 x 10 mm ellipse sinks, the seat's floor too.
    assert mesh_volume(v2, f2) == pytest.approx(base_vol - 0.2 * math.pi * 6 * 5, rel=0.15, abs=3)
    # Applied to its own step instead: the later seat cut removes the sunk floor again, so less
    # is taken away (the Ø6 seat area is spared).
    r.stage = "step"
    per_step = build_report(p)
    v3, f3 = per_step.relief_mesh
    assert mesh_volume(v3, f3) == pytest.approx(mesh_volume(v2, f2) + 0.2 * math.pi * 9, abs=2)
    r.stage = "final"
    out = tmp_path / "relief.stl"
    export(sunk.shape, str(out), relief_mesh=sunk.relief_mesh)
    assert out.stat().st_size == 84 + 50 * len(f2)

    r.applied = False                # not applied yet: the build leaves it out
    assert build_report(p).relief_mesh is None
    assert relief_corners(r, (400, 480)).shape == (4, 2)


def test_wobbly_circle_snaps_to_an_exact_circle():
    from sketchcad.curves import fit_outline
    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    pts = np.stack([4 * np.cos(t), 4 * np.sin(t)], 1) + 0.03 * np.stack([np.sin(3 * t), np.cos(5 * t)], 1)
    segs = fit_outline(pts, "corners", px_mm=0.04)
    assert len(segs) == 1 and segs[0].ellipse is not None
    cx, cy, a, b, _ = segs[0].ellipse
    assert a == pytest.approx(4.0, abs=0.02) and a == b
    # and not when it is clearly egg-shaped
    egg = np.stack([5 * np.cos(t) * (1 + 0.15 * np.cos(t)), 4 * np.sin(t)], 1)
    segs = fit_outline(egg, "corners", px_mm=0.04)
    assert segs[0].ellipse is None and segs[0].bs is not None


def test_fair_fit_stays_close_with_few_poles():
    from sketchcad.curves import eval_bspline, fair_fit
    t = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    egg = np.stack([5 * np.cos(t) * (1 + 0.15 * np.cos(t)), 4 * np.sin(t)], 1)
    noisy = egg + np.random.default_rng(2).normal(0, 0.01, egg.shape)
    bs = fair_fit(noisy, True, tol=0.05)
    assert len(bs.poles) < 30
    dense = eval_bspline(bs, 4000)
    d = np.sqrt(((egg[:, None, :] - dense[None]) ** 2).sum(2)).min(1)
    assert d.max() < 0.06
    # open piece: end points kept exactly
    arc = egg[:200]
    bo = fair_fit(arc, False, tol=0.05)
    assert np.allclose(bo.poles[0], arc[0]) and np.allclose(bo.poles[-1], arc[-1])


def test_fitted_curves_make_valid_occ_edges():
    import cadquery as cq
    from sketchcad.curves import fit_outline
    from sketchcad.geometry import segments_wire
    t = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    egg = np.stack([5 * np.cos(t) * (1 + 0.15 * np.cos(t)), 4 * np.sin(t)], 1)
    for pts in (egg, np.stack([4 * np.cos(t), 3 * np.sin(t)], 1)):
        w = segments_wire(fit_outline(pts, "corners", px_mm=0.04), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))
        assert w.IsClosed()
        s = cq.Solid.extrudeLinear(w, [], cq.Vector(0, 2, 0))
        assert s.isValid() and s.Volume() > 0


def test_axis_map_is_smooth_and_exact():
    from sketchcad.scaling import solve_axis
    m = solve_axis([(100, 300, 10.0), (300, 500, 12.0)])
    assert np.allclose(m(m.breaks), m.mm)
    x = np.linspace(50, 550, 5001)    # also outside the dimensioned range
    y = m(x)
    assert np.all(np.diff(y) > 0)
    slope = np.diff(y) / np.diff(x)
    assert np.abs(np.diff(slope)).max() < 0.002 * slope.mean()   # no kinks
    assert np.allclose(m.inverse(y), x, atol=0.05)


def test_shaded_mesh_keeps_creases():
    import cadquery as cq
    from sketchcad.geometry import mesh
    from sketchcad.meshutil import shaded
    box = cq.Workplane().box(4, 4, 4).val()
    v, f = mesh(box, 0.01, 0.1)
    cv, cf, cn = shaded(v, f)
    # every corner normal of a box is one of the six face normals
    assert np.allclose(np.abs(cn).max(1), 1.0, atol=1e-6)
    cyl = cq.Workplane().cylinder(4, 2).val()
    v, f = mesh(cyl, 0.01, 0.1)
    cv, cf, cn = shaded(v, f)
    side = np.abs(cn[:, 2]) < 0.5
    r = cv[side, :2] / np.linalg.norm(cv[side, :2], axis=1, keepdims=True)
    assert np.allclose((cn[side, :2] * r).sum(1), 1.0, atol=0.02)   # smooth: normal = radial


def test_symmetrize_averages_both_halves():
    from sketchcad.silhouette import symmetrize
    h, w = 200, 300
    m = np.zeros((h, w), np.uint8)
    # a shape whose right half bulges 6 px further than its left: mirror line at x = 150
    cv2.ellipse(m, (150, 100), (60, 40), 0, 90, 270, 255, -1)     # left half, 60 wide
    cv2.ellipse(m, (150, 100), (66, 40), 0, -90, 90, 255, -1)     # right half, 66 wide
    s = symmetrize(m, "left-right", (150.0, 100.0))
    xs = np.nonzero(s[100])[0]
    assert abs((150 - xs.min()) - (xs.max() - 150)) <= 1            # symmetric now
    assert 61 <= 150 - xs.min() <= 65                               # halfway, not a copy of one side
    assert np.array_equal(symmetrize(m, "none"), m)
    both = symmetrize(m, "both")
    assert np.array_equal(both, both[::-1, :]) or np.abs(both.astype(int) - both[::-1, :]).sum() < 255 * 300


def test_lighting_uniforms_and_weight():
    from sketchcad.lighting import METALS, PRESETS, Lighting, weight_grams
    lt = Lighting()
    u = lt.uniforms(np.eye(3))
    assert len(u) == 17 and all(math.isfinite(x) for x in u)
    assert np.allclose(u[0:3], [0, 1, 0])                 # follows the camera: up is screen up
    lt.follow_camera = False
    lt.key_az, lt.key_el = 0.0, 90.0
    u = lt.uniforms(np.eye(3))
    assert np.allclose(u[0:3], [0, 0, 1]) and np.allclose(u[3:6], [0, 0, 1], atol=1e-9)   # lamp overhead
    for name in PRESETS:
        lt.apply_preset(name)
        assert lt.preset == name
    rt = Lighting.from_dict({**lt.to_dict(), "metal": "unobtainium", "junk": 1})
    assert rt.metal in METALS
    assert weight_grams(1000.0, "18k yellow gold") == pytest.approx(15.5)


def test_project_snapshot_roundtrip(tmp_path):
    p = Project()
    v = View(str(tmp_path / "front.png"), "front", "F", symmetry="left-right")
    v.dimensions.append(Dimension(1, 2, 3, 4, 5.0, "h"))
    p.views.append(v)
    p.path = str(tmp_path / "x.json")
    snap = p.snapshot()
    assert p.path == str(tmp_path / "x.json")             # snapshot leaves the path alone
    q = Project.from_json(snap, path=p.path)
    assert q.views[0].image_path == v.image_path and q.views[0].symmetry == "left-right"
    assert q.views[0].dimensions[0].value == 5.0 and q.path == p.path


def test_grid_mesh_closes_around_a_band():
    """A slab wrapped all the way around (periodic) is one closed solid: a tube segment."""
    from sketchcad.relief import grid_mesh, mesh_volume, to_manifold
    nu, nv = 90, 5
    t = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    z = np.linspace(0, 2, nv)
    T, Z = np.meshgrid(t, z)
    ring = lambda r: np.stack([r * np.cos(T), r * np.sin(T), Z], -1)
    cells = np.ones((nv - 1, nu), bool)
    v, f = grid_mesh(cells, ring(10.0), ring(9.0), periodic=True)
    man = to_manifold(v, f)
    exact = 2 * nu / 2 * math.sin(2 * math.pi / nu) * (10 ** 2 - 9 ** 2)   # polygon areas x height
    assert man.volume() == pytest.approx(exact, rel=1e-6)
    assert mesh_volume(v, f) == pytest.approx(exact, rel=1e-6)
    assert man.genus() == 1


@pytest.fixture(scope="module")
def wrapped(tmp_path_factory):
    d = tmp_path_factory.mktemp("wrapped")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "examples", "make_wrapped_band.py"), str(d)])
    return d


def test_depth_map_wrapped_around_a_band(wrapped):
    """The vine goes all the way round the outside (10 seamless copies, 0.3 mm proud along the
    radius) and the inscription is engraved into the inside, on one side only."""
    from sketchcad.geometry import build_report, volume
    from sketchcad.relief import mesh_volume
    p = Project.load(str(wrapped / "wrapped_band.sketchcad.json"))
    res = build_report(p)
    assert not res.warnings
    v, f = res.relief_mesh
    r = np.hypot(v[:, 0], v[:, 2])
    th = np.arctan2(v[:, 2], v[:, 0])
    proud = r > 10.6
    counts, _ = np.histogram(th[proud], bins=20, range=(-math.pi, math.pi))
    assert counts.min() > 0.5 * counts.mean()                   # all the way round, evenly
    assert r.max() == pytest.approx(10.5 + 0.3, abs=0.1)
    assert np.abs(v[proud, 1]).max() < 1.9                      # stays on the band
    engraved = (r > 8.56) & (r < 8.66)                          # 0.12 mm into the 8.5 mm bore
    counts, _ = np.histogram(th[engraved], bins=8, range=(-math.pi, math.pi))
    assert counts.max() > 3 * np.median(counts)                 # one side, not all round
    assert mesh_volume(v, f) > volume(res.shape) + 3

    # The same vine at three copies instead of ten is stretched to fit, and says so.
    side = next(x for x in p.views if x.reliefs)
    side.reliefs[0].repeat = 3
    assert any("stretched" in w for w in build_report(p).warnings)


def test_openwork_cuts_through_and_stays_one_piece(wrapped):
    from sketchcad.geometry import build_report, volume
    from sketchcad.relief import mesh_volume, to_manifold
    p = Project.load(str(wrapped / "openwork_band.sketchcad.json"))
    res = build_report(p)
    assert not res.warnings
    v, f = res.relief_mesh
    assert 0.2 < mesh_volume(v, f) / volume(res.shape) < 0.4
    assert len(to_manifold(v, f).decompose()) == 1
    # Through: looking down the middle of the band from above, light gets through somewhere.
    r = np.hypot(v[:, 0], v[:, 2])
    assert r.min() == pytest.approx(8.5, abs=0.05) and r.max() == pytest.approx(10.8, abs=0.1)


def test_depth_map_along_the_surface_normal(ring, tmp_path):
    """On the round outside of a band seen from above, a plain projection lifts a sloped spot
    by height * cos(slope); pushed along the normal it rises the full height everywhere."""
    from sketchcad.geometry import build_report
    from sketchcad.model import Relief
    d = tmp_path / "ring"
    subprocess.check_call([sys.executable, os.path.join(ROOT, "examples", "make_ring_example.py"), str(d)])
    cv2.imwrite(str(tmp_path / "white.png"), np.full((40, 40), 255, np.uint8))
    p = Project.load(str(d / "ring.sketchcad.json"))
    top = next(v for v in p.views if v.kind == "top")
    top.reliefs.append(Relief(str(tmp_path / "white.png"), x=450, y=450, scale=12, height=0.3,
                              resolution=0.05, applied=True))
    out = {}
    for normal in (False, True):
        top.reliefs[0].along_normal = normal
        v, _ = build_report(p).relief_mesh
        r = np.hypot(v[:, 0], v[:, 2])
        ang = np.degrees(np.arctan2(np.abs(v[:, 0]), v[:, 2]))   # 0 = straight up
        rmax = lambda a: r[(np.abs(v[:, 1]) < 0.3) & (np.abs(ang - a) < 2)].max()
        out[normal] = rmax(40) - rmax(0)   # the band is round here, so only the relief differs
    assert out[False] == pytest.approx(-0.3 * (1 - math.cos(math.radians(40))), abs=0.02)
    assert out[True] == pytest.approx(0.0, abs=0.02)


def test_origin_places_revolve_axis_and_flags_misplaced_views(tmp_path):
    subprocess.check_call([sys.executable, os.path.join(ROOT, "examples", "make_ring_example.py"), str(tmp_path)])
    from sketchcad.advisor import check
    from sketchcad.geometry import bbox, build, prepare
    p = Project.load(str(tmp_path / "ring.sketchcad.json"))
    cx = cy = 450.0
    for v in p.views:
        v.origin = [cx, cy]
    # Origins on the same physical point (the ring's centre) leave the ring exactly as before.
    x, y, z = bbox(build(p))
    assert x == pytest.approx(21.0, abs=0.25) and z == pytest.approx(21.0, abs=0.25)
    assert not [i for i in check(p) if "apart" in i.message]
    # A revolve axis drawn away from the origin keeps its distance from it instead of being
    # pulled onto it.
    sec = p.views[3]
    sec.origin = [cx, cy - 150]
    pv = prepare(p, [sec])[0]
    assert pv.revolve_axis[0] == "h"
    assert pv.revolve_axis[1] == pytest.approx(-150 * pv.vmap.mean_scale(), rel=1e-3)
    sec.origin = [cx, cy]
    # A drawing whose origin marks a different point is reported, with how far it's off.
    p.views[1].origin = [cx, cy - 50]
    msgs = [i.message for i in check(p) if "apart" in i.message]
    assert msgs and "height (Z)" in msgs[0]
    # Some drawings with an origin and some without: warned.
    p.views[1].origin = None
    assert any("have an origin and some don't" in i.message for i in check(p))
