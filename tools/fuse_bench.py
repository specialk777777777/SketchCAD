"""Score the drawing reader: simulated drawings in, compared with the known 3D piece.

    python tools/fuse_bench.py [tune|check|all] [--today] [--wobble .01] [--stretch .03] [--no-lines] [--drop top]
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

sys.path[:0] = [os.path.join(os.path.dirname(__file__), ".."), os.path.dirname(__file__)]
from fuse_pieces import PIECES, drawings, solid  # noqa: E402
from sketchcad import fuse as F, parts as P  # noqa: E402
from sketchcad.model import View  # noqa: E402


def overlap(field, axes, name):
    """Share of volume in common with the true piece, after fitting its box to ours."""
    a, occ, _ = solid(name)
    inside = np.argwhere(field > 0)
    half = (axes[0][1] - axes[0][0]) / 2
    lo = np.array([axes[k][inside[:, k].min()] for k in range(3)]) - half
    hi = np.array([axes[k][inside[:, k].max()] for k in range(3)]) + half
    t = np.argwhere(occ)
    tlo, thi = a[t.min(0)] - (a[1] - a[0]) / 2, a[t.max(0)] + (a[1] - a[0]) / 2
    q = [np.interp(np.interp(a, [tlo[k], thi[k]], [lo[k], hi[k]], left=-1e9, right=1e9), axes[k], np.arange(len(axes[k])), left=-1, right=len(axes[k])) for k in range(3)]
    got = nd.map_coordinates(field, np.meshgrid(*q, indexing="ij"), order=1, cval=-1) > 0
    d1, d2 = nd.distance_transform_edt(~occ), nd.distance_transform_edt(occ)
    skin = got & ~nd.binary_erosion(got)
    dist = np.where(occ, d2 - .5, d1 - .5)[skin].clip(0).mean() / np.ptp(t, 0).max() * 100
    return (got & occ).sum() / (got | occ).sum(), dist


def run(name, seed=0, today=False, drop=(), res=128, **kw):
    ims = {k: v for k, v in drawings(name, seed=seed, **kw).items() if k not in drop}
    t = time.time()
    ds = {k: P.read_drawing(View("", k, cleanup="auto"), k, im) for k, im in ims.items()}
    r = P.read(ds)
    if today:       # outlines pushed straight through and intersected
        for d in ds.values():
            d.warp = [None, None]
        g = F._Grid(r.size, res)
        f = None
        for k, d in ds.items():
            holes = [i for i, q in d.regions.items() if q.inside]
            sd = np.expand_dims(g.raster(P.outline(d, [i for i in d.regions if i not in holes]), P.AXES[k]), {"front": 1, "side": 0, "top": 2}[k])
            f = sd if f is None else np.minimum(f, sd)
        return (*overlap(f, [g.a[a] for a in "xyz"], name), time.time() - t, r, None)
    m = F.fuse(r, res)
    return (*overlap(m.field, m.axes, name), time.time() - t, r, m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", nargs="?", default="tune")
    ap.add_argument("--today", action="store_true")
    ap.add_argument("--wobble", type=float, default=.01)
    ap.add_argument("--stretch", type=float, default=.03)
    ap.add_argument("--gap", type=int, default=0)
    ap.add_argument("--no-lines", action="store_true")
    ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--brief", action="store_true")
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(n, s) for n, q in PIECES.items() if a.group in ("all", q[2]) for s in range(a.seeds)]
    kw = dict(today=a.today, drop=tuple(a.drop), wobble=a.wobble, stretch=a.stretch, part_lines=not a.no_lines, gap=a.gap)
    with ProcessPoolExecutor(4) as ex:
        res = [ex.submit(run, n, s, **kw) for n, s in jobs]
        rows = {}
        for (n, s), q in zip(jobs, res):
            try:
                iou, dist, t, r, m = q.result()
            except Exception as e:
                iou, dist, t, r, m = 0, 9, 0, None, None
                print(n, s, "FAILED", type(e).__name__, e)
            rows.setdefault(n, []).append((iou, dist, t))
            if m is not None and s == 0 and not a.brief:
                print(f"{n:20s} {iou:.3f} {dist:.2f}% {t:.1f}s  {m.methods}")
    al = [x for v in rows.values() for x in v]
    print("MEAN overlap %.3f, surface off by %.2f%% of size, %.1fs | worst %.3f" % (*np.mean(al, 0), min(x[0] for x in al)))
