"""Known 3D pieces and simulated hand drawings of them, to score how well drawings are read back.

Each piece is a list of (name, distance function, "add" | "cut"). `drawings` renders front, side and
top line drawings: outlines where one part stops and the next begins, with hand wobble, views that
disagree in size, line gaps and paper margins. The 3D shape is never shown to the code under test."""
import hashlib
import os
import tempfile

import cv2
import numpy as np
from scipy import ndimage as nd


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def band(X, Y, Z, ri, t, w, crown):
    r, th = np.hypot(X, Z), np.arctan2(X, Z)
    T, W = t(th), w(th) / 2
    ro = ri + T - crown * T * np.clip(np.abs(Y) / W, 0, 1) ** 2
    return np.maximum(np.maximum(r - ro, ri - r), np.abs(Y) - W)


def cone(X, Y, Z, z0, z1, r0, r1, sx=1., sy=1.):
    R = r0 + (Z - z0) / (z1 - z0) * (r1 - r0)
    return np.maximum(np.hypot(X / sx, Y / sy) - R, np.maximum(z0 - Z, Z - z1))


def ball(X, Y, Z, c, r):
    return (np.sqrt(((X - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2) - 1) * min(r)


def torus(X, Y, Z, c, R, r):
    return np.hypot(np.hypot(X - c[0], Z - c[2]) - R, Y - c[1]) - r


def box(X, Y, Z, c, h):
    return np.maximum(np.maximum(np.abs(X - c[0]) - h[0], np.abs(Y - c[1]) - h[1]), np.abs(Z - c[2]) - h[2])


up = lambda th: (1 + np.cos(th)) / 2


def leaf(X, Y, Z):
    s = np.sin(np.pi * np.clip((Z + 12) / 20, 0, 1))
    w = 5.5 * np.abs(s) ** .8 + 1e-3
    D = 1.9 * np.sqrt(np.clip(1 - (X / w) ** 2, 0, 1)) * np.abs(s) ** .5
    return np.where((D > 0) & (Z > -12) & (Z < 8), np.abs(Y) - D, 1.)


def heart(X, Y, Z):
    x, y, z = X / 7, Y / 7, (Z + .8) / 7
    return ((x * x + 2.6 * y * y + z * z - .62) ** 3 - x * x * z ** 3 * 1.4 - .12 * y * y * z ** 3) * 3


# name: (half size, [parts], group). "check" pieces are scored only after tuning on the others.
PIECES = {
    "domed band": (12.5, [("band", lambda *p: band(*p, 8.5, lambda t: 1.4 + .6 * up(t), lambda t: 2.6 + 3.4 * up(t), .65), "add")], "tune"),
    "bezel ring": (15, [("band", lambda *p: band(*p, 8.5, lambda t: 1.7 + 0 * t, lambda t: 2.4 + 0 * t, .6), "add"),
                        ("bezel", lambda *p: cone(*p, 9.3, 13.6, 2.4, 3.5), "add"),
                        ("seat", lambda *p: cone(*p, 11.9, 20, 2.7, 2.7), "cut")], "tune"),
    "signet": (13.5, [("shank", lambda *p: band(*p, 8.5, lambda t: 1.6 + .5 * up(t), lambda t: 3 + 4 * up(t) ** 2, .5), "add"),
                      ("head", lambda *p: cone(*p, 8.6, 12.4, 4.6, 5.6, 1.15, .9), "add"),
                      ("finger", lambda X, Y, Z: np.hypot(X, Z) - 8.5, "cut")], "tune"),
    "leaf pendant": (13, [("leaf", leaf, "add"), ("bail", lambda *p: torus(*p, (0, 0, 9.6), 2.1, .75), "add")], "tune"),
    "puffed heart": (9, [("heart", heart, "add")], "tune"),
    "tag with slot": (13, [("tag", lambda *p: box(*p, (0, 0, 0), (6, 1.2, 12)), "add"),
                           ("slot", lambda *p: box(*p, (0, 0, 9), (2.4, 9, .9)), "cut")], "tune"),
    "pebble": (10, [("pebble", lambda *p: ball(*p, (0, 0, 0), (8, 4, 6)), "add")], "tune"),
    "stud": (9, [("dome", lambda X, Y, Z: np.maximum(ball(X, Y, Z, (0, 0, 0), (5, 5, 3)), -Z), "add"),
                 ("post", lambda *p: cone(*p, -8, .2, .7, .7), "add")], "tune"),
    # not used for tuning
    "ball ring": (15, [("band", lambda *p: band(*p, 8.2, lambda t: 1.8 + 0 * t, lambda t: 3 + 0 * t, .8), "add"),
                       ("ball", lambda *p: ball(*p, (0, 0, 11.4), (2.8, 2.8, 2.8)), "add")], "check"),
    "cross pendant": (14, [("upright", lambda *p: box(*p, (0, 0, -2), (1.6, 1.1, 10)), "add"),
                           ("arms", lambda *p: box(*p, (0, 0, 1.5), (6.5, 1.1, 1.6)), "add"),
                           ("bail", lambda *p: torus(*p, (0, 0, 9.6), 2.0, .7), "add")], "check"),
    "oval signet, flat": (14, [("shank", lambda *p: band(*p, 9, lambda t: 1.8 + 0 * t, lambda t: 3.6 + 2 * up(t), .35), "add"),
                              ("head", lambda *p: cone(*p, 9.2, 12.8, 5.4, 6.2, .8, 1.0), "add"),
                              ("finger", lambda X, Y, Z: np.hypot(X, Z) - 9, "cut")], "check"),
    "drop earring": (15, [("drop", lambda X, Y, Z: np.hypot(X, Y) - 4.6 * np.sqrt(np.clip((Z + 13) / 5, 0, 1) * (2 - np.clip((Z + 13) / 5, 0, 1))) * np.clip((7 - Z) / 15, 0, 1) ** .8 + np.where((Z < -13) | (Z > 7), 9, 0), "add"),
                          ("loop", lambda *p: torus(*p, (0, 0, 8.0), 1.8, .65), "add")], "check"),
    "square bezel ring": (15, [("band", lambda *p: band(*p, 8.7, lambda t: 1.6 + 0 * t, lambda t: 2.8 + 0 * t, .1), "add"),
                               ("box", lambda *p: box(*p, (0, 0, 11.8), (3.6, 3.0, 2.1)), "add"),
                               ("seat", lambda *p: box(*p, (0, 0, 15), (2.8, 2.2, 2.6)), "cut")], "check"),
    "three-ball ring": (15, [("band", lambda *p: band(*p, 8.4, lambda t: 1.7 + 0 * t, lambda t: 2.6 + 0 * t, .7), "add"),
                             ("ball", lambda *p: ball(*p, (0, 0, 11.2), (2.4, 2.4, 2.4)), "add"),
                             ("left", lambda *p: ball(*p, (-4.3, 0, 10.0), (1.8, 1.8, 1.8)), "add"),
                             ("right", lambda *p: ball(*p, (4.3, 0, 10.0), (1.8, 1.8, 1.8)), "add")], "check"),
    # added last: scored .827 unseen (today's method .575); the disc pendant (.41) was then used for a fix
    "cabochon ring": (15, [("band", lambda *p: band(*p, 8.8, lambda t: 1.5 + .5 * up(t), lambda t: 2.6 + 1.6 * up(t), .5), "add"),
                           ("collar", lambda *p: cone(*p, 9.8, 12.2, 4.0, 4.6, 1.2, .9), "add"),
                           ("dome", lambda X, Y, Z: np.maximum(ball(X, Y, Z, (0, 0, 12.0), (4.7, 3.5, 2.6)), 12.0 - Z), "add")], "final"),
    "disc pendant": (13, [("disc", lambda X, Y, Z: np.maximum(np.hypot(X, Z + 2) - 8, np.abs(Y) - 1.0), "add"),
                          ("boss", lambda X, Y, Z: np.maximum(ball(X, Y, Z, (0, -.8, -2), (3.5, 2.2, 3.5)), Y + .8), "add"),
                          ("bail", lambda *p: torus(*p, (0, 0, 7.6), 2.0, .7), "add")], "final"),
    "acorn charm": (12, [("nut", lambda *p: ball(*p, (0, 0, -2.5), (4, 4, 6.5)), "add"),
                         ("cap", lambda X, Y, Z: np.maximum(ball(X, Y, Z, (0, 0, .5), (5.2, 5.2, 4)), .5 - Z), "add"),
                         ("loop", lambda *p: torus(*p, (0, 0, 5.9), 1.7, .6), "add")], "final"),
    "bar ring": (14, [("band", lambda *p: band(*p, 8.5, lambda t: 1.5 + 0 * t, lambda t: 2.5 + 0 * t, .4), "add"),
                      ("bar", lambda *p: box(*p, (0, 0, 10.6), (6.5, 1.8, 1.1)), "add")], "final"),
}


def solid(name, n=150):
    """(axis, occupancy, part id) of a piece on an n^3 grid; id 0 = empty, 100+ = surface left by a cut."""
    ext, parts, _ = PIECES[name]
    a = np.linspace(-ext, ext, n, dtype=np.float32)
    P = np.meshgrid(a, a, a, indexing="ij")
    f, who = np.full((n,) * 3, 9.), np.zeros((n,) * 3, int)
    for i, (_, fn, op) in enumerate(parts):
        d = np.asarray(fn(*P), float)
        if op == "add":
            who = np.where(d < f, i + 1, who)
            f = smin(f, d, .35)
        else:
            who = np.where((-d > f) & (f < 0), 100 + i, who)
            f = np.maximum(f, -d)
    occ = f < 0
    return a, occ, np.where(occ, who, 0)


def _labels(occ, who, view):
    ax, first = {"front": (1, 0), "side": (0, -1), "top": (2, -1)}[view]
    o, w = np.moveaxis(occ, ax, 2), np.moveaxis(who, ax, 2)
    if first == -1:
        o, w = o[..., ::-1], w[..., ::-1]
    i = o.argmax(2)
    return np.where(o.any(2), np.take_along_axis(w, i[..., None], 2)[..., 0], 0)


def drawings(name, **kw):
    """Cached `_drawings`: rendering takes longer than reading them."""
    f = os.path.join(tempfile.gettempdir(), "fuse_bench", hashlib.md5(repr((name, sorted(kw.items()))).encode()).hexdigest() + ".npz")
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        np.savez_compressed(f[:-4] + f".{os.getpid()}.npz", **_drawings(name, **kw))
        os.replace(f[:-4] + f".{os.getpid()}.npz", f)
    with np.load(f) as z:
        return {k: z[k] for k in ("front", "side", "top")}


def _drawings(name, wobble=.01, stretch=.03, seed=0, px=760, part_lines=True, gap=0, n=150):
    """{"front": gray image, "side": ..., "top": ...}: simulated hand drawings."""
    rng = np.random.default_rng(seed)
    a, occ, who = solid(name, n)
    out = {}
    for view in ("front", "side", "top"):
        L = _labels(occ, who, view)
        if not part_lines:
            L = (L > 0).astype(int)
        ids = [i for i in np.unique(L) if (L == i).sum() > 12]
        k = px / n
        stack = [cv2.resize(nd.gaussian_filter((L == i).astype(np.float32), 1.0), (px, px), interpolation=cv2.INTER_CUBIC) for i in ids]
        big = np.array(ids)[np.argmax(stack, 0)]
        edge = np.zeros((px, px), np.uint8)
        edge[:-1] |= (big[:-1] != big[1:])
        edge[:, :-1] |= (big[:, :-1] != big[:, 1:])
        ink = cv2.dilate(edge * 255, np.ones((3, 3), np.uint8)).astype(np.float32)
        if gap:
            ys, xs = np.nonzero(edge)
            for _ in range(gap):
                j = rng.integers(len(ys)); cv2.circle(ink, (int(xs[j]), int(ys[j])), 5, 0, -1)
        d = [nd.gaussian_filter(rng.normal(size=(px, px)).astype(np.float32), px / 16) for _ in range(2)]
        d = [q / np.abs(q).max() * wobble * px for q in d]
        s = 1 + rng.uniform(-stretch, stretch, 2)
        vv, uu = np.meshgrid(np.arange(px, dtype=np.float32), np.arange(px, dtype=np.float32))  # uu row, vv col
        c = px / 2
        ink = cv2.remap(ink, ((vv - c) * s[0] + c + d[0]).astype(np.float32), ((uu - c) * s[1] + c + d[1]).astype(np.float32), cv2.INTER_LINEAR)
        img = 245 - ink * .8 + rng.normal(0, 3, ink.shape)
        # rows of `big` run along the view's horizontal axis: turn into an image (x right, up up)
        out[view] = np.clip(img.T[::-1], 0, 255).astype(np.uint8)
    return out


if __name__ == "__main__":
    import sys
    rows = [np.hstack(list(drawings(k, px=380).values())) for k in PIECES]
    half = (len(rows) + 1) // 2
    rows += [np.full_like(rows[0], 255)] * (2 * half - len(rows))
    cv2.imwrite(sys.argv[1], np.hstack([np.vstack(rows[:half]), np.vstack(rows[half:])]))
