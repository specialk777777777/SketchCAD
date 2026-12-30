"""Contact sheet: simulated drawings, then the model read from them, from two sides.
    python tools/fuse_look.py out.png "bezel ring" signet ..."""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as nd

sys.path[:0] = [os.path.join(os.path.dirname(__file__), ".."), os.path.dirname(__file__)]


def shade(field, axes, turn=(35, 25), px=380, colour=(120, 190, 235)):
    """Quick picture of a distance field. turn: degrees round z, degrees from above."""
    a, b = np.radians(turn[0]), np.radians(turn[1])
    right = np.array([np.cos(a), np.sin(a), 0])
    fwd = np.array([-np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), -np.sin(b)])
    upv = np.cross(right, fwd)
    h = axes[0][1] - axes[0][0]
    c = np.array([(q[0] + q[-1]) / 2 for q in axes])
    R = max(q[-1] - q[0] for q in axes) * .62
    s = np.linspace(-R, R, px)
    U, V = np.meshgrid(s, -s)
    base = c + U[..., None] * right + V[..., None] * upv - fwd * R * 1.5
    f0 = np.array([q[0] for q in axes])
    f = nd.gaussian_filter(np.clip(field, -3 * h, 3 * h), .8)
    t, hit = np.zeros((px, px)), np.zeros((px, px), bool)
    prev = np.full((px, px), -1.)
    for d in np.arange(0, 3 * R, h * .8):
        p = ((base + d * fwd - f0) / h).transpose(2, 0, 1)
        v = nd.map_coordinates(f, p, order=1, cval=-3 * h)
        new = ~hit & (v > 0)
        t[new] = d - h * .8 * (v / np.maximum(v - prev, 1e-9))[new]
        hit |= new
        prev = v
    p = ((base + t[..., None] * fwd - f0) / h).transpose(2, 0, 1)
    n = -np.stack([nd.map_coordinates(g, p, order=1) for g in np.gradient(f)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    L = np.array([-.4, -.6, .7]) @ np.array([right, fwd, upv]); L /= np.linalg.norm(L)
    k = .3 + .6 * np.clip(n @ L, 0, 1) + .5 * np.clip(n @ ((L - fwd) / np.linalg.norm(L - fwd)), 0, 1) ** 40
    img = np.where(hit[..., None], np.clip(np.array(colour) * k[..., None] * 1.1, 0, 255), 250)
    return img.astype(np.uint8)


if __name__ == "__main__":
    from fuse_bench import run
    from fuse_pieces import drawings
    from concurrent.futures import ProcessPoolExecutor

    def one(name):
        iou, dist, t, r, m = run(name)
        row = [cv2.cvtColor(cv2.resize(i, (300, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR) for i in drawings(name).values()]
        row += [shade(m.field, m.axes, v, 300) for v in ((35, 25), (90, 5), (-20, 60))]
        cv2.putText(row[3], f"{name} {iou:.2f}", (6, 18), 0, .5, (90, 60, 0), 1)
        print(name, m.methods, {k: round(v, 3) for k, v in m.off.items()}, m.notes)
        return np.hstack(row)
    with ProcessPoolExecutor(4) as ex:
        cv2.imwrite(sys.argv[1], np.vstack(list(ex.map(one, sys.argv[2:]))))
