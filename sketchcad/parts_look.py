"""How "Drawings to model" shows what it read, for the desktop window and the browser version."""
from __future__ import annotations

import cv2
import numpy as np

TINTS = ["#F2A93B", "#4FA6A8", "#C76BA8", "#8FC35A", "#6D8FE0", "#E4735A", "#B59CE0", "#D9CF6A", "#5FD0A2"]
SHAPE_TEXT = {"auto": "Automatic", "box": "Flat sided", "columns": "Plate or band, edges as drawn",
              "along x": "Rounded, along left-right", "along y": "Rounded, along front-back",
              "along z": "Rounded, along up-down"}
AXIS_TEXT = {"x": "Width (left-right)", "y": "Depth (front-back)", "z": "Height"}


def tint_image(d, reading) -> np.ndarray:
    """RGBA overlay for one drawing: each part in its colour, openings hatched dark."""
    H, W = d.labels.shape
    out = np.zeros((H, W, 4), np.uint8)
    for j, p in enumerate(reading.parts):
        m = np.isin(d.labels, p.seen.get(d.kind, []))
        c = TINTS[j % len(TINTS)]
        out[m] = (*(int(c[i:i + 2], 16) for i in (1, 3, 5)), 120)
    hatch = (np.add.outer(np.arange(H), np.arange(W)) // 5) % 3 == 0
    for o in reading.openings:
        if o.kind == d.kind:
            m = d.labels == o.region
            out[m] = (20, 40, 42, 40 if o.through else 90)
            out[m & hatch] = (20, 40, 42, 150)
    # white seams between areas make the boundaries that were read easy to check
    seam = np.zeros((H, W), bool)
    seam[:-1] |= d.labels[:-1] != d.labels[1:]
    seam[:, :-1] |= d.labels[:, :-1] != d.labels[:, 1:]
    out[cv2.dilate(seam.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 255, 255, 230)
    if d.mirrored[1]:
        out = out[::-1]
    if d.mirrored[0]:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)
