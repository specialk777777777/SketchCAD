"""Lining drawings up with each other, without any Qt.

Every drawing the model uses gets a frame: its pixel <-> mm maps and origin, exactly as the build
uses them. With two frames, one drawing can be shown on another to scale: straight on top when both
show the same plane, or beside it like a drafting sheet (third-angle projection) when they share one
axis, so edges run across from view to view.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import BuildError, PreparedView, _sizes_axis, geometry_views, prepare
from .model import Project, View
from .silhouette import load_gray, view_ink

PLACEMENTS = ("beside", "on top")
# (plane of the current drawing, plane of the other) -> which side it sits on ("right" / "up" / ...)
# and which way its free axis runs, for a third-angle sheet: the top view above the front, the right
# side view to the right of the front, each edge next to the edge it folds from.
_SHEET = {("front", "side"): (0, +1, +1), ("front", "top"): (1, +1, +1),
          ("side", "front"): (0, -1, +1), ("side", "top"): (1, +1, -1),
          ("top", "front"): (1, -1, +1), ("top", "side"): (0, +1, -1)}


def plane(v: View) -> str:
    return v.section_plane if v.kind in ("section", "path") else v.kind


@dataclass
class Frame:
    """One drawing's place in the model: image pixels <-> mm from the origin."""
    pv: PreparedView
    provisional: bool = False      # no size is known yet: proportions only, the mm mean nothing
    lo: np.ndarray = field(init=False)   # outline extents, mm from the origin (u, v)
    hi: np.ndarray = field(init=False)

    def __post_init__(self):
        pts = np.concatenate([o for o, _ in self.pv.outlines_mm])
        self.lo, self.hi = pts.min(0), pts.max(0)

    @property
    def view(self) -> View:
        return self.pv.view

    @property
    def axes(self) -> tuple[str, str]:
        return self.pv.frame[:2]

    def to_mm(self, pts) -> np.ndarray:
        return self.pv.to_mm(pts)

    def to_px(self, pts_mm) -> np.ndarray:
        p = np.asarray(pts_mm, float).reshape(-1, 2)
        return np.stack([self.x_px(p[:, 0]), self.y_px(p[:, 1])], 1)

    def x_px(self, u) -> np.ndarray:
        """Image x of a horizontal position in mm."""
        x = self.pv.umap.inverse(np.asarray(u, float) + self.pv.center[0])
        return self.pv.shape_px[1] - x if self.view.flip_h else x

    def y_px(self, v) -> np.ndarray:
        """Image y of a vertical position in mm."""
        y = self.pv.vmap.inverse(np.asarray(v, float) + self.pv.center[1])
        return y if self.view.flip_v else self.pv.shape_px[0] - y

    def mm_per_px(self) -> tuple[float, float]:
        return self.pv.umap.mean_scale(), self.pv.vmap.mean_scale()

    def sizes(self, col: int) -> bool:
        return _sizes_axis(self.pv, col)

    def size(self) -> float:
        return float((self.hi - self.lo).max())


def frames(project: Project) -> dict[str, Frame]:
    """A frame for every drawing that can be read, sized together step by step like the build. If no
    size is known anywhere yet the frames are provisional: right in proportion, not in mm."""
    out: dict[str, Frame] = {}
    base = project.base_view()
    for st in project.steps:
        views = geometry_views(project, st)
        if not views:
            continue
        try:
            preps = _prepare(project, views)
        except BuildError:
            # Something in this step can't be read: size what can be, each with the base drawing.
            preps = []
            for v in views:
                with_base = [base, v] if base is not None and base in views and base is not v else [v]
                for group in (with_base, [v]):
                    try:
                        preps.append(next(x for x in _prepare(project, group) if x[0].view is v))
                        break
                    except BuildError:
                        continue
        for pv, prov in preps:
            out[pv.view.id] = Frame(pv, prov)
    return out


def _prepare(project: Project, views: list[View]) -> list[tuple[PreparedView, bool]]:
    try:
        return [(pv, False) for pv in prepare(project, views)]
    except BuildError:
        return [(pv, True) for pv in prepare(project, views, fallback_scale=0.05)]


# ----------------------------------------------------------------------------- comparing two drawings
def shared_axes(a: Frame, b: Frame) -> list[tuple[str, int, int]]:
    """[(axis letter, column in a, column in b)] for the model axes both drawings show."""
    return [(ax, i, b.axes.index(ax)) for i, ax in enumerate(a.axes) if ax in b.axes]


@dataclass
class Match:
    axis: str
    size_a: float
    size_b: float
    shift: float      # mm the middle of a's outline is away from b's

    def ok(self) -> bool:
        s = max(self.size_a, self.size_b, 1e-9)
        return abs(self.size_a - self.size_b) <= 0.02 * s and abs(self.shift) <= 0.01 * s

    def text(self) -> str:
        if self.ok():
            return f"{self.axis} lines up ({self.size_a:.4g} mm)"
        bits = []
        s = max(self.size_a, self.size_b, 1e-9)
        if abs(self.size_a - self.size_b) > 0.02 * s:
            bits.append(f"{self.size_a:.4g} here, {self.size_b:.4g} there")
        if abs(self.shift) > 0.01 * s:
            bits.append(f"{abs(self.shift):.3g} mm out of line")
        return f"{self.axis}: " + ", ".join(bits)


def compare(cur: Frame, ref: Frame) -> list[Match]:
    out = []
    for ax, i, j in shared_axes(cur, ref):
        if cur.sizes(i) and ref.sizes(j):
            out.append(Match(ax, float(cur.hi[i] - cur.lo[i]), float(ref.hi[j] - ref.lo[j]),
                             float(cur.hi[i] + cur.lo[i] - ref.hi[j] - ref.lo[j]) / 2))
    return out


def aligned_origin(cur: Frame, ref: Frame, other: tuple[float, float] | None = None) -> list[float] | None:
    """The point on the current drawing that is the reference drawing's origin: outlines matched
    along the axes both show. The remaining direction comes from `other` (pixels), else from the
    origin the drawing has now (the middle of the outline if none). None if they share no axis."""
    at = [0.0, 0.0]
    if other is not None:
        at = list(cur.to_mm([other])[0])
    hit = False
    for _, i, j in shared_axes(cur, ref):
        if cur.sizes(i) and ref.sizes(j):
            at[i] = float(cur.lo[i] + cur.hi[i] - ref.lo[j] - ref.hi[j]) / 2
            hit = True
    if not hit:
        return None
    return [float(x) for x in cur.to_px([at])[0]]


def guides(cur: Frame, ref: Frame) -> list[tuple[str, float, str]]:
    """The other drawing's edges carried across onto this one: [("x" or "y", pixel, label)]. "x" is
    an upright line at that image x."""
    out = []
    name = ref.view.name or ref.view.kind
    for ax, i, j in shared_axes(cur, ref):
        marks = [(float(ref.lo[j]), f"{name} {ax} min"), (float(ref.hi[j]), f"{name} {ax} max")]
        holes = [h for _, hs in ref.pv.outlines_mm for h in hs]
        for h in sorted(holes, key=lambda h: -float(np.ptp(h[:, j])))[:3]:
            marks += [(float(h[:, j].min()), f"{name} hole edge"), (float(h[:, j].max()), f"{name} hole edge")]
        seen: list[float] = []
        for mm, label in marks:
            if any(abs(mm - s) < 1e-3 * ref.size() for s in seen):
                continue
            seen.append(mm)
            px = cur.x_px([mm]) if i == 0 else cur.y_px([mm])
            out.append(("x" if i == 0 else "y", float(px[0]), label))
    return out


# ----------------------------------------------------------------------------- drawing one on another
@dataclass
class Ghost:
    """Another drawing's ink warped into this drawing's pixels."""
    alpha: np.ndarray            # uint8, ink strength
    x: float                     # where its top left corner lies on this drawing
    y: float
    scale: float                 # pixels of this drawing per ghost pixel
    placed: str                  # "on top" or "beside"


def ghost(cur: Frame, ref: Frame, placement: str = "beside", max_px: int = 1600,
          ink: tuple[np.ndarray, float] | None = None) -> Ghost | None:
    same = cur.axes == ref.axes
    beside = placement == "beside" and not same
    # for each of the reference's axes: which direction here it runs along, its sign and shift
    col_of = {ax: i for i, ax in enumerate(cur.axes)}
    run = [None, None]
    free = None
    for j, ax in enumerate(ref.axes):
        if ax in col_of:
            run[j] = (col_of[ax], 1.0, 0.0)
        else:
            free = j
    if free is not None:
        i = 1 - run[1 - free][0]
        side, sign = 0, 1
        if (plane(cur.view), plane(ref.view)) in _SHEET:
            _, side, sign = _SHEET[(plane(cur.view), plane(ref.view))]
        if beside and side:
            gap = 0.12 * max(cur.size(), ref.size())
            ends = sorted((sign * ref.lo[free], sign * ref.hi[free]))
            shift = cur.hi[i] + gap - ends[0] if side > 0 else cur.lo[i] - gap - ends[1]
        else:
            shift = 0.0
        run[free] = (i, float(sign), float(shift))
    # the reference outline's box, plus a margin for lines around it, in this drawing's mm
    m = 0.06 * ref.size()
    lo, hi = [0.0, 0.0], [0.0, 0.0]
    for j in (0, 1):
        i, sign, shift = run[j]
        ends = sorted((sign * (ref.lo[j] - m) + shift, sign * (ref.hi[j] + m) + shift))
        lo[i], hi[i] = ends
    c = cur.to_px([lo, hi])
    x0, x1 = sorted(c[:, 0])
    y0, y1 = sorted(c[:, 1])
    w, h = x1 - x0, y1 - y0
    if not (w > 1 and h > 1 and math.isfinite(w * h)):
        return None
    k = max(1.0, max(w, h) / max_px)
    xs = x0 + (np.arange(max(2, int(w / k))) + 0.5) * k
    ys = y0 + (np.arange(max(2, int(h / k))) + 0.5) * k
    here = (cur.to_mm(np.stack([xs, np.zeros_like(xs)], 1))[:, 0],
            cur.to_mm(np.stack([np.zeros_like(ys), ys], 1))[:, 1])
    pos = []
    for j in (0, 1):
        i, sign, shift = run[j]
        mm = (here[i] - shift) * sign
        px = ref.x_px(mm) if j == 0 else ref.y_px(mm)
        pos.append(np.tile(px, (len(ys), 1)) if i == 0 else np.tile(px[:, None], (1, len(xs))))
    if ink is None:
        ink = view_ink(ref.view, load_gray(ref.view.image_path))
    img, f = ink
    # thin strokes would drop out when the ghost is much smaller than the drawing it came from
    shrink = f * abs(float(np.median(np.diff(ref.x_px(np.array([0.0, k * cur.mm_per_px()[0]]))))))
    if shrink > 1.5:
        img = cv2.dilate(img, np.ones((int(shrink),) * 2, np.uint8))
    a = cv2.remap(img, (pos[0] * f).astype(np.float32), (pos[1] * f).astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return Ghost(a, float(x0), float(y0), float(k), "beside" if beside else "on top")


# ----------------------------------------------------------------------------- grid
def nice(x: float) -> float:
    """The nearest 1, 2 or 5 times a power of ten."""
    if not x > 0 or not math.isfinite(x):
        return 1.0
    mag = 10.0 ** math.floor(math.log10(x))
    return min((m * mag for m in (1, 2, 5, 10)), key=lambda v: abs(math.log(v / x)))


def grid_step(project: Project, fr: dict[str, Frame]) -> float:
    """mm between main grid lines: as set, else about twenty squares across the item."""
    w = project.workspace
    if w.grid > 0:
        return w.grid
    if w.item_size > 0:
        return nice(w.item_size / 20)
    base = project.base_view()
    f = fr.get(base.id) if base is not None else None
    f = f or next(iter(fr.values()), None)
    return nice(f.size() / 20) if f is not None and not f.provisional else 1.0


def visible_grid(step: float, subdivisions: int, screen_px_per_mm: float) -> tuple[float, float]:
    """(main, fine) spacing in mm to draw at this zoom: subdivisions show once they're 7 screen px
    apart, and main lines thin out (x2, x5, x10...) when closer than 9."""
    main = step
    while main * screen_px_per_mm < 9 and main < 1e9:
        main = nice(main * 2.1)
    fine = step / max(1, subdivisions)
    return main, fine if main == step and fine * screen_px_per_mm >= 7 else main


def accuracy_for(size: float) -> float:
    """STL accuracy (mm) that suits an item this big: 0.01 mm for jewellery, coarser for big parts."""
    return float(min(5.0, max(0.002, nice(size / 15000)))) if size > 200 or size < 5 else 0.01
