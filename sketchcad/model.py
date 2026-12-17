"""Project data: views (images), their role, dimension overlays, and JSON save/load."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

# View kinds and how image axes map to model axes.
# Each entry: (image-right axis, image-up axis, viewing / extrusion axis).
# Model axes: X = width, Y = depth, Z = height.
VIEW_FRAMES = {
    "front": ("X", "Z", "Y"),   # looking along +Y
    "side": ("Y", "Z", "X"),    # right side view, looking along -X
    "top": ("X", "Y", "Z"),     # looking down along -Z
}
SECTION_PLANES = ("front", "side", "top")
VIEW_KINDS = ("front", "side", "top", "section", "detail", "reference")


@dataclass
class Dimension:
    """A dimension drawn on an image: two points in image pixels plus a real value in mm.

    orient: "h" measures only the horizontal pixel distance, "v" only the vertical one,
    "a" (aligned) the straight distance between the points.
    """
    x1: float
    y1: float
    x2: float
    y2: float
    value: float
    orient: str = "h"
    label: str = ""

    def pixel_length(self) -> float:
        if self.orient == "h":
            return abs(self.x2 - self.x1)
        if self.orient == "v":
            return abs(self.y2 - self.y1)
        return ((self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2) ** 0.5


@dataclass
class View:
    image_path: str
    kind: str = "front"
    name: str = ""
    dimensions: list[Dimension] = field(default_factory=list)
    # Crop rectangle in image pixels (x, y, w, h); None = whole image.
    crop: Optional[list[float]] = None
    # For sections: which plane the section lies in, and the revolve axis line (x1, y1, x2, y2).
    section_plane: str = "side"
    axis: Optional[list[float]] = None
    # Section without an axis is extruded through like a normal view of its plane.
    # Outline extraction options.
    threshold: int = 0          # 0 = automatic (Otsu)
    close_gaps: int = 3         # px of gap in strokes to bridge
    holes: bool = True          # even-odd fill: closed curves inside the outline become holes
    smooth: bool = True         # fit splines through outlines instead of polylines
    flip_h: bool = False
    flip_v: bool = False
    use_in_model: bool = True

    def frame(self):
        """(right_axis, up_axis, normal_axis) for this view in model space."""
        key = self.section_plane if self.kind == "section" else self.kind
        return VIEW_FRAMES.get(key)


@dataclass
class Project:
    views: list[View] = field(default_factory=list)
    units: str = "mm"
    path: Optional[str] = None  # where the project file lives (not saved)

    def to_json(self) -> dict:
        base = os.path.dirname(os.path.abspath(self.path)) if self.path else None
        out = {"version": 1, "units": self.units, "views": []}
        for v in self.views:
            d = asdict(v)
            if base:
                try:
                    d["image_path"] = os.path.relpath(v.image_path, base)
                except ValueError:
                    pass
            out["views"].append(d)
        return out

    def save(self, path: str) -> None:
        self.path = path
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(path) as f:
            data = json.load(f)
        base = os.path.dirname(os.path.abspath(path))
        views = []
        for vd in data.get("views", []):
            dims = [Dimension(**d) for d in vd.pop("dimensions", [])]
            ip = vd["image_path"]
            if not os.path.isabs(ip):
                vd["image_path"] = os.path.normpath(os.path.join(base, ip))
            views.append(View(dimensions=dims, **vd))
        return cls(views=views, units=data.get("units", "mm"), path=path)
