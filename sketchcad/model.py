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

# How a section view becomes 3D.
#   auto     revolve if it has an axis, otherwise extrude through
#   extrude  extrude straight through, like a normal view of its plane
#   revolve  spin the profile 360 degrees around its axis
#   loft     one station of a loft: with an axis, `station` is an angle in degrees around the
#            axis (clockwise from 12 o'clock as seen in the front view); without an axis it is
#            an offset in mm along the plane's normal. All loft sections in the same plane
#            are blended into one body.
SECTION_MODES = ("auto", "extrude", "revolve", "loft")
# Curve fitting for outlines.
#   corners  keeps sharp corners sharp, straight runs straight, smooth curves elsewhere
#   smooth   one smooth closed spline (corners get rounded)
#   lines    straight segments only (follows the pixels most literally)
FIT_MODES = ("corners", "smooth", "lines")
# How profiles are blended between loft stations.
BLEND_MODES = ("catmull-rom", "smoothstep", "linear")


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
    smooth: bool = True         # legacy flag from v0.1; fit="lines" replaces smooth=False
    fit: str = "corners"        # see FIT_MODES
    smoothing: int = 3          # 0..10: how much hand wobble to iron out
    corner_angle: float = 35.0  # degrees of turn that count as a deliberate corner
    section_mode: str = "auto"  # see SECTION_MODES
    station: float = 0.0        # loft position: degrees around the axis, or mm along the normal
    follow_path: bool = True    # around-axis sections: follow the front view's inner outline
    flip_h: bool = False
    flip_v: bool = False
    use_in_model: bool = True

    def effective_section_mode(self) -> str:
        if self.kind != "section":
            return "extrude"
        if self.section_mode == "auto":
            return "revolve" if self.axis else "extrude"
        return self.section_mode

    def frame(self):
        """(right_axis, up_axis, normal_axis) for this view in model space."""
        key = self.section_plane if self.kind == "section" else self.kind
        return VIEW_FRAMES.get(key)


@dataclass
class Settings:
    blend: str = "catmull-rom"     # see BLEND_MODES
    loft_smooth: bool = True       # smooth surface through loft stations (False = ruled/faceted)
    loft_samples: int = 24         # intermediate sections per 360 degrees / per loft
    fillet: float = 0.0            # round every edge of the final model by this radius (mm)
    stl_tolerance: float = 0.01    # mm; smaller = finer STL
    min_area_frac: float = 0.002   # ignore drawn blobs smaller than this fraction of the image


@dataclass
class Project:
    views: list[View] = field(default_factory=list)
    units: str = "mm"
    settings: Settings = field(default_factory=Settings)
    path: Optional[str] = None  # where the project file lives (not saved)

    def to_json(self) -> dict:
        base = os.path.dirname(os.path.abspath(self.path)) if self.path else None
        out = {"version": 2, "units": self.units, "settings": asdict(self.settings), "views": []}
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
        known = set(View.__dataclass_fields__)
        for vd in data.get("views", []):
            vd = {k: v for k, v in vd.items() if k in known}
            dims = [Dimension(**d) for d in vd.pop("dimensions", [])]
            if data.get("version", 1) < 2 and not vd.get("smooth", True):
                vd["fit"] = "lines"
            ip = vd["image_path"]
            if not os.path.isabs(ip):
                vd["image_path"] = os.path.normpath(os.path.join(base, ip))
            views.append(View(dimensions=dims, **vd))
        sknown = set(Settings.__dataclass_fields__)
        settings = Settings(**{k: v for k, v in data.get("settings", {}).items() if k in sknown})
        return cls(views=views, units=data.get("units", "mm"), settings=settings, path=path)
