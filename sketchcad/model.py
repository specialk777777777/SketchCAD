"""Project data: views (images), their role, dimension overlays, and JSON save/load."""
from __future__ import annotations

import json
import os
import uuid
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
BASE_KINDS = ("front", "side", "top", "section")   # what can be the base drawing
SECTION_PLANES = ("front", "side", "top")
VIEW_KINDS = ("front", "side", "top", "section", "path", "detail", "reference")

# How a section view becomes 3D.
#   auto     revolve if it has an axis, otherwise extrude through
#   extrude  extrude straight through, like a normal view of its plane
#   revolve  spin the profile 360 degrees around its axis
#   loft     one station of a loft: with an axis, `station` is an angle in degrees around the
#            axis (clockwise from 12 o'clock as seen in the front view); without an axis it is
#            an offset in mm along the plane's normal. All loft sections in the same plane
#            are blended into one body.
#   sweep    a profile carried along a path drawing (see sweep.py); `station` is % along the path
RAIL_FITS = ("stretch", "uniform")
SECTION_MODES = ("auto", "extrude", "revolve", "loft", "sweep")
# Curve fitting for outlines.
#   corners  keeps sharp corners sharp, straight runs straight, smooth curves elsewhere
#   smooth   one smooth closed spline (corners get rounded)
#   lines    straight segments only (follows the pixels most literally)
FIT_MODES = ("corners", "smooth", "lines")
# Mirror symmetry for a hand drawing: the two halves are averaged so hand wobble cancels and the
# outline comes out exactly symmetric. The mirror line goes through the drawing's origin if one is
# marked, otherwise through the middle of the outline.
SYMMETRY_MODES = ("none", "left-right", "top-bottom", "both")
# How profiles are blended between loft stations.
BLEND_MODES = ("catmull-rom", "smoothstep", "linear")
# How a step combines with the model built so far.
STEP_OPS = ("add", "cut", "intersect")
# Copies of a step's body: none, evenly around a model axis through the origin, along a path drawing,
# in a straight row (centred on where it was drawn), or the body plus its mirror image across the
# plane through the origin that is square to that axis (mirror X flips left and right).
REPEAT_MODES = ("none", "around X", "around Y", "around Z", "along path", "row along X", "row along Y",
                "row along Z", "mirror X", "mirror Y", "mirror Z")
# Dimension kinds:
#   h  horizontal distance between the two points       v  vertical distance
#   a  straight (aligned) distance                      d  diameter: points on opposite sides
#   r  radius: point 1 = centre, point 2 = on the arc   ang  angle in degrees at point 1,
#                                                              between point 2 and point 3
DIM_KINDS = ("h", "v", "a", "d", "r", "ang")


def new_id() -> str:
    return uuid.uuid4().hex[:8]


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
    x3: float = 0.0     # third point, angle dimensions only
    y3: float = 0.0

    def pixel_length(self) -> float:
        """Pixel length that corresponds to `value` (not meaningful for angles)."""
        if self.orient == "h":
            return abs(self.x2 - self.x1)
        if self.orient == "v":
            return abs(self.y2 - self.y1)
        if self.orient == "ang":
            return 0.0
        return ((self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2) ** 0.5

    def text(self) -> str:
        pre = {"d": "Ø", "r": "R"}.get(self.orient, "")
        post = "°" if self.orient == "ang" else ""
        return f"{pre}{self.value:g}{post}" + (f"  {self.label}" if self.label else "")


RELIEF_MAPPINGS = ("project", "wrap")


@dataclass
class Relief:
    """A depth map laid over a drawing and put onto the model. White is high: the surface moves
    by offset + height * brightness (mm), so with offset 0 black stays on the surface and white
    rises by `height`; a negative offset sinks the dark parts in (engraving).

    mapping "project": straight along the drawing's viewing direction. "wrap": around a band
    whose axis lies in the drawing; distance across the drawing becomes distance around the
    band, and heights go along the radius."""
    image_path: str
    x: float = 0.0            # centre of the depth map on the drawing (drawing pixels)
    y: float = 0.0
    scale: float = 1.0        # drawing pixels per depth-map pixel
    rotation: float = 0.0     # degrees, counter-clockwise on screen
    height: float = 0.3       # mm from black to white
    offset: float = 0.0       # mm: where black sits relative to the surface (- = below)
    invert: bool = False      # treat dark as high
    blur: float = 0.0         # depth-map pixels of smoothing
    resolution: float = 0.03  # mm between relief samples
    from_back: bool = False   # project onto the far side instead (wrap: the inside of the band)
    mapping: str = "project"  # see RELIEF_MAPPINGS
    wrap_axis: str = "auto"   # wrap: "auto" (the finger hole's axis) or "X" / "Y" / "Z"
    repeat: int = 0           # wrap: 0 = as placed; N = N copies all the way around, fitted exactly
    along_normal: bool = False  # push heights out along the surface normal, not the projection line
    pierce: float = 0.0       # 0 = off; where the map is darker than this (0..1), cut right through
    # "final": onto the finished model, after every step is merged (and edges rounded);
    # "step": right after its own step, so later steps (cuts, add-ons) act on the relief.
    stage: str = "final"
    applied: bool = False     # placed and confirmed: used by the build
    enabled: bool = True
    opacity: float = 0.5      # overlay transparency on screen
    name: str = ""
    id: str = field(default_factory=new_id)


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
    # Messy sketches (see cleanup.py): "auto" ignores smudges, shadows and paper ruling, merges lines
    # gone over several times and joins breaks; "strong" reaches further; "off" reads the ink literally.
    cleanup: str = "auto"
    drop_colour: bool = False   # ignore coloured marks (notes in red, blue ruling): keep pencil and black
    # Hand touch-ups on top of the photo, which itself stays as it is:
    # [["erase" | "draw", radius, [x, y, x, y, ...]], ["flip", 0, [x, y]], ...] in image pixels
    touch: list = field(default_factory=list)
    holes: bool = True          # even-odd fill: closed curves inside the outline become holes
    smooth: bool = True         # legacy flag from v0.1; fit="lines" replaces smooth=False
    fit: str = "corners"        # see FIT_MODES
    smoothing: int = 3          # 0..10: how much hand wobble to iron out
    corner_angle: float = 35.0  # degrees of turn that count as a deliberate corner
    snap: bool = True           # near-straight runs become exact lines, near-round loops exact circles/ellipses
    symmetry: str = "none"      # see SYMMETRY_MODES
    section_mode: str = "auto"  # see SECTION_MODES
    station: float = 0.0        # loft position: degrees around the axis, or mm along the normal
    follow_path: bool = True    # around-axis sections: follow the front view's inner outline
    flip_h: bool = False
    flip_v: bool = False
    use_in_model: bool = True
    # Steps and links
    id: str = field(default_factory=new_id)
    step: str = ""              # id of the Step this view belongs to ("" = first step)
    parent: Optional[str] = None  # id of the view this section/detail is marked on
    # Marker on the parent view, in the parent's image pixels:
    #   section: cutting line [x1, y1, x2, y2]; detail: circle [cx, cy, r]
    marker: Optional[list[float]] = None
    # Detail views: the circle on this image that matches the parent's detail circle [cx, cy, r]
    boundary: Optional[list[float]] = None
    # Model origin (0, 0) in this image, [x, y] pixels; None = centre of the outline
    origin: Optional[list[float]] = None
    reliefs: list[Relief] = field(default_factory=list)
    # Path drawings (kind "path"): the swept profile turns by `twist` degrees over the whole path
    # and ends at `taper` % of its size (a closed path: at the far side, halfway round).
    twist: float = 0.0
    taper: float = 100.0
    # ... and can climb out of its plane: a closed path goes round `turns` times (a coil), the path
    # rises `rise` mm along the plane's normal from start to end, and `height_graph` (the id of
    # another path drawing, read left to right as height along the path) lifts it by any profile.
    turns: float = 1.0
    rise: float = 0.0
    height_graph: str = ""
    # Two-rail sweeps. A path drawn as two lines (rails) has its centre line halfway between them,
    # and the profile is fitted between the rails at every station: its bottom on one rail, its
    # top on the other (the inside and outside of a band, so its thickness follows the drawing).
    # `width_rails` (the id of another path drawing with two lines, or one closed outline, read
    # left to right along the path) sets the profile's width the same way. `rail_fit`: "stretch"
    # fits only the railed direction(s); "uniform" scales the whole profile with the rails.
    width_rails: str = ""
    rail_fit: str = "stretch"
    # Front / side / top views: puff the outline into a rounded body `puff` mm thick at its
    # thickest (see puff.py): profile "full", "soft" or "rim", over an edge `puff_edge` mm wide
    # (0 = all the way to the middle), on "both" sides or the "front" only (flat back).
    puff: float = 0.0
    puff_profile: str = "full"
    puff_edge: float = 0.0
    puff_side: str = "both"
    # Sections that revolve: how far round (degrees), centred on where the profile is drawn.
    revolve_angle: float = 360.0
    # The drawing's own scale, for what its dimensions don't cover: mm per image pixel (0 = follow
    # the base drawing). A scale line [x1, y1, x2, y2, mm] drawn over something of known size
    # (a ruler or coin in the photo, a scale bar) sets it instead.
    scale: float = 0.0
    scale_line: Optional[list[float]] = None

    def px_scale(self) -> float:
        """mm per pixel from the scale line or typed scale; 0 if the drawing has neither."""
        if self.scale_line:
            x1, y1, x2, y2, mm = self.scale_line
            length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            if length > 0 and mm > 0:
                return mm / length
        return max(0.0, self.scale)

    def effective_section_mode(self) -> str:
        if self.kind == "path":
            return "path"
        if self.kind != "section":
            return "extrude"
        if self.section_mode == "auto":
            return "revolve" if self.axis else "extrude"
        return self.section_mode

    def frame(self):
        """(right_axis, up_axis, normal_axis) for this view in model space."""
        key = self.section_plane if self.kind in ("section", "path") else self.kind
        return VIEW_FRAMES.get(key)


STONE_CUTS = ("round", "oval", "princess", "emerald", "cushion", "pear", "marquise", "cabochon")
STONE_SETTINGS = ("prong", "bezel", "flush", "beads")


@dataclass
class Stone:
    """A gemstone and its setting, made from sizes instead of drawings (see stones.py). The stone
    faces +Z above the step's origin; the step's turn, move and repeat place it (and its copies)."""
    cut: str = "round"          # see STONE_CUTS
    length: float = 5.0         # mm along X (round: the diameter)
    width: float = 5.0          # mm along Y (ignored for round and princess)
    gem: str = "diamond"        # see stones.GEMS: colour and carat weight
    setting: str = "prong"      # see STONE_SETTINGS
    prongs: int = 4
    wire: float = 0.0           # prong / bead thickness, mm (0 = from the stone's size)
    wall: float = 0.0           # bezel wall, mm (0 = from the stone's size)
    sit: bool = True            # find the model's surface under the stone and stand on it
    lift: Optional[float] = None  # mm from that surface up to the girdle (None = what the setting needs)
    clearance: float = 0.03     # mm of play round the stone
    hole: float = 0.0           # mm: drill through behind the stone (light, cleaning, less metal)


@dataclass
class Step:
    """One step of the build. Its views make a body, which is added to, cut from or intersected
    with everything built by the steps before it. offset moves the body (mm)."""
    name: str = "Body"
    op: str = "add"
    enabled: bool = True
    offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    id: str = field(default_factory=new_id)
    # Turn the body about the origin (degrees about X, then Y, then Z), before it is moved.
    rotate: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # Repeat: copies (including the original) spread over `span` degrees around the axis (360 =
    # all the way round, evenly; less = centred on where it was drawn), or along a path drawing
    # (`repeat_path` = its id): each copy's origin lands on the path, turned with it if path_align.
    repeat: str = "none"
    copies: int = 6
    span: float = 360.0
    repeat_path: str = ""
    path_align: bool = True
    alternate: float = 0.0     # along a path: every other copy turned this much about the path (chain links)
    spacing: float = 5.0       # rows: mm between copies
    # Finishing: round every edge of this step's body (mm), round the seam where it meets the
    # model (mm), hollow it to a wall thickness (mm, 0 = solid), open on one side (see
    # finishing.HOLLOW_OPEN).
    round_edges: float = 0.0
    round_join: float = 0.0
    hollow: float = 0.0
    hollow_open: str = "top"
    # A stone in its setting instead of drawings: its seat is cut and its setting added.
    stone: Optional[Stone] = None


@dataclass
class Settings:
    blend: str = "catmull-rom"     # see BLEND_MODES
    loft_smooth: bool = True       # smooth surface through loft stations (False = ruled/faceted)
    loft_samples: int = 24         # intermediate sections per 360 degrees / per loft
    fillet: float = 0.0            # round every edge of the final model by this radius (mm)
    stl_tolerance: float = 0.01    # mm; smaller = finer STL
    min_area_frac: float = 0.002   # ignore drawn blobs smaller than this fraction of the image


@dataclass
class Workspace:
    """The project's drafting grid. Nothing here changes the model."""
    grid: float = 0.0        # mm between main grid lines; 0 = picked from the base drawing's size
    subdivisions: int = 5    # parts each grid square is divided into (1 = none)
    item_size: float = 0.0   # mm, roughly: the size typed when the project was made (0 = not given)


PRINT_ORIENTS = ("as drawn (top up)", "upside down", "front up (on its back)", "back up (on its face)",
                 "right side up", "left side up", "auto (largest flat side down)")


@dataclass
class PrintSettings:
    """How the model goes to the printer (STL, 3MF, Send to slicer). STEP stays as modelled."""
    orient: str = "as drawn (top up)"   # see PRINT_ORIENTS: which side of the model faces up
    shrink_pct: float = 0.0             # scale up by this % to make up for casting shrinkage
    min_wall: float = 0.6               # mm: the print check flags anything thinner
    format: str = "3mf"                 # file handed to the slicer: "3mf" or "stl"
    on_plate: bool = True               # move the part onto the build plate (lowest point z = 0)
    # Printer's build volume, mm (x, y, z); 0 = don't care. A bigger part is cut into pieces that
    # fit, with holes for `peg` mm alignment pegs across each cut (0 = plain cuts).
    bed: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    peg: float = 5.0
    # Casting sprue: a rod this thick (mm, 0 = none) and long, under the lowest point as printed.
    sprue: float = 0.0
    sprue_length: float = 10.0


@dataclass
class PartsSettings:
    """Drawings to model in one go (parts.py, fuse.py, castable.py): what the user corrected."""
    size: dict = field(default_factory=dict)        # overall mm per direction, {"x": 21.0}; missing = from the drawings
    # What an enclosed area really is: [view id, x, y (picture pixels), "solid" | "hole" | "recess", depth mm]
    marks: list = field(default_factory=list)
    shapes: dict = field(default_factory=dict)      # part name -> fuse.SHAPES, where the automatic choice is wrong
    blend: float = -1.0         # mm fillet where parts meet; -1 = 2 % of the size
    min_wall: float = 0.8       # mm
    thicken: bool = True        # grow anything thinner to min_wall
    detail: int = 200           # samples along the longest side


@dataclass
class Project:
    views: list[View] = field(default_factory=list)
    units: str = "mm"
    settings: Settings = field(default_factory=Settings)
    steps: list[Step] = field(default_factory=lambda: [Step()])
    print: PrintSettings = field(default_factory=PrintSettings)
    # The base drawing (a view's id): its origin and scale are the reference for the others. A
    # drawing without its own takes its scale and place from it. "" = none (older projects).
    base: str = ""
    workspace: Workspace = field(default_factory=Workspace)
    parts: PartsSettings = field(default_factory=PartsSettings)
    path: Optional[str] = None  # where the project file lives (not saved)

    # ---- lookups
    def view_by_id(self, vid: str | None) -> Optional[View]:
        return next((v for v in self.views if v.id == vid), None) if vid else None

    def base_view(self) -> Optional[View]:
        v = self.view_by_id(self.base)
        return v if v is not None and v.kind in BASE_KINDS and v.use_in_model else None

    def step_of(self, v: View) -> Step:
        return next((s for s in self.steps if s.id == v.step), self.steps[0])

    def views_in_step(self, st: Step) -> list[View]:
        return [v for v in self.views if self.step_of(v) is st]

    def children(self, v: View) -> list[View]:
        return [c for c in self.views if c.parent == v.id]

    def to_json(self) -> dict:
        base = os.path.dirname(os.path.abspath(self.path)) if self.path else None
        out = {"version": 3, "units": self.units, "settings": asdict(self.settings),
               "steps": [asdict(s) for s in self.steps], "print": asdict(self.print),
               "base": self.base, "workspace": asdict(self.workspace),
               "parts": asdict(self.parts), "views": []}
        for v in self.views:
            d = asdict(v)
            if base:
                try:
                    d["image_path"] = os.path.relpath(v.image_path, base)
                    for r in d["reliefs"]:
                        r["image_path"] = os.path.relpath(r["image_path"], base)
                except ValueError:
                    pass
            out["views"].append(d)
        return out

    def save(self, path: str) -> None:
        self.path = path
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=2)

    def snapshot(self) -> dict:
        """The project as plain data with absolute image paths (for undo)."""
        path, self.path = self.path, None
        try:
            return self.to_json()
        finally:
            self.path = path

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(path) as f:
            data = json.load(f)
        return cls.from_json(data, os.path.dirname(os.path.abspath(path)), path)

    @classmethod
    def from_json(cls, data: dict, base: str | None = None, path: str | None = None) -> "Project":
        base = base or os.getcwd()
        views = []
        known = set(View.__dataclass_fields__)
        for vd in data.get("views", []):
            vd = {k: v for k, v in vd.items() if k in known}
            rk = set(Relief.__dataclass_fields__)
            rels = [Relief(**{k: x for k, x in r.items() if k in rk}) for r in vd.pop("reliefs", [])]
            for r in rels:
                if not os.path.isabs(r.image_path):
                    r.image_path = os.path.normpath(os.path.join(base, r.image_path))
            dk = set(Dimension.__dataclass_fields__)
            dims = [Dimension(**{k: x for k, x in d.items() if k in dk}) for d in vd.pop("dimensions", [])]
            if data.get("version", 1) < 2 and not vd.get("smooth", True):
                vd["fit"] = "lines"
            # Projects from before the clean-up existed keep reading their drawings the way they did.
            vd.setdefault("cleanup", "off")
            ip = vd["image_path"]
            if not os.path.isabs(ip):
                vd["image_path"] = os.path.normpath(os.path.join(base, ip))
            views.append(View(dimensions=dims, reliefs=rels, **vd))
        sknown = set(Settings.__dataclass_fields__)
        settings = Settings(**{k: v for k, v in data.get("settings", {}).items() if k in sknown})
        tknown = set(Step.__dataclass_fields__)
        steps = [Step(**{k: v for k, v in sd.items() if k in tknown}) for sd in data.get("steps", [])] or [Step()]
        gknown = set(Stone.__dataclass_fields__)
        for st in steps:
            if isinstance(st.stone, dict):
                st.stone = Stone(**{k: v for k, v in st.stone.items() if k in gknown})
        pknown = set(PrintSettings.__dataclass_fields__)
        pset = PrintSettings(**{k: v for k, v in data.get("print", {}).items() if k in pknown})
        wknown = set(Workspace.__dataclass_fields__)
        work = Workspace(**{k: v for k, v in data.get("workspace", {}).items() if k in wknown})
        qknown = set(PartsSettings.__dataclass_fields__)
        parts = PartsSettings(**{k: v for k, v in data.get("parts", {}).items() if k in qknown})
        return cls(parts=parts, base=data.get("base", ""), workspace=work, views=views, units=data.get("units", "mm"), settings=settings, steps=steps, print=pset,
                   path=path)
