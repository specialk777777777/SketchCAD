"""What the browser interface asks of SketchCAD. Runs in the page's worker, next to the same
sketchcad package the desktop app uses. Everything crosses as JSON, except files and meshes."""
from __future__ import annotations

import json
import os
import shutil
import sys
import traceback

from sketchcad import lite

lite.install()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sketchcad import model as M  # noqa: E402
from sketchcad.bundle import save_bundle, unpack_bundle  # noqa: E402
from sketchcad.lighting import BACKGROUNDS, METALS, PRESETS, Lighting, weight_grams  # noqa: E402
from sketchcad.cleanup import CLEANUP_MODES, SHEET_RATIOS  # noqa: E402
from sketchcad.model import (BASE_KINDS, Dimension, PrintSettings, Project, Relief, Settings, Step, Stone, View,  # noqa: E402
                             Workspace)
from sketchcad.puff import PUFF_PROFILES, PUFF_SIDES  # noqa: E402
from sketchcad.finishing import HOLLOW_OPEN  # noqa: E402

ROOT = "/project"
OUTLINE_KINDS = ("front", "side", "top", "section")
DEPTH_KINDS = ("front", "side", "top")


# ------------------------------------------------------------------------ what can be edited
def _f(key, label, type_, **kw):
    return dict(key=key, label=label, type=type_, **kw)


def _choice(key, label, options, **kw):
    return _f(key, label, "choice", options=list(options), **kw)


def schema() -> dict:
    """The settings panels, as data. `when` is a list of [field, allowed values] that must all
    hold for the field to be shown. Fields of the model that aren't listed here are added under
    "More" by _with_new_fields, so a new setting is never out of reach in the browser."""
    sec, path, solid = ["kind", ["section"]], ["kind", ["path"]], ["kind", list(DEPTH_KINDS)]
    outl = ["kind", list(OUTLINE_KINDS)]
    view = [
        dict(title="Drawing", fields=[
            _f("name", "Name", "text"),
            _choice("kind", "Kind", M.VIEW_KINDS),
            _f("step", "Step", "step"),
            _choice("section_plane", "Plane", M.SECTION_PLANES, when=[["kind", ["section", "path"]]]),
            _choice("section_mode", "Section makes", M.SECTION_MODES, when=[sec]),
            _f("station", "Position (° around the axis, mm, or % of the path)", "number", when=[
                sec, ["section_mode", ["loft", "sweep"]]]),
            _f("follow_path", "Follow the front view's inner outline", "bool", when=[
                sec, ["section_mode", ["loft"]]]),
            _f("revolve_angle", "Revolve angle (°)", "number", min=1, max=360, when=[
                sec, ["section_mode", ["auto", "revolve"]]]),
            _f("use_in_model", "Use in 3D model", "bool"),
            _f("flip_h", "Mirror left/right", "bool"),
            _f("flip_v", "Mirror up/down", "bool"),
        ]),
        dict(title="Reading the lines", fields=[
            _choice("cleanup", "Clean up a messy sketch", CLEANUP_MODES),
            _f("drop_colour", "Ignore coloured marks", "bool"),
            _f("threshold", "Ink threshold (0 = auto)", "int", min=0, max=254),
            _f("close_gaps", "Close gaps (px)", "int", min=0, max=40),
            _f("holes", "Inner closed shapes are holes", "bool", when=[outl]),
            _choice("symmetry", "Symmetric", M.SYMMETRY_MODES, when=[outl]),
            _choice("fit", "Curve fit", M.FIT_MODES, when=[outl]),
            _f("smoothing", "Smoothing", "int", min=0, max=10),
            _f("corner_angle", "Corner angle (°)", "number", min=10, max=150, when=[outl]),
            _f("snap", "Snap to clean shapes", "bool", when=[outl]),
        ]),
        dict(title="Path", when=[path], fields=[
            _f("twist", "Twist (°)", "number"),
            _f("taper", "Size at the end (%)", "number", min=1, max=1000),
            _f("turns", "Turns", "number", min=0.05, max=200),
            _f("rise", "Rise (mm)", "number"),
            _f("height_graph", "Height graph", "path"),
            _f("width_rails", "Width rails", "path"),
            _choice("rail_fit", "Fit to rails", M.RAIL_FITS),
        ]),
        dict(title="Puff", when=[solid], fields=[
            _f("puff", "Thickness (mm, 0 = off)", "number", min=0, max=200),
            _choice("puff_profile", "Profile", PUFF_PROFILES),
            _f("puff_edge", "Edge width (mm, 0 = to the middle)", "number", min=0),
            _choice("puff_side", "Sides", PUFF_SIDES),
        ]),
    ]
    rep = lambda *w: [["repeat", [r for r in M.REPEAT_MODES if r.startswith(w)]]]
    step = [
        dict(title="Step", fields=[
            _f("name", "Name", "text"),
            _choice("op", "Combines by", M.STEP_OPS),
            _f("enabled", "Include this step", "bool"),
            _f("offset", "Move X, Y, Z (mm)", "vec3"),
            _f("rotate", "Turn about X, Y, Z (°)", "vec3"),
        ]),
        dict(title="Repeat", fields=[
            _choice("repeat", "Repeat", M.REPEAT_MODES),
            _f("copies", "Copies", "int", min=1, max=500, when=rep("around", "along", "row")),
            _f("span", "Spread (°)", "number", min=1, max=360, when=rep("around")),
            _f("spacing", "Spacing (mm)", "number", when=rep("row")),
            _f("repeat_path", "Path", "path", when=rep("along")),
            _f("path_align", "Turn with the path", "bool", when=rep("along")),
            _f("alternate", "Turn every other copy (°)", "number", when=rep("along")),
        ]),
        dict(title="Finishing", fields=[
            _f("round_edges", "Round edges (mm)", "number", min=0),
            _f("round_join", "Round the join (mm)", "number", min=0),
            _f("hollow", "Hollow to a wall of (mm)", "number", min=0),
            _choice("hollow_open", "Open side", HOLLOW_OPEN),
        ]),
    ]
    relief = [dict(title="Depth map", fields=[
        _f("name", "Name", "text"),
        _f("enabled", "Use in model", "bool"),
        _f("height", "Height, black to white (mm)", "number"),
        _f("offset", "Base plane height (mm)", "number"),
        _f("invert", "Invert", "bool"),
        _f("blur", "Smooth (px)", "number", min=0),
        _f("resolution", "Detail (mm)", "number", min=0.005, max=1),
        _f("scale", "Size (drawing px per map px)", "number", min=0.001),
        _f("rotation", "Rotation (°)", "number"),
        _choice("mapping", "Mapping", M.RELIEF_MAPPINGS),
        _choice("wrap_axis", "Band axis", ("auto", "X", "Y", "Z"), when=[["mapping", ["wrap"]]]),
        _f("repeat", "Repeat around (0 = once)", "int", min=0, max=500, when=[["mapping", ["wrap"]]]),
        _f("from_back", "Far side / inside of the band", "bool"),
        _f("along_normal", "Push along the surface", "bool"),
        _f("pierce", "Cut through below (0 to 1, 0 = off)", "number", min=0, max=1),
        _choice("stage", "Apply to", ("final", "step")),
    ])]
    settings = [dict(title="Model", fields=[
        _choice("blend", "Loft blending", M.BLEND_MODES),
        _f("loft_smooth", "Smooth loft surfaces", "bool"),
        _f("loft_samples", "Loft steps", "int", min=4, max=200),
        _f("fillet", "Round every edge (mm)", "number", min=0),
        _f("stl_tolerance", "STL accuracy (mm)", "number", min=0.001, max=1),
        _f("min_area_frac", "Ignore specks below (fraction of image)", "number", min=0, max=0.2),
    ])]
    work = [dict(title="Grid", fields=[
        _f("grid", "Grid lines every (mm, 0 = auto)", "number", min=0),
        _f("subdivisions", "Subdivisions", "int", min=1, max=20),
        _f("item_size", "Item size, roughly (mm)", "number", min=0),
    ])]
    prn = [dict(title="Printing", fields=[
        _choice("orient", "Which way up", M.PRINT_ORIENTS),
        _f("shrink_pct", "Casting shrinkage (%)", "number", min=0, max=20),
        _f("min_wall", "Thinnest wall allowed (mm)", "number", min=0.05),
        _f("on_plate", "Put on the build plate", "bool"),
        _f("bed", "Printer's build volume X, Y, Z (mm, 0 = any): cut bigger parts to fit", "vec3"),
        _f("peg", "Alignment pegs across the cuts (mm, 0 = none)", "number", min=0),
        _f("sprue", "Casting sprue, thickness (mm, 0 = none)", "number", min=0),
        _f("sprue_length", "Sprue length (mm)", "number", min=0.5),
    ])]
    two, wires = ["cut", [c for c in M.STONE_CUTS if c not in ("round", "princess")]], ["setting", ["prong", "beads"]]
    from sketchcad.stones import GEMS
    stone = [dict(title="Stone and setting", fields=[
        _choice("cut", "Cut", M.STONE_CUTS),
        _f("length", "Size across, or length (mm)", "number", min=0.3),
        _f("width", "Width (mm)", "number", min=0.3, when=[two]),
        _choice("gem", "Stone", GEMS),
        _choice("setting", "Setting", M.STONE_SETTINGS),
        _f("prongs", "Prongs or beads", "int", min=2, max=24, when=[wires]),
        _f("wire", "Prong or bead thickness (mm, 0 = to suit)", "number", min=0, when=[wires]),
        _f("wall", "Bezel wall (mm, 0 = to suit)", "number", min=0, when=[["setting", ["bezel"]]]),
        _f("sit", "Stand it on the model's surface", "bool"),
        _f("lift", "Height of the widest line (mm, empty = to suit)", "number", empty=True, when=[["sit", [True]]]),
        _f("clearance", "Play around the stone (mm)", "number", min=0, max=1),
        _f("hole", "Hole behind the stone (mm, 0 = none)", "number", min=0),
    ])]
    return dict(
        view=_with_new_fields(view, View, ("image_path", "id", "smooth", "scale", "touch")),
        step=_with_new_fields(step, Step, ("id",)),
        relief=_with_new_fields(relief, Relief, ("image_path", "id", "x", "y", "applied", "opacity")),
        workspace=_with_new_fields(work, Workspace, ()),
        settings=_with_new_fields(settings, Settings, ()),
        print=_with_new_fields(prn, PrintSettings, ("format",)),
        stone=_with_new_fields(stone, Stone, ()),
        parts=_with_new_fields(_parts_fields(), M.PartsSettings, ("detail",)), shapes=_shapes(), axes=_axes(),
        papers=list(_papers()), sheets=[["Work it out", 0.0], *([k, r] for k, r in SHEET_RATIOS.items())],
        lettering=list(_lettering_styles()),
        metals={k: list(c) for k, (c, _d) in METALS.items()}, presets=PRESETS, backgrounds=BACKGROUNDS,
        lighting=Lighting().to_dict())


def _parts_fields() -> list[dict]:
    return [dict(title="Casting", fields=[
        _f("min_wall", "Thinnest wall or wire (mm)", "number", min=0.1, max=20),
        _f("thicken", "Thicken anything thinner", "bool"),
        _f("blend", "Fillet where parts meet (mm, -1 = automatic)", "number", min=-1, max=20),
    ])]


def _shapes():
    from sketchcad.fuse import SHAPES
    from sketchcad.parts_look import SHAPE_TEXT
    return [[k, SHAPE_TEXT[k]] for k in SHAPES]


def _axes():
    from sketchcad.parts_look import AXIS_TEXT
    return list(AXIS_TEXT.items())


def _papers():
    from sketchcad.sheet import PAPERS
    return PAPERS


def _lettering_styles():
    from sketchcad.relief import LETTERING_STYLES
    return LETTERING_STYLES


def _with_new_fields(groups: list[dict], cls, skip) -> list[dict]:
    known = {f["key"] for g in groups for f in g["fields"]} | set(skip)
    kinds = {"bool": "bool", "int": "int", "float": "number", "str": "text"}
    extra = []
    for name, f in cls.__dataclass_fields__.items():
        t = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", "")
        if name not in known and t in kinds:
            extra.append(_f(name, name.replace("_", " ").capitalize(), kinds[t]))
    return groups + ([dict(title="More", fields=extra)] if extra else [])


# ------------------------------------------------------------------------ the open project
class Session:
    def __init__(self):
        self.reset(Project())

    def reset(self, project: Project):
        self.project = project
        self.project.path = None        # nothing to keep on disk here: only the memory cache is used
        self.result = None
        self.reading = self.cast = None     # the drawings-to-model route: what was read, what was made
        self.pmesh = None
        self.undo, self.redo = [], []
        self.last = self._snap()

    def _snap(self) -> str:
        return json.dumps(self.project.snapshot())

    def changed(self):
        s = self._snap()
        if s != self.last:
            self.undo = (self.undo + [self.last])[-100:]
            self.redo.clear()
            self.last = s

    def step_back(self, frm: list, to: list):
        if frm:
            to.append(self.last)
            self.last = frm.pop()
            self.project = Project.from_json(json.loads(self.last))


S = Session()


def _view(vid: str) -> View:
    v = S.project.view_by_id(vid)
    if v is None:
        raise ValueError("That drawing isn't in the project any more.")
    return v


def _free_path(name: str) -> str:
    os.makedirs(ROOT, exist_ok=True)
    base, ext = os.path.splitext(os.path.basename(name).replace("/", "_") or "image")
    p, k = os.path.join(ROOT, base + ext), 1
    while os.path.exists(p):
        k += 1
        p = os.path.join(ROOT, f"{base}-{k}{ext}")
    return p


def state() -> dict:
    d = S.project.snapshot()
    for vd, v in zip(d["views"], S.project.views):
        vd["_step"] = S.project.step_of(v).id
        vd["_mode"] = v.effective_section_mode()
        fr = v.frame()
        vd["_frame"] = list(fr) if fr else None
        for r in vd["reliefs"]:
            r["_size"] = _image_size(r["image_path"])
    d["canCast"] = can_cast()
    from sketchcad.stones import carats
    for sd, st in zip(d["steps"], S.project.steps):
        sd["_carats"] = round(carats(st.stone), 3) if st.stone else None
    d.update(canUndo=bool(S.undo), canRedo=bool(S.redo), hasModel=S.result is not None or S.cast is not None)
    return d


_SIZES: dict[str, list[int]] = {}


def _image_size(p: str) -> list[int]:
    if p not in _SIZES:
        g = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        _SIZES[p] = [int(g.shape[1]), int(g.shape[0])] if g is not None else [0, 0]
    return _SIZES[p]


# ------------------------------------------------------------------------ commands
def new() -> dict:
    S.reset(Project())
    _SIZES.clear()
    shutil.rmtree(ROOT, ignore_errors=True)
    return state()


def write_file(name: str, data) -> str:
    p = _free_path(name)
    with open(p, "wb") as f:
        f.write(data.to_py() if hasattr(data, "to_py") else data)
    return p


def add_view(name: str, data, step: str = "", kind: str = "") -> dict:
    p = write_file(name, data)
    if cv2.imread(p, cv2.IMREAD_GRAYSCALE) is None:
        os.remove(p)
        raise ValueError(f"{name} couldn't be read as an image.")
    base = os.path.splitext(os.path.basename(name))[0]
    st = next((s for s in S.project.steps if s.id == step), S.project.steps[0])
    if kind not in M.VIEW_KINDS:
        kind = next((k for k in M.VIEW_KINDS if k in base.lower()), "")
    if not kind:
        used = {v.kind for v in S.project.views_in_step(st)}
        kind = next((g for g in DEPTH_KINDS if g not in used), "reference")
    generic = base.lower().startswith(("image", "img", "photo")) or not base
    v = View(p, kind, kind.capitalize() if generic else base, step=st.id)
    S.project.views.append(v)
    if len(S.project.views) == 1:
        _ensure_base()
    S.changed()
    return dict(state=state(), id=v.id)


def _ensure_base():
    """The first drawing that can be one becomes the base drawing, as in the desktop app."""
    if S.project.base_view() is None:
        views = [v for v in S.project.views if v.use_in_model]
        v = next((v for k in (("front",), ("side", "top"), ("section",)) for v in views if v.kind in k), None)
        S.project.base = v.id if v else ""


def set_base(vid: str) -> dict:
    v = _view(vid)
    if v.kind not in BASE_KINDS or not v.use_in_model:
        raise ValueError("The base drawing has to be a front, side, top or section that the model uses.")
    S.project.base = v.id
    S.changed()
    return state()


def patch(target: str, ident: str, fields: dict) -> dict:
    """Change fields of a view, step, relief ("viewid/reliefid"), settings or print."""
    if target == "view":
        obj = _view(ident)
    elif target == "step":
        obj = _step(ident)
    elif target == "stone":
        obj = _step(ident).stone
    elif target == "relief":
        obj = _relief(ident)
    else:
        obj = {"settings": S.project.settings, "print": S.project.print, "workspace": S.project.workspace,
               "parts": S.project.parts}[target]
        if target == "workspace" and fields.get("item_size", 0) > 0:
            from sketchcad.layout import accuracy_for
            S.project.settings.stl_tolerance = accuracy_for(fields["item_size"])
    for k, val in fields.items():
        if k not in type(obj).__dataclass_fields__ or k in ("id", "image_path"):
            raise ValueError(f"Unknown setting {k}")
        if k == "dimensions":
            keep = set(Dimension.__dataclass_fields__)
            val = [Dimension(**{a: b for a, b in d.items() if a in keep}) for d in val]
        else:
            old = getattr(obj, k)
            if isinstance(old, bool):
                val = bool(val)
            elif isinstance(old, int) and val is not None:
                val = int(val)
            elif isinstance(old, float) and val is not None:
                val = float(val)
            elif isinstance(old, list) and old and isinstance(old[0], float) and k in ("bed", "offset", "rotate"):
                val = [float(x) for x in val]
        setattr(obj, k, val)
    S.changed()
    return state()


def _step(ident: str) -> Step:
    st = next((s for s in S.project.steps if s.id == ident), None)
    if st is None:
        raise ValueError("That step isn't in the project any more.")
    return st


def _relief(ident: str) -> Relief:
    vid, rid = ident.split("/")
    return next(r for r in _view(vid).reliefs if r.id == rid)


def remove_view(vid: str) -> dict:
    v = _view(vid)
    S.project.views.remove(v)
    if S.project.base == vid:
        S.project.base = ""
        _ensure_base()
    for c in S.project.views:
        if c.parent == vid:
            c.parent, c.marker = None, None
        c.height_graph = "" if c.height_graph == vid else c.height_graph
        c.width_rails = "" if c.width_rails == vid else c.width_rails
    for st in S.project.steps:
        st.repeat_path = "" if st.repeat_path == vid else st.repeat_path
    S.changed()
    return state()


def add_step() -> dict:
    st = Step(name=f"Step {len(S.project.steps) + 1}")
    S.project.steps.append(st)
    S.changed()
    return dict(state=state(), id=st.id)


def add_stone() -> dict:
    """A gemstone and its setting, as a step of its own."""
    st = Step(f"Stone {1 + sum(s.stone is not None for s in S.project.steps)}", stone=Stone())
    S.project.steps.append(st)
    S.changed()
    return dict(state=state(), id=st.id)


def remove_step(sid: str) -> dict:
    if len(S.project.steps) < 2:
        raise ValueError("A project needs at least one step.")
    st = next(s for s in S.project.steps if s.id == sid)
    for v in list(S.project.views_in_step(st)):
        S.project.views.remove(v)
    S.project.steps.remove(st)
    S.changed()
    return state()


def move_step(sid: str, delta: int) -> dict:
    ss = S.project.steps
    # Drawings with no step of their own belong to whichever is first, so pin them down first.
    for v in S.project.views:
        v.step = S.project.step_of(v).id
    i = next(i for i, s in enumerate(ss) if s.id == sid)
    j = min(max(i + delta, 0), len(ss) - 1)
    ss.insert(j, ss.pop(i))
    S.changed()
    return state()


def undo() -> dict:
    S.step_back(S.undo, S.redo)
    return state()


def redo() -> dict:
    S.step_back(S.redo, S.undo)
    return state()


def link(parent: str, child: str, marker) -> dict:
    p, c = _view(parent), _view(child)
    if p is c:
        raise ValueError("A drawing can't be a section or detail of itself.")
    c.parent, c.marker = p.id, [float(x) for x in marker]
    if c.kind == "section" and c.section_mode in ("auto", "loft", "sweep"):
        c.section_mode = "sweep" if p.kind == "path" else "loft"
    S.changed()
    return state()


# ------------------------------------------------------------------------ reading a drawing
def _thin(p: np.ndarray, n: int = 1500) -> list:
    p = np.asarray(p, float).reshape(-1, 2)
    return np.round(p[::max(1, len(p) // n)], 1).tolist()


def outline(vid: str) -> dict:
    """What the program reads in a drawing: outline and holes, the fitted curves, and what a point
    can snap to or measure. All in the drawing's own pixels."""
    from sketchcad.curves import fit_outline, segments_to_polyline
    from sketchcad.geometry import view_mask, view_reading
    from sketchcad.silhouette import outlines, view_ink, work_scale
    from sketchcad.snapping import SnapEngine
    v = _view(vid)
    out = dict(id=vid, shapes=[], fitted=[], snaps=[], features=[], ridge=[], bridges=[], pen=2.0, message="", closed=True)
    gray = cv2.imread(v.image_path, cv2.IMREAD_GRAYSCALE)
    eng = SnapEngine()
    ink, f = view_ink(v, gray)
    eng.set_ink(ink, f)
    if eng._ridge is not None:             # the middle of every pen line, thinned to what a finger can tell apart
        ys, xs = np.nonzero(eng._ridge)
        k = max(1, len(xs) // 12000)
        out["ridge"] = np.round(np.stack([xs[::k], ys[::k]], 1) / f, 1).tolist()
    if v.kind == "path":
        from sketchcad.sweep import SweepError, path_lines
        try:
            pts, closed, rails = path_lines(v, gray)
        except SweepError as ex:
            return dict(out, message=str(ex))
        out["fitted"] = [_thin(p) for p in [pts] + list(rails or [])]
        out["closed"] = bool(closed)
        out["message"] = f"{'Closed' if closed else 'Open'} path traced" + (" between two rails" if rails else "")
        return out
    if v.kind not in OUTLINE_KINDS:
        return out
    mask, _ = view_mask(v, gray, S.project)
    ols = outlines(mask, S.project.settings.min_area_frac)
    seen, k = view_reading(v, S.project), work_scale(gray.shape)
    out["bridges"] = [np.round(np.asarray(b, float) / k, 1).tolist() for b in seen.bridges]
    out["pen"] = max(1.0, float(seen.stroke) / k)
    out["message"] = (f"{len(ols)} closed shape{'s' if len(ols) != 1 else ''} found" if ols else
                      "No closed outline found. Try Crop, Clean up: strong, or join the lines with Draw line.")
    if seen.text():
        out["message"] += f" ({seen.text()})"
    hints = [d.value / d.pixel_length() for w in [v] + S.project.views for d in w.dimensions
             if d.pixel_length() > 0 and d.value > 0]
    scale = v.px_scale() or (float(np.median(hints)) if hints else 0.05)

    def middle(p, name):
        lo, hi = p.min(0), p.max(0)
        return [float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2, name]

    fits = []
    for o in ols:
        out["shapes"].append([_thin(o.outer)] + [_thin(h) for h in o.holes])
        for poly in [o.outer] + list(o.holes):
            fits.append(fit_outline(poly, v.fit if v.smooth else "lines", v.smoothing, v.corner_angle, scale=scale,
                                    snap=v.snap))
            out["fitted"].append(_thin(segments_to_polyline(fits[-1])))
    named = [middle(h, "hole centre") for h in
             sorted((h for o in ols for h in o.holes), key=lambda h: -float(np.prod(np.ptp(h, axis=0))))[:6]]
    if ols:
        named.append(middle(np.concatenate([o.outer for o in ols]), "outline middle"))
        if len(ols) > 1:
            named += [middle(o.outer, "shape middle") for o in ols[:6]]
    eng.set_curves(fits, named)
    out["origins"] = named
    out["snaps"] = [list(k) for k in eng.keys]
    out["features"] = [dict(kind=ft.kind, pts=np.asarray(ft.pts, float).tolist(), centre=list(ft.centre),
                            radius=float(ft.radius), outline=_thin(ft.outline, 200) if ft.outline is not None else None)
                       for ft in eng.features]
    return out


def find_sheet(vid: str) -> dict:
    """The corners of the sheet of paper in the photo, or a rectangle to start from."""
    from sketchcad import cleanup
    img = cv2.imread(_view(vid).image_path, cv2.IMREAD_COLOR)
    q = cleanup.find_sheet(img)
    h, w = img.shape[:2]
    found = q is not None
    if not found:
        q = np.array([[0.1 * w, 0.1 * h], [0.9 * w, 0.1 * h], [0.9 * w, 0.9 * h], [0.1 * w, 0.9 * h]])
    return dict(found=found, corners=np.asarray(q, float).tolist())


def straighten(vid: str, corners, ratio: float = 0.0) -> dict:
    """Flatten a photo taken at an angle. The marks move with it; Undo brings the old photo back."""
    from sketchcad import cleanup
    v = _view(vid)
    flat, m = cleanup.straighten(cv2.imread(v.image_path, cv2.IMREAD_COLOR), np.asarray(corners, float), float(ratio))
    # Straight-on pictures of a paper drawing are smaller as JPEG, and phones are short of memory.
    p = _free_path(os.path.splitext(os.path.basename(v.image_path))[0] + "_straight.jpg")
    if not cv2.imwrite(p, flat, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise ValueError("The straightened photo couldn't be saved.")
    cleanup.move_marks(v, m, S.project.children(v))
    v.image_path = p
    S.changed()
    return state()


# ------------------------------------------------------------------------ lining drawings up
def assist(vid: str, overlay: str = "base", placement: str = "beside") -> dict:
    """The drawing's place in the model (pixels to mm, for the grid and rulers) and another drawing
    laid over it to line it up with. overlay: "base", "off", "all" or a drawing's id."""
    import base64

    from sketchcad.layout import compare, frames, ghost, grid_step, guides, shared_axes
    v = _view(vid)
    fr = frames(S.project)
    me, base = fr.get(vid), S.project.base_view()
    out = dict(id=vid, grid=grid_step(S.project, fr), subdivisions=S.project.workspace.subdivisions, frame=None,
               ghosts=[], matches=[], info="", canLineUp=me is not None and base is not None and base is not v
               and base.id in fr)
    if me is None:
        out["info"] = "Not lined up: no outline found, or this kind of drawing isn't placed in the model."
        return out
    h, w = me.pv.shape_px[:2]
    xs, ys = np.linspace(-0.5 * w, 1.5 * w, 257), np.linspace(-0.5 * h, 1.5 * h, 257)
    out["frame"] = dict(provisional=me.provisional, x=xs.tolist(), y=ys.tolist(),
                        u=me.to_mm(np.stack([xs, 0 * xs], 1))[:, 0].tolist(),
                        v=me.to_mm(np.stack([0 * ys, ys], 1))[:, 1].tolist())
    size, sx = me.hi - me.lo, sum(me.mm_per_px()) / 2
    how = ("its scale line" if v.scale_line else "its own scale" if v.scale > 0 else
           "its dimensions" if any(d.orient != "ang" for d in v.dimensions) else
           "the base drawing" if base is not None and v is not base else "the other drawings")
    out["info"] = ("No size yet: draw a Scale line or a dimension on the base drawing." if me.provisional else
                   f"{size[0]:.4g} × {size[1]:.4g} mm, sized by {how} ({sx:.3g} mm per pixel).")
    refs = ([base] if overlay == "base" else [] if overlay == "off" else
            [x for x in S.project.views_in_step(S.project.step_of(v))] if overlay == "all" else
            [S.project.view_by_id(overlay)])
    for r in refs:
        f = fr.get(r.id) if r is not None and r is not v else None
        if f is None or not shared_axes(me, f):
            continue
        g = ghost(me, f, placement, max_px=1100)
        if g is None:
            continue
        a = g.alpha
        png = cv2.imencode(".png", cv2.merge([np.full_like(a, 168), np.full_like(a, 230), np.full_like(a, 79), a]))[1]
        if not out["ghosts"]:
            out["matches"] = [dict(ok=m.ok(), text=m.text()) for m in compare(me, f)]
        out["ghosts"].append(dict(name=r.name or r.kind, x=g.x, y=g.y, scale=g.scale, guides=guides(me, f),
                                  png=base64.b64encode(png.tobytes()).decode()))
    return out


def line_up(vid: str) -> dict:
    """Put this drawing's origin where the base drawing's is, by matching their outlines."""
    from sketchcad.layout import aligned_origin, frames
    v, base = _view(vid), S.project.base_view()
    if v.scale > 0:
        v.scale = 0.0                      # a scale set by hand gives way; a scale line stays
    fr = frames(S.project)
    near = tuple(v.origin) if v.origin else next((tuple(p[:2]) for p in outline(vid).get("origins", [])), None)
    at = aligned_origin(fr[vid], fr[base.id], near) if base is not None and vid in fr and base.id in fr else None
    if at is None:
        raise ValueError("These two drawings have no outline edge in common to match.")
    v.origin = at
    S.changed()
    return state()


def length(text: str):
    from sketchcad.snapping import parse_length
    return parse_length(text)


# ------------------------------------------------------------------------ depth maps
def add_relief(vid: str, name: str, data) -> dict:
    v = _view(vid)
    if v.kind not in DEPTH_KINDS:
        raise ValueError("Depth maps go on a front, side or top view.")
    p = write_file(name, data)
    w, h = _image_size(p)
    if not w:
        raise ValueError(f"{name} couldn't be read as an image.")
    r = Relief(p, name=os.path.splitext(os.path.basename(name))[0])
    pts = [q for s in outline(vid)["shapes"] for q in s[0]]
    g = _image_size(v.image_path)
    lo, hi = (np.min(pts, 0), np.max(pts, 0)) if pts else (np.zeros(2), np.array(g, float))
    r.x, r.y = [float(c) for c in (lo + hi) / 2]
    r.scale = float(min((hi - lo) / [w, h]))
    v.reliefs.append(r)
    S.changed()
    return dict(state=state(), id=r.id)


def add_lettering(vid: str, a: dict, data) -> dict:
    """a: text, cap (height of the capitals in the picture, px), height, depth (mm), style, where
    ("" = straight on, or a band's axis, with "i" after it for the inside). data: the text, white
    on black, drawn by the browser in one of its own fonts."""
    from sketchcad.layout import frames
    from sketchcad.relief import lettering, stamp_png
    v = _view(vid)
    if v.kind not in DEPTH_KINDS:
        raise ValueError("Lettering goes on a front, side or top view.")
    raw = np.frombuffer(data.to_py() if hasattr(data, "to_py") else data, np.uint8)
    mask = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    png = stamp_png(mask, _free_path("lettering.png"))
    fr = frames(S.project).get(vid)
    mm = sum(fr.mm_per_px()) / 2 if fr else v.px_scale() or 0.05
    pts = [q for s in outline(vid)["shapes"] for q in s[0]]
    w, h = _image_size(v.image_path)
    lo, hi = (np.min(pts, 0), np.max(pts, 0)) if pts else (np.zeros(2), np.array([w, h], float))
    ax = a["where"][:1]
    r = lettering(png, a["text"], float(a["cap"]), float(a["height"]), float(a["depth"]), a["style"], mm,
                  (lo + hi) / 2, ax, bool(ax) and v.frame()[0] == ax, a["where"].endswith("i"))
    v.reliefs.append(r)
    S.changed()
    return dict(state=state(), id=r.id)


def remove_relief(ident: str) -> dict:
    r = _relief(ident)
    _view(ident.split("/")[0]).reliefs.remove(r)
    S.changed()
    return state()


# ------------------------------------------------------------------------ building
def _issue(i) -> dict:
    return dict(level=i.level, view=i.view, message=i.message)


def check() -> list[dict]:
    from sketchcad.advisor import check as run
    return [_issue(i) for i in run(S.project)]


def build(progress, upto: str = "") -> dict:
    """Build the model. The preview mesh is fetched separately with preview_mesh()."""
    from sketchcad.advisor import Issue
    from sketchcad.geometry import BuildError, bbox, build_report, volume
    issues = check()
    S.pmesh = S.cast = None
    if any(i["level"] == "error" for i in issues):
        S.result = None
        return dict(ok=False, issues=issues)
    try:
        res = build_report(S.project, upto=upto or None, progress=lambda t: progress(str(t)))
    except Exception as ex:  # noqa: BLE001  (shown to the user, never lost)
        S.result = None
        if not isinstance(ex, BuildError):
            traceback.print_exc(file=sys.stderr)
        msg = str(ex) if isinstance(ex, BuildError) else f"{type(ex).__name__}: {ex}"
        return dict(ok=False, issues=issues + [_issue(Issue("error", None, msg))])
    S.result = res
    issues += [_issue(Issue("warning", None, w)) for w in res.warnings]
    if res.relief_mesh is not None:
        from sketchcad.relief import mesh_volume
        size, vol = np.ptp(res.relief_mesh[0], axis=0), mesh_volume(*res.relief_mesh)
    else:
        size, vol = bbox(res.shape), volume(res.shape)
    from sketchcad.stones import summary
    return dict(ok=True, issues=issues, stones=summary(res.stones), size=[float(x) for x in size], volume=float(vol),
                weights={m: weight_grams(vol, m) for m in METALS},
                relief=res.relief_mesh is not None,
                steps=[dict(id=s.step_id, name=s.name, cached=s.cached) for s in res.steps])


def preview_mesh():
    """(positions, normals), float32, three corners per triangle: smooth, with crisp edges."""
    from sketchcad.meshutil import shaded
    v, f = _preview_arrays()
    corners, _, normals = shaded(np.asarray(v), np.asarray(f))
    return (np.ascontiguousarray(corners, np.float32).reshape(-1),
            np.ascontiguousarray(normals, np.float32).reshape(-1))


def stones_mesh():
    """(positions, normals, colours) of the stones, three corners per triangle; None without any."""
    from sketchcad.meshutil import shaded
    if S.cast is not None or not S.result.stones:
        return None
    out = [], [], []
    for s in S.result.stones:
        corners, _, normals = shaded(np.asarray(s.verts), np.asarray(s.faces), 8.0)
        for o, a in zip(out, (corners, normals, np.tile(s.colour, (len(np.reshape(corners, (-1, 3))), 1)))):
            o.append(np.asarray(a, np.float32).reshape(-1))
    return tuple(np.ascontiguousarray(np.concatenate(o)) for o in out)


def _tolerance() -> float:
    from sketchcad.geometry import mesh_tolerance
    return mesh_tolerance(S.result.shape, S.project.settings.stl_tolerance)


def _print_mesh():
    from sketchcad.printprep import print_mesh
    if S.pmesh is None and S.cast is not None:
        from sketchcad.printprep import PrintMesh
        S.pmesh = PrintMesh(S.cast.model.verts, S.cast.model.faces, True, S.cast.cast.pieces)
    if S.pmesh is None:
        S.pmesh = print_mesh(S.result.shape, S.result.relief_mesh, _tolerance())
    return S.pmesh


def match_check() -> list[dict]:
    """How well the model agrees with each drawing, with a picture of the two laid over each other."""
    import base64

    from sketchcad.matchcheck import match_views
    _need_model()
    out = []
    for m in match_views(S.project, S.result.steps):
        png = cv2.imencode(".png", cv2.cvtColor(np.ascontiguousarray(m.image), cv2.COLOR_RGB2BGR))[1]
        out.append(dict(ok=bool(m.ok), text=m.text(), png=base64.b64encode(png.tobytes()).decode()))
    return out


def _preview_arrays():
    from sketchcad.geometry import mesh, preview_tolerance
    if S.cast is not None:
        return S.cast.model.verts, S.cast.model.faces
    r = S.result
    return r.relief_mesh if r.relief_mesh is not None else mesh(r.shape, *preview_tolerance(r.shape))


def _metal_notes(metal: str) -> list[str]:
    from sketchcad.geometry import volume
    from sketchcad.relief import mesh_volume
    from sketchcad.stones import summary
    r = S.result
    if r is None:
        return []
    vol = mesh_volume(*r.relief_mesh) if r.relief_mesh is not None else volume(r.shape)
    out = [f"{metal}, about {weight_grams(vol, metal):.2f} g"]
    return out + ([f"Stones: {summary(r.stones)}"] if r.stones else [])


def _need_model():
    if S.result is None and S.cast is None:
        raise ValueError("Build the model first.")


def export(fmt: str, name: str = "part", metal: str = "18k yellow gold", paper: str = "A4") -> dict:
    """fmt: 3mf, stl, step, step-relief (depth maps as facets), pdf / svg / dxf (drawing sheet),
    or html / usdz / glb (the 3D view, to share)."""
    from sketchcad.geometry import export as write
    from sketchcad.printprep import export_print
    _need_model()
    res, relief = S.result, S.result.relief_mesh if S.result else None
    if res is None and fmt not in ("3mf", "stl", "html", "usdz", "glb"):
        raise ValueError("A model made with Drawings to model is a mesh: save it as 3MF or STL.")
    p = f"/tmp/export.{fmt.split('-')[0]}"
    if fmt in ("pdf", "svg", "dxf"):
        from sketchcad.sheet import export_sheet
        notes = _metal_notes(metal) + (["Depth maps are not drawn"] if relief is not None else [])
        k = export_sheet(res.shape, p, name, paper, notes)
        note = f"{paper}, " * (fmt != "dxf") + f"at a scale of {f'{k:g}:1' if k >= 1 else f'1:{1 / k:g}'}."
    elif fmt in ("html", "usdz", "glb"):
        from sketchcad.share import export_view
        v, f = _preview_arrays()
        export_view(p, v, f, res.stones if res else [], name, " × ".join(f"{x:.1f}" for x in np.ptp(v, axis=0)) + " mm", metal)
        note = {"html": "Opens in any browser, with nothing to install.", "glb": "For the web, Android and 3D programs.",
                "usdz": "Opens in 3D on an iPhone, iPad or Mac, and in your room with the camera."}[fmt]
    elif fmt == "step-relief" and relief is not None:
        n, off = write(res.shape, p, relief_mesh=relief, step_relief=True)
        note = f"The depth maps are in it as {n:,} flat facets, within {off:.3g} mm."
    elif fmt.startswith("step"):
        write(res.shape, p)
        note = "The smooth model, without its depth maps." if relief is not None else ""
    else:
        pe = export_print(res.shape if res else None, relief, p, S.project.print, _tolerance() if res else 0.01, name, pm=_print_mesh())
        note = (f"{pe.size[0]:.2f} × {pe.size[1]:.2f} × {pe.size[2]:.2f} mm, {pe.triangles:,} triangles, "
                f"{pe.orient}. " + " ".join(pe.notes)).strip()
    return dict(path=p, note=note)


def print_check() -> dict:
    from sketchcad.printprep import thin_walls
    _need_model()
    rep = thin_walls(_print_mesh(), S.project.print.min_wall)
    return dict(summary=rep.summary(), report=rep)


def thin_mask(rep, positions, normals) -> np.ndarray:
    """1 where the previewed surface is thinner than allowed, per corner."""
    p, n = (np.asarray(a, np.float32).reshape(-1, 3) for a in (positions, normals))
    return np.ascontiguousarray(rep.sample(p, n), np.float32).reshape(-1)


# ------------------------------------------------------------------------ drawings to model, in one go
def photo_set(paths: list[str], step: str = "") -> dict:
    """Add photos (already written with write_file), or one sheet with several drawings on it, as
    front, side and top."""
    from sketchcad.pipeline import views_from_photos
    views, why = views_from_photos(list(paths))
    if len(views) < 2:
        raise ValueError("Only one drawing was found in that picture. Pick photos of at least two sides, or a sheet "
                         "with the drawings apart from each other.")
    st = next((s for s in S.project.steps if s.id == step), S.project.steps[0])
    for v in views:
        v.step = st.id
    S.project.views += views
    S.project.base = views[0].id
    S.changed()
    return dict(state=state(), text=f"Found {', '.join(v.kind for v in views)}, told apart by {why}.")


def can_cast() -> bool:
    return len({v.kind for v in S.project.views if v.use_in_model and v.kind in DEPTH_KINDS}) >= 2


def cast_read() -> dict:
    """The parts found in the drawings, with a picture of each drawing tinted by part."""
    import base64

    from sketchcad.parts_look import TINTS, tint_image
    from sketchcad.pipeline import read_views, usable_views
    S.cast = S.reading = None
    r = S.reading = read_views(S.project)
    views, out = usable_views(S.project), []
    for kind, d in r.drawings.items():
        v, tint = views[kind], tint_image(d, r)
        ys, xs = np.nonzero(tint[..., 3])
        h, w = tint.shape[:2]
        m = int(0.05 * max(np.ptp(xs), np.ptp(ys)))
        x0, x1, y0, y1 = max(0, xs.min() - m), min(w, xs.max() + m), max(0, ys.min() - m), min(h, ys.max() + m)
        photo = cv2.resize(cv2.imread(v.image_path, cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_AREA)[y0:y1, x0:x1]
        a = tint[y0:y1, x0:x1, 3:].astype(np.float32) / 255
        mix = (photo * (1 - a) + tint[y0:y1, x0:x1, 2::-1] * a).astype(np.uint8)
        jpg = cv2.imencode(".jpg", mix, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
        out.append(dict(kind=kind, view=v.id, x=x0 / d.px, y=y0 / d.px, w=(x1 - x0) / d.px, h=(y1 - y0) / d.px,
                        jpg=base64.b64encode(jpg.tobytes()).decode()))
    return dict(views=out, parts=[dict(name=p.name, colour=TINTS[j % len(TINTS)]) for j, p in enumerate(r.parts)])


def cast_area(kind: str, x: float, y: float) -> dict | None:
    """What a tapped area was read as."""
    r = S.reading
    i = r.drawings[kind].region_at(x, y) if r else 0
    if not i:
        return None
    part = next((p for p in r.parts if i in p.seen.get(kind, [])), None)
    op = next((o for o in r.openings if o.kind == kind and o.region == i), None)
    return dict(text=f"This is part of the {part.name.lower()}." if part else "This is a hole right through." if op and op.through
                else f"This is a recess {op.depth:.1f} mm deep." if op else "This area isn't used.",
                depth=float(op.depth) if op and not op.through else 1.0)


def cast_mark(kind: str, x: float, y: float, what: str, depth: float = 0.0) -> dict:
    """Say what an area is ("solid", "hole", "recess" or "auto"), replacing what was said before."""
    from sketchcad.pipeline import usable_views
    d, v = S.reading.drawings[kind], usable_views(S.project)[kind]
    i = d.region_at(x, y)
    marks = [q for q in S.project.parts.marks if q[0] != v.id or d.region_at(q[1], q[2]) != i]
    S.project.parts.marks = marks + ([[v.id, float(x), float(y), what, float(depth)]] if what != "auto" else [])
    S.changed()
    return state()


def cast_build(progress, most: int = 0) -> dict:
    """most: finest detail this device has the memory for (0 = as the project says)."""
    from sketchcad.pipeline import build as cast
    S.result = S.pmesh = None
    b = S.cast = cast(S.project, S.reading, lambda t: progress(str(t)),
                      min(int(most) or 10 ** 6, S.project.parts.detail))
    rows = ([[level, t] for level, t in b.cast.notes if level != "ok"] + [["ask", t] for t in b.reading.questions]
            + [["warning", t] for t in b.reading.notes if "not visible" not in t] + [q for q in b.cast.notes if q[0] == "ok"])
    vol = float(b.cast.volume)
    return dict(ok=True, issues=[], cast=[list(q) for q in rows], stones="", relief=False, size=[float(x) for x in b.cast.size],
                volume=vol, weights={m: weight_grams(vol, m) for m in METALS})


# ------------------------------------------------------------------------ files
def save(name: str = "project") -> str:
    p = "/tmp/save.sketchcad"
    save_bundle(S.project, p)
    return p


def open_file(name: str, data) -> dict:
    src = "/tmp/" + (os.path.splitext(os.path.basename(name))[0] or "project") + ".sketchcad"
    with open(src, "wb") as f:
        f.write(data.to_py() if hasattr(data, "to_py") else data)
    fresh = "/project-opening"
    shutil.rmtree(fresh, ignore_errors=True)
    try:
        project = Project.load(unpack_bundle(src, fresh))      # only then drop the open project
    except Exception:
        shutil.rmtree(fresh, ignore_errors=True)
        raise
    finally:
        os.remove(src)
    shutil.rmtree(ROOT, ignore_errors=True)
    shutil.move(fresh, ROOT)
    for o in [x for v in project.views for x in [v, *v.reliefs]]:
        o.image_path = ROOT + o.image_path[len(fresh):] if o.image_path.startswith(fresh) else o.image_path
    _SIZES.clear()
    S.reset(project)
    return state()


def ring_size(system: int, text: str):
    from sketchcad.ringsizes import ring_size_to_diameter
    return ring_size_to_diameter(int(system), text)


COMMANDS = {f.__name__: f for f in (
    schema, state, new, patch, remove_view, add_step, remove_step, move_step, undo, redo, link, outline,
    remove_relief, check, ring_size, set_base, assist, line_up, length,
    add_stone, find_sheet, straighten, match_check,
    photo_set, cast_read, cast_area, cast_mark)}


def call(name: str, args_json: str) -> str:
    """JSON in, JSON out, for the commands that carry no files."""
    return json.dumps(COMMANDS[name](*json.loads(args_json)))
