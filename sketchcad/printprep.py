"""Getting a built model ready for a printer: one clean, closed mesh, turned the way it should
stand on the build plate, scaled for casting shrinkage, sitting on the plate, written as 3MF or
STL, and handed to a slicer. Plus a print check that finds walls thinner than the printer or the
casting can hold.

The thin-wall check fills the model with small cubes (voxels, sliced layer by layer like a
printer would) and rolls a ball of the minimum wall thickness around inside it: anything the ball
can't reach is thinner than that. Sharp outside corners are let through (a ball can't reach into
them either, but they aren't thin walls).
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, field

import numpy as np

from .meshutil import weld
from .model import PRINT_ORIENTS, PrintSettings

# Which way the part stands on the build plate: the model direction that points up.
ORIENTATIONS = {
    "as drawn (top up)": np.eye(3),
    "upside down": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float),
    "front up (on its back)": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),
    "back up (on its face)": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    "right side up": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float),
    "left side up": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),
}
AUTO_ORIENT = "auto (largest flat side down)"
ORIENT_CHOICES = (*ORIENTATIONS, AUTO_ORIENT)
PRINT_FORMATS = ("3mf", "stl")
assert ORIENT_CHOICES == PRINT_ORIENTS


# ----------------------------------------------------------------------------- the mesh
@dataclass
class PrintMesh:
    v: np.ndarray                     # (N, 3) mm, model coordinates (before orientation)
    f: np.ndarray                     # (M, 3)
    closed: bool                      # watertight, consistently oriented (a valid solid)
    pieces: int                       # separate solid pieces
    removed: int = 0                  # empty slivers / specks that were dropped
    notes: list[str] = field(default_factory=list)

    @property
    def volume(self) -> float:
        a, b, c = self.v[self.f[:, 0]], self.v[self.f[:, 1]], self.v[self.f[:, 2]]
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def print_mesh(shape, relief_mesh=None, tolerance: float = 0.01, angular: float = 0.1) -> PrintMesh:
    """The model as one clean triangle mesh. Goes through manifold3d, which only accepts closed
    solids, so a mesh that comes out of here as `closed` will slice without repairs. Zero-volume
    slivers (left where two surfaces just touch) and loose specks are dropped."""
    if relief_mesh is not None:
        v, f = (np.asarray(a) for a in relief_mesh)
        v, f = weld(np.asarray(v, float), np.asarray(f, np.int64), 1e-6)
    else:
        # Absolute chord tolerance (CadQuery's own STL export scales it by each edge's size, so
        # its "0.01 mm" can be ten times coarser on a ring). 0.1 rad keeps BRepMesh fast on lofted
        # B-spline surfaces; the chord tolerance still bounds the error.
        verts, tris = shape.tessellate(tolerance, angular)
        v = np.array([p.toTuple() for p in verts], float).reshape(-1, 3)
        f = np.array(tris, np.int64).reshape(-1, 3)
        v, f = weld(v, f)
    notes: list[str] = []
    try:
        from .relief import ReliefError, from_manifold, to_manifold
        man = to_manifold(v, f)
    except (ImportError, ReliefError) as ex:
        notes.append(f"The mesh isn't a closed solid ({ex}). Most slicers repair this, but check the result.")
        return PrintMesh(v, f, False, 1, 0, notes)
    parts = man.decompose()
    vols = [abs(p.volume()) for p in parts]
    big = max(vols) if vols else 0.0
    keep = [p for p, vol in zip(parts, vols) if vol > max(1e-4, 1e-5 * big)]
    removed = len(parts) - len(keep)
    if removed:
        import manifold3d as m3
        man = m3.Manifold.batch_boolean(keep, m3.OpType.Add) if len(keep) > 1 else keep[0]
    v2, f2 = from_manifold(man)
    if len(keep) > 1:
        notes.append(f"The model is {len(keep)} separate pieces. Each prints as its own loose part; "
                     "join them (an add step that bridges them) if they should be one piece.")
    return PrintMesh(v2, f2, True, len(keep), removed, notes)


def mesh_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)


def _flat_area_down(v: np.ndarray, f: np.ndarray, R: np.ndarray) -> float:
    """Area of faces that would lie flat on the plate after rotation R."""
    w = v @ R.T
    a, b, c = w[f[:, 0]], w[f[:, 1]], w[f[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    nz = n[:, 2] / np.maximum(2 * area, 1e-30)
    z0 = w[:, 2].min()
    tol = max(1e-3, 1e-4 * float(np.ptp(w, 0).max()))
    on = (nz < -math.cos(math.radians(1.0))) & (np.maximum(np.maximum(a[:, 2], b[:, 2]), c[:, 2]) < z0 + tol)
    return float(area[on].sum())


def orientation(ps: PrintSettings, v: np.ndarray, f: np.ndarray) -> tuple[str, np.ndarray]:
    """(name, rotation matrix) for the chosen orientation; 'auto' picks the one with the largest
    flat area on the plate (as drawn wins ties)."""
    if ps.orient in ORIENTATIONS:
        return ps.orient, ORIENTATIONS[ps.orient]
    best = max(ORIENTATIONS.items(), key=lambda kv: _flat_area_down(v, f, kv[1]) * (1.0001 if kv[0].startswith("as") else 1))
    return best


def placed(pm: PrintMesh, ps: PrintSettings) -> tuple[np.ndarray, str, float]:
    """Vertices turned, scaled for shrinkage and put on the plate (lowest point at z = 0, centred
    on x = y = 0, where slicers put the middle of the bed). Returns (verts, orientation, scale)."""
    name, R = orientation(ps, pm.v, pm.f)
    k = 1.0 + max(0.0, ps.shrink_pct) / 100.0
    w = (pm.v @ R.T) * k
    if ps.on_plate:
        lo, hi = w.min(0), w.max(0)
        w -= [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
    return w, name, k


# ----------------------------------------------------------------------------- files
def write_stl(path: str, v: np.ndarray, f: np.ndarray, header: str = "SketchCAD") -> None:
    from .relief import write_stl as _w
    _w(path, v, f)


def write_3mf(path: str, v: np.ndarray, f: np.ndarray, name: str = "SketchCAD part") -> None:
    write_3mf_parts(path, [(name, v, f)], name)


def write_3mf_parts(path: str, parts: list, title: str = "SketchCAD part") -> None:
    """3MF (the slicers' own format): units are part of the file, so nothing gets imported
    25.4 times too big or small, and the mesh is stored with shared vertices. parts = (name, v, f),
    each its own object, so a slicer can arrange them over several plates."""
    from xml.sax.saxutils import quoteattr
    objs = []
    for i, (name, v, f) in enumerate(parts, 1):
        vs = "".join(f'<vertex x="{x:.5f}" y="{y:.5f}" z="{z:.5f}"/>' for x, y, z in np.asarray(v, float))
        ts = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in np.asarray(f, np.int64))
        objs.append(f'<object id="{i}" type="model" name={quoteattr(name)}><mesh><vertices>{vs}</vertices>'
                    f'<triangles>{ts}</triangles></mesh></object>')
    items = "".join(f'<item objectid="{i}"/>' for i in range(1, len(parts) + 1))
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             '<metadata name="Application">SketchCAD</metadata>'
             f'<metadata name="Title">{_xml(title)}</metadata>'
             f'<resources>{"".join(objs)}</resources><build>{items}</build></model>')
    types = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
             '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    tmp = path + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)
    os.replace(tmp, path)


def _xml(s: str) -> str:
    from xml.sax.saxutils import escape
    return escape(s)


@dataclass
class PrintExport:
    path: str
    triangles: int
    size: tuple[float, float, float]
    volume: float
    orient: str
    scale: float
    notes: list[str]
    pieces: int = 1


def export_print(shape, relief_mesh, path: str, ps: PrintSettings, tolerance: float = 0.01,
                 name: str = "SketchCAD part", pm: PrintMesh | None = None) -> PrintExport:
    """Write a print-ready STL or 3MF: clean closed mesh, oriented, shrink-compensated, on the plate."""
    pm = pm or print_mesh(shape, relief_mesh, tolerance)
    if not path.lower().endswith((".3mf", ".stl")):
        raise ValueError("Print files are .3mf or .stl")
    w, orient, k = placed(pm, ps)
    f = pm.f
    notes = list(pm.notes)
    if ps.sprue > 0 or any(b > 0 for b in ps.bed):
        from .bigprint import add_sprue, arrange, split_for_bed
        if not pm.closed:
            notes.append("The mesh isn't a closed solid, so no sprue was added and it wasn't cut to fit the printer.")
        else:
            if ps.sprue > 0:
                w, f = add_sprue(w, f, ps.sprue, ps.sprue_length)
                if ps.on_plate:
                    w = w - [0, 0, w[:, 2].min()]
                notes.append(f"A {ps.sprue:g} mm sprue was added under the lowest point.")
            parts, more = split_for_bed(w, f, ps.bed, ps.peg)
            notes += more
            if len(parts) > 1:
                parts = arrange(parts)
                if path.lower().endswith(".3mf"):
                    write_3mf_parts(path, [(f"{name} {n}", a, b) for n, a, b in parts], name)
                else:       # one STL with the pieces side by side
                    off = np.cumsum([0] + [len(a) for _, a, _ in parts])
                    write_stl(path, np.concatenate([a for _, a, _ in parts]),
                              np.concatenate([b + o for (_, _, b), o in zip(parts, off)]))
                return PrintExport(path, sum(len(b) for _, _, b in parts), tuple(float(x) for x in np.ptp(w, 0)),
                                   pm.volume * k ** 3, orient, k, notes, len(parts))
    if path.lower().endswith(".3mf"):
        write_3mf(path, w, f, name)
    else:
        write_stl(path, w, f)
    if pm.removed:
        notes.append(f"Dropped {pm.removed} empty sliver(s) left where surfaces just touch.")
    return PrintExport(path, len(f), tuple(float(x) for x in np.ptp(w, 0)), pm.volume * k ** 3,
                       orient, k, notes)


# ----------------------------------------------------------------------------- thin walls
MAX_VOXELS = 14_000_000


@dataclass
class ThinReport:
    min_wall: float
    pitch: float                       # voxel size, mm (the check's resolution)
    areas: int                         # separate thin areas
    thinnest: float | None             # mm, estimated thickness of the thinnest area
    thin_grid: np.ndarray | None = None   # bool voxels (z, y, x), dilated a little for lookups
    origin: np.ndarray | None = None      # model coords of voxel (0, 0, 0)'s centre (x, y, z)
    area_sizes: list[float] = field(default_factory=list)   # mm^3 per thin area, biggest first

    def sample(self, pts: np.ndarray, normals: np.ndarray | None = None) -> np.ndarray:
        """True for surface points (model coords) that lie on a thin area."""
        if self.thin_grid is None or not self.areas:
            return np.zeros(len(pts), bool)
        p = np.asarray(pts, float)
        if normals is not None:
            p = p - 0.5 * self.pitch * np.asarray(normals, float)
        idx = np.round((p - self.origin) / self.pitch).astype(np.int64)[:, ::-1]   # (z, y, x)
        sh = np.array(self.thin_grid.shape)
        ok = np.all((idx >= 0) & (idx < sh), axis=1)
        out = np.zeros(len(p), bool)
        i = idx[ok]
        out[ok] = self.thin_grid[i[:, 0], i[:, 1], i[:, 2]]
        return out

    def summary(self) -> str:
        if not self.areas:
            return (f"Wall thickness: nothing thinner than {self.min_wall:g} mm "
                    f"(checked every {self.pitch:.2f} mm).")
        t = f", the thinnest about {self.thinnest:.2f} mm" if self.thinnest is not None else ""
        return (f"Wall thickness: {self.areas} area(s) thinner than {self.min_wall:g} mm{t}. "
                "They're shown in red on the model. Thicken them in the drawings, or lower the "
                "minimum wall in Print settings if your printer and casting can hold them.")


def voxelize(man, pitch: float):
    """Inside voxels (z, y, x) of a manifold, sliced layer by layer at voxel centres, and the
    model coords of voxel (0, 0, 0)."""
    import cv2
    bb = man.bounding_box()
    lo = np.array(bb[:3]) - pitch
    hi = np.array(bb[3:]) + pitch
    n = np.ceil((hi - lo) / pitch).astype(int) + 1
    grid = np.zeros((n[2], n[1], n[0]), np.uint8)
    SH = 4
    for k in range(n[2]):
        z = lo[2] + k * pitch
        # fillPoly also fills pixels the outline merely passes through; pulling the outline in
        # by half a voxel leaves (close to) the voxels whose centres are inside.
        polys = man.slice(z).offset(-0.5 * pitch).to_polygons()
        if not polys:
            continue
        pts = [np.round(((np.asarray(p) - lo[:2]) / pitch) * (1 << SH)).astype(np.int32).reshape(-1, 1, 2)
               for p in polys if len(p) >= 3]
        if pts:
            cv2.fillPoly(grid[k], pts, 1, lineType=cv2.LINE_8, shift=SH)
    return grid.astype(bool), lo


def thin_walls(pm: PrintMesh, min_wall: float, pitch: float | None = None) -> ThinReport:
    """Find parts of the model thinner than min_wall (mm)."""
    from scipy import ndimage
    from .relief import to_manifold
    ext = np.ptp(pm.v, 0) + 2 * min_wall
    if pitch is None:
        pitch = min_wall / 5.0
        pitch = max(pitch, (float(np.prod(ext)) / MAX_VOXELS) ** (1 / 3))
    man = to_manifold(pm.v, pm.f)
    inside, lo = voxelize(man, pitch)
    if not inside.any():
        return ThinReport(min_wall, pitch, 0, None)
    D = ndimage.distance_transform_edt(inside) * pitch           # depth below the surface
    r = min_wall / 2.0
    # Centres of balls of radius r that fit inside (a voxel centre this deep has a ball of
    # radius D - pitch/2 around it inside the solid).
    core = D >= r + 0.5 * pitch
    if core.any():
        reach = ndimage.distance_transform_edt(~core) * pitch    # distance to the nearest centre
    else:
        reach = np.full(inside.shape, np.inf)
    # Not reached by any ball: thinner than min_wall, or tucked into an outside corner. A 90°
    # outside corner sits within about 1.41 r of the nearest centre, a real thin wall or wire
    # runs on further than that.
    thin = inside & (reach > 1.6 * r + pitch) if core.any() else inside.copy()
    lab, nlab = ndimage.label(thin, structure=np.ones((3, 3, 3)))
    if nlab == 0:
        return ThinReport(min_wall, pitch, 0, None, origin=lo)
    idx = np.arange(1, nlab + 1)
    counts = ndimage.sum_labels(np.ones_like(lab), lab, idx)
    dmax = ndimage.maximum(D, lab, idx)
    # Specks of a voxel or two are slicing noise at a surface, not a wall.
    keep = counts * pitch ** 3 >= max(2.0 * pitch ** 3, (0.25 * min_wall) ** 3)
    if not keep.any():
        return ThinReport(min_wall, pitch, 0, None, origin=lo)
    good = np.isin(lab, idx[keep])
    grid = ndimage.binary_dilation(good, iterations=1)
    rep = ThinReport(min_wall, pitch, int(keep.sum()), None, grid, lo,
                     sorted((counts[keep] * pitch ** 3).tolist(), reverse=True))
    # How thin: voxels only say "thinner than min_wall"; shoot rays straight into the part from
    # surface points on each thin area and take the typical distance to the far side.
    vn = mesh_normals(pm.v, pm.f)
    big_lab = ndimage.grey_dilation(np.where(good, lab, 0), size=(3, 3, 3))
    q = pm.v - 0.5 * pitch * vn
    ii = np.round((q - lo) / pitch).astype(np.int64)[:, ::-1]
    ok = np.all((ii >= 0) & (ii < np.array(lab.shape)), axis=1)
    vl = np.zeros(len(q), np.int64)
    vl[ok] = big_lab[ii[ok, 0], ii[ok, 1], ii[ok, 2]]
    rng = np.random.default_rng(0)
    est = []
    for k in idx[keep]:
        vids = np.nonzero(vl == k)[0]
        if len(vids) > 48:
            vids = rng.choice(vids, 48, replace=False)
        ds = []
        for i in vids:
            a = pm.v[i] - vn[i] * 1e-4
            b = pm.v[i] - vn[i] * (3 * min_wall)
            hits = [h.distance for h in man.ray_cast(a.tolist(), b.tolist())]
            if hits:
                ds.append(min(hits) * 3 * min_wall)
        if ds:
            est.append(float(np.median(ds)))
        else:
            est.append(float(max(2 * dmax[k - 1] - 0.5 * pitch, pitch)))
    rep.thinnest = min(est)
    return rep


# ----------------------------------------------------------------------------- slicers
# (label, commands on PATH, flatpak ids). Searched in this order.
SLICERS = (
    ("PrusaSlicer", ("prusa-slicer", "PrusaSlicer", "prusaslicer"), ("com.prusa3d.PrusaSlicer",)),
    ("OrcaSlicer", ("orca-slicer", "OrcaSlicer", "orcaslicer"), ("com.orcaslicer.OrcaSlicer", "io.github.softfever.OrcaSlicer")),
    ("Bambu Studio", ("bambu-studio", "BambuStudio"), ("com.bambulab.BambuStudio",)),
    ("SuperSlicer", ("superslicer", "SuperSlicer"), ("com.superslicer.SuperSlicer",)),
    ("UltiMaker Cura", ("cura", "UltiMaker-Cura", "ultimaker-cura"), ("com.ultimaker.cura",)),
    ("Lychee Slicer", ("lychee", "LycheeSlicer", "lycheeslicer"), ()),
    ("CHITUBOX", ("chitubox", "CHITUBOX"), ()),
    ("VoxelDance Tango", ("tango",), ()),
)


def find_slicers() -> list[tuple[str, list[str]]]:
    """Slicers installed on this machine: (label, command to run with the file appended)."""
    found = []
    flatpaks = set()
    if shutil.which("flatpak"):
        try:
            out = subprocess.run(["flatpak", "list", "--app", "--columns=application"], capture_output=True,
                                 text=True, timeout=5).stdout
            flatpaks = {ln.strip() for ln in out.splitlines() if ln.strip()}
        except (OSError, subprocess.SubprocessError):
            pass
    home = os.path.expanduser("~")
    appimage_dirs = [os.path.join(home, d) for d in ("Applications", "AppImages", "Downloads", "bin", ".local/bin")]
    for label, cmds, fps in SLICERS:
        cmd = next((shutil.which(c) for c in cmds if shutil.which(c)), None)
        if cmd:
            found.append((label, [cmd]))
            continue
        fp = next((x for x in fps if x in flatpaks), None)
        if fp:
            found.append((label, ["flatpak", "run", fp]))
            continue
        key = label.split()[0].lower().replace("ultimaker", "cura")
        for d in appimage_dirs:
            try:
                hits = sorted(fn for fn in os.listdir(d) if fn.lower().endswith(".appimage") and key in fn.lower())
            except OSError:
                continue
            if hits:
                found.append((label, [os.path.join(d, hits[-1])]))
                break
    return found


def launch(cmd: list[str], path: str) -> None:
    subprocess.Popen([*cmd, path], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
