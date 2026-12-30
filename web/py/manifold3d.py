"""The parts of the manifold3d Python API that SketchCAD uses, on top of manifold's own
WebAssembly build (npm package manifold-3d), because there is no manifold3d wheel for Pyodide.
web/static/worker.js puts the loaded module on globalThis.manifoldWasm before this is imported."""
from __future__ import annotations

import enum
import types

import js
import numpy as np
from pyodide.ffi import to_js

_w = js.globalThis.manifoldWasm


class Error(enum.Enum):
    NoError = "NoError"
    NonFiniteVertex = "NonFiniteVertex"
    NotManifold = "NotManifold"
    VertexOutOfBounds = "VertexOutOfBounds"
    MissingPositionProperties = "MissingPositionProperties"
    Unknown = "Unknown"

    @classmethod
    def _missing_(cls, value):
        return cls.Unknown


class OpType(enum.Enum):
    Add = "union"
    Subtract = "difference"
    Intersect = "intersection"


def _arr(a, dtype):
    return to_js(np.ascontiguousarray(a, dtype).reshape(-1))


def _polys(contours):
    if isinstance(contours, np.ndarray) and contours.ndim == 2:
        contours = [contours]
    return to_js([np.asarray(c, float).reshape(-1, 2).tolist() for c in contours])


class _Held:
    """Owns a C++ object of the wasm module and frees it with the Python object."""

    def __init__(self, obj):
        self._o = obj

    def __del__(self):
        try:
            self._o.delete()
            self._o.destroy()
        except Exception:  # noqa: BLE001  (interpreter shutting down, or already freed)
            pass


class Mesh:
    def __init__(self, vert_properties, tri_verts, tolerance: float = 0.0, **_kw):
        self.vert_properties = np.ascontiguousarray(vert_properties, np.float32)
        self.tri_verts = np.ascontiguousarray(tri_verts, np.uint32)
        self.tolerance = tolerance
        self._merge = None

    def _js(self):
        opts = js.Object.new()
        opts.numProp = int(self.vert_properties.shape[1])
        opts.vertProperties = _arr(self.vert_properties, np.float32)
        opts.triVerts = _arr(self.tri_verts, np.uint32)
        if self.tolerance:
            opts.tolerance = self.tolerance
        if self._merge:
            opts.mergeFromVert, opts.mergeToVert = self._merge
        return _w.Mesh.new(opts)

    def merge(self) -> "Mesh":
        m = self._js()
        m.merge()
        out = Mesh(self.vert_properties, self.tri_verts, self.tolerance)
        out._merge = (m.mergeFromVert, m.mergeToVert)
        return out


class Manifold(_Held):
    def __init__(self, mesh: Mesh | None = None):
        self._status = Error.NoError
        if mesh is None:
            super().__init__(_w.Manifold.union(to_js([])))
            return
        # The JavaScript constructor throws where Python hands back an empty solid with a status.
        try:
            super().__init__(_w.Manifold.new(mesh._js()))
            self._status = Error(str(self._o.status()))
        except Exception as ex:  # noqa: BLE001
            self._status = next((e for e in Error if e.value.lower() in str(ex).lower().replace(" ", "")),
                                Error.NotManifold)
            super().__init__(_w.Manifold.union(to_js([])))

    @classmethod
    def _of(cls, obj) -> "Manifold":
        m = cls.__new__(cls)
        _Held.__init__(m, obj)
        m._status = Error.NoError
        return m

    @staticmethod
    def batch_boolean(parts, op: OpType) -> "Manifold":
        return Manifold._of(getattr(_w.Manifold, op.value)(to_js([p._o for p in parts])))

    @staticmethod
    def compose(parts) -> "Manifold":
        return Manifold.batch_boolean(parts, OpType.Add)

    @staticmethod
    def cube(size=(1.0, 1.0, 1.0), center: bool = False) -> "Manifold":
        return Manifold._of(_w.Manifold.cube(to_js([float(s) for s in size]), center))

    @staticmethod
    def sphere(radius: float, circular_segments: int = 0) -> "Manifold":
        return Manifold._of(_w.Manifold.sphere(radius, circular_segments))

    @staticmethod
    def cylinder(height: float, radius_low: float, radius_high: float = -1.0, circular_segments: int = 0,
                 center: bool = False) -> "Manifold":
        return Manifold._of(_w.Manifold.cylinder(height, radius_low, radius_high, circular_segments, center))

    def status(self) -> Error:
        return self._status

    def is_empty(self) -> bool:
        return bool(self._o.isEmpty())

    def volume(self) -> float:
        return float(self._o.volume())

    def surface_area(self) -> float:
        return float(self._o.surfaceArea())

    def num_tri(self) -> int:
        return int(self._o.numTri())

    def num_vert(self) -> int:
        return int(self._o.numVert())

    def genus(self) -> int:
        return int(self._o.genus())

    def bounding_box(self):
        b = self._o.boundingBox()
        return (*b.min.to_py(), *b.max.to_py())

    def decompose(self) -> list["Manifold"]:
        return [Manifold._of(p) for p in self._o.decompose()]

    def translate(self, t) -> "Manifold":
        return Manifold._of(self._o.translate(to_js([float(x) for x in t])))

    def rotate(self, r) -> "Manifold":
        return Manifold._of(self._o.rotate(to_js([float(x) for x in r])))

    def scale(self, s) -> "Manifold":
        s = [float(s)] * 3 if np.isscalar(s) else [float(x) for x in s]
        return Manifold._of(self._o.scale(to_js(s)))

    def transform(self, m) -> "Manifold":
        """m: 3 x 4, as in Python's manifold3d. JavaScript wants all 16 numbers, column by column."""
        full = np.vstack([np.asarray(m, float).reshape(3, 4), [0.0, 0.0, 0.0, 1.0]])
        return Manifold._of(self._o.transform(to_js(full.T.reshape(-1).tolist())))

    def ray_cast(self, origin, endpoint) -> list:
        return [types.SimpleNamespace(distance=float(h.distance))
                for h in self._o.rayCast(to_js([float(x) for x in origin]), to_js([float(x) for x in endpoint]))]

    def refine_to_length(self, length: float) -> "Manifold":
        return Manifold._of(self._o.refineToLength(float(length)))

    def simplify(self, tolerance: float = 0.0) -> "Manifold":
        return Manifold._of(self._o.simplify(float(tolerance)))

    def split_by_plane(self, normal, origin_offset: float) -> tuple["Manifold", "Manifold"]:
        a, b = self._o.splitByPlane(to_js([float(x) for x in normal]), float(origin_offset))
        return Manifold._of(a), Manifold._of(b)

    def slice(self, height: float = 0.0) -> "CrossSection":
        return CrossSection._of(self._o.slice(float(height)))

    def to_mesh(self) -> Mesh:
        m = self._o.getMesh()
        n = int(m.numProp)
        return Mesh(np.asarray(m.vertProperties.to_py(), np.float32).reshape(-1, n),
                    np.asarray(m.triVerts.to_py(), np.uint32).reshape(-1, 3))

    def __add__(self, o):
        return Manifold._of(self._o.add(o._o))

    def __sub__(self, o):
        return Manifold._of(self._o.subtract(o._o))

    def __xor__(self, o):
        return Manifold._of(self._o.intersect(o._o))


class CrossSection(_Held):
    def __init__(self, contours=()):
        super().__init__(_w.CrossSection.new(_polys(contours)))

    @classmethod
    def _of(cls, obj) -> "CrossSection":
        c = cls.__new__(cls)
        _Held.__init__(c, obj)
        return c

    def is_empty(self) -> bool:
        return bool(self._o.isEmpty())

    def area(self) -> float:
        return float(self._o.area())

    def to_polygons(self) -> list[np.ndarray]:
        return [np.array(p, float) for p in self._o.toPolygons().to_py()]

    def offset(self, delta: float, join_type: str = "Round", miter_limit: float = 2.0,
               circular_segments: int = 0) -> "CrossSection":
        return CrossSection._of(self._o.offset(float(delta), getattr(join_type, "name", join_type),
                                               miter_limit, circular_segments))

    def extrude(self, height: float, n_divisions: int = 0, twist_degrees: float = 0.0) -> Manifold:
        return Manifold._of(self._o.extrude(float(height), n_divisions, twist_degrees))

    def __add__(self, o):
        return CrossSection._of(self._o.add(o._o))

    def __sub__(self, o):
        return CrossSection._of(self._o.subtract(o._o))

    def __xor__(self, o):
        return CrossSection._of(self._o.intersect(o._o))
