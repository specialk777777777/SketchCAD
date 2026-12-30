"""Import CadQuery without the large libraries SketchCAD never touches: VTK (CadQuery's own
viewer), CasADi and NLopt (its assembly and sketch constraint solvers). They don't exist for the
browser, and leaving them out makes the packaged desktop apps several hundred MB smaller. Call
install() before anything imports cadquery; a normal pip install doesn't need this."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import types

ABSENT = ("vtkmodules", "casadi", "nlopt", "trame")
# OCP is one compiled module, not a package, so its missing parts can't go through a finder.
ABSENT_OCP = ("OCP.IVtk", "OCP.IVtkOCC", "OCP.IVtkVTK")


class _Absent:
    """Stands in for any class or function of a missing library: fine to import, not to use."""

    def __init__(self, *_a, **_k):
        raise RuntimeError("This CadQuery feature isn't part of this version of SketchCAD.")


class _Module(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (_Absent,), {"__module__": self.__name__})


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if any(name == a or name.startswith(a + ".") for a in ABSENT):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Module(spec.name)

    def exec_module(self, module):
        pass


def _index_counts() -> None:
    """A browser's Python is 32-bit, where np.repeat and np.bincount refuse the 64-bit counts and
    indices this code uses everywhere. They always fit, so convert them."""
    import functools

    import numpy as np
    repeat, bincount = np.repeat, np.bincount

    @functools.wraps(repeat)
    def _repeat(a, repeats, axis=None):
        return repeat(a, np.asarray(repeats).astype(np.intp), axis)

    @functools.wraps(bincount)
    def _bincount(x, weights=None, minlength=0):
        return bincount(np.asarray(x).astype(np.intp), weights, minlength)

    np.repeat, np.bincount = _repeat, _bincount


def install() -> None:
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
        if sys.maxsize < 2 ** 32:
            _index_counts()
    for name in ABSENT_OCP:
        sys.modules.setdefault(name, _Module(name))
