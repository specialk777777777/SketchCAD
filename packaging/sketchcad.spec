# PyInstaller recipe for the Linux and Windows apps:  pyinstaller packaging/sketchcad.spec
import os
import sys

from PyInstaller.utils.hooks import collect_all, copy_metadata

here = SPECPATH
root = os.path.dirname(here)
pkg = os.path.join(root, "sketchcad")
# The sources go along as files too: the build cache is keyed on a hash of them.
datas = [(os.path.join(pkg, f), "sketchcad") for f in os.listdir(pkg) if f.endswith(".py")]
binaries, hidden = [], ["sketchcad." + f[:-3] for f in os.listdir(pkg) if f.endswith(".py") and not f.startswith("__")]
for name in ("cadquery", "OCP", "cadquery_ocp_novtk", "manifold3d", "pyqtgraph.opengl", "OpenGL"):
    try:
        d, b, h = collect_all(name)
    except Exception as ex:
        print("not collected:", name, ex)
        continue
    datas += d
    binaries += b
    hidden += h
for name in ("cadquery", "ezdxf", "numpy"):
    datas += copy_metadata(name)

a = Analysis([os.path.join(here, "launcher.py")], pathex=[root], datas=datas, binaries=binaries, hiddenimports=hidden,
             excludes=["vtkmodules", "vtk", "casadi", "nlopt", "trame", "tkinter", "matplotlib", "IPython", "numba",
                       "pytest", "PySide6.QtWebEngineCore", "PySide6.QtQml", "PySide6.QtQuick", "PyQt5", "PyQt6"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SketchCAD", console=False,
          icon=os.path.join(here, "sketchcad.ico") if sys.platform == "win32" else None)
coll = COLLECT(exe, a.binaries, a.datas, name="SketchCAD")
