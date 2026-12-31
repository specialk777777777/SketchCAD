"""OpenGL on Windows without a graphics driver (remote desktops, virtual machines, some old PCs).
Qt then draws with its own software copy, opengl32sw.dll. PyOpenGL would still call the system's
opengl32.dll, where no drawing is going on, and crash: point it at the copy Qt is using."""
from __future__ import annotations

import sys


def prepare() -> None:
    """Call with a QApplication running, before pyqtgraph.opengl is imported. Raises RuntimeError
    if the 3D view can't work here."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext
    ctx, surface = QOpenGLContext(), QOffscreenSurface()
    surface.create()
    if not ctx.create() or not ctx.makeCurrent(surface):
        raise RuntimeError("this PC's graphics driver has no OpenGL")
    version = ctx.format().version()
    ctx.doneCurrent()
    if tuple(version) < (2, 0):
        raise RuntimeError("this PC's graphics driver only has OpenGL %d.%d" % tuple(version))
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetModuleHandleW.restype, k.GetModuleHandleW.argtypes = wintypes.HMODULE, [wintypes.LPCWSTR]
    k.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    handle = k.GetModuleHandleW("opengl32sw.dll")
    if not handle:
        return                                  # a real driver: both use the system's library
    path = ctypes.create_unicode_buffer(32768)
    k.GetModuleFileNameW(handle, path, len(path))
    use_library(ctypes.WinDLL(path.value, ctypes.RTLD_GLOBAL))
    print("no graphics driver: drawing with", path.value)


def use_library(lib) -> None:
    """Make PyOpenGL call this copy of OpenGL. Importing OpenGL.platform already looks the usual
    library up, so what it remembers of that is dropped and worked out again."""
    from OpenGL import platform
    p = platform.PLATFORM
    for name in ("OpenGL", "WGL", "getExtensionProcedure", "GetCurrentContext", "CurrentContextIsValid"):
        vars(p).pop(name, None)
    p.GL = lib
    p.install(vars(platform))
