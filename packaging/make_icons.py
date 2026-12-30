"""Draw the app icon (the desktop app's own) at every size the packages and the web app need.
Run it again only if the icon changes:  python packaging/make_icons.py"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from sketchcad import petrel_qt as P  # noqa: E402
from sketchcad.app import _icon_glyph  # noqa: E402

app = QApplication([])
icon = QIcon(P.app_icon(_icon_glyph))
web = os.path.join(HERE, "..", "web", "static")
for size, path in ((180, f"{web}/icon-180.png"), (192, f"{web}/icon-192.png"), (512, f"{web}/icon-512.png"),
                   (256, f"{HERE}/sketchcad.png"), (256, f"{HERE}/sketchcad.ico")):
    pm = icon.pixmap(size, size)
    if pm.width() != size:
        pm = pm.scaled(size, size)
    if "web" in path:                  # home-screen icons can't be see-through
        out = QPixmap(size, size)
        out.fill(QColor(P.C["room"]))
        k = QPainter(out)
        m = size // 9
        k.setRenderHint(QPainter.SmoothPixmapTransform)
        k.drawPixmap(m, m, size - 2 * m, size - 2 * m, pm)
        k.end()
        pm = out
    assert pm.save(path), path
    print(path, pm.width())
