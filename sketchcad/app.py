"""Desktop GUI (PySide6).

Layout: views list on the left, the drawing canvas (or the 3D preview tab) in the middle,
the selected view's settings and its dimensions on the right.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import (QAction, QActionGroup, QBrush, QColor, QFont, QIcon, QImage, QImageReader, QKeySequence,
                           QPainterPath, QPen, QPixmap, QShortcut, QTransform)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGraphicsItem,
                               QGraphicsPixmapItem,
                               QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem,
                               QGraphicsView, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPushButton, QSlider, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QScrollArea, QStackedWidget, QTreeWidget, QTreeWidgetItem, QMenu,
                               QInputDialog, QToolButton,
                               QTabWidget, QToolBar, QVBoxLayout, QWidget)

from .model import (BLEND_MODES, FIT_MODES, RAIL_FITS, REPEAT_MODES, SECTION_MODES, SECTION_PLANES, STEP_OPS, SYMMETRY_MODES,
                    VIEW_KINDS,
                    Dimension, Project, Relief, Settings, Step, View)
from .curves import fit_outline
from . import petrel_qt as P
from .ringsizes import ring_size_to_diameter
from .assist import (GHOST_COLORS, PREFS, InlineSize, Magnifier, ProjectDialog, draw_grid, ghost_pixmap)
from .layout import (accuracy_for, aligned_origin, compare, frames, ghost, grid_step, guides, shared_axes,
                     visible_grid)
from . import cleanup
from .silhouette import outlines, view_ink, work_scale
from .snapping import SnapEngine, to_grid

DIM_COLOR = QColor(P.C["red"])
AXIS_COLOR = QColor(30, 120, 220)
CROP_COLOR = QColor(20, 160, 90)
OUTLINE_COLOR = QColor(255, 140, 0)
LINK_COLOR = QColor(150, 40, 200)
ORIGIN_COLOR = QColor(0, 150, 150)
RELIEF_COLOR = QColor(230, 40, 200)
BRIDGE_COLOR = QColor(200, 0, 220)
PAPER_COLOR = QColor(236, 240, 240, 225)
BRUSH_TOOLS = ("erase", "draw", "flip")
SCALE_COLOR = QColor(20, 110, 60)
DIM_NAMES = {"h": "horizontal", "v": "vertical", "a": "aligned", "d": "diameter Ø",
             "r": "radius R", "ang": "angle"}

KIND_HELP = {
    "front": "Front view: image right = X (width), image up = Z (height).",
    "side": "Right side view: image right = Y (depth), image up = Z (height).",
    "top": "Top view: image right = X (width), image up = Y (depth, away from you).",
    "section": "Section: 'revolve' spins the profile around the axis you draw; 'loft' makes it one "
               "station of a blend between several sections (around the axis: station = angle, "
               "clockwise from 12 o'clock in the front view; no axis: station = mm along the "
               "plane's normal); 'extrude' pushes it straight through.",
    "path": "Path: one line drawn in the chosen plane (open, or closed like a ring's circumference), "
            "traced along the middle of the stroke. Sections set to 'sweep' are carried along it: "
            "their origin rides on the line, their top points away from it (outward on a closed path). "
            "Several profiles blend along the path; place each with a Section line on the path. "
            "Draw it as two lines (rails) and the profile is fitted between them: its bottom on one, "
            "its top on the other.",
    "detail": "Detail view: kept with the project for reference, not used for geometry yet.",
    "reference": "Reference image: not used for geometry.",
}


def np_to_qimage(gray: np.ndarray) -> QImage:
    h, w = gray.shape
    return QImage(gray.data, w, h, w, QImage.Format_Grayscale8).copy()


def load_pixmap(path: str) -> QPixmap:
    """The picture the right way up: phone photos say which way they were held in their EXIF data,
    and OpenCV (which reads the lines) follows it, so the screen has to as well."""
    r = QImageReader(path)
    r.setAutoTransform(True)
    return QPixmap.fromImage(r.read())


# ----------------------------------------------------------------------------- dialogs
class SettingsDialog(QDialog):
    def __init__(self, parent, st: Settings):
        super().__init__(parent)
        self.setWindowTitle("Model settings")
        f = QFormLayout(self)
        self.blend = QComboBox()
        self.blend.addItems(BLEND_MODES)
        self.blend.setCurrentText(st.blend)
        self.blend.setToolTip("How a loft changes between your sections:\n"
                              "catmull-rom: smooth curve through every section (most natural)\n"
                              "smoothstep: eases in and out of each section, flat at the stations\n"
                              "linear: straight change from one section to the next")
        self.loft_smooth = QCheckBox("Smooth loft surface (off = ruled / faceted between steps)")
        self.loft_smooth.setChecked(st.loft_smooth)
        self.samples = QSpinBox()
        self.samples.setRange(8, 120)
        self.samples.setValue(st.loft_samples)
        self.samples.setToolTip("Intermediate sections in a loft. More = truer blend, slower build.")
        self.fillet = QDoubleSpinBox()
        self.fillet.setRange(0, 5000)
        self.fillet.setDecimals(2)
        self.fillet.setSuffix(" mm")
        self.fillet.setValue(st.fillet)
        self.fillet.setToolTip("Round every edge of the finished model (0 = off)")
        self.tol = QDoubleSpinBox()
        self.tol.setRange(0.001, 20)
        self.tol.setDecimals(3)
        self.tol.setSingleStep(0.005)
        self.tol.setSuffix(" mm")
        self.tol.setValue(st.stl_tolerance)
        self.tol.setToolTip("Largest gap between the STL triangles and the true surface.\n"
                            "Models over about 200 mm use a little more, in step with their size.")
        self.blob = QDoubleSpinBox()
        self.blob.setRange(0, 5)
        self.blob.setDecimals(2)
        self.blob.setSuffix(" % of image")
        self.blob.setValue(st.min_area_frac * 100)
        self.blob.setToolTip("Closed shapes smaller than this are treated as specks and ignored")
        f.addRow("Loft blending", self.blend)
        f.addRow(self.loft_smooth)
        f.addRow("Loft steps", self.samples)
        f.addRow("Round all edges", self.fillet)
        f.addRow("STL accuracy", self.tol)
        f.addRow("Ignore shapes under", self.blob)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def apply(self, st: Settings):
        st.blend = self.blend.currentText()
        st.loft_smooth = self.loft_smooth.isChecked()
        st.loft_samples = self.samples.value()
        st.fillet = self.fillet.value()
        st.stl_tolerance = self.tol.value()
        st.min_area_frac = self.blob.value() / 100
def typed_ring_size(text: str) -> tuple[float, str] | None:
    """(inner diameter, label) for a size typed as "US 7", "uk n 1/2" or "EU 54"; None if it isn't one."""
    t = text.strip().upper().replace("1/2", "½")
    for i, names in enumerate((("US", "CA"), ("UK", "AU"), ("EU", "ISO"))):
        for n in names:
            if t.startswith(n):
                d = ring_size_to_diameter(i, t[len(n):])
                return (d, f"ID ({n} {t[len(n):].strip()})") if d else None
    return None


class DimensionDialog(QDialog):
    def __init__(self, parent, dim: Dimension):
        super().__init__(parent)
        self.setWindowTitle("Dimension")
        f = QFormLayout(self)
        self.value = QDoubleSpinBox()
        self.value.setRange(0.001, 1000000)
        self.value.setDecimals(3)
        self.value.setSuffix("°" if dim.orient == "ang" else " mm")
        self.value.setValue(dim.value or (90.0 if dim.orient == "ang" else 1.0))
        self.orient = QComboBox()
        self.kinds = ["ang"] if dim.orient == "ang" else ["h", "v", "a", "d", "r"]
        help_ = {"h": "horizontal distance", "v": "vertical distance", "a": "straight distance along the line",
                 "d": "diameter (across a circle: sets width and height)", "r": "radius (centre to edge)",
                 "ang": "angle between the two arms"}
        self.orient.addItems([f"{DIM_NAMES[k]}: {help_[k]}" for k in self.kinds])
        self.orient.setCurrentIndex(self.kinds.index(dim.orient) if dim.orient in self.kinds else 0)
        self.label = QLineEdit(dim.label)
        self.label.setPlaceholderText("optional, e.g. ID, band width")
        ring = QHBoxLayout()
        self.ring_sys = QComboBox()
        self.ring_sys.addItems(["US/CA size", "UK/AU letter", "EU/ISO size (circumference)"])
        self.ring_size = QLineEdit()
        self.ring_size.setPlaceholderText("e.g. 7, 7.5, N½, 54")
        b = QPushButton("→ inner Ø")
        b.clicked.connect(self._from_ring_size)
        ring.addWidget(self.ring_sys)
        ring.addWidget(self.ring_size)
        ring.addWidget(b)
        f.addRow("Value", self.value)
        f.addRow("Ring size", ring)
        f.addRow("Measures", self.orient)
        f.addRow("Label", self.label)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.value.selectAll()

    def _from_ring_size(self):
        d = ring_size_to_diameter(self.ring_sys.currentIndex(), self.ring_size.text())
        if d is None:
            QMessageBox.information(self, "Ring size", "Couldn't read that size.")
            return
        self.value.setValue(d)
        if not self.label.text():
            self.label.setText(f"ID ({self.ring_size.text().strip()})")

    def apply(self, dim: Dimension):
        dim.value = self.value.value()
        dim.orient = self.kinds[self.orient.currentIndex()]
        dim.label = self.label.text().strip()


# ----------------------------------------------------------------------------- canvas
def relief_qtransform(r: Relief, w: int, h: int) -> QTransform:
    """Item transform that puts a depth map's pixmap where relief.relief_affine says."""
    t = QTransform()
    t.translate(r.x, r.y)
    t.rotate(-r.rotation)
    t.scale(r.scale, r.scale)
    t.translate(-w / 2.0, -h / 2.0)
    return t


class Canvas(QGraphicsView):
    """Shows one view's image with its overlays and handles the drawing tools."""
    drawn = Signal(str, object)   # tool name, data (points in image pixels)
    readout = Signal(str)         # where the pointer is, for the status bar

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(self.renderHints())
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(P.C["glass"]))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)   # the rulers sit on the viewport
        self.tool = "pan"
        self.view: View | None = None
        self.image_item: QGraphicsPixmapItem | None = None
        self.outline_item: QGraphicsPixmapItem | None = None
        self.fit_items = []
        self.reading_items = []
        self._brush: list[QPointF] | None = None     # the Erase / Draw line stroke under way
        self.erase_px = 14.0        # eraser radius on screen, so zooming in makes it finer
        self.pen_w = 4.0            # the drawing's own line width, image pixels
        self.overlay_items = []
        self._drag_start: QPointF | None = None
        self._rubber = None
        self.selected_dim = -1
        self.project: Project | None = None
        self._angle_pending = None
        self.relief_items = []
        self.active_relief: Relief | None = None
        self._relief_drag = None
        self._relief_pm_cache: dict = {}
        self._handle_drag = None
        self.keep_zoom = False      # next show_view keeps the zoom and scroll (undo/redo)
        # Origin tool: points a click snaps to (outline centre, hole centres), [(x, y, label)]
        self.snap_points: list[tuple[float, float, str]] = []
        self._hover_items = []
        # Drafting aids. MainWindow fills these in (_refresh_assist).
        self.prefs = dict(PREFS)
        self.snapper = SnapEngine()
        self.frame = None                # layout.Frame of this drawing: pixels <-> mm
        self.grid_mm, self.grid_sub = 1.0, 5
        self.refs = []                   # drawings shown on this one: [(Frame, Ghost, guides)]
        self.ghost_items = []
        self.ghost_opacity = 0.45
        self.lineup_axes = (False, False)   # which way the shown drawing can be dragged
        self._ghost_drag: QPointF | None = None
        self._ghost_home = []
        self.zoomed = False
        self._press = QPointF()
        self.pending_dim: Dimension | None = None   # drawn, its size still being typed
        self._inline: InlineSize | None = None
        self.magnifier = Magnifier(self)
        self.setMouseTracking(True)
        self.set_tool("pan")

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self.image_item is None:
            return
        fr = self.frame if self.frame is not None and not self.frame.provisional else None
        if fr is not None and self.prefs["grid"]:
            area = rect.intersected(self.image_item.sceneBoundingRect())
            if not area.isEmpty():
                draw_grid(painter, area, fr, self.grid_mm, self.grid_sub, self.transform().m11())
        axes = None
        if fr is not None:
            axes = ((lambda x: float(fr.to_mm([[x, 0]])[0, 0]), lambda u: float(fr.x_px([u])[0])),
                    (lambda y: float(fr.to_mm([[0, y]])[0, 1]), lambda v: float(fr.y_px([v])[0])))
        P.draw_rulers(painter, self.viewport().rect(), self.mapToScene, unit="mm" if fr is not None else "px",
                      axes=axes)

    # ---- drafting aids
    def screen_px(self, n: float) -> float:
        """n screen pixels, in pixels of the drawing."""
        return n / max(1e-9, self.transform().m11())

    def snap(self, p: QPointF, free: bool = False, grid: bool = True) -> tuple[QPointF, str]:
        """Where a click at p lands with snapping as switched on (Alt = free), and what it caught."""
        if free or self.image_item is None:
            return p, ""
        if self.prefs["snap_lines"]:
            s = self.snapper.lines(p.x(), p.y(), self.screen_px(11))
            if s:
                return QPointF(s.x, s.y), s.label
        if grid and self.prefs["snap_grid"] and self.frame is not None and not self.frame.provisional:
            z = self.transform().m11() / min(self.frame.mm_per_px())
            s = to_grid(self.frame, p.x(), p.y(), visible_grid(self.grid_mm, self.grid_sub, z)[1])
            return QPointF(s.x, s.y), s.label
        return p, ""

    SNAP_TOOLS = ("dimension", "diameter", "radius", "angle", "axis", "section_line", "detail_circle",
                  "detail_boundary", "scale", "origin")

    def _land(self, e) -> tuple[QPointF, str]:
        """The scene point a mouse event means for the current tool: snapped, and kept level or
        upright from the drag's start while Shift is held."""
        p = self._pt(e)
        free = bool(e.modifiers() & Qt.AltModifier)
        if self.tool == "origin":
            q, name = self.snapped_origin(p, free)
            return (q, name) if name else self.snap(p, free, grid=False)
        if self.tool not in self.SNAP_TOOLS:
            return p, ""
        q, name = self.snap(p, free)
        s = self._drag_start
        if s is not None and e.modifiers() & Qt.ShiftModifier and self.tool in self.LINE_TOOLS:
            q = QPointF(q.x(), s.y()) if abs(p.x() - s.x()) >= abs(p.y() - s.y()) else QPointF(s.x(), q.y())
        return q, name

    def _aim(self, e, q: QPointF, name: str):
        """Hover feedback for the drawing tools: magnifier, snap mark, and the edge a click measures."""
        raw = self._pt(e)
        text = self._where(q)
        self.readout.emit(text + (f"   snap: {name}" if name else ""))
        if self.prefs["magnifier"]:
            self.magnifier.follow(e.position().toPoint(), raw, q, name, text)
        else:
            self.magnifier.hide()
        if self.tool == "origin":
            return                       # has its own cross
        self._clear_hover()
        if name:
            r = self.screen_px(6)
            pen = QPen(QColor(P.C["red"]), 2)
            pen.setCosmetic(True)
            it = self.scene().addRect(q.x() - r, q.y() - r, 2 * r, 2 * r, pen)
            it.setZValue(9)
            self._hover_items.append(it)
        if self.tool == "dimension" and self._drag_start is None and not e.modifiers() & Qt.AltModifier:
            ft = self.snapper.feature_at(raw.x(), raw.y(), self.screen_px(8))
            if ft is not None:
                pen = QPen(QColor(P.C["amber"]), 4)
                pen.setCosmetic(True)
                if ft.kind == "line":
                    it = self.scene().addLine(*ft.pts[0], *ft.pts[1], pen)
                elif ft.kind == "loop":
                    path = QPainterPath(QPointF(*ft.outline[0]))
                    for q0 in ft.outline[1:]:
                        path.lineTo(QPointF(*q0))
                    it = self.scene().addPath(path, pen)
                else:
                    r = ft.radius
                    it = self.scene().addEllipse(ft.centre[0] - r, ft.centre[1] - r, 2 * r, 2 * r, pen)
                it.setOpacity(0.7)
                it.setZValue(8)
                self._hover_items.append(it)

    def _where(self, q: QPointF) -> str:
        fr = self.frame
        if fr is None or fr.provisional:
            return f"{q.x():.0f}, {q.y():.0f} px"
        s = self._drag_start
        u, v = fr.to_mm([[q.x(), q.y()]])[0]
        if s is not None:
            du, dv = fr.to_mm([[q.x(), q.y()]])[0] - fr.to_mm([[s.x(), s.y()]])[0]
            return f"{np.hypot(du, dv):.4g} mm  ({abs(du):.4g} x {abs(dv):.4g})"
        return f"{fr.axes[0]} {u:.2f}  {fr.axes[1]} {v:.2f} mm"

    def measure(self, d: Dimension) -> float:
        """What a new dimension measures by the drawing's present scale (0 if it has none)."""
        if d.orient == "ang":
            a = np.arctan2(d.y2 - d.y1, d.x2 - d.x1) - np.arctan2(d.y3 - d.y1, d.x3 - d.x1)
            return float(abs((np.degrees(a) + 180) % 360 - 180))
        fr = self.frame
        if fr is None or fr.provisional:
            return 0.0
        a, b = fr.to_mm([[d.x1, d.y1], [d.x2, d.y2]])
        du, dv = abs(b - a)
        return float({"h": du, "v": dv}.get(d.orient, np.hypot(du, dv)))

    def type_size(self, at: QPointF, kinds, kind, measured, special, accept, more=None):
        """Open the size box at a point of the drawing."""
        self.close_size()
        self.magnifier.hide()

        def closed(f, *a):
            self._inline = None
            self.pending_dim = None
            self.redraw_overlays()
            self.setFocus()
            f(*a)
        self._inline = InlineSize(self.viewport(), kinds, kind, measured, special,
                                  lambda *a: closed(accept, *a), lambda: closed(lambda: None),
                                  (lambda: closed(more)) if more else None)
        self._inline.open_at(self.mapFromScene(at))

    def close_size(self):
        if self._inline is not None:
            self._inline.cancel()

    def draw_ghosts(self):
        """The other drawings shown on this one, and their edges carried across."""
        sc = self.scene()
        for it in self.ghost_items:
            if it.scene() is sc:
                sc.removeItem(it)
        self.ghost_items = []
        if self.image_item is None:
            return
        area = self.image_item.sceneBoundingRect()
        full = QRectF(area)
        for _, g, _ in self.refs:
            full = full.united(QRectF(g.x, g.y, g.alpha.shape[1] * g.scale, g.alpha.shape[0] * g.scale))
        sc.setSceneRect(full.adjusted(-200, -200, 200, 200))
        for n, (fr, g, lines) in enumerate(self.refs):
            col = QColor(*GHOST_COLORS[n % len(GHOST_COLORS)])
            h, w = g.alpha.shape
            rect = QRectF(g.x, g.y, w * g.scale, h * g.scale)
            if g.placed == "beside":           # a sheet of paper for it, off the edge of this image
                sheet = sc.addRect(rect, QPen(Qt.NoPen), QBrush(QColor(244, 241, 233)))
                sheet.setZValue(-1)
                self.ghost_items.append(sheet)
            it = sc.addPixmap(ghost_pixmap(g, col.getRgb()[:3]))
            it.setPos(g.x, g.y)
            it.setScale(g.scale)
            it.setTransformationMode(Qt.SmoothTransformation)
            it.setOpacity(self.ghost_opacity if g.placed == "on top" else min(1.0, self.ghost_opacity + 0.25))
            it.setZValue(1.7)
            self.ghost_items.append(it)
            tag = self._label(f"{fr.view.name or fr.view.kind} [{fr.view.kind}]", col,
                              QPointF(rect.center().x(), rect.top()), "below")
            self.ghost_items.append(tag)
            if n and len(self.refs) > 1:
                continue                       # guide lines from the first drawing only: more is a tangle
            pen = QPen(col, 1, Qt.DashLine)
            pen.setCosmetic(True)
            for kind, at, _name in lines:
                ln = sc.addLine(at, full.top(), at, full.bottom(), pen) if kind == "x" else \
                    sc.addLine(full.left(), at, full.right(), at, pen)
                ln.setZValue(2)
                ln.setOpacity(0.8)
                self.ghost_items.append(ln)

    def fit_all(self):
        """Zoom to the drawing and whatever is shown around it."""
        if self.image_item is not None:
            self.fitInView(self.scene().sceneRect().adjusted(160, 160, -160, -160), Qt.KeepAspectRatio)

    def keyPressEvent(self, e):
        step = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}.get(e.key())
        if self.tool == "lineup" and step and self.refs:
            n = self.screen_px(10 if e.modifiers() & Qt.ShiftModifier else 1)
            self.drawn.emit("lineup", [step[i] * n * self.lineup_axes[i] for i in (0, 1)])
            return
        super().keyPressEvent(e)

    # tools
    def set_tool(self, tool: str):
        self.tool = tool
        self._angle_pending = None
        self._clear_hover()
        self.magnifier.hide()
        self.setDragMode(QGraphicsView.ScrollHandDrag if tool == "pan" else QGraphicsView.NoDrag)
        self.viewport().setCursor(Qt.OpenHandCursor if tool == "pan" else
                                  Qt.SizeAllCursor if tool in ("relief", "lineup") else Qt.CrossCursor)
        if self.view is not None:
            self.redraw_overlays()      # grab handles show with Pan only

    def show_view(self, view: View | None):
        self.close_size()
        sc = self.scene()
        self._rubber = None
        self._drag_start = None
        sc.clear()
        self.ghost_items = []
        self.overlay_items = []
        self.fit_items = []
        self.reading_items = []
        self._brush = None
        self.relief_items = []
        self.image_item = self.outline_item = None
        self._hover_items = []
        if view is not self.view:
            self.snap_points = []
            self.snapper.clear()
            self.frame = None
            self.refs = []
        keep = self.keep_zoom and self.view is not None and view is not None \
            and self.view.image_path == view.image_path
        self.keep_zoom = False
        self.zoomed = keep          # the view was zoomed by hand: leave it alone
        self.readout.emit("")
        self.view = view
        if view is None:
            return
        pm = load_pixmap(view.image_path)
        if pm.isNull():
            sc.addText(f"Can't read {view.image_path}")
            return
        self.image_item = sc.addPixmap(pm)
        self.image_item.setZValue(0)
        sc.setSceneRect(QRectF(pm.rect()).adjusted(-200, -200, 200, 200))
        self.redraw_overlays()
        self.draw_reliefs()
        if not keep:
            QTimer.singleShot(0, lambda: self.image_item and self.fitInView(self.image_item, Qt.KeepAspectRatio))

    def set_fit(self, fitted):
        """fitted: list of segment lists in image pixel coords (x right, y down)."""
        sc = self.scene()
        for it in self.fit_items:
            sc.removeItem(it)
        self.fit_items = []
        if not fitted or self.image_item is None:
            return
        size = max(self.image_item.pixmap().width(), self.image_item.pixmap().height())
        lw = max(1.5, size / 600)
        colors = {"line": QColor(30, 110, 255), "spline": QColor(0, 170, 90), "loop": QColor(0, 170, 90)}
        for segs in fitted:
            for sg in segs:
                path = QPainterPath(QPointF(*sg.pts[0]))
                if sg.kind == "line":
                    path.lineTo(QPointF(*sg.pts[1]))
                else:
                    pts = sg.pts if sg.kind == "spline" else np.vstack([sg.pts, sg.pts[:1]])
                    for p in pts[1:]:
                        path.lineTo(QPointF(*p))
                it = sc.addPath(path, QPen(colors[sg.kind], lw))
                it.setZValue(1.5)
                self.fit_items.append(it)
                if sg.kind != "loop":
                    r = lw * 2.5
                    dot = sc.addEllipse(sg.pts[0][0] - r, sg.pts[0][1] - r, 2 * r, 2 * r,
                                        QPen(Qt.NoPen), QBrush(QColor(230, 30, 30)))
                    dot.setZValue(1.6)
                    self.fit_items.append(dot)

    def set_outline(self, mask: np.ndarray | None):
        if self.outline_item is not None:
            self.scene().removeItem(self.outline_item)
            self.outline_item = None
        if mask is None or self.image_item is None:
            return
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), np.uint8)
        inside = mask > 0
        rgba[inside] = (255, 140, 0, 70)
        edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((max(1, w // 600) + 1,) * 2, np.uint8)) > 0
        rgba[edge] = (255, 110, 0, 255)
        img = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        self.outline_item = self.scene().addPixmap(QPixmap.fromImage(img))
        self.outline_item.setZValue(1)

    def brush_radius(self) -> float:
        """Radius of the Erase / Draw line brush in image pixels."""
        if self.tool == "erase":
            return self.screen_px(self.erase_px)
        return max(0.75, self.pen_w / 2)

    def _brush_item(self, kind: str, r: float, pts):
        path = QPainterPath(pts[0])
        for p in pts[1:]:
            path.lineTo(p)
        if len(pts) == 1:
            path.lineTo(pts[0] + QPointF(0.01, 0))
        pen = QPen(PAPER_COLOR if kind == "erase" else QColor(25, 25, 30), 2 * r, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        it = self.scene().addPath(path, pen)
        it.setZValue(0.5)
        return it

    def set_reading(self, bridges, pen_w: float):
        """Touch-ups as they look on the paper, and the breaks the clean-up joined (dashed violet)."""
        for it in self.reading_items:
            if it.scene() is self.scene():
                self.scene().removeItem(it)
        self.reading_items = []
        if self.view is None or self.image_item is None:
            return
        self.pen_w = max(1.0, pen_w)
        for kind, r, xy in self.view.touch:
            if kind != "flip" and len(xy) >= 2:
                self.reading_items.append(self._brush_item(
                    kind, r, [QPointF(xy[i], xy[i + 1]) for i in range(0, len(xy) - 1, 2)]))
        pen = QPen(BRIDGE_COLOR, 3, Qt.DotLine)
        pen.setCosmetic(True)
        for b in bridges:
            path = QPainterPath(QPointF(*b[0]))
            for p in b[1:]:
                path.lineTo(QPointF(*p))
            it = self.scene().addPath(path, pen)
            it.setZValue(1.8)
            self.reading_items.append(it)

    def redraw_overlays(self):
        sc = self.scene()
        for it in self.overlay_items:
            sc.removeItem(it)
        self.overlay_items = []
        v = self.view
        if v is None or self.image_item is None:
            return
        size = max(self.image_item.pixmap().width(), self.image_item.pixmap().height())
        lw = max(2.0, size / 400)
        if v.crop:
            x, y, w, h = v.crop
            r = sc.addRect(QRectF(x, y, w, h), QPen(CROP_COLOR, lw, Qt.DashLine))
            r.setZValue(2)
            self.overlay_items.append(r)
        if v.axis:
            x1, y1, x2, y2 = v.axis
            ln = sc.addLine(x1, y1, x2, y2, QPen(AXIS_COLOR, lw, Qt.DashDotLine))
            ln.setZValue(3)
            t = self._label("revolve axis", AXIS_COLOR, QPointF((x1 + x2) / 2, (y1 + y2) / 2), "above")
            self.overlay_items += [ln, t]
        if v.scale_line:
            x1, y1, x2, y2, mm = v.scale_line
            d = Dimension(x1, y1, x2, y2, mm, "a", "scale")
            self.overlay_items += self._draw_dim(d, SCALE_COLOR, lw)
        if v.origin:
            x, y = v.origin
            r = lw * 8
            pen = QPen(ORIGIN_COLOR, lw)
            iw, ih = self.image_item.pixmap().width(), self.image_item.pixmap().height()
            guide = QPen(QColor(ORIGIN_COLOR.red(), ORIGIN_COLOR.green(), ORIGIN_COLOR.blue(), 110),
                         max(1.0, lw / 2), Qt.DashLine)
            items = [sc.addLine(0, y, iw, y, guide), sc.addLine(x, 0, x, ih, guide),
                     sc.addLine(x - r, y, x + r, y, pen), sc.addLine(x, y - r, x, y + r, pen),
                     sc.addEllipse(x - r / 2, y - r / 2, r, r, pen)]
            for it in items:
                it.setZValue(3)
                self.overlay_items.append(it)
            self.overlay_items.append(self._label("origin 0,0", ORIGIN_COLOR, QPointF(x + r, y + r), "right"))
            fr = v.frame()
            if fr and v.kind in ("front", "side", "top", "section"):
                right, up = fr[0], fr[1]
                xr = iw if not v.flip_h else 0
                yu = 0 if not v.flip_v else ih
                self.overlay_items.append(self._label(f"+{right}", ORIGIN_COLOR, QPointF(xr, y),
                                                      "left" if not v.flip_h else "right"))
                self.overlay_items.append(self._label(f"+{up}", ORIGIN_COLOR, QPointF(x, yu),
                                                      "below" if not v.flip_v else "above"))
        if self.tool == "origin":
            for sx, sy, name in self.snap_points:
                r = lw * 4
                it = sc.addEllipse(sx - r, sy - r, 2 * r, 2 * r, QPen(ORIGIN_COLOR, max(1.0, lw / 2), Qt.DotLine))
                it.setZValue(3)
                self.overlay_items.append(it)
        if v.boundary:
            cx, cy, r = v.boundary
            it = sc.addEllipse(cx - r, cy - r, 2 * r, 2 * r, QPen(LINK_COLOR, lw, Qt.DashLine))
            it.setZValue(3)
            self.overlay_items += [it, self._label("detail boundary", LINK_COLOR, QPointF(cx, cy - r), "above")]
        if self.project:
            for c in self.project.children(v):
                if not c.marker:
                    continue
                name = c.name or c.kind
                if c.kind == "detail" and len(c.marker) == 3:
                    cx, cy, r = c.marker
                    it = sc.addEllipse(cx - r, cy - r, 2 * r, 2 * r, QPen(LINK_COLOR, lw))
                    it.setZValue(3)
                    self.overlay_items += [it, self._label(f"detail: {name}", LINK_COLOR, QPointF(cx, cy - r), "above")]
                elif len(c.marker) == 4:
                    x1, y1, x2, y2 = c.marker
                    pen = QPen(LINK_COLOR, lw * 1.5, Qt.DashDotLine)
                    it = sc.addLine(x1, y1, x2, y2, pen)
                    it.setZValue(3)
                    # viewing-direction arrows at the far end
                    vx, vy = x2 - x1, y2 - y1
                    L = max(1e-6, (vx * vx + vy * vy) ** 0.5)
                    nx, ny = -vy / L * lw * 8, vx / L * lw * 8
                    ar = sc.addLine(x2, y2, x2 + nx, y2 + ny, QPen(LINK_COLOR, lw * 1.5))
                    ar.setZValue(3)
                    self.overlay_items += [it, ar, self._label(f"section: {name}", LINK_COLOR, QPointF(x2, y2), "right")]
        for i, d in enumerate(v.dimensions):
            col = QColor(P.C["amber"]) if i == self.selected_dim else DIM_COLOR
            self.overlay_items += self._draw_dim(d, col, lw)
        if self.pending_dim is not None:
            self.overlay_items += self._draw_dim(self.pending_dim, QColor(P.C["amber_lo"]), lw)
        if self.tool == "pan":
            for x, y, _ in self._handles():
                hd = QGraphicsRectItem(-3.5, -3.5, 7, 7)
                hd.setPen(QPen(QColor(P.C["bone_hi"]), 1))
                hd.setBrush(QBrush(QColor(P.C["amber"])))
                hd.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                hd.setPos(x, y)
                hd.setZValue(6)
                sc.addItem(hd)
                self.overlay_items.append(hd)

    # grab handles: in Pan mode every marker's points can be dragged to adjust it
    def _handles(self):
        """(x, y, move(x, y)) for each draggable point of the current view's markers."""
        v = self.view
        out = []
        if v is None:
            return out

        def setter(obj, ax, ay):
            def move(x, y):
                setattr(obj, ax, x)
                setattr(obj, ay, y)
            return move

        def list_pt(lst, i):
            def move(x, y):
                lst[i], lst[i + 1] = x, y
            return move

        def circle(lst):
            cx, cy, r = lst

            def centre(x, y):
                lst[0], lst[1] = x, y

            def edge(x, y):
                lst[2] = max(1.0, float(np.hypot(x - lst[0], y - lst[1])))
            return [(cx, cy, centre), (cx + r, cy, edge)]

        for d in v.dimensions:
            out += [(d.x1, d.y1, setter(d, "x1", "y1")), (d.x2, d.y2, setter(d, "x2", "y2"))]
            if d.orient == "ang":
                out.append((d.x3, d.y3, setter(d, "x3", "y3")))
        if v.scale_line:
            out += [(v.scale_line[0], v.scale_line[1], list_pt(v.scale_line, 0)),
                    (v.scale_line[2], v.scale_line[3], list_pt(v.scale_line, 2))]
        if v.origin:
            out.append((v.origin[0], v.origin[1], list_pt(v.origin, 0)))
        if v.axis:
            out += [(v.axis[0], v.axis[1], list_pt(v.axis, 0)), (v.axis[2], v.axis[3], list_pt(v.axis, 2))]
        if v.boundary:
            out += circle(v.boundary)
        if v.crop:
            c = v.crop

            def corner(fx, fy):
                def move(x, y):
                    x0, y0, x1, y1 = c[0], c[1], c[0] + c[2], c[1] + c[3]
                    if fx:
                        x1 = x
                    else:
                        x0 = x
                    if fy:
                        y1 = y
                    else:
                        y0 = y
                    c[:] = [min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)]
                return move
            out += [(c[0] + fx * c[2], c[1] + fy * c[3], corner(fx, fy)) for fx in (0, 1) for fy in (0, 1)]
        if self.project:
            for ch in self.project.children(v):
                if ch.marker and ch.kind == "detail" and len(ch.marker) == 3:
                    out += circle(ch.marker)
                elif ch.marker and len(ch.marker) == 4:
                    out += [(ch.marker[0], ch.marker[1], list_pt(ch.marker, 0)),
                            (ch.marker[2], ch.marker[3], list_pt(ch.marker, 2))]
        return out

    def _hit_handle(self, p: QPointF):
        tol = 9.0 / max(1e-9, self.transform().m11())     # 9 screen pixels
        best, bd = None, tol
        for x, y, move in self._handles():
            dd = float(np.hypot(p.x() - x, p.y() - y))
            if dd <= bd:
                best, bd = move, dd
        return best

    # depth maps
    def _relief_pixmap(self, r: Relief):
        """The depth map as a coloured overlay (dark blue = low, yellow = high)."""
        try:
            sig = (r.image_path, r.invert, r.blur, os.path.getmtime(r.image_path))
        except OSError:
            return None
        if sig not in self._relief_pm_cache:
            from .relief import ReliefError, _height_image
            try:
                g, a = _height_image(r)
            except ReliefError:
                return None
            rgb = cv2.applyColorMap((g * 255).astype(np.uint8), cv2.COLORMAP_PLASMA)[:, :, ::-1]
            alpha = np.full(g.shape, 255, np.uint8) if a is None else (a * 255).astype(np.uint8)
            rgba = np.ascontiguousarray(np.dstack([rgb, alpha]))
            h, w = g.shape
            img = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
            self._relief_pm_cache = {sig: QPixmap.fromImage(img)}  # keep one; they can be big
        return self._relief_pm_cache[sig]

    def draw_reliefs(self):
        sc = self.scene()
        for it in self.relief_items:
            sc.removeItem(it)
        self.relief_items = []
        v = self.view
        if v is None or self.image_item is None:
            return
        size = max(self.image_item.pixmap().width(), self.image_item.pixmap().height())
        lw = max(2.0, size / 400)
        from .relief import relief_corners
        for r in v.reliefs:
            active = r is self.active_relief
            if not r.enabled and not active:
                continue
            pm = self._relief_pixmap(r) if (active or r.applied) else None
            if pm is None and not active:
                continue
            if pm is not None:
                it = sc.addPixmap(pm)
                it.setTransform(relief_qtransform(r, pm.width(), pm.height()))
                it.setOpacity(r.opacity if active else r.opacity * 0.5)
                it.setTransformationMode(Qt.SmoothTransformation)
                it.setZValue(1.8)
                self.relief_items.append(it)
                c = relief_corners(r, (pm.height(), pm.width()))
                path = QPainterPath(QPointF(*c[0]))
                for p in c[1:]:
                    path.lineTo(QPointF(*p))
                path.closeSubpath()
                pen = QPen(RELIEF_COLOR, lw * (1.0 if active else 0.6),
                           Qt.DashLine if not r.applied else Qt.SolidLine)
                fr = sc.addPath(path, pen)
                fr.setZValue(1.9)
                self.relief_items.append(fr)
                state = "applied" if r.applied else "placing: drag, Shift+wheel = size, Ctrl+wheel = turn"
                t = self._label(f"depth map: {r.name or os.path.basename(r.image_path)} ({state})",
                                RELIEF_COLOR, QPointF(*c[0]), "above")
                self.relief_items.append(t)

    def _relief_editable(self) -> bool:
        r = self.active_relief
        return self.tool == "relief" and r is not None and not r.applied and self.view is not None \
            and r in self.view.reliefs

    def _label(self, text, col, anchor: QPointF, place: str):
        """Screen-sized text with a light background; stays readable at any zoom."""
        font = QFont()
        font.setPixelSize(14)
        font.setBold(True)
        ti = QGraphicsSimpleTextItem(text)
        ti.setFont(font)
        ti.setBrush(col)
        br = ti.boundingRect()
        box = QGraphicsRectItem(br.adjusted(-4, -1, 4, 1))
        box.setPen(QPen(Qt.NoPen))
        box.setBrush(QBrush(QColor(255, 255, 255, 215)))
        ti.setParentItem(box)
        box.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        box.setPos(anchor)
        if place == "above":
            box.setTransform(QTransform.fromTranslate(-br.width() / 2, -br.height() - 4))
        elif place == "below":
            box.setTransform(QTransform.fromTranslate(-br.width() / 2, 4))
        elif place == "left":
            box.setTransform(QTransform.fromTranslate(-br.width() - 10, -br.height() / 2))
        else:
            box.setTransform(QTransform.fromTranslate(6, -br.height() / 2))
        box.setZValue(5)
        self.scene().addItem(box)
        return box

    def _draw_dim(self, d: Dimension, col, lw):
        sc = self.scene()
        pen = QPen(col, lw)
        items = []
        if d.orient == "ang":
            vx, vy = d.x1, d.y1
            for (x, y) in ((d.x2, d.y2), (d.x3, d.y3)):
                items.append(sc.addLine(vx, vy, x, y, pen))
            a1 = np.degrees(np.arctan2(-(d.y2 - vy), d.x2 - vx))
            a2 = np.degrees(np.arctan2(-(d.y3 - vy), d.x3 - vx))
            span = (a2 - a1 + 540) % 360 - 180
            r = 0.35 * min(np.hypot(d.x2 - vx, d.y2 - vy), np.hypot(d.x3 - vx, d.y3 - vy))
            path = QPainterPath()
            path.arcMoveTo(QRectF(vx - r, vy - r, 2 * r, 2 * r), a1)
            path.arcTo(QRectF(vx - r, vy - r, 2 * r, 2 * r), a1, span)
            items.append(sc.addPath(path, pen))
            mid = np.radians(a1 + span / 2)
            items.append(self._label(d.text(), col, QPointF(vx + r * 1.3 * np.cos(mid), vy - r * 1.3 * np.sin(mid)), "right"))
            for it in items:
                it.setZValue(4)
            return items
        if d.orient == "r":
            t = lw * 4
            items.append(sc.addLine(d.x1 - t, d.y1, d.x1 + t, d.y1, pen))
            items.append(sc.addLine(d.x1, d.y1 - t, d.x1, d.y1 + t, pen))
        p1, p2 = QPointF(d.x1, d.y1), QPointF(d.x2, d.y2)
        # Where the measured line is drawn: projected for h/v dimensions.
        if d.orient == "h":
            ym = (d.y1 + d.y2) / 2
            a, b = QPointF(d.x1, ym), QPointF(d.x2, ym)
        elif d.orient == "v":
            xm = (d.x1 + d.x2) / 2
            a, b = QPointF(xm, d.y1), QPointF(xm, d.y2)
        else:
            a, b = p1, p2
        items.append(sc.addLine(a.x(), a.y(), b.x(), b.y(), pen))
        # extension lines from the picked points, end ticks
        thin = QPen(col, max(1.0, lw / 2), Qt.DotLine)
        for p, q in ((p1, a), (p2, b)):
            if (p - q).manhattanLength() > 1:
                items.append(sc.addLine(p.x(), p.y(), q.x(), q.y(), thin))
        vx, vy = b.x() - a.x(), b.y() - a.y()
        L = max(1e-6, (vx * vx + vy * vy) ** 0.5)
        nx, ny = -vy / L, vx / L
        t = lw * 5
        for q in (a, b):
            items.append(sc.addLine(q.x() - nx * t, q.y() - ny * t, q.x() + nx * t, q.y() + ny * t, pen))
        txt = d.text() if d.value else "?"
        mid = (a + b) / 2
        horizontal = abs(vx) >= abs(vy)
        anchor = QPointF(mid.x(), mid.y() - t) if horizontal else QPointF(mid.x() + t, mid.y())
        items.append(self._label(txt, col, anchor, "above" if horizontal else "right"))
        for it in items:
            it.setZValue(4)
        return items

    # mouse
    def wheelEvent(self, e):
        d = e.angleDelta().y() or e.angleDelta().x()
        mods = e.modifiers()
        if self._relief_editable() and mods & (Qt.ShiftModifier | Qt.ControlModifier) and d:
            r = self.active_relief
            notches = d / 120.0
            if mods & Qt.ControlModifier:
                r.rotation = (r.rotation + (5.0 if mods & Qt.ShiftModifier else 1.0) * notches + 180) % 360 - 180
            else:
                r.scale = max(1e-3, r.scale * 1.03 ** notches)
            self.draw_reliefs()
            self.drawn.emit("relief", None)
            return
        if self.tool == "erase" and mods & Qt.ShiftModifier and d:
            self.erase_px = float(np.clip(self.erase_px * 1.15 ** (d / 120.0), 3, 120))
            self._brush_hover(self._pt(e))
            return
        if self.tool == "lineup" and mods & Qt.ShiftModifier and d and self.refs:
            self.drawn.emit("lineup_scale", 1.01 ** (-d / 120.0))
            return
        self.close_size()
        self.magnifier.hide()
        self.zoomed = True
        f = 1.25 if d > 0 else 0.8
        self.scale(f, f)

    LINE_TOOLS = ("dimension", "diameter", "radius", "angle", "axis", "section_line", "scale")
    CIRCLE_TOOLS = ("detail_circle", "detail_boundary")
    TOOL_COLORS = {"dimension": DIM_COLOR, "diameter": DIM_COLOR, "radius": DIM_COLOR, "angle": DIM_COLOR,
                   "axis": AXIS_COLOR, "crop": CROP_COLOR, "section_line": LINK_COLOR,
                   "detail_circle": LINK_COLOR, "detail_boundary": LINK_COLOR, "origin": ORIGIN_COLOR,
                   "scale": SCALE_COLOR}

    def _pt(self, e):
        return self.mapToScene(e.position().toPoint())

    def _brush_hover(self, p: QPointF):
        self._clear_hover()
        if self.image_item is None:
            return
        r = self.brush_radius()
        pen = QPen(QColor(P.C["amber"]), 1.5)
        pen.setCosmetic(True)
        it = self.scene().addEllipse(p.x() - r, p.y() - r, 2 * r, 2 * r, pen)
        it.setZValue(10)
        self._hover_items.append(it)

    def _end_brush(self):
        """Hand the finished stroke over, thinned to points about a pixel off the drawn path."""
        pts, self._brush = self._brush, None
        self._clear_rubber()
        xy = np.array([[p.x(), p.y()] for p in pts], np.float32)
        if len(xy) > 2:
            xy = cv2.approxPolyDP(xy.reshape(-1, 1, 2), max(0.3, self.screen_px(0.5)), False)[:, 0, :]
        self.drawn.emit("touch", [self.tool, round(self.brush_radius(), 2),
                                  [round(float(c), 1) for c in xy.ravel()]])

    def mousePressEvent(self, e):
        if self.tool in BRUSH_TOOLS and e.button() == Qt.LeftButton and self.view and self.image_item:
            p = self._pt(e)
            if self.tool == "flip":
                self.drawn.emit("touch", ["flip", 0, [round(p.x(), 1), round(p.y(), 1)]])
            else:
                self._brush = [p]
                self._rubber = self._brush_item(self.tool, self.brush_radius(), self._brush)
            return
        if self.tool == "relief":
            if e.button() == Qt.LeftButton and self._relief_editable():
                r = self.active_relief
                self._relief_drag = (self._pt(e), r.x, r.y)
                self.viewport().setCursor(Qt.ClosedHandCursor)
                return
            if e.button() == Qt.LeftButton:
                self.window().statusBar().showMessage(
                    "Select a depth map that isn't applied yet (or press 'Move again') to place it.", 5000)
                return
        if self.tool == "lineup" and e.button() == Qt.LeftButton:
            if self.refs and any(self.lineup_axes):
                self._ghost_drag = self._pt(e)
                self._ghost_home = [(it, it.pos()) for it in self.ghost_items]
                self.viewport().setCursor(Qt.ClosedHandCursor)
            else:
                self.window().statusBar().showMessage(
                    "Nothing to line up here: open a drawing other than the base, and pick what to show over it "
                    "under Scale and line-up.", 6000)
            return
        if self.tool == "pan" and e.button() == Qt.LeftButton and self.view and self.image_item:
            move = self._hit_handle(self._pt(e))
            if move is not None:
                self._handle_drag = move
                self.setDragMode(QGraphicsView.NoDrag)
                self.viewport().setCursor(Qt.ClosedHandCursor)
                return
        if self.tool != "pan" and e.button() == Qt.LeftButton and self.view and self.image_item:
            if self._angle_pending is not None:
                vtx, arm1 = self._angle_pending
                p, _ = self._land(e)
                self._angle_pending = None
                self._clear_rubber()
                self.drawn.emit("angle", [vtx.x(), vtx.y(), arm1.x(), arm1.y(), p.x(), p.y()])
                return
            self._drag_start = None
            p, _ = self._land(e)
            self._press = self._pt(e)
            self._drag_start = p
            return
        if e.button() == Qt.MiddleButton:
            self.setDragMode(QGraphicsView.ScrollHandDrag)
        super().mousePressEvent(e)

    def _clear_rubber(self):
        if self._rubber is not None:
            self.scene().removeItem(self._rubber)
            self._rubber = None

    def snapped_origin(self, p: QPointF, free: bool = False) -> tuple[QPointF, str]:
        """Where an origin click at p lands: on a snap point within 14 screen px (unless free)."""
        if free or not self.snap_points:
            return p, ""
        tol = 14.0 / max(1e-9, self.transform().m11())
        best = min(self.snap_points, key=lambda s: (s[0] - p.x()) ** 2 + (s[1] - p.y()) ** 2)
        if np.hypot(best[0] - p.x(), best[1] - p.y()) <= tol:
            return QPointF(best[0], best[1]), best[2]
        return p, ""

    def _clear_hover(self):
        for it in self._hover_items:
            if it.scene() is self.scene():
                self.scene().removeItem(it)
        self._hover_items = []

    def _show_origin_hover(self, p: QPointF, free: bool):
        self._clear_hover()
        if self.image_item is None:
            return
        q, name = self.snapped_origin(p, free)
        if not name:
            q, name = self.snap(p, free, grid=False)
        pen = QPen(ORIGIN_COLOR, 1.5)
        pen.setCosmetic(True)
        r = 18.0 / max(1e-9, self.transform().m11())
        for it in (self.scene().addLine(q.x() - r, q.y(), q.x() + r, q.y(), pen),
                   self.scene().addLine(q.x(), q.y() - r, q.x(), q.y() + r, pen)):
            it.setZValue(9)
            self._hover_items.append(it)
        if name:
            self._hover_items.append(self._label(f"snap: {name}", ORIGIN_COLOR, QPointF(q.x() + r, q.y()), "right"))

    def leaveEvent(self, e):
        self._clear_hover()
        self.magnifier.hide()
        self.readout.emit("")
        super().leaveEvent(e)

    def mouseMoveEvent(self, e):
        p = self._pt(e)
        if self._brush is not None:
            self._brush.append(p)
            self._clear_rubber()
            self._rubber = self._brush_item(self.tool, self.brush_radius(), self._brush)
            self._brush_hover(p)
            return
        if self.tool in ("erase", "draw") and not e.buttons():
            self._brush_hover(p)
        if self._ghost_drag is not None:
            d = p - self._ghost_drag
            by = QPointF(d.x() * self.lineup_axes[0], d.y() * self.lineup_axes[1])
            for it, home in self._ghost_home:
                it.setPos(home + by)
            return
        if self.tool == "origin" and self._handle_drag is None:
            self._show_origin_hover(p, bool(e.modifiers() & Qt.AltModifier))
        if self.tool in self.SNAP_TOOLS and self.image_item is not None and self._handle_drag is None \
                and not e.buttons() & Qt.MiddleButton:
            p, name = self._land(e)
            self._aim(e, p, name)
        elif self.image_item is not None:
            self.readout.emit(self._where(p))
        if self._handle_drag is not None:
            p, name = self.snap(p, bool(e.modifiers() & Qt.AltModifier))
            if self.prefs["magnifier"]:
                self.magnifier.follow(e.position().toPoint(), self._pt(e), p, name, self._where(p))
            self._handle_drag(p.x(), p.y())
            self.redraw_overlays()
            return
        if self.tool == "pan" and not e.buttons() and self.view is not None:
            self.viewport().setCursor(Qt.PointingHandCursor if self._hit_handle(p) else Qt.OpenHandCursor)
        if self._relief_drag is not None:
            s, x0, y0 = self._relief_drag
            r = self.active_relief
            r.x, r.y = x0 + p.x() - s.x(), y0 + p.y() - s.y()
            self.draw_reliefs()
            return
        if self._angle_pending is not None:
            vtx, _ = self._angle_pending
            self._clear_rubber()
            pen = QPen(DIM_COLOR, 2)
            pen.setCosmetic(True)
            self._rubber = self.scene().addLine(vtx.x(), vtx.y(), p.x(), p.y(), pen)
            self._rubber.setZValue(10)
            return
        if self._drag_start is not None and self.tool == "origin":
            return
        if self._drag_start is not None:
            s = self._drag_start
            self._clear_rubber()
            pen = QPen(self.TOOL_COLORS.get(self.tool, DIM_COLOR), 2)
            pen.setCosmetic(True)
            if self.tool == "crop":
                self._rubber = self.scene().addRect(QRectF(s, p).normalized(), pen)
            elif self.tool in self.CIRCLE_TOOLS:
                r = ((p.x() - s.x()) ** 2 + (p.y() - s.y()) ** 2) ** 0.5
                self._rubber = self.scene().addEllipse(s.x() - r, s.y() - r, 2 * r, 2 * r, pen)
            else:
                self._rubber = self.scene().addLine(s.x(), s.y(), p.x(), p.y(), pen)
            self._rubber.setZValue(10)
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._brush is not None and e.button() == Qt.LeftButton:
            self._end_brush()
            return
        if self._ghost_drag is not None and e.button() == Qt.LeftButton:
            d = self._pt(e) - self._ghost_drag
            self._ghost_drag = None
            self.viewport().setCursor(Qt.SizeAllCursor)
            self.drawn.emit("lineup", [d.x() * self.lineup_axes[0], d.y() * self.lineup_axes[1]])
            return
        if self._handle_drag is not None and e.button() == Qt.LeftButton:
            self._handle_drag = None
            self.set_tool(self.tool)
            self.drawn.emit("edited", None)
            return
        if self._relief_drag is not None and e.button() == Qt.LeftButton:
            self._relief_drag = None
            self.viewport().setCursor(Qt.SizeAllCursor)
            self.drawn.emit("relief", None)
            return
        if self._drag_start is not None and e.button() == Qt.LeftButton:
            s = self._drag_start
            p, _ = self._land(e)
            self._drag_start = None
            self._clear_rubber()
            self._clear_hover()
            if self.tool == "origin":
                self.drawn.emit("origin", [p.x(), p.y()])
                return
            moved = (self._pt(e) - self._press).manhattanLength()
            if moved < self.screen_px(5) and self.tool == "dimension":
                # a click, not a drag: measure the edge or circle under the pointer
                ft = self.snapper.feature_at(self._press.x(), self._press.y(), self.screen_px(8))
                if ft is not None:
                    (x1, y1), (x2, y2) = ft.pts
                    dx, dy = abs(x2 - x1), abs(y2 - y1)
                    kind = "d" if ft.kind == "circle" else "h" if dy < 0.02 * dx else "v" if dx < 0.02 * dy else "a"
                    self.drawn.emit("dimension", Dimension(float(x1), float(y1), float(x2), float(y2), 0.0, kind))
                return
            if moved < self.screen_px(5) or (p - s).manhattanLength() < 1e-6 or (
                    self.tool in ("crop", "detail_circle", "detail_boundary") and moved < 4):
                return
            if self.tool == "dimension":
                dx, dy = abs(p.x() - s.x()), abs(p.y() - s.y())
                orient = "h" if dy < 0.18 * dx else "v" if dx < 0.18 * dy else "a"
                self.drawn.emit("dimension", Dimension(s.x(), s.y(), p.x(), p.y(), 0.0, orient))
            elif self.tool == "diameter":
                self.drawn.emit("dimension", Dimension(s.x(), s.y(), p.x(), p.y(), 0.0, "d"))
            elif self.tool == "radius":
                self.drawn.emit("dimension", Dimension(s.x(), s.y(), p.x(), p.y(), 0.0, "r"))
            elif self.tool == "angle":
                self._angle_pending = (s, p)
                self.window().statusBar().showMessage("Angle: now click a point on the second arm.")
            elif self.tool == "crop":
                r = QRectF(s, p).normalized()
                self.drawn.emit("crop", [r.x(), r.y(), r.width(), r.height()])
            elif self.tool in self.CIRCLE_TOOLS:
                r = ((p.x() - s.x()) ** 2 + (p.y() - s.y()) ** 2) ** 0.5
                self.drawn.emit(self.tool, [s.x(), s.y(), r])
            else:  # axis, section_line
                self.drawn.emit(self.tool, [s.x(), s.y(), p.x(), p.y()])
            return
        super().mouseReleaseEvent(e)
        if e.button() == Qt.MiddleButton:
            self.set_tool(self.tool)


# ----------------------------------------------------------------------------- 3D preview
LOOK_NAMES = {"metal": "Polished metal", "zebra": "Reflection stripes", "clay": "Clay (matte form)"}
CAMERA_VIEWS = {"Front": (0.0, -90.0), "Side": (0.0, 0.0), "Top": (90.0, -90.0), "3/4": (25.0, -50.0)}


def _qsettings():
    from PySide6.QtCore import QSettings
    return QSettings("SketchCAD", "SketchCAD")


class CollapsibleBox(QGroupBox):
    """A group box whose title folds it away: click the title to hide or show what is in it.
    Remembers its state in QSettings under ui/fold/<key>."""

    def __init__(self, title: str, key: str):
        super().__init__()
        self._title = title
        self._key = f"ui/fold/{key}"
        self._open = _qsettings().value(self._key, "true") in (True, "true")
        self.setToolTip("Click the title to fold this panel away or open it again")
        self._retitle()

    def _retitle(self):
        self.setTitle(("▾ " if self._open else "▸ ") + self._title)

    def showEvent(self, e):  # children are added after __init__, so apply the stored state here
        super().showEvent(e)
        if not self._open:
            self._apply()

    def _apply(self):
        for w in self.findChildren(QWidget, options=Qt.FindDirectChildrenOnly):
            w.setVisible(self._open)
        # folded: just the title strip (the layout's margins would otherwise keep an empty panel)
        self.setMaximumHeight(16777215 if self._open else 22)

    def set_open(self, on: bool):
        self._open = on
        self._retitle()
        self._apply()
        _qsettings().setValue(self._key, "true" if on else "false")

    def mousePressEvent(self, e):
        if e.position().y() < 24:
            self.set_open(not self._open)
            e.accept()
            return
        super().mousePressEvent(e)


def load_lighting():
    import json
    from .lighting import Lighting
    try:
        return Lighting.from_dict(json.loads(_qsettings().value("preview/lighting", "{}") or "{}"))
    except Exception:
        return Lighting()


def _make_gl_view(gl, preview):
    class GLView(gl.GLViewWidget):
        """The pyqtgraph view, with the lighting uniforms set before every paint and
        Shift+drag moving the main light."""

        def paint(self, **kw):
            m = np.array(self.viewMatrix().data(), float).reshape(4, 4).T
            _metal_shader()["u_p"] = preview.lighting.uniforms(m[:3, :3])
            super().paint(**kw)

        def mouseMoveEvent(self, ev):
            if ev.buttons() == Qt.LeftButton and ev.modifiers() & Qt.ShiftModifier:
                lpos = ev.position()
                last = getattr(self, "mousePos", lpos)
                self.mousePos = lpos
                preview.drag_light(lpos.x() - last.x(), lpos.y() - last.y())
                return
            super().mouseMoveEvent(ev)

    return GLView()


class Preview3D(QWidget):
    def __init__(self):
        super().__init__()
        self.lighting = load_lighting()
        self._size_text = "Build the model to see it here."
        self._volume = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.info = QLabel(self._size_text)
        self.info.setWordWrap(True)
        self.gl = None
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 4, 4, 0)
        for name in CAMERA_VIEWS:
            b = QPushButton(name)
            b.setToolTip(f"Look at the model from the {name.lower()}" if name != "3/4" else
                         "Three-quarter view from the front right")
            b.clicked.connect(lambda _=False, n=name: self.set_camera(n))
            bar.addWidget(b)
        b = QPushButton("Fit")
        b.setToolTip("Zoom so the whole model fits")
        b.clicked.connect(self.fit)
        bar.addWidget(b)
        self.grid_cb = QCheckBox("Grid")
        self.grid_cb.setChecked(True)
        self.grid_cb.toggled.connect(lambda on: self.grid is not None and self.grid.setVisible(on))
        bar.addWidget(self.grid_cb)
        self.axes_cb = QCheckBox("Origin")
        self.axes_cb.setChecked(True)
        self.axes_cb.setToolTip("Show the model's 0,0,0 (the Origin you marked on the drawings) with its axes:\n"
                                "X blue, Y yellow, Z green")
        self.axes_cb.toggled.connect(lambda on: self.axes is not None and self.axes.setVisible(on))
        bar.addWidget(self.axes_cb)
        bar.addStretch(1)
        b = QPushButton("Save image…")
        b.setToolTip("Save what the 3D view shows as a PNG picture")
        b.clicked.connect(self.save_image)
        bar.addWidget(b)
        self.light_btn = QPushButton("Lighting ▸")
        self.light_btn.setCheckable(True)
        self.light_btn.setToolTip("Show or hide the lighting and metal controls")
        bar.addWidget(self.light_btn)
        lay.addLayout(bar)
        mid = QSplitter(Qt.Horizontal)
        mid.setHandleWidth(6)
        self.mid_split = mid
        try:
            from . import glcheck
            glcheck.prepare()
            import pyqtgraph.opengl as gl  # noqa: F401
            self._gl_mod = gl
            self.gl = _make_gl_view(gl, self)
            self.gl.setCameraPosition(distance=60, elevation=25, azimuth=-50)
            mid.addWidget(self.gl)
        except Exception as ex:  # pragma: no cover - depends on the machine's OpenGL
            self.info.setText(f"3D preview unavailable ({ex}). Use 'Open in viewer' after building.")
        self.light_panel = self._build_light_panel()
        mid.addWidget(self.light_panel)
        mid.setStretchFactor(0, 1)
        mid.setCollapsible(0, False)
        mid.setCollapsible(mid.count() - 1, False)
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(self.info)
        self.issues = QListWidget()
        self.issues.setWordWrap(True)
        bl.addWidget(self.issues, 1)
        vsplit = QSplitter(Qt.Vertical)
        vsplit.setHandleWidth(6)
        vsplit.addWidget(mid)
        vsplit.addWidget(bottom)
        vsplit.setStretchFactor(0, 1)
        vsplit.setCollapsible(0, False)
        vsplit.setSizes([760, 110])
        self.v_split = vsplit
        lay.addWidget(vsplit, 1)
        st = _qsettings()
        for name, sp in (("preview/split_h", mid), ("preview/split_v", vsplit)):
            state = st.value(name)
            if state is not None:
                sp.restoreState(state)
        self.mesh_item = None
        self._highlight = None
        self._corners = None
        self.grid = None
        self.axes = None
        show = _qsettings().value("preview/light_panel", "true") in (True, "true")
        self.light_btn.toggled.connect(self._toggle_panel)
        self.light_btn.setChecked(show)
        self._toggle_panel(show)
        self._sync_light_ui()
        self._apply_background()

    # ---- lighting panel
    def _build_light_panel(self) -> QWidget:
        from .lighting import BACKGROUNDS, METALS, MODES, PRESETS
        box = QGroupBox(P.nameplate("Lighting", "Свет"))
        f = QFormLayout(box)
        self._light_widgets = []
        self.l_preset = QComboBox()
        self.l_preset.addItems(list(PRESETS) + ["Custom"])
        self.l_preset.setToolTip("Ready-made lighting set-ups. Moving any control below makes it Custom.")
        self.l_preset.activated.connect(self._on_preset)
        f.addRow("Preset", self.l_preset)
        self.l_mode = QComboBox()
        for m in MODES:
            self.l_mode.addItem(LOOK_NAMES[m], m)
        self.l_mode.setToolTip("Polished metal: how the finished piece looks\n"
                               "Reflection stripes: stripes bend smoothly on a fair surface and kink or\n"
                               "wobble at lumps, flat spots and creases (the way car designers check)\n"
                               "Clay: matte, shows the form without reflections")
        self.l_mode.currentIndexChanged.connect(self._on_light_change)
        f.addRow("Look", self.l_mode)
        self.l_metal = QComboBox()
        self.l_metal.addItems(list(METALS))
        self.l_metal.setToolTip("Colour in the preview, and the metal the weight under the view is worked out for")
        self.l_metal.currentIndexChanged.connect(self._on_light_change)
        f.addRow("Metal", self.l_metal)
        self.l_follow = QCheckBox("Lights turn with the view")
        self.l_follow.setToolTip("On: the lights stay where they are on screen while you turn the model.\n"
                                 "Off: the lights stay put over the model like a bench lamp, so turning\n"
                                 "the model sweeps the reflections across it.")
        self.l_follow.toggled.connect(self._on_light_change)
        f.addRow(self.l_follow)
        self.l_sliders = {}
        for key, label, lo, hi, scale, tip in (
                ("key_az", "Light direction", -180, 180, 1, "Where the main light comes from, around the model"),
                ("key_el", "Light height", -80, 90, 1, "How high the main light is (90 = straight above)"),
                ("key", "Main light", 0, 200, 100, "Brightness of the main light and its highlight"),
                ("gloss", "Highlight sharpness", 3, 250, 1, "Low = broad soft highlights, high = small crisp ones"),
                ("rim", "Back light", 0, 200, 100, "Second light from the opposite side, picks out edges"),
                ("env", "Surroundings", 0, 200, 100, "How much of the bright-above, dark-below room the metal reflects"),
                ("ambient", "Fill", 0, 100, 100, "Even light everywhere, lifts the shadows"),
                ("exposure", "Exposure", 30, 200, 100, "Overall brightness"),
                ("stripes", "Stripes", 4, 40, 1, "Number of reflection stripes")):
            s = QSlider(Qt.Horizontal)
            s.setRange(lo, hi)
            s.setToolTip(tip)
            val = QLabel()
            val.setMinimumWidth(34)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row = QHBoxLayout()
            row.addWidget(s, 1)
            row.addWidget(val)
            s.valueChanged.connect(lambda v, k=key: self._on_slider(k, v))
            self.l_sliders[key] = (s, val, scale)
            f.addRow(label, row)
        self.l_bg = QComboBox()
        self.l_bg.addItems(list(BACKGROUNDS))
        self.l_bg.currentIndexChanged.connect(self._on_light_change)
        f.addRow("Background", self.l_bg)
        reset = QPushButton("Back to Studio")
        reset.clicked.connect(lambda: self._set_preset("Studio"))
        f.addRow(reset)
        hint = QLabel("Shift+drag in the 3D view moves the main light. Drag turns the model, "
                      "Ctrl+drag or middle-drag pans, the wheel zooms.")
        hint.setWordWrap(True)
        hint.setObjectName("note")
        f.addRow(hint)
        sc = QScrollArea()
        sc.setWidget(box)
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sc.setMinimumWidth(box.minimumSizeHint().width() + 16)
        return sc

    def _toggle_panel(self, on: bool):
        self.light_panel.setVisible(on)
        if on and self.mid_split.sizes()[-1] < 230:
            sz = self.mid_split.sizes()
            total = sum(sz)
            self.mid_split.setSizes([max(total - 290, 100)] + [0] * (len(sz) - 2) + [290])
        self.light_btn.setText("Lighting ◂" if on else "Lighting ▸")
        _qsettings().setValue("preview/light_panel", "true" if on else "false")

    def _sync_light_ui(self):
        lt = self.lighting
        ws = [self.l_preset, self.l_mode, self.l_metal, self.l_follow, self.l_bg] + \
             [s for s, _, _ in self.l_sliders.values()]
        for w in ws:
            w.blockSignals(True)
        self.l_preset.setCurrentText(lt.preset if lt.preset in [self.l_preset.itemText(i)
                                                               for i in range(self.l_preset.count())] else "Custom")
        self.l_mode.setCurrentIndex(max(0, self.l_mode.findData(lt.mode)))
        self.l_metal.setCurrentText(lt.metal)
        self.l_follow.setChecked(lt.follow_camera)
        self.l_bg.setCurrentText(lt.background)
        for key, (s, val, scale) in self.l_sliders.items():
            s.setValue(int(round(getattr(lt, key) * scale)))
            val.setText(self._fmt(key, getattr(lt, key)))
        for w in ws:
            w.blockSignals(False)
        stripes = lt.mode == "zebra"
        for key, (s, _, _) in self.l_sliders.items():
            s.setEnabled(stripes if key == "stripes" else not stripes or key in ("key_az", "key_el", "exposure"))
        self.l_metal.setEnabled(lt.mode != "zebra")

    @staticmethod
    def _fmt(key, v):
        if key in ("key_az", "key_el"):
            return f"{v:.0f}°"
        if key in ("gloss", "stripes"):
            return f"{v:.0f}"
        return f"{v * 100:.0f}%"

    def _on_slider(self, key, v):
        s, val, scale = self.l_sliders[key]
        x = v / scale
        setattr(self.lighting, key, int(x) if key == "stripes" else float(x))
        val.setText(self._fmt(key, getattr(self.lighting, key)))
        self.lighting.preset = "Custom"
        self.l_preset.blockSignals(True)
        self.l_preset.setCurrentText("Custom")
        self.l_preset.blockSignals(False)
        self._lighting_changed()

    def _on_light_change(self, *_):
        lt = self.lighting
        new_mode = self.l_mode.currentData()
        if new_mode != lt.mode:
            lt.preset = "Custom"
        lt.mode = new_mode
        lt.metal = self.l_metal.currentText()
        lt.follow_camera = self.l_follow.isChecked()
        lt.background = self.l_bg.currentText()
        self._sync_light_ui()
        self._apply_background()
        if self.mesh_item is not None:
            self.mesh_item.setColor((*lt.colour, 1.0))
            if self._highlight is not None:
                self.set_highlight(self._highlight)
        self._update_info()
        self._lighting_changed()

    def _on_preset(self, _i):
        name = self.l_preset.currentText()
        if name != "Custom":
            self._set_preset(name)

    def _set_preset(self, name):
        self.lighting.apply_preset(name)
        self._sync_light_ui()
        self._lighting_changed()

    def drag_light(self, dx, dy):
        lt = self.lighting
        lt.key_az = (lt.key_az + dx * 0.5 + 180.0) % 360.0 - 180.0
        lt.key_el = float(min(90.0, max(-80.0, lt.key_el - dy * 0.5)))
        lt.preset = "Custom" if lt.mode != "zebra" else lt.preset
        self._sync_light_ui()
        self._lighting_changed()

    def _lighting_changed(self):
        import json
        _qsettings().setValue("preview/lighting", json.dumps(self.lighting.to_dict()))
        if self.gl is not None:
            self.gl.update()

    def _apply_background(self):
        from .lighting import BACKGROUNDS
        if self.gl is None:
            return
        name = self.lighting.background
        self.gl.setBackgroundColor(P.C["glass"] if name == "Dark" else BACKGROUNDS[name])
        if self.grid is not None:
            self.grid.setColor((0, 0, 0, 90) if name == "White" else (255, 255, 255, 76))

    # ---- camera
    def set_camera(self, name):
        if self.gl is None:
            return
        el, az = CAMERA_VIEWS[name]
        from pyqtgraph import Vector
        self.gl.setCameraPosition(pos=Vector(0, 0, 0), elevation=el, azimuth=az)

    def fit(self):
        if self.gl is None:
            return
        from pyqtgraph import Vector
        self.gl.setCameraPosition(pos=Vector(0, 0, 0), distance=getattr(self, "_ext", 20.0) * 2.5)

    def save_image(self):
        if self.gl is None or self.mesh_item is None:
            QMessageBox.information(self, "Save image", "Build the model first.")
            return
        p, _ = QFileDialog.getSaveFileName(self, "Save image", "model.png", "PNG image (*.png)")
        if p:
            if not p.lower().endswith(".png"):
                p += ".png"
            self.gl.grabFramebuffer().save(p)
            self.window().statusBar().showMessage(f"Saved {p}", 6000)

    # ---- content
    def show_issues(self, issues):
        self.issues.clear()
        icons = {"error": "■ ОШИБКА ·", "warning": "▲ ВНИМАНИЕ ·", "info": "· "}
        tint = {"error": P.C["alarm"], "warning": P.C["amber"], "info": P.C["label"]}
        for i in issues:
            item = QListWidgetItem(f"{icons.get(i.level, '')} {(i.view + ': ') if i.view else ''}{i.message}")
            item.setForeground(QColor(tint.get(i.level, P.C["bone"])))
            self.issues.addItem(item)
        if not issues:
            item = QListWidgetItem("● НОРМА · Drawing check: nothing missing or contradictory found.")
            item.setForeground(QColor(P.C["go"]))
            self.issues.addItem(item)

    def _update_info(self):
        text = self._size_text
        if self._volume is not None:
            from .lighting import weight_grams
            text += f"\nWeight in {self.lighting.metal}: about {weight_grams(self._volume, self.lighting.metal):.2f} g"
        self.info.setText(text)

    def set_highlight(self, report):
        """Mark the thin areas a print check found (red), or clear the marks (None)."""
        self._highlight = report
        if self.gl is None or self.mesh_item is None or self._corners is None:
            return
        cv, cn, md = self._corners
        if report is None:
            md._vertexColors = None
            md._vertexColorsIndexedByFaces = None
        else:
            # The shader reads alpha < 1 as "flagged" and paints it warning red in every look.
            cols = np.tile(np.array([*self.lighting.colour, 1.0], np.float32), (len(cv), 1))
            cols[report.sample(cv, cn)] = (0.95, 0.12, 0.08, 0.5)
            md.setVertexColors(cols)
        self.mesh_item.meshDataChanged()
        self.mesh_item.update()

    def show_mesh(self, verts: np.ndarray, faces: np.ndarray, size_text: str, volume: float | None = None,
                  stones=()):
        self._size_text, self._volume = size_text, volume
        self._update_info()
        if self.gl is None:
            return
        gl = self._gl_mod
        if self.mesh_item is not None:
            self.gl.removeItem(self.mesh_item)
        c = (verts.min(0) + verts.max(0)) / 2
        from .meshutil import shaded
        cv, cf, cn = shaded(verts, faces)
        md = gl.MeshData(vertexes=(cv - c).astype(np.float32), faces=cf)
        md._vertexNormals = cn.astype(np.float32)     # smooth shading, creases kept sharp
        self._corners = (cv, cn, md)
        self._highlight = None
        self.mesh_item = gl.GLMeshItem(meshdata=md, smooth=True, shader=_metal_shader(),
                                       color=(*self.lighting.colour, 1.0), drawEdges=False)
        self.gl.addItem(self.mesh_item)
        for it in getattr(self, "stone_items", []):
            self.gl.removeItem(it)
        self.stone_items = []
        for s in stones:
            sv, sf, sn = shaded(s.verts, s.faces, 8.0)
            smd = gl.MeshData(vertexes=(sv - c).astype(np.float32), faces=sf)
            smd._vertexNormals = sn.astype(np.float32)
            # Alpha 0.7 tells the shader it's a stone (0.5 = flagged by the print check, 1 = metal).
            it = gl.GLMeshItem(meshdata=smd, smooth=True, shader=_metal_shader(), color=(*s.colour, 0.7), drawEdges=False)
            it.setGLOptions("opaque")
            self.gl.addItem(it)
            self.stone_items.append(it)
        ext = float(np.ptp(verts, axis=0).max())
        self._ext = ext
        if self.grid is not None:
            self.gl.removeItem(self.grid)
        self.grid = gl.GLGridItem()
        self.grid.setSize(ext * 2, ext * 2)
        step = max(1.0, round(ext / 10))
        self.grid.setSpacing(step, step)
        self.grid.translate(0, 0, -float(np.ptp(verts[:, 2])) / 2 - 0.01)
        self.grid.setVisible(self.grid_cb.isChecked())
        self.gl.addItem(self.grid)
        if self.axes is not None:
            self.gl.removeItem(self.axes)
        self.axes = gl.GLAxisItem()
        a = max(1.0, ext * 0.6)
        self.axes.setSize(a, a, a)
        self.axes.translate(*(-c).astype(float))      # the mesh is shown centred; 0,0,0 sits at -c
        self.axes.setVisible(self.axes_cb.isChecked())
        self.gl.addItem(self.axes)
        self._apply_background()
        self.gl.setCameraPosition(distance=ext * 2.5)


_METAL = None


def _metal_shader():
    """The preview's shader: polished metal (soft studio reflections and highlights, so the
    surface quality shows the way it will on a polished piece), reflection stripes, or matte clay.
    Its controls come in the u_p array, see Lighting.uniforms."""
    global _METAL
    if _METAL is None:
        from pyqtgraph.opengl import shaders as S
        from .lighting import Lighting
        _METAL = S.ShaderProgram("sketchcad_metal", [
            S.VertexShader("""
                uniform mat4 u_mvp;
                uniform mat3 u_normal;
                attribute vec4 a_position;
                attribute vec3 a_normal;
                attribute vec4 a_color;
                varying vec4 v_color;
                varying vec3 v_normal;
                void main() {
                    v_normal = normalize(u_normal * a_normal);
                    v_color = a_color;
                    gl_Position = u_mvp * a_position;
                }
            """),
            S.FragmentShader("""
                #ifdef GL_ES
                precision mediump float;
                #endif
                uniform float u_p[17];
                varying vec4 v_color;
                varying vec3 v_normal;
                void main() {
                    vec3 n = normalize(v_normal);
                    if (!gl_FrontFacing) n = -n;
                    vec3 up = vec3(u_p[0], u_p[1], u_p[2]);
                    vec3 key = vec3(u_p[3], u_p[4], u_p[5]);
                    vec3 rim = vec3(u_p[6], u_p[7], u_p[8]);
                    float keyS = u_p[9], gloss = u_p[10], rimS = u_p[11], envS = u_p[12];
                    float amb = u_p[13], expo = u_p[14], mode = u_p[15], stripes = u_p[16];
                    vec3 r = reflect(vec3(0.0, 0.0, -1.0), n);
                    vec3 c;
                    if (mode > 1.5) {                                     // clay
                        float dif = max(dot(n, key), 0.0);
                        float hemi = 0.5 + 0.5 * dot(n, up);
                        float sp = pow(max(dot(r, key), 0.0), 12.0);
                        c = vec3(0.78, 0.76, 0.72) * (amb + 0.75 * keyS * dif + 0.45 * envS * hemi)
                            + vec3(0.08 * keyS * sp);
                    } else if (mode > 0.5) {                              // reflection stripes
                        float a = acos(clamp(dot(r, up), -1.0, 1.0)) / 3.14159265 * stripes;
                        float s = smoothstep(0.42, 0.58, abs(fract(a) - 0.5) * 2.0);
                        float dif = max(dot(n, key), 0.0);
                        c = mix(vec3(0.06), vec3(0.96), s) * (0.75 + 0.25 * dif);
                    } else {                                              // polished metal
                        float sky = 0.5 + 0.5 * dot(r, up);               // bright above, dark below
                        float k = pow(max(dot(r, key), 0.0), gloss);
                        float rm = pow(max(dot(r, rim), 0.0), max(2.0, gloss * 0.4));
                        float dif = max(dot(n, key), 0.0);
                        c = v_color.rgb * (amb + 0.5 * keyS * dif + envS * sky * sky)
                            + vec3(1.0, 0.95, 0.85) * (keyS * k + rimS * rm);
                    }
                    if (v_color.a > 0.6 && v_color.a < 0.8 && mode < 0.5) {   // a stone
                        float f = pow(1.0 - abs(n.z), 3.0);
                        float s = 0.5 + 0.5 * sin(r.x * 9.0 + r.y * 11.0 + n.z * 7.0);
                        c = v_color.rgb * (0.25 + 0.6 * s * s + 0.4 * (0.5 + 0.5 * dot(r, up)))
                            + vec3(keyS * pow(max(dot(r, key), 0.0), gloss) + 0.5 * f);
                    }
                    c = min(c * expo, vec3(1.0));
                    if (v_color.a < 0.6) {                               // print check: too thin
                        float l = dot(c, vec3(0.3, 0.5, 0.2));
                        c = mix(vec3(0.95, 0.1, 0.06) * (0.35 + 0.9 * l), c, 0.15);
                    }
                    gl_FragColor = vec4(c, 1.0);
                }
            """),
        ], uniforms={"u_p": Lighting().uniforms()})
    return _METAL


# ----------------------------------------------------------------------------- background build
class BuildWorker(QObject):
    done = Signal(object, object, object, object, object)  # shape (or None), Issues, step results, relief mesh, stones
    progress = Signal(str)

    def __init__(self, project: Project, upto: str | None = None):
        super().__init__()
        self.project = project
        self.upto = upto

    def run(self):
        from .advisor import Issue, check
        from .geometry import BuildError, build_report
        try:
            issues = check(self.project)
        except Exception:
            issues = [Issue("warning", None, "The drawing check itself failed:\n" + traceback.format_exc())]
        if any(i.level == "error" for i in issues):
            self.done.emit(None, issues, [], None, [])
            return
        try:
            res = build_report(self.project, upto=self.upto, progress=self.progress.emit)
            issues += [Issue("warning", None, w) for w in res.warnings]
            self.done.emit(res.shape, issues, res.steps, res.relief_mesh, res.stones)
        except Exception as ex:
            msg = str(ex) if isinstance(ex, BuildError) else traceback.format_exc()
            self.done.emit(None, issues + [Issue("error", None, msg)], [], None)


# ----------------------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self, project_path: str | None = None):
        super().__init__()
        self.project = Project()
        self.shape = None
        self.relief_mesh = None
        self.stones, self._steps_built = [], []
        self._pmesh = None
        self._build_issues = []
        self.dirty = False
        self._thread = None
        self.resize(1400, 860)

        self._cur_view: str | None = None
        self._cur_step: str | None = None
        self._step_status: dict[str, str] = {}
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIconSize(QPixmap(48, 48).size())
        self.tree.currentItemChanged.connect(self._on_tree_select)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        ll.addWidget(self.tree, 1)
        r1 = QHBoxLayout()
        for text, slot, tip in (("+ Step", self.add_step, "Start a new step: the next sketches add to, cut from "
                                 "or intersect the model built so far"),
                                ("+ Images", self.add_images, "Add drawings to the selected step"),
                                ("▲", lambda: self.move_step(-1), "Move the step earlier"),
                                ("▼", lambda: self.move_step(1), "Move the step later")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            r1.addWidget(b)
        ll.addLayout(r1)
        b = QPushButton("Build to here")
        b.setToolTip("Build only up to the selected step (steps after it are left out)")
        b.clicked.connect(self.build_to_here)
        ll.addWidget(b)
        ll.addSpacing(6)
        ll.addWidget(P.Knurl())
        ll.addWidget(P.section("Journal", "Журнал"))
        self.journal = P.Journal()
        self.journal.setMinimumHeight(110)
        self.journal.setToolTip("What SketchCAD did this session, newest last")
        ll.addWidget(self.journal)
        left.setMinimumWidth(150)

        self.canvas = Canvas()
        self.canvas.drawn.connect(self.on_drawn)
        self._frames = {}                       # drawing id -> layout.Frame, see _refresh_assist
        self._fits = None                       # the current drawing's fitted outlines (pixels)
        self._setup_scale = ""                  # origin setup: id of the base while it's asked for its scale
        self._scale_asked = False
        self.preview = Preview3D()
        self.tabs = QTabWidget()
        self._origin_queue: list[str] = []     # drawings still waiting for their origin (setup mode)
        self._origin_n = 0
        self._origin_active = False
        self.canvas_page = QWidget()
        cl = QVBoxLayout(self.canvas_page)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(self._build_origin_banner())
        cl.addWidget(self.canvas, 1)
        self.tabs.addTab(self.canvas_page, "01  " + P.nameplate("Drawing", "Чертёж"))
        self.tabs.addTab(self.preview, "02  " + P.nameplate("3D model", "Модель"))

        self.side = self._build_side_panel()
        side_scroll = QScrollArea()
        side_scroll.setWidget(self.side)
        side_scroll.setWidgetResizable(True)
        side_scroll.setMinimumWidth(240)
        split = QSplitter()
        split.setHandleWidth(6)
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.addWidget(side_scroll)
        split.setStretchFactor(1, 1)
        split.setCollapsible(1, False)
        self._side_w = min(max(self.side.minimumSizeHint().width() + 24, 300), 520)
        split.setSizes([250, 850, self._side_w])
        self.split = split
        self._panel_size = {0: 250, 2: self._side_w}     # last open width of each side panel
        state = _qsettings().value("ui/main_split")
        if state is not None:
            split.restoreState(state)
        # The grain overlay must not be a child of the splitter: QSplitter turns every child
        # widget into a pane, so it used to steal a blank column on the right.
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(split)
        self.setCentralWidget(central)
        self.tabs.tabBarDoubleClicked.connect(lambda _i: self.toggle_focus())
        self.tabs.tabBar().setToolTip("Double-click a tab for focus mode (hides both side panels)")
        self._build_toolbar()
        split.splitterMoved.connect(lambda *_: self._sync_panel_actions())
        self._sync_panel_actions()
        self.statusBar().messageChanged.connect(lambda t: self.journal.add(t, P.journal_state(t)))
        P.Grain(central)

        self._build_status_tools()
        self.outline_timer = QTimer(self, singleShot=True, interval=250)
        self.outline_timer.timeout.connect(self.refresh_outline)
        self.statusBar().showMessage("Add your drawings to start: File ▸ Add images.")
        self.canvas.project = self.project
        self._snap_timer = QTimer(self, singleShot=True, interval=350)
        self._snap_timer.timeout.connect(self._record)
        self._reset_history()
        self._refresh_tree()
        if project_path:
            self.open_project(project_path)
        self._update_title()

    # ---- UI construction
    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)
        self.home_menu = QMenu(self)
        self.home_menu.aboutToShow.connect(self._fill_home)
        tb.addWidget(P.home_button(self, 40, menu=self.home_menu))
        name = QLabel("SKETCHCAD")
        name.setObjectName("brand")
        name.setContentsMargins(0, 0, 12, 0)
        tb.addWidget(name)
        tb.addSeparator()

        def act(text, slot, shortcut=None, tip=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setToolTip(tip)
            return a

        fm = self.menuBar().addMenu("&File")
        fm.addAction(act("New project…", self.new_project, "Ctrl+N", "Start fresh: item size, grid and snapping"))
        for a in (act("Add images…", self.add_images, "Ctrl+I"), act("Open project…", self.open_dialog, "Ctrl+O")):
            fm.addAction(a)
        self.recent_menu = fm.addMenu("Open recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        for a in (act("Save project", self.save, "Ctrl+S"), act("Save project as…", self.save_as, "Ctrl+Shift+S"),
                  act("Save as one file (for iPad)…", self.save_one_file)):
            fm.addAction(a)
        fm.addSeparator()
        fm.addAction(act("Quit", self.close, "Ctrl+Q"))
        em = self.menuBar().addMenu("&Edit")
        self.undo_action = act("Undo", self.undo, "Ctrl+Z", "Undo the last change to the drawings, dimensions or settings")
        self.redo_action = act("Redo", self.redo, None, "Redo what Undo took back")
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        em.addAction(self.undo_action)
        em.addAction(self.redo_action)
        mm = self.menuBar().addMenu("&Model")
        mm.addAction(act("Check drawings", self.check_drawings, "Ctrl+K"))
        mm.addAction(act("Set origins…", lambda: self.start_origin_setup(), "Ctrl+Shift+O",
                         "Go through the drawings and click each one's origin"))
        mm.addAction(act("Drawings to model…", self.drawings_to_model, "Ctrl+M",
                         "Read front, side and top drawings as matching parts and make a castable solid in one go"))
        mm.addAction(act("Build 3D model", self.build_model))
        mm.addAction(act("Compare model with drawings", self.match_check, "Ctrl+Shift+M",
                         "Lay the finished model back over every drawing and mark where they differ"))
        mm.addAction(act("Model settings…", self.model_settings, "Ctrl+,"))
        mm.addAction(act("Clear build cache", self.clear_cache))
        sm = self.menuBar().addMenu("&Steps")
        sm.addAction(act("New step", self.add_step))
        sm.addAction(act("Add images to a new step…", self.add_images_new_step, "Ctrl+Shift+I"))
        sm.addAction(act("Add a stone…", self.add_stone, "Ctrl+Shift+G",
                         "A gemstone in a prong, bezel, flush or bead setting: seat cut, setting added"))
        sm.addAction(act("Build to selected step", self.build_to_here))
        sm.addAction(act("Delete step", self.delete_step))
        vm = self.menuBar().addMenu("&View")
        self.left_action = act("Steps and journal panel", lambda on: self.show_panel(0, on), "Ctrl+[",
                               "Show or hide the steps tree and journal on the left")
        self.right_action = act("Settings panel", lambda on: self.show_panel(2, on), "Ctrl+]",
                                "Show or hide the view / step settings on the right")
        self.light_action = act("Lighting controls", lambda on: self.preview.light_btn.setChecked(on), "Ctrl+L",
                                "Show or hide the lighting panel next to the 3D view")
        for a in (self.left_action, self.right_action, self.light_action):
            a.setCheckable(True)
            vm.addAction(a)
        self.light_action.setChecked(self.preview.light_btn.isChecked())
        self.preview.light_btn.toggled.connect(self.light_action.setChecked)
        vm.addSeparator()
        vm.addAction(act("Focus mode", self.toggle_focus, "F11",
                         "Hide both side panels so the drawing or 3D view gets the whole window; again to bring them back"))
        vm.addAction(act("Zoom to drawing", self.canvas.fit_all, "F", "Fit the drawing, and whatever is shown "
                         "around it, in the window"))
        vm.addSeparator()
        self.aid_actions = {}
        for key, text, sc, tip in (
                ("grid", "Show grid", "G", "A grid in mm through the drawing's origin (needs a scale or dimension)"),
                ("snap_lines", "Snap to drawing lines", "S", "Points land on corners, edges, centres, pen lines and "
                 "the other view's edges. Hold Alt to place freely."),
                ("snap_grid", "Snap to grid", "Shift+G", "Points land on the finest grid lines showing, unless "
                 "a drawing line is closer. Hold Alt to place freely."),
                ("magnifier", "Magnifier", "M", "A close-up by the pointer while you place points")):
            a = QAction(text, self, checkable=True)
            a.setShortcut(QKeySequence(sc))
            a.setToolTip(f"{tip}  [{sc}]")
            a.setChecked(str(_qsettings().value(f"aids/{key}", PREFS[key])).lower() == "true")
            a.toggled.connect(lambda on, k=key: self._set_aid(k, on))
            self.canvas.prefs[key] = a.isChecked()
            self.aid_actions[key] = a
            vm.addAction(a)
        vm.addAction(act("Grid and snapping…", self.grid_settings))
        vm.addSeparator()
        vm.addAction(act("Fold all settings boxes", lambda: self._fold_all(False)))
        vm.addAction(act("Open all settings boxes", lambda: self._fold_all(True)))
        vm.addSeparator()
        vm.addAction(act("Reset layout", self.reset_layout))

        tb.addAction(act("Add images", self.add_images))
        tb.addAction(act("Save", self.save))
        tb.addAction(self.undo_action)
        tb.addAction(self.redo_action)
        tb.addSeparator()
        grp = QActionGroup(self)
        self.tool_actions = {}
        tb2 = QToolBar("Tools")
        tb2.setObjectName("rail")
        tb2.setMovable(False)
        tb2.setOrientation(Qt.Vertical)
        tb2.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.addToolBar(Qt.LeftToolBarArea, tb2)
        for key, text, sc, tip in (
                ("pan", "Pan / zoom", "1", "Drag to pan, wheel to zoom"),
                ("dimension", "Dimension", "2", "Drag between two points, or click a straight edge or circle, then "
                 "type the size. Shift = keep level or upright, Alt = no snapping."),
                ("diameter", "Ø", "3", "Diameter: drag across a circle edge to edge. Sets its width and height at once."),
                ("radius", "R", "4", "Radius: drag from the centre to the edge"),
                ("angle", "Angle", "5", "Angle: drag from the corner along the first arm, then click on the second arm"),
                ("crop", "Crop", "6", "Drag a box around the part of the image that is the drawing"),
                ("origin", "Origin", "7", "Click the point in this drawing that is the model's 0,0,0 "
                 "(e.g. the ring's centre), the same point on every drawing, so the views and steps line up. "
                 "Snaps to hole centres and the outline's middle; hold Alt to place freely."),
                ("scale", "Scale line", "K", "Drag across anything whose real size you know (a ruler in the photo, a "
                 "scale bar, the whole item) and type that size. It scales the whole drawing evenly; dimensions "
                 "then set exact sizes on top."),
                ("lineup", "Line up", "L", "Drag the other drawing shown here until the two match; this drawing's "
                 "origin follows. Arrow keys nudge, Shift+wheel changes this drawing's scale."),
                ("axis", "Revolve axis", "8", "Sections only: drag the centre line to spin the profile around"),
                ("section_line", "Section line", "9", "On a main view: drag the cutting line, then pick the "
                 "section drawing it belongs to. For around-the-ring sections drag from the centre outward."),
                ("detail_circle", "Detail circle", "0", "On a main view: drag from the centre outward around the "
                 "area a detail drawing enlarges, then pick the detail"),
                ("detail_boundary", "Detail boundary", "Shift+0", "On a detail drawing: drag the circle around "
                 "the same area, so it lines up with its main view"),
                ("erase", "Erase", "E", "Rub out stray lines, notes or smudges, so they aren't read. The photo itself "
                 "isn't changed. Shift+wheel sets the size; zooming in makes it finer."),
                ("draw", "Draw line", "B", "Draw in a missing line, or go over a faint one, at the drawing's own line width"),
                ("flip", "Fill / hole", "H", "Click inside an area to switch it between solid and empty; click again to undo"),
                ("relief", "Place depth map", "D", "Move the selected depth map: drag to move, Shift+wheel to "
                 "resize, Ctrl+wheel to turn (Ctrl+Shift = 5° steps)")):
            a = QAction(P.with_key(text, sc), self, checkable=True)
            a.setShortcut(QKeySequence(sc))
            a.setToolTip(f"{tip}  [{sc}]")
            a.triggered.connect(lambda _=False, k=key: self.canvas.set_tool(k))
            grp.addAction(a)
            tb2.addAction(a)
            self.tool_actions[key] = a
        self.tool_actions["pan"].setChecked(True)
        tb.addSeparator()
        self.show_outline = QAction("Show outline", self, checkable=True, checked=True)
        self.show_outline.setToolTip("Tint the shape the program reads from this drawing")
        self.show_outline.triggered.connect(self.refresh_outline)
        tb.addAction(self.show_outline)
        self.show_fit = QAction("Show fitted curves", self, checkable=True, checked=True)
        self.show_fit.setToolTip("Blue = straight lines, green = curves, red dots = corners the fitter kept sharp")
        self.show_fit.triggered.connect(self.refresh_outline)
        tb.addAction(self.show_fit)
        tb.addSeparator()
        tb.addAction(act("Check drawings", self.check_drawings, tip="List missing sizes, disagreements between views and other problems"))
        tb.addAction(act("Model settings", self.model_settings, tip="Loft blending, edge rounding, export accuracy"))
        self.build_action = act("Build 3D model", self.build_model, "Ctrl+B")
        tb.addAction(act("Drawings to model", self.drawings_to_model, tip="Read front, side and top drawings as matching parts "
                         "and make a castable solid in one go: no steps, no origins to set"))
        tb.addAction(self.build_action)
        tb.widgetForAction(self.build_action).setObjectName("primary")
        tb.addAction(act("Export…", lambda: self.export(None), "Ctrl+E",
                         "Save the model as 3MF or STL (print-ready) or STEP (for other CAD programs)"))
        tb.addAction(act("Print check", self.print_check, tip="Look for walls thinner than the minimum, loose pieces "
                         "and holes in the mesh; thin areas turn red in the 3D view"))
        self.send_action = act("Send to slicer", self.send_to_slicer, "Ctrl+P",
                               "Write a print-ready file and open it in your slicer")
        tb.addAction(self.send_action)
        pm = self.menuBar().addMenu("&Print")
        pm.addAction(act("Print settings…", self.print_settings, "Ctrl+Shift+P",
                         "Which side faces up, casting shrinkage, minimum wall, slicer"))
        pm.addAction(act("Print check", self.print_check, "Ctrl+Shift+K"))
        pm.addAction(self.send_action)
        pm.addSeparator()
        for label, fmt in (("Export 3MF…", "3mf"), ("Export STL…", "stl"), ("Export STEP…", "step")):
            pm.addAction(act(label, lambda _=False, f=fmt: self.export(f)))
        pm.addAction(act("Export STEP with depth maps…", self.export_step_relief,
                         tip="Flat facets instead of smooth surfaces, so the depth maps are in the file"))
        pm.addSeparator()
        pm.addAction(act("Drawing sheet…", self.export_sheet, "Ctrl+D",
                         "Front, top, side and 3/4 views with sizes: PDF or SVG to scale, DXF 1:1"))
        pm.addAction(act("Share 3D view…", self.share_view, "Ctrl+Shift+E",
                         "One file anyone can open: a web page, USDZ for iPhone and iPad, or GLB"))
        pm.addAction(act("Open in viewer", self.open_in_viewer, tip="Open the print file in your default 3D viewer"))

    # ---- origin setup: the first step for every new drawing
    def _build_origin_banner(self) -> QWidget:
        box = QFrame()
        box.setObjectName("panel")
        lay = QHBoxLayout(box)
        lay.setContentsMargins(10, 6, 10, 6)
        self.ob_text = QLabel()
        self.ob_text.setWordWrap(True)
        self.ob_kind = QComboBox()
        self.ob_kind.addItems(VIEW_KINDS)
        self.ob_kind.setToolTip("What this drawing shows. Its axes are labelled at the origin.")
        self.ob_kind.currentTextChanged.connect(self._origin_kind_changed)
        self.ob_suggest = QPushButton("Use suggested")
        self.ob_suggest.setToolTip("Put the origin on the suggested point: the centre of the largest hole "
                                   "(a ring's finger hole) or else the middle of the outline  [Enter]")
        self.ob_suggest.clicked.connect(self._origin_use_suggested)
        b_skip = QPushButton("Skip")
        b_skip.setToolTip("Leave this drawing without an origin for now (it is centred on its outline)")
        b_skip.clicked.connect(self._origin_skip)
        b_done = QPushButton("Done")
        b_done.setToolTip("Stop setting origins  [Esc]")
        b_done.clicked.connect(self._origin_finish)
        lay.addWidget(self.ob_text, 1)
        lay.addWidget(QLabel("Kind"))
        lay.addWidget(self.ob_kind)
        lay.addWidget(self.ob_suggest)
        lay.addWidget(b_skip)
        lay.addWidget(b_done)
        for key, slot in ((Qt.Key_Return, self._origin_use_suggested), (Qt.Key_Enter, self._origin_use_suggested),
                          (Qt.Key_Escape, self._origin_finish)):
            sc = QShortcut(QKeySequence(key), self.canvas_page)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda f=slot: self._origin_active and f())
        box.setVisible(False)
        self.origin_banner = box
        return box

    def start_origin_setup(self, views: list[View] | None = None):
        """Walk through drawings one by one and have the origin clicked on each. With no list: every
        drawing used for geometry that has no origin yet (or all of them if they all have one)."""
        if views is None:
            geo = [v for v in self.project.views if v.kind in ("front", "side", "top", "section")]
            views = [v for v in geo if not v.origin] or geo
        self._ensure_base()
        self._scale_asked = False
        self._setup_scale = ""
        base = self.project.base_view()
        views = sorted(views, key=lambda v: v is not base)      # the base first: the others refer to it
        self._origin_queue = [v.id for v in views if v.kind not in ("detail", "reference")]
        self._origin_n = len(self._origin_queue)
        self._origin_active = True
        if not self._origin_queue:
            self.statusBar().showMessage("No drawings to set an origin on: details and references don't need one.", 5000)
            return
        self._origin_goto(self._origin_queue[0])

    def _origin_goto(self, vid: str):
        self._cur_view = vid
        self._refresh_tree()            # selects it and shows it
        self.tool_actions["origin"].setChecked(True)
        self.canvas.set_tool("origin")
        self._update_origin_banner()
        self.canvas.setFocus()

    def _update_origin_banner(self):
        v = self.current
        active = bool(self._origin_queue) and v is not None and v.id in self._origin_queue
        self.origin_banner.setVisible(self._origin_active)
        if self._setup_scale:
            self.ob_text.setText(
                "<b>Set the scale</b> of the base drawing<br>Drag across something you know the real size of (the "
                "whole item, a ruler in the photo, one clear length) and type that size. The other drawings take "
                "their scale from this one.")
            self.ob_suggest.setEnabled(False)
            self.ob_suggest.setText("Type a size")
            self.ob_kind.setEnabled(False)
            return
        if not self._origin_queue:
            return
        total = self._origin_total()
        base = self.project.base_view()
        self.ob_kind.setEnabled(True)
        if not active:
            self.ob_text.setText(f"<b>Set origins</b>: {len(self._origin_queue)} drawing(s) left. "
                                 "Pick one in the list, or press Done.")
            return
        done = total - len(self._origin_queue) + 1
        sug = self._origin_suggestion()
        sug_line = sug is not None and sug[2].startswith("line-up")
        fr = v.frame()
        axes = f" (right = +{fr[0]}, up = +{fr[1]})" if fr and v.kind != "reference" else ""
        self.ob_text.setText(
            f"<b>{'Base drawing' if v is base else 'Set origin'}</b> · drawing {done} of {total}: "
            f"<i>{v.name or v.kind}</i>{axes}<br>"
            + (f"It's shown lined up with <i>{base.name or base.kind}</i>, the base drawing. If the edges match, "
               "press Enter. Otherwise click the origin here, or press L and drag the other drawing into place."
               if sug_line else
            "Click the point that is the model's 0,0,0 on this drawing, the same physical point on every "
            "drawing (e.g. the ring's centre). Clicks snap to the outline's middle and hole centres; "
            "hold Alt to place freely."))
        self.ob_kind.blockSignals(True)
        self.ob_kind.setCurrentText(v.kind)
        self.ob_kind.blockSignals(False)
        self.ob_suggest.setEnabled(sug is not None)
        self.ob_suggest.setText(f"Use {sug[2]}" if sug else "Use suggested")

    def _origin_total(self) -> int:
        self._origin_n = max(self._origin_n, len(self._origin_queue))
        return self._origin_n

    def _origin_suggestion(self):
        """(x, y, name) of the likeliest origin: where the base drawing puts it, else a centre."""
        pts = self.canvas.snap_points
        v, base = self.current, self.project.base_view()
        if v is not None and base is not None and v is not base and base.origin:
            fv, fb = self._frames.get(v.id), self._frames.get(base.id)
            if fv is not None and fb is not None:
                at = aligned_origin(fv, fb, tuple(v.origin) if v.origin else pts[0][:2] if pts else None)
                if at:
                    return at[0], at[1], f"line-up with {base.name or base.kind}"
        return pts[0] if pts else None

    def _origin_kind_changed(self, kind: str):
        v = self.current
        if v is None or kind == v.kind:
            return
        self.f_kind.setCurrentText(kind)      # goes through on_props: undo, tree text, outline
        self._ensure_base()
        if kind in ("detail", "reference") and v.id in self._origin_queue:
            self._origin_queue.remove(v.id)   # these don't need an origin
            self._origin_advance()
            return
        self._update_origin_banner()

    def _origin_use_suggested(self):
        if self._setup_scale:
            return
        sug = self._origin_suggestion()
        if sug is None:
            self.statusBar().showMessage("No outline found yet to suggest a point; click the origin instead.", 5000)
            return
        self.on_drawn("origin", [sug[0], sug[1]])

    def _origin_skip(self):
        if self._setup_scale:
            self._end_setup_scale()
            return
        v = self.current
        if v is not None and v.id in self._origin_queue:
            self._origin_queue.remove(v.id)
        self._origin_advance()

    def _end_setup_scale(self):
        self._setup_scale = ""
        self._refresh_assist()
        self._origin_advance()

    def _origin_advance(self):
        base = self.project.base_view()
        if self._origin_active and not self._scale_asked and base is not None and base.origin \
                and self.current is base and not any(v.dimensions or v.px_scale() for v in self.project.views):
            self._scale_asked = True
            self._setup_scale = base.id
            self.tool_actions["scale"].setChecked(True)
            self.canvas.set_tool("scale")
            self._update_origin_banner()
            return
        if self._origin_queue:
            self._origin_goto(self._origin_queue[0])
        else:
            self._origin_finish()

    def _origin_finish(self):
        was = self._origin_active
        self._origin_active = False
        self._setup_scale = ""
        self._origin_queue = []
        self._origin_n = 0
        self.origin_banner.setVisible(False)
        if was:
            self.tool_actions["dimension"].setChecked(True)
            self.canvas.set_tool("dimension")
            missing = [v.name or v.kind for v in self.project.views
                       if v.kind in ("front", "side", "top", "section") and not v.origin]
            self.statusBar().showMessage(
                "Origins set. Next: add dimensions (Dimension tool, 2)." if not missing else
                f"Origin setup closed; still without an origin: {', '.join(missing)} (Model ▸ Set origins).")

    def _build_side_panel(self) -> QWidget:
        stack = QStackedWidget()
        self.side_stack = stack
        stack.addWidget(self._build_view_panel())
        stack.addWidget(self._build_step_panel())
        return stack

    def _build_step_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        box = CollapsibleBox(P.nameplate("Step", "Шаг"), "step")
        f = QFormLayout(box)
        self.s_name = QLineEdit()
        self.s_name.editingFinished.connect(self.on_step_props)
        self.s_op = QComboBox()
        self.s_op.addItems(STEP_OPS)
        self.s_op.setToolTip("add: material joined to the model\ncut: material removed (holes, seats, grooves)\n"
                             "intersect: keep only what both have in common")
        self.s_op.currentIndexChanged.connect(self.on_step_props)
        self.s_enabled = QCheckBox("Include this step")
        self.s_enabled.toggled.connect(self.on_step_props)
        self.s_off = []
        for ax in "XYZ":
            sp = QDoubleSpinBox()
            sp.setRange(-100000, 100000)
            sp.setDecimals(3)
            sp.setSuffix(" mm")
            sp.valueChanged.connect(self.on_step_props)
            self.s_off.append(sp)
        f.addRow("Name", self.s_name)
        f.addRow("Does", self.s_op)
        f.addRow(self.s_enabled)
        for ax, sp in zip("XYZ", self.s_off):
            f.addRow(f"Move {ax}", sp)
        self.s_rot = []
        for ax in "XYZ":
            sp = QDoubleSpinBox()
            sp.setRange(-360, 360)
            sp.setDecimals(2)
            sp.setSuffix("°")
            sp.setToolTip(f"Turn this step's body about the {ax} axis through the origin (before Move)")
            sp.valueChanged.connect(self.on_step_props)
            self.s_rot.append(sp)
            f.addRow(f"Turn about {ax}", sp)
        self.s_repeat = QComboBox()
        self.s_repeat.addItems(REPEAT_MODES)
        self.s_repeat.setToolTip("Copies of this step's body:\n"
                                 "around X/Y/Z: spread around that axis through the origin (prongs, halos, petals)\n"
                                 "along path: each copy's origin placed along a path drawing (beads, links, motifs)")
        self.s_copies = QSpinBox()
        self.s_copies.setRange(1, 500)
        self.s_copies.setToolTip("How many copies in all, the original included")
        self.s_span = QDoubleSpinBox()
        self.s_span.setRange(-360, 360)
        self.s_span.setDecimals(1)
        self.s_span.setSuffix("°")
        self.s_span.setToolTip("360 = evenly all the way round. Less = spread over that angle, centred on\n"
                               "where the body was drawn (e.g. 5 prongs over 120° across the top)")
        self.s_path = QComboBox()
        self.s_path.setToolTip("The path drawing the copies follow (a drawing of Kind 'path', any step)")
        self.s_align = QCheckBox("Turn each copy with the path")
        self.s_align.setToolTip("On: copies turn to follow the path, as the first one sits at its start.\n"
                                "Off: every copy keeps the drawn orientation.")
        for wd in (self.s_copies, self.s_span):
            wd.valueChanged.connect(self.on_step_props)
        for wd in (self.s_repeat, self.s_path):
            wd.currentIndexChanged.connect(self.on_step_props)
        self.s_align.toggled.connect(self.on_step_props)
        f.addRow("Repeat", self.s_repeat)
        f.addRow("Copies", self.s_copies)
        f.addRow("Spread over", self.s_span)
        f.addRow("Along path", self.s_path)
        f.addRow(self.s_align)
        self.s_alt = QDoubleSpinBox()
        self.s_alt.setRange(-360, 360)
        self.s_alt.setDecimals(1)
        self.s_alt.setSuffix("°")
        self.s_alt.setToolTip("Along a path: turn every other copy this much about the path (90° = chain links)")
        self.s_spacing = QDoubleSpinBox()
        self.s_spacing.setRange(0.01, 100000)
        self.s_spacing.setDecimals(2)
        self.s_spacing.setSuffix(" mm")
        self.s_spacing.setToolTip("Rows: distance between copies (the row is centred on where it was drawn)")
        self.s_round = QDoubleSpinBox()
        self.s_round.setRange(0, 5000)
        self.s_round.setDecimals(2)
        self.s_round.setSuffix(" mm")
        self.s_round.setSpecialValueText("off")
        self.s_round.setToolTip("Round every edge of this step's own body")
        self.s_join = QDoubleSpinBox()
        self.s_join.setRange(0, 5000)
        self.s_join.setDecimals(2)
        self.s_join.setSuffix(" mm")
        self.s_join.setSpecialValueText("off")
        self.s_join.setToolTip("Round the seam where this step meets the model above it: a head blended into\n"
                               "its shank, a soft-edged cut")
        self.s_hollow = QDoubleSpinBox()
        self.s_hollow.setRange(0, 5000)
        self.s_hollow.setDecimals(2)
        self.s_hollow.setSuffix(" mm wall")
        self.s_hollow.setSpecialValueText("solid")
        self.s_hollow.setToolTip("Hollow this step's body to a wall this thick: cups, bezel seats, hollow beads,\n"
                                 "lighter big pieces")
        self.s_open = QComboBox()
        from .finishing import HOLLOW_OPEN
        self.s_open.addItems(HOLLOW_OPEN)
        self.s_open.setToolTip("Which side of the hollow is open (closed: sealed inside; add a drain hole for casting)")
        for wd in (self.s_alt, self.s_spacing, self.s_round, self.s_join, self.s_hollow):
            wd.valueChanged.connect(self.on_step_props)
        self.s_open.currentIndexChanged.connect(self.on_step_props)
        f.addRow("Alternate turn", self.s_alt)
        f.addRow("Row spacing", self.s_spacing)
        f.addRow("Round its edges", self.s_round)
        f.addRow("Round the join", self.s_join)
        f.addRow("Hollow", self.s_hollow)
        f.addRow("Open side", self.s_open)
        self.s_stone = QPushButton("Stone and setting…")
        self.s_stone.clicked.connect(self.edit_stone)
        f.addRow(self.s_stone)
        hint = QLabel("Each step's drawings make one body, which is added to, cut from or intersected with "
                      "the steps above it. Mark the model's centre with the Origin tool on each drawing so "
                      "steps line up; use Move only for a final nudge. Changing a step rebuilds only that "
                      "step: the others are reused.")
        hint.setWordWrap(True)
        hint.setObjectName("note")
        f.addRow(hint)
        lay.addWidget(box)
        b = QPushButton("Delete step (its drawings move to the first step)")
        b.clicked.connect(self.delete_step)
        lay.addWidget(b)
        lay.addStretch(1)
        return w

    def _build_view_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        box = CollapsibleBox(P.nameplate("View", "Вид"), "view")
        f = QFormLayout(box)
        self.f_step = QComboBox()
        self.f_step.setToolTip("Which build step this drawing belongs to")
        self.f_step.currentIndexChanged.connect(self.on_props)
        self.f_link = QLabel()
        self.f_link.setWordWrap(True)
        unlink = QPushButton("Unlink")
        unlink.setToolTip("Remove this drawing's section line or detail circle from its main view")
        unlink.clicked.connect(lambda: self._set_and_refresh(parent=None, marker=None))
        self.f_name = QLineEdit()
        self.f_name.editingFinished.connect(self.on_props)
        self.f_kind = QComboBox()
        self.f_kind.addItems(VIEW_KINDS)
        self.f_kind.currentIndexChanged.connect(self.on_props)
        self.f_plane = QComboBox()
        self.f_plane.addItems(SECTION_PLANES)
        self.f_plane.setToolTip("Which plane the section is cut in (its image is oriented like that view)")
        self.f_plane.currentIndexChanged.connect(self.on_props)
        self.f_help = QLabel()
        self.f_help.setWordWrap(True)
        self.f_help.setObjectName("note")
        self.f_use = QCheckBox("Use in 3D model")
        self.f_flip_h = QCheckBox("Mirror left/right")
        self.f_flip_v = QCheckBox("Mirror up/down")
        self.f_holes = QCheckBox("Inner closed shapes are holes")
        self.f_follow = QCheckBox("Follow the front view's inner outline")
        self.f_follow.setToolTip("Around-axis lofts: put each profile's inner edge on the finger hole you drew")
        self.f_snap = QCheckBox("Snap to clean shapes (lines, circles, ellipses)")
        self.f_snap.setToolTip("Nearly straight runs become exact lines and nearly round outlines exact\n"
                               "circles or ellipses, so pen tremor doesn't end up in the surface.\n"
                               "Raise Smoothing to snap more readily.")
        for cb in (self.f_use, self.f_flip_h, self.f_flip_v, self.f_holes, self.f_follow, self.f_snap):
            cb.toggled.connect(self.on_props)
        self.f_sym = QComboBox()
        self.f_sym.addItems(SYMMETRY_MODES)
        self.f_sym.setToolTip("Make the outline exactly mirror-symmetric. Both halves are averaged, so hand\n"
                              "wobble on either side cancels out. The mirror line goes through the Origin\n"
                              "if you marked one, otherwise through the middle of the outline.")
        self.f_sym.currentIndexChanged.connect(self.on_props)
        self.f_mode = QComboBox()
        self.f_mode.addItems(SECTION_MODES)
        self.f_mode.currentIndexChanged.connect(self.on_props)
        self.f_station = QDoubleSpinBox()
        self.f_station.setRange(-10000, 10000)
        self.f_station.setDecimals(2)
        self.f_station.valueChanged.connect(self.on_props)
        self.f_twist = QDoubleSpinBox()
        self.f_twist.setRange(-7200, 7200)
        self.f_twist.setDecimals(1)
        self.f_twist.setSuffix("°")
        self.f_twist.setToolTip("Turn the swept profile this much from one end of the path to the other\n"
                                "(a closed path: whole turns, 360° each). Twisted wire, rope effects.")
        self.f_taper = QDoubleSpinBox()
        self.f_taper.setRange(1, 1000)
        self.f_taper.setDecimals(1)
        self.f_taper.setSuffix(" %")
        self.f_taper.setToolTip("Size of the profile at the end of the path (a closed path: at the far side,\n"
                                "halfway round), as % of its drawn size. 100 = no taper.")
        self.f_turns = QDoubleSpinBox()
        self.f_turns.setRange(0.05, 200)
        self.f_turns.setDecimals(2)
        self.f_turns.setToolTip("A closed path: go round this many times (with a Rise: a coil, a spring, a\n"
                                "spiral ring). 1 = once round.")
        self.f_rise = QDoubleSpinBox()
        self.f_rise.setRange(-100000, 100000)
        self.f_rise.setDecimals(2)
        self.f_rise.setSuffix(" mm")
        self.f_rise.setToolTip("Lift the path this far out of its drawing's plane from start to end, evenly\n"
                               "(a coil's height, a bypass that climbs)")
        self.f_graph = QComboBox()
        self.f_graph.setToolTip("Another path drawing read as a graph of height along this path: its left end\n"
                                "is this path's start, its right end the end, up is higher (mm, from its\n"
                                "dimensions). A wave around a band, a shank that dips, a twisting vine.")
        self.f_graph.currentIndexChanged.connect(self.on_props)
        self.f_width = QComboBox()
        self.f_width.setToolTip("Two-rail sweep across the path: another path drawing with two lines (or one\n"
                                "closed outline), read left to right along this path. The profile's width is\n"
                                "fitted between them at every point: a shank that flares into its head.\n"
                                "(Drawing THIS path as two lines fits the profile's height between them:\n"
                                "the inside and outside of a band, so its thickness follows the drawing.)")
        self.f_width.currentIndexChanged.connect(self.on_props)
        self.f_rail_fit = QComboBox()
        self.f_rail_fit.addItems(RAIL_FITS)
        self.f_rail_fit.setToolTip("stretch: only the railed direction is fitted to the rails\n"
                                   "uniform: the whole profile scales with the rails (a horn, a tapering wire)")
        self.f_rail_fit.currentIndexChanged.connect(self.on_props)
        self.f_puff = QDoubleSpinBox()
        self.f_puff.setRange(0, 200)
        self.f_puff.setDecimals(2)
        self.f_puff.setSuffix(" mm")
        self.f_puff.setSpecialValueText("off")
        self.f_puff.setToolTip("Puff this outline into a rounded body this thick at its thickest: one drawing\n"
                               "makes a leaf, a heart, a petal, a pebble. Other views in the step still trim it.")
        self.f_puff_prof = QComboBox()
        self.f_puff_prof.addItems(["full", "soft", "rim"])
        self.f_puff_prof.setToolTip("full: a cushion, rising quickly at the edge\nsoft: a gentle dome, thin soft edge\n"
                                    "rim: flat on top, the rim rounded over")
        self.f_puff_edge = QDoubleSpinBox()
        self.f_puff_edge.setRange(0, 100)
        self.f_puff_edge.setDecimals(2)
        self.f_puff_edge.setSuffix(" mm")
        self.f_puff_edge.setSpecialValueText("to the middle")
        self.f_puff_edge.setToolTip("How wide the rounded edge is; flat beyond it. 0 = domed all the way to the middle\n"
                                    "(rim: 0 = rounded over half the thickness)")
        self.f_puff_side = QComboBox()
        self.f_puff_side.addItems(["both", "front"])
        self.f_puff_side.setToolTip("both: puffed front and back\nfront: flat back (a pendant, a cabochon)")
        self.f_rev_angle = QDoubleSpinBox()
        self.f_rev_angle.setRange(1, 360)
        self.f_rev_angle.setDecimals(1)
        self.f_rev_angle.setSuffix("°")
        self.f_rev_angle.setToolTip("How far round the profile is spun, centred on where it's drawn: less than\n"
                                    "360 leaves a gap opposite it (an open cuff, a C, a horseshoe)")
        for sp in (self.f_twist, self.f_taper, self.f_turns, self.f_rise, self.f_puff, self.f_puff_edge,
                   self.f_rev_angle):
            sp.valueChanged.connect(self.on_props)
        for cb in (self.f_puff_prof, self.f_puff_side):
            cb.currentIndexChanged.connect(self.on_props)
        self.f_fit = QComboBox()
        self.f_fit.addItems(FIT_MODES)
        self.f_fit.setToolTip("corners: keep sharp corners and straight runs, smooth curves elsewhere\n"
                              "smooth: one flowing curve, rounds every corner\n"
                              "lines: straight segments only")
        self.f_fit.currentIndexChanged.connect(self.on_props)
        self.f_smoothing = QSpinBox()
        self.f_smoothing.setRange(0, 10)
        self.f_smoothing.setToolTip("How much pen wobble to iron out. 0 = follow every bump.")
        self.f_corner = QSpinBox()
        self.f_corner.setRange(10, 150)
        self.f_corner.setSuffix("°")
        self.f_corner.setToolTip("A turn sharper than this is kept as a real corner")
        for sp in (self.f_smoothing, self.f_corner):
            sp.valueChanged.connect(self.on_props)
        self.f_thresh = QSpinBox()
        self.f_thresh.setRange(0, 254)
        self.f_thresh.setSpecialValueText("auto")
        self.f_thresh.setToolTip("Ink darkness cut-off. 'auto' works for most photos; raise it to pick up faint pencil.")
        self.f_gaps = QSpinBox()
        self.f_gaps.setRange(0, 40)
        self.f_gaps.setSuffix(" px")
        self.f_gaps.setToolTip("Bridge breaks in your lines up to this size so outlines close")
        for sp in (self.f_thresh, self.f_gaps):
            sp.valueChanged.connect(self.on_props)
        self.f_cleanup = QComboBox()
        self.f_cleanup.addItems(cleanup.CLEANUP_MODES)
        self.f_cleanup.setToolTip("auto: ignores shadows, smudges, graph paper and the desk around the sheet, merges lines gone\n"
                                  "over several times and joins breaks. strong: reaches across bigger breaks and looser\n"
                                  "strokes. off: reads the ink exactly as it is (projects from before this option).")
        self.f_cleanup.currentIndexChanged.connect(self.on_props)
        self.f_colour = QCheckBox("Ignore coloured marks")
        self.f_colour.setToolTip("Reads only pencil and black pen: write your notes and sizes in red or blue and they won't get in the way")
        self.f_colour.toggled.connect(self.on_props)
        self.f_reading = QLabel()
        self.f_reading.setWordWrap(True)
        self.f_reading.setObjectName("note")
        self.b_clear_touch = QPushButton("Clear touch-ups")
        self.b_clear_touch.setToolTip("Forget everything done on this drawing with Erase, Draw line and Fill / hole")
        self.b_clear_touch.clicked.connect(lambda: (self._set_and_refresh(touch=[]), self._sync_touch()))
        b_straight = QPushButton("Straighten photo…")
        b_straight.setToolTip("Flatten a photo taken at an angle, using the corners of the paper")
        b_straight.clicked.connect(self.straighten_photo)
        clear_crop = QPushButton("Clear crop")
        clear_crop.clicked.connect(lambda: self._set_and_refresh(crop=None))
        clear_axis = QPushButton("Clear axis")
        clear_axis.clicked.connect(lambda: self._set_and_refresh(axis=None))
        clear_origin = QPushButton("Clear origin")
        clear_origin.clicked.connect(lambda: self._set_and_refresh(origin=None))
        f.addRow("Name", self.f_name)
        f.addRow("Step", self.f_step)
        lrow = QHBoxLayout()
        lrow.addWidget(self.f_link, 1)
        lrow.addWidget(unlink)
        f.addRow("Linked to", lrow)
        f.addRow("Kind", self.f_kind)
        f.addRow("Section plane", self.f_plane)
        f.addRow("Section makes", self.f_mode)
        self.f_station_label = QLabel("Loft station")
        f.addRow(self.f_station_label, self.f_station)
        f.addRow(self.f_follow)
        self.f_twist_label, self.f_taper_label = QLabel("Twist"), QLabel("Taper to")
        f.addRow(self.f_twist_label, self.f_twist)
        f.addRow(self.f_taper_label, self.f_taper)
        self.kind_rows = {}
        for key, label, wdg in (("turns", "Turns", self.f_turns), ("rise", "Rise", self.f_rise),
                                ("graph", "Height graph", self.f_graph), ("width", "Width rails", self.f_width),
                                ("rail_fit", "Fit to rails", self.f_rail_fit), ("puff", "Puff", self.f_puff),
                                ("puff_prof", "Puff shape", self.f_puff_prof),
                                ("puff_edge", "Rounded edge", self.f_puff_edge),
                                ("puff_side", "Puff sides", self.f_puff_side),
                                ("rev_angle", "Revolve", self.f_rev_angle)):
            lab = QLabel(label)
            f.addRow(lab, wdg)
            self.kind_rows[key] = (lab, wdg)
        f.addRow(self.f_help)
        f.addRow(self.f_use)
        f.addRow(self.f_flip_h)
        f.addRow(self.f_flip_v)
        f.addRow(self.f_holes)
        f.addRow("Symmetric", self.f_sym)
        f.addRow("Curve fit", self.f_fit)
        f.addRow("Smoothing", self.f_smoothing)
        f.addRow(self.f_snap)
        f.addRow("Corner angle", self.f_corner)
        f.addRow("Clean up", self.f_cleanup)
        f.addRow(self.f_reading)
        f.addRow(self.f_colour)
        trow = QHBoxLayout()
        trow.addWidget(b_straight)
        trow.addWidget(self.b_clear_touch)
        f.addRow(trow)
        f.addRow("Ink threshold", self.f_thresh)
        f.addRow("Close gaps", self.f_gaps)
        row = QHBoxLayout()
        row.addWidget(clear_crop)
        row.addWidget(clear_axis)
        row.addWidget(clear_origin)
        f.addRow(row)
        lay.addWidget(box)

        lay.addWidget(self._build_lineup_box())
        dbox = CollapsibleBox(P.nameplate("Dimensions, mm", "Размеры"), "dims")
        dl = QVBoxLayout(dbox)
        self.dim_table = QTableWidget(0, 3)
        self.dim_table.setHorizontalHeaderLabels(["Label", "Value", "Measures"])
        self.dim_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.dim_table.verticalHeader().setVisible(False)
        self.dim_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.dim_table.cellDoubleClicked.connect(self.edit_dimension)
        self.dim_table.itemSelectionChanged.connect(self.on_dim_selected)
        dl.addWidget(self.dim_table)
        brow = QHBoxLayout()
        b_edit = QPushButton("Edit…")
        b_edit.clicked.connect(lambda: self.edit_dimension(self.dim_table.currentRow(), 0))
        b_del = QPushButton("Delete")
        b_del.clicked.connect(self.delete_dimension)
        brow.addWidget(b_edit)
        brow.addWidget(b_del)
        dl.addLayout(brow)
        orow = QHBoxLayout()
        for text, axis in (("Overall width", 0), ("Overall height", 1)):
            b = QPushButton(text)
            b.setToolTip("Add a dimension across the whole outline, edge to edge")
            b.clicked.connect(lambda _=False, a=axis: self.overall_dimension(a))
            orow.addWidget(b)
        dl.addLayout(orow)
        hint = QLabel("Dimension tool: drag between two points, or click an edge or circle, and type the real size. "
                      "Every dimension is met exactly; the drawing fills in the rest. Angles fix the "
                      "proportions of a direction that has no length dimension.")
        hint.setWordWrap(True)
        hint.setObjectName("note")
        dl.addWidget(hint)
        self.dim_table.setMinimumHeight(110)
        self.dim_table.setMaximumHeight(190)
        lay.addWidget(dbox)
        lay.addWidget(self._build_relief_box())
        lay.addStretch(1)

        vrow = QHBoxLayout()
        b_remove = QPushButton("Remove view")
        b_remove.clicked.connect(self.remove_view)
        vrow.addWidget(b_remove)
        lay.addLayout(vrow)
        return w

    def _build_relief_box(self) -> QWidget:
        box = CollapsibleBox(P.nameplate("Depth maps", "Рельеф"), "relief")
        lay = QVBoxLayout(box)
        self.r_list = QListWidget()
        self.r_list.setMaximumHeight(70)
        self.r_list.currentRowChanged.connect(lambda _r: self._show_relief())
        lay.addWidget(self.r_list)
        row = QHBoxLayout()
        b_add = QPushButton("Add depth map…")
        b_add.setToolTip("A grayscale image: white = high, black = low (e.g. from your depth mapper)")
        b_add.clicked.connect(self.add_relief)
        b_stamp = QPushButton("Stamp a drawing…")
        b_stamp.setToolTip("Use a line drawing (a monogram, a motif, a cut-out pattern) as a depth map:\n"
                           "its filled shapes or its lines are raised, engraved or cut through, like any depth map")
        b_stamp.clicked.connect(self.add_stamp)
        b_text = QPushButton("Add lettering…")
        b_text.setToolTip("A line of text in any installed font: raised, engraved or cut through, straight on or round a band")
        b_text.clicked.connect(self.add_lettering)
        b_del = QPushButton("Remove")
        b_del.clicked.connect(self.remove_relief)
        row.addWidget(b_add)
        row.addWidget(b_stamp)
        row.addWidget(b_del)
        lay.addLayout(row)
        lay.addWidget(b_text)

        f = QFormLayout()
        def dsp(lo, hi, dec, step, suffix="", tip=""):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(dec)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setToolTip(tip)
            sp.setKeyboardTracking(False)
            sp.valueChanged.connect(self.on_relief_props)
            return sp
        self.r_x = dsp(-1e5, 1e5, 1, 1, " px")
        self.r_y = dsp(-1e5, 1e5, 1, 1, " px")
        self.r_scale = dsp(0.001, 1000, 4, 0.01, "", "Drawing pixels per depth-map pixel")
        self.r_rot = dsp(-180, 180, 1, 1, "°", "Counter-clockwise")
        self.r_opacity = QSpinBox()
        self.r_opacity.setRange(5, 100)
        self.r_opacity.setSuffix(" %")
        self.r_opacity.valueChanged.connect(self.on_relief_props)
        self.r_size = QLabel()
        self.r_size.setObjectName("note")
        self.r_fit = QPushButton("Fit to outline")
        self.r_fit.setToolTip("Centre the depth map on this drawing's outline and size it to fit inside")
        self.r_fit.clicked.connect(self.fit_relief)
        self.r_apply = QPushButton("Apply")
        self.r_apply.setToolTip("Lock the placement: the build projects the depth map straight down onto the "
                                "model along this drawing's viewing direction")
        self.r_apply.clicked.connect(self.toggle_relief_applied)
        self.r_height = dsp(-50, 50, 3, 0.05, " mm", "Height difference from black to white. Negative = "
                            "white goes down.")
        self.r_offset = dsp(-50, 50, 3, 0.05, " mm", "Normal plane height: where black sits relative to the "
                            "model surface. 0 = on the surface (only raised). Negative = the base is sunk in, "
                            "so dark parts become engraving.")
        self.r_blur = dsp(0, 50, 1, 0.5, " px", "Soften the depth map before use (depth-map pixels)")
        self.r_res = dsp(0.005, 1, 3, 0.005, " mm", "Spacing of relief samples. Smaller = finer and slower.")
        self.r_invert = QCheckBox("Invert (dark = high)")
        self.r_back = QCheckBox("Project onto the far side")
        self.r_mapping = QComboBox()
        self.r_mapping.addItems(["Straight along this view", "Wrap around the band"])
        self.r_mapping.setToolTip(
            "Straight: projected along this drawing's viewing direction.\n"
            "Wrap: wrapped around a band whose axis lies in this drawing (a ring seen from the side). "
            "Distance from the axis across the picture becomes distance around the band, so the map "
            "sits on the side facing you and anything wider runs on around the back. Heights go out "
            "along the radius.")
        self.r_mapping.currentIndexChanged.connect(self.on_relief_props)
        self.r_axis = QComboBox()
        self.r_axis.addItems(["Auto", "X", "Y", "Z"])
        self.r_axis.setToolTip("The band's axis. Auto finds the finger hole.")
        self.r_axis.currentIndexChanged.connect(self.on_relief_props)
        self.r_repeat = QSpinBox()
        self.r_repeat.setRange(0, 360)
        self.r_repeat.setSpecialValueText("off (as placed)")
        self.r_repeat.setSuffix(" copies")
        self.r_repeat.setToolTip("Repeat the map this many times all the way around, stretched or squeezed "
                                 "around just enough to meet itself without a seam. Off = only where it is "
                                 "placed.")
        self.r_repeat.setKeyboardTracking(False)
        self.r_repeat.valueChanged.connect(self.on_relief_props)
        self.r_normal = QCheckBox("Push along the surface")
        self.r_normal.setToolTip("Raise and sink along the surface's own normal instead of straight along "
                                 "the projection, so the pattern keeps its full height on slopes (a domed "
                                 "signet face, the shoulders of a comfort-fit band).")
        self.r_pierce = dsp(0, 1, 2, 0.05, "", "Openwork: where the map is darker than this (0 = black, 1 = "
                            "white), cut right through the material underneath. Off at 0.")
        self.r_pierce.setSpecialValueText("off")
        self.r_enabled = QCheckBox("Use in model")
        self.r_stage = QComboBox()
        self.r_stage.addItems(["finished model", "its own step"])
        self.r_stage.setToolTip("Finished model: projected onto the whole merged model after every step "
                                "(and edge rounding).\nIts own step: applied right after this drawing's step, "
                                "so later steps (a stone seat cut, an add-on) act on the relief.")
        self.r_stage.currentIndexChanged.connect(self.on_relief_props)
        for cb in (self.r_invert, self.r_back, self.r_enabled, self.r_normal):
            cb.toggled.connect(self.on_relief_props)
        self.r_place_widgets = (self.r_x, self.r_y, self.r_scale, self.r_rot, self.r_fit)
        xy = QHBoxLayout()
        xy.addWidget(self.r_x)
        xy.addWidget(self.r_y)
        f.addRow("Centre x, y", xy)
        f.addRow("Scale", self.r_scale)
        f.addRow("Rotation", self.r_rot)
        f.addRow("Overlay opacity", self.r_opacity)
        f.addRow(self.r_size)
        pr = QHBoxLayout()
        pr.addWidget(self.r_fit)
        pr.addWidget(self.r_apply)
        f.addRow(pr)
        f.addRow("Mapping", self.r_mapping)
        self.r_wrap_rows = QWidget()
        wf = QFormLayout(self.r_wrap_rows)
        wf.setContentsMargins(0, 0, 0, 0)
        wf.addRow("Band axis", self.r_axis)
        wf.addRow("Repeat around", self.r_repeat)
        f.addRow(self.r_wrap_rows)
        f.addRow("Height (black→white)", self.r_height)
        f.addRow("Base plane height", self.r_offset)
        f.addRow("Smooth", self.r_blur)
        f.addRow("Detail", self.r_res)
        f.addRow("Cut through below", self.r_pierce)
        f.addRow(self.r_invert)
        f.addRow(self.r_normal)
        f.addRow("Apply to", self.r_stage)
        f.addRow(self.r_back)
        f.addRow(self.r_enabled)
        self.r_form = QWidget()
        self.r_form.setLayout(f)
        lay.addWidget(self.r_form)
        return box

    # ---- depth maps
    @property
    def current_relief(self) -> Relief | None:
        v = self.current
        i = self.r_list.currentRow()
        if v is None or not (0 <= i < len(v.reliefs)):
            return None
        return v.reliefs[i]

    def _relief_text(self, r: Relief) -> str:
        state = "applied" if r.applied else "placing"
        if not r.enabled:
            state += ", off"
        return f"{r.name or os.path.basename(r.image_path)}  ({state})"

    def _refresh_reliefs(self, select: int | None = None):
        v = self.current
        self.r_list.blockSignals(True)
        self.r_list.clear()
        if v is not None:
            self.r_list.addItems([self._relief_text(r) for r in v.reliefs])
            if v.reliefs:
                n = len(v.reliefs)
                self.r_list.setCurrentRow(min(select if select is not None else n - 1, n - 1))
        self.r_list.blockSignals(False)
        self._show_relief()

    def _relief_widgets(self):
        return (self.r_x, self.r_y, self.r_scale, self.r_rot, self.r_opacity, self.r_height, self.r_offset,
                self.r_blur, self.r_res, self.r_invert, self.r_back, self.r_enabled, self.r_stage,
                self.r_mapping, self.r_axis, self.r_repeat, self.r_normal, self.r_pierce)

    def _show_relief(self):
        r = self.current_relief
        self.canvas.active_relief = r
        self.r_form.setEnabled(r is not None)
        if r is not None:
            ws = self._relief_widgets()
            for wd in ws:
                wd.blockSignals(True)
            self.r_x.setValue(r.x)
            self.r_y.setValue(r.y)
            self.r_scale.setValue(r.scale)
            self.r_rot.setValue(r.rotation)
            self.r_opacity.setValue(int(round(r.opacity * 100)))
            self.r_height.setValue(r.height)
            self.r_offset.setValue(r.offset)
            self.r_blur.setValue(r.blur)
            self.r_res.setValue(r.resolution)
            self.r_invert.setChecked(r.invert)
            self.r_back.setChecked(r.from_back)
            self.r_stage.setCurrentIndex(1 if r.stage == "step" else 0)
            self.r_enabled.setChecked(r.enabled)
            self.r_mapping.setCurrentIndex(1 if r.mapping == "wrap" else 0)
            self.r_axis.setCurrentText((r.wrap_axis or "auto").upper() if r.wrap_axis in ("X", "Y", "Z")
                                       else "Auto")
            self.r_repeat.setValue(int(r.repeat))
            self.r_normal.setChecked(r.along_normal)
            self.r_pierce.setValue(r.pierce)
            self._relief_mapping_ui(r)
            for wd in ws:
                wd.blockSignals(False)
            for wd in self.r_place_widgets:
                wd.setEnabled(not r.applied)
            self.r_apply.setText("Move again" if r.applied else "Apply")
            it = self.r_list.currentItem()
            if it:
                it.setText(self._relief_text(r))
            self._update_relief_size()
        self.canvas.draw_reliefs()

    def _relief_mapping_ui(self, r: Relief):
        wrap = r.mapping == "wrap"
        self.r_wrap_rows.setVisible(wrap)
        self.r_back.setText("Inside of the band" if wrap else "Project onto the far side")
        self.r_back.setToolTip("Engrave or raise on the inside of the band (an inscription), read the right "
                               "way round from within." if wrap else
                               "Project onto the side facing away from this view.")
        self.r_apply.setToolTip("Lock the placement: the build wraps the depth map around the band" if wrap else
                                "Lock the placement: the build projects the depth map straight down onto "
                                "the model along this drawing's viewing direction")

    def _update_relief_size(self):
        r, v = self.current_relief, self.current
        if r is None or v is None:
            self.r_size.setText("")
            return
        pm = self.canvas._relief_pixmap(r)
        if pm is None:
            self.r_size.setText("Can't read this depth map.")
            return
        k = self._approx_mm_per_px(v) * r.scale
        around = f", {r.repeat} copies around" if r.mapping == "wrap" and r.repeat else ""
        self.r_size.setText(f"≈ {pm.width() * k:.2f} × {pm.height() * k:.2f} mm on the model, "
                            f"{r.resolution * 1000:.0f} µm detail{around}")

    def on_relief_props(self, *_):
        r = self.current_relief
        if r is None:
            return
        r.x, r.y = self.r_x.value(), self.r_y.value()
        r.scale, r.rotation = self.r_scale.value(), self.r_rot.value()
        r.opacity = self.r_opacity.value() / 100.0
        r.height, r.offset = self.r_height.value(), self.r_offset.value()
        r.blur, r.resolution = self.r_blur.value(), self.r_res.value()
        r.stage = "step" if self.r_stage.currentIndex() == 1 else "final"
        r.invert, r.from_back, r.enabled = (self.r_invert.isChecked(), self.r_back.isChecked(),
                                            self.r_enabled.isChecked())
        r.mapping = "wrap" if self.r_mapping.currentIndex() == 1 else "project"
        r.wrap_axis = "auto" if self.r_axis.currentIndex() == 0 else self.r_axis.currentText()
        r.repeat = self.r_repeat.value()
        r.along_normal = self.r_normal.isChecked()
        r.pierce = self.r_pierce.value()
        self._relief_mapping_ui(r)
        it = self.r_list.currentItem()
        if it:
            it.setText(self._relief_text(r))
        self._update_relief_size()
        self.canvas.draw_reliefs()
        self._mark_dirty()

    def add_stamp(self):
        """A drawing turned into a depth map (white = the drawn shapes, or the lines), placed over
        this view like any depth map: raise it, engrave it (negative offset) or cut it through."""
        v = self.current
        if v is None:
            return
        if v.kind not in ("front", "side", "top"):
            QMessageBox.information(self, "Stamp", "Stamps go on a front, side or top view, like depth maps.")
            return
        others = [x for x in self.project.views if x is not v]
        labels = [f"{x.name or os.path.basename(x.image_path)}  (a drawing in this project)" for x in others]
        labels.append("An image file…")
        choice, ok = QInputDialog.getItem(self, "Stamp a drawing", "Which drawing?", labels, len(labels) - 1, False)
        if not ok:
            return
        if choice == labels[-1]:
            src, _ = QFileDialog.getOpenFileName(self, "Drawing to stamp", os.path.dirname(v.image_path),
                                                 "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)")
            if not src:
                return
            sview = View(src, "reference")
        else:
            sview = others[labels.index(choice)]
        how, ok = QInputDialog.getItem(self, "Stamp a drawing", "What should stand out?",
                                       ["The shapes, filled in (closed outlines; inner ones are holes)",
                                        "The lines themselves (line engraving or raised wire lines)"], 0, False)
        if not ok:
            return
        from .silhouette import fill_ink, view_ink
        gray = cv2.imread(sview.image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            QMessageBox.warning(self, "Stamp", f"Couldn't read {sview.image_path}")
            return
        if how.startswith("The shapes"):
            m = fill_ink(sview, view_ink(sview, gray)[0], gray.shape)
        else:
            ink, f = view_ink(sview, gray)
            m = cv2.resize(ink, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR) if f < 1 else ink
        if not m.any():
            QMessageBox.warning(self, "Stamp", "No shapes found in that drawing. Try a crop or 'Close gaps' on it.")
            return
        from .relief import stamp_png
        folder = os.path.dirname(os.path.abspath(self.project.path)) if self.project.path else os.path.dirname(v.image_path)
        base = os.path.splitext(os.path.basename(sview.image_path))[0]
        out = stamp_png(m, os.path.join(folder, f"{base}-stamp.png"))
        self._add_relief_file(v, out)
        self.current_relief.blur = 0.5
        self.statusBar().showMessage("Stamp added: place it, then Apply. Height raises the shapes; to engrave "
                                     "them set Height 0 and Offset to minus the depth (e.g. −0.3); Invert plus "
                                     "'Cut through below' 0.5 cuts them right through (openwork).", 15000)

    def add_lettering(self):
        """A line of text as a depth map: raised, engraved or cut through, straight on or round a band."""
        v = self.current
        if v is None:
            return
        if v.kind not in ("front", "side", "top"):
            QMessageBox.information(self, "Lettering", "Lettering goes on a front, side or top view.")
            return
        from .output_ui import LetteringDialog
        dlg = LetteringDialog(self, v)
        if dlg.exec() != QDialog.Accepted or not dlg.text.text().strip():
            return
        try:
            mask, cap = dlg.mask()
            r = self.place_lettering(v, dlg, mask, cap)
        except Exception as ex:
            QMessageBox.warning(self, "Lettering", str(ex))
            return
        v.reliefs.append(r)
        self._refresh_reliefs(len(v.reliefs) - 1)
        self._mark_dirty()
        self.statusBar().showMessage("Lettering placed in the middle of the drawing and applied. 'Move again' lets you "
                                     "drag it somewhere else.", 12000)

    def place_lettering(self, v: View, dlg, mask, cap) -> Relief:
        from .geometry import geometry_views, prepare
        from .relief import stamp_png
        folder = os.path.dirname(os.path.abspath(self.project.path)) if self.project.path else os.path.dirname(v.image_path)
        png = stamp_png(mask, os.path.join(folder, "lettering.png"))
        try:
            pv = next(p for p in prepare(self.project, geometry_views(self.project, self.project.step_of(v))) if p.view is v)
            mm = pv.umap.mean_scale()
        except Exception:
            mm = self._approx_mm_per_px(v)
        gray = cv2.imread(v.image_path, cv2.IMREAD_GRAYSCALE)
        at = (gray.shape[1] / 2, gray.shape[0] / 2)
        try:
            from .geometry import view_mask
            ys, xs = np.nonzero(view_mask(v, gray, self.project)[0])
            at = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
        except Exception:
            pass
        return dlg.relief(png, cap, mm, at)

    def add_relief(self):
        v = self.current
        if v is None:
            return
        if v.kind not in ("front", "side", "top"):
            QMessageBox.information(self, "Depth map", "Depth maps go on a front, side or top view: they are "
                                    "projected along that view's direction onto the model.")
            return
        p, _ = QFileDialog.getOpenFileName(self, "Add depth map", os.path.dirname(v.image_path),
                                           "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)")
        if not p:
            return
        self._add_relief_file(v, p)

    def _add_relief_file(self, v: View, p: str):
        r = Relief(p, name=os.path.splitext(os.path.basename(p))[0])
        v.reliefs.append(r)
        self._refresh_reliefs(len(v.reliefs) - 1)
        self.fit_relief()
        self.tool_actions["relief"].setChecked(True)
        self.canvas.set_tool("relief")
        self.statusBar().showMessage("Place the depth map: drag it, Shift+wheel to resize, Ctrl+wheel to turn, "
                                     "then press Apply.", 10000)
        self._mark_dirty()

    def fit_relief(self):
        r, v = self.current_relief, self.current
        if r is None or v is None or r.applied:
            return
        pm = self.canvas._relief_pixmap(r)
        if pm is None:
            return
        try:
            from .geometry import view_mask
            mask, _ = view_mask(v, cv2.imread(v.image_path, cv2.IMREAD_GRAYSCALE), self.project)
            ys, xs = np.nonzero(mask)
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        except Exception:
            h, w = self.canvas.image_item.pixmap().height(), self.canvas.image_item.pixmap().width()
            x0, x1, y0, y1 = 0, w, 0, h
        r.x, r.y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        t = np.radians(r.rotation)
        bw = abs(np.cos(t)) * pm.width() + abs(np.sin(t)) * pm.height()
        bh = abs(np.sin(t)) * pm.width() + abs(np.cos(t)) * pm.height()
        r.scale = float(min((x1 - x0) / bw, (y1 - y0) / bh))
        self._show_relief()
        self._mark_dirty()

    def toggle_relief_applied(self):
        r = self.current_relief
        if r is None:
            return
        r.applied = not r.applied
        if r.applied:
            self.tool_actions["pan"].setChecked(True)
            self.canvas.set_tool("pan")
            self.statusBar().showMessage("Depth map applied: the next build projects it onto the model.", 8000)
        else:
            self.tool_actions["relief"].setChecked(True)
            self.canvas.set_tool("relief")
        it = self.r_list.currentItem()
        if it:
            it.setText(self._relief_text(r))
        self._show_relief()
        self._mark_dirty()

    def remove_relief(self):
        v, r = self.current, self.current_relief
        if r is None:
            return
        v.reliefs.remove(r)
        self._refresh_reliefs()
        self._mark_dirty()

    # ---- scale, line-up, grid and snapping
    def _build_lineup_box(self) -> QWidget:
        box = CollapsibleBox(P.nameplate("Scale and line-up", "Масштаб"), "lineup")
        f = QFormLayout(box)
        self.l_info = QLabel()
        self.l_info.setWordWrap(True)
        f.addRow(self.l_info)
        row = QHBoxLayout()
        self.l_base = QPushButton("Make base")
        self.l_base.setToolTip("The base drawing's origin and scale are the reference: the other drawings take\n"
                               "theirs from it unless you give them their own")
        self.l_base.clicked.connect(self.make_base)
        self.l_scale = QPushButton("Scale line")
        self.l_scale.setToolTip("Drag across something of known size on this drawing and type that size  [K]")
        self.l_scale.clicked.connect(lambda: self.tool_actions["scale"].trigger())
        self.l_clear = QPushButton("Clear scale")
        self.l_clear.setToolTip("Drop this drawing's own scale, so it follows the base drawing again")
        self.l_clear.clicked.connect(self.clear_scale)
        for b in (self.l_base, self.l_scale, self.l_clear):
            row.addWidget(b)
        f.addRow(row)
        self.l_show = QComboBox()
        self.l_show.setToolTip("Another drawing shown on this one, to scale, with its edges carried across")
        self.l_show.activated.connect(lambda _i: self._overlay_changed())
        self.l_place = QComboBox()
        self.l_place.addItems(["beside", "on top"])
        self.l_place.setToolTip("beside: laid out like a drafting sheet, edges running across from view to view\n"
                                "on top: straight over this drawing\n(views of the same plane always go on top)")
        self.l_place.activated.connect(lambda _i: self._overlay_changed())
        self.l_opacity = QSlider(Qt.Horizontal)
        self.l_opacity.setRange(5, 100)
        self.l_opacity.setValue(45)
        self.l_opacity.valueChanged.connect(self._ghost_opacity)
        f.addRow("Show over it", self.l_show)
        f.addRow("Placed", self.l_place)
        f.addRow("Strength", self.l_opacity)
        self.l_match = QLabel()
        self.l_match.setWordWrap(True)
        f.addRow(self.l_match)
        self.l_auto = QPushButton("Line up with base")
        self.l_auto.setToolTip("Match this drawing's outline to the base drawing's along the axes both show")
        self.l_auto.clicked.connect(self.line_up)
        f.addRow(self.l_auto)
        self._overlay = "base"          # "base", "off", "all" or a drawing's id
        return box

    def _build_status_tools(self):
        """Grid and snap switches at the right end of the status bar, with the pointer's position."""
        bar = self.statusBar()
        self.pos_label = QLabel()
        self.pos_label.setMinimumWidth(210)
        self.canvas.readout.connect(self.pos_label.setText)
        bar.addPermanentWidget(self.pos_label)
        self.grid_btn = QPushButton("Grid…")
        self.grid_btn.setToolTip("Grid spacing, subdivisions and snapping")
        self.grid_btn.clicked.connect(self.grid_settings)
        for key, text in (("snap_lines", "Snap lines"), ("snap_grid", "Snap grid"), ("grid", "Grid"),
                          ("magnifier", "Magnifier")):
            b = QToolButton()
            b.setDefaultAction(self.aid_actions[key])
            b.setText(text)
            b.setToolButtonStyle(Qt.ToolButtonTextOnly)
            bar.addPermanentWidget(b)
            self.aid_actions[key].setIconText(text)
        bar.addPermanentWidget(self.grid_btn)

    def _set_aid(self, key: str, on: bool):
        self.canvas.prefs[key] = on
        _qsettings().setValue(f"aids/{key}", on)
        self.canvas.magnifier.hide()
        self.canvas.viewport().update()
        if on and key in ("grid", "snap_grid") and self.current is not None and (
                self.canvas.frame is None or self.canvas.frame.provisional):
            self.statusBar().showMessage("The grid appears once a scale line or dimension gives the drawing a size.", 6000)

    def _ensure_base(self):
        """Pick a base drawing for a project that has none yet: the first front, side or top view."""
        if self.project.base_view() is None:
            views = [v for v in self.project.views if v.use_in_model]
            pick = next((v for k in (("front",), ("side", "top"), ("section",)) for v in views if v.kind in k), None)
            self.project.base = pick.id if pick else ""

    def make_base(self):
        v = self.current
        if v is None:
            return
        self.project.base = v.id
        self._mark_dirty()
        self._refresh_tree()
        self.statusBar().showMessage(f"{v.name or v.kind} is the base drawing: the others take their scale and "
                                     "place from it.", 6000)

    def clear_scale(self):
        self._set_and_refresh(scale=0.0, scale_line=None)

    def _ghost_opacity(self, n: int):
        self.canvas.ghost_opacity = n / 100
        self.canvas.draw_ghosts()

    def _overlay_changed(self):
        self._overlay = self.l_show.currentData()
        self._refresh_assist()

    def _overlay_refs(self) -> list[View]:
        v, base = self.current, self.project.base_view()
        if v is None or self._overlay == "off":
            return []
        if self._overlay == "all":
            st = self.project.step_of(v)
            out = [w for w in self.project.views if w is not v and (self.project.step_of(w) is st or w is base)]
            return sorted(out, key=lambda w: w is not base)
        w = base if self._overlay == "base" else self.project.view_by_id(self._overlay)
        return [w] if w is not None and w is not v else []

    def _refresh_assist(self):
        """Bring everything that depends on sizes and places up to date for the drawing on screen: its
        mm frame (grid, rulers, read-outs), what points snap to, and the drawings shown over it."""
        c, v = self.canvas, self.current
        try:
            self._frames = frames(self.project)
        except Exception as ex:           # an aid must never take the drawing down with it
            self._frames = {}
            self.statusBar().showMessage(f"Couldn't line up the drawings: {ex}", 6000)
        c.frame = self._frames.get(v.id) if v is not None else None
        c.grid_mm = grid_step(self.project, self._frames)
        c.grid_sub = self.project.workspace.subdivisions
        c.refs = []
        if v is not None and c.image_item is not None:
            gray = cv2.imread(v.image_path, cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                c.snapper.set_ink(*view_ink(v, gray))
            pts = [p for p in c.snap_points]
            if v.origin:
                pts.append((*v.origin, "origin"))
            c.snapper.set_curves(self._fits, pts)
        place = self.l_place.currentText()
        matches = []
        if c.frame is not None:
            for w in self._overlay_refs():
                fr = self._frames.get(w.id)
                if fr is None or not shared_axes(c.frame, fr):
                    continue
                g = ghost(c.frame, fr, place)
                if g is not None:
                    c.refs.append((fr, g, guides(c.frame, fr)))
            if c.refs:
                matches = compare(c.frame, c.refs[0][0])
        c.snapper.guides = c.refs[0][2] if c.refs else []
        first = c.refs[0][0] if c.refs else None
        axes = {i for _, i, _ in shared_axes(c.frame, first)} if first else set()
        base = self.project.base_view()
        c.lineup_axes = (0 in axes and v is not base, 1 in axes and v is not base)
        c.draw_ghosts()
        if c.refs and not c.zoomed:
            c.fit_all()
        c.viewport().update()
        self._sync_lineup(matches, first)
        self._update_origin_banner()

    def _sync_lineup(self, matches, first):
        v, base, fr = self.current, self.project.base_view(), self.canvas.frame
        self.l_show.blockSignals(True)
        self.l_show.clear()
        self.l_show.addItem("Base drawing" + (f" ({base.name or base.kind})" if base else " (none)"), "base")
        self.l_show.addItem("Nothing", "off")
        self.l_show.addItem("All of this step (sheet)", "all")
        for w in self.project.views:
            if w is not v and w.id in self._frames:
                self.l_show.addItem(w.name or os.path.basename(w.image_path), w.id)
        i = self.l_show.findData(self._overlay)
        self.l_show.setCurrentIndex(i if i >= 0 else 0)
        self.l_show.blockSignals(False)
        if v is None:
            return
        self.l_base.setEnabled(v is not base and v.kind in ("front", "side", "top", "section"))
        self.l_clear.setEnabled(v.px_scale() > 0)
        self.l_auto.setEnabled(fr is not None and base is not None and v is not base and base.id in self._frames)
        if fr is None:
            self.l_info.setText("Not lined up: no outline found, or this kind of drawing isn't placed in the model.")
        else:
            sx, sy = fr.mm_per_px()
            size = f"{fr.hi[0] - fr.lo[0]:.4g} x {fr.hi[1] - fr.lo[1]:.4g} mm"
            how = ("its scale line" if v.scale_line else "its own scale" if v.scale > 0 else
                   "its dimensions" if any(d.orient != "ang" for d in v.dimensions) else
                   "the base drawing" if base is not None and v is not base else "the other drawings")
            self.l_info.setText(
                ("<b>Base drawing.</b> " if v is base else "") +
                ("No size yet: draw a Scale line or a dimension on the base drawing." if fr.provisional else
                 f"{size}, sized by {how} ({(sx + sy) / 2:.4g} mm per pixel)."))
        if first is None:
            self.l_match.setText("")
        elif not matches:
            self.l_match.setText("These two share an axis, but not a full outline to compare.")
        else:
            good = all(m.ok() for m in matches)
            self.l_match.setText(f"<span style='color:{P.C['go' if good else 'caution']}'>"
                                 + "<br>".join(m.text() for m in matches) + "</span>")

    def line_up(self):
        v, base = self.current, self.project.base_view()
        if v is None or base is None or v is base:
            return
        if v.scale > 0:
            v.scale = 0.0                    # a scale typed or wheeled by hand gives way; a scale line stays
            self._frames = frames(self.project)
        fv, fb = self._frames.get(v.id), self._frames.get(base.id)
        pts = self.canvas.snap_points
        at = aligned_origin(fv, fb, tuple(v.origin) if v.origin else pts[0][:2] if pts else None) \
            if fv is not None and fb is not None else None
        if at is None:
            self.statusBar().showMessage("These two drawings have no outline edge in common to match.", 5000)
            return
        self._set_and_refresh(origin=at)
        self._after_origin(v)

    def _after_origin(self, v: View):
        it = self.tree.currentItem()
        if it:
            it.setText(0, self._view_text(v))

    def _drag_lineup(self, delta):
        v, fr = self.current, self.canvas.frame
        if v is None or fr is None:
            return
        o = v.origin or [float(x) for x in fr.to_px([[0.0, 0.0]])[0]]
        self._set_and_refresh(origin=[o[0] + delta[0], o[1] + delta[1]])
        self._after_origin(v)
        self._refresh_assist()

    def _scale_lineup(self, factor: float):
        v, fr = self.current, self.canvas.frame
        if v is None or fr is None or fr.provisional or v is self.project.base_view():
            return
        if any(d.orient != "ang" for d in v.dimensions):
            self.statusBar().showMessage("This drawing's dimensions set its scale. Change those instead.", 5000)
            return
        sx, sy = fr.mm_per_px()
        if v.origin is None:
            v.origin = [float(x) for x in fr.to_px([[0.0, 0.0]])[0]]
        self._set_and_refresh(scale=(sx + sy) / 2 * factor, scale_line=None)
        self._refresh_assist()

    def grid_settings(self):
        dlg = ProjectDialog(self, self.project.workspace, self.canvas.prefs, new=False)
        if dlg.exec() == QDialog.Accepted:
            self._apply_project_dialog(dlg)
            self._mark_dirty()
            self._refresh_assist()

    def _apply_project_dialog(self, dlg):
        dlg.apply(self.project.workspace)
        for k, on in dlg.prefs().items():
            self.aid_actions[k].setChecked(on)

    def new_project(self):
        if not self._ok_to_leave():
            return
        dlg = ProjectDialog(self, Project().workspace, self.canvas.prefs, new=True)
        if dlg.exec() != QDialog.Accepted:
            return
        p = Project()
        self._show_project(p)
        self._apply_project_dialog(dlg)
        if p.workspace.item_size > 0:
            p.settings.stl_tolerance = accuracy_for(p.workspace.item_size)
        self._reset_history()
        self.statusBar().showMessage("New project. Add the drawings; the first one becomes the base drawing.")
        self.add_images()

    def overall_dimension(self, axis: int):
        """A dimension across the whole outline: axis 0 = width, 1 = height."""
        if not self._fits:
            self.statusBar().showMessage("No outline found to measure across yet.", 4000)
            return
        pts = np.concatenate([sg.pts for segs in self._fits for sg in segs])
        lo, hi = pts.min(0), pts.max(0)
        off = 0.05 * float((hi - lo).max())
        if axis == 0:
            y = float(hi[1] + off)
            d = Dimension(float(lo[0]), y, float(hi[0]), y, 0.0, "h", "width")
        else:
            x = float(hi[0] + off)
            d = Dimension(x, float(lo[1]), x, float(hi[1]), 0.0, "v", "height")
        self.on_dimension_added(d)

    def _set_panel_enabled(self, on: bool):
        if hasattr(self, "side"):
            self.side.setEnabled(on)

    # ---- helpers
    @property
    def current(self) -> View | None:
        return self.project.view_by_id(self._cur_view)

    @property
    def current_step(self) -> Step:
        v = self.current
        if v is not None:
            return self.project.step_of(v)
        return next((st for st in self.project.steps if st.id == self._cur_step), self.project.steps[-1])

    def _mark_dirty(self):
        self.dirty = True
        self._update_title()
        self._snap_timer.start()     # changes in quick succession (a spin box held down) undo as one

    # ---- undo / redo: whole-project snapshots (projects are small: paths, numbers and points)
    def _reset_history(self):
        import json
        self._snap_timer.stop()
        self._history = [json.dumps(self.project.snapshot(), sort_keys=True)]
        self._hpos = 0
        self._sync_undo()

    def _record(self):
        import json
        s = json.dumps(self.project.snapshot(), sort_keys=True)
        if s == self._history[self._hpos]:
            return
        del self._history[self._hpos + 1:]
        self._history.append(s)
        if len(self._history) > 200:
            del self._history[0]
        self._hpos = len(self._history) - 1
        self._sync_undo()

    def _sync_undo(self):
        if hasattr(self, "undo_action"):
            self.undo_action.setEnabled(self._hpos > 0)
            self.redo_action.setEnabled(self._hpos < len(self._history) - 1)

    def undo(self):
        if self._snap_timer.isActive():
            self._snap_timer.stop()
            self._record()
        if self._hpos > 0:
            self._hpos -= 1
            self._restore(self._history[self._hpos])
            self.statusBar().showMessage("Undone.", 2500)

    def redo(self):
        if self._snap_timer.isActive():
            self._snap_timer.stop()
            self._record()
        if self._hpos < len(self._history) - 1:
            self._hpos += 1
            self._restore(self._history[self._hpos])
            self.statusBar().showMessage("Redone.", 2500)

    def _restore(self, snap: str):
        import json
        self.project = Project.from_json(json.loads(snap), path=self.project.path)
        self.canvas.project = self.project
        self.canvas.active_relief = None
        if self.project.view_by_id(self._cur_view) is None:
            self._cur_view = None
        if not any(st.id == self._cur_step for st in self.project.steps):
            self._cur_step = self.project.steps[0].id
        self.canvas.keep_zoom = True
        self.dirty = True
        self._update_title()
        self._sync_undo()
        on_3d = self.tabs.currentWidget() is self.preview
        sel = self.canvas.selected_dim
        self._refresh_tree()
        if self.current is not None and 0 <= sel < len(self.current.dimensions):
            self.canvas.selected_dim = sel
            self.canvas.redraw_overlays()
        if on_3d:
            self.tabs.setCurrentWidget(self.preview)

    # ---- recent projects
    def _recent(self) -> list[str]:
        r = _qsettings().value("recent", []) or []
        return [r] if isinstance(r, str) else list(r)

    def _add_recent(self, path: str):
        path = os.path.abspath(path)
        r = [p for p in self._recent() if p != path]
        _qsettings().setValue("recent", [path] + r[:9])

    def _fill_home(self):
        """The Petrel logo's menu: start something, or pick up a recent project."""
        m = self.home_menu
        m.clear()
        m.addAction("New project…", self.new_project)
        m.addAction("Add images…", self.add_images)
        m.addAction("Open project…", self.open_dialog)
        m.addSeparator()
        recent = [p for p in self._recent() if os.path.exists(p)]
        for p in recent:
            m.addAction(os.path.basename(p), lambda p=p: self.open_project(p)).setToolTip(p)
        if not recent:
            m.addAction("No recent projects").setEnabled(False)

    def _fill_recent(self):
        self.recent_menu.clear()
        paths = [p for p in self._recent() if os.path.exists(p)]
        for p in paths:
            self.recent_menu.addAction(os.path.basename(p), lambda p=p: self.open_project(p)).setToolTip(p)
        if not paths:
            self.recent_menu.addAction("(none yet)").setEnabled(False)

    def _update_title(self):
        name = os.path.basename(self.project.path) if self.project.path else "untitled"
        self.setWindowTitle(f"SketchCAD – {name}{' *' if self.dirty else ''}")

    def _view_text(self, v: View) -> str:
        extra = ""
        if v.kind == "section" and v.effective_section_mode() == "loft":
            extra = " (station from line)" if v.parent and v.marker else f" @ {v.station:g}{'°' if v.axis else ' mm'}"
        if v.kind in ("front", "side", "top", "section"):
            extra += "  ⊕" if v.origin else "  (no origin)"
        if v.id == self.project.base:
            extra += "  base"
        return f"{v.name or os.path.basename(v.image_path)}\n[{v.kind}]{extra}"

    def _refresh_tree(self):
        """Steps at the top level; each step's drawings under it; sections and details linked to a
        drawing under that drawing."""
        self.tree.blockSignals(True)
        self.tree.clear()
        select = None
        icons = {}
        for i, st in enumerate(self.project.steps):
            status = self._step_status.get(st.id, "")
            it = QTreeWidgetItem([f"{i + 1}. {st.name}  [{st.stone.setting + ' stone' if st.stone else st.op}]{'' if st.enabled else '  (off)'}  {status}"])
            f = it.font(0)
            f.setBold(True)
            it.setFont(0, f)
            it.setData(0, Qt.UserRole, ("step", st.id))
            self.tree.addTopLevelItem(it)
            if self._cur_view is None and st.id == self._cur_step:
                select = it
            in_step = self.project.views_in_step(st)
            ids = {v.id for v in in_step}

            def add(v, parent_item):
                nonlocal select
                if v.image_path not in icons:
                    pm = load_pixmap(v.image_path)
                    icons[v.image_path] = QIcon(pm.scaled(48, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                ci = QTreeWidgetItem([self._view_text(v)])
                ci.setIcon(0, icons[v.image_path])
                ci.setData(0, Qt.UserRole, ("view", v.id))
                parent_item.addChild(ci)
                if v.id == self._cur_view:
                    select = ci
                for c in self.project.children(v):
                    if c.id in ids:
                        add(c, ci)

            for v in in_step:
                if not (v.parent and v.parent in ids):
                    add(v, it)
            it.setExpanded(True)
        self.tree.expandAll()
        self.tree.blockSignals(False)
        if select is not None:
            self.tree.setCurrentItem(select)
        self._show_selection()

    def _on_tree_select(self, item, _prev=None):
        if item is None:
            return
        kind, ident = item.data(0, Qt.UserRole)
        if kind == "step":
            self._cur_step, self._cur_view = ident, None
        else:
            self._cur_view = ident
            v = self.current
            self._cur_step = self.project.step_of(v).id if v else None
        self._show_selection()

    def _show_selection(self):
        v = self.current
        if v is not None:
            self.side_stack.setCurrentIndex(0)
            self.select_view()
        else:
            self.canvas.show_view(None)
            self.side_stack.setCurrentIndex(1)
            st = self.current_step
            step_w = (self.s_name, self.s_op, self.s_enabled, *self.s_off, *self.s_rot, self.s_repeat,
                      self.s_copies, self.s_span, self.s_path, self.s_align, self.s_alt, self.s_spacing,
                      self.s_round, self.s_join, self.s_hollow, self.s_open)
            for wd in step_w:
                wd.blockSignals(True)
            self.s_name.setText(st.name)
            self.s_op.setCurrentText(st.op)
            self.s_enabled.setChecked(st.enabled)
            for sp, val in zip(self.s_off, st.offset):
                sp.setValue(val)
            for sp, val in zip(self.s_rot, st.rotate):
                sp.setValue(val)
            self.s_repeat.setCurrentText(st.repeat)
            self.s_copies.setValue(st.copies)
            self.s_span.setValue(st.span)
            self.s_path.clear()
            self.s_path.addItem("—", "")
            for pv in self.project.views:
                if pv.kind == "path":
                    self.s_path.addItem(pv.name or os.path.basename(pv.image_path), pv.id)
            self.s_path.setCurrentIndex(max(0, self.s_path.findData(st.repeat_path)))
            self.s_align.setChecked(st.path_align)
            self.s_alt.setValue(st.alternate)
            self.s_spacing.setValue(st.spacing)
            self.s_round.setValue(st.round_edges)
            self.s_join.setValue(st.round_join)
            self.s_hollow.setValue(st.hollow)
            self.s_open.setCurrentText(st.hollow_open)
            self.s_stone.setVisible(st.stone is not None)
            for wd in (self.s_op, self.s_round, self.s_join, self.s_hollow, self.s_open):
                wd.setEnabled(st.stone is None)
            self._sync_step_ui()
            for wd in step_w:
                wd.blockSignals(False)
            self._set_panel_enabled(True)

    def _tree_menu(self, pos):
        item = self.tree.itemAt(pos)
        menu = QMenu(self)
        menu.addAction("New step", self.add_step)
        menu.addAction("Add images to this step…", self.add_images)
        if item is not None and item.data(0, Qt.UserRole)[0] == "step":
            menu.addAction("Build to here", self.build_to_here)
            menu.addAction("Delete step", self.delete_step)
        elif item is not None:
            menu.addAction("Remove this drawing", self.remove_view)
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    # ---- steps
    def add_step(self):
        name, ok = QInputDialog.getText(self, "New step", "Name of the step (e.g. Head, Stone seat, Gallery):",
                                        text=f"Step {len(self.project.steps) + 1}")
        if not ok:
            return None
        op, ok = QInputDialog.getItem(self, "New step", "This step's drawings will…",
                                      ["add material", "cut material away", "intersect (keep the overlap)"], 0, False)
        if not ok:
            return None
        st = Step(name.strip() or f"Step {len(self.project.steps) + 1}",
                  {"a": "add", "c": "cut", "i": "intersect"}[op[0]])
        self.project.steps.append(st)
        self._cur_step, self._cur_view = st.id, None
        self._mark_dirty()
        self._refresh_tree()
        return st

    def add_stone(self):
        from .output_ui import StoneDialog
        st = Step(f"Stone {1 + sum(x.stone is not None for x in self.project.steps)}")
        dlg = StoneDialog(self, st)
        if dlg.exec() != QDialog.Accepted:
            return
        dlg.apply(st)
        self.project.steps.append(st)
        self._cur_step, self._cur_view = st.id, None
        self._mark_dirty()
        self._refresh_tree()
        self.statusBar().showMessage("Stone added as a step. Build to see it; Turn, Move and Repeat place it.", 10000)

    def edit_stone(self):
        from .output_ui import StoneDialog
        st = self.current_step
        if st.stone is None:
            return
        dlg = StoneDialog(self, st)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply(st)
            self._mark_dirty()
            self._refresh_tree()

    def add_images_new_step(self):
        if self.add_step() is not None:
            self.add_images()

    def delete_step(self):
        st = self.current_step
        if len(self.project.steps) == 1:
            QMessageBox.information(self, "Delete step", "The model needs at least one step.")
            return
        first = next(s for s in self.project.steps if s is not st)
        for v in self.project.views_in_step(st):
            v.step = first.id
        self.project.steps.remove(st)
        self._cur_step, self._cur_view = first.id, None
        self._mark_dirty()
        self._refresh_tree()

    def move_step(self, delta: int):
        st = self.current_step
        i = self.project.steps.index(st)
        j = i + delta
        if 0 <= j < len(self.project.steps):
            steps = self.project.steps
            steps[i], steps[j] = steps[j], steps[i]
            self._mark_dirty()
            self._refresh_tree()

    def on_step_props(self, *_):
        st = self.current_step
        st.name = self.s_name.text().strip() or st.name
        st.op = self.s_op.currentText()
        st.enabled = self.s_enabled.isChecked()
        st.offset = [sp.value() for sp in self.s_off]
        st.rotate = [sp.value() for sp in self.s_rot]
        st.repeat = self.s_repeat.currentText()
        st.copies = self.s_copies.value()
        st.span = self.s_span.value()
        st.repeat_path = self.s_path.currentData() or ""
        st.path_align = self.s_align.isChecked()
        st.alternate = self.s_alt.value()
        st.spacing = self.s_spacing.value()
        st.round_edges = self.s_round.value()
        st.round_join = self.s_join.value()
        st.hollow = self.s_hollow.value()
        st.hollow_open = self.s_open.currentText()
        self._sync_step_ui()
        self._mark_dirty()
        it = self.tree.currentItem()
        if it is not None and it.data(0, Qt.UserRole)[0] == "step":
            i = self.project.steps.index(st)
            it.setText(0, f"{i + 1}. {st.name}  [{st.stone.setting + ' stone' if st.stone else st.op}]{'' if st.enabled else '  (off)'}")

    def _sync_step_ui(self):
        r = self.s_repeat.currentText()
        self.s_copies.setEnabled(r != "none" and not r.startswith("mirror"))
        self.s_span.setEnabled(r.startswith("around"))
        self.s_path.setEnabled(r == "along path")
        self.s_align.setEnabled(r == "along path")
        self.s_alt.setEnabled(r == "along path")
        self.s_spacing.setEnabled(r.startswith("row"))
        self.s_open.setEnabled(self.s_hollow.value() > 0 and self.current_step.stone is None)

    def clear_cache(self):
        from .geometry import clear_cache
        clear_cache(self.project)
        self._step_status.clear()
        self._refresh_tree()
        self.statusBar().showMessage("Build cache cleared: the next build recomputes every step.", 5000)

    # ---- project actions
    def add_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add drawing images", "",
                                                "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)")
        if not files:
            return
        guesses = ["front", "side", "top"]
        st = self.current_step
        first = None
        new_views = []
        fresh = not self.project.views      # older projects without a base drawing stay as they are
        for i, fpath in enumerate(files):
            base = os.path.splitext(os.path.basename(fpath))[0].lower()
            kind = next((k for k in VIEW_KINDS if k in base), None)
            if kind is None:
                used = {v.kind for v in self.project.views_in_step(st)}
                kind = next((g for g in guesses if g not in used), "reference")
            v = View(fpath, kind, os.path.splitext(os.path.basename(fpath))[0], step=st.id)
            self.project.views.append(v)
            new_views.append(v)
            first = first or v
        if fresh:
            self._ensure_base()
        self._cur_view = first.id
        self._mark_dirty()
        self._refresh_tree()
        # First step for each new drawing: its kind and origin, so every view lands in the right place.
        if any(v.kind in ("front", "side", "top", "section") for v in new_views):
            self.start_origin_setup(new_views)
        else:
            self.statusBar().showMessage("Check each view's Kind on the right, then add dimensions with the Dimension tool.")

    def drawings_to_model(self):
        """The one-go route: photos in, castable solid out (parts_ui.py)."""
        from .pipeline import usable_views
        if len(usable_views(self.project)) < 2:
            files, _ = QFileDialog.getOpenFileNames(
                self, "Choose the drawings: two or three photos, or one sheet with all of them", "",
                "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)")
            if not files or not self.add_photo_set(files):
                return
        from .parts_ui import PartsWindow
        dlg = PartsWindow(self, self.project, Preview3D())
        dlg.changed.connect(self._mark_dirty)
        dlg.exec()

    def add_photo_set(self, files) -> bool:
        """Add photos (or one sheet) as front, side and top drawings, worked out from the pictures."""
        from .pipeline import views_from_photos
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            views, why = views_from_photos(list(files))
        except ValueError as ex:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Drawings to model", str(ex))
            return False
        QApplication.restoreOverrideCursor()
        if len(views) < 2:
            QMessageBox.information(self, "Drawings to model", "Only one drawing was found in that picture. Pick photos "
                                    "of at least two sides, or a sheet with the views apart from each other.")
            return False
        for v in views:
            v.step = self.current_step.id
        self.project.views += views
        self.project.base = views[0].id
        self._cur_view = views[0].id
        self._mark_dirty()
        self._refresh_tree()
        self.statusBar().showMessage(f"Found {', '.join(v.kind for v in views)}, told apart by {why}.", 12000)
        return True

    def open_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open project", "", "SketchCAD projects (*.json *.sketchcad)")
        if p:
            self.open_project(p)

    def open_project(self, path):
        try:
            if path.lower().endswith(".sketchcad"):     # one-file project (from the iPad version)
                from .bundle import open_bundle
                path = open_bundle(path)
            project = Project.load(path)
        except Exception as ex:
            QMessageBox.critical(self, "Open failed", str(ex))
            return
        self._show_project(project)
        self._add_recent(path)

    def _show_project(self, project: Project):
        self._origin_finish()
        self._frames = {}
        self._overlay = "base"
        self.project = project
        self.dirty = False
        self.shape = None
        self.relief_mesh = None
        self.stones, self._steps_built = [], []
        self._pmesh = None
        self.canvas.project = self.project
        self._step_status.clear()
        self._cur_view = self.project.views[0].id if self.project.views else None
        self._cur_step = self.project.steps[0].id
        self._reset_history()
        self._refresh_tree()
        self._update_title()

    def save(self):
        if not self.project.path:
            return self.save_as()
        self.project.save(self.project.path)
        self._add_recent(self.project.path)
        self.dirty = False
        self._update_title()
        self.statusBar().showMessage(f"Saved {self.project.path}", 4000)

    def save_as(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save project", "part.sketchcad.json", "SketchCAD project (*.json)")
        if p:
            self.project.path = p
            self.save()

    def save_one_file(self):
        """The project and its images in one .sketchcad file, for the iPad version or for sharing."""
        from .bundle import save_bundle
        base = os.path.splitext(self.project.path or "part")[0].replace(".sketchcad", "")
        p, _ = QFileDialog.getSaveFileName(self, "Save as one file", base + ".sketchcad",
                                           "One-file project (*.sketchcad)")
        if not p:
            return
        if not p.lower().endswith(".sketchcad"):
            p += ".sketchcad"
        try:
            missing = save_bundle(self.project, p)
        except OSError as ex:
            QMessageBox.critical(self, "Save failed", str(ex))
            return
        if missing:
            QMessageBox.warning(self, "Images missing", "Saved, but these images weren't found, so they're "
                                "not in the file:\n" + "\n".join(missing))
        self.statusBar().showMessage(f"Saved {p}: open it in the iPad version or on another computer.", 8000)

    def remove_view(self):
        v = self.current
        if v is None:
            return
        for c in self.project.children(v):
            c.parent, c.marker = None, None
        self.project.views.remove(v)
        if self.project.base == v.id:
            self.project.base = ""
            self._ensure_base()
        self._cur_view = None
        self._cur_step = self.project.step_of(v).id if v.step else self.project.steps[0].id
        self._mark_dirty()
        self._refresh_tree()

    # ---- selection and properties
    def select_view(self):
        v = self.current
        self._set_panel_enabled(v is not None)
        self.canvas.selected_dim = -1
        self.canvas.show_view(v)
        if v is None:
            return
        widgets = (self.f_name, self.f_kind, self.f_plane, self.f_use, self.f_flip_h, self.f_flip_v,
                   self.f_cleanup, self.f_colour, self.f_holes, self.f_thresh, self.f_gaps, self.f_mode, self.f_station, self.f_follow,
                   self.f_fit, self.f_smoothing, self.f_corner, self.f_step, self.f_snap, self.f_sym,
                   self.f_twist, self.f_taper, self.f_turns, self.f_rise, self.f_graph, self.f_puff,
                   self.f_width, self.f_rail_fit, self.f_puff_prof, self.f_puff_edge, self.f_puff_side, self.f_rev_angle)
        for wd in widgets:
            wd.blockSignals(True)
        self.f_step.clear()
        self.f_step.addItems([f"{i + 1}. {st.name}" for i, st in enumerate(self.project.steps)])
        self.f_step.setCurrentIndex(self.project.steps.index(self.project.step_of(v)))
        par = self.project.view_by_id(v.parent)
        self.f_link.setText(f"{par.name or par.kind} ({'detail circle' if v.kind == 'detail' else 'section line'})"
                            if par and v.marker else "—")
        self.f_name.setText(v.name)
        self.f_kind.setCurrentText(v.kind)
        self.f_plane.setCurrentText(v.section_plane)
        self.f_use.setChecked(v.use_in_model)
        self.f_flip_h.setChecked(v.flip_h)
        self.f_flip_v.setChecked(v.flip_v)
        self.f_holes.setChecked(v.holes)
        self.f_snap.setChecked(v.snap)
        self.f_sym.setCurrentText(v.symmetry if v.symmetry in SYMMETRY_MODES else "none")
        self.f_mode.setCurrentText(v.section_mode)
        self.f_station.setValue(v.station)
        self.f_follow.setChecked(v.follow_path)
        self.f_twist.setValue(v.twist)
        self.f_taper.setValue(v.taper)
        self.f_turns.setValue(v.turns)
        self.f_rise.setValue(v.rise)
        self.f_graph.clear()
        self.f_graph.addItem("—", "")
        for gv in self.project.views:
            if gv.kind == "path" and gv is not v:
                self.f_graph.addItem(gv.name or os.path.basename(gv.image_path), gv.id)
        self.f_graph.setCurrentIndex(max(0, self.f_graph.findData(v.height_graph)))
        self.f_width.clear()
        for i in range(self.f_graph.count()):
            self.f_width.addItem(self.f_graph.itemText(i), self.f_graph.itemData(i))
        self.f_width.setCurrentIndex(max(0, self.f_width.findData(v.width_rails)))
        self.f_rail_fit.setCurrentText(v.rail_fit if v.rail_fit in RAIL_FITS else "stretch")
        self.f_puff.setValue(v.puff)
        self.f_puff_prof.setCurrentText(v.puff_profile)
        self.f_puff_edge.setValue(v.puff_edge)
        self.f_puff_side.setCurrentText(v.puff_side)
        self.f_rev_angle.setValue(v.revolve_angle)
        self.f_fit.setCurrentText(v.fit if v.smooth else "lines")
        self.f_smoothing.setValue(v.smoothing)
        self.f_corner.setValue(int(v.corner_angle))
        self.f_cleanup.setCurrentText(v.cleanup if v.cleanup in cleanup.CLEANUP_MODES else "auto")
        self.f_colour.setChecked(v.drop_colour)
        self.f_reading.setText("")
        self._sync_touch()
        self.f_thresh.setValue(v.threshold)
        self.f_gaps.setValue(v.close_gaps)
        for wd in widgets:
            wd.blockSignals(False)
        self._sync_kind_ui()
        self._refresh_dims()
        self._refresh_reliefs()
        self.tabs.setCurrentWidget(self.canvas_page)
        self._update_origin_banner()
        self.outline_timer.start()

    def _sync_kind_ui(self):
        v = self.current
        if not v:
            return
        sec = v.kind == "section"
        path = v.kind == "path"
        self.f_plane.setEnabled(sec or path)
        self.f_mode.setEnabled(sec)
        sweep = sec and v.section_mode == "sweep"
        loft = sec and v.section_mode == "loft"
        self.f_station.setEnabled((loft or sweep) and not (v.parent and v.marker))
        self.f_station.setToolTip("Set by the section line on its main view" if v.parent and v.marker
                                  else "Typed station: % along the path from its start" if sweep
                                  else "Typed station: degrees around the axis, or mm along the normal")
        self.f_station.setSuffix(" %" if sweep else "°" if v.axis else " mm")
        self.f_station_label.setText("Path station" if sweep else "Loft station")
        for wdg in (self.f_twist, self.f_taper, self.f_twist_label, self.f_taper_label):
            wdg.setVisible(path)
        flat_view = v.kind in ("front", "side", "top") or (sec and v.effective_section_mode() == "extrude")
        show = {"turns": path, "rise": path, "graph": path, "width": path, "rail_fit": path,
                "puff": flat_view,
                "puff_prof": flat_view and v.puff > 0, "puff_edge": flat_view and v.puff > 0,
                "puff_side": flat_view and v.puff > 0, "rev_angle": sec and v.effective_section_mode() == "revolve"}
        for key, (lab, wdg) in self.kind_rows.items():
            lab.setVisible(show[key])
            wdg.setVisible(show[key])
        self.f_follow.setEnabled(loft and bool(v.axis))
        self.f_help.setText(KIND_HELP.get(v.kind, ""))

    def on_props(self, *_):
        v = self.current
        if not v:
            return
        v.name = self.f_name.text().strip()
        v.kind = self.f_kind.currentText()
        v.section_plane = self.f_plane.currentText()
        v.use_in_model = self.f_use.isChecked()
        v.flip_h = self.f_flip_h.isChecked()
        v.flip_v = self.f_flip_v.isChecked()
        v.holes = self.f_holes.isChecked()
        v.snap = self.f_snap.isChecked()
        v.symmetry = self.f_sym.currentText()
        v.smooth = True
        v.fit = self.f_fit.currentText()
        v.smoothing = self.f_smoothing.value()
        v.corner_angle = float(self.f_corner.value())
        v.section_mode = self.f_mode.currentText()
        v.station = self.f_station.value()
        v.follow_path = self.f_follow.isChecked()
        v.twist = self.f_twist.value()
        v.taper = self.f_taper.value()
        v.turns = self.f_turns.value()
        v.rise = self.f_rise.value()
        v.height_graph = self.f_graph.currentData() or ""
        v.width_rails = self.f_width.currentData() or ""
        v.rail_fit = self.f_rail_fit.currentText()
        v.puff = self.f_puff.value()
        v.puff_profile = self.f_puff_prof.currentText()
        v.puff_edge = self.f_puff_edge.value()
        v.puff_side = self.f_puff_side.currentText()
        v.revolve_angle = self.f_rev_angle.value()
        v.cleanup = self.f_cleanup.currentText()
        v.drop_colour = self.f_colour.isChecked()
        v.threshold = self.f_thresh.value()
        v.close_gaps = self.f_gaps.value()
        new_step = self.project.steps[self.f_step.currentIndex()] if self.f_step.currentIndex() >= 0 else None
        if new_step is not None and new_step is not self.project.step_of(v):
            v.step = new_step.id
            self._mark_dirty()
            self._refresh_tree()
            return
        it = self.tree.currentItem()
        if it:
            it.setText(0, self._view_text(v))
        self._sync_kind_ui()
        self._mark_dirty()
        self.outline_timer.start()

    def _set_and_refresh(self, **kw):
        v = self.current
        if not v:
            return
        for k, val in kw.items():
            setattr(v, k, val)
        self._mark_dirty()
        self.canvas.redraw_overlays()
        self.outline_timer.start()

    @staticmethod
    def _snap_points(ols) -> list[tuple[float, float, str]]:
        """Likely origins on a drawing: hole centres (largest first), then the outline's middle."""
        pts = []
        holes = sorted((h for o in ols for h in o.holes), key=lambda h: -float(np.ptp(h[:, 0]) * np.ptp(h[:, 1])))
        for i, h in enumerate(holes[:6]):
            pts.append((float(h[:, 0].min() + h[:, 0].max()) / 2, float(h[:, 1].min() + h[:, 1].max()) / 2,
                        "hole centre" if i == 0 else f"hole {i + 1} centre"))
        if ols:
            allp = np.concatenate([o.outer for o in ols])
            pts.append((float(allp[:, 0].min() + allp[:, 0].max()) / 2,
                        float(allp[:, 1].min() + allp[:, 1].max()) / 2, "outline middle"))
            if len(ols) > 1:
                for o in ols[:6]:
                    pts.append((float(o.outer[:, 0].min() + o.outer[:, 0].max()) / 2,
                                float(o.outer[:, 1].min() + o.outer[:, 1].max()) / 2, "shape middle"))
        return pts

    def refresh_outline(self):
        self._fits = None
        self._read_outline()
        self._refresh_assist()

    def _read_outline(self):
        v = self.current
        if v is not None and v.kind == "path":
            self._show_path(v)
            return
        geo = v is not None and v.kind in ("front", "side", "top", "section")
        if not geo or not self.show_outline.isChecked():
            self.canvas.set_outline(None)
            self.canvas.set_fit(None)
        if not geo:
            self.canvas.snap_points = []
            self._update_origin_banner()
            return
        try:
            from .geometry import view_mask, view_reading
            import cv2 as _cv2
            gray = _cv2.imread(v.image_path, _cv2.IMREAD_GRAYSCALE)
            mask, _ = view_mask(v, gray, self.project)
            self._show_reading(v, gray.shape, view_reading(v, self.project))
            ols = outlines(mask, self.project.settings.min_area_frac)
            n = len(ols)
            self.canvas.snap_points = self._snap_points(ols)
            if self.canvas.tool == "origin":
                self.canvas.redraw_overlays()
            self._update_origin_banner()
            fitted = []
            scale = self._approx_mm_per_px(v)
            mode = v.fit if v.smooth else "lines"
            for o in ols:
                for poly in [o.outer] + o.holes:
                    fitted.append(fit_outline(poly, mode, v.smoothing, v.corner_angle, scale=scale,
                                              snap=v.snap))
            self._fits = fitted
            if not self.show_outline.isChecked():
                return
            self.canvas.set_outline(mask)
            self.canvas.set_fit(fitted if self.show_fit.isChecked() else None)
            self.statusBar().showMessage(
                f"{v.name or v.kind}: {n} closed shape(s) found." if n else
                f"{v.name or v.kind}: no closed outline found. Try Clean up: strong, Draw line (B) over the break, or Crop.", 6000)
        except Exception as ex:
            self.canvas.set_outline(None)
            self.statusBar().showMessage(f"Outline failed: {ex}")

    def _show_reading(self, v: View, shape, reading):
        f = work_scale(shape)
        on = self.show_outline.isChecked()
        self.canvas.set_reading([b / f for b in reading.bridges] if on else [], (reading.stroke or 4.0) / f)
        text = reading.text()
        self.f_reading.setText(f"Read: {text}." if text else "")
        self.f_reading.setVisible(bool(text))
        self._sync_touch()

    def _show_path(self, v: View):
        """A path drawing: the traced centre line (green), its start (red dot) and direction."""
        from .curves import Segment
        from .sweep import SweepError, path_lines
        self.canvas.set_outline(None)
        self.canvas.snap_points = []
        self._update_origin_banner()
        if not self.show_outline.isChecked():
            self.canvas.set_fit(None)
            return
        try:
            gray = cv2.imread(v.image_path, cv2.IMREAD_GRAYSCALE)
            reading = cleanup.Reading()
            pts, closed, rails = path_lines(v, gray, reading)
            self._show_reading(v, gray.shape, reading)
        except SweepError as ex:
            self.canvas.set_fit(None)
            self.statusBar().showMessage(f"{v.name or 'Path'}: {ex}", 8000)
            return
        if closed:
            # same start and direction as the sweep: 12 o'clock, clockwise on screen
            x, y = pts[:, 0], pts[:, 1]
            if float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) < 0:   # y down: > 0 = clockwise
                pts = pts[::-1]
            c = pts.mean(0)
            i = int(np.argmin(np.abs(np.arctan2(pts[:, 0] - c[0], c[1] - pts[:, 1]))))
            pts = np.vstack([np.roll(pts, -i, 0)])
        elif pts[0, 0] > pts[-1, 0]:
            pts = pts[::-1]
        step = max(1, len(pts) // 600)
        seg = Segment("spline", np.vstack([pts[::step], pts[-1:]] if not closed else [pts[::step], pts[:1]]))
        fits = [[seg]]
        for r in rails or []:
            st = max(1, len(r) // 600)
            fits.append([Segment("spline", np.vstack([r[::st], r[:1]] if closed else [r[::st], r[-1:]]))])
        self.canvas.set_fit(fits)
        self.statusBar().showMessage(
            f"{v.name or 'Path'}: {'closed' if closed else 'open'} path traced"
            f"{' between two rails (the profile is fitted between them)' if rails else ''}. The red dot is its start "
            "(station 0 %); stations run " + ("clockwise." if closed else "from there to the other end."), 6000)

    def _approx_mm_per_px(self, v: View) -> float:
        if v.px_scale() > 0 and not v.dimensions:
            return v.px_scale()
        fr = self._frames.get(v.id)
        if fr is not None and not fr.provisional and not v.dimensions:
            return sum(fr.mm_per_px()) / 2
        hints = [d.value / d.pixel_length() for d in v.dimensions if d.pixel_length() > 0]
        if not hints:
            hints = [d.value / d.pixel_length() for w in self.project.views for d in w.dimensions
                     if d.pixel_length() > 0]
        return float(np.median(hints)) if hints else 0.05

    def check_drawings(self):
        from .advisor import check
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            issues = check(self.project)
        finally:
            QApplication.restoreOverrideCursor()
        self.preview.show_issues(issues)
        self.tabs.setCurrentWidget(self.preview)
        n_err = sum(i.level == "error" for i in issues)
        n_warn = sum(i.level == "warning" for i in issues)
        self.statusBar().showMessage(f"Drawing check: {n_err} problem(s), {n_warn} warning(s).")

    def model_settings(self):
        dlg = SettingsDialog(self, self.project.settings)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply(self.project.settings)
            self._mark_dirty()
            self.outline_timer.start()

    # ---- canvas tool results
    def on_drawn(self, tool: str, data):
        v = self.current
        if not v:
            return
        if tool == "dimension":
            self.on_dimension_added(data)
        elif tool == "angle":
            vx, vy, x2, y2, x3, y3 = data
            self.on_dimension_added(Dimension(vx, vy, x2, y2, 0.0, "ang", "", x3, y3))
        elif tool == "crop":
            self._set_and_refresh(crop=data)
        elif tool == "origin":
            self._set_and_refresh(origin=[float(data[0]), float(data[1])])
            it = self.tree.currentItem()
            if it:
                it.setText(0, self._view_text(v))
            self.statusBar().showMessage(f"Origin set on {v.name or v.kind}: its outline is placed relative to it.", 5000)
            if v.id in self._origin_queue:
                self._origin_queue.remove(v.id)
                self._refresh_assist()
                QTimer.singleShot(250, self._origin_advance)    # a moment to see where it landed
        elif tool == "touch":
            self._add_touch(v, data)
        elif tool == "scale":
            self._ask_scale(data)
        elif tool == "lineup":
            self._drag_lineup(data)
        elif tool == "lineup_scale":
            self._scale_lineup(data)
        elif tool == "axis":
            if v.kind != "section":
                QMessageBox.information(self, "Revolve axis",
                                        "A revolve axis only applies to section views. Set Kind to 'section' first.")
                return
            self._set_and_refresh(axis=data)
        elif tool == "detail_boundary":
            if v.kind != "detail":
                QMessageBox.information(self, "Detail boundary", "Use this on the detail drawing itself "
                                        "(Kind = detail). On the main view, use Detail circle.")
                return
            self._set_and_refresh(boundary=data)
        elif tool in ("section_line", "detail_circle"):
            self._link_child(v, tool, data)
        elif tool == "relief":
            self._show_relief()
            self._mark_dirty()
        elif tool == "edited":          # a marker's point was dragged
            self._mark_dirty()
            self._refresh_dims()
            it = self.tree.currentItem()
            if it:
                it.setText(0, self._view_text(v))
            self.outline_timer.start()

    def _add_touch(self, v: View, stroke):
        if stroke[0] == "flip":          # a second click near the first takes it back
            x, y = stroke[2]
            tol = self.canvas.screen_px(12)
            near = [t for t in v.touch if t[0] == "flip" and np.hypot(t[2][0] - x, t[2][1] - y) < tol]
            if near:
                self._set_and_refresh(touch=[t for t in v.touch if t not in near])
                return
        self._set_and_refresh(touch=v.touch + [stroke])
        self._sync_touch()

    def _sync_touch(self):
        v = self.current
        n = len(v.touch) if v else 0
        self.b_clear_touch.setEnabled(n > 0)
        self.b_clear_touch.setText(f"Clear touch-ups ({n})" if n else "Clear touch-ups")

    def straighten_photo(self):
        """Flatten a photo taken at an angle, from the corners of the paper."""
        v = self.current
        if not v:
            return
        img = cv2.imread(v.image_path, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.warning(self, "Straighten photo", f"Can't read {v.image_path}")
            return
        from .straighten_ui import StraightenDialog
        dlg = StraightenDialog(self, load_pixmap(v.image_path), cleanup.find_sheet(img))
        if dlg.exec() == QDialog.Accepted:
            self.apply_straighten(v, img, dlg.corners(), dlg.ratio())

    def apply_straighten(self, v: View, img: np.ndarray, corners: np.ndarray, ratio: float = 0.0):
        flat, M = cleanup.straighten(img, corners, ratio)
        stem = os.path.splitext(v.image_path)[0]
        out, n = f"{stem}_straight.png", 2
        while os.path.exists(out):
            out, n = f"{stem}_straight{n}.png", n + 1
        try:
            ok = cv2.imwrite(out, flat)
        except cv2.error:
            ok = False
        if not ok:
            QMessageBox.warning(self, "Straighten photo", f"Can't write {out}")
            return
        cleanup.move_marks(v, M, self.project.children(v))
        v.image_path = out
        self._mark_dirty()
        self._refresh_tree()
        self.select_view()
        self.statusBar().showMessage(f"Straightened: saved as {os.path.basename(out)}. The original photo is untouched "
                                     "(Undo goes back to it).", 8000)

    def _link_child(self, parent: View, tool: str, marker):
        want = "section" if tool == "section_line" else "detail"
        cands = [c for c in self.project.views if c.kind == want and c is not parent]
        labels = [f"{c.name or os.path.basename(c.image_path)}"
                  + (" (already linked: will move here)" if c.parent else "") for c in cands]
        labels.append(f"Add a new {want} image…")
        choice, ok = QInputDialog.getItem(self, f"Link {want}", f"Which {want} drawing does this belong to?",
                                          labels, 0, False)
        if not ok:
            return
        if choice == labels[-1]:
            f, _ = QFileDialog.getOpenFileName(self, f"{want.title()} drawing", "",
                                               "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)")
            if not f:
                return
            child = View(f, want, os.path.splitext(os.path.basename(f))[0], step=parent.step)
            if want == "section":
                child.section_mode = "sweep" if parent.kind == "path" else "loft"
                pk = parent.section_plane if parent.kind == "path" else parent.kind
                child.section_plane = "side" if pk == "front" else "front"
            self.project.views.append(child)
        else:
            child = cands[labels.index(choice)]
        child.parent, child.marker = parent.id, marker
        if want == "section" and parent.kind == "path":
            child.section_mode = "sweep"
        elif want == "section" and child.section_mode in ("auto", "sweep"):
            child.section_mode = "loft"
        self._mark_dirty()
        self._refresh_tree()
        self.canvas.redraw_overlays()
        hint = ("The section line sets where along the path this profile sits. Mark the profile's origin "
                "at the point that should ride on the path." if want == "section" and parent.kind == "path" else
                "Now open the section and draw its revolve axis if it goes around the ring."
                if want == "section" and not child.axis else
                "Now open the detail and draw its Detail boundary circle around the same area."
                if want == "detail" and not child.boundary else "")
        self.statusBar().showMessage(f"Linked {child.name or want} to {parent.name or parent.kind}. {hint}", 8000)

    def on_dimension_added(self, d: Dimension):
        """A new dimension: its size is typed right on the drawing (… opens the full dialog)."""
        v = self.current
        if not v:
            return
        c = self.canvas

        def keep():
            if v not in self.project.views:
                return
            v.dimensions.append(d)
            self._mark_dirty()
            self._refresh_dims()
            c.redraw_overlays()
            self.outline_timer.start()

        def typed(value, kind, label):
            d.value, d.orient, d.label = value, kind, label or d.label
            keep()

        def dialog():
            d.value = c.measure(d) or 0.0
            dlg = DimensionDialog(self, d)
            if dlg.exec() == QDialog.Accepted:
                dlg.apply(d)
                keep()

        kinds = {"h": "↔ width", "v": "↕ height", "a": "⤢ along"}
        if d.orient not in kinds:
            kinds = {d.orient: DIM_NAMES[d.orient]}
        elif d.y1 == d.y2 or d.x1 == d.x2:      # level or upright: along is the same thing
            kinds = {d.orient: kinds[d.orient]}
        c.type_size(QPointF((d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2), kinds, d.orient, c.measure(d),
                    typed_ring_size, typed, dialog)
        c.pending_dim = d
        c.redraw_overlays()

    def _ask_scale(self, line):
        v = self.current
        x1, y1, x2, y2 = line
        d = Dimension(x1, y1, x2, y2, 0.0, "a", "scale")

        def typed(value, _kind, _label):
            if v not in self.project.views:
                return
            v.scale_line, v.scale = [float(x) for x in line] + [float(value)], 0.0
            self._mark_dirty()
            self.canvas.redraw_overlays()
            self.outline_timer.start()
            what = "the other drawings follow it" if v is self.project.base_view() else "this drawing only"
            self.statusBar().showMessage(f"Scale set: {v.px_scale():.4g} mm per pixel ({what}).", 6000)
            if self._setup_scale:
                self._end_setup_scale()

        self.canvas.type_size(QPointF((x1 + x2) / 2, (y1 + y2) / 2), None, "a", self.canvas.measure(d),
                              typed_ring_size, typed)
        self.canvas.pending_dim = d
        self.canvas.redraw_overlays()

    def _refresh_dims(self):
        v = self.current
        self.dim_table.blockSignals(True)
        self.dim_table.setRowCount(0)
        if v:
            names = DIM_NAMES
            for d in v.dimensions:
                r = self.dim_table.rowCount()
                self.dim_table.insertRow(r)
                for c, txt in enumerate((d.label, d.text().split("  ")[0], names.get(d.orient, d.orient))):
                    it = QTableWidgetItem(txt)
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    self.dim_table.setItem(r, c, it)
        self.dim_table.blockSignals(False)

    def on_dim_selected(self):
        self.canvas.selected_dim = self.dim_table.currentRow()
        self.canvas.redraw_overlays()

    def edit_dimension(self, row, _col=0):
        v = self.current
        if not v or not (0 <= row < len(v.dimensions)):
            return
        d = v.dimensions[row]
        dlg = DimensionDialog(self, d)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply(d)
            self._mark_dirty()
            self._refresh_dims()
            self.canvas.redraw_overlays()
            self.outline_timer.start()

    def delete_dimension(self):
        v = self.current
        r = self.dim_table.currentRow()
        if v and 0 <= r < len(v.dimensions):
            del v.dimensions[r]
            self.canvas.selected_dim = -1
            self._mark_dirty()
            self._refresh_dims()
            self.canvas.redraw_overlays()
            self.outline_timer.start()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.dim_table.hasFocus():
            self.delete_dimension()
            return
        super().keyPressEvent(e)

    # ---- build / export
    def build_to_here(self):
        self.build_model(upto=self.current_step.id)

    def build_model(self, upto: str | None = None):
        if self._thread is not None:
            return
        self.build_action.setEnabled(False)
        self.statusBar().showMessage("Building the 3D model… (this can take a few seconds)")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self._thread = QThread(self)
        self._worker = BuildWorker(self.project, upto if isinstance(upto, str) else None)
        # a bound method of the window, not a lambda: a lambda runs in the worker's thread, and
        # touching the status bar from there crashes Qt (a timer started in the wrong thread)
        self._worker.progress.connect(self._on_build_progress)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.done.connect(self._on_built)
        self._thread.start()

    @Slot(str)
    def _on_build_progress(self, text: str):
        self.statusBar().showMessage(f"Building… {text}")

    def _on_built(self, shape, issues, steps, relief_mesh=None, stones=()):
        QApplication.restoreOverrideCursor()
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self.build_action.setEnabled(True)
        self.preview.show_issues(issues)
        self._build_issues = list(issues)
        self._pmesh = None
        self._step_status = {r.step_id: ("✓ reused" if r.cached else "✓ built") for r in steps}
        self._refresh_tree()
        if shape is None:
            self.statusBar().showMessage("Build stopped: see the problems listed under the 3D view.")
            self.tabs.setCurrentWidget(self.preview)
            errs = "\n\n".join(i.message for i in issues if i.level == "error")
            QMessageBox.warning(self, "Couldn't build the model", errs or "Unknown error")
            return
        from .geometry import bbox, mesh, preview_tolerance, volume
        self.shape = shape
        self.relief_mesh = relief_mesh
        self.stones = list(stones)
        self._steps_built = steps
        if relief_mesh is not None:
            from .relief import mesh_volume
            verts, faces = relief_mesh
            x, y, z = np.ptp(verts, axis=0)
            vol = mesh_volume(verts, faces)
        else:
            x, y, z = bbox(shape)
            vol = volume(shape)
        text = f"Model: {x:.2f} × {y:.2f} × {z:.2f} mm (X width × Y depth × Z height), volume {vol:.1f} mm³"
        if relief_mesh is not None:
            text += "  ·  with depth maps"
        if steps:
            reused = sum(r.cached for r in steps)
            text += f"  ·  {len(steps)} step(s), {reused} reused unchanged"
        if relief_mesh is None:
            verts, faces = mesh(shape, *preview_tolerance(shape))
        if self.stones:
            from .stones import summary
            text += f"\nStones: {summary(self.stones)}"
        self.preview.show_mesh(verts, faces, text, vol, self.stones)
        self.tabs.setCurrentWidget(self.preview)
        self.statusBar().showMessage(text.replace("\n", "  ·  "))

    def _need_model(self, what: str) -> bool:
        if self.shape is None:
            QMessageBox.information(self, what, "Build the model first (Build 3D model).")
            return False
        return True

    def _print_mesh(self):
        """The clean print mesh of the current build (made once per build)."""
        if self._pmesh is None:
            from .printprep import print_mesh
            from .geometry import mesh_tolerance
            self._pmesh = print_mesh(self.shape, self.relief_mesh,
                                     mesh_tolerance(self.shape, self.project.settings.stl_tolerance))
        return self._pmesh

    def _part_name(self) -> str:
        return os.path.basename(os.path.splitext(self.project.path or "part")[0].replace(".sketchcad", ""))

    def export(self, fmt: str | None):
        if not self._need_model("Export"):
            return
        base = os.path.splitext(self.project.path or "part")[0].replace(".sketchcad", "")
        filters = {"3mf": "3MF print file (*.3mf)", "stl": "STL mesh (*.stl)", "step": "STEP solid (*.step *.stp)"}
        order = [fmt] + [k for k in filters if k != fmt] if fmt else ["3mf", "stl", "step"]
        p, chosen = QFileDialog.getSaveFileName(self, "Export", f"{base}.{order[0]}",
                                                ";;".join(filters[k] for k in order))
        if not p:
            return
        if not p.lower().endswith((".3mf", ".stl", ".step", ".stp")):
            p += "." + next(k for k in filters if filters[k] == chosen)
        from .geometry import export
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if p.lower().endswith((".step", ".stp")):
                export(self.shape, p)
                msg = f"Exported {p}"
                if self.relief_mesh is not None:
                    msg += " (STEP can't hold the depth-map relief: it is the model without it; use 3MF or STL)"
            else:
                pe = self._write_print_file(p)
                msg = f"Exported {p}: {self._print_summary(pe)}"
            self.statusBar().showMessage(msg, 15000)
        except Exception as ex:
            QMessageBox.critical(self, "Export failed", str(ex))
        finally:
            QApplication.restoreOverrideCursor()

    def _save_as(self, title: str, ext: str, filters: str) -> str:
        base = os.path.splitext(self.project.path or "part")[0].replace(".sketchcad", "")
        p, chosen = QFileDialog.getSaveFileName(self, title, f"{base}{ext}", filters)
        exts = [f.split("*")[1].split(")")[0].split()[0] for f in filters.split(";;")]
        if p and not p.lower().endswith(tuple(exts)):
            p += exts[max(0, filters.split(";;").index(chosen) if chosen in filters.split(";;") else 0)]
        return p

    def _busy(self, what: str, fn):
        """Run fn with a wait cursor; its result, or None after showing what went wrong."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.statusBar().showMessage(f"{what}…")
        QApplication.processEvents()
        try:
            return fn()
        except Exception as ex:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, what, f"{what} failed: {ex}")
            QApplication.setOverrideCursor(Qt.WaitCursor)
            return None
        finally:
            QApplication.restoreOverrideCursor()

    def match_check(self):
        if not self._need_model("Compare model with drawings"):
            return
        from .matchcheck import match_views
        from .output_ui import MatchDialog
        ms = self._busy("Comparing with the drawings", lambda: match_views(self.project, self._steps_built))
        if ms is None:
            return
        if not ms:
            QMessageBox.information(self, "Compare model with drawings", "There is no front, side or top drawing to compare with.")
            return
        off = sum(not m.ok for m in ms)
        self.statusBar().showMessage(f"{len(ms)} drawing(s) compared, {off} differ." if off else
                                     f"All {len(ms)} drawing(s) match the model.", 15000)
        MatchDialog(self, ms).exec()

    def _metal_notes(self) -> list[str]:
        from .geometry import volume
        from .lighting import weight_grams
        from .relief import mesh_volume
        vol = mesh_volume(*self.relief_mesh) if self.relief_mesh is not None else volume(self.shape)
        metal = self.preview.lighting.metal
        out = [f"{metal}, about {weight_grams(vol, metal):.2f} g"]
        if self.stones:
            from .stones import summary
            out.append(f"Stones: {summary(self.stones)}")
        return out

    def export_sheet(self):
        if not self._need_model("Drawing sheet"):
            return
        from .sheet import PAPERS, export_sheet
        paper, ok = QInputDialog.getItem(self, "Drawing sheet", "Paper", list(PAPERS), 0, False)
        if not ok:
            return
        p = self._save_as("Drawing sheet", ".pdf", "PDF to scale (*.pdf);;SVG to scale (*.svg);;DXF, 1:1 (*.dxf)")
        if not p:
            return
        notes = self._metal_notes() + (["Depth maps are not drawn"] if self.relief_mesh is not None else [])
        k = self._busy("Drawing sheet", lambda: export_sheet(self.shape, p, self._part_name(), paper, notes))
        if k is not None:
            self.statusBar().showMessage(f"Saved {p} at scale {f'{k:g}:1' if k >= 1 else f'1:{1 / k:g}'}", 15000)

    def share_view(self):
        if not self._need_model("Share 3D view"):
            return
        from .share import FORMATS, export_view
        p = self._save_as("Share 3D view", ".html", ";;".join(FORMATS.values()))
        if not p:
            return
        from .geometry import mesh, preview_tolerance

        def go():
            v, f = self.relief_mesh if self.relief_mesh is not None else mesh(self.shape, *preview_tolerance(self.shape))
            size = " × ".join(f"{x:.1f}" for x in np.ptp(v, axis=0))
            export_view(p, v, f, self.stones, self._part_name(), f"{size} mm", self.preview.lighting.metal)
            return True
        if self._busy("Share 3D view", go):
            self.statusBar().showMessage(f"Saved {p} ({os.path.getsize(p) / 1e6:.1f} MB)", 15000)

    def export_step_relief(self):
        if not self._need_model("Export STEP"):
            return
        if self.relief_mesh is None:
            QMessageBox.information(self, "Export STEP with depth maps", "This model has no depth maps. Use Export STEP: "
                                    "it keeps the smooth surfaces.")
            return
        p = self._save_as("Export STEP with depth maps", ".step", "STEP solid (*.step)")
        if not p:
            return
        from .relief import write_step_mesh
        out = self._busy("Writing STEP", lambda: write_step_mesh(p, *self.relief_mesh))
        if out:
            self.statusBar().showMessage(f"Exported {p}: {out[0]:,} flat facets, within {out[1]:.3f} mm of the model.", 15000)

    def _write_print_file(self, path: str):
        from .printprep import export_print
        return export_print(self.shape, self.relief_mesh, path, self.project.print,
                            self.project.settings.stl_tolerance, self._part_name(), pm=self._print_mesh())

    @staticmethod
    def _print_summary(pe) -> str:
        t = (f"{pe.size[0]:.2f} × {pe.size[1]:.2f} × {pe.size[2]:.2f} mm on the plate, {pe.orient}, "
             f"{pe.triangles:,} triangles")
        if pe.pieces > 1:
            t += f", cut into {pe.pieces} objects to fit the printer (pegs included)"
        if pe.scale != 1:
            t += f", scaled up {100 * (pe.scale - 1):.2f} % for shrinkage"
        return t

    def print_settings(self):
        from .print_ui import PrintDialog
        dlg = PrintDialog(self, self.project.print)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply(self.project.print)
            self._mark_dirty()

    def print_check(self, quiet: bool = False):
        """Closed mesh, loose pieces and walls thinner than the minimum; thin areas turn red."""
        if not self._need_model("Print check"):
            return None
        from .advisor import Issue
        from .printprep import thin_walls
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.statusBar().showMessage("Print check: looking for thin walls…")
        QApplication.processEvents()
        try:
            pm = self._print_mesh()
            rep = thin_walls(pm, self.project.print.min_wall)
        except Exception as ex:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Print check", f"The print check failed: {ex}")
            return None
        QApplication.restoreOverrideCursor()
        issues = []
        issues.append(Issue("info" if pm.closed else "warning", "Print",
                            "The mesh is closed and solid: it will slice without repairs." if pm.closed else
                            "The mesh isn't a closed solid; most slicers repair it, but check the result."))
        for n in pm.notes:
            issues.append(Issue("warning", "Print", n))
        if pm.removed:
            issues.append(Issue("info", "Print", f"{pm.removed} empty sliver(s) where surfaces just touch "
                                                 "are left out of the print file."))
        issues.append(Issue("warning" if rep.areas else "info", "Print", rep.summary()))
        self.preview.show_issues(issues + self._build_issues)
        self.preview.set_highlight(rep if rep.areas else None)
        self.tabs.setCurrentWidget(self.preview)
        msg = rep.summary().split(". They")[0]
        self.statusBar().showMessage(f"Print check: {msg}", 15000)
        return rep

    def send_to_slicer(self):
        if not self._need_model("Send to slicer"):
            return
        from .print_ui import PrintDialog, detected_slicers, saved_slicer
        from .printprep import launch
        sl = saved_slicer()
        if sl is None:
            found = detected_slicers()
            if len(found) == 1:
                sl = found[0]
            else:
                QMessageBox.information(self, "Send to slicer",
                                        "Pick the slicer to use (it's remembered), then send again."
                                        if found else "No slicer was found on this computer. Choose its "
                                        "program file with 'Other program…' (an AppImage works too).")
                dlg = PrintDialog(self, self.project.print)
                if dlg.exec() != QDialog.Accepted:
                    return
                dlg.apply(self.project.print)
                self._mark_dirty()
                sl = saved_slicer()
                if sl is None:
                    return
        fmt = self.project.print.format if self.project.print.format in ("3mf", "stl") else "3mf"
        folder = os.path.dirname(os.path.abspath(self.project.path)) if self.project.path else tempfile.gettempdir()
        path = os.path.join(folder, f"{self._part_name()}-print.{fmt}")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            pe = self._write_print_file(path)
        except Exception as ex:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Send to slicer", f"Couldn't write the print file: {ex}")
            return
        QApplication.restoreOverrideCursor()
        rep = self.print_check()
        try:
            launch(sl[1], path)
        except OSError as ex:
            QMessageBox.critical(self, "Send to slicer", f"Couldn't start {sl[0]}: {ex}\n\nThe file is at {path}")
            return
        warn = f"  ·  {rep.areas} thin area(s) shown in red" if rep and rep.areas else ""
        self.statusBar().showMessage(f"Sent to {sl[0]}: {path}  ·  {self._print_summary(pe)}{warn}", 20000)

    def open_in_viewer(self):
        if not self._need_model("Open in viewer"):
            return
        p = os.path.join(tempfile.gettempdir(), f"sketchcad_preview.{self.project.print.format}")
        self._write_print_file(p)
        subprocess.Popen(["xdg-open", p])

    # ---- panel layout
    def _sync_panel_actions(self):
        sizes = self.split.sizes()
        for i, a in ((0, getattr(self, "left_action", None)), (2, getattr(self, "right_action", None))):
            if sizes[i] > 0:
                self._panel_size[i] = sizes[i]
            if a is not None:
                a.blockSignals(True)
                a.setChecked(sizes[i] > 0)
                a.blockSignals(False)

    def show_panel(self, i: int, on: bool):
        sizes = self.split.sizes()
        if on == (sizes[i] > 0):
            return
        if not on:
            self._panel_size[i] = sizes[i]
        want = self._panel_size.get(i, 300) if on else 0
        sizes[1] += sizes[i] - want
        sizes[i] = want
        self.split.setSizes(sizes)
        self._sync_panel_actions()

    def toggle_focus(self):
        sizes = self.split.sizes()
        hide = sizes[0] > 0 or sizes[2] > 0
        self.show_panel(0, not hide)
        self.show_panel(2, not hide)
        self.statusBar().showMessage("Focus mode: F11 (or double-click the tab) brings the panels back."
                                     if hide else "Panels back.", 4000)

    def _fold_all(self, on: bool):
        for b in self.findChildren(CollapsibleBox):
            b.set_open(on)

    def reset_layout(self):
        self._panel_size = {0: 250, 2: self._side_w}
        total = sum(self.split.sizes())
        self.split.setSizes([250, max(total - 250 - self._side_w, 300), self._side_w])
        self._fold_all(True)
        self.preview.light_btn.setChecked(True)
        self.preview.v_split.setSizes([760, 110])
        self._sync_panel_actions()

    def _save_layout(self):
        st = _qsettings()
        st.setValue("ui/main_split", self.split.saveState())
        st.setValue("preview/split_h", self.preview.mid_split.saveState())
        st.setValue("preview/split_v", self.preview.v_split.saveState())

    def _ok_to_leave(self) -> bool:
        """Offer to save unsaved work; False = stay."""
        if self.dirty and self.project.views:
            r = QMessageBox.question(self, "Unsaved changes", "Save the project first?",
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel:
                return False
            if r == QMessageBox.Save:
                self.save()
                return not self.dirty           # still unsaved: the file dialog was cancelled
        return True

    def closeEvent(self, e):
        self._save_layout()
        if self._ok_to_leave():
            e.accept()
        else:
            e.ignore()


# SketchCAD's own rules on top of the PETREL base stylesheet
EXTRA_QSS = f"""
QToolBar QToolButton#primary {{ background: {P.C['red']}; color: {P.C['bone_hi']}; border: 1px solid {P.C['red_lo']};
    border-bottom: 2px solid {P.C['red_lo']}; font-weight: 600; padding: 4px 12px; }}
QToolBar QToolButton#primary:hover {{ background: {P.C['red_hi']}; }}
QToolBar QToolButton#primary:disabled {{ background: {P.C['raised']}; color: {P.C['dim']}; }}
QTreeWidget {{ font-size: 9pt; }}
QSplitter::handle {{ background: {P.C['room']}; border-left: 1px dotted {P.C['rule']}; }}
QSplitter::handle:vertical {{ border-left: none; border-top: 1px dotted {P.C['rule']}; }}
QSplitter::handle:hover {{ background: {P.C['amber']}; }}
"""


def _icon_glyph(p, r):
    """The app icon's glyph: a ring (front view) over a drafting baseline, in bone and amber."""
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor(P.C["bone"]), r.width() * 0.11))
    d = r.width() * 0.62
    p.drawEllipse(QPointF(r.center().x(), r.center().y() + r.height() * 0.05), d / 2, d / 2)
    p.setPen(QPen(QColor(P.C["amber"]), r.width() * 0.04))
    y = r.bottom() - r.height() * 0.02
    p.drawLine(QPointF(r.left() + r.width() * 0.1, y), QPointF(r.right() - r.width() * 0.1, y))


def run(project_path: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("SketchCAD")
    P.apply(app, EXTRA_QSS)
    app.setWindowIcon(QIcon(P.app_icon(_icon_glyph)))
    w = MainWindow(project_path)
    w.show()
    code = app.exec()
    dispose(app, w)
    return code


def dispose(app, w) -> None:
    """Take the window apart while OpenGL is still there; left to the interpreter's shutdown, the
    software OpenGL on Windows can crash on the way out."""
    if w._thread is not None:                    # still building: its thread needs the window
        return
    from PySide6.QtCore import QEvent
    w.deleteLater()
    app.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
