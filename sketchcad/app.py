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
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QAction, QActionGroup, QBrush, QColor, QFont, QIcon, QImage, QKeySequence,
                           QPainterPath, QPen, QPixmap, QTransform)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsItem,
                               QGraphicsPixmapItem,
                               QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem,
                               QGraphicsView, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QScrollArea,
                               QTabWidget, QToolBar, QVBoxLayout, QWidget)

from .model import (BLEND_MODES, FIT_MODES, SECTION_MODES, SECTION_PLANES, VIEW_KINDS, Dimension,
                    Project, Settings, View)
from .curves import fit_outline
from .silhouette import outlines

DIM_COLOR = QColor(220, 40, 40)
AXIS_COLOR = QColor(30, 120, 220)
CROP_COLOR = QColor(20, 160, 90)
OUTLINE_COLOR = QColor(255, 140, 0)

KIND_HELP = {
    "front": "Front view: image right = X (width), image up = Z (height).",
    "side": "Right side view: image right = Y (depth), image up = Z (height).",
    "top": "Top view: image right = X (width), image up = Y (depth, away from you).",
    "section": "Section: 'revolve' spins the profile around the axis you draw; 'loft' makes it one "
               "station of a blend between several sections (around the axis: station = angle, "
               "clockwise from 12 o'clock in the front view; no axis: station = mm along the "
               "plane's normal); 'extrude' pushes it straight through.",
    "detail": "Detail view: kept with the project for reference, not used for geometry yet.",
    "reference": "Reference image: not used for geometry.",
}


def np_to_qimage(gray: np.ndarray) -> QImage:
    h, w = gray.shape
    return QImage(gray.data, w, h, w, QImage.Format_Grayscale8).copy()


# ----------------------------------------------------------------------------- dialogs
UK_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def ring_size_to_diameter(system: int, text: str) -> float | None:
    """Inner diameter (mm) from a ring size. 0 = US/Canada, 1 = UK/Australia, 2 = EU/ISO."""
    t = text.strip().upper().replace("½", ".5").replace(" ", "")
    try:
        if system == 0:                       # US: 0 -> 11.63 mm, +0.8128 mm per size
            return round(11.63 + 0.8128 * float(t), 2)
        if system == 2:                       # ISO 8653: size = inner circumference in mm
            return round(float(t) / np.pi, 2)
        half = t.endswith(".5")
        letter = t.rstrip(".5")[:1]
        if letter not in UK_LETTERS:
            return None
        us = (UK_LETTERS.index(letter) - UK_LETTERS.index("A")) / 2 + 0.5 + (0.25 if half else 0)
        return round(11.63 + 0.8128 * us, 2)
    except ValueError:
        return None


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
        self.fillet.setRange(0, 50)
        self.fillet.setDecimals(2)
        self.fillet.setSuffix(" mm")
        self.fillet.setValue(st.fillet)
        self.fillet.setToolTip("Round every edge of the finished model (0 = off)")
        self.tol = QDoubleSpinBox()
        self.tol.setRange(0.001, 1)
        self.tol.setDecimals(3)
        self.tol.setSingleStep(0.005)
        self.tol.setSuffix(" mm")
        self.tol.setValue(st.stl_tolerance)
        self.tol.setToolTip("Largest gap between the STL triangles and the true surface")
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
class DimensionDialog(QDialog):
    def __init__(self, parent, dim: Dimension):
        super().__init__(parent)
        self.setWindowTitle("Dimension")
        f = QFormLayout(self)
        self.value = QDoubleSpinBox()
        self.value.setRange(0.001, 100000)
        self.value.setDecimals(3)
        self.value.setSuffix(" mm")
        self.value.setValue(dim.value or 1.0)
        self.orient = QComboBox()
        self.orient.addItems(["h  (horizontal distance)", "v  (vertical distance)", "a  (aligned, along the line)"])
        self.orient.setCurrentIndex("hva".index(dim.orient))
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
        dim.orient = "hva"[self.orient.currentIndex()]
        dim.label = self.label.text().strip()


# ----------------------------------------------------------------------------- canvas
class Canvas(QGraphicsView):
    """Shows one view's image with its overlays and handles the drawing tools."""
    dimension_added = Signal(object)
    crop_set = Signal(object)
    axis_set = Signal(object)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(self.renderHints())
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(60, 60, 64))
        self.tool = "pan"
        self.view: View | None = None
        self.image_item: QGraphicsPixmapItem | None = None
        self.outline_item: QGraphicsPixmapItem | None = None
        self.fit_items = []
        self.overlay_items = []
        self._drag_start: QPointF | None = None
        self._rubber = None
        self.selected_dim = -1
        self.set_tool("pan")

    # tools
    def set_tool(self, tool: str):
        self.tool = tool
        self.setDragMode(QGraphicsView.ScrollHandDrag if tool == "pan" else QGraphicsView.NoDrag)
        self.viewport().setCursor(Qt.OpenHandCursor if tool == "pan" else Qt.CrossCursor)

    def show_view(self, view: View | None):
        sc = self.scene()
        sc.clear()
        self.overlay_items = []
        self.fit_items = []
        self.image_item = self.outline_item = None
        self.view = view
        if view is None:
            return
        pm = QPixmap(view.image_path)
        if pm.isNull():
            sc.addText(f"Can't read {view.image_path}")
            return
        self.image_item = sc.addPixmap(pm)
        self.image_item.setZValue(0)
        sc.setSceneRect(QRectF(pm.rect()).adjusted(-200, -200, 200, 200))
        self.redraw_overlays()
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
        for i, d in enumerate(v.dimensions):
            col = QColor(255, 200, 0) if i == self.selected_dim else DIM_COLOR
            self.overlay_items += self._draw_dim(d, col, lw)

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
        else:
            box.setTransform(QTransform.fromTranslate(6, -br.height() / 2))
        box.setZValue(5)
        self.scene().addItem(box)
        return box

    def _draw_dim(self, d: Dimension, col, lw):
        sc = self.scene()
        pen = QPen(col, lw)
        items = []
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
        txt = f"{d.value:g}" + (f"  {d.label}" if d.label else "")
        mid = (a + b) / 2
        horizontal = abs(vx) >= abs(vy)
        anchor = QPointF(mid.x(), mid.y() - t) if horizontal else QPointF(mid.x() + t, mid.y())
        items.append(self._label(txt, col, anchor, "above" if horizontal else "right"))
        for it in items:
            it.setZValue(4)
        return items

    # mouse
    def wheelEvent(self, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)

    def mousePressEvent(self, e):
        if self.tool != "pan" and e.button() == Qt.LeftButton and self.view and self.image_item:
            self._drag_start = self.mapToScene(e.position().toPoint())
            return
        if e.button() == Qt.MiddleButton:
            self.setDragMode(QGraphicsView.ScrollHandDrag)
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag_start is not None:
            p = self.mapToScene(e.position().toPoint())
            if e.modifiers() & Qt.ShiftModifier and self.tool in ("dimension", "axis"):
                p = self._snap(self._drag_start, p)
            if self._rubber is not None:
                self.scene().removeItem(self._rubber)
            s = self._drag_start
            col = {"dimension": DIM_COLOR, "axis": AXIS_COLOR, "crop": CROP_COLOR}[self.tool]
            pen = QPen(col, 2)
            pen.setCosmetic(True)
            if self.tool == "crop":
                self._rubber = self.scene().addRect(QRectF(s, p).normalized(), pen)
            else:
                self._rubber = self.scene().addLine(s.x(), s.y(), p.x(), p.y(), pen)
            self._rubber.setZValue(10)
            return
        super().mouseMoveEvent(e)

    @staticmethod
    def _snap(s, p):
        if abs(p.x() - s.x()) >= abs(p.y() - s.y()):
            return QPointF(p.x(), s.y())
        return QPointF(s.x(), p.y())

    def mouseReleaseEvent(self, e):
        if self._drag_start is not None and e.button() == Qt.LeftButton:
            s = self._drag_start
            p = self.mapToScene(e.position().toPoint())
            if e.modifiers() & Qt.ShiftModifier and self.tool in ("dimension", "axis"):
                p = self._snap(s, p)
            self._drag_start = None
            if self._rubber is not None:
                self.scene().removeItem(self._rubber)
                self._rubber = None
            if (p - s).manhattanLength() < 4:
                return
            if self.tool == "dimension":
                dx, dy = abs(p.x() - s.x()), abs(p.y() - s.y())
                orient = "h" if dy < 0.18 * dx else "v" if dx < 0.18 * dy else "a"
                self.dimension_added.emit(Dimension(s.x(), s.y(), p.x(), p.y(), 0.0, orient))
            elif self.tool == "crop":
                r = QRectF(s, p).normalized()
                self.crop_set.emit([r.x(), r.y(), r.width(), r.height()])
            elif self.tool == "axis":
                self.axis_set.emit([s.x(), s.y(), p.x(), p.y()])
            return
        super().mouseReleaseEvent(e)
        if e.button() == Qt.MiddleButton:
            self.set_tool(self.tool)


# ----------------------------------------------------------------------------- 3D preview
class Preview3D(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.info = QLabel("Build the model to see it here.")
        self.info.setWordWrap(True)
        self.gl = None
        try:
            import pyqtgraph.opengl as gl  # noqa: F401
            self._gl_mod = gl
            self.gl = gl.GLViewWidget()
            self.gl.setBackgroundColor((45, 45, 50))
            self.gl.setCameraPosition(distance=60, elevation=25, azimuth=40)
            lay.addWidget(self.gl, 1)
        except Exception as ex:  # pragma: no cover - depends on the machine's OpenGL
            self.info.setText(f"3D preview unavailable ({ex}). Use 'Open in viewer' after building.")
        lay.addWidget(self.info)
        self.issues = QListWidget()
        self.issues.setMaximumHeight(140)
        self.issues.setWordWrap(True)
        lay.addWidget(self.issues)
        self.mesh_item = None
        self.grid = None

    def show_issues(self, issues):
        self.issues.clear()
        icons = {"error": "⛔", "warning": "⚠️", "info": "ℹ️"}
        for i in issues:
            self.issues.addItem(f"{icons.get(i.level, '')} {(i.view + ': ') if i.view else ''}{i.message}")
        if not issues:
            self.issues.addItem("✅ Drawing check: nothing missing or contradictory found.")

    def show_mesh(self, verts: np.ndarray, faces: np.ndarray, size_text: str):
        self.info.setText(size_text)
        if self.gl is None:
            return
        gl = self._gl_mod
        if self.mesh_item is not None:
            self.gl.removeItem(self.mesh_item)
        c = (verts.min(0) + verts.max(0)) / 2
        md = gl.MeshData(vertexes=verts - c, faces=faces)
        self.mesh_item = gl.GLMeshItem(meshdata=md, smooth=False, shader="shaded",
                                       color=(0.85, 0.7, 0.3, 1.0), drawEdges=False)
        self.gl.addItem(self.mesh_item)
        ext = float(np.ptp(verts, axis=0).max())
        if self.grid is not None:
            self.gl.removeItem(self.grid)
        self.grid = gl.GLGridItem()
        self.grid.setSize(ext * 2, ext * 2)
        step = max(1.0, round(ext / 10))
        self.grid.setSpacing(step, step)
        self.grid.translate(0, 0, -float(np.ptp(verts[:, 2])) / 2 - 0.01)
        self.gl.addItem(self.grid)
        self.gl.setCameraPosition(distance=ext * 2.5)


# ----------------------------------------------------------------------------- background build
class BuildWorker(QObject):
    done = Signal(object, object)  # shape (or None), list of advisor Issues

    def __init__(self, project: Project):
        super().__init__()
        self.project = project

    def run(self):
        from .advisor import Issue, check
        from .geometry import BuildError, build_report
        try:
            issues = check(self.project)
        except Exception:
            issues = [Issue("warning", None, "The drawing check itself failed:\n" + traceback.format_exc())]
        if any(i.level == "error" for i in issues):
            self.done.emit(None, issues)
            return
        try:
            res = build_report(self.project)
            issues += [Issue("warning", None, w) for w in res.warnings]
            self.done.emit(res.shape, issues)
        except Exception as ex:
            msg = str(ex) if isinstance(ex, BuildError) else traceback.format_exc()
            self.done.emit(None, issues + [Issue("error", None, msg)])


# ----------------------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self, project_path: str | None = None):
        super().__init__()
        self.project = Project()
        self.shape = None
        self.dirty = False
        self._thread = None
        self.resize(1400, 860)

        self.list = QListWidget()
        self.list.setIconSize(QPixmap(72, 72).size())
        self.list.currentRowChanged.connect(self.select_view)
        self.list.setMaximumWidth(230)

        self.canvas = Canvas()
        self.canvas.dimension_added.connect(self.on_dimension_added)
        self.canvas.crop_set.connect(self.on_crop)
        self.canvas.axis_set.connect(self.on_axis)
        self.preview = Preview3D()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.canvas, "Drawing")
        self.tabs.addTab(self.preview, "3D model")

        self.side = self._build_side_panel()
        side_scroll = QScrollArea()
        side_scroll.setWidget(self.side)
        side_scroll.setWidgetResizable(True)
        side_scroll.setMinimumWidth(340)
        split = QSplitter()
        split.addWidget(self.list)
        split.addWidget(self.tabs)
        split.addWidget(side_scroll)
        split.setStretchFactor(1, 1)
        split.setSizes([200, 900, 330])
        self.setCentralWidget(split)
        self._build_toolbar()

        self.outline_timer = QTimer(self, singleShot=True, interval=250)
        self.outline_timer.timeout.connect(self.refresh_outline)
        self.statusBar().showMessage("Add your drawings to start: File ▸ Add images.")
        if project_path:
            self.open_project(project_path)
        self._update_title()

    # ---- UI construction
    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)

        def act(text, slot, shortcut=None, tip=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setToolTip(tip)
            return a

        fm = self.menuBar().addMenu("&File")
        for a in (act("Add images…", self.add_images, "Ctrl+I"), act("Open project…", self.open_dialog, "Ctrl+O"),
                  act("Save project", self.save, "Ctrl+S"), act("Save project as…", self.save_as, "Ctrl+Shift+S")):
            fm.addAction(a)
        fm.addSeparator()
        fm.addAction(act("Quit", self.close, "Ctrl+Q"))
        mm = self.menuBar().addMenu("&Model")
        mm.addAction(act("Check drawings", self.check_drawings, "Ctrl+K"))
        mm.addAction(act("Build 3D model", self.build_model))
        mm.addAction(act("Model settings…", self.model_settings, "Ctrl+,"))

        tb.addAction(act("Add images", self.add_images))
        tb.addAction(act("Save", self.save))
        tb.addSeparator()
        grp = QActionGroup(self)
        self.tool_actions = {}
        for key, text, sc, tip in (
                ("pan", "Pan / zoom", "1", "Drag to pan, wheel to zoom"),
                ("dimension", "Dimension", "2", "Drag between two points, then type the size. Shift = snap straight."),
                ("crop", "Crop", "3", "Drag a box around the part of the image that is the drawing"),
                ("axis", "Revolve axis", "4", "Sections only: drag the centre line to spin the profile around")):
            a = QAction(text, self, checkable=True)
            a.setShortcut(QKeySequence(sc))
            a.setToolTip(f"{tip}  [{sc}]")
            a.triggered.connect(lambda _=False, k=key: self.canvas.set_tool(k))
            grp.addAction(a)
            tb.addAction(a)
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
        tb.addAction(self.build_action)
        tb.addAction(act("Export STL", lambda: self.export("stl")))
        tb.addAction(act("Export STEP", lambda: self.export("step")))
        tb.addAction(act("Open in viewer", self.open_in_viewer, tip="Open the model in your default STL viewer"))

    def _build_side_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        box = QGroupBox("View")
        f = QFormLayout(box)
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
        self.f_help.setStyleSheet("color: gray")
        self.f_use = QCheckBox("Use in 3D model")
        self.f_flip_h = QCheckBox("Mirror left/right")
        self.f_flip_v = QCheckBox("Mirror up/down")
        self.f_holes = QCheckBox("Inner closed shapes are holes")
        self.f_follow = QCheckBox("Follow the front view's inner outline")
        self.f_follow.setToolTip("Around-axis lofts: put each profile's inner edge on the finger hole you drew")
        for cb in (self.f_use, self.f_flip_h, self.f_flip_v, self.f_holes, self.f_follow):
            cb.toggled.connect(self.on_props)
        self.f_mode = QComboBox()
        self.f_mode.addItems(SECTION_MODES)
        self.f_mode.currentIndexChanged.connect(self.on_props)
        self.f_station = QDoubleSpinBox()
        self.f_station.setRange(-10000, 10000)
        self.f_station.setDecimals(2)
        self.f_station.valueChanged.connect(self.on_props)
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
        clear_crop = QPushButton("Clear crop")
        clear_crop.clicked.connect(lambda: self._set_and_refresh(crop=None))
        clear_axis = QPushButton("Clear axis")
        clear_axis.clicked.connect(lambda: self._set_and_refresh(axis=None))
        f.addRow("Name", self.f_name)
        f.addRow("Kind", self.f_kind)
        f.addRow("Section plane", self.f_plane)
        f.addRow("Section makes", self.f_mode)
        f.addRow("Loft station", self.f_station)
        f.addRow(self.f_follow)
        f.addRow(self.f_help)
        f.addRow(self.f_use)
        f.addRow(self.f_flip_h)
        f.addRow(self.f_flip_v)
        f.addRow(self.f_holes)
        f.addRow("Curve fit", self.f_fit)
        f.addRow("Smoothing", self.f_smoothing)
        f.addRow("Corner angle", self.f_corner)
        f.addRow("Ink threshold", self.f_thresh)
        f.addRow("Close gaps", self.f_gaps)
        row = QHBoxLayout()
        row.addWidget(clear_crop)
        row.addWidget(clear_axis)
        f.addRow(row)
        lay.addWidget(box)

        dbox = QGroupBox("Dimensions (mm)")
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
        hint = QLabel("Dimension tool: drag between two points on the drawing and type the real size. "
                      "Every dimension is met exactly; the drawing fills in the rest.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        dl.addWidget(hint)
        lay.addWidget(dbox, 1)

        vrow = QHBoxLayout()
        b_remove = QPushButton("Remove view")
        b_remove.clicked.connect(self.remove_view)
        vrow.addWidget(b_remove)
        lay.addLayout(vrow)
        self._set_panel_enabled(False)
        return w

    def _set_panel_enabled(self, on: bool):
        if hasattr(self, "side"):
            self.side.setEnabled(on)

    # ---- helpers
    @property
    def current(self) -> View | None:
        r = self.list.currentRow()
        return self.project.views[r] if 0 <= r < len(self.project.views) else None

    def _mark_dirty(self):
        self.dirty = True
        self._update_title()

    def _update_title(self):
        name = os.path.basename(self.project.path) if self.project.path else "untitled"
        self.setWindowTitle(f"SketchCAD – {name}{' *' if self.dirty else ''}")

    def _refresh_list(self, select: int | None = None):
        self.list.blockSignals(True)
        self.list.clear()
        for v in self.project.views:
            pm = QPixmap(v.image_path)
            it = QListWidgetItem(QIcon(pm.scaled(72, 72, Qt.KeepAspectRatio, Qt.SmoothTransformation)),
                                 f"{v.name or os.path.basename(v.image_path)}\n[{v.kind}]")
            self.list.addItem(it)
        self.list.blockSignals(False)
        if select is not None and self.project.views:
            self.list.setCurrentRow(min(select, len(self.project.views) - 1))
        elif not self.project.views:
            self.select_view(-1)

    # ---- project actions
    def add_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add drawing images", "",
                                                "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)")
        if not files:
            return
        guesses = ["front", "side", "top"]
        start = len(self.project.views)
        for i, fpath in enumerate(files):
            base = os.path.splitext(os.path.basename(fpath))[0].lower()
            kind = next((k for k in VIEW_KINDS if k in base), None)
            if kind is None:
                used = {v.kind for v in self.project.views}
                kind = next((g for g in guesses if g not in used), "reference")
            self.project.views.append(View(fpath, kind, os.path.splitext(os.path.basename(fpath))[0]))
        self._mark_dirty()
        self._refresh_list(select=start)
        self.statusBar().showMessage("Check each view's Kind on the right, then add dimensions with the Dimension tool.")

    def open_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open project", "", "SketchCAD project (*.json)")
        if p:
            self.open_project(p)

    def open_project(self, path):
        try:
            self.project = Project.load(path)
        except Exception as ex:
            QMessageBox.critical(self, "Open failed", str(ex))
            return
        self.dirty = False
        self.shape = None
        self._refresh_list(select=0)
        self._update_title()

    def save(self):
        if not self.project.path:
            return self.save_as()
        self.project.save(self.project.path)
        self.dirty = False
        self._update_title()
        self.statusBar().showMessage(f"Saved {self.project.path}", 4000)

    def save_as(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save project", "part.sketchcad.json", "SketchCAD project (*.json)")
        if p:
            self.project.path = p
            self.save()

    def remove_view(self):
        r = self.list.currentRow()
        if r < 0:
            return
        del self.project.views[r]
        self._mark_dirty()
        self._refresh_list(select=max(0, r - 1))

    # ---- selection and properties
    def select_view(self, row: int):
        v = self.current
        self._set_panel_enabled(v is not None)
        self.canvas.selected_dim = -1
        self.canvas.show_view(v)
        if v is None:
            return
        widgets = (self.f_name, self.f_kind, self.f_plane, self.f_use, self.f_flip_h, self.f_flip_v,
                   self.f_holes, self.f_thresh, self.f_gaps, self.f_mode, self.f_station, self.f_follow,
                   self.f_fit, self.f_smoothing, self.f_corner)
        for wd in widgets:
            wd.blockSignals(True)
        self.f_name.setText(v.name)
        self.f_kind.setCurrentText(v.kind)
        self.f_plane.setCurrentText(v.section_plane)
        self.f_use.setChecked(v.use_in_model)
        self.f_flip_h.setChecked(v.flip_h)
        self.f_flip_v.setChecked(v.flip_v)
        self.f_holes.setChecked(v.holes)
        self.f_mode.setCurrentText(v.section_mode)
        self.f_station.setValue(v.station)
        self.f_follow.setChecked(v.follow_path)
        self.f_fit.setCurrentText(v.fit if v.smooth else "lines")
        self.f_smoothing.setValue(v.smoothing)
        self.f_corner.setValue(int(v.corner_angle))
        self.f_thresh.setValue(v.threshold)
        self.f_gaps.setValue(v.close_gaps)
        for wd in widgets:
            wd.blockSignals(False)
        self._sync_kind_ui()
        self._refresh_dims()
        self.tabs.setCurrentWidget(self.canvas)
        self.outline_timer.start()

    def _sync_kind_ui(self):
        v = self.current
        if not v:
            return
        sec = v.kind == "section"
        self.f_plane.setEnabled(sec)
        self.f_mode.setEnabled(sec)
        loft = sec and v.section_mode == "loft"
        self.f_station.setEnabled(loft)
        self.f_station.setSuffix("°" if v.axis else " mm")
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
        v.smooth = True
        v.fit = self.f_fit.currentText()
        v.smoothing = self.f_smoothing.value()
        v.corner_angle = float(self.f_corner.value())
        v.section_mode = self.f_mode.currentText()
        v.station = self.f_station.value()
        v.follow_path = self.f_follow.isChecked()
        v.threshold = self.f_thresh.value()
        v.close_gaps = self.f_gaps.value()
        it = self.list.currentItem()
        if it:
            it.setText(f"{v.name or os.path.basename(v.image_path)}\n[{v.kind}]")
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

    def refresh_outline(self):
        v = self.current
        if not v or not self.show_outline.isChecked() or v.kind not in ("front", "side", "top", "section"):
            self.canvas.set_outline(None)
            self.canvas.set_fit(None)
            return
        try:
            from .geometry import view_mask
            import cv2 as _cv2
            gray = _cv2.imread(v.image_path, _cv2.IMREAD_GRAYSCALE)
            mask, _ = view_mask(v, gray)
            ols = outlines(mask, self.project.settings.min_area_frac)
            n = len(ols)
            self.canvas.set_outline(mask)
            fitted = []
            if self.show_fit.isChecked():
                scale = self._approx_mm_per_px(v)
                mode = v.fit if v.smooth else "lines"
                for o in ols:
                    for poly in [o.outer] + o.holes:
                        fitted.append(fit_outline(poly, mode, v.smoothing, v.corner_angle, scale=scale))
            self.canvas.set_fit(fitted)
            self.statusBar().showMessage(
                f"{v.name or v.kind}: {n} closed shape(s) found." if n else
                f"{v.name or v.kind}: no closed outline found. Try Crop, Close gaps or Ink threshold.", 6000)
        except Exception as ex:
            self.canvas.set_outline(None)
            self.statusBar().showMessage(f"Outline failed: {ex}")

    def _approx_mm_per_px(self, v: View) -> float:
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
    def on_dimension_added(self, d: Dimension):
        v = self.current
        if not v:
            return
        dlg = DimensionDialog(self, d)
        if dlg.exec() != QDialog.Accepted:
            return
        dlg.apply(d)
        v.dimensions.append(d)
        self._mark_dirty()
        self._refresh_dims()
        self.canvas.redraw_overlays()

    def on_crop(self, rect):
        self._set_and_refresh(crop=rect)

    def on_axis(self, line):
        v = self.current
        if v and v.kind != "section":
            QMessageBox.information(self, "Revolve axis",
                                    "A revolve axis only applies to section views. Set Kind to 'section' first.")
            return
        self._set_and_refresh(axis=line)

    def _refresh_dims(self):
        v = self.current
        self.dim_table.blockSignals(True)
        self.dim_table.setRowCount(0)
        if v:
            names = {"h": "horizontal", "v": "vertical", "a": "aligned"}
            for d in v.dimensions:
                r = self.dim_table.rowCount()
                self.dim_table.insertRow(r)
                for c, txt in enumerate((d.label, f"{d.value:g}", names[d.orient])):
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

    def delete_dimension(self):
        v = self.current
        r = self.dim_table.currentRow()
        if v and 0 <= r < len(v.dimensions):
            del v.dimensions[r]
            self.canvas.selected_dim = -1
            self._mark_dirty()
            self._refresh_dims()
            self.canvas.redraw_overlays()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.dim_table.hasFocus():
            self.delete_dimension()
            return
        super().keyPressEvent(e)

    # ---- build / export
    def build_model(self):
        if self._thread is not None:
            return
        self.build_action.setEnabled(False)
        self.statusBar().showMessage("Building the 3D model… (this can take a few seconds)")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self._thread = QThread(self)
        self._worker = BuildWorker(self.project)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.done.connect(self._on_built)
        self._thread.start()

    def _on_built(self, shape, issues):
        QApplication.restoreOverrideCursor()
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self.build_action.setEnabled(True)
        self.preview.show_issues(issues)
        if shape is None:
            self.statusBar().showMessage("Build stopped: see the problems listed under the 3D view.")
            self.tabs.setCurrentWidget(self.preview)
            errs = "\n\n".join(i.message for i in issues if i.level == "error")
            QMessageBox.warning(self, "Couldn't build the model", errs or "Unknown error")
            return
        from .geometry import bbox, mesh, volume
        self.shape = shape
        x, y, z = bbox(shape)
        text = f"Model: {x:.2f} × {y:.2f} × {z:.2f} mm (X width × Y depth × Z height), volume {volume(shape):.1f} mm³"
        verts, faces = mesh(shape)
        self.preview.show_mesh(verts, faces, text)
        self.tabs.setCurrentWidget(self.preview)
        self.statusBar().showMessage(text)

    def export(self, fmt: str):
        if self.shape is None:
            QMessageBox.information(self, "Export", "Build the model first (Build 3D model).")
            return
        base = os.path.splitext(self.project.path or "part")[0].replace(".sketchcad", "")
        p, _ = QFileDialog.getSaveFileName(self, f"Export {fmt.upper()}", f"{base}.{fmt}",
                                           "STL mesh (*.stl)" if fmt == "stl" else "STEP solid (*.step *.stp)")
        if not p:
            return
        from .geometry import export
        try:
            export(self.shape, p, tolerance=self.project.settings.stl_tolerance)
            self.statusBar().showMessage(f"Exported {p}", 6000)
        except Exception as ex:
            QMessageBox.critical(self, "Export failed", str(ex))

    def open_in_viewer(self):
        if self.shape is None:
            QMessageBox.information(self, "Open in viewer", "Build the model first.")
            return
        from .geometry import export
        p = os.path.join(tempfile.gettempdir(), "sketchcad_preview.stl")
        export(self.shape, p)
        subprocess.Popen(["xdg-open", p])

    def closeEvent(self, e):
        if self.dirty and self.project.views:
            r = QMessageBox.question(self, "Unsaved changes", "Save the project before closing?",
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel:
                e.ignore()
                return
            if r == QMessageBox.Save:
                self.save()
        e.accept()


def run(project_path: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("SketchCAD")
    w = MainWindow(project_path)
    w.show()
    return app.exec()
