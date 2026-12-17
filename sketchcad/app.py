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
                           QPen, QPixmap, QTransform)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsItem,
                               QGraphicsPixmapItem,
                               QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem,
                               QGraphicsView, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QTabWidget, QToolBar, QVBoxLayout, QWidget)

from .model import SECTION_PLANES, VIEW_KINDS, Dimension, Project, View
from .silhouette import filled_mask, outlines

DIM_COLOR = QColor(220, 40, 40)
AXIS_COLOR = QColor(30, 120, 220)
CROP_COLOR = QColor(20, 160, 90)
OUTLINE_COLOR = QColor(255, 140, 0)

KIND_HELP = {
    "front": "Front view: image right = X (width), image up = Z (height).",
    "side": "Right side view: image right = Y (depth), image up = Z (height).",
    "top": "Top view: image right = X (width), image up = Y (depth, away from you).",
    "section": "Section: draw the revolve axis to spin the profile 360°, or leave it off to "
               "extrude it through like a normal view of the chosen plane.",
    "detail": "Detail view: kept with the project for reference, not used for geometry yet.",
    "reference": "Reference image: not used for geometry.",
}


def np_to_qimage(gray: np.ndarray) -> QImage:
    h, w = gray.shape
    return QImage(gray.data, w, h, w, QImage.Format_Grayscale8).copy()


# ----------------------------------------------------------------------------- dialogs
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
        f.addRow("Value", self.value)
        f.addRow("Measures", self.orient)
        f.addRow("Label", self.label)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.value.selectAll()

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
        self.mesh_item = None
        self.grid = None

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
    done = Signal(object, object)  # shape, error text

    def __init__(self, project: Project):
        super().__init__()
        self.project = project

    def run(self):
        try:
            from .geometry import build
            self.done.emit(build(self.project), None)
        except Exception as ex:
            from .geometry import BuildError
            msg = str(ex) if isinstance(ex, BuildError) else traceback.format_exc()
            self.done.emit(None, msg)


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
        split = QSplitter()
        split.addWidget(self.list)
        split.addWidget(self.tabs)
        split.addWidget(self.side)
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
        tb.addSeparator()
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
        self.f_smooth = QCheckBox("Smooth curves")
        for cb in (self.f_use, self.f_flip_h, self.f_flip_v, self.f_holes, self.f_smooth):
            cb.toggled.connect(self.on_props)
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
        f.addRow(self.f_help)
        f.addRow(self.f_use)
        f.addRow(self.f_flip_h)
        f.addRow(self.f_flip_v)
        f.addRow(self.f_holes)
        f.addRow(self.f_smooth)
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
                   self.f_holes, self.f_smooth, self.f_thresh, self.f_gaps)
        for wd in widgets:
            wd.blockSignals(True)
        self.f_name.setText(v.name)
        self.f_kind.setCurrentText(v.kind)
        self.f_plane.setCurrentText(v.section_plane)
        self.f_use.setChecked(v.use_in_model)
        self.f_flip_h.setChecked(v.flip_h)
        self.f_flip_v.setChecked(v.flip_v)
        self.f_holes.setChecked(v.holes)
        self.f_smooth.setChecked(v.smooth)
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
        self.f_plane.setEnabled(v.kind == "section")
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
        v.smooth = self.f_smooth.isChecked()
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
            return
        try:
            mask = filled_mask(v)
            n = len(outlines(mask))
            self.canvas.set_outline(mask)
            self.statusBar().showMessage(
                f"{v.name or v.kind}: {n} closed shape(s) found." if n else
                f"{v.name or v.kind}: no closed outline found. Try Crop, Close gaps or Ink threshold.", 6000)
        except Exception as ex:
            self.canvas.set_outline(None)
            self.statusBar().showMessage(f"Outline failed: {ex}")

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

    def _on_built(self, shape, err):
        QApplication.restoreOverrideCursor()
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self.build_action.setEnabled(True)
        if err:
            self.statusBar().showMessage("Build failed.")
            QMessageBox.warning(self, "Couldn't build the model", err)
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
            export(self.shape, p)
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
