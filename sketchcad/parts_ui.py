"""Drawings to model: the window that shows how the drawings were read as parts, takes corrections by
clicking on them, and keeps the finished solid next to them."""
from __future__ import annotations

import os
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
                               QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton, QScrollArea,
                               QSplitter, QVBoxLayout, QWidget)

from . import petrel_qt as P
from .fuse import SHAPES
from .model import Project

TINTS = ["#F2A93B", "#4FA6A8", "#C76BA8", "#8FC35A", "#6D8FE0", "#E4735A", "#B59CE0", "#D9CF6A", "#5FD0A2"]
SHAPE_TEXT = {"auto": "Automatic", "box": "Flat sided", "columns": "Plate or band, edges as drawn",
              "along x": "Rounded, along left-right", "along y": "Rounded, along front-back",
              "along z": "Rounded, along up-down"}
AXIS_TEXT = {"x": "Width (left-right)", "y": "Depth (front-back)", "z": "Height"}


def tint_image(d, reading) -> np.ndarray:
    """RGBA overlay for one drawing: each part in its colour, openings hatched dark."""
    H, W = d.labels.shape
    out = np.zeros((H, W, 4), np.uint8)
    for j, p in enumerate(reading.parts):
        m = np.isin(d.labels, p.seen.get(d.kind, []))
        c = QColor(TINTS[j % len(TINTS)])
        out[m] = (c.red(), c.green(), c.blue(), 120)
    hatch = (np.add.outer(np.arange(H), np.arange(W)) // 5) % 3 == 0
    for o in reading.openings:
        if o.kind == d.kind:
            m = d.labels == o.region
            out[m] = (20, 40, 42, 40 if o.through else 90)
            out[m & hatch] = (20, 40, 42, 150)
    # white seams between areas make the boundaries that were read easy to check
    seam = np.zeros((H, W), bool)
    seam[:-1] |= d.labels[:-1] != d.labels[1:]
    seam[:, :-1] |= d.labels[:, :-1] != d.labels[:, 1:]
    out[cv2.dilate(seam.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 255, 255, 230)
    if d.mirrored[1]:
        out = out[::-1]
    if d.mirrored[0]:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


class DrawingPane(QGraphicsView):
    """One drawing with its parts tinted. Click an area to say what it is."""
    picked = Signal(str, float, float, object)      # kind, picture x, y, global position

    def __init__(self, kind: str, view):
        super().__init__()
        self.kind = kind
        self.setScene(QGraphicsScene(self))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setBackgroundBrush(QColor(P.C["glass"]))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setMinimumHeight(110)
        self.setCursor(Qt.PointingHandCursor)
        self.pix = self.scene().addPixmap(QPixmap(view.image_path))
        self.over = self.scene().addPixmap(QPixmap())
        self.over.setZValue(1)
        self.crop = view.crop
        self.setToolTip("Each colour is one part, the same in every drawing. Click an area to correct it.")

    def show_reading(self, d, reading):
        a = tint_image(d, reading)
        self._keep = a
        im = QImage(a.data, a.shape[1], a.shape[0], 4 * a.shape[1], QImage.Format_RGBA8888)
        self.over.setPixmap(QPixmap.fromImage(im.copy()))
        self.over.setScale(1 / d.px)
        ys, xs = np.nonzero(a[..., 3])
        m = .05 * max(np.ptp(xs), np.ptp(ys)) / d.px
        self.focus = (xs.min() / d.px - m, ys.min() / d.px - m, np.ptp(xs) / d.px + 2 * m, np.ptp(ys) / d.px + 2 * m)
        self.fit()

    def fit(self):
        from PySide6.QtCore import QRectF
        r = QRectF(*self.focus) if hasattr(self, "focus") else self.pix.boundingRect()
        self.setSceneRect(r)
        self.fitInView(r, Qt.KeepAspectRatio)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fit()

    def wheelEvent(self, ev):
        k = 1.15 ** (ev.angleDelta().y() / 120)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.scale(k, k)

    def drawForeground(self, painter, rect):
        painter.save()
        painter.resetTransform()
        f = QFont(self.font()); f.setBold(True)
        painter.setFont(f)
        painter.setPen(QColor(P.C["petrol"]))
        painter.fillRect(4, 4, 58, 20, QColor(243, 239, 229, 220))
        painter.drawText(12, 19, self.kind.title())
        painter.restore()

    def mousePressEvent(self, ev):
        if ev.button() in (Qt.LeftButton, Qt.RightButton):
            p = self.mapToScene(ev.position().toPoint())
            self.picked.emit(self.kind, p.x(), p.y(), ev.globalPosition().toPoint())


class _Worker(QObject):
    read = Signal(int, object)
    built = Signal(int, object)
    failed = Signal(int, str)
    progress = Signal(str)
    ask = Signal(int, object, int)      # run number, project copy, detail

    def __init__(self):
        super().__init__()
        self.latest = 0
        self.ask.connect(self.run)

    def run(self, n: int, project: Project, detail: int):
        if n != self.latest:        # a newer change is already waiting
            return
        from .pipeline import build, read_views
        try:
            self.progress.emit("Reading the drawings")
            r = read_views(project)
            self.read.emit(n, r)
            if n == self.latest:
                self.built.emit(n, build(project, r, self.progress.emit, detail))
        except ValueError as ex:
            self.failed.emit(n, str(ex))
        except Exception:
            self.failed.emit(n, "Something went wrong:\n" + traceback.format_exc())


class PartsWindow(QDialog):
    changed = Signal()      # a correction was made (it is stored in the project)

    def __init__(self, parent, project: Project, preview):
        """preview: a Preview3D to show the solid in (made by the main window, which owns the class)."""
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowTitle("Drawings to model")
        self.resize(1320, 860)
        self.project, self.preview = project, preview
        preview.issues.hide()               # the notes are listed on the right here
        preview.light_btn.setChecked(False)
        self.reading = self.result = None
        self.busy = False
        self.thread = QThread(self)
        self.worker = _Worker()
        self.worker.moveToThread(self.thread)
        self.worker.read.connect(self._on_read)
        self.worker.built.connect(self._on_built)
        self.worker.failed.connect(self._on_failed)
        self.worker.progress.connect(self._on_progress)
        self.thread.start()
        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(250)
        self.timer.timeout.connect(self.rebuild)

        from .pipeline import usable_views
        lay = QVBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0, 0, 0, 0)
        tip = QLabel("Same colour = same part. Click an area to change what it is.")
        tip.setWordWrap(True)
        ll.addWidget(tip)
        self.views = usable_views(project)
        self.panes = {}
        for k, v in self.views.items():
            pane = DrawingPane(k, v)
            pane.picked.connect(self._pick)
            self.panes[k] = pane
            ll.addWidget(pane, 1)
        split.addWidget(left)
        split.addWidget(preview)
        split.addWidget(self._side())
        split.setSizes([320, 670, 340])
        for i in range(3):
            split.setStretchFactor(i, int(i == 1)); split.setCollapsible(i, False)
        split.setStretchFactor(1, 1)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.rebuild()

    def statusBar(self):        # the preview reports saved pictures to its window's status bar
        return self

    def showMessage(self, text, _ms=0):
        self.status.setText(text)

    # ---- controls
    def _side(self) -> QWidget:
        ps = self.project.parts
        w = QWidget(); v = QVBoxLayout(w)
        g = QGroupBox("Size"); f = QFormLayout(g)
        self.size_boxes = {}
        for a, t in AXIS_TEXT.items():
            b = QDoubleSpinBox(); b.setRange(0, 5000); b.setDecimals(2); b.setSuffix(" mm")
            b.setSpecialValueText("from drawings")
            b.setValue(float(ps.size.get(a, 0) or 0)); b.setKeyboardTracking(False)
            b.setToolTip("Overall size of the finished piece in this direction. Leave at 'from drawings' to use the\n"
                         "sizes typed on the drawings, or the proportions drawn.")
            b.valueChanged.connect(self._sizes_changed)
            self.size_boxes[a] = b
            f.addRow(t, b)
        v.addWidget(g)
        self.part_box = QGroupBox("Parts"); self.part_form = QFormLayout(self.part_box)
        v.addWidget(self.part_box)
        g = QGroupBox("Casting"); f = QFormLayout(g)
        self.wall = QDoubleSpinBox(); self.wall.setRange(.1, 20); self.wall.setSingleStep(.05); self.wall.setSuffix(" mm")
        self.wall.setValue(ps.min_wall); self.wall.setKeyboardTracking(False)
        self.wall.setToolTip("Thinnest wall or wire allowed. Casting houses usually ask for 0.8 mm, or 0.5 mm for claws\n"
                             "and small bezels.")
        self.wall.valueChanged.connect(self._casting_changed)
        self.thick = QCheckBox("Thicken anything thinner"); self.thick.setChecked(ps.thicken)
        self.thick.toggled.connect(self._casting_changed)
        self.blend = QDoubleSpinBox(); self.blend.setRange(-.05, 20); self.blend.setSingleStep(.05); self.blend.setSuffix(" mm")
        self.blend.setSpecialValueText("automatic"); self.blend.setValue(ps.blend if ps.blend >= 0 else -.05)
        self.blend.setKeyboardTracking(False)
        self.blend.setToolTip("How far parts melt into each other. Metal flows better round a fillet than a sharp inside corner.")
        self.blend.valueChanged.connect(self._casting_changed)
        f.addRow("Minimum wall", self.wall); f.addRow(self.thick); f.addRow("Fillet at joints", self.blend)
        v.addWidget(g)
        self.report = QListWidget(); self.report.setWordWrap(True)
        v.addWidget(self.report, 1)
        self.export_btn = QPushButton("Export for casting…"); self.export_btn.setObjectName("primary")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export)
        v.addWidget(self.export_btn)
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(w); sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sc.setMinimumWidth(w.minimumSizeHint().width() + sc.verticalScrollBar().sizeHint().width() + 4)
        return sc

    def _touch(self):
        self.changed.emit()
        self.timer.start()

    def _sizes_changed(self, *_):
        self.project.parts.size = {a: b.value() for a, b in self.size_boxes.items() if b.value() > 0}
        self._touch()

    def _casting_changed(self, *_):
        ps = self.project.parts
        ps.min_wall, ps.thicken = self.wall.value(), self.thick.isChecked()
        ps.blend = self.blend.value() if self.blend.value() >= 0 else -1.0
        self._touch()

    def _shape_changed(self, *_):
        c = self.sender()
        name, how = c.property("part"), c.currentData()
        if how == "auto":
            self.project.parts.shapes.pop(name, None)
        else:
            self.project.parts.shapes[name] = how
        self._touch()

    def _pick(self, kind, x, y, where):
        if self.reading is None or self.busy_reading():
            return
        d = self.reading.drawings[kind]
        i = d.region_at(x, y)
        if not i:
            return
        part = next((p for p in self.reading.parts if i in p.seen.get(kind, [])), None)
        op = next((o for o in self.reading.openings if o.kind == kind and o.region == i), None)
        m = QMenu(self)
        now = (f"This is part of the {part.name.lower()}" if part else "This is a hole right through" if op and op.through
               else f"This is a recess {op.depth:.1f} mm deep" if op else "This area isn't used")
        m.addAction(now).setEnabled(False)
        m.addSeparator()
        acts = {m.addAction("Solid"): "solid", m.addAction("Hole right through"): "hole", m.addAction("Recess…"): "recess"}
        reset = m.addAction("Decide automatically")
        got = m.exec(where)
        if got is None:
            return
        self.mark(kind, x, y, "auto" if got is reset else acts[got], op.depth if op and not op.through else 0.0)

    def mark(self, kind, x, y, what, depth=0.0):
        """Store what the user says an area is, replacing what was said about it before."""
        v, d = self.views[kind], self.reading.drawings[kind]
        i = d.region_at(x, y)
        if what == "recess":
            depth, ok = QInputDialog.getDouble(self, "Recess", "How deep, in mm:", depth or 1.0, .05, 500, 2)
            if not ok:
                return
        marks = [q for q in self.project.parts.marks if q[0] != v.id or d.region_at(q[1], q[2]) != i]
        if what != "auto":
            marks.append([v.id, float(x), float(y), what, float(depth)])
        self.project.parts.marks = marks
        self._touch()

    # ---- building
    def busy_reading(self) -> bool:
        return self.busy and self.reading is None

    def rebuild(self):
        self.worker.latest += 1
        self.busy = True
        self.status.setText("Reading the drawings…")
        snap = Project.from_json(self.project.snapshot())       # the worker gets its own copy
        self.worker.ask.emit(self.worker.latest, snap, self.project.parts.detail)

    def _on_progress(self, text):
        self.status.setText(text + "…")

    def _on_read(self, n, r):
        if n != self.worker.latest:
            return
        self.reading = r
        for k, pane in self.panes.items():
            pane.show_reading(r.drawings[k], r)
        while self.part_form.rowCount():
            self.part_form.removeRow(0)
        for j, p in enumerate(r.parts):
            c = QComboBox()
            for s in SHAPES:
                c.addItem(SHAPE_TEXT[s], s)
            c.setCurrentIndex(max(0, c.findData(self.project.parts.shapes.get(p.name, "auto"))))
            c.setProperty("part", p.name)
            c.setToolTip("How this part is filled out between its drawings")
            c.currentIndexChanged.connect(self._shape_changed)
            lab = QLabel(f"<span style='color:{TINTS[j % len(TINTS)]}'>■</span> {p.name}")
            self.part_form.addRow(lab, c)

    def _on_built(self, n, b):
        if n != self.worker.latest:
            return
        self.busy = False
        self.result = b
        x, y, z = b.cast.size
        self.preview.show_mesh(b.model.verts, b.model.faces, f"{x:.2f} × {y:.2f} × {z:.2f} mm, {b.cast.volume:.0f} mm³", b.cast.volume)
        self.report.clear()
        tint = {"ok": P.C["go"], "warning": P.C["amber"], "error": P.C["alarm"], "ask": P.C["cockpit_hi"]}
        rows = ([("error" if l == "error" else l, t) for l, t in b.cast.notes if l != "ok"]
                + [("ask", t) for t in b.reading.questions]
                + [("warning", t) for t in b.reading.notes if "not visible" not in t]
                + [q for q in b.cast.notes if q[0] == "ok"])
        for level, text in rows:
            it = QListWidgetItem(text)
            it.setForeground(QColor(tint[level]))
            self.report.addItem(it)
        self.export_btn.setEnabled(True)
        self.status.setText("Done. No casting problems found." if b.cast.ok and not any(l == "warning" for l, _ in b.cast.notes) else
                            "Done. See the notes on the right before casting.")

    def _on_failed(self, n, text):
        if n == self.worker.latest:
            self.busy = False
            self.status.setText(text)

    def export(self):
        if self.result is None:
            return
        base = os.path.splitext(self.project.path or "model")[0].replace(".sketchcad", "")
        p, chosen = QFileDialog.getSaveFileName(self, "Export for casting", base + ".stl", "STL mesh (*.stl);;3MF print file (*.3mf)")
        if p:
            if not p.lower().endswith((".stl", ".3mf")):
                p += ".3mf" if "3mf" in chosen else ".stl"
            try:
                self.status.setText(self.write(p))
            except Exception as ex:
                QMessageBox.critical(self, "Export failed", str(ex))

    def write(self, path: str) -> str:
        from .pipeline import export
        pe = export(self.result, path, self.project.print)
        return (f"Saved {path}: {pe.size[0]:.2f} × {pe.size[1]:.2f} × {pe.size[2]:.2f} mm"
                + (f", scaled up {100 * (pe.scale - 1):.2f} % for shrinkage" if pe.scale != 1 else "") + ".")

    def done(self, r):
        self.worker.latest += 1
        self.thread.quit()
        self.thread.wait(20000)
        super().done(r)

    def closeEvent(self, ev):
        self.done(0)
        ev.accept()
