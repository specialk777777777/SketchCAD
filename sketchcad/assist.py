"""Drafting aids on the drawing canvas (Qt side): the grid, the magnifier, typing a size right on the
drawing, and the New project dialog. The geometry behind them is in layout.py and snapping.py."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QValidator
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QFrame, QHBoxLayout, QLabel, QLineEdit, QSpinBox, QToolButton, QWidget)

from . import petrel_qt as P
from .layout import Frame, Ghost, nice, visible_grid
from .snapping import parse_length

GRID_COLOR = QColor(0, 130, 150)
GHOST_COLORS = [(90, 70, 220), (0, 140, 120), (190, 60, 160), (150, 110, 0), (40, 120, 200), (120, 90, 90)]
PREFS = {"grid": True, "snap_grid": False, "snap_lines": True, "magnifier": True}


# ----------------------------------------------------------------------------- sizes
class SizeSpin(QDoubleSpinBox):
    """A length in mm that also takes typed units and sums: 2 cm, 3/8 in, 20 + 1.5."""

    def __init__(self, top=1e6, decimals=3):
        super().__init__()
        self.setRange(0, top)
        self.setDecimals(decimals)
        self.setSuffix(" mm")
        self.setToolTip("mm, or type a unit or a sum: 2 cm, 1 1/2 in, 20 + 1.5")

    def _read(self, text) -> float | None:
        t = text.strip()
        # the box keeps its own " mm" behind whatever is typed: "2 cm mm"
        return parse_length(t) or parse_length(t.removesuffix("mm"))

    def validate(self, text, pos):
        return QValidator.Acceptable if self._read(text) else QValidator.Intermediate, text, pos

    def valueFromText(self, text):
        return self._read(text) or 0.0

    def textFromValue(self, v):
        return f"{v:.{self.decimals()}f}".rstrip("0").rstrip(".")


class _SizeEdit(QLineEdit):
    """Keeps Enter and Esc for itself: the canvas page has shortcuts on both."""
    cancelled = Signal()
    left = Signal()

    def event(self, e):
        if e.type() == QEvent.ShortcutOverride and e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.cancelled.emit()
            return
        super().keyPressEvent(e)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        if e.reason() not in (Qt.PopupFocusReason, Qt.ActiveWindowFocusReason):
            self.left.emit()


class InlineSize(QFrame):
    """The little box that opens at a new dimension: type the size, press Enter."""

    def __init__(self, parent, kinds, kind, measured, special, accept, cancel, more=None):
        """kinds: {key: label} to choose from (or None). measured: prefilled value (0 = none).
        special(text): extra ways to read the text (ring sizes), returning (value, label) or None.
        accept(value, kind, label), cancel(), more(): open the full dialog."""
        super().__init__(parent)
        self.setObjectName("panel")
        self.setAutoFillBackground(True)
        self.setFrameShape(QFrame.StyledPanel)
        self._special, self._accept, self._cancel, self._more = special, accept, cancel, more
        self._done = False
        self._angle = kind == "ang"
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(5)
        self.kind = None
        self._kind0 = kind
        if kinds and len(kinds) > 1:
            self.kind = QComboBox()
            for k, t in kinds.items():
                self.kind.addItem(t, k)
            self.kind.setCurrentIndex(max(0, self.kind.findData(kind)))
            self.kind.setFocusPolicy(Qt.TabFocus)
            self.kind.activated.connect(lambda _i: self.edit.setFocus())
            lay.addWidget(self.kind)
        self.edit = _SizeEdit(f"{measured:.4g}" if measured else "")
        self.edit.setPlaceholderText("degrees" if self._angle else "real size, mm")
        self.edit.setToolTip("Type the real size and press Enter. Units and sums work: 2 cm, 3/8 in, 20 + 1.5.\n"
                             "On a finger hole, a ring size works too: US 7, UK N, EU 54.")
        self.edit.setFixedWidth(120)
        self.edit.returnPressed.connect(self.commit)
        self.edit.cancelled.connect(self.cancel)
        self.edit.left.connect(self._left)
        self.edit.textEdited.connect(self._show)
        lay.addWidget(self.edit)
        self.note = QLabel("°" if self._angle else "mm")
        lay.addWidget(self.note)
        if more:
            b = QToolButton()
            b.setText("…")
            b.setFocusPolicy(Qt.NoFocus)
            b.setToolTip("All options: label, what it measures, ring size")
            b.clicked.connect(self._open_more)
            lay.addWidget(b)
        self.adjustSize()

    def open_at(self, p: QPoint):
        r = self.parentWidget().rect()
        self.move(max(24, min(p.x() - self.width() // 2, r.width() - self.width() - 4)),
                  max(24, min(p.y() + 14, r.height() - self.height() - 4)))
        self.show()
        self.raise_()
        self.edit.setFocus()
        self.edit.selectAll()

    def _read(self):
        t = self.edit.text()
        if self._angle:
            v = parse_length(t.replace("°", ""))
            return (v, "") if v and v < 360 else None
        s = self._special(t) if self._special else None
        if s:
            return s
        v = parse_length(t)
        return (v, "") if v else None

    def _show(self):
        r = self._read()
        plain = self.edit.text().strip().replace(",", ".").replace(".", "", 1).isdigit()
        self.note.setText(("°" if self._angle else "mm") if plain or self._angle else f"= {r[0]:.4g} mm" if r else "?")
        self.adjustSize()

    def commit(self):
        r = self._read()
        if r is None:
            self.note.setText("not a size")
            self.adjustSize()
            self.edit.selectAll()
            return
        self._finish(lambda: self._accept(r[0], self.kind.currentData() if self.kind else self._kind0, r[1]))

    def cancel(self):
        self._finish(self._cancel)

    def _left(self):
        # Clicked away: keep a size that was typed, drop an untouched box. Moving to the box's own
        # measure list is not leaving.
        if self.kind is not None and self.kind.hasFocus():
            return
        if self.edit.isModified() and self._read():
            self.commit()
        else:
            self.cancel()

    def _open_more(self):
        self._finish(self._more)

    def _finish(self, then):
        if self._done:
            return
        self._done = True
        self.hide()
        self.deleteLater()
        then()


# ----------------------------------------------------------------------------- magnifier
class Magnifier(QWidget):
    """A box by the pointer showing the drawing much closer, with where the click will land."""
    SIZE = 184
    CAPTION = 34

    def __init__(self, canvas):
        super().__init__(canvas.viewport())
        self.canvas = canvas
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFixedSize(self.SIZE, self.SIZE + self.CAPTION)
        self.hide()
        self.at = QPointF()          # where the click lands, scene
        self.raw = QPointF()         # where the pointer is, scene
        self.lines = ("", "")

    def follow(self, vp: QPoint, raw: QPointF, at: QPointF, label: str, readout: str):
        self.raw, self.at, self.lines = raw, at, (readout, label)
        r = self.canvas.viewport().rect()
        x = vp.x() + 36 if vp.x() + 36 + self.width() < r.width() else vp.x() - 36 - self.width()
        y = vp.y() + 36 if vp.y() + 36 + self.height() < r.height() else vp.y() - 36 - self.height()
        self.move(max(22, x), max(22, y))
        self.show()
        self.raise_()
        self.update()

    def zoom(self) -> float:
        return float(np.clip(self.canvas.transform().m11() * 4, 1.5, 40))

    def paintEvent(self, _e):
        c = self.canvas
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(P.C["room"]))
        s = self.SIZE
        p.save()
        p.setClipRect(0, 0, s, s)
        p.fillRect(0, 0, s, s, QColor(P.C["glass"]))
        z = self.zoom()
        p.translate(s / 2, s / 2)
        p.scale(z, z)
        p.translate(-self.raw.x(), -self.raw.y())
        if c.image_item is not None:
            h = s / z
            src = QRectF(self.raw.x() - h, self.raw.y() - h, 2 * h, 2 * h).intersected(
                QRectF(c.image_item.pixmap().rect()))
            p.setRenderHint(QPainter.SmoothPixmapTransform, z < 6)
            p.drawPixmap(src, c.image_item.pixmap(), src)
        p.setRenderHint(QPainter.Antialiasing)
        for it in [*c.fit_items, c._rubber]:
            if it is not None and hasattr(it, "pen"):
                pen = QPen(it.pen())
                if pen.style() == Qt.NoPen:
                    continue
                pen.setCosmetic(True)
                pen.setWidthF(1.5)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                if hasattr(it, "path"):
                    p.drawPath(it.path())
                elif hasattr(it, "line"):
                    p.drawLine(it.line())
        p.restore()
        # cross where the click lands
        q = QPointF(s / 2 + (self.at.x() - self.raw.x()) * z, s / 2 + (self.at.y() - self.raw.y()) * z)
        caught = bool(self.lines[1])
        p.setClipRect(0, 0, s, s)
        for col, w in ((QColor(255, 255, 255, 190), 3), (QColor(P.C["red"] if caught else P.C["petrol"]), 1)):
            p.setPen(QPen(col, w))
            p.drawLine(QPointF(q.x() - 14, q.y()), QPointF(q.x() + 14, q.y()))
            p.drawLine(QPointF(q.x(), q.y() - 14), QPointF(q.x(), q.y() + 14))
            if caught:
                p.drawRect(QRectF(q.x() - 5, q.y() - 5, 10, 10))
        p.setClipping(False)
        p.setFont(P.font("mono", P.SIZE["small"]))
        p.setPen(QColor(P.C["amber"]))
        p.drawText(QRectF(6, s, s - 12, 17), Qt.AlignVCenter | Qt.AlignLeft, self.lines[0])
        p.setPen(QColor(P.C["cockpit_hi"]))
        p.drawText(QRectF(6, s + 15, s - 12, 17), Qt.AlignVCenter | Qt.AlignLeft,
                   f"snap: {self.lines[1]}" if caught else "free")
        p.setPen(QPen(QColor(P.C["cockpit"]), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))


# ----------------------------------------------------------------------------- painting on the canvas
def draw_grid(painter, rect: QRectF, frame: Frame, step: float, subdivisions: int, zoom: float):
    """mm grid through the drawing's origin, in scene coordinates. rect = the part to cover."""
    mm = frame.to_mm([[rect.left(), rect.top()], [rect.right(), rect.bottom()]])
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing, False)
    for col in (0, 1):
        lo, hi = sorted(mm[:, col])
        main, fine = visible_grid(step, subdivisions, zoom / frame.mm_per_px()[col])
        ks = np.arange(np.floor(lo / fine), np.ceil(hi / fine) + 1)
        if len(ks) > 3000:
            continue
        pos = (frame.x_px if col == 0 else frame.y_px)(ks * fine)
        n = int(round(main / fine))
        for k, t in zip(ks, pos):
            c = QColor(GRID_COLOR)
            c.setAlpha(170 if k == 0 else 95 if k % n == 0 else 40)
            pen = QPen(c, 2 if k == 0 else 1)
            pen.setCosmetic(True)
            painter.setPen(pen)
            if col == 0:
                painter.drawLine(QPointF(t, rect.top()), QPointF(t, rect.bottom()))
            else:
                painter.drawLine(QPointF(rect.left(), t), QPointF(rect.right(), t))
    painter.restore()


def ghost_pixmap(g: Ghost, color) -> QPixmap:
    h, w = g.alpha.shape
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[:, :, :3] = color
    rgba[:, :, 3] = g.alpha
    return QPixmap.fromImage(QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy())


# ----------------------------------------------------------------------------- dialogs
class ProjectDialog(QDialog):
    """New project (or the grid of the open one): how big the item is, and the grid."""
    SIZES = (("Ring, stud, charm", 25), ("Pendant, brooch", 50), ("Bracelet, buckle", 80), ("Hand-sized object", 150),
             ("Household object", 500), ("Furniture", 2000))

    def __init__(self, parent, workspace, prefs, new: bool):
        super().__init__(parent)
        self.setWindowTitle("New project" if new else "Grid and snapping")
        f = QFormLayout(self)
        self.preset = QComboBox()
        self.preset.addItem("Choose…", 0)
        for name, mm in self.SIZES:
            self.preset.addItem(f"{name} (about {mm} mm)", mm)
        self.size = SizeSpin()
        self.size.setSpecialValueText("not set")
        self.size.setToolTip("Roughly the item's largest size. It picks a suitable grid and, for a new project, the\n"
                             "STL accuracy. The model's real size comes from your scale line and dimensions.")
        self.size.setValue(workspace.item_size)
        self.grid = SizeSpin()
        self.grid.setSpecialValueText("automatic")
        self.grid.setValue(workspace.grid)
        self.sub = QSpinBox()
        self.sub.setRange(1, 20)
        self.sub.setValue(workspace.subdivisions)
        self.sub.setToolTip("Parts each grid square is divided into (they show when zoomed in far enough)")
        self.fine = QLabel()
        self.fine.setObjectName("note")
        self.checks = {}
        self.preset.activated.connect(lambda _i: self.preset.currentData() and self._pick(self.preset.currentData()))
        if new:
            hint = QLabel("How big is it, roughly? Any size works, from a stud to a table.")
            hint.setWordWrap(True)
            f.addRow(hint)
        f.addRow("Kind of item", self.preset)
        f.addRow("Largest size", self.size)
        f.addRow("Grid square", self.grid)
        f.addRow("Subdivisions", self.sub)
        f.addRow("", self.fine)
        for key, text in (("grid", "Show the grid"), ("snap_lines", "Snap to drawing lines"),
                          ("snap_grid", "Snap to the grid"), ("magnifier", "Magnifier while drawing dimensions")):
            cb = QCheckBox(text)
            cb.setChecked(prefs[key])
            self.checks[key] = cb
            f.addRow(cb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        if new:
            bb.button(QDialogButtonBox.Ok).setText("Add drawings…")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        for w in (self.size, self.grid, self.sub):
            w.valueChanged.connect(self._note)
        self._note()

    def _pick(self, mm):
        self.size.setValue(mm)
        self.grid.setValue(nice(mm / 20))

    def _note(self, *_):
        g = self.grid.value() or (nice(self.size.value() / 20) if self.size.value() else 0)
        self.fine.setText(f"Lines every {g:g} mm, finest {g / self.sub.value():.3g} mm" if g else
                          "Sized from the base drawing once it has a scale")

    def apply(self, workspace):
        workspace.item_size = self.size.value()
        workspace.grid = self.grid.value()
        workspace.subdivisions = self.sub.value()

    def prefs(self) -> dict:
        return {k: cb.isChecked() for k, cb in self.checks.items()}
