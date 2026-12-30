"""Straighten photo dialog: put four handles on the corners of the paper."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QGraphicsEllipseItem, QGraphicsItem,
                               QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QVBoxLayout)

from . import petrel_qt as P
from .cleanup import SHEET_RATIOS, order_corners


class _Corner(QGraphicsEllipseItem):
    def __init__(self, x, y, moved):
        super().__init__(-9, -9, 18, 18)
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIgnoresTransformations
                      | QGraphicsItem.ItemSendsGeometryChanges)
        self.setPen(QPen(QColor(P.C["bone_hi"]), 2))
        c = QColor(P.C["amber"])
        c.setAlpha(130)
        self.setBrush(QBrush(c))
        self.setCursor(Qt.SizeAllCursor)
        self.setZValue(2)
        self.setPos(x, y)
        self.moved = moved

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.moved()
        return super().itemChange(change, value)


class StraightenDialog(QDialog):
    def __init__(self, parent, pixmap: QPixmap, quad: np.ndarray | None):
        super().__init__(parent)
        self.setWindowTitle("Straighten photo")
        self.resize(980, 760)
        lay = QVBoxLayout(self)
        note = QLabel(("The paper's corners were found: check them and drag any that are off."
                       if quad is not None else
                       "Drag the four handles to the corners of the paper, or of anything drawn or printed "
                       "that is really a rectangle.") + " Marks you already made on the drawing move with it.")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setFrameShape(QGraphicsView.NoFrame)
        self.view.setBackgroundBrush(QColor(P.C["glass"]))
        self.view.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.view.wheelEvent = self._zoom
        self.scene.addPixmap(pixmap)
        w, h = pixmap.width(), pixmap.height()
        self.scene.setSceneRect(QRectF(-0.05 * w, -0.05 * h, 1.1 * w, 1.1 * h))
        if quad is None:
            quad = np.array([[0.1 * w, 0.1 * h], [0.9 * w, 0.1 * h], [0.9 * w, 0.9 * h], [0.1 * w, 0.9 * h]])
        pen = QPen(QColor(P.C["amber"]), 2)
        pen.setCosmetic(True)
        self.outline = self.scene.addPolygon(QPolygonF(), pen)
        self.handles = []
        self.handles = [_Corner(float(x), float(y), self._redraw) for x, y in quad]
        for it in self.handles:
            self.scene.addItem(it)
        self._redraw()
        lay.addWidget(self.view, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Paper"))
        self.paper = QComboBox()
        self.paper.addItem("Work it out", 0.0)
        for name, r in SHEET_RATIOS.items():
            self.paper.addItem(name, r)
        self.paper.setToolTip("The sheet's real proportions, if you know them")
        row.addWidget(self.paper)
        row.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Straighten")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        row.addWidget(bb)
        lay.addLayout(row)
        QTimer.singleShot(0, lambda: self.view.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio))

    def _zoom(self, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.view.scale(f, f)

    def _redraw(self):
        if len(self.handles) == 4:
            self.outline.setPolygon(QPolygonF([QPointF(x, y) for x, y in self.corners()]))

    def corners(self) -> np.ndarray:
        return order_corners(np.array([[it.pos().x(), it.pos().y()] for it in self.handles]))

    def ratio(self) -> float:
        return float(self.paper.currentData())
