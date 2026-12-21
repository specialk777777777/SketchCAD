"""Print settings dialog and the slicer choice (kept per machine, not per project)."""
from __future__ import annotations

import json
import os

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton, QWidget)

from .model import PRINT_ORIENTS, PrintSettings


def _qs():
    from PySide6.QtCore import QSettings
    return QSettings("SketchCAD", "SketchCAD")


def saved_slicer() -> tuple[str, list[str]] | None:
    raw = _qs().value("print/slicer")
    if not raw:
        return None
    try:
        label, cmd = json.loads(raw)
        return label, list(cmd)
    except (ValueError, TypeError):
        return None


def save_slicer(label: str, cmd: list[str]) -> None:
    _qs().setValue("print/slicer", json.dumps([label, cmd]))


_FOUND = None


def detected_slicers(refresh: bool = False):
    global _FOUND
    if _FOUND is None or refresh:
        from .printprep import find_slicers
        _FOUND = find_slicers()
    return _FOUND


class PrintDialog(QDialog):
    def __init__(self, parent, ps: PrintSettings):
        super().__init__(parent)
        self.setWindowTitle("Print settings")
        f = QFormLayout(self)
        note = QLabel("For STL, 3MF and Send to slicer. STEP stays exactly as modelled.")
        note.setWordWrap(True)
        f.addRow(note)
        self.orient = QComboBox()
        self.orient.addItems(PRINT_ORIENTS)
        self.orient.setCurrentText(ps.orient)
        self.orient.setToolTip("Which side of the model faces up on the build plate.\n"
                               "'auto' picks the side with the largest flat face to stand on.\n"
                               "Front = the side the front view looks at.")
        self.shrink = QDoubleSpinBox()
        self.shrink.setRange(0, 10)
        self.shrink.setDecimals(2)
        self.shrink.setSingleStep(0.25)
        self.shrink.setSuffix(" %")
        self.shrink.setValue(ps.shrink_pct)
        self.shrink.setToolTip("Scale the print up by this much so it comes out true size after casting\n"
                               "shrinkage (often 1 to 2.5 % for resin plus metal). 0 = print at true size.")
        self.min_wall = QDoubleSpinBox()
        self.min_wall.setRange(0.05, 10)
        self.min_wall.setDecimals(2)
        self.min_wall.setSingleStep(0.05)
        self.min_wall.setSuffix(" mm")
        self.min_wall.setValue(ps.min_wall)
        self.min_wall.setToolTip("Print check marks every wall, wire or fin thinner than this in red.\n"
                                 "Casting usually needs 0.5 to 0.8 mm; resin for direct wear about 0.4 mm;\n"
                                 "FDM about two nozzle widths.")
        self.fmt = QComboBox()
        self.fmt.addItems(["3mf", "stl"])
        self.fmt.setCurrentText(ps.format)
        self.fmt.setToolTip("File handed to the slicer. 3MF carries its units (no 25.4x mix-ups);\n"
                            "use STL for a slicer that can't open 3MF.")
        self.plate = QCheckBox("Put it on the build plate (lowest point at height 0, centred)")
        self.plate.setChecked(ps.on_plate)
        f.addRow("Facing up", self.orient)
        f.addRow("Shrinkage", self.shrink)
        f.addRow("Minimum wall", self.min_wall)
        f.addRow("Slicer file", self.fmt)
        f.addRow(self.plate)

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        self.slicer = QComboBox()
        self.slicer.setToolTip("Program that Send to slicer opens the print file in (remembered on this computer)")
        h.addWidget(self.slicer, 1)
        b = QPushButton("Other program…")
        b.clicked.connect(self._choose)
        h.addWidget(b)
        b2 = QPushButton("Search again")
        b2.clicked.connect(lambda: self._fill(refresh=True))
        h.addWidget(b2)
        f.addRow("Slicer", row)
        self._custom = saved_slicer()
        self._fill()

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _fill(self, refresh: bool = False):
        self.slicer.clear()
        items = list(detected_slicers(refresh))
        if self._custom and all(cmd != self._custom[1] for _, cmd in items):
            items.insert(0, self._custom)
        for label, cmd in items:
            self.slicer.addItem(f"{label}  ({' '.join(cmd)})", (label, cmd))
        if not items:
            self.slicer.addItem("None found: use 'Other program…'", None)
        if self._custom:
            for i in range(self.slicer.count()):
                d = self.slicer.itemData(i)
                if d and list(d[1]) == list(self._custom[1]):
                    self.slicer.setCurrentIndex(i)

    def _choose(self):
        p, _ = QFileDialog.getOpenFileName(self, "Choose the slicer program", os.path.expanduser("~"),
                                           "Programs (*)")
        if p:
            self._custom = (os.path.splitext(os.path.basename(p))[0], [p])
            self._fill()

    def apply(self, ps: PrintSettings):
        ps.orient = self.orient.currentText()
        ps.shrink_pct = self.shrink.value()
        ps.min_wall = self.min_wall.value()
        ps.format = self.fmt.currentText()
        ps.on_plate = self.plate.isChecked()
        d = self.slicer.currentData()
        if d:
            save_slicer(d[0], list(d[1]))
