"""Dialogs for stones, lettering, the match check and drawing sheets. The work itself is in
stones.py, relief.py, matchcheck.py and sheet.py, none of which need Qt."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFontComboBox,
                               QFormLayout, QLabel, QLineEdit, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from .model import STONE_CUTS, STONE_SETTINGS, Step, Stone, View


def _spin(lo, hi, val, dec=2, suffix=" mm", tip="", zero=None, step=0.1):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    if zero:
        s.setSpecialValueText(zero)
    s.setValue(val)
    s.setToolTip(tip)
    return s


def _combo(items, cur, tip=""):
    c = QComboBox()
    c.addItems(list(items))
    c.setCurrentText(cur)
    c.setToolTip(tip)
    return c


def _buttons(dlg, form):
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    form.addRow(bb)


class StoneDialog(QDialog):
    def __init__(self, parent, st: Step):
        super().__init__(parent)
        from .stones import GEMS
        s = st.stone or Stone()
        self.setWindowTitle("Stone and setting")
        f = QFormLayout(self)
        self.cut = _combo(STONE_CUTS, s.cut)
        self.length = _spin(0.3, 100000, s.length, tip="Round and princess: the size across. Others: the longer side (runs along X)")
        self.width = _spin(0.3, 100000, s.width, tip="The shorter side (runs along Y)")
        self.gem = _combo(GEMS, s.gem, "Sets the colour in the 3D view and the carat weight")
        self.setting = _combo(STONE_SETTINGS, s.setting, "prong: wires in an open basket\nbezel: a wall all round\n"
                              "flush: sunk level with the metal\nbeads: sunk, held by small beads (pavé)")
        self.prongs = QSpinBox()
        self.prongs.setRange(2, 24)
        self.prongs.setValue(s.prongs)
        self.wire = _spin(0, 1000, s.wire, tip="Prong or bead thickness", zero="to suit the stone")
        self.wall = _spin(0, 1000, s.wall, tip="Bezel wall thickness", zero="to suit the stone")
        self.angle = _spin(-360, 360, st.rotate[1], 1, "°", "Where round the ring: 0 = 12 o'clock, 90 = 3 o'clock.\n"
                           "The same as 'Turn about Y' in the step's settings", step=5)
        self.sit = QCheckBox("Stand it on the model's surface")
        self.sit.setChecked(s.sit)
        self.sit.setToolTip("Finds the metal under the stone and sets the height. Off: the girdle is at the step's Move height.")
        self.auto = QCheckBox("Height to suit the setting")
        self.auto.setChecked(s.lift is None)
        self.lift = _spin(-1000, 1000, s.lift or 0.0, tip="From the surface up to the girdle (the stone's widest line)")
        self.hole = _spin(0, 1000, s.hole, tip="Drill through behind the stone: light, cleaning, less metal", zero="none")
        self.ct = QLabel()
        for n, w in (("Cut", self.cut), ("Length", self.length), ("Width", self.width), ("Stone", self.gem),
                     ("Weight", self.ct), ("Setting", self.setting), ("Prongs / beads", self.prongs),
                     ("Wire", self.wire), ("Bezel wall", self.wall), ("Angle round the ring", self.angle)):
            f.addRow(n, w)
        f.addRow(self.sit)
        f.addRow(self.auto)
        f.addRow("Girdle height", self.lift)
        f.addRow("Hole behind", self.hole)
        note = QLabel("Use the step's Repeat for more of the same: around Y for a band, along a path for a row, "
                      "mirror X for a pair. Move Y shifts it across the band.")
        note.setWordWrap(True)
        f.addRow(note)
        for w in (self.cut, self.gem, self.setting):
            w.currentTextChanged.connect(self._sync)
        for w in (self.length, self.width):
            w.valueChanged.connect(self._sync)
        for w in (self.sit, self.auto):
            w.toggled.connect(self._sync)
        _buttons(self, f)
        self._sync()

    def _sync(self, *_):
        from .stones import carats
        self.width.setEnabled(self.cut.currentText() not in ("round", "princess"))
        k = self.setting.currentText()
        self.prongs.setEnabled(k in ("prong", "beads"))
        self.wire.setEnabled(k in ("prong", "beads"))
        self.wall.setEnabled(k == "bezel")
        self.auto.setEnabled(self.sit.isChecked())
        self.lift.setEnabled(self.sit.isChecked() and not self.auto.isChecked())
        self.ct.setText(f"about {carats(self.stone()):.2f} ct")

    def stone(self) -> Stone:
        return Stone(self.cut.currentText(), self.length.value(), self.width.value(), self.gem.currentText(),
                     self.setting.currentText(), self.prongs.value(), self.wire.value(), self.wall.value(),
                     self.sit.isChecked(), None if self.auto.isChecked() else self.lift.value(), hole=self.hole.value())

    def apply(self, st: Step):
        clear = st.stone.clearance if st.stone else None
        st.stone = self.stone()
        if clear is not None:
            st.stone.clearance = clear
        st.rotate = [st.rotate[0], self.angle.value(), st.rotate[2]]


# ----------------------------------------------------------------------------- lettering
def render_text(text: str, family: str, bold=False, italic=False, spacing=0.0, cap_px=260) -> tuple[np.ndarray, float]:
    """(mask 0/255, height of the capitals in px) for a line of text in an installed font."""
    font = QFont(family)
    font.setBold(bold)
    font.setItalic(italic)
    font.setPixelSize(400)
    cap = QFontMetricsF(font).capHeight() or 280.0
    font.setPixelSize(max(20, round(400 * cap_px / cap)))
    font.setLetterSpacing(QFont.PercentageSpacing, 100 + spacing)
    path = QPainterPath()
    path.addText(0, 0, font, text)
    r = path.boundingRect()
    if r.isEmpty():
        raise ValueError("That text has nothing to draw in this font.")
    k = min(1.0, 12000 / max(r.width(), 1))                       # a very long line: fewer pixels per letter
    img = QImage(int(r.width() * k) + 24, int(r.height() * k) + 24, QImage.Format_Grayscale8)
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(12, 12)
    p.scale(k, k)
    p.translate(-r.left(), -r.top())
    p.fillPath(path, Qt.white)
    p.end()
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[:, :img.width()].copy()
    return a, QFontMetricsF(font).capHeight() * k


class LetteringDialog(QDialog):
    def __init__(self, parent, view: View):
        super().__init__(parent)
        from .relief import LETTERING_STYLES
        self.view = view
        self.setWindowTitle("Add lettering")
        f = QFormLayout(self)
        self.text = QLineEdit()
        self.text.setPlaceholderText("Your text")
        self.font_box = QFontComboBox()
        self.bold, self.italic = QCheckBox("Bold"), QCheckBox("Italic")
        self.height_mm = _spin(0.3, 100000, 3.0, tip="Height of the capital letters")
        self.spacing = _spin(-50, 200, 0, 0, " %", "Extra space between letters", step=5)
        self.style_box = _combo(LETTERING_STYLES, "raised")
        self.depth = _spin(0.01, 1000, 0.3, tip="How far the letters stand up or sink in", step=0.05)
        right, up, _ = view.frame()
        self.where = QComboBox()
        self.where.addItem("Straight onto this view", "")
        for ax in (right, up):
            self.where.addItem(f"Round a band whose axis is {ax}", ax)
            self.where.addItem(f"Inside a band whose axis is {ax}", ax + "i")
        self.pic = QLabel()
        self.pic.setMinimumSize(420, 90)
        self.pic.setAlignment(Qt.AlignCenter)
        for n, w in (("Text", self.text), ("Font", self.font_box), ("", self.bold), ("", self.italic),
                     ("Letter height", self.height_mm), ("Spacing", self.spacing), ("Style", self.style_box),
                     ("Depth", self.depth), ("Goes", self.where)):
            f.addRow(n, w)
        f.addRow(self.pic)
        _buttons(self, f)
        self.text.textChanged.connect(self._show)
        self.font_box.currentFontChanged.connect(self._show)
        self.spacing.valueChanged.connect(self._show)
        self.style_box.currentTextChanged.connect(lambda t: self.depth.setEnabled(t != "cut through"))
        for w in (self.bold, self.italic):
            w.toggled.connect(self._show)

    def mask(self, cap_px=260):
        return render_text(self.text.text().strip(), self.font_box.currentFont().family(), self.bold.isChecked(),
                           self.italic.isChecked(), self.spacing.value(), cap_px)

    def _show(self, *_):
        if not self.text.text().strip():
            self.pic.clear()
            return
        try:
            a, _ = self.mask(60)
        except ValueError:
            self.pic.clear()
            return
        a = np.ascontiguousarray(a)
        pm = QPixmap.fromImage(QImage(a.data, a.shape[1], a.shape[0], a.shape[1], QImage.Format_Grayscale8).copy())
        self.pic.setPixmap(pm.scaled(self.pic.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                           if pm.width() > self.pic.width() else pm)

    def relief(self, png: str, cap_px: float, mm_per_px: float, at):
        from .relief import lettering
        w = self.where.currentData()
        ax = w[:1]
        return lettering(png, self.text.text().strip(), cap_px, self.height_mm.value(), self.depth.value(),
                         self.style_box.currentText(), mm_per_px, at, ax, bool(ax) and self.view.frame()[0] == ax,
                         w.endswith("i"))


# ----------------------------------------------------------------------------- match check
class _Picture(QWidget):
    def __init__(self, img: np.ndarray):
        super().__init__()
        img = np.ascontiguousarray(img)
        self.pm = QPixmap.fromImage(QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 3, QImage.Format_RGB888).copy())
        self.setMinimumSize(480, 380)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        s = self.pm.size().scaled(self.size(), Qt.KeepAspectRatio)
        p.drawPixmap(QRectF((self.width() - s.width()) / 2, (self.height() - s.height()) / 2, s.width(), s.height()),
                     self.pm, QRectF(self.pm.rect()))


class MatchDialog(QDialog):
    def __init__(self, parent, matches):
        super().__init__(parent)
        self.setWindowTitle("Model against drawings")
        self.resize(820, 700)
        lay = QVBoxLayout(self)
        key = QLabel("Green: model and drawing agree.  Red: drawn, but missing from the model.  Blue: in the model, but not drawn.")
        key.setWordWrap(True)
        lay.addWidget(key)
        tabs = QTabWidget()
        for m in matches:
            w = QWidget()
            v = QVBoxLayout(w)
            v.addWidget(_Picture(m.image), 1)
            t = QLabel(m.text())
            t.setWordWrap(True)
            v.addWidget(t)
            tabs.addTab(w, f"{'✓' if m.ok else '⚠'} {m.step}: {m.name}")
        worst = [i for i, m in enumerate(matches) if not m.ok]
        tabs.setCurrentIndex(worst[0] if worst else 0)
        lay.addWidget(tabs, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
