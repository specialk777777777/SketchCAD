"""PETREL design language for Qt (PySide6) apps.

One file, copied as-is into each app (SketchCAD, TubeCam desktop). The source of truth is
linux-customization/design-language/; change it there and copy it out again.

    import petrel_qt as P
    P.apply(app, extra_qss=MY_RULES)        # palette, fonts, base stylesheet
    P.C["amber"]                            # a colour token
    P.nameplate("Camera control", "Камера")  # 'CAMERA CONTROL · КАМЕРА'

Object names the base stylesheet knows (setObjectName):
    QFrame#panel      an enamelled panel          QFrame#bezel     a screen surround
    QLabel#plate      engraved nameplate          QLabel#note      help text
    QLabel#readout    amber value in a window     QLabel#status    the status line
    QLabel#brand      the app's name in the header
    QPushButton#primary  the one command of a view (red key)
    QPushButton#danger   a destructive command (red outline)
    QLabel#lamp       an annunciator lamp; set the dynamic property "state" to
                      off / go / amber / caution / alarm and call P.restyle(widget)
"""

from __future__ import annotations

VERSION = "1.0"

# ----------------------------------------------------------------------------- colour
# Night (the default for every app): petrol-black console, bone lettering, amber readings.
C = dict(
    room="#0B1516",       # behind the panels: window background, toolbars
    panel="#132426",      # enamelled panel: groups, dialogs, cards
    raised="#1D3B3D",     # keys and raised parts of a panel
    raised_hi="#2C4648",  # a key under the pointer
    inset="#071112",      # recessed: inputs, lists, image wells
    glass="#060909",      # screens and monitor faces
    rule="#1D4144",       # engraved line between parts
    rule_hi="#3A5A5C",    # engraved line under the pointer
    bone="#E6E0D0",       # lettering
    bone_hi="#F3EFE5",    # strong lettering, text on red
    label="#8FA3A0",      # help text, secondary labels
    dim="#5F7C7A",        # disabled, placeholders, unlit lamp text
    petrol="#1B5153",     # the brand colour: selection fill, insignia ground
    petrol_hi="#2F6A6C",
    amber="#F2A93B",      # every live value, focus, the selected thing
    amber_hi="#F7C26A",
    amber_lo="#7A5A22",
    amber_glass="#1C170D",  # behind an amber readout
    red="#C03C28",        # commands (the one primary key per view) and alarms
    red_hi="#E4573A",
    red_lo="#8E2A1C",
    go="#5FD0A2",         # signal present, running, done
    caution="#F5C542",
    alarm="#E8452F",
)

# Day (pages that follow the system's light mode): bone paper, petrol ink, amber signals.
DAY = dict(
    room="#E8E3D6", panel="#F4F1E9", raised="#DCD5C5", raised_hi="#D2CAB7", inset="#FBF9F4",
    glass="#0A0D0D", rule="#C9C1AE", rule_hi="#A89F8A", bone="#141B1C", bone_hi="#0A0F10",
    label="#4F5E5B", dim="#8C9692", petrol="#1B5153", petrol_hi="#2F6A6C", amber="#8A5A0E",
    amber_hi="#E09A2D", amber_lo="#B98A3A", amber_glass="#F6E8C8", red="#B23A26",
    red_hi="#C9402B", red_lo="#8E2A1C", go="#2F6B57", caution="#8A6A0E", alarm="#A33522",
)

# ----------------------------------------------------------------------------- type
# Nameplates: GOST 2.304 drafting lettering, as on the desktop (installed by bureau-theme.sh),
# falling back to a condensed sans. Text: IBM Plex Sans. Readouts and numbers: IBM Plex Mono.
NAMEPLATE = ["OpenGost Type B TT", "OpenGost Type B", "IBM Plex Sans Condensed", "Arial Narrow",
             "Bahnschrift SemiCondensed", "DejaVu Sans Condensed"]
TEXT = ["IBM Plex Sans", "Segoe UI", "Cantarell", "Helvetica Neue", "DejaVu Sans"]
MONO = ["IBM Plex Mono", "JetBrains Mono", "Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono"]

SIZE = dict(small=8, text=9, label=8, heading=11, brand=14, readout=10)   # points
RADIUS = dict(key=2, panel=3, bezel=10)


def css_families(names):
    return ", ".join(f"'{n}'" for n in names)


def nameplate(en: str, ru: str | None = None) -> str:
    """An engraved nameplate: upper case, with the Russian name after a middle dot."""
    return f"{en.upper()} · {ru.upper()}" if ru else en.upper()


def spaced(text: str) -> str:
    """Letter-spaced engraving for places stylesheets can't space: C A M E R A."""
    return "   ".join(" ".join(word) for word in text.upper().split())


# ----------------------------------------------------------------------------- stylesheet
def qss(c: dict = C) -> str:
    """The base stylesheet. Apps add their own rules after it."""
    plate = css_families(NAMEPLATE)
    text = css_families(TEXT)
    mono = css_families(MONO)
    return f"""
* {{ font-family: {text}; font-size: {SIZE['text']}pt; color: {c['bone']}; }}
QMainWindow, QDialog, QWidget#root {{ background: {c['room']}; }}
QToolTip {{ background: {c['panel']}; color: {c['bone']}; border: 1px solid {c['amber_lo']}; padding: 4px 6px; }}

/* panels and nameplates */
QFrame#panel {{ background: {c['panel']}; border: 1px solid {c['rule']}; border-radius: {RADIUS['panel']}px; }}
QFrame#bezel {{ background: {c['glass']}; border: 1px solid {c['rule']}; border-radius: {RADIUS['bezel']}px; }}
QGroupBox {{ background: {c['panel']}; border: 1px solid {c['rule']}; border-radius: {RADIUS['panel']}px;
             margin-top: 14px; padding: 10px 6px 6px 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 8px; padding: 0 4px;
                    font-family: {plate}; font-size: {SIZE['label']}pt; font-weight: 600; color: {c['label']};
                    letter-spacing: 1px; }}
QLabel#plate {{ font-family: {plate}; font-size: {SIZE['label']}pt; font-weight: 600; color: {c['label']};
                letter-spacing: 1px; padding: 1px 0 3px 0; }}
QLabel#brand {{ font-family: {plate}; font-size: {SIZE['brand']}pt; font-weight: 700; color: {c['bone_hi']};
                letter-spacing: 3px; }}
QLabel#note {{ color: {c['label']}; }}
QLabel#readout {{ font-family: {mono}; font-size: {SIZE['readout']}pt; color: {c['amber']};
                  background: {c['amber_glass']}; border: 1px solid {c['rule']}; border-radius: {RADIUS['key']}px;
                  padding: 2px 8px; }}
QLabel#status {{ font-family: {mono}; color: {c['amber']}; background: {c['inset']};
                 border-top: 1px solid {c['rule']}; padding: 3px 8px; }}
QLabel#lamp {{ font-family: {plate}; font-size: {SIZE['small']}pt; font-weight: 600; color: {c['dim']};
               background: {c['inset']}; border: 1px solid {c['rule']}; border-radius: {RADIUS['key']}px;
               padding: 2px 6px; }}
QLabel#lamp[state="go"] {{ color: {c['glass']}; background: {c['go']}; border-color: {c['go']}; }}
QLabel#lamp[state="amber"] {{ color: {c['glass']}; background: {c['amber']}; border-color: {c['amber']}; }}
QLabel#lamp[state="caution"] {{ color: {c['glass']}; background: {c['caution']}; border-color: {c['caution']}; }}
QLabel#lamp[state="alarm"] {{ color: {c['bone_hi']}; background: {c['alarm']}; border-color: {c['alarm']}; }}

/* keys */
QPushButton, QToolButton {{ background: {c['raised']}; border: 1px solid {c['rule']};
    border-bottom: 2px solid {c['inset']}; border-radius: {RADIUS['key']}px; padding: 4px 10px; color: {c['bone']}; }}
QPushButton:hover, QToolButton:hover {{ background: {c['raised_hi']}; border-color: {c['rule_hi']}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {c['inset']}; border-bottom-width: 1px; padding-top: 5px; }}
QPushButton:disabled, QToolButton:disabled {{ color: {c['dim']}; background: {c['panel']}; border-color: {c['rule']}; }}
QPushButton:checked, QToolButton:checked {{ background: {c['amber_glass']}; color: {c['amber']}; border-color: {c['amber']}; }}
QPushButton:focus, QToolButton:focus {{ outline: none; border-color: {c['amber']}; }}
QPushButton#primary {{ background: {c['red']}; color: {c['bone_hi']}; border: 1px solid {c['red_lo']};
    border-bottom: 2px solid {c['red_lo']}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {c['red_hi']}; }}
QPushButton#primary:pressed {{ background: {c['red_lo']}; }}
QPushButton#primary:disabled {{ background: {c['raised']}; color: {c['dim']}; border-color: {c['rule']}; }}
QPushButton#danger {{ background: transparent; color: {c['red_hi']}; border: 1px solid {c['red']}; }}
QPushButton#danger:hover {{ background: {c['red_lo']}; color: {c['bone_hi']}; }}
QToolBar {{ background: {c['room']}; border: none; border-bottom: 1px solid {c['rule']}; spacing: 3px; padding: 3px; }}
QToolBar::separator {{ background: {c['rule']}; width: 1px; margin: 3px 5px; }}
QToolBar QToolButton {{ padding: 4px 8px; }}

/* inputs */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {c['inset']}; border: 1px solid {c['rule']}; border-radius: {RADIUS['key']}px; padding: 3px 5px;
    selection-background-color: {c['petrol']}; selection-color: {c['bone_hi']}; }}
QSpinBox, QDoubleSpinBox {{ font-family: {mono}; color: {c['amber']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: {c['amber']}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {c['dim']}; }}
QComboBox QAbstractItemView {{ background: {c['panel']}; border: 1px solid {c['rule']};
    selection-background-color: {c['petrol']}; selection-color: {c['amber']}; outline: none; }}
QCheckBox, QRadioButton {{ spacing: 6px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 12px; height: 12px; background: {c['inset']};
    border: 1px solid {c['rule_hi']}; }}
QCheckBox::indicator {{ border-radius: {RADIUS['key']}px; }}
QRadioButton::indicator {{ border-radius: 7px; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{ background: {c['amber']}; border-color: {c['amber']}; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {c['amber']}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {c['dim']}; }}
QSlider::groove:horizontal {{ height: 4px; background: {c['inset']}; border: 1px solid {c['rule']}; }}
QSlider::sub-page:horizontal {{ background: {c['amber']}; }}
QSlider::handle:horizontal {{ background: {c['bone']}; width: 8px; margin: -7px 0; border-radius: 1px;
    border: 1px solid {c['inset']}; }}
QSlider::handle:horizontal:hover {{ background: {c['bone_hi']}; }}
QProgressBar {{ background: {c['inset']}; border: 1px solid {c['rule']}; border-radius: {RADIUS['key']}px;
    text-align: center; color: {c['bone']}; font-family: {mono}; font-size: {SIZE['small']}pt; max-height: 12px; }}
QProgressBar::chunk {{ background: {c['amber']}; }}

/* lists, trees, tables: amber index bar on the selected row */
QListView, QListWidget, QTreeView, QTreeWidget, QTableView, QTableWidget {{
    background: {c['inset']}; alternate-background-color: {c['panel']}; border: 1px solid {c['rule']};
    border-radius: {RADIUS['key']}px; outline: none; gridline-color: {c['rule']}; }}
QListView::item, QTreeView::item {{ padding: 3px 4px; border-left: 3px solid transparent; }}
QListView::item:hover, QTreeView::item:hover {{ background: {c['panel']}; }}
QListView::item:selected, QTreeView::item:selected, QTableView::item:selected {{
    background: {c['petrol']}; color: {c['bone_hi']}; border-left: 3px solid {c['amber']}; }}
QHeaderView::section {{ background: {c['panel']}; color: {c['label']}; border: none;
    border-right: 1px solid {c['rule']}; border-bottom: 1px solid {c['rule']}; padding: 3px 6px;
    font-family: {plate}; font-size: {SIZE['label']}pt; font-weight: 600; }}

/* tabs: an amber line across the open one */
QTabWidget::pane {{ border: 1px solid {c['rule']}; border-radius: {RADIUS['panel']}px; background: {c['panel']}; top: -1px; }}
QTabBar::tab {{ background: {c['room']}; color: {c['label']}; border: 1px solid {c['rule']}; border-bottom: none;
    border-top: 3px solid transparent; padding: 4px 14px; margin-right: 2px;
    font-family: {plate}; font-size: {SIZE['label'] + 1}pt; font-weight: 600; letter-spacing: 1px; }}
QTabBar::tab:selected {{ background: {c['panel']}; color: {c['bone_hi']}; border-top: 3px solid {c['amber']}; }}
QTabBar::tab:hover:!selected {{ color: {c['bone']}; }}

/* menus */
QMenuBar {{ background: {c['room']}; border-bottom: 1px solid {c['rule']}; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: {c['panel']}; color: {c['amber']}; }}
QMenu {{ background: {c['panel']}; border: 1px solid {c['rule']}; padding: 3px; }}
QMenu::item {{ padding: 4px 22px 4px 18px; border-left: 3px solid transparent; }}
QMenu::item:selected {{ background: {c['petrol']}; color: {c['bone_hi']}; border-left: 3px solid {c['amber']}; }}
QMenu::item:disabled {{ color: {c['dim']}; }}
QMenu::separator {{ height: 1px; background: {c['rule']}; margin: 3px 6px; }}

/* frame furniture */
QStatusBar {{ background: {c['inset']}; border-top: 1px solid {c['rule']}; color: {c['amber']}; font-family: {mono}; }}
QStatusBar QLabel {{ color: {c['amber']}; font-family: {mono}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: {c['room']}; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: {c['room']}; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {c['raised']}; border: 1px solid {c['rule']}; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {c['raised_hi']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QSplitter::handle {{ background: {c['room']}; }}
QSplitter::handle:hover {{ background: {c['rule']}; }}
QDockWidget::title {{ background: {c['panel']}; padding: 4px; border-bottom: 1px solid {c['rule']}; }}
QDialogButtonBox QPushButton {{ min-width: 72px; }}
"""


def palette(c: dict = C):
    from PySide6.QtGui import QColor, QPalette
    pal = QPalette()
    roles = (
        (QPalette.Window, c["room"]), (QPalette.WindowText, c["bone"]), (QPalette.Base, c["inset"]),
        (QPalette.AlternateBase, c["panel"]), (QPalette.Text, c["bone"]), (QPalette.Button, c["raised"]),
        (QPalette.ButtonText, c["bone"]), (QPalette.BrightText, c["bone_hi"]), (QPalette.Highlight, c["petrol"]),
        (QPalette.HighlightedText, c["bone_hi"]), (QPalette.ToolTipBase, c["panel"]),
        (QPalette.ToolTipText, c["bone"]), (QPalette.PlaceholderText, c["dim"]), (QPalette.Link, c["amber"]),
        (QPalette.LinkVisited, c["amber"]), (QPalette.Light, c["raised_hi"]), (QPalette.Midlight, c["raised"]),
        (QPalette.Mid, c["rule"]), (QPalette.Dark, c["inset"]), (QPalette.Shadow, "#000000"),
    )
    for role, col in roles:
        pal.setColor(role, QColor(col))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor(c["dim"]))
    return pal


def font(kind: str = "text", size: float | None = None, bold: bool = False):
    """A QFont from one of the three families: 'nameplate', 'text' or 'mono'."""
    from PySide6.QtGui import QFont
    names = {"nameplate": NAMEPLATE, "text": TEXT, "mono": MONO}[kind]
    f = QFont()
    f.setFamilies(names)
    f.setPointSizeF(size or SIZE["heading" if kind == "nameplate" else "text"])
    if bold:
        f.setWeight(QFont.DemiBold)
    if kind == "nameplate":
        f.setLetterSpacing(QFont.AbsoluteSpacing, 1.0)
    if kind == "mono":
        f.setStyleHint(QFont.Monospace)
    return f


def apply(app, extra_qss: str = "", c: dict = C) -> None:
    """Fusion style, the PETREL palette and fonts, and the base stylesheet plus the app's own rules."""
    from PySide6.QtWidgets import QStyleFactory
    app.setStyle(QStyleFactory.create("Fusion"))
    app.setPalette(palette(c))
    app.setFont(font("text"))
    app.setStyleSheet(qss(c) + "\n" + extra_qss)


def restyle(widget) -> None:
    """Re-read the stylesheet after changing a dynamic property such as a lamp's state."""
    st = widget.style()
    st.unpolish(widget)
    st.polish(widget)
    widget.update()


def set_lamp(widget, state: str) -> None:
    widget.setProperty("state", state)
    restyle(widget)


# ----------------------------------------------------------------------------- marks
def tri_mark(painter, x: float, y: float, size: float, color: str | None = None) -> None:
    """The amber index triangle (apex up), centred on x, y, as used before section titles."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QBrush, QColor, QPolygonF
    painter.save()
    painter.setPen(Qt.NoPen)
    painter.setBrush(QBrush(QColor(color or C["amber"])))
    painter.drawPolygon(QPolygonF([QPointF(x, y - size * 0.58), QPointF(x + size / 2, y + size * 0.29),
                                   QPointF(x - size / 2, y + size * 0.29)]))
    painter.restore()


# The PETREL insignia (triangle, crescent sail, speed line), with {ink} for its colour.
INSIGNIA_SVG = None  # filled in below so the long path stays out of the way


def insignia_svg(ink: str = C["bone"]) -> str:
    return INSIGNIA_SVG.replace("#ECE6D6", ink)


def insignia_pixmap(height: int, ink: str = C["bone"]):
    """The insignia rendered at a given height in pixels (keeps its proportions)."""
    from PySide6.QtCore import QByteArray, QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF
    w = round(height * 1513 / 1314)
    pm = QPixmap(w, height)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    try:
        from PySide6.QtSvg import QSvgRenderer
        QSvgRenderer(QByteArray(insignia_svg(ink).encode())).render(p, QRectF(0, 0, w, height))
    except ImportError:
        # Builds without QtSvg (TubeCam's Windows app): the triangle and speed line alone.
        lw = max(1.0, height * 0.055)
        p.setPen(QPen(QColor(ink), lw))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(QPolygonF([QPointF(w / 2, lw), QPointF(w - lw, height - lw), QPointF(lw, height - lw)]))
        p.drawLine(QPointF(w * 0.02, height * 0.80), QPointF(w * 0.80, height * 0.76))
    p.end()
    return pm


def app_icon(glyph_painter=None, size: int = 256):
    """An app icon in the PETREL badge style: a petrol enamel triangle with a bone rim, an amber
    gusset at the apex, and the app's own glyph drawn inside by glyph_painter(painter, rect)."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QPolygonF
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 128
    tri = QPolygonF([QPointF(64 * s, 8 * s), QPointF(122 * s, 114 * s), QPointF(6 * s, 114 * s)])
    p.setPen(QPen(QColor(C["bone"]), 5 * s))
    p.setBrush(QBrush(QColor(C["petrol"])))
    p.drawPolygon(tri)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(QColor(C["amber"])))
    p.drawPolygon(QPolygonF([QPointF(64 * s, 8 * s), QPointF(71 * s, 21 * s), QPointF(57 * s, 21 * s)]))
    p.setBrush(QBrush(QColor(C["amber"])))
    p.drawRect(QRectF(14 * s, 110 * s, 26 * s, 4 * s))
    if glyph_painter:
        glyph_painter(p, QRectF(36 * s, 50 * s, 56 * s, 54 * s))
    p.end()
    return pm


INSIGNIA_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="243 188 1513 1314"><defs><mask id="k" maskUnits="userSpaceOnUse" x="0" y="0" width="2000" height="2000"><rect width="2000" height="2000" fill="#fff"/><path d="M570.0 379.0 L571.0 380.5 L598.0 389.5 L625.0 400.5 L641.5 408.0 L679.5 427.5 L705.0 442.5 L732.5 460.5 L773.5 491.5 L802.0 516.5 L811.0 526.0 L815.0 528.5 L819.5 534.5 L833.0 548.0 L851.0 569.0 L867.5 590.5 L883.0 613.5 L897.5 638.5 L907.5 658.5 L925.0 702.0 L934.5 732.0 L942.5 763.0 L951.0 805.5 L955.0 831.5 L959.5 871.5 L963.5 938.5 L963.0 1019.0 L958.5 1084.5 L955.0 1115.0 L949.5 1147.5 L1035.5 1145.5 L1053.5 1146.0 L1047.5 1156.5 L945.5 1160.0 L936.0 1180.5 L1077.5 1176.0 L1078.0 1177.0 L1072.5 1185.5 L1081.0 1185.5 L1258.5 1174.0 L1258.5 1173.0 L1199.5 1172.5 L1203.0 1150.5 L1205.0 1120.5 L1205.0 1064.0 L1202.5 1022.0 L1198.5 984.0 L1191.5 938.0 L1182.0 892.0 L1171.5 851.5 L1158.0 809.0 L1143.5 770.5 L1129.5 738.5 L1111.5 702.5 L1095.0 673.5 L1072.5 638.5 L1051.5 609.5 L1025.0 577.0 L1004.5 554.5 L976.5 527.0 L947.0 501.5 L927.0 486.0 L896.0 464.5 L870.0 448.5 L863.0 445.5 L859.0 442.0 L857.5 442.0 L816.5 421.5 L792.5 411.5 L760.0 400.0 L732.5 392.0 L694.0 383.5 L668.0 379.5 L634.0 376.5 L595.0 376.5Z" fill="#000" stroke="#000" stroke-width="84" stroke-linejoin="round"/><path d="M402.5 1229.5 L263.0 1238.0 L263.0 1241.0 L395.0 1243.5Z M1480.5 1258.5 L1480.5 1257.5 L1349.5 1173.0 L1258.0 1173.0 L1072.5 1185.0 L1071.0 1186.5 L761.5 1206.5 L740.0 1206.5 L711.5 1208.5 L711.0 1209.5 L612.5 1216.0 L601.0 1215.5 L562.5 1218.0 L558.5 1219.5 L425.5 1227.5 L422.0 1228.5 L414.0 1242.5 L414.0 1244.0 L553.0 1246.0 L553.5 1247.5 L558.5 1248.0 L596.0 1248.0 L597.0 1246.5 L699.5 1248.0 L701.5 1248.5 L702.0 1249.5 L728.0 1250.0 L766.5 1249.0 L1024.5 1253.5Z" fill="#000" stroke="#000" stroke-width="60" stroke-linejoin="round"/></mask></defs><path d="M1000 268L286 1473L1713 1473Z" fill="none" stroke="#ECE6D6" stroke-width="70" stroke-linejoin="miter" mask="url(#k)"/><path d="M570.0 379.0 L571.0 380.5 L598.0 389.5 L625.0 400.5 L641.5 408.0 L679.5 427.5 L705.0 442.5 L732.5 460.5 L773.5 491.5 L802.0 516.5 L811.0 526.0 L815.0 528.5 L819.5 534.5 L833.0 548.0 L851.0 569.0 L867.5 590.5 L883.0 613.5 L897.5 638.5 L907.5 658.5 L925.0 702.0 L934.5 732.0 L942.5 763.0 L951.0 805.5 L955.0 831.5 L959.5 871.5 L963.5 938.5 L963.0 1019.0 L958.5 1084.5 L955.0 1115.0 L949.5 1147.5 L1035.5 1145.5 L1053.5 1146.0 L1047.5 1156.5 L945.5 1160.0 L936.0 1180.5 L1077.5 1176.0 L1078.0 1177.0 L1072.5 1185.5 L1081.0 1185.5 L1258.5 1174.0 L1258.5 1173.0 L1199.5 1172.5 L1203.0 1150.5 L1205.0 1120.5 L1205.0 1064.0 L1202.5 1022.0 L1198.5 984.0 L1191.5 938.0 L1182.0 892.0 L1171.5 851.5 L1158.0 809.0 L1143.5 770.5 L1129.5 738.5 L1111.5 702.5 L1095.0 673.5 L1072.5 638.5 L1051.5 609.5 L1025.0 577.0 L1004.5 554.5 L976.5 527.0 L947.0 501.5 L927.0 486.0 L896.0 464.5 L870.0 448.5 L863.0 445.5 L859.0 442.0 L857.5 442.0 L816.5 421.5 L792.5 411.5 L760.0 400.0 L732.5 392.0 L694.0 383.5 L668.0 379.5 L634.0 376.5 L595.0 376.5Z" fill="#ECE6D6" stroke="#ECE6D6" stroke-width="24" stroke-linejoin="round"/><path d="M402.5 1229.5 L263.0 1238.0 L263.0 1241.0 L395.0 1243.5Z M1480.5 1258.5 L1480.5 1257.5 L1349.5 1173.0 L1258.0 1173.0 L1072.5 1185.0 L1071.0 1186.5 L761.5 1206.5 L740.0 1206.5 L711.5 1208.5 L711.0 1209.5 L612.5 1216.0 L601.0 1215.5 L562.5 1218.0 L558.5 1219.5 L425.5 1227.5 L422.0 1228.5 L414.0 1242.5 L414.0 1244.0 L553.0 1246.0 L553.5 1247.5 L558.5 1248.0 L596.0 1248.0 L597.0 1246.5 L699.5 1248.0 L701.5 1248.5 L702.0 1249.5 L728.0 1250.0 L766.5 1249.0 L1024.5 1253.5Z" fill="#ECE6D6" stroke="#ECE6D6" stroke-width="8" stroke-linejoin="round"/></svg>'
)
