"""PETREL design language for Qt (PySide6) apps.

One file, copied as-is into each app (SketchCAD, TubeCam desktop). The source of truth is
linux-customization/design-language/; change it there and copy it out again.

    import petrel_qt as P
    P.apply(app, extra_qss=MY_RULES)        # palette, fonts, base stylesheet
    P.C["amber"]                            # a colour token
    P.nameplate("Camera control", "Камера")  # 'CAMERA CONTROL · КАМЕРА'
    P.Grain(window)                         # the matte enamel grain over a window
    P.Knurl()                               # a knurled hairline divider
    P.Journal()                             # timestamped operations log (journal.add("Built", "go"))
    P.draw_rulers(painter, view_rect, map_fn)  # millimetre-style ruler ticks on a canvas edge

Object names the base stylesheet knows (setObjectName):
    QFrame#panel      an enamelled panel          QFrame#bezel     a screen surround
    QLabel#plate      engraved nameplate          QLabel#note      help text
    QLabel#readout    amber value in a window     QLabel#status    the status line
    QLabel#brand      the app's name in the header
    QPushButton#primary  the one command of a view (red key)
    QPushButton#danger   a destructive command (red outline)
    QLabel#section    turquoise section label (02 · EXTRUDE · ВЫДАВЛИВАНИЕ)
    QLabel#kbd        a keyboard chip (L, ⌘B) beside a tool or command
    QLabel#big        the one big amber value of a panel
    QToolButton#home  the Petrel logo at the top left (P.home_button)
    QToolBar#rail     the vertical tool rail on the left
    QLabel#lamp       an annunciator lamp; set the dynamic property "state" to
                      off / go / amber / caution / alarm and call P.restyle(widget)
"""

from __future__ import annotations

VERSION = "2.0"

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
    petrol="#1B5153",     # the brand colour: insignia ground
    petrol_hi="#2F6A6C",
    cockpit="#4FA6A8",    # MiG-cockpit turquoise: where you are (open tab, selected row, rulers, section labels)
    cockpit_hi="#7FC4C2", # turquoise lettering: section labels, ruler numbers, journal times
    cockpit_glass="#143334",  # behind a selected row or the active tool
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
    cockpit="#1F6E70", cockpit_hi="#1F6266", cockpit_glass="#D3E6E3",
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
QLabel#plate {{ font-family: {plate}; font-size: {SIZE['label']}pt; font-weight: 600; color: {c['cockpit_hi']};
                letter-spacing: 1px; padding: 1px 0 3px 0; }}
QLabel#brand {{ font-family: {plate}; font-size: {SIZE['brand']}pt; font-weight: 700; color: {c['bone_hi']};
                letter-spacing: 3px; }}
QLabel#note {{ color: {c['label']}; }}
QLabel#section {{ font-family: {plate}; font-size: {SIZE['label']}pt; font-weight: 600; color: {c['cockpit_hi']};
                  letter-spacing: 1px; }}
QLabel#kbd {{ font-family: {mono}; font-size: {SIZE['small']}pt; color: {c['label']}; border: 1px solid {c['rule_hi']};
              border-bottom: 2px solid {c['rule_hi']}; border-radius: 2px; padding: 0 4px; }}
QLabel#big {{ font-family: {mono}; font-size: 26pt; color: {c['amber']}; }}
QToolButton#home {{ background: transparent; border: none; padding: 4px; }}
QToolButton#home:hover {{ background: {c['cockpit_glass']}; }}
QToolButton#home::menu-indicator {{ image: none; width: 0; }}
QToolBar#rail {{ background: {c['inset']}; border: none; border-right: 1px solid {c['rule']}; padding: 6px 0; spacing: 2px; }}
QToolBar#rail QToolButton {{ background: transparent; border: none; border-left: 3px solid transparent; border-radius: 0;
    padding: 6px 4px; min-width: 56px; color: {c['label']}; font-size: {SIZE['small']}pt; }}
QToolBar#rail QToolButton:hover {{ color: {c['bone']}; background: {c['panel']}; }}
QToolBar#rail QToolButton:checked {{ background: {c['cockpit_glass']}; color: {c['amber']};
    border-left: 3px solid {c['cockpit']}; }}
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
    selection-background-color: {c['cockpit_glass']}; selection-color: {c['bone_hi']}; }}
QSpinBox, QDoubleSpinBox {{ font-family: {mono}; color: {c['amber']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: {c['amber']}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {c['dim']}; }}
QComboBox QAbstractItemView {{ background: {c['panel']}; border: 1px solid {c['rule']};
    selection-background-color: {c['cockpit_glass']}; selection-color: {c['amber']}; outline: none; }}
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

/* lists, trees, tables: turquoise index bar on the selected row */
QListView, QListWidget, QTreeView, QTreeWidget, QTableView, QTableWidget {{
    background: {c['inset']}; alternate-background-color: {c['panel']}; border: 1px solid {c['rule']};
    border-radius: {RADIUS['key']}px; outline: none; gridline-color: {c['rule']}; }}
QListView::item, QTreeView::item {{ padding: 3px 4px; border-left: 3px solid transparent; }}
QListView::item:hover, QTreeView::item:hover {{ background: {c['panel']}; }}
QListView::item:selected, QTreeView::item:selected, QTableView::item:selected {{
    background: {c['cockpit_glass']}; color: {c['bone_hi']}; border-left: 3px solid {c['cockpit']}; }}
QHeaderView::section {{ background: {c['panel']}; color: {c['label']}; border: none;
    border-right: 1px solid {c['rule']}; border-bottom: 1px solid {c['rule']}; padding: 3px 6px;
    font-family: {plate}; font-size: {SIZE['label']}pt; font-weight: 600; }}

/* tabs: a turquoise line across the open one */
QTabWidget::pane {{ border: 1px solid {c['rule']}; border-radius: {RADIUS['panel']}px; background: {c['panel']}; top: -1px; }}
QTabBar::tab {{ background: {c['room']}; color: {c['label']}; border: 1px solid {c['rule']}; border-bottom: none;
    border-top: 3px solid transparent; padding: 4px 14px; margin-right: 2px;
    font-family: {plate}; font-size: {SIZE['label'] + 1}pt; font-weight: 600; letter-spacing: 1px; }}
QTabBar::tab:selected {{ background: {c['panel']}; color: {c['bone_hi']}; border-top: 3px solid {c['cockpit']}; }}
QTabBar::tab:hover:!selected {{ color: {c['bone']}; }}

/* menus */
QMenuBar {{ background: {c['room']}; border-bottom: 1px solid {c['rule']}; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: {c['cockpit_glass']}; color: {c['bone_hi']}; }}
QMenu {{ background: {c['panel']}; border: 1px solid {c['rule']}; padding: 3px; }}
QMenu::item {{ padding: 4px 22px 4px 18px; border-left: 3px solid transparent; }}
QMenu::item:selected {{ background: {c['cockpit_glass']}; color: {c['bone_hi']}; border-left: 3px solid {c['cockpit']}; }}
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
        (QPalette.ButtonText, c["bone"]), (QPalette.BrightText, c["bone_hi"]), (QPalette.Highlight, c["cockpit_glass"]),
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



# ----------------------------------------------------------------------------- the Petrel logo
# The full logo (triangle, crescent sail, speed line and the PETREL wordmark) as one even-odd path
# in logo units (viewBox 243 188 1513 1314). Drawn with QPainterPath, so it needs no QtSvg.
LOGO_VIEWBOX = (243, 188, 1513, 1314)
LOGO_PATH = "M1370 1288 L1368 1296 L1382 1296 L1385 1298 L1388 1300 L1388 1306 L1358 1416 L1357 1420 L1353 1422 L1348 1424 L1339 1424 L1336 1432 L1458 1432 L1472 1383 L1464 1383 L1458 1395 L1450 1406 L1442 1414 L1431 1420 L1421 1423 L1394 1423 L1392 1422 L1388 1418 L1390 1410 L1418 1303 L1423 1298 L1426 1296 L1442 1296 L1444 1288Z M1210 1288 L1208 1296 L1226 1297 L1230 1300 L1230 1305 L1200 1417 L1198 1419 L1194 1422 L1182 1424 L1180 1432 L1304 1432 L1320 1382 L1311 1382 L1306 1394 L1298 1404 L1290 1413 L1278 1420 L1262 1423 L1236 1423 L1231 1420 L1230 1416 L1244 1362 L1245 1362 L1258 1362 L1266 1366 L1269 1370 L1272 1376 L1272 1386 L1270 1393 L1278 1393 L1296 1328 L1288 1328 L1281 1340 L1273 1348 L1268 1351 L1262 1352 L1248 1353 L1247 1351 L1261 1301 L1266 1296 L1296 1296 L1305 1300 L1312 1307 L1315 1314 L1316 1328 L1314 1334 L1322 1334 L1333 1288Z M1040 1288 L1038 1296 L1057 1297 L1060 1300 L1060 1306 L1031 1416 L1029 1420 L1025 1422 L1012 1424 L1010 1432 L1082 1432 L1083 1424 L1066 1423 L1064 1422 L1061 1418 L1075 1363 L1076 1361 L1090 1361 L1098 1362 L1103 1364 L1108 1370 L1110 1376 L1110 1386 L1108 1401 L1108 1413 L1110 1422 L1116 1428 L1122 1432 L1126 1432 L1138 1432 L1143 1431 L1151 1426 L1160 1416 L1164 1406 L1158 1405 L1155 1410 L1148 1418 L1144 1420 L1142 1420 L1138 1416 L1136 1388 L1135 1380 L1132 1374 L1130 1370 L1123 1364 L1110 1359 L1112 1358 L1128 1357 L1141 1354 L1154 1347 L1160 1341 L1165 1332 L1166 1319 L1165 1311 L1160 1301 L1154 1296 L1146 1292 L1138 1289 L1132 1288Z M1131 1303 L1134 1308 L1136 1314 L1135 1325 L1131 1336 L1124 1344 L1116 1349 L1106 1352 L1078 1352 L1090 1304 L1092 1300 L1095 1298 L1101 1296 L1118 1296 L1124 1298Z M898 1288 L878 1340 L886 1340 L894 1326 L902 1314 L910 1304 L918 1299 L924 1296 L933 1296 L938 1300 L938 1306 L908 1416 L904 1421 L900 1423 L884 1424 L882 1432 L959 1432 L961 1424 L948 1424 L942 1422 L940 1420 L938 1418 L938 1414 L968 1302 L972 1298 L976 1296 L986 1296 L994 1300 L999 1306 L1001 1313 L1001 1326 L998 1340 L1007 1340 L1020 1288Z M734 1288 L732 1296 L750 1297 L754 1300 L754 1306 L724 1418 L722 1420 L718 1422 L706 1424 L704 1432 L828 1432 L844 1382 L836 1382 L830 1393 L824 1404 L815 1412 L803 1419 L795 1422 L786 1423 L760 1423 L755 1420 L754 1414 L769 1362 L782 1362 L789 1365 L793 1369 L796 1375 L796 1387 L794 1393 L802 1393 L820 1328 L812 1328 L804 1342 L796 1350 L786 1352 L772 1353 L771 1352 L783 1306 L786 1300 L788 1298 L791 1296 L820 1296 L829 1300 L836 1308 L840 1315 L840 1324 L838 1334 L846 1334 L857 1288Z M570 380 L598 389 L634 404 L668 420 L706 442 L738 464 L766 484 L787 502 L811 524 L404 1228 L402 1230 L264 1238 L264 1241 L381 1242 L396 1244 L252 1492 L1747 1492 L1000 198 L858 442 L827 427 L792 412 L753 398 L716 388 L672 380 L634 377 L596 377Z M585 1286 L596 1246 L701 1248 L702 1248 L696 1260 L684 1272 L674 1278 L658 1285 L646 1288 L630 1290 L610 1290 L587 1288Z M604 1216 L616 1170 L618 1166 L623 1161 L626 1160 L638 1158 L658 1158 L674 1160 L687 1163 L695 1167 L702 1172 L707 1180 L710 1188 L712 1203 L712 1210Z M820 534 L847 563 L868 590 L884 613 L898 638 L910 664 L926 702 L936 735 L947 781 L954 821 L959 860 L962 904 L964 938 L964 1004 L962 1047 L956 1108 L950 1147 L1035 1145 L1055 1146 L1048 1157 L946 1160 L936 1180 L1070 1176 L1080 1176 L1072 1187 L756 1207 L751 1190 L746 1179 L740 1172 L734 1165 L723 1158 L704 1150 L689 1146 L664 1144 L535 1144 L532 1158 L562 1158 L570 1160 L574 1166 L574 1173 L561 1220 L420 1228 L420 1228Z M1000 224 L1003 228 L1724 1478 L1724 1479 L275 1478 L412 1243 L544 1245 L554 1246 L511 1406 L506 1412 L500 1416 L492 1418 L473 1418 L470 1432 L594 1432 L597 1418 L565 1417 L558 1414 L555 1410 L554 1408 L554 1403 L582 1302 L588 1301 L611 1303 L644 1303 L669 1300 L688 1296 L703 1290 L714 1284 L728 1276 L741 1262 L749 1248 L1483 1260 L1349 1174 L1199 1173 L1202 1154 L1204 1130 L1204 1064 L1202 1017 L1194 960 L1184 904 L1171 852 L1152 796 L1132 746 L1108 698 L1081 652 L1051 610 L1021 574 L984 535 L946 502 L909 474 L870 449Z"


def _svg_path(d: str):
    """A QPainterPath from an SVG path that uses only M, L, C and Z (absolute)."""
    import re
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPainterPath
    path = QPainterPath()
    path.setFillRule(Qt.OddEvenFill)
    for cmd, args in re.findall(r"([MLCZ])([^MLCZ]*)", d):
        n = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", args)]
        if cmd == "M":
            path.moveTo(n[0], n[1])
            for i in range(2, len(n), 2):
                path.lineTo(n[i], n[i + 1])
        elif cmd == "L":
            for i in range(0, len(n), 2):
                path.lineTo(n[i], n[i + 1])
        elif cmd == "C":
            for i in range(0, len(n), 6):
                path.cubicTo(*n[i:i + 6])
        else:
            path.closeSubpath()
    return path


def logo_svg(ink: str = C["bone"]) -> str:
    x, y, w, h = LOGO_VIEWBOX
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x} {y} {w} {h}">'
            f'<path fill="{ink}" fill-rule="evenodd" d="{LOGO_PATH}"/></svg>')


def logo_pixmap(height: int, ink: str = C["bone"], ratio: float = 2.0):
    """The Petrel logo at a given height in pixels, drawn at ratio x for sharp HiDPI screens."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPainter, QPixmap
    x, y, w, h = LOGO_VIEWBOX
    width = round(height * w / h)
    pm = QPixmap(round(width * ratio), round(height * ratio))
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(height / h, height / h)
    p.translate(-x, -y)
    p.fillPath(_svg_path(LOGO_PATH), QColor(ink))
    p.end()
    return pm


def home_button(parent=None, height: int = 40, menu=None, on_click=None):
    """The Petrel logo as the home key at the top left. Give it a menu (recent files) or a click."""
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QToolButton
    b = QToolButton(parent)
    b.setObjectName("home")
    b.setIcon(QIcon(logo_pixmap(height)))
    b.setIconSize(QSize(round(height * LOGO_VIEWBOX[2] / LOGO_VIEWBOX[3]), height))
    b.setFixedSize(round(height * LOGO_VIEWBOX[2] / LOGO_VIEWBOX[3]) + 12, height + 8)
    b.setToolTip("Petrel")
    b.setAccessibleName("Petrel home")
    if menu is not None:
        b.setMenu(menu)
        b.setPopupMode(QToolButton.InstantPopup)
    if on_click:
        b.clicked.connect(on_click)
    return b


# ----------------------------------------------------------------------------- texture and instruments
def grain_tile(size: int = 160, strength: int = 10, seed: int = 7):
    """A tile of fine, warm noise: the matte enamel grain laid over every PETREL window."""
    import random
    from PySide6.QtGui import QColor, QImage
    rnd = random.Random(seed)
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    for yy in range(size):
        for xx in range(size):
            a = rnd.randint(0, strength)
            if a:
                light = rnd.random() < 0.5
                img.setPixelColor(xx, yy, QColor(255, 250, 235, a) if light else QColor(0, 0, 0, a))
    return img


def Grain(host, strength: int = 10):
    """Lay the grain over a widget (a window's central widget). It ignores the mouse and
    follows the widget's size. Returns the overlay."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QBrush, QPainter, QPixmap
    from PySide6.QtWidgets import QWidget

    class _Grain(QWidget):
        def __init__(self, h):
            super().__init__(h)
            self.setAttribute(Qt.WA_TransparentForMouseEvents)
            self.setAttribute(Qt.WA_NoSystemBackground)
            self._brush = QBrush(QPixmap.fromImage(grain_tile(strength=strength)))
            h.installEventFilter(self)
            self.setGeometry(h.rect())
            self.raise_()

        def eventFilter(self, obj, ev):
            if obj is self.parent() and ev.type() in (QEvent.Resize, QEvent.ChildAdded, QEvent.Show):
                self.setGeometry(obj.rect())
                self.raise_()
            return False

        def paintEvent(self, ev):
            QPainter(self).fillRect(self.rect(), self._brush)

    return _Grain(host)


def Knurl(parent=None):
    """A knurled hairline divider: two sets of fine diagonal lines, 6 px tall."""
    from PySide6.QtGui import QColor, QPainter, QPen
    from PySide6.QtWidgets import QSizePolicy, QWidget

    class _Knurl(QWidget):
        def paintEvent(self, ev):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor(C["rule"]), 1))
            h = self.height()
            for xx in range(-h, self.width() + h, 4):
                p.drawLine(xx, h, round(xx + h * 0.58), 0)
                p.drawLine(xx, 0, round(xx + h * 0.58), h)

    k = _Knurl(parent)
    k.setFixedHeight(6)
    k.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return k


def kbd(text: str, parent=None):
    """A keyboard chip: P.kbd('L'), P.kbd('Ctrl+B')."""
    from PySide6.QtWidgets import QLabel
    lab = QLabel(text, parent)
    lab.setObjectName("kbd")
    return lab


def with_key(label: str, shortcut: str | None) -> str:
    """A tool's text with its key after it, for rail buttons: 'Line  L'."""
    return f"{label}\u2003{shortcut}" if shortcut else label


def section(en: str, ru: str | None = None, number: str | None = None, parent=None):
    """A turquoise section label: '02 · EXTRUDE · ВЫДАВЛИВАНИЕ'."""
    from PySide6.QtWidgets import QLabel
    text = nameplate(en, ru)
    lab = QLabel(f"{number} · {text}" if number else text, parent)
    lab.setObjectName("section")
    return lab


def Journal(parent=None, limit: int = 200):
    """The operations journal: timestamped lines, newest at the bottom.
    journal.add(text, state): state '' (plain), 'go' (done), 'live' (in progress) or 'alarm' (failed)."""
    import time
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QListWidget, QListWidgetItem

    class _Journal(QListWidget):
        def add(self, text: str, state: str = ""):
            text = " ".join(str(text).split())
            if not text:
                return
            if self.count() and self.item(self.count() - 1).data(Qt.UserRole) == text:
                return
            mark = {"go": "  ✓", "live": "  …", "alarm": "  !"}.get(state, "")
            item = QListWidgetItem(time.strftime("%H:%M") + "  " + text + mark)
            item.setData(Qt.UserRole, text)
            item.setForeground(QColor({"live": C["amber"], "alarm": C["alarm"]}.get(state, C["bone"])))
            item.setFlags(Qt.ItemIsEnabled)
            self.addItem(item)
            while self.count() > limit:
                self.takeItem(0)
            self.scrollToBottom()

    j = _Journal(parent)
    j.setObjectName("journal")
    j.setFont(font("mono", SIZE["small"]))
    j.setFocusPolicy(Qt.NoFocus)
    j.setWordWrap(True)
    j.setStyleSheet("QListWidget#journal { background: transparent; border: none; }"
                    "QListWidget#journal::item { padding: 1px 2px; border: none; }")
    return j


def journal_state(text: str) -> str:
    """Guess a journal state from a status message: done, in progress or failed."""
    t = text.lower()
    if any(w in t for w in ("fail", "error", "stopped", "could not", "can't", "problem")):
        return "alarm"
    if t.rstrip().endswith(("…", "...")) or t.startswith(("building", "rendering", "exporting", "recording")):
        return "live"
    if any(w in t for w in ("saved", "done", "built", "exported", "applied", "finished", "ready")):
        return "go"
    return ""


def draw_rulers(painter, rect, to_scene, unit: str = "px", band: int = 20, axes=None) -> None:
    """Milled ruler ticks along the top and left edges of a canvas, in scene units.
    rect is the viewport rect; to_scene maps a viewport QPoint to the scene (QGraphicsView.mapToScene).
    axes: for a unit other than scene units, ((from_scene, to_scene_pos), (same for y)): functions
    between a scene position along that axis and the unit. The unit may run either way.
    Call it from drawForeground."""
    import math
    from PySide6.QtCore import QPoint, QRectF, Qt
    from PySide6.QtGui import QColor, QPainter, QPen
    tl = to_scene(QPoint(rect.left(), rect.top()))
    br = to_scene(QPoint(rect.right(), rect.bottom()))
    span = br.x() - tl.x()
    if span <= 0 or rect.width() <= band or rect.height() <= band:
        return
    painter.save()
    painter.resetTransform()
    painter.setRenderHint(QPainter.Antialiasing, False)
    painter.fillRect(QRectF(rect.left(), rect.top(), rect.width(), band), QColor(C["room"]))
    painter.fillRect(QRectF(rect.left(), rect.top(), band, rect.height()), QColor(C["room"]))
    painter.setFont(font("mono", SIZE["small"] - 1))
    for axis in (0, 1):
        a0, a1 = (tl.x(), br.x()) if axis == 0 else (tl.y(), br.y())
        length = rect.width() if axis == 0 else rect.height()
        s0, s1 = a0, a1
        if axes:
            a0, a1 = sorted((axes[axis][0](s0), axes[axis][0](s1)))
        raw = (a1 - a0) / length * 80                  # a labelled tick every ~80 px
        if not raw > 0:
            continue
        mag = 10 ** math.floor(math.log10(raw))
        major = next(m * mag for m in (1, 2, 5, 10, 20) if m * mag >= raw)
        minor = major / 10
        k = math.floor(a0 / minor)
        while k * minor <= a1 and k < math.floor(a0 / minor) + 4000:
            v = k * minor
            if axes:
                pos = int((axes[axis][1](v) - s0) / (s1 - s0) * length)
            else:
                pos = int((v - a0) / (a1 - a0) * length)
            is_major = k % 10 == 0
            tick = 10 if is_major else (7 if k % 5 == 0 else 4)
            k += 1
            if pos <= band:
                continue
            painter.setPen(QPen(QColor(C["cockpit"] if is_major else C["rule_hi"]), 1))
            if axis == 0:
                x = rect.left() + pos
                painter.drawLine(x, rect.top() + band - tick, x, rect.top() + band)
                if is_major:
                    painter.setPen(QColor(C["cockpit_hi"]))
                    painter.drawText(x + 3, rect.top() + 10, f"{v:g}")
            else:
                y = rect.top() + pos
                painter.drawLine(rect.left() + band - tick, y, rect.left() + band, y)
                if is_major:
                    painter.setPen(QColor(C["cockpit_hi"]))
                    painter.save()
                    painter.translate(rect.left() + 10, y - 3)
                    painter.rotate(-90)
                    painter.drawText(0, 0, f"{v:g}")
                    painter.restore()
    painter.setPen(QPen(QColor(C["rule"]), 1))
    painter.drawLine(rect.left() + band, rect.top() + band, rect.right(), rect.top() + band)
    painter.drawLine(rect.left() + band, rect.top() + band, rect.left() + band, rect.bottom())
    painter.setPen(QColor(C["dim"]))
    painter.drawText(QRectF(rect.left(), rect.top(), band, band), Qt.AlignCenter, unit)
    painter.restore()
