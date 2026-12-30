"""A dimensioned drawing sheet of the finished model: front, top and right side views plus a 3/4
view, hidden lines dashed, overall sizes and round features marked, on standard paper at a standard
scale. PDF and SVG are drawn at that scale (print at 100 %); DXF is 1:1 in millimetres."""
from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field

import cadquery as cq
import numpy as np

PAPERS = {"A4": (297, 210), "A3": (420, 297), "A2": (594, 420), "Letter": (279.4, 215.9), "Tabloid": (431.8, 279.4)}
SCALES = (100, 50, 20, 10, 5, 4, 3, 2, 1.5, 1, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10, 1 / 20, 1 / 25, 1 / 50, 1 / 100,
          1 / 200, 1 / 500, 1 / 1000)
# view: (image right, image up) in model axes; third-angle layout
VIEWS = {"front": ((1, 0, 0), (0, 0, 1)), "top": ((1, 0, 0), (0, 1, 0)), "side": ((0, 1, 0), (0, 0, 1)),
         "3/4": ((math.cos(math.radians(35)), math.sin(math.radians(35)), 0), None)}


@dataclass
class Projection:
    visible: list[np.ndarray]                     # polylines, mm
    hidden: list[np.ndarray]
    circles: list[tuple] = field(default_factory=list)      # (u, v, radius) seen face on

    def bounds(self):
        p = np.concatenate(self.visible or self.hidden)
        return p.min(0), p.max(0)


def _axes(name):
    r, u = VIEWS[name]
    r = np.array(r, float)
    if u is None:                                   # 3/4 from the front right, 30 degrees up
        out = np.array([math.sin(math.radians(35)), -math.cos(math.radians(35)), 0]) * math.cos(math.radians(30))
        out[2] = math.sin(math.radians(30))
        return r, np.cross(out, r)
    return r, np.array(u, float)


def project(shape: cq.Shape, name: str, hidden: bool = True) -> Projection:
    """Hidden-line view of the shape."""
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    r, u = _axes(name)
    n = np.cross(r, u)                              # towards the viewer
    h = HLRBRep_Algo()
    h.Add(shape.wrapped)
    h.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*n), gp_Dir(*r))))
    h.Update()
    h.Hide()
    s = HLRBRep_HLRToShape(h)
    from OCP.BRepLib import BRepLib
    size = shape.BoundingBox().DiagonalLength

    def lines(*kinds):
        out = []
        for k in kinds:
            c = getattr(s, k)()
            if c is None or c.IsNull():
                continue
            BRepLib.BuildCurves3d_s(c)
            for e in cq.Shape.cast(c).Edges():
                try:
                    m = 2 if e.geomType() == "LINE" else int(np.clip(e.Length() / size * 300, 8, 200))
                    out.append(np.array([p.toTuple()[:2] for p in e.positions(np.linspace(0, 1, m))]))
                except Exception:
                    continue
        return out
    pr = Projection(lines("VCompound", "OutLineVCompound"), lines("HCompound", "OutLineHCompound") if hidden else [])
    if name != "3/4":
        seen = set()
        for e in shape.Edges():
            if e.geomType() != "CIRCLE":
                continue
            c = e._geomAdaptor().Circle()
            d, p, rad = c.Axis().Direction(), c.Location(), c.Radius()
            if abs(abs(np.dot((d.X(), d.Y(), d.Z()), n)) - 1) > 1e-6 or e.Length() < 0.95 * 2 * math.pi * rad:
                continue
            p = np.array([p.X(), p.Y(), p.Z()])
            key = (round(p @ r, 2), round(p @ u, 2), round(rad, 2))
            if key not in seen:
                seen.add(key)
                pr.circles.append((float(p @ r), float(p @ u), float(rad)))
        pr.circles.sort(key=lambda t: -t[2])
    return pr


# ----------------------------------------------------------------------------- page
class Page:
    """Lines and text in paper mm (origin bottom left), written as SVG or PDF."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.items: list[tuple] = []

    def line(self, pts, width=0.25, dash=False, grey=0.0):
        self.items.append(("l", np.asarray(pts, float), width, dash, grey))

    def text(self, x, y, s, size=3.0, anchor="start", rot=0.0, bold=False):
        self.items.append(("t", x, y, str(s), size, anchor, rot, bold))

    def svg(self) -> str:
        from xml.sax.saxutils import escape
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}mm" height="{self.h}mm" '
             f'viewBox="0 0 {self.w} {self.h}"><rect width="100%" height="100%" fill="#fff"/>']
        for it in self.items:
            if it[0] == "l":
                _, p, w, dash, g = it
                c = f"#{int(g * 255):02x}" + f"{int(g * 255):02x}" * 2
                pts = " ".join(f"{x:.3f},{self.h - y:.3f}" for x, y in p)
                o.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round"'
                         f' stroke-linejoin="round"{" stroke-dasharray=" + chr(34) + "1.6 1" + chr(34) if dash else ""}/>')
            else:
                _, x, y, s, size, anchor, rot, bold = it
                t = f' transform="rotate({-rot} {x:.3f} {self.h - y:.3f})"' if rot else ""
                o.append(f'<text x="{x:.3f}" y="{self.h - y:.3f}" font-size="{size}" font-family="Helvetica, Arial, '
                         f'sans-serif" text-anchor="{anchor}"{" font-weight=" + chr(34) + "bold" + chr(34) if bold else ""}{t}>'
                         f"{escape(s)}</text>")
        return "\n".join(o + ["</svg>"])

    def pdf(self) -> bytes:
        k = 72 / 25.4
        c = ["1 J 1 j"]
        for it in self.items:
            if it[0] == "l":
                _, p, w, dash, g = it
                c.append(f"{g:.2f} G {w * k:.3f} w {'[4.5 2.8] 0 d' if dash else '[] 0 d'}")
                c.append(f"{p[0, 0] * k:.2f} {p[0, 1] * k:.2f} m " +
                         " ".join(f"{x * k:.2f} {y * k:.2f} l" for x, y in p[1:]) + " S")
            else:
                _, x, y, s, size, anchor, rot, bold = it
                w = text_width(s, size) * {"start": 0, "middle": 0.5, "end": 1}[anchor]
                a = math.radians(rot)
                x, y = x - w * math.cos(a), y - w * math.sin(a)
                esc = s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
                c.append(f"BT /F{2 if bold else 1} {size * k:.2f} Tf {math.cos(a):.4f} {math.sin(a):.4f} {-math.sin(a):.4f} "
                         f"{math.cos(a):.4f} {x * k:.2f} {y * k:.2f} Tm ({esc}) Tj ET")
        body = "\n".join(c).encode("cp1252", "replace")
        objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w * k:.2f} {self.h * k:.2f}] /Contents 4 0 R "
                "/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>".encode(),
                b"<< /Length %d >>\nstream\n" % len(body) + body + b"\nendstream"]
        objs += [f"<< /Type /Font /Subtype /Type1 /BaseFont /{n} /Encoding /WinAnsiEncoding >>".encode()
                 for n in ("Helvetica", "Helvetica-Bold")]
        out, at = bytearray(b"%PDF-1.4\n"), []
        for i, ob in enumerate(objs, 1):
            at.append(len(out))
            out += b"%d 0 obj\n" % i + ob + b"\nendobj\n"
        x = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % a for a in at)
        out += b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, x)
        return bytes(out)


def text_width(s: str, size: float) -> float:
    return size * sum(0.28 if ch in " .,:;il|!'()" else 0.83 if ch in "MW@mØ" else 0.556 if ch.isdigit() or ch.islower()
                      else 0.67 for ch in s)


def _fmt(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def _arrow(pg, tip, d, size=2.0):
    d = np.asarray(d, float) / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    tip = np.asarray(tip, float)
    pg.line([tip + size * d + 0.17 * size * n, tip, tip + size * d - 0.17 * size * n], 0.18)


def _dim(pg, a, b, off, text, vertical=False):
    """A dimension line beside the view (a, b in paper mm along the axis, off = the line's place)."""
    P = (lambda t: np.array([off, t])) if vertical else (lambda t: np.array([t, off]))
    pg.line([P(a), P(b)], 0.18)
    out = np.array([0, 1.0]) if vertical else np.array([1.0, 0])
    small = b - a < 5
    _arrow(pg, P(a), -out if small else out)
    _arrow(pg, P(b), out if small else -out)
    mid = (a + b) / 2
    if vertical:
        pg.text(off - 1, mid, text, 3.2, "middle", 90)
    else:
        pg.text(mid, off + 1, text, 3.2, "middle")


def make_sheet(shape: cq.Shape, name: str, paper: str = "A4", notes: list[str] | None = None,
               hidden: bool = True) -> tuple[Page, float]:
    """(page, scale). notes: lines for the notes column (material, weight, sketch sizes...)."""
    W, H = PAPERS[paper]
    pr = {n: project(shape, n, hidden and n != "3/4") for n in VIEWS}
    b = {n: p.bounds() for n, p in pr.items()}
    from .geometry import bbox
    w, d, h = bbox(shape)                            # exact: the drawn curves are sampled
    gap, left, m = 18.0, 26.0, 8.0
    title_h, notes_w = 20.0, 62.0
    # Room for the views: width + gap + depth across, height + gap + depth up.
    aw, ah = W - 2 * m - left - gap - 8, H - 2 * m - title_h - gap - 22
    fit = min(aw / (w + max(d, 1e-9)), ah / (h + max(d, 1e-9)))
    scale = next((s for s in SCALES if s <= fit), fit)
    pg = Page(W, H)
    pg.line([(m, m), (W - m, m), (W - m, H - m), (m, H - m), (m, m)], 0.5)
    pg.line([(m, m + title_h), (W - m, m + title_h)], 0.35)
    x0, y0 = m + left, m + title_h + 16
    at = {"front": (x0, y0), "top": (x0, y0 + h * scale + gap), "side": (x0 + w * scale + gap, y0)}

    def place(n, ox, oy, k):
        lo = b[n][0]
        for ls, wd, dash, g in ((pr[n].hidden, 0.13, True, 0.45), (pr[n].visible, 0.35, False, 0.0)):
            for p in ls:
                pg.line((p - lo) * k + [ox, oy], wd, dash, g)
        return lambda q: (np.asarray(q, float) - lo) * k + [ox, oy]
    for n, (ox, oy) in at.items():
        to = place(n, ox, oy, scale)
        size = b[n][1] - b[n][0]
        # Each overall size once: width and height on the front view, depth on the side view.
        if n == "front":
            _dim(pg, ox, ox + size[0] * scale, oy - 8, _fmt(w))
            _dim(pg, oy, oy + size[1] * scale, ox - 8, _fmt(h), True)
        elif n == "side":
            _dim(pg, ox, ox + size[0] * scale, oy - 8, _fmt(d))
        # One label per size, and only on circles big enough on paper to carry it.
        sizes = {round(c[2], 2): c for c in reversed(pr[n].circles) if c[2] * scale >= 4}
        for i, (cu, cv, r) in enumerate(sorted(sizes.values(), key=lambda c: -c[2])[:3]):
            a = math.radians(50 + 22 * i)
            tip = to([cu + r * math.cos(a), cv + r * math.sin(a)])
            end = tip - np.array([math.cos(a), math.sin(a)]) * min(6.0, 0.6 * r * scale)
            pg.line([tip, end], 0.18)
            _arrow(pg, tip, end - tip, 1.6)
            pg.text(end[0], end[1] - 3, f"Ø{_fmt(2 * r)}", 2.8, "middle")
        pg.text(ox, oy + size[1] * scale + 3, n.upper(), 2.2)
    # the 3/4 view fills the top right corner
    size = b["3/4"][1] - b["3/4"][0]
    bx, by = x0 + w * scale + gap + 4, y0 + h * scale + gap
    rw, rh = W - m - 6 - bx, H - m - 6 - by
    if min(rw, rh) > 12:
        k = min(rw / size[0], rh / size[1])
        place("3/4", bx + (rw - size[0] * k) / 2, by + (rh - size[1] * k) / 2, k)
    ratio = f"{_fmt(scale)}:1" if scale >= 1 else f"1:{_fmt(1 / scale)}"
    pg.text(m + 4, m + 11, name, 6, bold=True)
    pg.text(m + 4, m + 4, f"Scale {ratio}   ·   millimetres   ·   {paper}   ·   print at 100 %   ·   "
                          f"{datetime.date.today().isoformat()}", 2.8)
    for i, t in enumerate((notes or [])[:4]):
        pg.text(W - m - 4, m + title_h - 5 - 4.2 * i, t[:90], 2.8, "end")
    return pg, scale


def write_dxf(shape: cq.Shape, path: str, hidden: bool = True) -> None:
    """The three views 1:1 in mm on layers VISIBLE and HIDDEN, for a laser cutter or 2D CAD."""
    import ezdxf
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.layers.add("VISIBLE", color=7)
    doc.layers.add("HIDDEN", color=8, linetype="DASHED")
    ms = doc.modelspace()
    pr = {n: project(shape, n, hidden) for n in ("front", "top", "side")}
    b = {n: p.bounds() for n, p in pr.items()}
    w, h = b["front"][1] - b["front"][0]
    gap = 0.25 * max(w, h)
    for n, o in (("front", (0, 0)), ("top", (0, h + gap)), ("side", (w + gap, 0))):
        for ls, layer in ((pr[n].visible, "VISIBLE"), (pr[n].hidden, "HIDDEN")):
            for p in ls:
                q = p - b[n][0] + o
                ms.add_lwpolyline([tuple(map(float, x)) for x in q], dxfattribs={"layer": layer})
    doc.saveas(path)


def export_sheet(shape: cq.Shape, path: str, name: str, paper: str = "A4", notes: list[str] | None = None,
                 hidden: bool = True) -> float:
    """Write a .pdf, .svg or .dxf sheet. Returns the scale it was drawn at."""
    low = path.lower()
    if low.endswith(".dxf"):
        write_dxf(shape, path, hidden)
        return 1.0
    pg, scale = make_sheet(shape, name, paper, notes, hidden)
    if low.endswith(".svg"):
        with open(path, "w", encoding="utf-8") as f:
            f.write(pg.svg())
    elif low.endswith(".pdf"):
        with open(path, "wb") as f:
            f.write(pg.pdf())
    else:
        raise ValueError("Drawing sheets are .pdf, .svg or .dxf")
    return scale
