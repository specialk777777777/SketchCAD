// The drawing view: the sketch with its outline and markers, drawn and dragged by finger,
// Apple Pencil or mouse. Two fingers always pan and zoom, whatever the tool.
const COL = { dim: "#7fc4c2", sel: "#f2a93b", axis: "#e4573a", origin: "#5fd0a2", crop: "#f5c542", link: "#b78cff", scale: "#f7c26a", guide: "#4fe6a8", fit: "#4fa6a8", shape: "#ff8c00", bridge: "#b78cff" };
const LINE = ["dimension", "diameter", "radius", "axis", "section_line", "angle", "scale_line"];
const BRUSH = ["erase", "draw_line"];
const CIRCLE = ["detail_circle", "boundary"];

export class Drawing {
  constructor(canvas, on) {
    this.c = canvas;
    this.g = canvas.getContext("2d");
    this.on = on;                 // {drawn(tool, data), edited(fields), hint(text)}
    this.t = { s: 1, x: 0, y: 0 };
    this.tool = "pan";
    this.snapTo = { lines: true, grid: false };
    this.brush = 12;              // Erase: radius on the screen, so zooming in makes it finer
    this.show = { outline: true, fitted: false, grid: true };
    this.reliefImages = new Map();
    this.ptrs = new Map();
    canvas.addEventListener("pointerdown", (e) => this.down(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, (e) => this.up(e, n === "pointercancel"));
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const p = this.local(e);
      this.zoom(Math.exp(-e.deltaY * 0.0015), p.x, p.y);
    }, { passive: false });
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
  }

  // ---- what is shown
  set(view, image, children, reliefSrc) {
    const fresh = this.view?.id !== view?.id || this.img !== image;
    this.view = view;
    this.img = image;
    this.children = children || [];
    this.reliefSrc = reliefSrc;
    if (fresh) { this.read = null; this.aid = null; this.selected = -1; this.pend = null; this.fit(); }
    this.draw();
  }

  setTool(tool) { this.tool = tool; this.pend = null; this.drag = null; this.draw(); }

  resize() {
    const p = this.c.parentElement, d = Math.min(2, devicePixelRatio);
    const had = this.w;
    this.w = p.clientWidth; this.h = p.clientHeight;
    if (!this.w || !this.h) return;
    this.c.width = this.w * d; this.c.height = this.h * d;
    this.d = d;
    if (!had) this.fit();
    this.draw();
  }

  fit() {
    if (!this.img || !this.w) return;
    // everything on show: the drawing, and any other drawing laid beside it
    let [x0, y0, x1, y1] = [0, 0, this.img.width, this.img.height];
    for (const h of this.aid?.ghosts || []) {
      x0 = Math.min(x0, h.x); y0 = Math.min(y0, h.y);
      x1 = Math.max(x1, h.x + h.image.width * h.scale); y1 = Math.max(y1, h.y + h.image.height * h.scale);
    }
    const s = Math.min(this.w / (x1 - x0), this.h / (y1 - y0)) * 0.94;
    this.t = { s, x: this.w / 2 - (s * (x0 + x1)) / 2, y: this.h / 2 - (s * (y0 + y1)) / 2 };
    this.moved = false;
    this.draw();
  }

  zoom(k, x, y) {
    const s = Math.min(60, Math.max(0.02, this.t.s * k)), r = s / this.t.s;
    this.t = { s, x: x - (x - this.t.x) * r, y: y - (y - this.t.y) * r };
    this.moved = true;
    this.draw();
  }

  local(e) { const b = this.c.getBoundingClientRect(); return { x: e.clientX - b.left, y: e.clientY - b.top }; }
  toImg(p) { return { x: (p.x - this.t.x) / this.t.s, y: (p.y - this.t.y) / this.t.s }; }

  // ---- pixels <-> mm, from the engine's own map of this drawing (see bridge.assist)
  static lerp(from, to, x) {
    const n = from.length, up = from[n - 1] > from[0];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; (from[m] <= x) === up ? (lo = m) : (hi = m); }
    return to[lo] + ((x - from[lo]) * (to[hi] - to[lo])) / (from[hi] - from[lo] || 1);
  }
  mm(p) { const f = this.aid?.frame; return f && { u: Drawing.lerp(f.x, f.u, p.x), v: Drawing.lerp(f.y, f.v, p.y) }; }
  px(u, v) { const f = this.aid.frame; return { x: Drawing.lerp(f.u, f.x, u), y: Drawing.lerp(f.v, f.y, v) }; }

  // main and fine grid spacing at this zoom, as layout.visible_grid does it
  gridNow() {
    const a = this.aid, f = a?.frame;
    if (!f) return null;
    const perMm = this.t.s / Math.abs((f.u[256] - f.u[0]) / (f.x[256] - f.x[0]));
    let main = a.grid;
    while (main * perMm < 9 && main < 1e9) {
      const want = main * 2.1, mag = 10 ** Math.floor(Math.log10(want));
      main = [1, 2, 5, 10].map((k) => k * mag).reduce((x, y) => (Math.abs(Math.log(y / want)) < Math.abs(Math.log(x / want)) ? y : x));
    }
    const fine = a.grid / Math.max(1, a.subdivisions);
    return { main, fine: main === a.grid && fine * perMm >= 7 ? fine : main };
  }

  // ---- snapping, in the order the desktop app uses: named points, the other drawing's edges, the
  // outline, the middle of any pen line, then the grid
  snap(p, touch) {
    if (!this.view) return { ...p };
    const reach = (touch ? 18 : 10) / this.t.s;
    if (this.snapTo.lines) {
      const named = [...(this.read?.snaps || [])];
      if (this.view.origin) named.push([...this.view.origin, "origin"]);
      for (const d of this.view.dimensions) named.push([d.x1, d.y1, "dimension end"], [d.x2, d.y2, "dimension end"]);
      let best = null, bd = reach;
      for (const [x, y, name] of named) {
        const d = Math.hypot(x - p.x, y - p.y);
        if (d < bd) { bd = d; best = { x, y, name }; }
      }
      if (best) return best;
      const g = { x: null, y: null };
      for (const [ax, at, name] of this.aid?.ghosts[0]?.guides || [])
        if (Math.abs(at - p[ax]) <= Math.min(reach * 0.7, g[ax] ? Math.abs(g[ax].at - p[ax]) : Infinity)) g[ax] = { at, name };
      for (const poly of (this.read?.shapes || []).flat().concat(this.view.kind === "path" ? this.read?.fitted || [] : [])) {
        for (let i = 0; i < poly.length; i++) {
          const [ax, ay] = poly[i], [bx, by] = poly[(i + 1) % poly.length];
          const vx = bx - ax, vy = by - ay, L = vx * vx + vy * vy || 1;
          const k = Math.max(0, Math.min(1, ((p.x - ax) * vx + (p.y - ay) * vy) / L));
          const x = ax + k * vx, y = ay + k * vy, d = Math.hypot(x - p.x, y - p.y);
          if (d < bd) { bd = d; best = { x, y, name: "outline" }; }
        }
      }
      if (!best) for (const [x, y] of this.read?.ridge || []) {
        const d = Math.hypot(x - p.x, y - p.y);
        if (d < bd) { bd = d; best = { x, y, name: "drawn line" }; }
      }
      if (g.x || g.y) return { x: g.x?.at ?? best?.x ?? p.x, y: g.y?.at ?? best?.y ?? p.y, name: [g.x, g.y].filter(Boolean).map((k) => k.name).join(" + ") };
      if (best) return best;
    }
    const grid = this.snapTo.grid && this.gridNow();
    if (grid) {
      const m = this.mm(p), r = (x) => Math.round(x / grid.fine) * grid.fine;
      return { ...this.px(r(m.u), r(m.v)), name: "grid" };
    }
    return { ...p };
  }

  // A drawn line or circle under a tap, to measure it in one go
  feature(p) {
    let best = null, bd = 20 / this.t.s;
    for (const f of this.read?.features || []) {
      let d;
      if (f.kind === "circle") d = Math.abs(Math.hypot(p.x - f.centre[0], p.y - f.centre[1]) - f.radius);
      else if (f.kind === "loop") d = Math.min(...f.outline.map(([x, y]) => Math.hypot(x - p.x, y - p.y)));
      else {
        const [[ax, ay], [bx, by]] = f.pts, vx = bx - ax, vy = by - ay;
        const k = Math.max(0, Math.min(1, ((p.x - ax) * vx + (p.y - ay) * vy) / (vx * vx + vy * vy || 1)));
        d = Math.hypot(ax + k * vx - p.x, ay + k * vy - p.y);
      }
      if (d < bd) { bd = d; best = f; }
    }
    return best;
  }

  // ---- points that can be dragged in Pan mode
  handles() {
    const v = this.view, out = [];
    if (!v) return out;
    const arr = (key, list, i) => (x, y) => { list[i] = x; list[i + 1] = y; return { [key]: list }; };
    const circle = (key, c, make) => {
      out.push([c[0], c[1], (x, y) => { c[0] = x; c[1] = y; return make(c); }]);
      out.push([c[0] + c[2], c[1], (x, y) => { c[2] = Math.max(1, Math.hypot(x - c[0], y - c[1])); return make(c); }]);
    };
    v.dimensions.forEach((d, i) => {
      for (const n of d.orient === "ang" ? [1, 2, 3] : [1, 2])
        out.push([d["x" + n], d["y" + n], (x, y) => { d["x" + n] = x; d["y" + n] = y; this.selected = i; return { dimensions: v.dimensions }; }]);
    });
    if (v.origin) out.push([...v.origin, arr("origin", v.origin, 0)]);
    if (v.axis) out.push([v.axis[0], v.axis[1], arr("axis", v.axis, 0)], [v.axis[2], v.axis[3], arr("axis", v.axis, 2)]);
    if (v.scale_line) out.push([v.scale_line[0], v.scale_line[1], arr("scale_line", v.scale_line, 0)], [v.scale_line[2], v.scale_line[3], arr("scale_line", v.scale_line, 2)]);
    if (v.boundary) circle("boundary", v.boundary, (c) => ({ boundary: c }));
    if (v.crop) {
      const c = v.crop;
      for (const [fx, fy] of [[0, 0], [1, 0], [0, 1], [1, 1]])
        out.push([c[0] + fx * c[2], c[1] + fy * c[3], (x, y) => {
          if (fx) c[2] = Math.max(5, x - c[0]); else { c[2] = Math.max(5, c[2] + c[0] - x); c[0] = x; }
          if (fy) c[3] = Math.max(5, y - c[1]); else { c[3] = Math.max(5, c[3] + c[1] - y); c[1] = y; }
          return { crop: c };
        }]);
    }
    for (const ch of this.children) {
      const m = ch.marker;
      if (!m) continue;
      const mk = () => ({ _child: ch.id, marker: m });
      if (m.length === 3) circle("marker", m, mk);
      else for (const i of [0, 2]) out.push([m[i], m[i + 1], (x, y) => { m[i] = x; m[i + 1] = y; return mk(); }]);
    }
    return out;
  }

  // ---- pointers
  down(e) {
    if (!this.img || this.busy) return;
    this.c.setPointerCapture(e.pointerId);
    const p = this.local(e);
    this.ptrs.set(e.pointerId, p);
    if (this.ptrs.size === 2) { this.drag = null; this.pinch = this.span(); this.draw(); return; }
    if (this.ptrs.size > 2) return;
    const touch = e.pointerType !== "mouse", q = this.toImg(p);
    if (e.button === 1 || e.button === 2) { this.drag = { pan: p }; return; }
    if (this.tool === "pan") {
      const reach = (touch ? 24 : 9) / this.t.s;
      let hit = null, bd = reach;
      for (const h of this.handles()) {
        const d = Math.hypot(h[0] - q.x, h[1] - q.y);
        if (d < bd) { bd = d; hit = h; }
      }
      this.drag = hit ? { handle: hit, touch, moved: false } : { pan: p, tap: q };
    } else if (this.tool === "relief") {
      const r = this.relief;
      this.drag = r && !r.applied ? { relief: r, dx: r.x - q.x, dy: r.y - q.y } : { pan: p };
    } else if (this.tool === "straighten") {
      const c = this.corners || [], ds = c.map(([x, y]) => Math.hypot(x - q.x, y - q.y)), i = ds.indexOf(Math.min(...ds));
      this.drag = ds[i] < (touch ? 44 : 16) / this.t.s ? { corner: i, dx: c[i][0] - q.x, dy: c[i][1] - q.y, b: { x: c[i][0], y: c[i][1] } } : { pan: p };
    } else if (this.tool === "fill") {
      this.drag = { pan: p, tap: q };
    } else if (BRUSH.includes(this.tool)) {
      this.drag = { stroke: [q.x, q.y], b: q, r: this.radius() };
    } else {
      const a = this.snap(q, touch);
      this.drag = { a, b: a, raw: q, touch };
    }
    this.draw();
  }

  radius() { return this.tool === "erase" ? this.brush / this.t.s : Math.max(0.75, (this.read?.pen || 2) / 2); }

  span() {
    const [a, b] = [...this.ptrs.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y) };
  }

  move(e) {
    if (!this.ptrs.has(e.pointerId)) return;
    const p = this.local(e), last = this.ptrs.get(e.pointerId);
    this.ptrs.set(e.pointerId, p);
    if (this.pinch && this.ptrs.size >= 2) {
      const n = this.span();
      this.t.x += n.x - this.pinch.x; this.t.y += n.y - this.pinch.y;
      const r = this.tool === "relief" && this.relief && !this.relief.applied ? this.relief : null;
      if (r) { r.scale *= n.d / this.pinch.d; this.t.x -= n.x - this.pinch.x; this.t.y -= n.y - this.pinch.y; this.reliefMoved = true; this.draw(); }
      else this.zoom(n.d / this.pinch.d, n.x, n.y);
      this.pinch = n;
      return;
    }
    const D = this.drag;
    if (!D) return;
    const q = this.toImg(p);
    if (D.pan) {
      this.t.x += p.x - last.x; this.t.y += p.y - last.y;
      this.moved = true;
      if (Math.hypot(p.x - D.pan.x, p.y - D.pan.y) > 6) D.tap = null;
    } else if (D.relief) {
      D.relief.x = q.x + D.dx; D.relief.y = q.y + D.dy;
      this.reliefMoved = true;
    } else if (D.corner != null) {
      this.corners[D.corner] = [q.x + D.dx, q.y + D.dy];
      D.b = { x: q.x + D.dx, y: q.y + D.dy };
    } else if (D.stroke) {
      const k = D.stroke, n = k.length;
      if (Math.hypot(k[n - 2] - q.x, k[n - 1] - q.y) * this.t.s > 2) k.push(q.x, q.y);
      D.b = q;
    } else if (D.handle) {
      // Snap against everything but the point being dragged itself.
      const s = this.snap(q, D.touch), own = Math.hypot(s.x - D.handle[0], s.y - D.handle[1]) < 1e-6;
      const at = own ? q : s;
      D.fields = D.handle[2](at.x, at.y);
      [D.handle[0], D.handle[1]] = [at.x, at.y];
      D.name = own ? "" : s.name;
    } else {
      D.b = this.snap(q, D.touch);
    }
    this.draw();
  }

  up(e, cancelled) {
    if (!this.ptrs.delete(e.pointerId)) return;
    if (this.pinch) {
      if (this.ptrs.size < 2) { this.pinch = null; this.drag = null; }
      if (this.reliefMoved && !this.ptrs.size) { this.reliefMoved = false; this.on.reliefMoved(this.relief); }
      return;
    }
    const D = this.drag;
    this.drag = null;
    if (!D || cancelled) return this.draw();
    if (D.relief) { if (this.reliefMoved) this.on.reliefMoved(D.relief); this.reliefMoved = false; }
    else if (D.handle) { if (D.fields) this.on.edited(D.fields); }
    else if (D.corner != null) ;
    else if (D.stroke) this.on.drawn("touch", [this.tool === "erase" ? "erase" : "draw", +D.r.toFixed(2), D.stroke.map((x) => +x.toFixed(1))]);
    else if (D.pan) { if (D.tap) this.tool === "fill" ? this.on.drawn("touch", ["flip", 0, [+D.tap.x.toFixed(1), +D.tap.y.toFixed(1)]]) : this.tapped(D.tap); }
    else this.finish(D);
    this.draw();
  }

  tapped(q) {
    // Pan mode: tap a dimension to pick it
    let best = -1, bd = 16 / this.t.s;
    this.view.dimensions.forEach((d, i) => {
      const vx = d.x2 - d.x1, vy = d.y2 - d.y1, L = vx * vx + vy * vy || 1;
      const k = Math.max(0, Math.min(1, ((q.x - d.x1) * vx + (q.y - d.y1) * vy) / L));
      const m = Math.hypot(d.x1 + k * vx - q.x, d.y1 + k * vy - q.y);
      if (m < bd) { bd = m; best = i; }
    });
    this.selected = best;
    this.on.picked(best);
  }

  finish({ a, b, raw }) {
    if (this.tool === "origin") return this.on.drawn("origin", [b.x, b.y]);
    if (this.pend) {              // angle: the point on the second arm
      const p = this.pend;
      this.pend = null;
      return this.on.drawn("angle", { x1: p.a.x, y1: p.a.y, x2: p.b.x, y2: p.b.y, x3: b.x, y3: b.y });
    }
    if (Math.hypot(a.x - b.x, a.y - b.y) * this.t.s < 8) {
      const f = this.tool === "dimension" && this.feature(raw);
      if (f) return this.on.drawn("feature", f);
      return this.on.hint("Drag from one point to the other" + (this.tool === "dimension" ? ", or tap a drawn line or circle." : "."));
    }
    if (this.tool === "angle") { this.pend = { a, b }; return this.on.hint("Now tap a point on the second arm."); }
    if (this.tool === "crop")
      return this.on.drawn("crop", [Math.min(a.x, b.x), Math.min(a.y, b.y), Math.abs(a.x - b.x), Math.abs(a.y - b.y)]);
    if (CIRCLE.includes(this.tool)) return this.on.drawn(this.tool, [a.x, a.y, Math.hypot(a.x - b.x, a.y - b.y)]);
    this.on.drawn(this.tool, [a.x, a.y, b.x, b.y]);
  }

  // ---- painting
  draw() {
    if (this.pending || !this.w) return;
    this.pending = requestAnimationFrame(() => { this.pending = 0; this.paint(); });
  }

  paint() {
    const { g, d } = this;
    g.setTransform(d, 0, 0, d, 0, 0);
    g.fillStyle = "#060909";
    g.fillRect(0, 0, this.w, this.h);
    if (!this.img) return;
    this.world(this.t);
    const D = this.drag, at = D?.b || (D?.handle && { x: D.handle[0], y: D.handle[1], name: D.name });
    if (at) this.loupe(at);
  }

  world(t) {
    const { g, d, view: v } = this, px = 1 / t.s;
    g.save();
    g.transform(t.s, 0, 0, t.s, t.x, t.y);
    g.imageSmoothingEnabled = t.s < 3;
    g.drawImage(this.img, 0, 0);
    this.drawTouch();
    if (this.show.grid) this.drawGrid(t);
    for (const h of this.aid?.ghosts || []) if (h.image) g.drawImage(h.image, h.x, h.y, h.image.width * h.scale, h.image.height * h.scale);
    const path = (poly, close = true) => { g.beginPath(); poly.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); if (close) g.closePath(); };
    if (this.read && this.show.outline) {
      g.beginPath();
      for (const poly of this.read.shapes.flat()) { poly.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.closePath(); }
      g.fillStyle = "rgba(255,140,0,.22)";
      g.fill("evenodd");
      g.strokeStyle = COL.shape; g.lineWidth = 1.5 * px; g.stroke();
      if (this.show.fitted || v.kind === "path")
        for (const poly of this.read.fitted) { path(poly, this.read.closed); g.strokeStyle = COL.fit; g.lineWidth = 2.5 * px; g.stroke(); }
    }
    if (this.show.outline) for (const b of this.read?.bridges || []) {
      path(b, false); g.strokeStyle = COL.bridge; g.lineWidth = 3 * px; g.setLineDash([4 * px, 4 * px]); g.stroke(); g.setLineDash([]);
    }
    for (const r of v.reliefs) this.drawRelief(r);
    const line = (x1, y1, x2, y2, col, w = 2, dash = []) => {
      g.strokeStyle = col; g.lineWidth = w * px; g.setLineDash(dash.map((k) => k * px));
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); g.setLineDash([]);
    };
    const ring = (x, y, r, col, w = 2, dash = []) => {
      g.strokeStyle = col; g.lineWidth = w * px; g.setLineDash(dash.map((k) => k * px));
      g.beginPath(); g.arc(x, y, r, 0, 7); g.stroke(); g.setLineDash([]);
    };
    const label = (text, x, y, col) => {
      g.save(); g.translate(x, y); g.scale(px, px);
      g.font = "600 13px 'IBM Plex Mono', ui-monospace, Menlo, monospace";
      const w = g.measureText(text).width + 10;
      g.fillStyle = "rgba(7,17,18,.85)"; g.fillRect(-w / 2, -11, w, 20);
      g.fillStyle = col; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, 0, 0); g.restore();
    };
    for (const [ax, at] of this.aid?.ghosts[0]?.guides || []) {
      const W = 1e4, a = [ax === "x" ? at : -W, ax === "x" ? -W : at], b = [ax === "x" ? at : W, ax === "x" ? W : at];
      line(...a, ...b, "rgba(79,230,168,.5)", 1, [3, 5]);
    }
    if (v.scale_line) { const k = v.scale_line; line(...k.slice(0, 4), COL.scale, 3); label("scale " + +k[4].toFixed(4), (k[0] + k[2]) / 2, (k[1] + k[3]) / 2 - 14 * px, COL.scale); }
    if (v.crop) { const c = v.crop; g.strokeStyle = COL.crop; g.lineWidth = 2 * px; g.setLineDash([8 * px, 6 * px]); g.strokeRect(...c); g.setLineDash([]); }
    if (v.axis) { line(...v.axis, COL.axis, 2, [14, 5, 3, 5]); label("axis", (v.axis[0] + v.axis[2]) / 2, (v.axis[1] + v.axis[3]) / 2 - 14 * px, COL.axis); }
    if (v.origin) {
      const [x, y] = v.origin, r = 14 * px, W = this.img.width, H = this.img.height;
      line(0, y, W, y, "rgba(95,208,162,.45)", 1, [6, 6]); line(x, 0, x, H, "rgba(95,208,162,.45)", 1, [6, 6]);
      line(x - r, y, x + r, y, COL.origin); line(x, y - r, x, y + r, COL.origin); ring(x, y, r / 2, COL.origin);
      if (v._frame) { label("+" + v._frame[0], v.flip_h ? 12 * px : W - 12 * px, y, COL.origin); label("+" + v._frame[1], x, v.flip_v ? H - 12 * px : 12 * px, COL.origin); }
    }
    if (v.boundary) { ring(...v.boundary, COL.link, 2, [8, 5]); }
    for (const c of this.children) {
      const m = c.marker;
      if (!m) continue;
      if (m.length === 3) { ring(...m, COL.link); label(c.name || "detail", m[0], m[1] - m[2], COL.link); }
      else { line(...m, COL.link, 3, [14, 5, 3, 5]); label(c.name || "section", m[2], m[3], COL.link); }
    }
    v.dimensions.forEach((k, i) => this.drawDim(k, i === this.selected ? COL.sel : COL.dim, line, ring, label, px));
    if (this.tool === "origin") for (const [x, y] of this.read?.origins || []) ring(x, y, 9 * px, COL.origin, 1.5, [3, 3]);
    if (this.tool === "straighten" && this.corners) {
      path(this.corners); g.strokeStyle = COL.sel; g.lineWidth = 2 * px; g.stroke();
      for (const [x, y] of this.corners) { g.fillStyle = "rgba(242,169,59,.5)"; g.beginPath(); g.arc(x, y, 14 * px, 0, 7); g.fill(); g.stroke(); }
    }
    if (this.tool === "pan") for (const [x, y] of this.handles()) {
      g.fillStyle = COL.sel; g.strokeStyle = "#f3efe5"; g.lineWidth = px;
      g.beginPath(); g.rect(x - 4 * px, y - 4 * px, 8 * px, 8 * px); g.fill(); g.stroke();
    }
    // what's being drawn right now
    const D = this.drag;
    if (this.pend) line(this.pend.a.x, this.pend.a.y, this.pend.b.x, this.pend.b.y, COL.sel);
    if (D?.a) {
      const { a, b } = D;
      if (this.tool === "crop") { g.strokeStyle = COL.crop; g.lineWidth = 2 * px; g.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y); }
      else if (CIRCLE.includes(this.tool)) ring(a.x, a.y, Math.hypot(a.x - b.x, a.y - b.y), COL.link);
      else if (this.pend) line(this.pend.a.x, this.pend.a.y, b.x, b.y, COL.sel);
      else if (LINE.includes(this.tool)) line(a.x, a.y, b.x, b.y, COL.sel);
    }
    g.restore();
  }

  // Erase and Draw line strokes as they look on the paper; the photo itself is never changed
  drawTouch() {
    const { g } = this, D = this.drag, all = [...(this.view.touch || [])];
    if (D?.stroke) all.push([this.tool === "erase" ? "erase" : "draw", D.r, D.stroke]);
    g.save();
    g.lineCap = g.lineJoin = "round";
    for (const [kind, r, xy] of all) {
      if (kind === "flip") continue;
      g.strokeStyle = kind === "erase" ? "#f4f1ea" : "#191920"; g.lineWidth = 2 * r;
      g.beginPath(); g.moveTo(xy[0], xy[1]); g.lineTo(xy[0] + 0.01, xy[1]);
      for (let i = 2; i < xy.length; i += 2) g.lineTo(xy[i], xy[i + 1]);
      g.stroke();
    }
    g.restore();
  }

  drawGrid(t) {
    const G = this.gridNow();
    if (!G) return;
    const { g } = this, tl = this.toImg({ x: 0, y: 0 }), br = this.toImg({ x: this.w, y: this.h });
    // the loupe draws with its own zoom but over the same part of the drawing, so this range covers it
    const a = this.mm(tl), b = this.mm(br);
    const lines = (step, col) => {
      g.strokeStyle = col; g.lineWidth = 1 / t.s; g.beginPath();
      const span = (p, q) => { const lo = Math.ceil(Math.min(p, q) / step), hi = Math.floor(Math.max(p, q) / step); return hi - lo > 600 ? [] : Array.from({ length: Math.max(0, hi - lo + 1) }, (_, i) => (lo + i) * step); };
      for (const u of span(a.u, b.u)) { const { x } = this.px(u, 0); g.moveTo(x, tl.y); g.lineTo(x, br.y); }
      for (const v of span(a.v, b.v)) { const { y } = this.px(0, v); g.moveTo(tl.x, y); g.lineTo(br.x, y); }
      g.stroke();
    };
    if (G.fine < G.main) lines(G.fine, "rgba(79,166,168,.22)");
    lines(G.main, "rgba(79,166,168,.55)");
  }

  drawDim(d, col, line, ring, label, px) {
    let { x1, y1, x2, y2 } = d;
    const text = ({ d: "Ø", r: "R" }[d.orient] || "") + +d.value.toFixed(4) + (d.orient === "ang" ? "°" : "") + (d.label ? " " + d.label : "");
    if (d.orient === "ang") {
      line(x1, y1, x2, y2, col); line(x1, y1, d.x3, d.y3, col);
      return label(text, x1, y1 - 16 * px, col);
    }
    // Horizontal and vertical dimensions measure along one direction only: show that line.
    if (d.orient === "h") { const y = (y1 + y2) / 2; line(x1, y1, x1, y, col, 1); line(x2, y2, x2, y, col, 1); y1 = y2 = y; }
    if (d.orient === "v") { const x = (x1 + x2) / 2; line(x1, y1, x, y1, col, 1); line(x2, y2, x, y2, col, 1); x1 = x2 = x; }
    line(x1, y1, x2, y2, col);
    const L = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / L, uy = (y2 - y1) / L, k = 9 * px;
    for (const [x, y, s] of [[x1, y1, 1], [x2, y2, -1]]) for (const w of [0.4, -0.4])
      line(x, y, x + s * k * ux - w * k * uy, y + s * k * uy + w * k * ux, col);
    label(text, (x1 + x2) / 2, (y1 + y2) / 2, col);
  }

  drawRelief(r) {
    const im = this.reliefImages.get(r.id);
    if (!im || !r.enabled) return;
    const g = this.g;
    g.save();
    g.translate(r.x, r.y); g.rotate((-r.rotation * Math.PI) / 180); g.scale(r.scale, r.scale);
    g.globalAlpha = r.opacity; g.drawImage(im, -im.width / 2, -im.height / 2);
    g.globalAlpha = 1; g.strokeStyle = r.applied ? COL.origin : COL.sel; g.lineWidth = 2 / this.t.s / r.scale;
    g.strokeRect(-im.width / 2, -im.height / 2, im.width, im.height);
    g.restore();
  }

  loupe(at) {
    // Magnifier: a finger hides the very point it is placing.
    const { g } = this, R = 64, sx = at.x * this.t.s + this.t.x, sy = at.y * this.t.s + this.t.y;
    let cx = sx, cy = sy - R - 46;
    if (cy < R + 6) { cy = Math.max(R + 6, sy); cx = sx > this.w / 2 ? sx - R - 60 : sx + R + 60; }
    cx = Math.max(R + 6, Math.min(this.w - R - 6, cx));
    const s = Math.max(this.t.s * 3, 1.5);
    g.save();
    g.beginPath(); g.arc(cx, cy, R, 0, 7); g.fillStyle = "#060909"; g.fill(); g.save(); g.clip();
    this.world({ s, x: cx - at.x * s, y: cy - at.y * s });
    g.restore();
    g.beginPath(); g.arc(cx, cy, R, 0, 7);
    g.strokeStyle = at.name ? COL.origin : "#e6e0d0"; g.lineWidth = 2; g.stroke();
    g.beginPath(); g.moveTo(cx - 9, cy); g.lineTo(cx + 9, cy); g.moveTo(cx, cy - 9); g.lineTo(cx, cy + 9); g.lineWidth = 1; g.stroke();
    if (at.name) { g.font = "12px system-ui"; g.textAlign = "center"; g.fillStyle = "rgba(7,17,18,.9)"; const w = g.measureText(at.name).width + 12; g.fillRect(cx - w / 2, cy + R - 22, w, 18); g.fillStyle = COL.origin; g.fillText(at.name, cx, cy + R - 9); }
    g.restore();
  }
}
