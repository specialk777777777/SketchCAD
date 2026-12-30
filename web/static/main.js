// The interface: project state lives in the engine (Python); this draws it and sends changes.
import { send, ready, events, store } from "./engine.js";
import { Drawing } from "./drawing.js";
import { Viewer } from "./viewer.js";

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.filter((k) => k != null));
  return e;
};
const btn = (text, onclick, className = "") => el("button", { textContent: text, onclick, className });

let schema, st = null;                       // st: the project as the engine last reported it
let cur = null, curStep = null, curRelief = null;
let busy = false, light, name = localStorage.name || "part";
const images = new Map(), thumbs = new Map(); // image path -> bitmap / small picture
let originQueue = [], thinOn = false;
let overlay = "base", placement = "beside";   // which drawing is shown over this one, and where

const TOOLS = [
  ["pan", "Move"], ["dimension", "Dimension"], ["diameter", "Ø"], ["radius", "R"], ["angle", "Angle"],
  ["origin", "Origin"], ["scale_line", "Scale line"], ["crop", "Crop"], ["axis", "Axis"], ["section_line", "Section line"],
  ["detail_circle", "Detail"], ["boundary", "Detail boundary"], ["relief", "Depth map"],
  ["erase", "Erase"], ["draw_line", "Draw line"], ["fill", "Fill / hole"], ["straighten", "Straighten"],
];
const HINT = {
  pan: "Drag to move, pinch to zoom. Drag an amber square to adjust a marker.",
  dimension: "Drag between two points, or tap a drawn line or circle.",
  scale_line: "Drag along something of known size, such as a ruler in the photo.",
  diameter: "Drag across the circle, edge to edge.", radius: "Drag from the centre to the edge.",
  angle: "Drag from the corner along one arm, then tap the other arm.",
  origin: "Tap the model's 0,0,0 on this drawing.", crop: "Drag a box around just the drawing.",
  axis: "Drag along the centre line the section spins around.",
  section_line: "Drag where the section is cut (around a ring: from the centre outward).",
  detail_circle: "Drag from the centre outward around the enlarged area.",
  boundary: "Drag the same circle on this detail drawing.",
  erase: "Rub out stray lines, notes or smudges. The photo itself isn't changed.",
  draw_line: "Draw over a gap or a faint line to join it.",
  fill: "Tap inside an area to switch it between solid and empty.",
  straighten: "Drag the corners onto the corners of the paper, then press Straighten.",
  relief: "Drag the depth map; pinch to resize it. Then press Apply in Settings.",
};

const draw = new Drawing($("sketch"), {
  drawn: onDrawn, hint: say, picked: () => renderRight(),
  edited: (f) => {
    const { _child, ...rest } = f;
    change("view", _child || cur, rest);
  },
  reliefMoved: (r) => change("relief", `${cur}/${r.id}`, { x: r.x, y: r.y, scale: r.scale }),
});
window.__drawing = draw;                     // for web/test/ui.mjs
let viewer;

function say(text, bad = false) {
  $("status").textContent = text;
  $("status").classList.toggle("bad", bad);
}
const view = () => st?.views.find((v) => v.id === cur) || null;
const step = () => st?.steps.find((s) => s.id === curStep) || st?.steps[0];
const label = (v) => v.name || v.kind;

// ------------------------------------------------------------------ engine calls
async function ask(cmd, args, bytes) {
  try {
    return await send(cmd, args, bytes);
  } catch (e) {
    say(e.message, true);
    throw e;
  }
}
async function change(target, id, fields) {
  await take(await ask("patch", [target, id, fields]));
  if (["view", "settings", "workspace"].includes(target)) readOutline();
}
let saveTimer;
async function take(state) {
  st = state;
  if (!st.views.some((v) => v.id === cur)) cur = st.views[0]?.id || null;
  if (!st.steps.some((s) => s.id === curStep)) curStep = st.steps[0].id;
  if (!view()?.reliefs.some((r) => r.id === curRelief)) curRelief = view()?.reliefs[0]?.id || null;
  await render();
  clearTimeout(saveTimer);
  saveTimer = setTimeout(autosave, 1200);
}
async function autosave() {
  if (busy) { saveTimer = setTimeout(autosave, 2000); return; }
  try {
    const { bytes } = await send("save");
    await store.put("autosave", { bytes, name });
  } catch (e) {
    console.error(e);
    say("Autosave isn't working in this browser. Use Save to keep your project.", true);
  }
}

// ------------------------------------------------------------------ pictures
async function picture(path) {
  if (!images.has(path)) {
    const { bytes } = await send("image", [path]);
    const bmp = await createImageBitmap(new Blob([bytes]));
    images.set(path, bmp);
    const c = el("canvas", { width: 96, height: 88 }), k = Math.min(96 / bmp.width, 88 / bmp.height);
    c.getContext("2d").drawImage(bmp, (96 - bmp.width * k) / 2, (88 - bmp.height * k) / 2, bmp.width * k, bmp.height * k);
    thumbs.set(path, c.toDataURL("image/jpeg", 0.7));
  }
  return images.get(path);
}
// Phone photos are 12 MP and may be HEIC: let the browser decode them, turn them upright, and
// keep 3000 px on the long side, far finer than a pen line.
async function photo(file, max = 3000) {
  let bmp;
  try {
    bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    throw new Error(`${file.name} can't be read as an image.`);
  }
  const k = Math.min(1, max / Math.max(bmp.width, bmp.height));
  const c = el("canvas", { width: Math.round(bmp.width * k), height: Math.round(bmp.height * k) });
  const g = c.getContext("2d");
  g.fillStyle = "#fff";
  g.fillRect(0, 0, c.width, c.height);         // a drawing on a transparent background is on paper
  g.drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.93));
  return { name: file.name.replace(/\.\w+$/, "") + ".jpg", bytes: new Uint8Array(await blob.arrayBuffer()) };
}
function pick(accept, multiple = false) {
  return new Promise((resolve) => {
    const f = $("file");
    Object.assign(f, { accept, multiple, value: "", onchange: () => resolve([...f.files]), oncancel: () => resolve([]) });
    f.click();
  });
}

async function addDrawings(kind = "") {
  const files = await pick("image/*", true), added = [];
  for (const f of files) {
    try {
      say(`Adding ${f.name}…`);
      const p = await photo(f);
      const r = await ask("addView", { name: p.name, step: curStep, kind }, p.bytes);
      cur = r.id;
      added.push(r.id);
      await take(r.state);
    } catch (e) { say(e.message, true); }
  }
  if (!added.length) return [];
  cur = added[0];
  await render();
  readOutline();
  if (!kind) {                               // like the desktop app: place the origin first
    originQueue = added.filter((id) => ["front", "side", "top", "section"].includes(st.views.find((v) => v.id === id).kind));
    if (originQueue.length) nextOrigin();
  }
  return added;
}
function nextOrigin() {
  if (!originQueue.length) { setTool("pan"); say("Origins set. Now add dimensions."); return renderBar(); }
  select(originQueue[0]);
  setTool("origin");
}

let readTimer;
function readOutline() {
  clearTimeout(readTimer);
  readTimer = setTimeout(async () => {
    const id = cur;
    if (!id || busy) return;
    const r = await ask("outline", [id]);
    if (id !== cur || !view()) return;
    draw.read = r;
    draw.draw();
    await readAid(id);
    if (id !== cur || !view()) return;       // another drawing or project was opened meanwhile
    if (draw.tool === "pan" && r.message) say(`${label(view())}: ${r.message}.`.replace("..", "."));
    renderBar();
  }, 120);
}

// The grid, the other drawing laid over this one, and how well they line up
async function readAid(id) {
  const a = await ask("assist", [id, overlay, placement]);
  await Promise.all(a.ghosts.map(async (h) => {
    h.image = await createImageBitmap(await (await fetch("data:image/png;base64," + h.png)).blob());
    h.png = null;
  }));
  if (id !== cur) return;
  draw.aid = a;
  if (!draw.moved && !draw.drag) draw.fit();
  draw.draw();
  renderRight();
}

// ------------------------------------------------------------------ drawing on the sketch
async function onDrawn(tool, data) {
  const v = view();
  if (tool === "touch") {                    // a second tap near a Fill mark takes it back
    const near = data[0] === "flip" ? v.touch.filter((t) => t[0] === "flip" && Math.hypot(t[2][0] - data[2][0], t[2][1] - data[2][1]) * draw.t.s < 20) : [];
    v.touch = near.length ? v.touch.filter((t) => !near.includes(t)) : [...v.touch, data];
    return change("view", v.id, { touch: v.touch });
  }
  if (["dimension", "diameter", "radius", "angle"].includes(tool)) {
    let d;
    if (tool === "angle") d = { ...data, orient: "ang" };
    else {
      const [x1, y1, x2, y2] = data, dx = Math.abs(x1 - x2), dy = Math.abs(y1 - y2);
      const orient = { diameter: "d", radius: "r" }[tool] || (dy < 0.18 * dx ? "h" : dx < 0.18 * dy ? "v" : "a");
      d = { x1, y1, x2, y2, orient };
    }
    const done = await editDim({ value: 0, label: "", x3: 0, y3: 0, ...d });
    if (done) await change("view", cur, { dimensions: [...v.dimensions, done] });
    return;
  }
  if (tool === "feature") {                  // a tap on a drawn line or circle measures it
    const [[x1, y1], [x2, y2]] = data.pts, dx = Math.abs(x1 - x2), dy = Math.abs(y1 - y2);
    const orient = data.kind === "circle" ? "d" : dy < 0.02 * dx ? "h" : dx < 0.02 * dy ? "v" : "a";
    const done = await editDim({ value: 0, label: "", x3: 0, y3: 0, x1, y1, x2, y2, orient });
    if (done) await change("view", cur, { dimensions: [...v.dimensions, done] });
    return;
  }
  if (tool === "scale_line") {
    const mm = await askLength("Scale line", "Its real length", v.scale_line?.[4]);
    if (mm) await change("view", cur, { scale_line: [...data, mm], scale: 0 });
    return setTool("pan");
  }
  if (tool === "origin") {
    await change("view", cur, { origin: data });
    if (originQueue[0] === cur) { originQueue.shift(); setTimeout(nextOrigin, 350); }
    else say("Origin set.");
    return;
  }
  if (tool === "axis" && v.kind !== "section") return say("A revolve axis goes on a section. Set Kind to section first.", true);
  if (tool === "boundary" && v.kind !== "detail") return say("The detail boundary goes on the detail drawing itself (Kind: detail).", true);
  if (tool === "crop" || tool === "axis" || tool === "boundary") {
    await change("view", cur, { [tool]: data });
    return setTool("pan");
  }
  const want = tool === "section_line" ? "section" : "detail", parent = cur;
  const choice = await choose(`Which ${want} drawing is this?`, [
    ...st.views.filter((c) => c.kind === want && c.id !== cur).map((c) => [label(c), c.id]), [`Add a new ${want} drawing…`, "+"]]);
  if (!choice) return;
  const child = choice === "+" ? (await addDrawings(want))[0] : choice;
  if (!child) return;
  await take(await ask("link", [parent, child, data]));
  if (choice !== "+") say(`Linked to ${label(st.views.find((x) => x.id === child))}.`);
  setTool("pan");
}

function dialog(title, ...body) {
  const d = $("dlg");
  d.replaceChildren(el("h3", { textContent: title }), ...body);
  if (!d.open) d.showModal();
  return new Promise((r) => { d.returnValue = ""; d.onclose = () => r(d.returnValue); });
}
async function choose(title, options) {
  const list = el("div", { className: "list" }, ...options.map(([t, val]) => btn(t, () => $("dlg").close(val))));
  return dialog(title, list, el("div", { className: "row" }, btn("Cancel", () => $("dlg").close(""))));
}

// A size as typed: 12.5, 2 cm, 1 1/2 in, 20 + 1.5 (the desktop app reads the same)
const sizeInput = (v) => el("input", { type: "text", className: "size", autocomplete: "off", placeholder: "mm, or 2 cm, 3/8 in", value: v ? String(+(+v).toFixed(5)) : "", required: true });
async function askLength(title, text, now) {
  const val = sizeInput(now);
  const p = dialog(title, el("form", { method: "dialog" }, el("label", { className: "f" }, el("span", { textContent: text }), val),
    el("div", { className: "row" }, btn("Cancel", (e) => { e.preventDefault(); $("dlg").close(""); }), el("button", { className: "primary", value: "ok", textContent: "OK" }))));
  val.focus();
  if ((await p) !== "ok") return null;
  const mm = await send("length", [val.value]);
  if (!mm) say(`"${val.value}" can't be read as a size.`, true);
  return mm;
}

async function editDim(d) {
  const val = d.orient === "ang" ? el("input", { type: "number", className: "size", inputMode: "decimal", step: "any", value: d.value || "", required: true }) : sizeInput(d.value);
  const lab = el("input", { type: "text", value: d.label });
  const kinds = { h: "Horizontal", v: "Vertical", a: "Straight", d: "Diameter Ø", r: "Radius R" };
  const kind = el("select", {}, ...Object.entries(kinds).map(([k, t]) => new Option(t, k, false, k === d.orient)));
  const sys = el("select", {}, ...["US / Canada", "UK / Australia", "EU (ISO)"].map((t, i) => new Option(t, i)));
  const size = el("input", { type: "text", placeholder: "e.g. 7" });
  size.oninput = async () => { const mm = await send("ring_size", [+sys.value, size.value]).catch(() => null); if (mm) val.value = mm; };
  sys.onchange = size.oninput;
  const f = (t, i) => el("label", { className: "f" }, el("span", { textContent: t }), i);
  const form = el("form", { method: "dialog" },
    f(d.orient === "ang" ? "Angle (°)" : "Size", val), d.orient === "ang" ? null : f("Measures", kind), f("Label", lab),
    d.orient === "ang" ? null : el("details", {}, el("summary", { textContent: "From a ring size", className: "note" }), f("System", sys), f("Size", size)),
    el("div", { className: "row" }, btn("Cancel", (e) => { e.preventDefault(); $("dlg").close(""); }),
      el("button", { className: "primary", value: "ok", textContent: "OK" })));
  const p = dialog("Dimension", form);
  val.focus();
  if ((await p) !== "ok") return null;
  const value = d.orient === "ang" ? +val.value : await send("length", [val.value]);
  if (!(value > 0)) { say(`"${val.value}" can't be read as a size. Try 12.5, 2 cm or 3/8 in.`, true); return null; }
  return { ...d, value, label: lab.value.trim(), orient: d.orient === "ang" ? "ang" : kind.value };
}

// ------------------------------------------------------------------ panels
async function startStraighten() {
  const id = cur;
  draw.corners = null;
  setTool("straighten");
  const r = await ask("find_sheet", [id]);
  if (id !== cur || draw.tool !== "straighten") return;
  draw.corners = r.corners;
  draw.fit();
  say(r.found ? "The paper's corners were found. Drag any that are off, then press Straighten." : HINT.straighten);
  renderBar();
}
async function doStraighten(ratio) {
  const c = draw.corners;
  setTool("pan");
  say("Straightening…");
  await take(await ask("straighten", [cur, c, ratio]));
  readOutline();
}
function setTool(t) {
  draw.relief = view()?.reliefs.find((r) => r.id === curRelief);
  draw.setTool(t);
  say(HINT[t]);
  renderTools();
  renderBar();
}
async function select(id) {
  cur = id;
  curStep = view()._step;
  curRelief = view().reliefs[0]?.id || null;
  document.body.dataset.sheet = "";
  tab("drawing");
  await render();
  readOutline();
}
function tab(t) {
  document.body.dataset.tab = t;
  for (const b of document.querySelectorAll("header nav button")) b.setAttribute("aria-selected", b.dataset.tab === t);
  if (t === "model") { ensureViewer().resize(); say(st?.hasModel ? "Drag to turn, pinch to zoom, two fingers to move." : "Press Build to make the 3D model."); }
  renderRight();
}
function ensureViewer() {
  if (!viewer) { viewer = new Viewer($("view3d")); viewer.setLook(light, schema.metals, schema.backgrounds); }
  return viewer;
}

async function render() {
  $("undo").disabled = !st.canUndo || busy;
  $("redo").disabled = !st.canRedo || busy;
  $("build").disabled = !st.views.length || busy;
  const v = view();
  for (const x of st.views) await picture(x.image_path);
  for (const r of v?.reliefs || []) draw.reliefImages.set(r.id, await picture(r.image_path));
  draw.set(v, v && images.get(v.image_path), v ? st.views.filter((c) => c.parent === v.id) : []);
  draw.relief = v?.reliefs.find((r) => r.id === curRelief);
  $("empty").replaceChildren(...(v ? [] : [
    el("p", { textContent: "Quickest: photograph a front, side and top drawing (or one sheet with all of them) and get a castable model in one go." }),
    btn("Drawings to model", startCast, "primary"),
    el("p", { textContent: "Or build it step by step: add drawings and sections, mark the sizes on them, then press Build." }),
    btn("Add drawings", () => addDrawings()), btn("Try the ring example", openExample)]));
  renderLeft(); renderRight(); renderTools(); renderBar();
}

function renderLeft() {
  const kids = [];
  st.steps.forEach((s, i) => {
    const box = el("div", { className: "step" });
    box.append(btn(`${i + 1}. ${s.name} (${s.stone ? s.stone.setting + " stone" : s.op})${s.enabled ? "" : ", off"}`, () => { curStep = s.id; tab("drawing"); renderLeft(); }, curStep === s.id ? "sel" : ""));
    const inStep = st.views.filter((v) => v._step === s.id), ids = new Set(inStep.map((v) => v.id));
    const add = (v, child) => {
      const b = el("button", { className: "view" + (v.id === cur ? " sel" : "") + (child ? " child" : ""), onclick: () => select(v.id) },
        el("img", { src: thumbs.get(v.image_path) || "", alt: "" }),
        el("span", {}, label(v), el("small", { textContent: v.kind + (v.id === st.base ? ", base" : "") + (v.origin || ["detail", "reference", "path"].includes(v.kind) ? "" : ", no origin") })));
      box.append(b);
      inStep.filter((c) => c.parent === v.id && c !== v).forEach((c) => add(c, true));
    };
    inStep.filter((v) => !v.parent || !ids.has(v.parent)).forEach((v) => add(v));
    kids.push(box);
  });
  $("left").replaceChildren(el("h2", { textContent: "Steps and drawings" }), ...kids,
    el("div", { className: "row" }, btn("+ Drawings", () => addDrawings()), btn("+ Step", async () => {
      const r = await ask("add_step"); curStep = r.id; await take(r.state);
    }), btn("+ Stone", async () => {
      const r = await ask("add_stone"); curStep = r.id; await take(r.state);
      tab("drawing");
      document.body.dataset.sheet = "right";
      const g = document.querySelector('#right [data-group="Stone and setting"]');
      if (g) { g.open = true; g.scrollIntoView(); }
      say("Stone added as a step. Set it up in Settings, then Build.");
    })),
    el("div", { className: "row" }, btn("▲", async () => take(await ask("move_step", [curStep, -1]))), btn("▼", async () => take(await ask("move_step", [curStep, 1]))),
      btn("Delete step", removeStep)),
    ...(st.canCast ? [btn("Drawings to model", startCast, "wide")] : []),
    btn("Build to this step", () => build(curStep), "quiet"));
}
async function removeStep() {
  const s = step(), n = st.views.filter((v) => v._step === s.id).length;
  if (n && (await choose(`Delete ${s.name} and its ${n} drawing${n > 1 ? "s" : ""}?`, [["Delete", "y"]])) !== "y") return;
  await take(await ask("remove_step", [s.id]));
}

const openGroups = new Set(JSON.parse(localStorage.groups || '["Drawing","Dimensions","Scale and line up","Step","Depth map","Export","Drawings and parts","Overall size (mm)","Casting"]'));
function group(title, ...kids) {
  kids = kids.filter(Boolean);
  const d = el("details", { className: "group", open: openGroups.has(title) }, el("summary", { textContent: title }), el("div", {}, ...kids));
  d.dataset.group = title;
  d.ontoggle = () => { d.open ? openGroups.add(title) : openGroups.delete(title); localStorage.groups = JSON.stringify([...openGroups]); };
  return d;
}
function shown(when, obj) { return (when || []).every(([k, vals]) => vals.includes(obj[k])); }

function fields(groups, obj, set) {
  return groups.filter((g) => shown(g.when, obj)).map((g) => {
    const fs = g.fields.filter((f) => shown(f.when, obj)).map((f) => field(f, obj, set));
    return fs.length ? group(g.title, ...fs) : null;
  }).filter(Boolean);
}
function field(f, obj, set) {
  const v = obj[f.key], send1 = (x) => set({ [f.key]: x });
  let input;
  const number = (value, cb) => {
    const i = el("input", { type: "number", inputMode: f.min >= 0 ? "decimal" : "text", step: f.type === "int" ? 1 : "any", value: value == null ? "" : +(+value).toFixed(5) });
    if (f.min != null) i.min = f.min;
    if (f.max != null) i.max = f.max;
    i.onchange = () => {
      if (f.empty && i.value.trim() === "") return cb(null);
      let x = parseFloat(i.value);
      if (Number.isNaN(x)) { i.value = value; return; }
      x = Math.min(f.max ?? Infinity, Math.max(f.min ?? -Infinity, x));
      i.value = x;
      cb(x);
    };
    return i;
  };
  if (f.type === "bool") input = el("input", { type: "checkbox", checked: v, onchange: () => send1(input.checked) });
  else if (f.type === "number" || f.type === "int") input = number(v, send1);
  else if (f.type === "vec3") input = el("span", { className: "vec" }, ...v.map((x, i) => number(x, (n) => send1(v.map((o, j) => (j === i ? n : o))))));
  else if (f.type === "text") input = el("input", { type: "text", value: v, onchange: () => send1(input.value.trim()) });
  else {
    const opts = f.type === "choice" ? f.options.map((o) => [o, o])
      : f.type === "step" ? st.steps.map((s, i) => [s.id, `${i + 1}. ${s.name}`])
      : [["", "none"], ...st.views.filter((x) => x.kind === "path" && x !== obj).map((x) => [x.id, label(x)])];
    const now = f.type === "step" ? obj._step : v;
    input = el("select", { onchange: () => send1(input.value) }, ...opts.map(([k, t]) => new Option(t, k, false, k === now)));
  }
  return el("label", { className: "f" + (f.type === "vec3" ? " wide" : "") }, el("span", { textContent: f.label }), input);
}

function renderRight() {
  if (!st) return;
  if ($("right").contains(document.activeElement) && document.activeElement.matches("input[type=range]")) return;
  const keep = $("right").scrollTop;
  $("right").replaceChildren(...(document.body.dataset.tab === "model" ? modelPanel() : drawingPanel()));
  $("right").scrollTop = keep;
}

function drawingPanel() {
  const v = view(), out = [];
  if (v) {
    const set = (f) => change("view", v.id, f);
    const [first, ...rest] = fields(schema.view, v, set);
    out.push(first, group("Dimensions",
      ...v.dimensions.map((d, i) => el("div", { className: "dim" },
        btn(`${{ h: "↔", v: "↕", a: "⤢", d: "Ø", r: "R", ang: "∠" }[d.orient]} ${+d.value.toFixed(4)}${d.orient === "ang" ? "°" : ""} ${d.label}`, async () => {
          draw.selected = i; draw.draw();
          const n = await editDim(d);
          if (n) set({ dimensions: v.dimensions.map((x, j) => (j === i ? n : x)) });
        }, draw.selected === i ? "on" : ""),
        el("button", { textContent: "✕", ariaLabel: "Delete dimension", onclick: () => { draw.selected = -1; set({ dimensions: v.dimensions.filter((_, j) => j !== i) }); } }))),
      v.dimensions.length ? null : el("p", { className: "note", textContent: "None yet. Pick Dimension below the drawing and drag between two points." })));
    if (["front", "side", "top", "section"].includes(v.kind)) out.push(lineUpPanel(v));
    out.push(...rest);
    if (["front", "side", "top"].includes(v.kind)) out.push(depthPanel(v));
    const clear = [["crop", "Clear crop"], ["origin", "Clear origin"], ["axis", "Clear axis"], ["scale_line", "Clear scale line"], ["boundary", "Clear boundary"]].filter(([k]) => v[k]);
    out.push(el("div", { className: "row" }, ...clear.map(([k, t]) => btn(t, () => set({ [k]: null }))),
      v.parent ? btn("Unlink", () => set({ parent: null, marker: null })) : null,
      btn("Remove drawing", async () => { await take(await ask("remove_view", [v.id])); readOutline(); })));
  }
  const s = step();
  out.push(el("h2", { textContent: "This step" }));
  if (s.stone) out.push(...fields(schema.stone, s.stone, (f) => change("stone", s.id, f)),
    el("p", { className: "note", textContent: `About ${s._carats} ct. Turn about Y sets its place around the ring (0 = 12 o'clock), Repeat makes more of the same.` }));
  out.push(...fields(schema.step, s, (f) => change("step", curStep, f)));
  out.push(el("h2", { textContent: "Whole model" }), ...fields(schema.workspace, st.workspace, (f) => change("workspace", "", f)),
    ...fields(schema.settings, st.settings, (f) => change("settings", "", f)));
  return out;
}

function lineUpPanel(v) {
  const base = st.views.find((x) => x.id === st.base), a = draw.aid?.id === v.id ? draw.aid : null;
  const pickOne = (text, opts, now, cb) => { const s = el("select", { onchange: () => { cb(s.value); readAid(cur); } }, ...opts.map(([k, n]) => new Option(n, k, false, k === now))); return el("label", { className: "f" }, el("span", { textContent: text }), s); };
  const others = st.views.filter((x) => x !== v && ["front", "side", "top", "section"].includes(x.kind));
  return group("Scale and line up",
    v === base ? el("p", { className: "note", textContent: "This is the base drawing: the others take their scale and origin from it." })
      : btn("Make this the base drawing", async () => { await take(await ask("set_base", [v.id])); readOutline(); }),
    a ? el("p", { className: "note", textContent: a.info }) : null,
    ...(others.length ? [
      pickOne("Show over it", [["base", "Base drawing" + (base ? "" : " (none)")], ["off", "Nothing"], ["all", "All of this step"], ...others.map((x) => [x.id, label(x)])], overlay, (x) => (overlay = x)),
      pickOne("Placed", [["beside", "Beside, like a sheet"], ["on top", "On top"]], placement, (x) => (placement = x))] : []),
    ...(a?.matches || []).map((m) => el("p", { className: "match " + (m.ok ? "ok" : "off"), textContent: m.text })),
    a?.canLineUp ? btn("Line up with the base drawing", async () => { await take(await ask("line_up", [v.id])); readOutline(); say("Lined up by outline."); }, "wide") : null);
}

function depthPanel(v) {
  const r = v.reliefs.find((x) => x.id === curRelief), id = r && `${v.id}/${r.id}`;
  const add = btn("Add depth map…", async () => {
    const [f] = await pick("image/*");
    if (!f) return;
    // PNG goes in untouched (it may be 16-bit); anything else is decoded by the browser first
    const p = f.type === "image/png" ? { name: f.name, bytes: new Uint8Array(await f.arrayBuffer()) } : await photo(f, 4000);
    const a = await ask("addRelief", { view: v.id, name: p.name }, p.bytes);
    curRelief = a.id;
    await take(a.state);
    setTool("relief");
  });
  const letters = btn("Add lettering…", () => addLettering(v));
  if (!r) return group("Depth map", el("p", { className: "note", textContent: "A grey image where white is high: filigree, engraving or texture laid onto this view." }), el("div", { className: "row" }, add, letters));
  return group("Depth map",
    v.reliefs.length > 1 ? el("select", { onchange: (e) => { curRelief = e.target.value; render(); } }, ...v.reliefs.map((x) => new Option(x.name, x.id, false, x === r))) : null,
    btn(r.applied ? "Move again" : "Apply", async () => { await change("relief", id, { applied: !r.applied }); setTool(r.applied ? "relief" : "pan"); }, r.applied ? "" : "primary"),
    ...schema.relief.flatMap((g) => g.fields).filter((f) => shown(f.when, r)).map((f) => field(f, r, (x) => change("relief", id, x))),
    el("div", { className: "row" }, add, letters, btn("Remove", async () => take(await ask("remove_relief", [id])))));
}

// ---- a line of text as a depth map, drawn in one of the device's own fonts
const FONTS = ["Georgia", "Times New Roman", "Palatino", "Baskerville", "Didot", "Helvetica Neue", "Arial", "Futura", "Gill Sans", "Optima", "Copperplate",
  "Snell Roundhand", "Zapfino", "Savoye LET", "Bradley Hand", "Noteworthy", "Courier New", "serif", "sans-serif", "cursive"];
function hasFont(f) {
  if (/^(serif|sans-serif|cursive)$/.test(f)) return true;
  const g = el("canvas").getContext("2d"), w = (s) => { g.font = `72px ${s}`; return g.measureText("mmRgil&7").width; };
  return ["serif", "sans-serif", "monospace"].some((b) => w(`"${f}", ${b}`) !== w(b));
}
function textPicture(text, font, cap) {      // {canvas, cap}: white on black, capitals about `cap` px high
  const c = el("canvas"), g = c.getContext("2d"), set = (px) => (g.font = `${font.style} ${px}px "${font.name}", ${font.name}`);
  set(400);
  const px = (400 * cap) / (g.measureText("H").actualBoundingBoxAscent || 280);
  const lay = (size) => {
    set(size);
    if (!font.spacing) { const m = g.measureText(text); return { m, at: null, l: m.actualBoundingBoxLeft, r: m.actualBoundingBoxRight, a: m.actualBoundingBoxAscent, d: m.actualBoundingBoxDescent }; }
    let x = 0;
    const at = [...text].map((ch) => { const o = [ch, x]; x += g.measureText(ch).width * (1 + font.spacing / 100); return o; }), m = g.measureText(text);
    return { at, l: m.actualBoundingBoxLeft, r: x + size * 0.3, a: m.actualBoundingBoxAscent, d: m.actualBoundingBoxDescent };
  };
  let L = lay(px);
  const k = Math.min(1, 8000 / (L.l + L.r));  // a very long line: fewer pixels per letter
  if (k < 1) L = lay(px * k);
  c.width = Math.ceil(L.l + L.r) + 24; c.height = Math.ceil(L.a + L.d) + 24;
  set(px * k);                                // sizing a canvas resets its font
  g.fillStyle = "#000"; g.fillRect(0, 0, c.width, c.height);
  g.fillStyle = "#fff";
  const x = 12 + L.l, y = 12 + L.a;
  L.at ? L.at.forEach(([ch, dx]) => g.fillText(ch, x + dx, y)) : g.fillText(text, x, y);
  return { canvas: c, cap: g.measureText("H").actualBoundingBoxAscent };
}
async function addLettering(v) {
  const [right, up] = v._frame, opt = (o) => el("select", {}, ...o.map(([k, t]) => new Option(t, k)));
  const num = (value, min) => el("input", { type: "number", inputMode: "decimal", step: "any", min, value });
  const text = el("input", { type: "text", required: true, placeholder: "Your text", autocomplete: "off" });
  const font = opt(FONTS.filter(hasFont).map((f) => [f, f])), bold = el("input", { type: "checkbox" }), ital = el("input", { type: "checkbox" });
  const height = num(3, 0.3), depth = num(0.3, 0.01), space = num(0, -50), style = opt(schema.lettering.map((x) => [x, x]));
  const where = opt([["", "Straight onto this view"], ...[right, up].flatMap((a) => [[a, `Around a band whose axis is ${a}`], [a + "i", `Inside a band whose axis is ${a}`]])]);
  const show = el("div", { className: "sample" });
  const make = (cap) => textPicture(text.value.trim(), { name: font.value, style: `${ital.checked ? "italic" : ""} ${bold.checked ? "bold" : ""}`, spacing: +space.value || 0 }, cap);
  const again = () => show.replaceChildren(...(text.value.trim() ? [make(48).canvas] : []));
  for (const i of [text, font, bold, ital, space]) i.oninput = again;
  const f = (t, i) => el("label", { className: "f" }, el("span", { textContent: t }), i);
  const ok = await dialog("Add lettering", el("form", { method: "dialog" }, f("Text", text), f("Font", font), f("Bold", bold), f("Italic", ital), show,
    f("Height of the capitals (mm)", height), f("Style", style), f("Depth (mm)", depth), f("Extra letter spacing (%)", space), f("Place", where),
    el("div", { className: "row" }, btn("Cancel", (e) => { e.preventDefault(); $("dlg").close(""); }), el("button", { className: "primary", value: "ok", textContent: "Add" }))));
  if (ok !== "ok" || !text.value.trim() || !(+height.value > 0) || !(+depth.value > 0)) return;
  const p = make(260), blob = await new Promise((r) => p.canvas.toBlob(r, "image/png"));
  const r = await ask("addLettering", { view: v.id, text: text.value.trim(), cap: p.cap, height: +height.value, depth: +depth.value, style: style.value, where: where.value },
    new Uint8Array(await blob.arrayBuffer()));
  curRelief = r.id;
  await take(r.state);
  say("Lettering placed in the middle of the drawing. Press Move again to put it somewhere else.");
}

function setLight(f) {
  Object.assign(light, f);
  localStorage.light = JSON.stringify(light);
  viewer?.setLook(light, schema.metals, schema.backgrounds);
}
function modelPanel() {
  const pickOne = (t, opts, now, cb) => { const s = el("select", { onchange: () => cb(s.value) }, ...opts.map(([k, n]) => new Option(n, k, false, k === now))); return el("label", { className: "f" }, el("span", { textContent: t }), s); };
  const slide = (t, k, min, max) => { const i = el("input", { type: "range", min, max, step: (max - min) / 100, value: light[k], oninput: () => setLight({ [k]: +i.value }) }); return el("label", { className: "f" }, el("span", { textContent: t }), i); };
  const same = (o) => Object.keys(o).map((k) => [k, k]);
  const step3d = !castMode;                  // the drawings-to-model route makes a mesh, not a CAD solid
  return [
    ...(castMode ? castPanel() : []),
    group("Export",
      el("div", { className: "row" }, ...["3mf", "stl", ...(step3d ? ["step"] : [])].map((f) => el("button", { textContent: f.toUpperCase(), disabled: !st.hasModel || busy, onclick: () => (f === "step" ? exportStep() : exportAs(f)) }))),
      el("button", { textContent: thinOn ? "Hide thin walls" : "Check wall thickness", disabled: !st.hasModel || busy, onclick: checkWalls }),
      step3d && el("button", { textContent: "Compare with the drawings", disabled: !st.hasModel || busy, onclick: compare }),
      step3d && el("button", { textContent: "Drawing sheet with sizes…", disabled: !st.hasModel || busy, onclick: sheet }),
      el("button", { textContent: "Share the 3D view…", disabled: !st.hasModel || busy, onclick: share3d }),
      el("p", { className: "note", textContent: "3MF and STL are for printing and casting" + (step3d ? ", STEP is for other CAD programs." : ".") })),
    ...fields(schema.print, st.print, (f) => change("print", "", f)),
    group("Metal and light",
      pickOne("Metal", same(schema.metals), light.metal, (m) => { setLight({ metal: m }); showInfo(); }),
      pickOne("Light", same(schema.presets), light.preset, (p) => { setLight({ ...schema.presets[p], preset: p }); renderRight(); }),
      pickOne("Look", [["metal", "Polished metal"], ["zebra", "Reflection stripes"], ["clay", "Clay"]], light.mode, (m) => setLight({ mode: m })),
      pickOne("Background", same(schema.backgrounds), light.background, (b) => setLight({ background: b })),
      slide("Light direction", "key_az", -180, 180), slide("Light height", "key_el", -10, 90), slide("Main light", "key", 0, 2), slide("Surroundings", "env", 0, 1.5), slide("Exposure", "exposure", 0.3, 2)),
  ];
}

function renderTools() {
  const v = view(), k = v?.kind;
  const fits = { axis: k === "section", boundary: k === "detail", relief: !!v?.reliefs.length, scale_line: ["front", "side", "top", "section"].includes(k), section_line: k !== "section" && k !== "detail", detail_circle: k !== "detail" };
  $("tools").replaceChildren(...(v ? TOOLS.filter(([t]) => fits[t] !== false).map(([t, n]) => {
    const b = btn(n, () => { if (t !== "origin") originQueue = []; t === "straighten" ? startStraighten() : setTool(t); }, draw.tool === t ? "on" : "");
    b.setAttribute("aria-pressed", draw.tool === t);
    return b;
  }) : []));
}
function renderBar() {
  const v = view(), kids = [];
  if (v && originQueue.length && draw.tool === "origin") {
    const s = draw.read?.origins?.[0];
    kids.push(el("p", {}, `Set origin: ${label(v)} (${v.kind}). Tap the same physical point on every drawing.`),
      s ? btn(`Use ${s[2]}`, () => onDrawn("origin", [s[0], s[1]])) : null,
      btn("Skip", () => { originQueue.shift(); nextOrigin(); }));
  } else if (v && draw.tool === "straighten") {
    const paper = el("select", { ariaLabel: "Paper" }, ...schema.sheets.map(([n, x]) => new Option(n, x)));
    const go = btn("Straighten", () => doStraighten(+paper.value), "primary");
    go.disabled = !draw.corners;
    kids.push(el("p", {}, "Paper proportions "), paper, go, btn("Cancel", () => setTool("pan")));
  } else if (v && ["erase", "draw_line", "fill"].includes(draw.tool)) {
    const size = (k) => () => { draw.brush = Math.min(60, Math.max(4, draw.brush * k)); say(`Eraser: ${Math.round(draw.brush * 2)} px on the screen. Zoom in for finer work.`); };
    if (draw.tool === "erase") kids.push(btn("Smaller", size(0.7)), btn("Bigger", size(1.43)));
    if (v.touch.length) kids.push(btn("Undo last", () => change("view", v.id, { touch: v.touch.slice(0, -1) })), btn(`Clear touch-ups (${v.touch.length})`, () => change("view", v.id, { touch: [] })));
    kids.push(btn("Done", () => setTool("pan")));
  } else if (v) {
    const toggle = (t, on, cb) => { const b = btn(t, () => { cb(); draw.draw(); renderBar(); }, on ? "on" : ""); b.setAttribute("aria-pressed", on); return b; };
    kids.push(toggle("Snap to lines", draw.snapTo.lines, () => (draw.snapTo.lines = !draw.snapTo.lines)),
      toggle("Snap to grid", draw.snapTo.grid, () => (draw.snapTo.grid = !draw.snapTo.grid)),
      toggle("Grid", draw.show.grid, () => (draw.show.grid = !draw.show.grid)),
      toggle("Outline", draw.show.outline, () => (draw.show.outline = !draw.show.outline)),
      toggle("Curves", draw.show.fitted, () => (draw.show.fitted = !draw.show.fitted)), btn("Fit", () => draw.fit()));
  }
  $("bar").replaceChildren(...kids.filter(Boolean));
}

// ------------------------------------------------------------------ building and files
let info = null;
let castMode = false, castRead = null, castTimer;   // the "Drawings to model" route
function working(on) { busy = on; draw.busy = on; $("build").textContent = on ? "Working…" : "Build"; render(); }

async function build(upto = "") {
  if (busy) return;
  castMode = false;
  await autosave();                          // if the tab runs out of memory, nothing is lost
  working(true);
  tab("model");
  say("Building…");
  try {
    const r = await ask("build", { upto });
    info = r;
    thinOn = false;
    st.hasModel = r.ok;
    if (r.ok) { ensureViewer().show(r.positions, r.normals, r.gems); say("Built. Drag to turn, pinch to zoom."); }
    else { viewer?.clear(); viewer?.draw(); say("The build stopped. See what to fix above.", true); }
    showInfo();
  } finally { working(false); }
}
// Two or three photos, or one sheet with all the drawings, to a castable solid in one go
async function startCast() {
  if (busy) return;
  if (!st.canCast) {
    const files = (await pick("image/*", true)).slice(0, 3);
    if (!files.length) return;
    working(true);
    try {
      const paths = [];
      for (const f of files) {
        say(`Reading ${f.name}…`);
        const p = await photo(f);
        paths.push(await ask("stage", { name: p.name }, p.bytes));
      }
      const r = await ask("photo_set", [paths, curStep]);
      await take(r.state);
      say(r.text);
    } catch (e) { say(e.message, true); return; } finally { working(false); }
  }
  await runCast();
}
async function runCast() {
  if (busy) { castTimer = setTimeout(runCast, 400); return; }
  await autosave();
  castMode = true;
  working(true);
  tab("model");
  say("Finding the parts in the drawings…");
  try {
    castRead = await ask("cast_read");
    renderRight();
    info = await ask("castBuild", { most: Math.min(screen.width, screen.height) < 600 ? 150 : 0 });
    thinOn = false;
    st.hasModel = true;
    ensureViewer().show(info.positions, info.normals, null);
    say(info.cast.some(([k]) => k !== "ok") ? "Done. Read the notes before casting." : "Done. No casting problems found.");
    showInfo();
  } catch (e) {
    st.hasModel = false; info = null; showInfo();
    viewer?.clear(); viewer?.draw();
  } finally { working(false); }
}
async function castChange(fields) {
  await change("parts", "", fields);
  clearTimeout(castTimer);
  castTimer = setTimeout(runCast, 500);
}
async function castTap(v, e) {
  if (busy) return;
  const b = e.currentTarget.getBoundingClientRect();
  const x = v.x + ((e.clientX - b.left) / b.width) * v.w, y = v.y + ((e.clientY - b.top) / b.height) * v.h;
  const a = await ask("cast_area", [v.kind, x, y]);
  if (!a) return say("Tap inside one of the coloured areas.");
  const what = await choose(a.text, [["It's solid", "solid"], ["It's a hole right through", "hole"], ["It's a recess…", "recess"], ["Decide automatically", "auto"]]);
  if (!what) return;
  const depth = what === "recess" ? await askLength("Recess", "How deep", a.depth) : 0;
  if (what === "recess" && !depth) return;
  await take(await ask("cast_mark", [v.kind, x, y, what, depth]));
  await runCast();
}
function castPanel() {
  const ps = st.parts, row = (t, i) => el("label", { className: "f" }, el("span", {}, ...[].concat(t)), i);
  return [
    group("Drawings and parts",
      el("p", { className: "note", textContent: "The same colour is the same part. Tap an area to correct what it is." }),
      ...(castRead?.views || []).map((v) => el("figure", {}, el("img", { src: "data:image/jpeg;base64," + v.jpg, alt: `${v.kind} drawing`, onclick: (e) => castTap(v, e) }), el("figcaption", { textContent: v.kind }))),
      ...(castRead?.parts || []).map((p) => {
        const s = el("select", { onchange: () => { const all = { ...ps.shapes }; s.value === "auto" ? delete all[p.name] : (all[p.name] = s.value); castChange({ shapes: all }); } },
          ...schema.shapes.map(([k, t]) => new Option(t, k, false, k === (ps.shapes[p.name] || "auto"))));
        const dot = el("i", { className: "dot" });
        dot.style.background = p.colour;
        return row([dot, p.name], s);
      })),
    group("Overall size (mm)", ...schema.axes.map(([a, t]) => {
      const i = el("input", { type: "number", inputMode: "decimal", step: "any", min: 0, placeholder: "as drawn", value: ps.size[a] || "" });
      i.onchange = () => { const all = { ...ps.size }; +i.value > 0 ? (all[a] = +i.value) : delete all[a]; castChange({ size: all }); };
      return row(t, i);
    })),
    ...fields(schema.parts, ps, castChange),
    btn("Back to the step-by-step model", () => { castMode = false; build(); }, "quiet"),
  ];
}
function showInfo() {
  if (!info) return $("modelinfo").replaceChildren();
  const list = info.issues.map((i) => el("div", { className: "issue " + i.level, textContent: (i.view ? i.view + ": " : "") + i.message }));
  const size = info.ok ? el("div", { className: "size", textContent: `${info.size.map((x) => x.toFixed(2)).join(" × ")} mm, ${info.weights[light.metal].toFixed(2)} g in ${light.metal}` }) : null;
  if (info.cast) {
    const notes = info.cast.map(([k, t]) => el("div", { className: "issue " + ({ ok: "good", ask: "" }[k] ?? k), textContent: t }));
    const bad = info.cast.filter(([k]) => k !== "ok").length;
    return $("modelinfo").replaceChildren(size, el("details", { className: "issues" }, el("summary", { textContent: bad ? `${bad} thing${bad > 1 ? "s" : ""} to check before casting` : "Ready to cast" }), ...notes));
  }
  const gems = info.stones ? el("div", { className: "size", textContent: info.stones }) : null;
  $("modelinfo").replaceChildren(...[size, gems, list.length ? el("details", { className: "issues", open: !info.ok }, el("summary", { textContent: `${list.length} note${list.length > 1 ? "s" : ""} from the drawing check` }), ...list) : null].filter(Boolean));
}
async function checkWalls() {
  if (thinOn) { viewer.markThin(null); thinOn = false; return renderRight(); }
  working(true);
  say("Checking wall thickness…");
  try { const r = await ask("printCheck"); viewer.markThin(r.thin); thinOn = true; say(r.summary); }
  finally { working(false); }
}

const TYPES = { stl: "model/stl", "3mf": "model/3mf", step: "model/step", sketchcad: "application/octet-stream",
  pdf: "application/pdf", svg: "image/svg+xml", dxf: "image/vnd.dxf", html: "text/html", glb: "model/gltf-binary", usdz: "model/vnd.usdz+zip", png: "image/png" };
async function hand(bytes, ext, note) {
  const file = new File([bytes], `${name}.${ext}`, { type: TYPES[ext] });
  const share = navigator.canShare?.({ files: [file] });
  const url = URL.createObjectURL(file);
  let ar = null;                             // Apple's own viewer: turn it in the hand or see it in the room
  if (ext === "usdz" && el("a").relList.supports?.("ar")) {
    ar = el("a", { href: url, rel: "ar", className: "ar" }, el("img", { src: "./icon-192.png", alt: "" }), "View it in your room");
  }
  await dialog(file.name, note ? el("p", { className: "note", textContent: note }) : null, ar,
    el("div", { className: "row" },
      share ? btn("Share or save to Files", async () => {
        try { await navigator.share({ files: [file] }); $("dlg").close(); }
        catch (e) { if (e.name !== "AbortError") say("Sharing didn't work here. Use Download.", true); }
      }, "primary") : null,
      btn("Download", () => { el("a", { href: url, download: file.name }).click(); $("dlg").close(); }, share ? "" : "primary"),
      btn("Close", () => $("dlg").close())));
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
async function exportStep() {
  const how = !info?.relief ? "step" : await choose("STEP with depth maps", [["Smooth model, without the depth maps", "step"], ["With the depth maps, as flat facets", "step-relief"]]);
  if (how) await exportAs(how);
}
async function sheet() {
  const sel = (o) => el("select", {}, ...o.map(([k, t]) => new Option(t, k)));
  const kind = sel([["pdf", "PDF, to scale"], ["svg", "SVG, to scale"], ["dxf", "DXF, full size"]]), paper = sel(schema.papers.map((p) => [p, p]));
  paper.value = localStorage.paper || "Letter";
  const f = (t, i) => el("label", { className: "f" }, el("span", { textContent: t }), i);
  const ok = await dialog("Drawing sheet", el("p", { className: "note", textContent: "Front, top and side views of the model with its sizes." }),
    el("form", { method: "dialog" }, f("File", kind), f("Paper", paper), el("div", { className: "row" }, btn("Cancel", (e) => { e.preventDefault(); $("dlg").close(""); }), el("button", { className: "primary", value: "ok", textContent: "Make it" }))));
  if (ok !== "ok") return;
  localStorage.paper = paper.value;
  await exportAs(kind.value, paper.value);
}
async function share3d() {
  const how = await choose("Share the 3D view", [["A page that opens in any browser", "html"], ["For iPhone, iPad and Mac (3D and in your room)", "usdz"], ["For the web, Android and 3D programs", "glb"]]);
  if (how) await exportAs(how);
}
async function compare() {
  working(true);
  say("Comparing with the drawings…");
  let ms;
  try { ms = await ask("match_check"); } finally { working(false); }
  if (!ms.length) return say("There is no front, side or top drawing to compare with.");
  const off = ms.filter((m) => !m.ok).length;
  say(off ? `${off} of ${ms.length} drawings differ from the model.` : `All ${ms.length} drawings match the model.`);
  await dialog("Model against drawings", el("div", { className: "compare" }, ...ms.flatMap((m) => [el("p", { className: "match " + (m.ok ? "ok" : "off"), textContent: m.text }),
    el("img", { src: "data:image/png;base64," + m.png, alt: "" })])), el("div", { className: "row" }, btn("Close", () => $("dlg").close(), "primary")));
}
async function exportAs(format, paper = "A4") {
  working(true);
  const ext = format.split("-")[0];
  say(`Writing ${ext.toUpperCase()}…`);
  let r;
  try { r = await ask("export", { format, name, metal: light.metal, paper }); } finally { working(false); }
  say("Ready.");
  await hand(r.bytes, ext, r.note);
}

async function load(bytes, title) {
  const s = await ask("open", { name: "project" }, bytes);
  name = localStorage.name = title;
  images.clear(); thumbs.clear(); draw.reliefImages.clear();
  info = null; castMode = false; castRead = null; viewer?.clear(); viewer?.draw(); showInfo();
  cur = curStep = curRelief = null; originQueue = [];
  await take(s);
  setTool("pan");
  readOutline();
}
async function openExample() {
  const r = await fetch("./example.sketchcad");
  if (!r.ok) return say("The example couldn't be loaded.", true);
  await load(new Uint8Array(await r.arrayBuffer()), "ring");
  tab("drawing");
}
async function menu() {
  const act = await choose(name, [["Rename", "rename"], ["Save project (one file)", "save"], ["Open project…", "open"], ["New project", "new"],
    ["Open the ring example", "example"], ["Save a picture of the 3D view", "png"]]);
  const sure = async (t) => !st.views.length || (await choose(`${t} replaces the project that's open. Save it first if you want to keep it.`, [["Go ahead", "y"]])) === "y";
  if (act === "save") await hand((await ask("save")).bytes, "sketchcad", "Holds the drawings and all settings. Open it here on another device, or with File, Open project in the desktop app.");
  else if (act === "png") { if (viewer?.mesh) await hand(await viewer.image(), "png"); else say("Build the model first.", true); }
  else if (act === "open") {
    const [f] = await pick("");
    if (!f) return;
    if (f.name.endsWith(".json")) return say("That file doesn't include its images. In the desktop app, use File, Save as one file.", true);
    if (await sure("Opening a project")) await load(new Uint8Array(await f.arrayBuffer()), f.name.replace(/\.sketchcad.*$/, ""));
  } else if (act === "example") { if (await sure("The example")) await openExample(); }
  else if (act === "new") {
    if (!(await sure("A new project"))) return;
    images.clear(); thumbs.clear(); info = null; castMode = false; castRead = null; viewer?.clear(); showInfo();
    name = localStorage.name = "part"; cur = curStep = null; originQueue = [];
    await take(await ask("new"));
    tab("drawing");
  } else if (act === "rename") {
    const i = el("input", { type: "text", value: name });
    const ok = await dialog("Name", el("form", { method: "dialog" }, i, el("div", { className: "row" }, el("button", { className: "primary", value: "ok", textContent: "OK" }))));
    if (ok === "ok" && i.value.trim()) { name = localStorage.name = i.value.trim().replace(/[\\/:*?"<>|]/g, "_"); autosave(); }
  }
}

// ------------------------------------------------------------------ start
$("menu").onclick = menu;
$("undo").onclick = async () => { await take(await ask("undo")); readOutline(); };
$("redo").onclick = async () => { await take(await ask("redo")); readOutline(); };
$("build").onclick = () => build();
document.querySelectorAll("header nav button").forEach((b) => (b.onclick = () => tab(b.dataset.tab)));
document.querySelectorAll("footer button").forEach((b) => (b.onclick = () => { document.body.dataset.sheet = document.body.dataset.sheet === b.dataset.sheet ? "" : b.dataset.sheet; }));
document.querySelector("main").addEventListener("pointerdown", () => (document.body.dataset.sheet = ""));
$("viewbar").replaceChildren(...["front", "side", "top", "3/4"].map((n) => btn(n[0].toUpperCase() + n.slice(1), () => viewer?.look(n))));
addEventListener("keydown", (e) => {
  if (e.target.matches("input, select") || $("dlg").open || busy || !(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "z") return;
  e.preventDefault();
  $(e.shiftKey ? "redo" : "undo").click();
});
events.boot = ({ text, part }) => { $("boottext").textContent = text; $("bootbar").value = part; };
events.progress = ({ text }) => say(text);
events.fatal = (err) => {
  $("boot").classList.remove("done");
  $("boot").firstElementChild.replaceChildren(el("b", { textContent: "SKETCHCAD" }), el("p", { textContent: `The CAD engine stopped: ${err}` }),
    el("p", { className: "note", textContent: "Your project was saved on this device. Reloading brings it back." }), btn("Reload", () => location.reload(), "primary"));
};
if ("serviceWorker" in navigator) navigator.serviceWorker.register("./sw.js").catch(console.error);
navigator.storage?.persist?.();

schema = await ready;
light = { ...schema.lighting, ...JSON.parse(localStorage.light || "{}") };
if (!schema.metals[light.metal]) light = { ...schema.lighting };
$("boot").classList.add("done");
tab("drawing");
const saved = await store.get("autosave").catch(() => null);
try {
  if (saved) await load(saved.bytes, saved.name);
  else await take(await ask("state"));
} catch {
  await take(await ask("new"));
}
document.body.dataset.ready = "1";

if (new URLSearchParams(location.search).has("selftest")) import("./selftest.js");
