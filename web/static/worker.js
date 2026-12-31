// Runs SketchCAD's own Python package in the page: Pyodide (Python for WebAssembly), the
// CAD kernel, OpenCV and manifold, all fetched from this site. Nothing is sent anywhere.
import { loadPyodide } from "./engine/pyodide/pyodide.mjs";
import ManifoldModule from "./engine/manifold/manifold.js";

let py, bridge;

const FILES = {
  addView: (a, d) => json(bridge.add_view.callKwargs(a.name, d, { step: a.step || "", kind: a.kind || "" })),
  addRelief: (a, d) => json(bridge.add_relief(a.view, a.name, d)),
  addLettering: (a, d) => json(bridge.add_lettering(a.view, py.toPy(a), d)),
  stage: (a, d) => bridge.write_file(a.name, d),
  open: (a, d) => json(bridge.open_file(a.name, d)),
};

function json(proxy) {
  const out = JSON.parse(py.globals.get("json").dumps(proxy));
  proxy.destroy?.();
  return out;
}

function takeFile(path) {
  const bytes = py.FS.readFile(path);
  py.FS.unlink(path);
  return bytes;
}

let mesh = null; // the previewed surface, kept for the wall check

async function boot() {
  const manifest = await (await fetch("./engine/manifest.json")).json();
  let done = 0;
  const step = (text) => postMessage({ type: "boot", text, part: Math.min(1, done / manifest.bytes) });
  const get = async (f) => {
    const r = await fetch("./engine/" + f.file);
    if (!r.ok) throw new Error(`Couldn't download ${f.file} (${r.status}).`);
    const reader = r.body.getReader(), out = new Uint8Array(f.size);
    let at = 0;
    for (;;) {
      const { done: end, value } = await reader.read();
      if (end) break;
      if (at + value.length > out.length) throw new Error(`${f.file} is not the expected size.`);
      out.set(value, at);
      at += value.length;
      done += value.length;
      step("Loading the CAD engine");
    }
    if (at !== f.size) throw new Error(`${f.file} was cut short. Check the connection and reload.`);
    return out;
  };
  step("Starting");
  const wasm = await ManifoldModule({ locateFile: () => new URL("./engine/manifold/manifold.wasm", import.meta.url).href });
  wasm.setup();
  globalThis.manifoldWasm = wasm;
  py = await loadPyodide({ indexURL: new URL("./engine/pyodide/", import.meta.url).href });
  const site = py.runPython("import site; site.getsitepackages()[0]");
  for (const f of manifest.wheels) {
    let bytes = await get(f);                          // one at a time: memory is tight on a phone
    py.unpackArchive(bytes, "wheel", { extractDir: site });
    bytes = null;
  }
  py.unpackArchive(await get(manifest.app), "zip", { extractDir: "/app" });
  postMessage({ type: "boot", text: "Starting the CAD engine", part: 1 });
  py.runPython(`
import sys, json, importlib
sys.path.insert(0, "/app")
importlib.invalidate_caches()
import bridge
import cadquery  # now, so the first build doesn't have to wait for it
`);
  bridge = py.globals.get("bridge");
  return JSON.parse(bridge.call("schema", "[]"));
}

const ready = boot();
ready.then((schema) => postMessage({ type: "ready", schema }),
  (e) => postMessage({ type: "fatal", error: String(e.message || e) }));

function built(r) {                         // adds the preview mesh to a build's answer
  mesh = null;
  if (!r.ok) return r;
  const pair = bridge.preview_mesh();
  const [p, n] = [pair.get(0), pair.get(1)];
  mesh = { positions: p.toJs().slice(), normals: n.toJs().slice() };
  p.destroy(); n.destroy(); pair.destroy();
  const gems = bridge.stones_mesh();
  if (gems) {
    const parts = [0, 1, 2].map((i) => gems.get(i));
    r.gems = parts.map((x) => { const a = x.toJs().slice(); x.destroy(); return a; });
    gems.destroy();
  }
  r.positions = mesh.positions.slice();
  r.normals = mesh.normals.slice();
  return r;
}

const SPECIAL = {
  castBuild(a) { return built(json(bridge.cast_build((t) => postMessage({ type: "progress", text: t + "…" }), a.most || 0))); },
  build(a) { return built(json(bridge.build((t) => postMessage({ type: "progress", text: t }), a.upto || ""))); },
  export(a) {
    const r = json(bridge.export(a.format, a.name, a.metal || "18k yellow gold", a.paper || "A4"));
    r.bytes = takeFile(r.path);
    return r;
  },
  image(a) { return { bytes: py.FS.readFile(a[0]) }; },
  save() { return { bytes: takeFile(bridge.save()) }; },
  printCheck() {
    const d = bridge.print_check();
    const rep = d.get("report");
    const m = bridge.thin_mask(rep, py.toPy(mesh.positions), py.toPy(mesh.normals));
    const out = { summary: d.get("summary"), thin: m.toJs().slice() };
    m.destroy(); rep.destroy(); d.destroy();
    return out;
  },
};

function plainError(e) {
  // The last line of a Python traceback carries the message; the rest goes to the console.
  const lines = String(e.message || e).trim().split("\n");
  console.error(e);
  return lines[lines.length - 1].replace(/^[\w.]*(Error|Exception): /, "");
}

onmessage = async ({ data: { id, cmd, args, bytes } }) => {
  try {
    await ready;
    let result;
    if (SPECIAL[cmd]) result = SPECIAL[cmd](args || {});
    else if (FILES[cmd]) result = FILES[cmd](args, bytes);
    else result = JSON.parse(bridge.call(cmd, JSON.stringify(args || [])));
    const move = ["positions", "normals", "bytes", "thin"].map((k) => result?.[k]?.buffer).filter(Boolean);
    postMessage({ type: "result", id, result }, [...new Set(move)]);
  } catch (e) {
    postMessage({ type: "result", id, error: plainError(e) });
  }
};
