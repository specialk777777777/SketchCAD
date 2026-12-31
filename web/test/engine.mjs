// Runs the Python test suite inside the browser version's engine (web/dist), under Node.
// Usage: node web/test/engine.mjs [pytest arguments]
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const engine = path.join(root, "web", "dist", "engine");
const at = (...p) => pathToFileURL(path.join(engine, ...p)).href;
const { loadPyodide } = await import(at("pyodide", "pyodide.mjs"));
// manifold.js is an ES module, but npm's package.json, which says so, isn't part of the site
const copy = path.join(root, "web", ".cache", "manifold.mjs");
fs.copyFileSync(path.join(engine, "manifold", "manifold.js"), copy);
const manifold = await (await import(pathToFileURL(copy).href)).default({ locateFile: () => path.join(engine, "manifold", "manifold.wasm") });
manifold.setup();
globalThis.manifoldWasm = manifold;

const tests = path.join(root, "web", ".cache", "test-wheels");
if (!fs.existsSync(tests))
  execFileSync(process.env.PYTHON || "python3", ["-m", "pip", "download", "-q", "--no-deps", "-d", tests,
    "pytest==9.2.0", "pluggy==1.7.0", "iniconfig", "packaging", "pygments", "trimesh==5.2.6"], { stdio: "inherit" });

const py = await loadPyodide({ indexURL: path.join(engine, "pyodide") + path.sep });
const site = py.runPython("import site; site.getsitepackages()[0]");
const add = (f) => py.unpackArchive(new Uint8Array(fs.readFileSync(f)), "wheel", { extractDir: site });
for (const w of JSON.parse(fs.readFileSync(path.join(engine, "manifest.json"))).wheels) add(path.join(engine, w.file));
for (const f of fs.readdirSync(tests)) add(path.join(tests, f));
py.FS.mkdir("/repo");
py.FS.mount(py.FS.filesystems.NODEFS, { root }, "/repo");
py.globals.set("ARGS", JSON.stringify(process.argv.slice(2)));
const code = py.runPython(`
import importlib, json, os, runpy, subprocess, sys
sys.dont_write_bytecode = True
sys.path[:0] = ["/repo", "/repo/web/py"]
importlib.invalidate_caches()
os.chdir("/repo")
from sketchcad import lite
lite.install()

def check_call(cmd, **_kw):
    """No processes here: run the example scripts the tests start in this interpreter instead."""
    argv, sys.argv = sys.argv, [str(a) for a in cmd[1:]]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.argv = argv

subprocess.check_call = check_call
import pytest
int(pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", *json.loads(ARGS)]))
`);
console.log(`memory used: ${Math.round(py._module.HEAP8.length / 2 ** 20)} MB`);
process.exit(code);
