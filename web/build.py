"""Put the browser version together in web/dist: a folder of plain files that any web server (or
GitHub Pages) can serve. Needs Python 3.10+, numpy and opencv (for the example drawings).

    python web/build.py                       build web/dist
    python -m http.server -d web/dist 8000    try it at http://localhost:8000

Everything it downloads is pinned by hash in engine.lock.json and served from the site itself, so
the page never talks to another server."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DIST = os.path.join(HERE, "dist")
CACHE = os.path.join(HERE, ".cache")
PYODIDE_FILES = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")
SKIP = ("app.py", "print_ui.py", "petrel_qt.py", "__main__.py", "cli.py", "output_ui.py",
        "straighten_ui.py", "assist.py", "glcheck.py", "parts_ui.py")     # the desktop interface


def fetch(url: str, algo: str, digest: bytes) -> bytes:
    path = os.path.join(CACHE, url.rsplit("/", 1)[1])
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
        if hashlib.new(algo, data).digest() == digest:
            return data
    print("downloading", url)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    if hashlib.new(algo, data).digest() != digest:
        raise SystemExit(f"{url} doesn't match the hash in engine.lock.json")
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return data


def write(rel: str, data: bytes) -> dict:
    path = os.path.join(DIST, "engine", rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return dict(file=rel, size=len(data))


def app_zip() -> bytes:
    """The sketchcad package and the browser's own Python, with fixed dates so the same sources
    always give the same file."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        files = [(os.path.join(ROOT, "sketchcad", f), "sketchcad/" + f)
                 for f in sorted(os.listdir(os.path.join(ROOT, "sketchcad"))) if f not in SKIP]
        files += [(os.path.join(HERE, "py", f), f) for f in sorted(os.listdir(os.path.join(HERE, "py")))]
        for src, name in files:
            if not name.endswith(".py"):
                continue
            with open(src, "rb") as f:
                info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, f.read().replace(b"\r\n", b"\n"))
    return buf.getvalue()


def example() -> None:
    tmp = os.path.join(CACHE, "example")
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.check_call([sys.executable, os.path.join(ROOT, "examples", "make_ring_example.py"), tmp])
    sys.path.insert(0, ROOT)
    from sketchcad.bundle import save_bundle
    from sketchcad.model import Project
    save_bundle(Project.load(os.path.join(tmp, "ring.sketchcad.json")), os.path.join(DIST, "example.sketchcad"))


def main() -> None:
    with open(os.path.join(HERE, "engine.lock.json")) as f:
        lock = json.load(f)
    shutil.rmtree(DIST, ignore_errors=True)
    shutil.copytree(os.path.join(HERE, "static"), DIST)

    def npm(name):
        algo, b64 = lock["npm"][name]["integrity"].split("-", 1)
        return tarfile.open(fileobj=io.BytesIO(fetch(lock["npm"][name]["url"], algo, base64.b64decode(b64))))

    def member(tar, path):
        return tar.extractfile("package/" + path).read()

    with npm("pyodide") as t:
        for n in PYODIDE_FILES:
            write("pyodide/" + n, member(t, n))
    with npm("manifold-3d") as t:
        for n in ("manifold.js", "manifold.wasm", "LICENSE"):
            write("manifold/" + n, member(t, n))
    with npm("three") as t:
        for n in ("build/three.module.js", "build/three.core.js", "LICENSE"):
            write("three/" + os.path.basename(n), member(t, n))
        orbit = member(t, "examples/jsm/controls/OrbitControls.js").decode()
        write("three/OrbitControls.js", orbit.replace("from 'three'", "from './three.module.js'").encode())

    wheels = [write("wheels/" + w["url"].rsplit("/", 1)[1], fetch(w["url"], "sha256", bytes.fromhex(w["sha256"])))
              for w in lock["wheels"]]
    code = app_zip()
    app = write(f"app-{hashlib.sha256(code).hexdigest()[:12]}.zip", code)
    manifest = dict(wheels=wheels, app=app, bytes=sum(w["size"] for w in wheels) + app["size"])
    text = json.dumps(manifest)
    write("manifest.json", text.encode())
    # Only a change in what the engine is made of makes devices download it again.
    key = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()[:12]
    sw = os.path.join(DIST, "sw.js")
    with open(sw, encoding="utf-8") as f:
        s = f.read()
    with open(sw, "w", encoding="utf-8") as f:
        f.write(s.replace("__ENGINE__", key))
    example()
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(DIST) for f in fs)
    print(f"built {DIST}: {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
