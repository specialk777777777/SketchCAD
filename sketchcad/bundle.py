"""One-file projects (.sketchcad): a zip holding project.json and every image it uses, so a
project can be moved between a computer and an iPad, or mailed, without losing its drawings."""
from __future__ import annotations

import json
import os
import re
import zipfile

from .model import Project

EXT = ".sketchcad"
MAX_TOTAL = 2 * 1024 ** 3      # refuse to unpack more than this (a damaged or hostile file)


class BundleError(Exception):
    pass


def _safe(name: str) -> str:
    name = re.sub(r"[^\w. -]+", "_", os.path.basename(name.replace("\\", "/"))).strip(". ")
    return name or "image"


def save_bundle(project: Project, path: str) -> list[str]:
    """Write the project and its images to one file. Returns the images that couldn't be found."""
    data = project.snapshot()
    names: dict[str, str] = {}
    missing: list[str] = []

    def pack(p: str) -> str:
        if p in names:
            return names[p]
        base, ext = os.path.splitext(_safe(p))
        name, k = f"images/{base}{ext}", 1
        while name in names.values():
            k += 1
            name = f"images/{base}-{k}{ext}"
        names[p] = name
        return name

    for v in data["views"]:
        v["image_path"] = pack(v["image_path"])
        for r in v["reliefs"]:
            r["image_path"] = pack(r["image_path"])
    tmp = path + ".part"
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", json.dumps(data, indent=2))
            for src, name in names.items():
                if os.path.isfile(src):
                    z.write(src, name, compress_type=zipfile.ZIP_STORED)
                else:
                    missing.append(src)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return missing


def unpack_bundle(path: str, folder: str) -> str:
    """Unpack a one-file project into `folder` (created if needed). Returns the path of the
    ordinary project file written there. Only project.json and images/ are taken out."""
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            if "project.json" not in z.namelist():
                raise BundleError("This isn't a SketchCAD project: it has no project.json inside.")
            if sum(i.file_size for i in infos) > MAX_TOTAL:
                raise BundleError("This project file is too large to open.")
            data = json.loads(z.read("project.json"))
            os.makedirs(os.path.join(folder, "images"), exist_ok=True)
            for i in infos:
                parts = i.filename.split("/")
                if len(parts) == 2 and parts[0] == "images" and parts[1] and parts[1] == _safe(parts[1]):
                    with open(os.path.join(folder, "images", parts[1]), "wb") as f:
                        f.write(z.read(i))
    except (zipfile.BadZipFile, ValueError, KeyError) as ex:
        raise BundleError(f"This file can't be read as a SketchCAD project ({ex}).") from ex
    stem = os.path.splitext(os.path.basename(path))[0] or "project"
    out = os.path.join(folder, f"{stem}.sketchcad.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return out


def open_bundle(path: str) -> str:
    """Unpack next to the file, into a new folder named after it. Returns the project file."""
    stem = os.path.splitext(os.path.abspath(path))[0]
    folder, k = stem, 1
    while os.path.exists(folder):
        k += 1
        folder = f"{stem}-{k}"
    try:
        os.makedirs(folder)
    except OSError as ex:
        raise BundleError(f"Couldn't make a folder for the project next to it: {ex}") from ex
    try:
        return unpack_bundle(path, folder)
    except BundleError:
        try:
            os.rmdir(folder)
        except OSError:
            pass
        raise
