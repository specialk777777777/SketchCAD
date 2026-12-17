"""Command line: build a project without the GUI.

    python -m sketchcad                      # open the GUI
    python -m sketchcad PROJECT.json         # open a project in the GUI
    python -m sketchcad build PROJECT.json -o out.stl [-o out.step]
"""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "build":
        ap = argparse.ArgumentParser(prog="sketchcad build")
        ap.add_argument("project")
        ap.add_argument("-o", "--out", action="append", required=True, help=".stl or .step (repeatable)")
        a = ap.parse_args(argv[1:])
        from .geometry import BuildError, bbox, build, export, volume
        from .model import Project
        try:
            shape = build(Project.load(a.project))
        except BuildError as e:
            print("error:", e, file=sys.stderr)
            return 2
        x, y, z = bbox(shape)
        print(f"model size: {x:.2f} x {y:.2f} x {z:.2f} mm, volume {volume(shape):.1f} mm^3")
        for o in a.out:
            export(shape, o)
            print("wrote", o)
        return 0
    from .app import run
    return run(argv[0] if argv else None)


if __name__ == "__main__":
    sys.exit(main())
