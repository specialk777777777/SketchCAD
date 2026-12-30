"""Command line: build a project without the GUI.

    python -m sketchcad                      # open the GUI
    python -m sketchcad PROJECT.json         # open a project in the GUI
    python -m sketchcad build PROJECT.json -o out.3mf [-o out.stl] [-o out.step] [--check] [--match] [--step-relief]
    -o also takes sheet.pdf / .svg / .dxf (drawing sheet) and view.html / .glb / .usdz (shared 3D view)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "build":
        ap = argparse.ArgumentParser(prog="sketchcad build")
        ap.add_argument("project")
        ap.add_argument("-o", "--out", action="append", required=True, help=".stl, .3mf or .step (repeatable)")
        ap.add_argument("--check", action="store_true", help="also check wall thickness for printing")
        ap.add_argument("--match", action="store_true", help="also compare the model with every drawing")
        ap.add_argument("--step-relief", action="store_true", help="put depth maps in the STEP file, as flat facets")
        ap.add_argument("--paper", default="A4", help="paper for drawing sheets: A4, A3, A2, Letter, Tabloid")
        ap.add_argument("--metal", default="18k yellow gold", help="metal for shared 3D views")
        a = ap.parse_args(argv[1:])
        from .lighting import METALS
        from .sheet import PAPERS
        if a.paper not in PAPERS or a.metal not in METALS:
            ap.error(f"--paper is one of {', '.join(PAPERS)}; --metal one of {', '.join(METALS)}")
        from .advisor import check
        from .geometry import BuildError, bbox, build_report, export, volume
        from .model import Project
        proj = Project.load(a.project)
        for issue in check(proj):
            print(issue, file=sys.stderr)
        try:
            res = build_report(proj, progress=lambda t: print(t, file=sys.stderr))
        except BuildError as e:
            print("error:", e, file=sys.stderr)
            return 2
        for w in res.warnings:
            print("warning:", w, file=sys.stderr)
        for st in res.steps:
            print(f"  step {st.name}: {'reused from cache' if st.cached else 'built'}", file=sys.stderr)
        shape = res.shape
        if res.relief_mesh is not None:
            from .relief import mesh_volume
            v, f = res.relief_mesh
            x, y, z = np.ptp(v, axis=0)
            print(f"model size with depth maps: {x:.2f} x {y:.2f} x {z:.2f} mm, "
                  f"volume {mesh_volume(v, f):.1f} mm^3 ({len(f)} triangles)")
        else:
            x, y, z = bbox(shape)
            print(f"model size: {x:.2f} x {y:.2f} x {z:.2f} mm, volume {volume(shape):.1f} mm^3")
        part = os.path.splitext(os.path.basename(a.project))[0].replace(".sketchcad", "")
        for o in a.out:
            if o.lower().endswith((".pdf", ".svg", ".dxf")):
                from .sheet import export_sheet
                export_sheet(shape, o, part, a.paper)
                print("wrote", o)
                continue
            if o.lower().endswith((".html", ".glb", ".usdz")):
                from .geometry import mesh, preview_tolerance
                from .share import export_view
                v, f = res.relief_mesh or mesh(shape, *preview_tolerance(shape))
                export_view(o, v, f, res.stones, part, " × ".join(f"{q:.1f}" for q in np.ptp(v, 0)) + " mm", a.metal)
                print("wrote", o)
                continue
            if not a.step_relief and res.relief_mesh is not None and o.lower().endswith((".step", ".stp")):
                print("note: STEP holds the model without depth-map relief; use STL, or add --step-relief.",
                      file=sys.stderr)
            pe = export(shape, o, tolerance=proj.settings.stl_tolerance, relief_mesh=res.relief_mesh,
                        print_settings=proj.print, name=part, step_relief=a.step_relief)
            print("wrote", o)
            if isinstance(pe, tuple):
                print(f"  {pe[0]} flat facets, within {pe[1]:.3f} mm of the model")
            elif pe is not None:
                print(f"  print file: {pe.triangles} triangles, {pe.size[0]:.2f} x {pe.size[1]:.2f} x "
                      f"{pe.size[2]:.2f} mm, {pe.orient}" + (f", scaled x{pe.scale:.4f}" if pe.scale != 1 else ""))
                for n in pe.notes:
                    print("  note:", n, file=sys.stderr)
        if a.check:
            from .printprep import print_mesh, thin_walls
            pm = print_mesh(shape, res.relief_mesh, proj.settings.stl_tolerance)
            print(thin_walls(pm, proj.print.min_wall).summary().replace(" They're shown in red on the model.", ""))
        if a.match:
            from .matchcheck import match_views
            for m in match_views(proj, res.steps):
                print(m.text())
        return 0
    from .app import run
    return run(argv[0] if argv else None)


if __name__ == "__main__":
    sys.exit(main())
