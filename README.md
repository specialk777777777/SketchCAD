# SketchCAD

Turn hand-drawn views of a part (front, side, top, sections) into a real 3D CAD model.
You photograph or scan your drawings, mark the important sizes on top of them, and SketchCAD
builds a solid that hits those sizes exactly and takes the rest of the shape from your lines.
Exports **STL** (printing) and **STEP** (any CAD program).

![Ring example: four sketches in, one 3D ring out](docs/ring_demo.png)

## Install (Fedora)

```bash
sudo dnf install python3.13 git mesa-libGL mesa-libEGL
git clone https://github.com/specialk777777777/SketchCAD.git
cd SketchCAD
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
./sketchcad.sh
```

Needs Python 3.10 to 3.14: the CAD kernel (cadquery-ocp) has no builds for newer Python yet.
If your system `python3` is newer (Fedora 44+ ships 3.15), use `python3.13` as above.

## How to use it

1. **Add images** (toolbar). One drawing per image works best. Files named `front`, `side`,
   `top` or `section` are labelled automatically; otherwise set **Kind** on the right.
2. Check the **orange tint**: that's the shape the program read from your lines.
   If it's wrong:
   - **Crop** (tool 3): drag a box around just the drawing, so notes and smudges are ignored.
   - **Close gaps**: raise it if a line has breaks and the shape doesn't fill.
   - **Ink threshold**: raise it for faint pencil.
   - **Inner closed shapes are holes**: on means a circle inside the outline is a hole
     (ring finger hole); off fills everything inside the outer outline.
3. **Dimension** (tool 2): drag between two points and type the real size in mm.
   Nearly-horizontal drags measure horizontal distance, nearly-vertical ones vertical; hold
   Shift to snap. Double-click a row in the list to edit it.
4. For a **section** of something round (like a ring band), set the **Section plane** and draw
   the **Revolve axis** (tool 4) along the centre line. The profile is spun 360° around it.
5. **Build 3D model**, look at the **3D model** tab, then **Export STL** / **Export STEP**.
6. **Save** keeps everything (images are referenced by path) in a `.json` project file.

### How views are oriented

| View | Image right | Image up | Looks along |
|------|-------------|----------|-------------|
| front | X (width) | Z (height) | Y |
| side (right side) | Y (depth) | Z (height) | X |
| top | X (width) | Y (depth, away from you) | Z |

If you drew a view mirrored (e.g. a left side view), tick **Mirror left/right**.

### How the model is made

- Each front/side/top view is extruded straight through along its viewing direction; a section
  with an axis is revolved. The model is the **intersection** of all of them, so every view
  trims the shape to what it shows.
- Sketches don't need to be to scale. Each image axis is split at every dimension end point and
  each piece gets its own scale, solved so **every dimension is met exactly** while undimensioned
  parts keep the proportions you drew.
- An axis with no dimensions borrows its size from another view that shows the same direction
  (e.g. the top view's width from the front view), so you only dimension each size once.
- Each view is centred on its outline (a section on its revolve axis), so views line up.

### Command line

```bash
python -m sketchcad build myring.sketchcad.json -o ring.stl -o ring.step
python examples/make_ring_example.py examples/ring   # generate the demo drawings above
```

## Limits of this first version

- Views are combined by intersection, so a hollow or groove that no view shows as an outline
  (for example an inside pocket you only drew with dashed hidden lines) won't appear. Sections
  with a revolve axis are the way to get grooves and profiles into round parts.
- **Detail** and **reference** views are stored but don't shape the model yet.
- Dimensions set lengths along an axis; angles, radii and diameters-as-circles aren't separate
  dimension types yet (draw a diameter as a straight dimension across the circle).
- Depth-map relief (filigree, engraving) has a hook in `sketchcad/relief.py` for the
  [depthmapper](https://github.com/specialk777777777/depthmapper) project but isn't built yet.
- No undo yet; delete and redraw a dimension instead.

## Development

```bash
.venv/bin/pip install pytest
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```
