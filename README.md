# SketchCAD

Turn hand-drawn views of a part (front, side, top, sections) into a real 3D CAD model.
You photograph or scan your drawings, mark the important sizes on top of them, and SketchCAD
builds a solid that hits those sizes exactly and takes the rest of the shape from your lines.
Exports **STL** (printing) and **STEP** (any CAD program).

![Ring example: four sketches in, one 3D ring out](docs/ring_demo.png)

![Tapered ring: four lofted sections around the ring axis, following an oval finger hole](docs/tapered_demo.png)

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
   - **Show fitted curves** draws the clean curves the model will use: blue = straight lines,
     green = curves, red dots = corners kept sharp. Tune them per view with **Curve fit**
     (`corners` keeps deliberate corners and straight runs, `smooth` makes one flowing curve,
     `lines` follows the pixels with straight segments), **Smoothing** (how much pen wobble to
     iron out) and **Corner angle** (how sharp a turn must be to stay a corner).
3. **Dimension** (tool 2): drag between two points and type the real size in mm.
   Nearly-horizontal drags measure horizontal distance, nearly-vertical ones vertical; hold
   Shift to snap. Double-click a row in the list to edit it.
4. **Sections** (set **Section plane** to the view the cut is drawn like):
   - **revolve**: draw the **Revolve axis** (tool 4) along the centre line; the profile is spun
     360° around it. Good for plain bands.
   - **loft**, with an axis: each section is one *station* around the axis. Set **Loft station**
     to its angle, clockwise from 12 o'clock as seen in the front view (0 = top of the ring,
     90 = right side, 180 = bottom). The profiles are blended all the way round, so a shank can
     be wide and thick at the top and slim at the bottom. With **Follow the front view's inner
     outline** on, each profile sits on the finger hole you drew, so oval or shaped holes work.
     A single loft station with this on gives a constant profile around a non-round hole.
   - **loft**, without an axis: stations are offsets in mm along the plane's normal, blended in a
     straight line (e.g. a bar that changes shape along its length).
   - **extrude**: pushed straight through, like a normal view.
5. **Check drawings** lists what's missing or contradictory before you build: sizes that come
   only from drawn proportions, views that disagree about a size, dimensions that contradict each
   other, ink the outline doesn't account for, gaps between loft stations. Build runs the same
   check, stops on real problems and lists the rest under the 3D view.
6. **Model settings**: how lofts blend between sections (`catmull-rom` curves smoothly through
   every station, `smoothstep` eases in and out of each, `linear` changes evenly), smooth or ruled
   loft surfaces, number of loft steps, rounding every edge, STL accuracy, and how small a shape
   counts as a speck.
7. **Build 3D model**, look at the **3D model** tab, then **Export STL** / **Export STEP**.
8. In a dimension, **Ring size** turns a US, UK or EU ring size into the inner diameter.
9. **Save** keeps everything (images are referenced by path) in a `.json` project file.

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
- Outlines become real CAD curves: straight runs become exact lines, corners are rebuilt where
  the straight runs would meet (a pen always rounds them a little), and curves become splines.
- Where views share a face exactly (very common: two views giving the same width), the CAD
  kernel's boolean is retried with a tiny tolerance until the solid comes out valid.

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
- Edge rounding works on simple parts; on lofted or spline-heavy shapes the kernel often can't
  round every edge, and the model is shown unrounded with a warning.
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
