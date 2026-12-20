# SketchCAD

Turn hand-drawn views of a part (front, side, top, sections) into a real 3D CAD model.
You photograph or scan your drawings, mark the important sizes on top of them, and SketchCAD
builds a solid that hits those sizes exactly and takes the rest of the shape from your lines.
Exports **STL** (printing) and **STEP** (any CAD program).

![Ring example: four sketches in, one 3D ring out](docs/ring_demo.png)

![Tapered ring: four lofted sections around the ring axis, following an oval finger hole](docs/tapered_demo.png)

![Signet ring built in three steps: band, head, stone seat cut](docs/signet_demo.png)

![Before and after fair NURBS fitting: the same drawings, rendered in polished gold and with reflection stripes](docs/smooth_demo.png)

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

### Steps: build the model one sketch set at a time

The tree on the left is the model's history. Each **step** is a set of drawings that makes one
body, which is **added** to, **cut** from, or **intersected** with everything above it:

```
1. Band [add]          front view + revolved section
2. Head [add]          front, side, top of the signet plate
3. Stone seat [cut]    top + front of the seat
```

- **+ Step** (or Steps ▸ Add images to a new step) starts the next step; **+ Images** adds drawings
  to the selected step. ▲ ▼ reorder steps; untick *Include this step* to try the model without it.
- **Origin first.** Adding images starts *Set origin* for each new drawing: a bar above the drawing
  shows which one you're on, its Kind, and which way +X/+Y/+Z point. Click the model's 0,0,0 on it,
  the same physical point on every drawing (e.g. the ring's centre), and it moves on to the next.
  Clicks snap to hole centres and the outline's middle (hold Alt to place freely); **Enter** uses the
  suggested point, **Skip** leaves one for later, **Esc** stops. Model ▸ Set origins (Ctrl+Shift+O)
  goes round again. Each drawing's outline, its revolve axis and its step are then placed relative
  to that point, so views and steps line up. The tree shows ⊕ on drawings that have one; the 3D
  view's *Origin* box shows where 0,0,0 ended up. *Move X/Y/Z* nudges a whole step.
- **Check drawings** warns when two drawings agree on a size but put it in different places
  (their origins don't mark the same point), and when only some drawings in a step have an origin.
- **Build to here** builds only up to the selected step.
- Every step is cached (in memory and in `.sketchcad_cache/` next to the project). Editing a
  drawing rebuilds only its step; the rest is reused, also after reopening the project.

### Linked sections and details

- **Section line** (on a main view): drag the cutting line, then pick the section drawing (or add
  a new one). The section is listed under that view in the tree. For a loft around the ring, drag
  from the centre outward: the line's direction sets the section's angle. For a straight loft, the
  line's position sets the station. Move the line and the model follows.
- **Detail circle** (on a main view): drag from the centre outward around the area a detail
  drawing enlarges, then pick the detail. On the detail drawing, draw the **Detail boundary**
  circle around the same area. The detail's lines replace the main view's lines inside the
  circle, and its dimensions count as if they were drawn on the main view. Draw small features
  big, once, and they're exact.

### Drawing and dimensioning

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
   - **Symmetric**: `left-right`, `top-bottom` or `both` makes the outline exactly
     mirror-symmetric. Both halves are averaged, so wobble on either side cancels out instead of
     one side simply being copied. The mirror line goes through the drawing's **Origin** if you
     marked one, otherwise through the middle of the outline.
   - **Snap to clean shapes** (on by default): a nearly straight run becomes an exact line, one
     within a few degrees of level or upright becomes exactly level or upright, and a nearly
     round outline becomes an exact circle or ellipse. Turn it off for a view whose lines are
     meant to be slightly off (a gently bowed edge, a deliberate tilt). Raising **Smoothing**
     makes it snap more readily.
3. **Dimension**: drag between two points and type the real size in mm.
   Nearly-horizontal drags measure horizontal distance, nearly-vertical ones vertical; hold
   Shift to snap. Double-click a row in the list to edit it.
   - **Ø** (diameter): drag across a circle edge to edge, at any angle. Sets its width *and*
     height at once.
   - **R** (radius): drag from the centre to the edge.
   - **Angle**: drag from the corner along one arm, then click on the other arm. An angle fixes
     the proportions of a direction that has no length dimension (e.g. a top view whose depth
     isn't dimensioned but whose taper angle is).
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
   **File ▸ Open recent** lists the last ten projects.
10. **Undo / Redo** (Ctrl+Z, Ctrl+Shift+Z or Ctrl+Y) cover every change to drawings, dimensions,
    markers, steps and settings. A burst of changes (holding a spin box arrow) undoes as one.
11. **Adjust markers by dragging**: with **Pan / zoom** selected, every marker shows small amber
    handles: dimension ends, the origin, the revolve axis, section lines, detail circles (centre
    and edge) and the crop corners. Drag one to move it; the outline and dimensions follow.
12. **Arrange the window**: drag the dotted dividers between panels (they turn amber) to resize
    them, or drag a side panel all the way shut. **View** menu: Ctrl+[ hides or shows the steps
    and journal on the left, Ctrl+] the settings on the right, Ctrl+L the lighting panel, **F11**
    (or double-clicking a tab) is focus mode with both side panels away. Click a settings box's
    title (▾ View, ▾ Dimensions, ▾ Depth maps) to fold it. The layout is remembered between
    sessions; View ▸ Reset layout puts it back.

### Depth maps: filigree, engraving and texture

![Depth map placed over the head's top view, its settings, and the result](docs/relief_demo.png)

A depth map is a grayscale image where white is high and black is low (for example from
[depthmapper](https://github.com/specialk777777777/depthmapper)). It goes on a front, side or top
view and is projected straight along that view's direction onto the model, or wrapped around a
band (see below).

1. Select the drawing, then **Add depth map…** in the *Depth maps* box. It is laid over the
   drawing as a coloured overlay (blue = low, yellow = high), centred and sized to the outline.
2. Place it with the **Place depth map** tool (`D`): drag to move, **Shift+wheel** to resize,
   **Ctrl+wheel** to turn (Ctrl+Shift for 5° steps), or type centre, scale and rotation.
   **Fit to outline** re-centres and re-sizes it. The box shows its size in mm on the model.
3. Press **Apply**. The placement locks and the next build uses it. **Move again** unlocks it.
4. Settings, which you can change at any time:
   - **Height (black→white)**: the height difference across the map, in mm.
   - **Base plane height**: where black sits relative to the surface. 0 keeps black on the
     surface and raises the light parts. A negative value sinks the base in, so dark parts
     become engraving. For example height 0.4 with base −0.1 raises the pattern 0.3 mm above
     the surface and engraves the background 0.1 mm.
   - **Invert**, **Smooth** (blur, in depth-map pixels), **Detail** (sample spacing in mm),
     **Project onto the far side**, **Use in model**. A transparent PNG leaves its clear parts
     untouched.

**Apply to** picks when a map goes on:
- **finished model** (default): last, after every step is merged and edges are rounded.
- **its own step**: right after its drawing's step, so later steps act on the relief (a stone
  seat cut goes cleanly through the filigree, an add-on sits on top of it). Edge rounding is
  skipped when any map is applied this way.

Each sample is raised or sunk along the projection direction from whatever surface the
model shows there, so curved surfaces work. Applied to the finished model, a map over a stone
seat also shapes the seat's floor (keep it black there with base plane 0, or apply it to its own
step, to leave the seat alone). Changing or
moving a depth map never rebuilds a step's body, only the relief.

The model with relief is a fine triangle mesh, so **STL export carries the relief**. STEP holds
the smooth model without it (a CAD solid can't hold millions of tiny facets usefully).
`python examples/make_filigree_signet.py examples/filigree` makes the example above.

#### Wrapping around a band, openwork and following the surface

![A vine wrapped ten times around a band with an inscription inside, the same vine as openwork, and the wrap settings](docs/wrap_demo.png)

**Mapping ▸ Wrap around the band** puts a depth map around a ring instead of straight down.
Place it on a drawing that shows the band from the side (the ring's axis lies in the picture).
Across the axis, distance from the axis becomes distance around the band, so a map placed on
the middle of the band lands on the side facing you, and anything wider runs on around the
back. Heights go out along the radius, so a pattern keeps its height all the way round.
- **Band axis**: Auto finds the finger hole; pick X, Y or Z to override it.
- **Repeat around**: N copies all the way round, stretched or squeezed around just enough to
  meet without a seam (the build notes by how much if it is over 2%). Off places it once.
- **Inside of the band**: raise or engrave on the inside (an inscription), turned so it reads
  the right way round from within.

**Cut through below** (openwork): where the map is darker than this value, the material is cut
right through to the other side (for a band: from the outside to the finger hole; for a straight
projection: through to where that layer of material ends, not into a shank behind it). Hole
walls follow the pattern's outline smoothly. If the cut frees a part of the pattern that nothing
holds, the build warns. Works with both mappings.

**Push along the surface**: raise and sink along the surface's own normal instead of straight
along the projection, so a pattern on a domed signet face or the shoulders of a comfort-fit band
keeps its full height on the slopes. Works with both mappings.

`python examples/make_wrapped_band.py examples/wrapped` makes both bands above.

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
  the straight runs would meet (a pen always rounds them a little), round outlines become true
  circles and ellipses, and every other curve becomes a **fair NURBS curve**: a cubic B-spline
  with as few control points as it takes to stay within a pixel or two of your line, fitted
  with a penalty on sudden changes of curvature. That's what keeps pen tremor and pixel steps
  out of the surface, so reflections run smoothly over it the way they do on a polished piece.
  Loft sections are faired the same way before they're blended.
- The per-piece scales that make dimensions exact blend into each other smoothly (a monotone
  cubic), so a curve crossing a dimension's end point doesn't pick up a kink.
- Where views share a face exactly (very common: two views giving the same width), the CAD
  kernel's boolean is retried with a tiny tolerance until the solid comes out valid.

### The 3D view: lighting, metal and weight

![The 3D view with its lighting panel; below: reflection stripes, Dark field, Platinum under Soft box](docs/preview_lighting.png)

- **Front / Side / Top / 3/4** point the camera along the drawing directions, **Fit** zooms to
  the whole model, **Save image…** saves the view as a PNG. Drag turns the model, Ctrl+drag or
  middle-drag pans, the wheel zooms.
- **Lighting ▸** opens the lighting panel (it remembers its settings between sessions):
  - **Preset**: Studio, Soft box (broad soft highlights), Bench lamp (strong overhead), Dark
    field (dramatic edge light), Zebra stripes and Clay. Moving any control makes it Custom.
  - **Look**: *Polished metal*; *Reflection stripes*, which bend smoothly across a fair surface
    and kink or wobble at lumps, flat spots and creases (the check car designers use); or
    *Clay*, matte, to judge the form without reflections.
  - **Metal**: yellow, rose and white gold in 9k to 22k, platinum, palladium, silver, brass,
    bronze, titanium. Sets the colour, and the **weight** under the view is worked out for it
    (volume × typical density; real alloys vary by a few percent).
  - **Lights turn with the view**: on, the lights stay put on screen while you turn the model.
    Off, they stay over the model like a bench lamp, so turning the model sweeps the
    reflections across it, the way you'd turn a piece in your hand.
  - **Light direction / height**, or **Shift+drag** in the 3D view to move the main light
    directly. **Main light**, **Highlight sharpness**, **Back light**, **Surroundings** (the
    bright-above, dark-below room the metal reflects), **Fill**, **Exposure**, **Stripes**,
    **Background** (dark, grey, white).

### Surface quality: preview and export

- The **3D model** tab shades the model smoothly, with sharp edges kept crisp, and tessellates
  it finely for its size, so what you see is the surface itself rather than its triangles.
- **STEP** holds the exact surfaces (planes, cylinders, NURBS), with no triangles at all: use it
  for MatrixGold, Rhino, Fusion and the like, or for any further CAD work.
- **STL** is cut into triangles within the **STL accuracy** in Model settings (0.01 mm by
  default) and no more than about 3 degrees apart, which is finer than casting resin or wax
  printers resolve. Lower the accuracy value for an even finer mesh (bigger file).

### Command line

```bash
python -m sketchcad build myring.sketchcad.json -o ring.stl -o ring.step
python examples/make_ring_example.py examples/ring   # generate the demo drawings above
```

## Limits of this first version

- Views are combined by intersection, so a hollow or groove that no view shows as an outline
  (for example an inside pocket you only drew with dashed hidden lines) won't appear. Sections
  with a revolve axis are the way to get grooves and profiles into round parts.
- **Reference** views are stored but don't shape the model.
- Views that agree within about 1% of their size are treated as the same edge and don't trim
  each other (two drawings of one edge never match exactly, and trimming by drawing noise
  leaves flat slivers on curved surfaces). Where a view does trim, an edge of it that grazes
  another view's surface can still leave a tiny flat (a fraction of a millimetre).
- Edge rounding works on simple parts; on lofted or spline-heavy shapes the kernel often can't
  round every edge, and the model is shown unrounded with a warning.
- Dimensions set lengths along an axis; angles, radii and diameters-as-circles aren't separate
  dimension types yet (draw a diameter as a straight dimension across the circle).
- Depth maps are projected straight along one view direction, so on steep sides (a ring
  band's flanks seen from the top) the pattern stretches. Wrapping a map around a band isn't
  built yet.

## Development

```bash
.venv/bin/pip install pytest
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```
