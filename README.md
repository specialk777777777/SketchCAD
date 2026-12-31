# SketchCAD

Turn hand-drawn views of a part (front, side, top, sections) into a real 3D CAD model.
You photograph or scan your drawings, mark the important sizes on top of them, and SketchCAD
builds a solid that hits those sizes exactly and takes the rest of the shape from your lines.
Exports print-ready **3MF** and **STL** (straight to your slicer) and **STEP** (any CAD program).

![Ring example: four sketches in, one 3D ring out](docs/ring_demo.png)

![Tapered ring: four lofted sections around the ring axis, following an oval finger hole](docs/tapered_demo.png)

![Signet ring built in three steps: band, head, stone seat cut](docs/signet_demo.png)

![Before and after fair NURBS fitting: the same drawings, rendered in polished gold and with reflection stripes](docs/smooth_demo.png)

![Sweeps: profile drawings carried along path drawings, and beads repeated along a path](docs/sweep_demo.png)

![Coil, wave band, chain, open cuff, puffed leaf, hollow cup, two-rail band, horn: each from a few drawings](docs/shapes_demo.png)
![Two-rail sweep: a band drawn as its inside and outside circles, widened by width rails](docs/rails_demo.png)

## Get it

**iPhone and iPad:** open **https://specialk777777777.github.io/SketchCAD/** in Safari, then Share ▸
*Add to Home Screen*. There is nothing to install: the same CAD engine as the desktop app runs
inside the page, and your drawings stay on the device. The first visit downloads about 60 MB; after
that it also opens offline. It works in any current browser on a computer too.

**Windows and Linux:** download from [Releases](https://github.com/specialk777777777/SketchCAD/releases/latest).
- Windows: run `SketchCAD-…-Windows-Setup.exe`. It isn't signed with a paid certificate, so Windows
  shows "Windows protected your PC" the first time: choose *More info*, *Run anyway*.
- Linux: `chmod +x SketchCAD-…-Linux-x86_64.AppImage`, then run it. Needs glibc 2.39 or newer
  (Fedora 40+, Ubuntu 24.04+).

**Between devices:** on the desktop, *File ▸ Save as one file (for iPad)* puts the project and its
drawings in one `.sketchcad` file; on the iPad it is ☰ ▸ *Save project*. Either version opens it.

### On the iPad

- One finger, Apple Pencil or mouse uses the chosen tool; **two fingers always pan and zoom**. A
  magnifier shows the exact point under your finger and what it has snapped to.
- **Dimension**: drag between two points, or tap a drawn line or circle. Sizes can be typed as
  `12.5`, `2 cm` or `3/8 in`.
- **Move**: drag the amber squares to adjust any marker.
- **Drawings to model** makes a castable solid from two or three photos (or one sheet) in one go, as
  described below. Tap an area in a drawing there to correct what it is. A phone
  works a little coarser than an iPad or a computer; the drawings and settings are the same everywhere.
- **Straighten**, **Erase**, **Draw line** and **Fill / hole** tidy up a messy photo without changing it.
- **+ Stone** adds a gem with its setting; **Add lettering…** (under Depth map) puts text on a drawing in
  any of the device's fonts.
- After a build: compare the model with your drawings, make a drawing sheet with sizes, or share the 3D
  view. The iPhone and iPad kind (USDZ) can also show the piece in your room through the camera.
- The project is saved on the device as you work. iOS can clear a site's storage if you don't open it
  for a long time, so keep what matters with ☰ ▸ *Save project*.
- Very large models can run out of memory on a phone. The page then reloads with your project as it
  was; build those on a computer.

## Run from source (Fedora)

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

### Drawings to model: the quick way

![Sketches on the left, the solids made from them on the right](docs/parts_demo.png)

(Simulated hand drawings from `tools/fuse_pieces.py`; the number is the overlap with the true shape.)

**Model > Drawings to model** (Ctrl+M) goes from sketches to a castable solid without steps or
origins. Pick two or three photos, or one sheet with all the drawings on it. The program:

1. works out which drawing is front, side and top;
2. finds the parts (band, head, loop...) and matches each one across the drawings. The same colour
   means the same part;
3. shapes each part from what all the drawings show of it, including how the edges round over, and
   melts the parts together with a small fillet;
4. makes it castable: thickens walls under the minimum (0.8 mm unless you change it), fills closed
   hollows, warns about loose pieces and heavy spots, and suggests where the sprue goes.

Click an area in a drawing to say what it is: solid, a hole right through, or a recess of a certain
depth. Type an overall size on the right, or use dimensions you put on the drawings. Then **Export
for casting** writes STL or 3MF. For exact CAD work (STEP, sections, sweeps, depth maps), use the
steps below.

What helps most when you draw, biggest effect first:

- **Draw the line where two parts meet**, in every drawing that shows it. Without a line between
  head and band the band can come out as wide as the head.
- **Close your outlines.** Small gaps are repaired, but not always the right way.
- **Steady lines matter more than exact proportions.** Drawings that disagree by 10% are fine.
- **Draw the side view.** Its bottom end shows how the band rounds over. A top view helps too.
- On one sheet, put the top view above the front and the side view next to it, with space between.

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

### Base drawing, scale and lining up

![Origin and scale set on the base drawing with the magnifier, then the other views laid out around it](docs/lineup_demo.png)

- **File ▸ New project** (Ctrl+N) asks roughly how big the item is and sets the grid (and the STL
  accuracy) to suit. Any size works, from a stud to a table.
- The first front view you add is the **base drawing** (marked *base* in the tree). Setup asks for
  its origin, then its **scale**: drag across something whose real size you know and type that size.
- Every other drawing **takes its scale and place from the base**: it opens with the base shown next
  to it, to scale, edges running across like on a drafting sheet. If they match, press **Enter**.
  If not, click the origin yourself, or use **Line up** (L): drag the other view into place, nudge it
  with the arrow keys, Shift+wheel to change this drawing's scale.
- **Scale and line-up** (settings, right) shows how each drawing got its size and how well it matches
  (*Z lines up*, or *0.4 mm out of line*). Pick any other drawing to show, or *All of this step* for
  the whole sheet; put it *beside* or *on top*. **Make base** changes the reference.
- **Scale line** (K) gives any drawing its own scale: a ruler or coin in the photo will do.
  Dimensions always win over it, and it covers what they leave open.

### Grid, snapping and magnifier

The switches are at the bottom right and in the **View** menu.

- **Grid** (G): mm lines through the origin once the drawing has a size. **Grid…** sets the square and
  its subdivisions (they show when you zoom in). The rulers read mm too.
- **Snap lines** (S): points land on corners, edges, line middles, hole centres, pen lines and the
  edges carried over from the other view. **Snap grid** (Shift+G): on the finest grid line showing,
  unless a drawn line is closer. Hold **Alt** to place a point freely.
- **Magnifier** (M): a close-up by the pointer that shows where the point will land and what it caught.
- **F** fits the drawing and whatever is shown around it in the window.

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
   Messy sketches are cleaned up as they're read (see *Messy sketches* below). If it's wrong:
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
3. **Dimension**: drag between two points, or **click a straight edge or a circle**, and type the
   real size right on the drawing. It starts with what the drawing measures now; Enter keeps it, Esc
   drops it. Units and sums work: `2 cm`, `3/8 in`, `20 + 1.5`, and ring sizes: `US 7`, `UK N`, `EU 54`.
   **Overall width / height** (under the list) dimension the whole outline. Nearly-horizontal drags measure horizontal distance, nearly-vertical ones vertical; hold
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
7. **Build 3D model**, look at the **3D model** tab, then **Print check** and **Send to slicer**
   (see *Printing* below), or **Export…** (Ctrl+E) for a 3MF, STL or STEP file.
8. In the full dimension window (the … button), **Ring size** turns a US, UK or EU ring size into the inner diameter.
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

### Messy sketches

![Messy drawings and what SketchCAD reads from them](docs/messy_demo.png)

(Computer-made test drawings from `tests/messy.py`: top as drawn, middle with Clean up off, bottom on.)

Phone photos of rough pencil sketches are fine. With **Clean up** on `auto` (the default for new
drawings) the program:

- ignores shadows across the page, smudges, rubbed-out earlier tries, and the ruling of graph or
  lined paper; if the sheet lies on a darker desk, only the paper is read;
- turns a line you went over several times into one line down the middle of the strokes;
- joins breaks: each loose end is carried on to the end it was heading for, round a curve or into a
  corner. Joins that shape the outline show **dotted violet**, and the note under *Clean up* says
  what was done. Lines that overshoot a corner don't matter.

`strong` reaches across bigger breaks and looser strokes. `off` reads the ink exactly as drawn;
projects saved before this existed open with `off`, so their models don't change.

For whatever it gets wrong, touch up the drawing. The photo itself is never changed, everything can
be undone, and **Clear touch-ups** starts over:

- **Erase** (E): rub out stray lines, notes and construction lines. Shift+wheel sets the size.
- **Draw line** (B): draw in a missing line or go over a faint one.
- **Fill / hole** (H): click inside an area to switch it between solid and empty.

Two more helpers:

- **Straighten photo**: a photo taken at an angle squashes the shape. The paper's corners are found
  for you (or drag the handles there) and the page is flattened to its real proportions, saved as a
  new picture next to the photo. Dimensions and marks move along. Do it before dimensioning. For a
  steep angle, pick the paper size instead of *Work it out*.
- **Ignore coloured marks**: draw in pencil or black, write notes and sizes in red or blue, and only
  the drawing is read.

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

### Sweeps: one drawing carried along another

A **path** drawing (Kind: *path*) is a single line, drawn in the plane you pick under *Section
plane* (front, side or top). It can be open (a wire, a bypass shank, a curl of filigree) or closed
(a ring's circumference, a bezel's outline). Draw it as one stroke: SketchCAD follows the middle
of the line, ignoring small flicks off it. The drawing shows the traced line in green, with a red
dot at its start.

A **profile** is a section drawing with *Section makes* = **sweep**. It is carried along the path:

- the profile's **origin** rides on the path (mark it with the Origin tool; unmarked, the middle
  of the outline does). For a ring shank drawn on the finger hole, mark the bottom middle of the
  profile; for a wire whose centre line you drew, leave it in the middle;
- the profile's horizontal runs across the path's plane; its top points away from the path, to
  the left of travel, which on a closed path is **outward**. So a shank profile is drawn upright,
  with the outside of the ring at the top;
- **several profiles** blend along the path (with the loft blending from Model settings). Place
  each one with a **Section line** on the path drawing (or type its *Path station*: % of the
  length from the start; a closed path starts at 12 o'clock and runs clockwise);
- on the path drawing, **Twist** turns the profile over the whole path (rope and twisted wire; a
  closed path takes whole turns), **Taper to** sets its size at the end (a closed path: at the far
  side, halfway round);
- a profile with holes makes a tube.

One profile with no twist or taper is swept exactly along the fitted path curve (sharp corners of
the path stay mitred, like a bezel); otherwise the profiles are placed at many stations and lofted.
The swept body goes into its step like any other: other drawings in the step still trim it.

**Paths that leave their plane.** A path drawing can climb out of its plane three ways:

- **Turns** (closed paths): go round the loop that many times, e.g. 6 for a coil spring;
- **Rise**: how far the path climbs over its whole length, along the plane's normal (a coil's
  height, a spiral ramp);
- **Height graph**: pick another path drawing whose line is read left to right as the height
  along the path (its vertical dimension sets the size). A wavy line makes a band that waves up
  and down, a single bump makes a saddle. Untick *Use in 3D model* on the graph drawing; it is
  only a guide. On a closed path, the graph's ends should be at the same height.

The profile keeps its orientation smoothly along a 3D path (a rotation-minimizing frame), so it
doesn't roll over on a coil.

**Two-rail sweeps.** Rails let the drawing, not the profile, decide the size at every point:

- draw the **path as two lines** (two closed loops, or two open lines): the path runs halfway
  between them and the profile is fitted between the rails at every point, its bottom on one rail
  and its top on the other. Draw a band's inside and outside circles with the outside set high,
  and the band thickens toward the top; draw two diverging lines and a wire swells along them;
- **Width rails** (on the path drawing) picks another path drawing with two lines, or one closed
  outline, read left to right along the path like a height graph. The profile's width is fitted
  between its edges: a shank that flares from 2.5 mm at the bottom to 6 mm under the head. Untick
  *Use in 3D model* on it. With an origin marked on it, the edges are measured from the origin;
  without one, the width stays centred on the path;
- **Fit to rails**: *stretch* fits only the railed direction (the profile keeps its width while
  its height follows the rails); *uniform* scales the whole profile with the rails.

Rails are smoothed like any curve (the drawing's *Smoothing*), so pen tremor doesn't show.

### Puffed outlines: one drawing, an organic body

Any front, side or top drawing can **Puff**: its outline is blown up like a cushion, thickest
where it is furthest from the edge. Leaves, hearts, petals, pebbles, cabochon backs and soft
organic pendants need only one drawing.

- **Puff** is the total thickness in mm;
- **Puff shape**: *full* (a cushion that rises fast at the edge), *soft* (thin, soft edge, like a
  leaf), *rim* (flat top, rim rounded over);
- **Rounded edge**: for full and soft, the dome rises over that width and stays flat beyond it
  (0 = dome all the way to the middle); for rim, the radius of the rounding;
- **Puff sides**: *both* (a pebble) or *front* (flat back, for a pendant or a stone setting).

The result is a smooth B-spline surface, so STEP keeps it. Other drawings in the step still trim
it, so a puffed front view plus a side view gives a shaped, organic body.

### Partial revolves

A section with a revolve axis has **Revolve** (degrees). Less than 360 leaves an opening centred
opposite the drawn profile: an open cuff, a split ring, a horseshoe, an arc of a bangle.

### Repeat and turn a step

In a step's settings:

- **Turn about X / Y / Z** rotates the step's body about the origin (before *Move*), so a head,
  a prong or a motif can be tilted.
- **Repeat around X / Y / Z**: **Copies** of the body spread around that axis through the origin,
  **Spread over** 360° (evenly all the way round) or less (centred on where it was drawn: five
  prongs over 120°). Prongs, halos, petals, gallery openings (as a cut step).
- **Repeat along path**: each copy's origin is placed along a path drawing (any step's), evenly;
  *Turn each copy with the path* keeps every copy at the same angle to the path as the first.
  Beads, links, scallops, a row of stone seats (as a cut step). **Alternate turn** turns every
  other copy about the path by that many degrees: 90 makes chain links interlock.
- **Row along X / Y / Z**: copies in a straight line, *Row spacing* apart, centred on where it was
  drawn (a row of channel-set stones, piercings, grooves).
- **Mirror X / Y / Z**: the body plus its mirror image across the plane through the origin (draw
  one shoulder of a ring, get both; one half of a symmetric pendant).

### Finishing a step: rounded edges, rounded joins, hollows

- **Round its edges** fillets every edge of the step's body (tries smaller radii if the one asked
  for doesn't fit, and says so).
- **Round the join** rounds the seam where the step meets the model so far: a head grows out of a
  shank instead of sitting on it.
- **Hollow (wall)** hollows the step's body to that wall thickness, with an **Open side** (top,
  bottom, front, back, left, right) or *closed*. Use it for lighter castings, cups and bezels, and
  hollow beads. A closed hollow can't drain resin or investment, so add a small cut step as a
  drain hole. Where OpenCASCADE can't offset a shape, SketchCAD hollows it another way (the wall
  then comes out up to 12% thicker than asked).

### Stamping one drawing onto another

**Stamp a drawing…** in the *Depth maps* box turns a line drawing (a monogram, a motif, a pierced
pattern) into a depth map: either its **filled shapes** (closed outlines, inner ones as holes) or
**its lines**. It is placed over the selected view and applied like any depth map, but only the
drawn shapes change the model:

- *Height* raises them (a raised monogram or wire lines);
- *Height* 0 and a negative *Offset* engraves them to that depth;
- *Invert* plus *Cut through below* 0.5 cuts them right through (openwork);
- *Wrap* puts them around a band.

### Stones and settings

**Steps ▸ Add a stone…** (Ctrl+Shift+G) adds a gemstone in its setting from sizes alone, no drawing
needed. It is a step like any other: it cuts the stone's seat out of the model and adds the metal.

![A six-prong centre stone and flush side stones on the example ring](docs/stones_demo.png)

- **Cuts**: round, oval, princess, emerald, cushion, pear, marquise, cabochon, in any size, with the
  weight in carats for the gem you pick.
- **Settings**: *prong* (wires in an open basket with two rails), *bezel* (a wall all round),
  *flush* (sunk level with the metal) and *beads* (sunk, held by small beads, as in pavé). Wire and
  wall suit the stone's size unless you type your own.
- **Stand it on the model's surface** finds the metal under the stone and sets the height. *Angle
  round the ring* puts it at any o'clock. The step's *Repeat* does the rest: around Y for an
  eternity band, along a path for a row, mirror X for a pair.
- The build warns when a seat goes through to the inside or hangs over the edge of the metal.
- Stones show in the 3D view and in shared 3D views, and are never in the print file or STEP.

Prongs and bezels come out straight, ready to be bent or pushed over the stone by the setter.

### Lettering

**Add lettering…** in the *Depth maps* box puts a line of text on a front, side or top view in any font
on your computer: raised, engraved or cut through, straight onto the view, round a band, or inside
it (reading the right way from within). It becomes a depth map, so *Move again* lets you drag it.

### Compare the model with the drawings

**Model ▸ Compare model with drawings** (Ctrl+Shift+M) lays each step's finished body back over every front, side
and top drawing: green where they agree, red where you drew material the model lacks, blue where
the model has extra, with the worst difference in mm and where it is. Steps are the overlap of
their drawings, so this shows which drawing lost out where two of them disagree. It compares each
step before rounding, hollowing and depth maps.

### Drawing sheets and shared 3D views

- **Print ▸ Drawing sheet…** (Ctrl+D): front, top, right side and 3/4 views with hidden lines, overall sizes and
  hole diameters. PDF and SVG are drawn to a standard scale on A4 to A2, Letter or Tabloid; DXF is
  1:1 in mm. Depth maps aren't drawn.
- **Print ▸ Share 3D view…** (Ctrl+Shift+E): one file to send to someone. *Web page* opens in any modern browser,
  offline, with touch. *USDZ* is Apple's format for 3D and AR on an iPhone or iPad. *GLB* is for
  Android, Windows and Blender.
- **Print ▸ Export STEP with depth maps…** writes the relief as flat facets (thinned to about 20,000; it
  tells you how closely). The normal STEP export keeps smooth surfaces and leaves depth maps out.

### Printing

- **Print check** (Print menu or toolbar) looks at the model the way the printer will: whether
  the mesh is a closed solid (it always is after a normal build), whether it is several loose
  pieces, and every wall, wire or fin **thinner than the minimum wall** in Print settings. Thin
  areas turn **red** on the model and the thinnest is measured. Sharp outside corners aren't
  counted as thin.
- **Send to slicer** (Ctrl+P) writes a print file next to the project (`name-print.3mf`) and
  opens it in your slicer. PrusaSlicer, OrcaSlicer, Bambu Studio, SuperSlicer, Cura, Lychee and
  CHITUBOX are found on their own (installed, Flatpak, or an AppImage in `~/Applications`,
  `~/Downloads` or `~/bin`); any other program can be picked in Print settings.
- **Print settings** (Ctrl+Shift+P):
  - **Facing up**: which side of the model faces up on the plate, or *auto* for the side with
    the largest flat face to stand on;
  - **Shrinkage**: scales the print up by that % so it comes out true size after casting;
  - **Minimum wall** for the print check (casting usually needs 0.5 to 0.8 mm);
  - **Slicer file**: 3MF (carries its units, so nothing arrives 25.4× too big or small) or STL;
  - **Printer X, Y, Z**: a part bigger than this is cut into pieces that fit, with holes for
    **alignment pegs** across each cut; pieces and pegs are separate objects in the 3MF;
  - **Casting sprue**: a rod of that thickness under the lowest point;
  - the part is put on the plate (lowest point at height 0), centred.
- 3MF and STL files are one clean, closed mesh, depth-map relief included; slivers left where two
  surfaces just touch are dropped. The mesh follows the true surface within the **STL accuracy**
  in Model settings (0.01 mm by default). STEP stays exactly as modelled (no turning, no
  shrinkage, no depth maps).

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
- **3MF / STL** are cut into triangles within the **STL accuracy** in Model settings (0.01 mm by
  default; a little more on models over about 200 mm, in step with their size; measured in mm everywhere: earlier versions let curved faces come out up to ten times
  coarser than that), which is finer than casting resin or wax printers resolve. Lower the
  accuracy value for an even finer mesh (bigger file).

### Command line

```bash
python -m sketchcad cast sheet.jpg -o ring.stl --height 25    # photos straight to a castable solid
python -m sketchcad build myring.sketchcad.json -o ring.3mf -o ring.step --check
python -m sketchcad build myring.sketchcad.json -o sheet.pdf -o view.html --match   # sheet, 3D view, comparison
python examples/make_ring_example.py examples/ring   # generate the demo drawings above
python examples/make_stone_ring.py examples/stones     # the ring with stones set in it
python examples/make_sweeps.py examples/sweeps        # the sweep and repeat examples
python examples/make_shapes.py examples/shapes        # coil, wave, chain, cuff, leaf, cup, two-rail band, horn
```

## Limits of this first version

- **Drawings to model** makes a mesh (STL, 3MF), not STEP. It reads front, side and top drawings
  only: anything none of them shows, such as the depth of a stone seat, is a guess you can correct.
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
- A path is drawn in one plane and leaves it only by turns, rise and a height graph; a path that
  wanders freely in 3D needs two drawings of it, which isn't supported yet.
- Hollowing, rounding and puffing are OpenCASCADE operations: on very complex shapes they can
  fall short, and the model is shown without them (or with a smaller radius) with a warning.

## Development

```bash
.venv/bin/pip install pytest
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```

**Browser version** (`web/`): `static/` is the touch interface, `py/bridge.py` what it asks of the
`sketchcad` package, which runs in Pyodide. `python web/build.py` puts the site together in `web/dist`;
`python -m http.server -d web/dist` serves it. `node web/test/engine.mjs` runs the Python tests in the
browser's engine, `node web/test/ui.mjs` uses the interface (needs Playwright). Code meant for both
versions can't import Qt, start processes or threads, or use a library that has no WebAssembly build.

**Packages** (`packaging/`): `pyinstaller packaging/sketchcad.spec`. `.github/workflows/build.yml` tests and
packages everything on every pull request, publishes the browser version from `main`, and makes a
release from a tag such as `v1.2.0`.
