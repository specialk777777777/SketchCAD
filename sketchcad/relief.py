"""Hook for surface relief from depth maps (filigree, engraving, textures).

Not implemented yet. Planned flow, using Kell's depth mapper
(github.com/specialk777777777/depthmapper) to produce a grayscale height image:

    apply_relief(shape, depth_png, view, height_mm, mode="emboss"|"engrave")

1. The depth image is registered to a view (same crop/dimension maps as its outline).
2. It is turned into a heightfield mesh/BSpline surface, projected along the view's normal.
3. The relief solid is unioned (emboss) or subtracted (engrave) from the base shape, or for
   curved surfaces such as a ring band, wrapped around the revolve axis.
"""
from __future__ import annotations


def apply_relief(shape, depth_image_path: str, view, height_mm: float, mode: str = "emboss"):
    raise NotImplementedError("Depth-map relief is planned but not built yet.")
